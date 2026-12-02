"""Targeted Hour 2 Critique Remediation regression tests (P1-2..P1-7, P2-1..P2-5)."""

from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    Modality,
    OverlayMeta,
    QAConfig,
    TimebaseSpec,
    TimebaseType,
    VideoFrameEntry,
    VideoIndex,
    VideoMeta,
    WPackReader,
    encode_video_channel,
    episode_identity,
    load_wshard,
    pack_wshards,
    read_video_frames,
    run_qa,
    save_overlay,
    save_wshard,
    unpack_wpack,
    verify_identity,
)
from wshard.compress import BLOCK_FLAG_COMPRESSED, BLOCK_FLAG_ZSTD, Compressor
from wshard.lerobot import LocalLeRobotMeta, WShardDatasetReader, channel_id, convert_dataset
from wshard.mcap_bridge import CdrWriter, _decode_cdr_message, _decode_json_value
from wshard.wpack import MAX_HEADER_PREFETCH_BYTES, MAX_WPACK_HEADER_BYTES, _validate_safe_episode_filename
from wshard.wshard import (
    CONTENT_TYPE_VIDEO,
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    compute_crc32,
)


def _make_mjpeg_frames(n: int, h: int = 16, w: int = 16, frozen: bool = False) -> np.ndarray:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        val = 40 if frozen else ((i * 23) % 200 + 20)
        frames[i, :, :, 0] = val
        frames[i, :4, :4, 1] = (val + 50) % 255
        frames[i, -4:, -4:, 2] = (val + 100) % 255
    return frames


def _make_simple_episode(ep_id: str = "ep_test", length: int = 10) -> Episode:
    ep = Episode(
        id=ep_id,
        env_id="test_env",
        length=length,
        timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=30.0),
    )
    ep.observations["state"] = Channel(
        name="state",
        dtype=DType.FLOAT32,
        shape=[2],
        data=np.arange(length * 2, dtype=np.float32).reshape(length, 2),
        modality=Modality.PROPRIOCEPTION,
    )
    ep.actions["ctrl"] = Channel(
        name="ctrl",
        dtype=DType.FLOAT32,
        shape=[1],
        data=np.linspace(0.0, 1.0, length, dtype=np.float32).reshape(length, 1),
    )
    return ep


# =====================================================================
# 1. P1-2, P2-1, P2-2: .wpack header_bytes DoS, RangeReader exact length, unpack
# =====================================================================


def test_p1_2_wpack_forged_large_header_bytes_no_speculative_oom(tmp_path: Path):
    """P1-2: Forged >1 MiB header_bytes reads only 64B inner header first & rejects before allocating."""
    # Create an episode with >1.5 MiB payload so forged header_bytes = size > MAX_HEADER_PREFETCH_BYTES
    ep = _make_simple_episode("ep_big", length=4)
    ep.env_id = "test_env_padding_for_inplace_json_patch"
    ep.observations["blob"] = Channel(
        name="blob",
        dtype=DType.UINT8,
        shape=[512 * 1024],
        data=np.zeros((4, 512 * 1024), dtype=np.uint8),
    )
    wshard_path = tmp_path / "ep_big.wshard"
    save_wshard(ep, wshard_path, compression=CompressionType.NONE)
    wpack_path = tmp_path / "pack.wpack"
    pack_wshards([wshard_path], wpack_path, compress_index=CompressionType.NONE)

    raw = bytearray(wpack_path.read_bytes())
    # Locate meta/pack_index JSON and forge header_bytes to full episode size (~2 MiB)
    e0_off = struct.unpack_from("<Q", raw, HEADER_SIZE + 16)[0]
    e0_sz = struct.unpack_from("<Q", raw, HEADER_SIZE + 24)[0]
    doc = json.loads(bytes(raw[e0_off : e0_off + e0_sz]).decode("utf-8"))
    ep_size = doc["episodes"][0]["size"]
    assert ep_size > MAX_HEADER_PREFETCH_BYTES
    doc["episodes"][0]["env_id"] = "t"
    doc["episodes"][0]["header_bytes"] = ep_size
    patched = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert len(patched) <= doc["episodes"][0]["offset"] - e0_off
    raw[e0_off : e0_off + len(patched)] = patched
    # Update Entry 0 disk_size, orig_size, and CRC32C
    struct.pack_into("<Q", raw, HEADER_SIZE + 24, len(patched))
    struct.pack_into("<Q", raw, HEADER_SIZE + 32, len(patched))
    struct.pack_into("<I", raw, HEADER_SIZE + 40, compute_crc32(patched))

    reads: List[int] = []

    class _SpyReader:
        def __init__(self, buf: bytes):
            self._buf = buf

        def size(self) -> int:
            return len(self._buf)

        def read_range(self, offset: int, length: int) -> bytes:
            reads.append(length)
            return self._buf[offset : offset + length]

        def close(self) -> None:
            pass

    spy = _SpyReader(bytes(raw))
    with WPackReader(spy) as r:
        reads.clear()
        with pytest.raises(ValueError, match="data_section_offset"):
            r.load_episode("ep_big")

    # Crucially, only the 64-byte inner header was read — NEVER the forged ~2 MiB size!
    assert reads == [HEADER_SIZE]


def test_p1_2_wpack_header_bytes_exceeds_max_rejected_at_open(tmp_path: Path):
    """P1-2: header_bytes > MAX_WPACK_HEADER_BYTES is rejected immediately at open."""
    ep = _make_simple_episode("ep0", length=4)
    ep.env_id = "test_env_padding_for_inplace_json_patch_0123456789"
    ws = tmp_path / "ep0.wshard"
    save_wshard(ep, ws)
    wp = tmp_path / "p.wpack"
    pack_wshards([ws], wp, compress_index=CompressionType.NONE)
    raw = bytearray(wp.read_bytes())

    e0_off = struct.unpack_from("<Q", raw, HEADER_SIZE + 16)[0]
    e0_sz = struct.unpack_from("<Q", raw, HEADER_SIZE + 24)[0]
    doc = json.loads(bytes(raw[e0_off : e0_off + e0_sz]).decode("utf-8"))
    huge = MAX_WPACK_HEADER_BYTES + 64
    doc["episodes"][0]["env_id"] = "t"
    doc["episodes"][0]["size"] = huge
    doc["episodes"][0]["header_bytes"] = huge
    patched = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert len(patched) <= doc["episodes"][0]["offset"] - e0_off
    raw[e0_off : e0_off + len(patched)] = patched
    struct.pack_into("<Q", raw, HEADER_SIZE + 24, len(patched))
    struct.pack_into("<Q", raw, HEADER_SIZE + 32, len(patched))
    struct.pack_into("<I", raw, HEADER_SIZE + 40, compute_crc32(patched))
    # Fake total_file_size in header to match huge virtual size
    virtual_size = doc["episodes"][0]["offset"] + huge
    struct.pack_into("<Q", raw, 40, virtual_size)

    class _VirtualReader:
        def size(self) -> int:
            return virtual_size

        def read_range(self, offset: int, length: int) -> bytes:
            return bytes(raw[offset : offset + length])

        def close(self) -> None:
            pass

    with pytest.raises(ValueError, match="header_bytes"):
        WPackReader(_VirtualReader())


def test_p2_1_range_reader_exact_length_enforced(tmp_path: Path):
    """P2-1: Short/oversized custom RangeReader returns raise ValueError in wpack & video."""
    ep = _make_simple_episode("ep_vid", length=4)
    ep.observations["cam"] = encode_video_channel("cam", _make_mjpeg_frames(4), codec="mjpeg", fps=30.0)
    ws = tmp_path / "ep_vid.wshard"
    save_wshard(ep, ws)
    wp = tmp_path / "vid.wpack"
    pack_wshards([ws], wp)

    ws_bytes = ws.read_bytes()
    wp_bytes = wp.read_bytes()

    class _ShortRangeReader:
        def __init__(self, buf: bytes, short_after: int = 0):
            self._buf = buf
            self._short_after = short_after
            self._calls = 0

        def size(self) -> int:
            return len(self._buf)

        def read_range(self, offset: int, length: int) -> bytes:
            self._calls += 1
            data = self._buf[offset : offset + length]
            if self._calls > self._short_after and length > 1:
                return data[:-1]
            return data

        def close(self) -> None:
            pass

    # video.read_video_frames fails closed on short RangeReader reads
    with pytest.raises(ValueError, match="length mismatch"):
        read_video_frames(_ShortRangeReader(ws_bytes, short_after=2), "cam", [0])

    # WPackReader fails closed on short RangeReader reads at open & load_episode
    with pytest.raises(ValueError, match="length mismatch"):
        WPackReader(_ShortRangeReader(wp_bytes, short_after=0))
    with WPackReader(_ShortRangeReader(wp_bytes, short_after=2)) as r:
        with pytest.raises(ValueError, match="length mismatch"):
            r.load_episode("ep_vid")


def test_p2_2_unpack_disallows_hidden_dotfile_dotdot_and_symlinks(tmp_path: Path):
    """P2-2: Reject hidden '.wshard', '.hidden', 'ep..1', and symlink targets on unpack."""
    for bad_id in (".wshard", ".hidden", "ep..1", "../escape", "sub/ep", "a\\b", "", "   "):
        with pytest.raises(ValueError, match="Unsafe episode_id"):
            _validate_safe_episode_filename(bad_id)

    assert _validate_safe_episode_filename("ep_001") == "ep_001.wshard"
    assert _validate_safe_episode_filename("ep_001.wshard") == "ep_001.wshard"

    # Symlink target refusal in unpack_wpack
    ep = _make_simple_episode("ep_sym", length=4)
    ws = tmp_path / "ep_sym.wshard"
    save_wshard(ep, ws)
    wp = tmp_path / "sym.wpack"
    pack_wshards([ws], wp)

    out_dir = tmp_path / "unpack_out"
    out_dir.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("do not overwrite")
    (out_dir / "ep_sym.wshard").symlink_to(victim)

    with pytest.raises(ValueError, match="symlink"):
        unpack_wpack(wp, out_dir)
    assert victim.read_text() == "do not overwrite"


# =====================================================================
# 2. P1-3 & P1-4: QA corrupt video quarantine, async gap dedup, stride scaling
# =====================================================================


def test_p1_3_qa_corrupt_video_bitstream_quarantines_without_crash(tmp_path: Path):
    """P1-3: Undecodable MJPEG/video packet bytes mark episode FAIL instead of crashing run_qa."""
    ep = _make_simple_episode("ep_corrupt_vid", length=4)
    # Valid WVID index pointing to garbage MJPEG packets (passes SHA-256 identity & WVID check!)
    garbage = b"\xff\xd8\x00\x01CORRUPT" * 4
    pkt_len = len(garbage) // 4
    vidx = VideoIndex(
        entries=[
            VideoFrameEntry(
                frame_idx=i,
                flags=1,
                pts_ns=i * 33_333_333,
                byte_offset=i * pkt_len,
                byte_len=pkt_len,
            )
            for i in range(4)
        ]
    )
    ep.observations["cam"] = Channel(
        name="cam",
        dtype=DType.UINT8,
        shape=[16, 16, 3],
        data=np.frombuffer(garbage, dtype=np.uint8).copy(),
        modality=Modality.VIDEO,
        content_type="video/mjpeg",
        video=VideoMeta(codec="mjpeg", pix_fmt="yuvj420p", width=16, height=16, gop_size=1, fps=30.0),
        video_index=vidx,
    )
    p = tmp_path / "corrupt_vid.wshard"
    save_wshard(ep, p)

    report = run_qa(p)
    assert report.total == 1
    assert report.failed == 1
    assert report.quarantined == 1
    ep_rep = report.episodes[0]
    assert ep_rep.status == "FAIL"
    assert ep_rep.checks["integrity"].status == "PASS"
    assert ep_rep.checks["frozen_frames"].status == "FAIL"
    assert ep_rep.checks["frozen_frames"].metrics.get("decode_error") is True


def test_p1_4a_qa_async_video_gaps_not_double_counted(tmp_path: Path):
    """P1-4a: Async video with identical time/signal/<cam> and WVID pts_ns counts 1 gap as 1, not 2."""
    n = 12
    # Single 5x gap between frame 5 and frame 6
    pts = np.array([i * 33_000_000 for i in range(6)] + [(i + 4) * 33_000_000 for i in range(6, n)], dtype=np.int64)
    ep = Episode(
        id="ep_async_gap",
        env_id="test",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS),
    )
    vid = encode_video_channel("cam", _make_mjpeg_frames(n), codec="mjpeg", fps=30.0, timestamps_ns=pts)
    vid.timestamps_ns = pts.copy()
    ep.observations["cam"] = vid
    p = tmp_path / "async_gap.wshard"
    save_wshard(ep, p)

    rep = run_qa(p, config=QAConfig(max_gaps=1, max_jitter_cv=10.0))
    ts_chk = rep.episodes[0].checks["timestamps"]
    assert ts_chk.metrics["gaps"] == 1
    assert ts_chk.status == "PASS"


def test_p1_4b_qa_video_stride_scales_max_frozen_run(tmp_path: Path):
    """P1-4b: 45-frame freeze fails even under video_stride=5 (run scaled by stride)."""
    n = 100
    frames = _make_mjpeg_frames(n, h=16, w=16, frozen=False)
    # Inject a 45-frame frozen segment [20..65)
    frames[20:65] = frames[20]
    ep = _make_simple_episode("ep_freeze45", length=n)
    ep.observations["rgb"] = Channel(
        name="rgb",
        dtype=DType.UINT8,
        shape=[16, 16, 3],
        data=frames,
        modality=Modality.RGB,
    )
    p = tmp_path / "freeze45.wshard"
    save_wshard(ep, p)

    rep1 = run_qa(p, config=QAConfig(video_stride=1, max_frozen_run=10))
    rep5 = run_qa(p, config=QAConfig(video_stride=5, max_frozen_run=10))
    assert rep1.episodes[0].checks["frozen_frames"].status == "FAIL"
    assert rep5.episodes[0].checks["frozen_frames"].status == "FAIL"
    assert rep5.episodes[0].checks["frozen_frames"].metrics["max_frozen_run"] >= 40


# =====================================================================
# 3. P1-5: Video double-align & save_wshard(aligned_ep) guard
# =====================================================================


def test_p1_5_video_double_align_preserves_invalid_minus_one():
    """P1-5: Chaining ep.align(...).align(...) preserves prior -1 entries without leaking frame 0."""
    pts = np.array([100, 200, 300, 400], dtype=np.int64)
    ep = Episode(
        id="ep_dbl",
        env_id="test",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS),
    )
    vid = encode_video_channel("cam", _make_mjpeg_frames(4), codec="mjpeg", fps=10.0, timestamps_ns=pts)
    vid.timestamps_ns = pts.copy()
    ep.observations["cam"] = vid

    v1 = ep.align(to=[0, 100, 200, 300, 400], policy="causal_nearest")
    assert list(v1.observations["cam"].aligned_frame_indices) == [-1, 0, 1, 2, 3]
    assert list(v1.observations["cam"].valid_mask) == [False, True, True, True, True]

    v2 = v1.align(to=[50, 150], policy="causal_nearest")
    assert list(v2.observations["cam"].aligned_frame_indices) == [-1, 0]
    assert list(v2.observations["cam"].valid_mask) == [False, True]


def test_p1_5_save_lazily_aligned_video_rejected(tmp_path: Path):
    """P1-5: save_wshard(aligned_ep) raises clear ValueError instead of writing corrupt shard."""
    pts = np.array([100, 200, 300, 400], dtype=np.int64)
    ep = Episode(
        id="ep_al_save",
        env_id="test",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS),
    )
    vid = encode_video_channel("cam", _make_mjpeg_frames(4), codec="mjpeg", fps=10.0, timestamps_ns=pts)
    vid.timestamps_ns = pts.copy()
    ep.observations["cam"] = vid

    aligned = ep.align(to=[0, 100, 200, 300, 400], policy="causal_nearest")
    assert aligned.length == 5
    with pytest.raises(ValueError, match="lazily-aligned video channel"):
        save_wshard(aligned, tmp_path / "bad_aligned.wshard")


# =====================================================================
# 4. P1-6 & P2-3: omen/uncert metadata roundtrip, hierarchical uncert,
#    compressed video rejection, LengthT=0 uniform overlay
# =====================================================================


def test_p1_6_omen_uncert_metadata_roundtrip_and_hierarchical_ids(tmp_path: Path):
    """P1-6: Preserve sampling_rate_hz/modality/content_type on omen/uncert & hierarchical ids."""
    ep = _make_simple_episode("ep_omen_meta", length=6)
    ep.omens["obs/rgb"] = {
        "wm_v1": Channel(
            name="omen/obs/rgb/wm_v1",
            dtype=DType.FLOAT32,
            shape=[3],
            data=np.ones((6, 3), dtype=np.float32),
            modality=Modality.PROPRIOCEPTION,
            sampling_rate_hz=25.0,
            content_type="application/x-wshard-omen",
        )
    }
    ep.uncerts["obs/rgb"] = {
        "wm_v1": {
            "std": Channel(
                name="uncert/obs/rgb/wm_v1/std",
                dtype=DType.FLOAT32,
                shape=[3],
                data=np.full((6, 3), 0.1, dtype=np.float32),
                modality=Modality.PROPRIOCEPTION,
                sampling_rate_hz=25.0,
                content_type="application/x-wshard-uncert",
            )
        }
    }

    p1 = tmp_path / "r1.wshard"
    p2 = tmp_path / "r2.wshard"
    save_wshard(ep, p1)
    id1 = verify_identity(p1)

    loaded = load_wshard(p1)
    om = loaded.omens["obs/rgb"]["wm_v1"]
    uc = loaded.uncerts["obs/rgb"]["wm_v1"]["std"]
    assert om.sampling_rate_hz == 25.0
    assert om.modality == Modality.PROPRIOCEPTION
    assert om.content_type == "application/x-wshard-omen"
    assert uc.sampling_rate_hz == 25.0
    assert uc.modality == Modality.PROPRIOCEPTION
    assert uc.content_type == "application/x-wshard-uncert"

    save_wshard(loaded, p2)
    id2 = verify_identity(p2)
    assert id1 == id2


def test_p1_6_reject_compressed_video_block_on_read(tmp_path: Path):
    """P1-6: Reject compressed ContentTypeVideo blocks on read (enforcing Spec §1.1)."""
    ep = _make_simple_episode("ep_cvis", length=4)
    ep.observations["cam"] = encode_video_channel("cam", _make_mjpeg_frames(4), codec="mjpeg", fps=30.0)
    p = tmp_path / "valid_vid.wshard"
    save_wshard(ep, p)
    raw = bytearray(p.read_bytes())

    # Find signal/cam index entry and forge compressed flag + zstd payload
    entry_count = struct.unpack_from("<I", raw, 12)[0]
    st_off = struct.unpack_from("<Q", raw, 16)[0]
    ds_off = struct.unpack_from("<Q", raw, 24)[0]
    st = bytes(raw[st_off:ds_off])

    patched_entry_off = None
    for i in range(entry_count):
        eo = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        n_off = struct.unpack_from("<I", raw, eo + 8)[0]
        n_len = struct.unpack_from("<H", raw, eo + 12)[0]
        name = st[n_off : n_off + n_len].decode("utf-8")
        if name == "signal/cam":
            patched_entry_off = eo
            break
    assert patched_entry_off is not None
    assert struct.unpack_from("<H", raw, patched_entry_off + 44)[0] == CONTENT_TYPE_VIDEO

    # Mark entry compressed with ZSTD flag
    struct.pack_into("<H", raw, patched_entry_off + 14, BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD)
    bad_p = tmp_path / "compressed_vid.wshard"
    bad_p.write_bytes(raw)

    with pytest.raises(ValueError, match="uncompressed"):
        load_wshard(bad_p)
    with pytest.raises(ValueError, match="uncompressed"):
        load_wshard(bad_p, channels=["cam"])


def test_p2_3_length_zero_uniform_overlay_allowed_and_emits_length(tmp_path: Path):
    """P2-3: Overlay with ep.length==0 and uniform omen channel validates, saves, and loads cleanly."""
    base = _make_simple_episode("ep_base", length=5)
    base_p = tmp_path / "base.wshard"
    save_wshard(base, base_p)
    base_id = episode_identity(base_p)

    ov = Episode(
        id="ep_base",
        env_id="test_env",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=30.0),
    )
    ov.omens["state"] = {
        "m1": Channel(
            name="omen/state/m1",
            dtype=DType.FLOAT32,
            shape=[2],
            data=np.ones((5, 2), dtype=np.float32),
        )
    }
    ov_p = tmp_path / "ov.wshard"
    save_overlay(ov, ov_p, parent_identity=base_id, overlay_kind="world_model")
    verify_identity(ov_p)

    merged = load_wshard(base_p, overlays=[ov_p])
    assert merged.omens["state"]["m1"].data.shape == (5, 2)


# =====================================================================
# 5. P1-7, P2-4, P2-5: MCAP TwistStamped/MultiArray/PL_CDR & LeRobot '/'
# =====================================================================


def test_p1_7_mcap_json_twist_stamped():
    """P1-7: Standard ROS2 JSON geometry_msgs/msg/TwistStamped decodes twist.linear/angular."""
    msg = {
        "header": {"stamp": {"sec": 1, "nanosec": 0}, "frame_id": "base_link"},
        "twist": {
            "linear": {"x": 1.0, "y": 2.0, "z": 3.0},
            "angular": {"x": 0.1, "y": 0.2, "z": 0.3},
        },
    }
    dec = _decode_json_value(msg, "geometry_msgs/msg/TwistStamped", forced_event=False)
    np.testing.assert_allclose(dec.array, [1.0, 2.0, 3.0, 0.1, 0.2, 0.3])


def test_p2_4_mcap_cdr_multiarray_data_offset_and_reject_pl_cdr():
    """P2-4: CDR Float32/Float64MultiArray honors layout.data_offset; PL_CDR is rejected."""
    w = CdrWriter(little_endian=True)
    # MultiArrayLayout: dim=[{label="x", size=2, stride=2}], data_offset=1
    w.write_u32(1)
    w.write_string("x")
    w.write_u32(2)
    w.write_u32(2)
    w.write_u32(1)  # data_offset = 1
    w.write_u32(3)  # 3 elements total: [999.0, 1.0, 2.0]
    w.write_f32_array([999.0, 1.0, 2.0])
    dec32 = _decode_cdr_message(w.to_bytes(), "std_msgs/msg/Float32MultiArray")
    np.testing.assert_allclose(dec32.array, [1.0, 2.0])

    # Float64MultiArray with data_offset=2
    w64 = CdrWriter(little_endian=True)
    w64.write_u32(1)
    w64.write_string("y")
    w64.write_u32(2)
    w64.write_u32(2)
    w64.write_u32(2)  # data_offset = 2
    w64.write_u32(4)
    w64.write_f64_array([100.0, 200.0, 3.0, 4.0])
    dec64 = _decode_cdr_message(w64.to_bytes(), "std_msgs/msg/Float64MultiArray")
    np.testing.assert_allclose(dec64.array, [3.0, 4.0])

    # Reject PL_CDR_BE (0x0002) and PL_CDR_LE (0x0003)
    for encap in (b"\x00\x02\x00\x00", b"\x00\x03\x00\x00"):
        with pytest.raises(ValueError, match="Unsupported CDR encapsulation"):
            _decode_cdr_message(encap + b"\x00" * 16, "std_msgs/msg/String")


def test_p2_5_lerobot_slash_feature_key_roundtrip(tmp_path: Path):
    """P2-5: LeRobot feature key containing '/' uses channel_id(key) consistently on write & read."""
    key = "observation.cam/front"
    assert channel_id(key) == "cam/front"

    meta_dir = tmp_path / "src" / "meta"
    meta_dir.mkdir(parents=True)
    info = {
        "fps": 10.0,
        "total_episodes": 1,
        "total_frames": 3,
        "features": {
            key: {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    meta = LocalLeRobotMeta(
        fps=10.0,
        total_episodes=1,
        total_frames=3,
        features=info["features"],
        episodes=[{"episode_index": 0, "dataset_from_index": 0, "dataset_to_index": 3}],
    )

    class _FakeLeRobotDS:
        def __init__(self):
            self.root = tmp_path / "src"
            self.meta = meta

        def __len__(self) -> int:
            return 3

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            return {
                key: np.array([float(idx), float(idx + 1)], dtype=np.float32),
                "action": np.array([float(idx)], dtype=np.float32),
            }

    out_root = tmp_path / "out_ws"
    written = convert_dataset("test/slash_repo", out_root, dataset=_FakeLeRobotDS())
    assert len(written) == 1

    ep = load_wshard(written[0])
    assert "cam/front" in ep.observations
    np.testing.assert_allclose(ep.observations["cam/front"].data[2], [2.0, 3.0])

    reader = WShardDatasetReader(meta=meta, root=out_root)
    item = reader[2]
    np.testing.assert_allclose(item[key], [2.0, 3.0])
