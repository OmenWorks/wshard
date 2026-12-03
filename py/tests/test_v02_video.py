"""Comprehensive tests for W-SHARD Robotics v0.2 Pillar 1: Opaque Keyframe-Indexed Video."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import numpy as np
import pytest

from wshard import (
    CONTENT_TYPE_BLOB,
    CONTENT_TYPE_VIDEO,
    Channel,
    CompressionType,
    DType,
    Episode,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_GOP_BYTES,
    MAX_VIDEO_PACKET_BYTES,
    MAX_VIDEO_PACKET_GAP_BYTES,
    Modality,
    SHARD_FLAG_HAS_CONTENT_TYPES,
    VIDEO_FLAG_KEYFRAME,
    VIDEO_INDEX_HEADER_SIZE,
    VIDEO_INDEX_MAGIC,
    VIDEO_INDEX_RECORD_SIZE,
    VIDEO_INDEX_VERSION,
    VideoFrameEntry,
    VideoIndex,
    VideoMeta,
    decode_video_frames,
    encode_video_channel,
    episode_identity,
    load_wshard,
    read_video_frames,
    save_wshard,
    verify_identity,
)
from wshard.compress import BLOCK_FLAG_COMPRESSED
from wshard.wshard import (
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    _parse_and_validate_entries,
    _parse_and_validate_header,
    _read_blocks,
)

PUSHT_EP0 = Path("/home/omen/wsrl-lab/pusht-wshard/wshard/episode_000000.wshard")


def _synthetic_moving_frames(T: int, H: int = 64, W: int = 64) -> np.ndarray:
    """Generate smooth synthetic RGB frames with a distinct moving square per frame."""
    frames = np.zeros((T, H, W, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for t in range(T):
        # Smooth background gradient + moving bright square (unique per t)
        frames[t, :, :, 0] = ((xx * 3 + t * 2) % 256).astype(np.uint8)
        frames[t, :, :, 1] = ((yy * 3) % 256).astype(np.uint8)
        frames[t, :, :, 2] = (t * 5) % 256
        cx = 8 + (t * 2) % max(1, W - 24)
        cy = 8 + (t * 3) % max(1, H - 24)
        frames[t, cy : cy + 16, cx : cx + 16, :] = [240, 220, 40]
    return frames


def _psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return 100.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


class CountingRangeReader:
    """RangeReader wrapping a local file that records exact read ranges & byte counts."""

    def __init__(self, path: Path) -> None:
        self._data = path.read_bytes()
        self.ranges: list[tuple[int, int]] = []
        self.bytes_read: int = 0

    def size(self) -> int:
        return len(self._data)

    def read_range(self, offset: int, length: int) -> bytes:
        assert 0 <= offset <= len(self._data)
        assert 0 <= length <= len(self._data) - offset
        self.ranges.append((offset, length))
        self.bytes_read += length
        return self._data[offset : offset + length]


def test_v01_vs_v02_version_and_content_type_flags(tmp_path):
    """Strict §0.1 rule: v0.1 episodes emit version '0.1' and 0 content types;
    video episodes emit version '0.2', SHARD_FLAG_HAS_CONTENT_TYPES, and uncompressed video/index."""
    # Pure v0.1 episode
    ep_v1 = Episode(id="v1_ep", length=10)
    ep_v1.observations["state"] = Channel(
        name="state",
        dtype=DType.FLOAT32,
        shape=[2],
        data=np.zeros((10, 2), dtype=np.float32),
    )
    p1 = tmp_path / "v1.wshard"
    save_wshard(ep_v1, p1, compression=CompressionType.ZSTD)
    raw1 = p1.read_bytes()
    hdr1 = _parse_and_validate_header(raw1[:HEADER_SIZE], len(raw1))
    assert (hdr1["flags"] & SHARD_FLAG_HAS_CONTENT_TYPES) == 0
    b1 = _read_blocks(raw1)
    assert json.loads(b1["meta/wshard"])["version"] == "0.1"

    # v0.2 video episode (even with ZSTD requested, signal/<cam> & index/<cam> MUST stay NONE)
    frames = _synthetic_moving_frames(20, 64, 64)
    vid_ch = encode_video_channel("cam_front", frames, codec="h264", fps=30.0, gop_size=10)
    ep_v2 = Episode(id="v2_ep", length=20)
    ep_v2.observations["cam_front"] = vid_ch
    p2 = tmp_path / "v2.wshard"
    save_wshard(ep_v2, p2, compression=CompressionType.ZSTD)

    raw2 = p2.read_bytes()
    hdr2 = _parse_and_validate_header(raw2[:HEADER_SIZE], len(raw2))
    assert (hdr2["flags"] & SHARD_FLAG_HAS_CONTENT_TYPES) != 0

    idx_end = HEADER_SIZE + hdr2["entry_count"] * INDEX_ENTRY_SIZE
    entries = dict(
        _parse_and_validate_entries(
            raw2[HEADER_SIZE:idx_end],
            raw2[hdr2["string_table_offset"] : hdr2["data_section_offset"]],
            hdr2,
            len(raw2),
        )
    )
    assert entries["signal/cam_front"]["content_type"] == CONTENT_TYPE_VIDEO
    assert entries["index/cam_front"]["content_type"] == CONTENT_TYPE_BLOB
    assert (entries["signal/cam_front"]["flags"] & BLOCK_FLAG_COMPRESSED) == 0
    assert entries["signal/cam_front"]["disk_size"] == entries["signal/cam_front"]["orig_size"]
    assert (entries["index/cam_front"]["flags"] & BLOCK_FLAG_COMPRESSED) == 0

    b2 = _read_blocks(raw2)
    assert json.loads(b2["meta/wshard"])["version"] == "0.2"
    ident = json.loads(b2["meta/identity"])
    assert "signal/cam_front" in ident["entries"]
    assert "index/cam_front" in ident["entries"]
    assert verify_identity(p2) == episode_identity(p2)


@pytest.mark.parametrize("codec", ["h264", "mjpeg"])
def test_video_encode_roundtrip_and_order_preservation(tmp_path, codec):
    T = 45
    frames = _synthetic_moving_frames(T, 64, 64)
    gop = 15 if codec == "h264" else 1
    ch = encode_video_channel("cam", frames, codec=codec, fps=30.0, gop_size=gop, crf=20)
    assert ch.is_video
    assert ch.length == T
    assert ch.modality == Modality.VIDEO
    assert ch.data.ndim == 1 and ch.data.dtype == np.uint8
    assert ch.video is not None and ch.video.codec == codec
    assert ch.video_index is not None and len(ch.video_index.entries) == T

    ep = Episode(id=f"vid_{codec}", length=T)
    ep.observations["cam"] = ch
    path_none = tmp_path / f"{codec}_none.wshard"
    path_zstd = tmp_path / f"{codec}_zstd.wshard"
    save_wshard(ep, path_none, compression=CompressionType.NONE)
    save_wshard(ep, path_zstd, compression=CompressionType.ZSTD)

    # Identity is invariant across compression settings
    id_none = verify_identity(path_none)
    id_zstd = verify_identity(path_zstd)
    assert id_none == id_zstd

    # Load does not eagerly decode frames
    loaded = load_wshard(path_zstd)
    lch = loaded.observations["cam"]
    assert lch.is_video
    assert lch.length == T
    assert lch.data.ndim == 1 and lch.data.dtype == np.uint8

    # Full decode quality check
    all_dec = decode_video_frames(lch)
    assert all_dec.shape == (T, 64, 64, 3)
    assert all_dec.dtype == np.uint8
    assert _psnr_db(frames, all_dec) > 28.0

    # Arbitrary order + duplicates + empty list
    query = [44, 0, 17, 17, 3, 29, 0]
    sub = decode_video_frames(lch, query)
    assert sub.shape == (len(query), 64, 64, 3)
    for pos, q in enumerate(query):
        np.testing.assert_array_equal(sub[pos], all_dec[q])

    empty = decode_video_frames(lch, [])
    assert empty.shape == (0, 64, 64, 3)
    assert empty.dtype == np.uint8


def test_seek_only_read_video_frames_reads_small_fraction(tmp_path):
    """Seek-only GOP reader must read < 20% of a 10-GOP video block for a single frame."""
    T = 300
    gop = 30
    frames = _synthetic_moving_frames(T, 64, 64)
    ch = encode_video_channel("cam_front", frames, codec="h264", fps=30.0, gop_size=gop, crf=23)
    ep = Episode(id="seek_test", length=T)
    ep.observations["cam_front"] = ch
    path = tmp_path / "seek_300.wshard"
    save_wshard(ep, path, compression=CompressionType.ZSTD)

    video_block_bytes = int(ch.data.nbytes)
    assert video_block_bytes > 0

    # Local path seek-only read
    local_out = read_video_frames(path, "cam_front", [137, 137, 2])
    expected = decode_video_frames(ch, [137, 137, 2])
    np.testing.assert_array_equal(local_out, expected)

    # Counting RangeReader for single frame in GOP 4 (frames 120..149)
    reader = CountingRangeReader(path)
    single_out = read_video_frames(reader, "cam_front", [135])
    np.testing.assert_array_equal(single_out, decode_video_frames(ch, [135]))

    # Compute bytes read specifically from signal/cam_front
    raw = path.read_bytes()
    hdr = _parse_and_validate_header(raw[:HEADER_SIZE], len(raw))
    idx_end = HEADER_SIZE + hdr["entry_count"] * INDEX_ENTRY_SIZE
    entries = dict(
        _parse_and_validate_entries(
            raw[HEADER_SIZE:idx_end],
            raw[hdr["string_table_offset"] : hdr["data_section_offset"]],
            hdr,
            len(raw),
        )
    )
    sig_off = int(entries["signal/cam_front"]["data_offset"])
    sig_end = sig_off + int(entries["signal/cam_front"]["disk_size"])
    video_bytes_fetched = sum(
        length
        for off, length in reader.ranges
        if off >= sig_off and off + length <= sig_end
    )
    assert video_bytes_fetched > 0
    assert video_bytes_fetched < 0.20 * video_block_bytes, (
        f"Expected <20% of video block read, got {video_bytes_fetched}/{video_block_bytes}"
    )

    # verify_full_block=True detects bitstream tampering
    tampered = bytearray(raw)
    tampered[sig_off + 10] ^= 0xFF
    bad_path = tmp_path / "tampered.wshard"
    bad_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        read_video_frames(bad_path, "cam_front", [0], verify_full_block=True)
    with pytest.raises(ValueError):
        verify_identity(bad_path)

    # verify_full_block=False STILL verifies index/<cam> CRC32C
    idx_off = int(entries["index/cam_front"]["data_offset"])
    tampered_idx = bytearray(raw)
    tampered_idx[idx_off + 20] ^= 0xFF
    bad_idx_path = tmp_path / "tampered_idx.wshard"
    bad_idx_path.write_bytes(bytes(tampered_idx))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        read_video_frames(bad_idx_path, "cam_front", [0], verify_full_block=False)


def test_av1_encode_and_cold_gop_decode_if_available(tmp_path):
    av = pytest.importorskip("av")
    if "libsvtav1" not in av.codecs_available and "libaom-av1" not in av.codecs_available:
        pytest.skip("No AV1 encoder available in PyAV")
    frames = _synthetic_moving_frames(12, 64, 64)
    ch = encode_video_channel("cam_av1", frames, codec="av1", fps=30.0, gop_size=6, crf=30)
    ep = Episode(id="av1_ep", length=12)
    ep.observations["cam_av1"] = ch
    p = tmp_path / "av1.wshard"
    save_wshard(ep, p)
    assert verify_identity(p) == episode_identity(p)
    dec = read_video_frames(p, "cam_av1", [8, 0, 8])
    assert dec.shape == (3, 64, 64, 3)
    np.testing.assert_array_equal(dec[0], dec[2])
    assert _psnr_db(frames[[8, 0, 8]], dec) > 25.0


@pytest.mark.skipif(not PUSHT_EP0.is_file(), reason="Real PushT episode not present")
def test_real_pusht_video_psnr_and_compression_ratio(tmp_path):
    """Encode real PushT RGB frames to H.264 video channel and verify PSNR + size."""
    src = load_wshard(PUSHT_EP0)
    raw_frames = src.observations["image"].data  # uint8[161, 96, 96, 3]
    T = raw_frames.shape[0]
    raw_bytes = raw_frames.nbytes

    vid_ch = encode_video_channel(
        "image", raw_frames, codec="h264", fps=10.0, gop_size=30, crf=23
    )
    assert vid_ch.data.nbytes < 0.15 * raw_bytes, (
        f"Expected strong H.264 compression on PushT, got {vid_ch.data.nbytes}/{raw_bytes}"
    )

    ep = Episode(id="pusht_h264", length=T)
    ep.observations["image"] = vid_ch
    out_path = tmp_path / "pusht_h264.wshard"
    save_wshard(ep, out_path, compression=CompressionType.ZSTD)
    assert verify_identity(out_path) == episode_identity(out_path)

    dec_all = decode_video_frames(load_wshard(out_path).observations["image"])
    psnr = _psnr_db(raw_frames, dec_all)
    assert psnr > 30.0, f"Expected PSNR > 30 dB on PushT, got {psnr:.2f} dB"

    # Seek-only read matches in-memory decode bit-for-bit
    q = [0, 29, 30, T - 1]
    np.testing.assert_array_equal(read_video_frames(out_path, "image", q), dec_all[q])


def test_wvid_security_fuzz():
    """Fail-closed WVID binary parser & validator fuzz tests (§1.4)."""
    valid_entries = [
        VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, 100),
        VideoFrameEntry(1, 0, 33_333_333, 100, 80),
        VideoFrameEntry(2, 0, 66_666_667, 180 + MAX_VIDEO_PACKET_GAP_BYTES, 90),
    ]
    valid_idx = VideoIndex(entries=valid_entries)
    good_bytes = valid_idx.to_bytes()
    assert len(good_bytes) == VIDEO_INDEX_HEADER_SIZE + 3 * VIDEO_INDEX_RECORD_SIZE
    parsed = VideoIndex.from_bytes(good_bytes, bitstream_len=1000)
    assert parsed.entries == valid_entries
    assert parsed.enclosing_gop(2) == (0, 0, 180 + MAX_VIDEO_PACKET_GAP_BYTES + 90)

    # 1. Bad magic
    bad = bytearray(good_bytes)
    bad[0:4] = b"NOPE"
    with pytest.raises(ValueError, match="magic"):
        VideoIndex.from_bytes(bytes(bad))

    # 2. Bad version
    bad = bytearray(good_bytes)
    struct.pack_into("<H", bad, 4, 2)
    with pytest.raises(ValueError, match="version"):
        VideoIndex.from_bytes(bytes(bad))

    # 3. Bad entry_size
    bad = bytearray(good_bytes)
    struct.pack_into("<H", bad, 6, 16)
    with pytest.raises(ValueError, match="entry_size"):
        VideoIndex.from_bytes(bytes(bad))

    # 4. Non-zero header flags
    bad = bytearray(good_bytes)
    struct.pack_into("<I", bad, 12, 1)
    with pytest.raises(ValueError, match="flags"):
        VideoIndex.from_bytes(bytes(bad))

    # 5. Truncated / trailing bytes
    with pytest.raises(ValueError):
        VideoIndex.from_bytes(good_bytes[:-1])
    with pytest.raises(ValueError):
        VideoIndex.from_bytes(good_bytes + b"\x00")

    # 6. Non-zero record reserved field
    bad = bytearray(good_bytes)
    struct.pack_into("<I", bad, VIDEO_INDEX_HEADER_SIZE + 28, 1)
    with pytest.raises(ValueError, match="reserved"):
        VideoIndex.from_bytes(bytes(bad))

    # 7. Non-keyframe frame 0
    with pytest.raises(ValueError, match="KEYFRAME"):
        VideoIndex(entries=[VideoFrameEntry(0, 0, 0, 0, 50)]).to_bytes()

    # 8. Reserved flag bit in record
    with pytest.raises(ValueError, match="reserved flag"):
        VideoIndex(entries=[VideoFrameEntry(0, 0x3, 0, 0, 50)]).to_bytes()

    # 9. Non-monotonic pts_ns
    with pytest.raises(ValueError, match="pts_ns"):
        VideoIndex(
            entries=[
                VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 100, 0, 50),
                VideoFrameEntry(1, 0, 99, 50, 50),
            ]
        ).to_bytes()

    # 10. Overlapping byte_offset
    with pytest.raises(ValueError, match="overlapping"):
        VideoIndex(
            entries=[
                VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, 50),
                VideoFrameEntry(1, 0, 10, 49, 50),
            ]
        ).to_bytes()

    # 11. Inter-packet gap > MAX_VIDEO_PACKET_GAP_BYTES (64B)
    with pytest.raises(ValueError, match="gap"):
        VideoIndex(
            entries=[
                VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, 50),
                VideoFrameEntry(1, 0, 10, 50 + MAX_VIDEO_PACKET_GAP_BYTES + 1, 50),
            ]
        ).to_bytes()

    # 12. Packet byte_len > MAX_VIDEO_PACKET_BYTES
    with pytest.raises(ValueError, match="MAX_VIDEO_PACKET_BYTES"):
        VideoIndex(
            entries=[
                VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, MAX_VIDEO_PACKET_BYTES + 1)
            ]
        ).to_bytes()

    # 13. GOP span > MAX_VIDEO_GOP_BYTES (256 MiB) using 5 packets of 60 MiB each
    pkt = 60 * 1024 * 1024
    big_gop_entries = [
        VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, pkt),
        VideoFrameEntry(1, 0, 1, pkt, pkt),
        VideoFrameEntry(2, 0, 2, 2 * pkt, pkt),
        VideoFrameEntry(3, 0, 3, 3 * pkt, pkt),
        VideoFrameEntry(4, 0, 4, 4 * pkt, pkt),  # 300 MiB > 256 MiB
    ]
    with pytest.raises(ValueError, match="MAX_VIDEO_GOP_BYTES"):
        VideoIndex(entries=big_gop_entries).to_bytes()

    # 14. Out-of-bounds against bitstream_len
    with pytest.raises(ValueError, match="bitstream_len"):
        VideoIndex.from_bytes(good_bytes, bitstream_len=100)


def test_odd_dimensions_rejected_for_h264_yuv420p_allowed_for_mjpeg():
    odd = np.zeros((4, 33, 35, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="even width and height"):
        encode_video_channel("cam", odd, codec="h264", pix_fmt="yuv420p")
    ch_mj = encode_video_channel("cam", odd, codec="mjpeg")
    dec = decode_video_frames(ch_mj)
    assert dec.shape == (4, 33, 35, 3)


def test_unsupported_meta_wshard_version_rejected(tmp_path):
    """Readers accept '0.1' and '0.2' and reject unrecognized versions."""
    ep = Episode(id="ver_check", length=4)
    ep.observations["s"] = Channel(
        name="s", dtype=DType.FLOAT32, shape=[1], data=np.zeros((4, 1), dtype=np.float32)
    )
    p = tmp_path / "ok.wshard"
    save_wshard(ep, p)
    raw = p.read_bytes()
    # Patch version "0.1" -> "9.9" inside meta/wshard block and recompute its CRC32C
    idx = raw.index(b'"version":"0.1"')
    patched = bytearray(raw)
    patched[idx : idx + len(b'"version":"0.1"')] = b'"version":"9.9"'
    # Recompute CRC for meta/wshard entry
    hdr = _parse_and_validate_header(bytes(patched[:HEADER_SIZE]), len(patched))
    idx_end = HEADER_SIZE + hdr["entry_count"] * INDEX_ENTRY_SIZE
    entries = _parse_and_validate_entries(
        bytes(patched[HEADER_SIZE:idx_end]),
        bytes(patched[hdr["string_table_offset"] : hdr["data_section_offset"]]),
        hdr,
        len(patched),
    )
    from wshard.wshard import compute_crc32

    for i, (name, e) in enumerate(entries):
        if name == "meta/wshard":
            off = int(e["data_offset"])
            sz = int(e["disk_size"])
            crc = compute_crc32(bytes(patched[off : off + sz]))
            struct.pack_into("<I", patched, HEADER_SIZE + i * INDEX_ENTRY_SIZE + 40, crc)
    bad_p = tmp_path / "bad_ver.wshard"
    bad_p.write_bytes(bytes(patched))
    with pytest.raises(ValueError, match="Unsupported meta/wshard version"):
        load_wshard(bad_p)


def test_v03_decoder_pool_color_range_isolation_and_sps_tamper_fail_closed(tmp_path):
    """v0.3 (Carbon P0-1): decoder pool must NOT bleed yuvj420p color range into yuv420p
    and must NOT accept corrupt SPS-less H.264 IDR frames using stale pooled SPS/PPS."""
    import av
    from wshard.video import clear_video_decoder_pool, _decode_gop_run

    clear_video_decoder_pool()
    H, W = 64, 64
    frames_full = np.full((6, H, W, 3), 180, dtype=np.uint8)
    frames_lim = np.full((6, H, W, 3), 180, dtype=np.uint8)

    ch_full = encode_video_channel(
        "cam_full", frames_full, codec="h264", fps=10.0, gop_size=3, crf=20, pix_fmt="yuvj420p"
    )
    ch_lim = encode_video_channel(
        "cam_lim", frames_lim, codec="h264", fps=10.0, gop_size=3, crf=20, pix_fmt="yuv420p"
    )

    ref_lim = decode_video_frames(ch_lim, [0, 2, 4], use_decoder_pool=False)
    # Warm pool with yuvj420p FIRST, then decode yuv420p on pooled path
    _ = decode_video_frames(ch_full, [0, 2, 4], use_decoder_pool=True)
    got_lim = decode_video_frames(ch_lim, [0, 2, 4], use_decoder_pool=True)
    np.testing.assert_array_equal(got_lim, ref_lim)

    # Corrupt SPS-less H.264 IDR packet (no codec_config_b64, no inline SPS/PPS).
    # Must fail closed even though pool has warm valid H.264 decoders!
    bs = ch_lim.data.tobytes()
    rec0 = ch_lim.video_index.entries[0]
    pkt0 = bs[rec0.byte_offset : rec0.byte_offset + rec0.byte_len]
    idr_pos = pkt0.find(b"\x00\x00\x00\x01\x65")
    if idr_pos < 0:
        idr_pos = pkt0.find(b"\x00\x00\x01\x65")
    assert idr_pos >= 0
    corrupt_idr = pkt0[idr_pos:]
    bad_entry = VideoFrameEntry(
        frame_idx=0, flags=VIDEO_FLAG_KEYFRAME, pts_ns=0, byte_offset=0, byte_len=len(corrupt_idr)
    )
    av_err = getattr(av, "FFmpegError", getattr(av, "AVError", Exception))
    with pytest.raises((av_err, RuntimeError, ValueError)):
        _decode_gop_run(
            "h264",
            W,
            H,
            [bad_entry],
            corrupt_idr,
            0,
            0,
            [0],
            pix_fmt="yuv420p",
            codec_config_b64=None,
            use_decoder_pool=True,
        )

    clear_video_decoder_pool()


def test_v03_standalone_read_video_frames_coalesced_3rtt(tmp_path):
    """v0.3: standalone read_video_frames coalesces header+index+st and meta/channels+index
    into <= 3 Range-GETs total on a single-GOP seek (down from 6)."""
    T, H, W = 20, 64, 64
    frames = np.zeros((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        frames[t, :, :, 0] = (t * 11) % 256
    ep = Episode(id="standalone_3rtt", length=T)
    ep.observations["cam"] = encode_video_channel(
        "cam", frames, codec="h264", fps=20.0, gop_size=10, crf=22
    )
    p = tmp_path / "standalone.wshard"
    save_wshard(ep, p)
    raw = p.read_bytes()

    class _CountingRR:
        def __init__(self, buf: bytes):
            self._buf = buf
            self.calls = 0

        def size(self) -> int:
            return len(self._buf)

        def read_range(self, offset: int, length: int) -> bytes:
            self.calls += 1
            return self._buf[offset : offset + length]

    rr = _CountingRR(raw)
    got = read_video_frames(rr, "cam", [15])
    assert got.shape == (1, H, W, 3)
    assert rr.calls <= 3
    ref = decode_video_frames(ep.observations["cam"], [15], use_decoder_pool=False)
    np.testing.assert_array_equal(got, ref)

    # Also verify "signal/cam" prefix works identically to bare "cam"
    got_prefixed = read_video_frames(p, "signal/cam", [15])
    np.testing.assert_array_equal(got_prefixed, ref)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX os.fork required")
def test_v03_decoder_pool_real_posix_fork_no_deadlock_or_sigsegv(tmp_path):
    """Carbon P0-1 regression: warming the PyAV decoder pool in the parent with
    decoder_threads=4 (both H.264 and AV1) and then calling real os.fork() MUST
    NOT deadlock or SIGSEGV in the child process."""
    from wshard import clear_video_decoder_pool

    T, H, W = 16, 64, 64
    frames = np.zeros((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        frames[t, :, :, 0] = (t * 15) % 256
        frames[t, :, :, 1] = ((t * 7) + 40) % 256

    for codec in ("h264", "av1"):
        ep = Episode(id=f"fork_{codec}", length=T)
        ep.observations["cam"] = encode_video_channel(
            "cam", frames, codec=codec, fps=20.0, gop_size=8, crf=23
        )
        p = tmp_path / f"fork_{codec}.wshard"
        save_wshard(ep, p)
        ref = decode_video_frames(ep.observations["cam"], [3], use_decoder_pool=False)

        # Warm the parent thread's pool with multi-threaded FFmpeg/libdav1d context
        _ = read_video_frames(p, "cam", [0, 2], decoder_threads=4)

        pid = os.fork()
        if pid == 0:
            try:
                child_got = read_video_frames(p, "cam", [3], decoder_threads=1)
                ok = bool(np.array_equal(child_got, ref))
                os._exit(0 if ok else 2)
            except BaseException:
                os._exit(3)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status), f"{codec} child crashed with signal {os.WTERMSIG(status)}"
        assert os.WEXITSTATUS(status) == 0, f"{codec} child exited with {os.WEXITSTATUS(status)}"

    clear_video_decoder_pool()
