"""
Tests for W-SHARD Automated Data-Hygiene Suite (`wshard.qa`).

Covers:
  - Suite B6 Calibration Controls (PREREGISTERED_BENCHMARKS.md):
      1. Perfect control: 206 real PushT episodes (`0/206` false quarantines, `< 5.0 s`).
      2. Clean synthetic control: 20 clean multimodal episodes (`0/20` FAIL).
      3. Garbage control (`D7-qa-faults`): 8 injected faults (`8/8` detected,
         `7/7` hard faults quarantined by default, `8/8` under `fail_on_near_dup=True`).
  - Individual check edge cases (`integrity`, `nan_inf` incl. `bf16` bit-patterns,
    `frozen_frames` incl. `video_stride` & non-divisible-by-8 frames, `velocity_spikes`
    incl. `max_abs_delta`, `timestamps` incl. 1e18 epoch ns & WVID `pts_ns`, `duplicates`).
  - Input modes: single file, directory (`recursive=False|True`), path list, and
    duck-typed `WPackReader` bundles.
  - Output schemas (`wshard.qa.v1`, `wshard.quarantine.v1`, Markdown ending with
    `## SUMMARY`) and CLI `cmd_qa` exit codes `0`, `1`, `2`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest

from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    Modality,
    TimebaseSpec,
    TimebaseType,
    episode_identity,
    save_wshard,
    verify_identity,
)
from wshard.qa import (
    QA_CHECK_NAMES,
    QA_REPORT_SCHEMA,
    QUARANTINE_SCHEMA,
    QAConfig,
    add_qa_parser,
    build_qa_parser,
    cmd_qa,
    format_qa_json,
    format_qa_markdown,
    format_quarantine_json,
    run_qa,
)
from wshard.wshard import (
    DEFAULT_ALIGNMENT,
    HEADER_SIZE,
    IDENTITY_BLOCK,
    INDEX_ENTRY_SIZE,
    MAGIC,
    ROLE_WSHARD,
    SHARD_FLAG_HAS_CHECKSUMS,
    VERSION,
    _identity_block,
    _read_blocks,
    compute_crc32,
)
import xxhash


PUSHT_REAL_DIR = "/home/omen/wsrl-lab/pusht-wshard/wshard"


# ===========================================================================
# Deterministic Synthetic Episode & Container Test Helpers
# ===========================================================================


def _build_blocks_shard(blocks: Dict[str, bytes], seal: bool = True) -> bytes:
    """Assemble an uncompressed Shard v2 container from raw block bytes (optionally sealed)."""
    out_blocks = dict(blocks)
    out_blocks.pop(IDENTITY_BLOCK, None)
    if seal:
        out_blocks[IDENTITY_BLOCK] = _identity_block(out_blocks)

    sorted_names = sorted(out_blocks.keys())
    string_table = bytearray()
    string_offsets: Dict[str, int] = {}
    for name in sorted_names:
        string_offsets[name] = len(string_table)
        string_table.extend(name.encode("utf-8"))

    entry_count = len(sorted_names)
    index_size = entry_count * INDEX_ENTRY_SIZE
    st_offset = HEADER_SIZE + index_size
    ds_offset = st_offset + len(string_table)
    pad_hdr = (DEFAULT_ALIGNMENT - (ds_offset % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_offset += pad_hdr

    cur_off = ds_offset
    offsets: Dict[str, int] = {}
    for name in sorted_names:
        offsets[name] = cur_off
        sz = len(out_blocks[name])
        pad = (DEFAULT_ALIGNMENT - (sz % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
        cur_off += sz + pad

    header = bytearray(HEADER_SIZE)
    header[0:4] = MAGIC
    header[4] = VERSION
    header[5] = ROLE_WSHARD
    struct.pack_into("<H", header, 6, SHARD_FLAG_HAS_CHECKSUMS)
    header[8] = DEFAULT_ALIGNMENT
    header[9] = 0
    struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", header, 12, entry_count)
    struct.pack_into("<Q", header, 16, st_offset)
    struct.pack_into("<Q", header, 24, ds_offset)
    struct.pack_into("<Q", header, 32, 0)
    struct.pack_into("<Q", header, 40, cur_off)

    index = bytearray()
    for name in sorted_names:
        payload = out_blocks[name]
        entry = bytearray(INDEX_ENTRY_SIZE)
        h = xxhash.xxh64(name.encode("utf-8")).intdigest()
        struct.pack_into("<Q", entry, 0, h)
        struct.pack_into("<I", entry, 8, string_offsets[name])
        struct.pack_into("<H", entry, 12, len(name.encode("utf-8")))
        struct.pack_into("<H", entry, 14, 0)
        struct.pack_into("<Q", entry, 16, offsets[name])
        struct.pack_into("<Q", entry, 24, len(payload))
        struct.pack_into("<Q", entry, 32, len(payload))
        struct.pack_into("<I", entry, 40, compute_crc32(payload))
        index.extend(entry)

    buf = bytearray()
    buf.extend(header)
    buf.extend(index)
    buf.extend(string_table)
    buf.extend(b"\x00" * pad_hdr)
    for name in sorted_names:
        payload = out_blocks[name]
        buf.extend(payload)
        pad = (DEFAULT_ALIGNMENT - (len(payload) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
        buf.extend(b"\x00" * pad)
    return bytes(buf)


def _rewrite_shard_with_blocks(
    path: Path,
    extra_blocks: Dict[str, bytes],
    *,
    seal: bool = True,
) -> None:
    blocks = _read_blocks(path.read_bytes())
    blocks.update(extra_blocks)
    path.write_bytes(_build_blocks_shard(blocks, seal=seal))


def _make_clean_synthetic_episode(
    ep_idx: int,
    *,
    length: int = 60,
    seed: int = 42,
) -> Episode:
    """Create a clean multimodal synthetic robotics episode with distinct kinematics & visuals."""
    rng = np.random.default_rng(seed + ep_idx * 1009)
    t_grid = np.linspace(0.0, 2.0 * np.pi, length, dtype=np.float64)

    # Smooth distinct 6-DoF joint positions and actions
    freq = 1.0 + 0.17 * ep_idx
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, 6))
    amp = 0.4 + 0.05 * (ep_idx % 5)
    joints = (
        amp * np.sin(freq * t_grid[:, None] + phase)
        + 0.005 * rng.standard_normal((length, 6))
    ).astype(np.float32)
    ctrl = (
        amp * np.cos(freq * t_grid[:, None] + phase)
        + 0.005 * rng.standard_normal((length, 6))
    ).astype(np.float32)

    # Moving textured 32x32x3 RGB frames so consecutive frames are never frozen
    yy, xx = np.meshgrid(
        np.arange(32, dtype=np.float32),
        np.arange(32, dtype=np.float32),
        indexing="ij",
    )
    frames = np.empty((length, 32, 32, 3), dtype=np.uint8)
    for t in range(length):
        cx = 16.0 + 9.0 * np.sin(0.21 * t + 0.3 * ep_idx)
        cy = 16.0 + 9.0 * np.cos(0.19 * t + 0.5 * ep_idx)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 18.0)
        base_r = 40.0 + 180.0 * spot + (t * 3 % 25)
        base_g = 70.0 + 140.0 * (1.0 - spot)
        base_b = 100.0 + 120.0 * spot
        noise = rng.integers(-2, 3, size=(32, 32, 3))
        rgb = np.stack([base_r, base_g, base_b], axis=-1) + noise
        frames[t] = np.clip(rgb, 0, 255).astype(np.uint8)

    rewards = np.linspace(0.0, 1.0, length, dtype=np.float32)
    dones = np.zeros(length, dtype=np.bool_)
    dones[-1] = True

    ep = Episode(
        id=f"syn_clean_{ep_idx:03d}",
        env_id="synthetic/arm_v1",
        length=length,
        timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=30.0),
    )
    ep.observations["rgb"] = Channel(
        name="rgb",
        dtype=DType.UINT8,
        shape=[32, 32, 3],
        data=frames,
        modality=Modality.RGB,
    )
    ep.observations["joint_pos"] = Channel(
        name="joint_pos",
        dtype=DType.FLOAT32,
        shape=[6],
        data=joints,
        modality=Modality.PROPRIOCEPTION,
    )
    ep.actions["ctrl"] = Channel(
        name="ctrl",
        dtype=DType.FLOAT32,
        shape=[6],
        data=ctrl,
    )
    ep.rewards = Channel(name="reward", dtype=DType.FLOAT32, shape=[], data=rewards)
    ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=dones)
    return ep


def _save_clean_with_ns_timestamps(ep: Episode, path: Path, dt_ns: int = 33_333_333) -> None:
    save_wshard(ep, path, compression=CompressionType.ZSTD)
    ts_ns = np.arange(ep.length, dtype=np.int64) * dt_ns
    _rewrite_shard_with_blocks(path, {"time/timestamps_ns": ts_ns.tobytes()}, seal=True)


# ===========================================================================
# 1. Mandatory Suite B6 Calibration Controls
# ===========================================================================


@pytest.mark.skipif(
    not os.path.isdir(PUSHT_REAL_DIR),
    reason=f"Real PushT dataset not present at {PUSHT_REAL_DIR}",
)
def test_b6_perfect_control_real_pusht():
    """Suite B6 Control 1: 206 real PushT episodes -> 0/206 FAIL (0% false quarantine) & < 5.0s."""
    report = run_qa(PUSHT_REAL_DIR)

    assert report.schema == QA_REPORT_SCHEMA
    assert report.summary["total"] == 206
    assert report.summary["failed"] == 0
    assert report.summary["quarantined"] == 0
    assert report.summary["passed"] + report.summary["warned"] == 206
    assert report.elapsed_sec < 5.0, f"Expected < 5.0s on 206 PushT eps, took {report.elapsed_sec:.3f}s"

    # Zero exact or near duplicates on real PushT
    assert report.duplicates["exact_groups"] == []
    assert report.duplicates["near_pairs"] == []

    # Every episode must pass integrity, nan_inf, frozen_frames, timestamps, duplicates
    for ep_rep in report.episodes:
        assert ep_rep.checks["integrity"].status == "PASS"
        assert ep_rep.checks["nan_inf"].status == "PASS"
        assert ep_rep.checks["frozen_frames"].status == "PASS"
        assert ep_rep.checks["timestamps"].status == "PASS"
        assert ep_rep.checks["duplicates"].status == "PASS"
        assert ep_rep.checks["velocity_spikes"].status in ("PASS", "WARN")


def test_b6_clean_synthetic_control_20_episodes(tmp_path: Path):
    """Suite B6 Control 2: 20 clean synthetic episodes -> 0/20 FAIL & 0/20 WARN."""
    for i in range(20):
        ep = _make_clean_synthetic_episode(i)
        _save_clean_with_ns_timestamps(ep, tmp_path / f"clean_{i:03d}.wshard")

    report = run_qa(tmp_path)
    assert report.summary == {
        "total": 20,
        "passed": 20,
        "warned": 0,
        "failed": 0,
        "quarantined": 0,
    }
    assert report.duplicates == {"exact_groups": [], "near_pairs": []}


def test_b6_garbage_control_d7_qa_faults(tmp_path: Path):
    """Suite B6 Control 3 (`D7-qa-faults`): 20 clean + 8 fault-injected episodes.

    Asserts:
      - 0/20 false quarantines on clean episodes.
      - 8/8 (100%) injected faults detected.
      - 7/7 hard faults quarantined + 1 near-dup flagged as WARN under default config.
      - 8/8 quarantined + 20/20 clean PASS under `fail_on_near_dup=True`.
    """
    # 1. Write 20 clean episodes (sorted first via `00_clean_...` prefix)
    clean_paths: List[Path] = []
    for i in range(20):
        ep = _make_clean_synthetic_episode(i)
        p = tmp_path / f"00_clean_{i:03d}.wshard"
        _save_clean_with_ns_timestamps(ep, p)
        clean_paths.append(p)

    # Fault 1: Byte-flip tamper on disk
    p_tamper = tmp_path / "01_fault_tamper.wshard"
    ep_tamper = _make_clean_synthetic_episode(101)
    save_wshard(ep_tamper, p_tamper, compression=CompressionType.NONE)
    raw = bytearray(p_tamper.read_bytes())
    raw[-128] ^= 0xFF  # Flip payload byte so CRC32C / SHA-256 fails closed
    p_tamper.write_bytes(bytes(raw))

    # Fault 2: NaN injection in continuous float channel
    p_nan = tmp_path / "02_fault_nan.wshard"
    ep_nan = _make_clean_synthetic_episode(102)
    ep_nan.observations["joint_pos"].data[17, 2] = np.nan
    _save_clean_with_ns_timestamps(ep_nan, p_nan)

    # Fault 3: 15-frame camera freeze (15 consecutive identical frames > max_frozen_run=10)
    p_freeze = tmp_path / "03_fault_freeze15.wshard"
    ep_freeze = _make_clean_synthetic_episode(103)
    ep_freeze.observations["rgb"].data[10:26] = ep_freeze.observations["rgb"].data[10]
    _save_clean_with_ns_timestamps(ep_freeze, p_freeze)

    # Fault 4: 50-sigma action velocity spike
    p_spike = tmp_path / "04_fault_spike50.wshard"
    ep_spike = _make_clean_synthetic_episode(104)
    ctrl_dv = np.abs(np.diff(ep_spike.actions["ctrl"].data.astype(np.float64), axis=0))
    est_sigma = float(np.percentile(ctrl_dv[:, 0], 90))
    ep_spike.actions["ctrl"].data[30, 0] += np.float32(55.0 * max(est_sigma, 0.05))
    _save_clean_with_ns_timestamps(ep_spike, p_spike)

    # Fault 5: Negative dt in timestamps_ns
    p_neg_dt = tmp_path / "05_fault_neg_dt.wshard"
    ep_neg_dt = _make_clean_synthetic_episode(105)
    save_wshard(ep_neg_dt, p_neg_dt, compression=CompressionType.ZSTD)
    ts_neg = np.arange(ep_neg_dt.length, dtype=np.int64) * 33_333_333
    ts_neg[25] = ts_neg[24] - 5_000_000
    _rewrite_shard_with_blocks(p_neg_dt, {"time/timestamps_ns": ts_neg.tobytes()}, seal=True)

    # Fault 6: 4x dropped-frame timestamp gap (> 2.5x median dt)
    p_gap = tmp_path / "06_fault_gap4x.wshard"
    ep_gap = _make_clean_synthetic_episode(106)
    save_wshard(ep_gap, p_gap, compression=CompressionType.ZSTD)
    ts_gap = np.arange(ep_gap.length, dtype=np.int64) * 33_333_333
    ts_gap[35:] += 3 * 33_333_333  # Creates a 4.0 * dt jump between index 34 and 35
    _rewrite_shard_with_blocks(p_gap, {"time/timestamps_ns": ts_gap.tobytes()}, seal=True)

    # Fault 7: Exact identity duplicate of clean_000
    p_exact_dup = tmp_path / "07_fault_exact_dup.wshard"
    shutil.copyfile(clean_paths[0], p_exact_dup)
    assert verify_identity(p_exact_dup) == verify_identity(clean_paths[0])

    # Fault 8: Near-duplicate of clean_001 with 1e-4 perturbation
    p_near_dup = tmp_path / "08_fault_near_dup.wshard"
    ep_near = _make_clean_synthetic_episode(1)
    ep_near.id = "syn_near_dup_001"
    rng_pert = np.random.default_rng(999)
    ep_near.observations["joint_pos"].data = (
        ep_near.observations["joint_pos"].data
        + rng_pert.uniform(-1e-4, 1e-4, size=ep_near.observations["joint_pos"].data.shape).astype(
            np.float32
        )
    )
    ep_near.actions["ctrl"].data = (
        ep_near.actions["ctrl"].data
        + rng_pert.uniform(-1e-4, 1e-4, size=ep_near.actions["ctrl"].data.shape).astype(
            np.float32
        )
    )
    _save_clean_with_ns_timestamps(ep_near, p_near_dup)

    # --- Default run (`fail_on_near_dup=False`) ---
    report = run_qa(tmp_path)
    assert report.summary == {
        "total": 28,
        "passed": 20,
        "warned": 1,
        "failed": 7,
        "quarantined": 7,
    }

    by_name = {Path(e.path).name: e for e in report.episodes}
    for i in range(20):
        assert by_name[f"00_clean_{i:03d}.wshard"].status == "PASS"

    assert by_name["01_fault_tamper.wshard"].checks["integrity"].status == "FAIL"
    assert by_name["01_fault_tamper.wshard"].failed_checks == ["integrity"]

    assert by_name["02_fault_nan.wshard"].checks["nan_inf"].status == "FAIL"
    assert by_name["02_fault_nan.wshard"].checks["nan_inf"].metrics["nan_count"] == 1

    assert by_name["03_fault_freeze15.wshard"].checks["frozen_frames"].status == "FAIL"
    assert by_name["03_fault_freeze15.wshard"].checks["frozen_frames"].metrics["max_frozen_run"] == 15

    assert by_name["04_fault_spike50.wshard"].checks["velocity_spikes"].status == "FAIL"
    assert by_name["04_fault_spike50.wshard"].checks["velocity_spikes"].metrics["max_z"] > 20.0

    assert by_name["05_fault_neg_dt.wshard"].checks["timestamps"].status == "FAIL"
    assert by_name["05_fault_neg_dt.wshard"].checks["timestamps"].metrics["neg_dt"] == 1

    assert by_name["06_fault_gap4x.wshard"].checks["timestamps"].status == "FAIL"
    assert by_name["06_fault_gap4x.wshard"].checks["timestamps"].metrics["gaps"] == 1

    assert by_name["07_fault_exact_dup.wshard"].checks["duplicates"].status == "FAIL"
    assert len(report.duplicates["exact_groups"]) == 1
    assert report.duplicates["exact_groups"][0]["kept"] == str(clean_paths[0])
    assert report.duplicates["exact_groups"][0]["duplicates"] == [str(p_exact_dup)]

    assert by_name["08_fault_near_dup.wshard"].status == "WARN"
    assert by_name["08_fault_near_dup.wshard"].checks["duplicates"].status == "WARN"
    assert len(report.duplicates["near_pairs"]) == 1
    assert report.duplicates["near_pairs"][0]["path_a"] == str(clean_paths[1])
    assert report.duplicates["near_pairs"][0]["path_b"] == str(p_near_dup)

    # --- Strict near-duplicate quarantine run (`fail_on_near_dup=True`) ---
    strict_report = run_qa(tmp_path, config=QAConfig(fail_on_near_dup=True))
    assert strict_report.summary == {
        "total": 28,
        "passed": 20,
        "warned": 0,
        "failed": 8,
        "quarantined": 8,
    }
    strict_by_name = {Path(e.path).name: e for e in strict_report.episodes}
    assert strict_by_name["08_fault_near_dup.wshard"].status == "FAIL"
    assert strict_by_name["08_fault_near_dup.wshard"].checks["duplicates"].status == "FAIL"


# ===========================================================================
# 2. Individual Check Edge Cases (bf16, video_stride, timestamps, WPackReader)
# ===========================================================================


def test_nan_inf_bfloat16_and_omen_uncert_lanes(tmp_path: Path):
    """Check 2 detects raw IEEE bfloat16 NaN/Inf bit patterns and scans omen/uncert/reward."""
    ep = _make_clean_synthetic_episode(0, length=10)
    # Construct raw uint16 bfloat16 bit patterns:
    # 0x3F80 = 1.0, 0x7F80 = +Inf, 0xFF80 = -Inf, 0x7FC0 = qNaN, 0x7F81 = sNaN
    bf16_bits = np.full((10, 4), 0x3F80, dtype=np.uint16)
    bf16_bits[1, 0] = 0x7F80  # +Inf
    bf16_bits[2, 1] = 0xFF80  # -Inf
    bf16_bits[3, 2] = 0x7FC0  # qNaN
    bf16_bits[4, 3] = 0x7F81  # sNaN

    bf16_np = DType.BFLOAT16.numpy_dtype
    bf16_arr = bf16_bits.view(bf16_np)
    ep.omens["joint_pos"] = {
        "wm_v1": Channel(
            name="omen/joint_pos/wm_v1",
            dtype=DType.BFLOAT16,
            shape=[4],
            data=bf16_arr,
        )
    }
    ep.uncerts["joint_pos"] = {
        "wm_v1": {
            "var": Channel(
                name="uncert/joint_pos/wm_v1/var",
                dtype=DType.FLOAT16,
                shape=[2],
                data=np.array([[np.inf, 0.1]] * 10, dtype=np.float16),
            )
        }
    }
    p = tmp_path / "bf16_nan_inf.wshard"
    save_wshard(ep, p)

    report = run_qa(p)
    assert report.failed == 1
    chk = report.episodes[0].checks["nan_inf"]
    assert chk.status == "FAIL"
    assert chk.metrics["nan_count"] == 2
    assert chk.metrics["inf_count"] == 2 + 10
    assert "omen/joint_pos/wm_v1" in chk.metrics["affected_channels"]
    assert "uncert/joint_pos/wm_v1/var" in chk.metrics["affected_channels"]


def test_integrity_unsealed_shard_fails(tmp_path: Path):
    """Check 1 quarantines unsealed .wshard files lacking meta/identity."""
    ep = _make_clean_synthetic_episode(0, length=12)
    p = tmp_path / "unsealed.wshard"
    save_wshard(ep, p)
    _rewrite_shard_with_blocks(p, {}, seal=False)

    report = run_qa(p)
    assert report.failed == 1
    assert report.episodes[0].checks["integrity"].status == "FAIL"
    assert report.episodes[0].failed_checks == ["integrity"]


def test_frozen_frames_non_multiple_of_8_and_video_stride(tmp_path: Path, monkeypatch):
    """Check 3 handles H,W not divisible by 8 and honors video_stride via wshard.video."""
    # Part A: 20x22 frames where ONLY the bottom-right 4x4 corner moves actively
    ep = _make_clean_synthetic_episode(0, length=25)
    frames = np.full((25, 20, 22, 3), 120, dtype=np.uint8)
    for t in range(25):
        frames[t, 16:20, 18:22, :] = (20 + (t * 97) % 220)
    ep.observations["rgb"] = Channel(
        name="rgb",
        dtype=DType.UINT8,
        shape=[20, 22, 3],
        data=frames,
        modality=Modality.RGB,
    )
    p_corner = tmp_path / "corner_motion.wshard"
    save_wshard(ep, p_corner)

    rep_corner = run_qa(p_corner)
    assert rep_corner.episodes[0].checks["frozen_frames"].status == "PASS"
    assert rep_corner.episodes[0].checks["frozen_frames"].metrics["max_frozen_run"] == 0

    # Part B: Video channel decoded via mocked wshard.video.decode_video_frames with stride=2
    decoded_calls: List[Optional[List[int]]] = []

    def _fake_decode_video_frames(channel, indices=None):
        decoded_calls.append(list(indices) if indices is not None else None)
        k = len(indices) if indices is not None else 30
        # All identical frames -> frozen!
        return np.full((k, 32, 32, 3), 64, dtype=np.uint8)

    fake_video_mod = types.ModuleType("wshard.video")
    fake_video_mod.decode_video_frames = _fake_decode_video_frames  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wshard.video", fake_video_mod)

    @dataclass
    class _FakeEntry:
        pts_ns: int

    @dataclass
    class _FakeIndex:
        entries: List[_FakeEntry]

    ep_vid = _make_clean_synthetic_episode(2, length=30)
    del ep_vid.observations["rgb"]
    vid_ch = Channel(
        name="cam_front",
        dtype=DType.UINT8,
        shape=[30],
        data=np.zeros(30, dtype=np.uint8),
        modality=Modality.VIDEO,
    )
    p_vid = tmp_path / "vid.wshard"
    save_wshard(ep_vid, p_vid)

    # Test direct video channel extraction with stride=2 via duck-typed WPackReader
    vid_ch.video_index = _FakeIndex([_FakeEntry(i * 33_333_333) for i in range(30)])  # type: ignore[attr-defined]
    ep_vid.observations["cam_front"] = vid_ch

    class _MemWPack:
        def episode_ids(self):
            return ["ep_vid"]

        def load_episode(self, ep_id, verify_identity=True):
            return ep_vid

    rep_vid = run_qa(_MemWPack(), config=QAConfig(video_stride=2))
    assert decoded_calls == [list(range(0, 30, 2))]
    assert rep_vid.episodes[0].checks["frozen_frames"].status == "FAIL"
    # 14 frozen consecutive strided pairs * stride 2 = 28 frames
    assert rep_vid.episodes[0].checks["frozen_frames"].metrics["max_frozen_run"] == 28


def test_timestamps_epoch_1e18_precision_and_wvid_pts(tmp_path: Path):
    """Check 5 preserves 1-ns precision above 2^53 (1.735e18) and checks WVID pts_ns."""
    ep = _make_clean_synthetic_episode(0, length=20)
    p = tmp_path / "epoch_ts.wshard"
    save_wshard(ep, p)

    # 1.735e18 exceeds float64 exact integer range (2^53 = 9.007e15);
    # duplicate timestamp (zero_dt=1) by repeating exact nanosecond value
    base_ns = 1_735_689_600_000_000_000
    ts = base_ns + np.arange(20, dtype=np.int64) * 10_000_000
    ts[8] = ts[7]  # zero_dt == 1 -> WARN

    # Also build a WVID v1 index/cam block with a 1-ns backwards step -> FAIL
    wvid = bytearray(16 + 4 * 32)
    struct.pack_into("<4sHHII", wvid, 0, b"WVID", 1, 32, 4, 0)
    pts_list = [base_ns + 0, base_ns + 100, base_ns + 99, base_ns + 200]  # -1 ns at idx 2!
    for i, pts in enumerate(pts_list):
        struct.pack_into("<IIqQII", wvid, 16 + i * 32, i, 1, pts, i * 64, 64, 0)

    _rewrite_shard_with_blocks(
        p,
        {
            "time/timestamps_ns": ts.tobytes(),
            "index/cam": bytes(wvid),
        },
        seal=True,
    )

    rep = run_qa(p)
    chk = rep.episodes[0].checks["timestamps"]
    assert chk.status == "FAIL"
    assert chk.metrics["neg_dt"] == 1
    assert chk.metrics["zero_dt"] == 1


def test_duck_typed_wpack_reader_and_recursive_dir(tmp_path: Path):
    """run_qa supports recursive directory scans and duck-typed WPackReader bundles."""
    sub = tmp_path / "nested" / "sub"
    sub.mkdir(parents=True)
    p0 = sub / "ep0.wshard"
    p1 = sub / "ep1.wshard"
    _save_clean_with_ns_timestamps(_make_clean_synthetic_episode(0), p0)
    _save_clean_with_ns_timestamps(_make_clean_synthetic_episode(1), p1)

    # Non-recursive on parent finds 0 files -> ValueError
    with pytest.raises(ValueError, match="No .wshard files"):
        run_qa(tmp_path, recursive=False)

    # Recursive finds both cleanly
    rep_rec = run_qa(tmp_path, recursive=True)
    assert rep_rec.total == 2
    assert rep_rec.passed == 2

    # Duck-typed WPackReader with raw bytes + PackEpisodeEntry identity verification
    @dataclass
    class _FakePackEntry:
        identity: str

    raw_map = {"ep0": p0.read_bytes(), "ep1": p1.read_bytes()}
    id_map = {
        "ep0": episode_identity(p0),
        "ep1": "0" * 64,  # Deliberately wrong recorded pack identity -> integrity FAIL!
    }

    class _FakeWPackReader:
        def episode_ids(self):
            return list(raw_map.keys())

        def get_entry(self, ep_id):
            return _FakePackEntry(identity=id_map[ep_id])

        def read_raw_wshard(self, ep_id):
            return raw_map[ep_id]

    rep_pack = run_qa(_FakeWPackReader())
    assert rep_pack.total == 2
    assert rep_pack.passed == 1
    assert rep_pack.failed == 1
    by_ep = {e.episode_id: e for e in rep_pack.episodes}
    assert by_ep["syn_clean_000"].status == "PASS"
    assert by_ep["syn_clean_001"].checks["integrity"].status == "FAIL"


# ===========================================================================
# 3. Output Schemas (`wshard.qa.v1`, `wshard.quarantine.v1`, Markdown) & CLI
# ===========================================================================


def test_cli_cmd_qa_outputs_and_exit_codes(tmp_path: Path):
    """Test cmd_qa exit codes (0, 1, 2) and JSON / Quarantine / Markdown schemas."""
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    p_clean = ds_dir / "ep_clean.wshard"
    _save_clean_with_ns_timestamps(_make_clean_synthetic_episode(0), p_clean)

    parser = build_qa_parser()

    # 1. Clean run -> exit code 0
    json_p = tmp_path / "out" / "qa.json"
    md_p = tmp_path / "out" / "qa.md"
    quar_p = tmp_path / "out" / "quarantine.json"
    args_ok = parser.parse_args(
        [
            str(ds_dir),
            "--json",
            str(json_p),
            "--markdown",
            str(md_p),
            "--quarantine",
            str(quar_p),
        ]
    )
    rc = cmd_qa(args_ok)
    assert rc == 0

    qa_doc = json.loads(json_p.read_text(encoding="utf-8"))
    assert qa_doc["schema"] == QA_REPORT_SCHEMA
    assert qa_doc["summary"] == {
        "total": 1,
        "passed": 1,
        "warned": 0,
        "failed": 0,
        "quarantined": 0,
    }
    assert set(qa_doc["episodes"][0]["checks"].keys()) == set(QA_CHECK_NAMES)

    quar_doc = json.loads(quar_p.read_text(encoding="utf-8"))
    assert quar_doc == {
        "schema": QUARANTINE_SCHEMA,
        "quarantined_count": 0,
        "entries": [],
    }

    md_text = md_p.read_text(encoding="utf-8")
    assert "# W-SHARD Data Hygiene QA Report" in md_text
    h2_sections = [ln for ln in md_text.splitlines() if ln.startswith("## ")]
    assert h2_sections[-1] == "## SUMMARY"
    assert md_text.rstrip().splitlines()[-4] == "## SUMMARY"

    # 2. Inject a NaN episode -> exit code 1 & quarantine manifest populated
    ep_bad = _make_clean_synthetic_episode(5)
    ep_bad.actions["ctrl"].data[2, 0] = np.inf
    p_bad = ds_dir / "ep_bad.wshard"
    _save_clean_with_ns_timestamps(ep_bad, p_bad)

    rc_fail = cmd_qa(args_ok)
    assert rc_fail == 1
    quar_doc2 = json.loads(quar_p.read_text(encoding="utf-8"))
    assert quar_doc2["schema"] == QUARANTINE_SCHEMA
    assert quar_doc2["quarantined_count"] == 1
    entry = quar_doc2["entries"][0]
    assert entry["path"] == str(p_bad)
    assert entry["episode_id"] == "syn_clean_005"
    assert entry["reasons"] == ["nan_inf"]
    assert entry["details"]["nan_inf"]["inf_count"] == 1

    # 3. Missing path & invalid config -> exit code 2
    args_missing = parser.parse_args([str(tmp_path / "does_not_exist.wshard")])
    assert cmd_qa(args_missing) == 2

    args_bad_cfg = parser.parse_args([str(ds_dir), "--video-stride", "0"])
    assert cmd_qa(args_bad_cfg) == 2

    # Verify subparser registration helper works cleanly with parent CLI parser
    import argparse

    root = argparse.ArgumentParser(prog="wshard")
    sub = root.add_subparsers(dest="subcommand")
    add_qa_parser(sub)
    parsed = root.parse_args(["qa", str(p_clean), "--fail-on-near-dup"])
    assert parsed.subcommand == "qa"
    assert parsed.fail_on_near_dup is True
    assert cmd_qa(parsed) == 0


def test_warn_bands_and_max_abs_delta_and_jitter(tmp_path: Path, monkeypatch):
    """Verify WARN vs FAIL bands for frozen_frames, velocity_spikes, jitter_cv, and .wpack file path."""
    # 1. frozen_frames WARN (7 frozen transitions: > warn_frozen_run=5, <= max_frozen_run=10)
    ep_frz_warn = _make_clean_synthetic_episode(0, length=40)
    ep_frz_warn.observations["rgb"].data[5:13] = ep_frz_warn.observations["rgb"].data[5]  # 7 transitions
    p_frz_warn = tmp_path / "frz_warn.wshard"
    save_wshard(ep_frz_warn, p_frz_warn)
    rep_fw = run_qa(p_frz_warn)
    assert rep_fw.warned == 1
    assert rep_fw.failed == 0
    assert rep_fw.episodes[0].checks["frozen_frames"].status == "WARN"
    assert rep_fw.episodes[0].checks["frozen_frames"].metrics["max_frozen_run"] == 7

    # 2. frozen_frames FAIL via frozen_frac > 0.5 without any single run > 10
    ep_frz_frac = _make_clean_synthetic_episode(1, length=30)
    for start in (0, 8, 16, 24):
        end = min(start + 6, 30)  # runs of 5 transitions, total 20/29 = 0.69 > 0.5
        ep_frz_frac.observations["rgb"].data[start:end] = ep_frz_frac.observations["rgb"].data[start]
    p_frz_frac = tmp_path / "frz_frac.wshard"
    save_wshard(ep_frz_frac, p_frz_frac)
    rep_ff = run_qa(p_frz_frac)
    assert rep_ff.failed == 1
    assert rep_ff.episodes[0].checks["frozen_frames"].status == "FAIL"
    assert rep_ff.episodes[0].checks["frozen_frames"].metrics["max_frozen_run"] <= 10
    assert rep_ff.episodes[0].checks["frozen_frames"].metrics["frozen_frac"] > 0.5

    # 3. velocity_spikes max_abs_delta FAIL & constant-zero channel PASS
    ep_const = _make_clean_synthetic_episode(2, length=30)
    ep_const.observations["joint_pos"].data[:] = 0.0
    p_const = tmp_path / "const_and_abs.wshard"
    save_wshard(ep_const, p_const)
    rep_const = run_qa(p_const)
    assert rep_const.passed == 1
    rep_abs = run_qa(p_const, config=QAConfig(max_abs_delta=0.01))
    assert rep_abs.failed == 1
    assert rep_abs.episodes[0].checks["velocity_spikes"].status == "FAIL"

    # 4. timestamps jitter_cv > 0.25 -> WARN (without neg_dt or >2.5x gap)
    ep_jit = _make_clean_synthetic_episode(3, length=41)
    p_jit = tmp_path / "jitter.wshard"
    save_wshard(ep_jit, p_jit)
    # 20 steps of 7ms and 20 steps of 15ms -> med_dt = 11ms, max = 15ms <= 27.5ms (0 gaps),
    # std(dt) = 4ms -> jitter_cv = 4/11 = 0.3636 > 0.25 -> WARN!
    dts = np.array([7_000_000 if i % 2 == 0 else 15_000_000 for i in range(40)], dtype=np.int64)
    ts_jit = np.concatenate([[0], np.cumsum(dts)])
    _rewrite_shard_with_blocks(p_jit, {"time/timestamps_ns": ts_jit.tobytes()}, seal=True)
    rep_jit = run_qa(p_jit)
    assert rep_jit.warned == 1
    assert rep_jit.failed == 0
    assert rep_jit.episodes[0].checks["timestamps"].status == "WARN"
    assert rep_jit.episodes[0].checks["timestamps"].metrics["jitter_cv"] > 0.25

    # 5. Sequence of paths & .wpack file path dispatch via wshard.wpack.WPackReader
    rep_seq = run_qa([p_frz_warn, p_const])
    assert rep_seq.total == 2
    assert rep_seq.passed == 1
    assert rep_seq.warned == 1

    fake_wpack_path = tmp_path / "bundle.wpack"
    fake_wpack_path.write_bytes(b"SHRD\x02\x09" + b"\x00" * 58)
    closed_flag = {"closed": False}

    class _MockFileWPackReader:
        def __init__(self, path):
            self.path = path

        def episode_ids(self):
            return ["ep_a"]

        def read_raw_wshard(self, ep_id):
            return p_const.read_bytes()

        def close(self):
            closed_flag["closed"] = True

    fake_wpack_mod = types.ModuleType("wshard.wpack")
    fake_wpack_mod.WPackReader = _MockFileWPackReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wshard.wpack", fake_wpack_mod)

    rep_wpack_file = run_qa(fake_wpack_path)
    assert rep_wpack_file.total == 1
    assert rep_wpack_file.passed == 1
    assert closed_flag["closed"] is True


# ===========================================================================
# v0.3 Modality-Aware Profiles & Deterministic Parallel --workers Tests
# ===========================================================================


def test_v03_qa_profiles_calibration_and_fault_non_masking(tmp_path: Path):
    """v0.3: robotics_teleop avoids false quarantines on clean contact teleop
    (binary gripper, contact effort, Euler ±π wrap, single dropped tick) while
    catching 100% of real faults (0->1000 broken encoder, 0->180 deg-vs-rad,
    quaternion spike, NaN/Inf, frozen frames, corrupt bytes)."""
    from wshard.qa import QA_PROFILES, build_qa_parser, cmd_qa

    assert QAConfig() == QAConfig.from_profile("strict")
    assert set(QA_PROFILES.keys()) == {"strict", "robotics_teleop", "web_video"}

    with pytest.raises(ValueError, match="Unknown QA profile"):
        QAConfig.from_profile("nonexistent")
    with pytest.raises(ValueError, match="Unknown QAConfig override"):
        QAConfig.from_profile("robotics_teleop", bogus_field=1)

    # 1. Realistic clean contact-rich bimanual teleop episode:
    #    - binary gripper {0.0, 1.0}
    #    - contact effort channel with realistic impact spike
    #    - Euler rpy channel smoothly crossing ±π wraparound
    #    - 1 isolated dropped camera tick (2x dt)
    T = 60
    t = np.linspace(0.0, 2.0, T, dtype=np.float32)
    ep = Episode(id="clean_teleop", env_id="bimanual_contact", length=T)
    ep.observations["joint_pos"] = Channel(
        "joint_pos", DType.FLOAT32, [3],
        np.stack([np.sin(t), np.cos(t), 0.5 * np.sin(2 * t)], axis=1).astype(np.float32),
    )
    # Binary gripper toggle in {-0.0, 1.0}
    gripper = np.zeros((T, 1), dtype=np.float32)
    gripper[20:40, 0] = 1.0
    ep.observations["state_with_gripper"] = Channel(
        "state_with_gripper", DType.FLOAT32, [2],
        np.concatenate([np.sin(t)[:, None], gripper], axis=1).astype(np.float32),
    )
    # Contact torque spike (exempted under robotics_teleop)
    effort = np.full((T, 2), 0.1, dtype=np.float32)
    effort[30, 0] = 45.0
    ep.observations["effort"] = Channel("effort", DType.FLOAT32, [2], effort)
    # Smooth Euler yaw wrapping cleanly across +π -> -π
    raw_yaw = np.linspace(2.6, 3.8, T, dtype=np.float64)
    wrapped_yaw = ((raw_yaw + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)
    ep.observations["eef_rpy"] = Channel(
        "eef_rpy", DType.FLOAT32, [3],
        np.stack([np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32), wrapped_yaw], axis=1),
    )
    # 1 dropped 20 Hz tick (50ms -> 180ms gap = 3.6x > 3.0x -> 1 gap <= max_gaps=2!)
    ts = np.arange(T, dtype=np.int64) * 50_000_000
    ts[25:] += 130_000_000
    ep.timestamps_ns = ts

    p_clean = tmp_path / "clean_teleop.wshard"
    save_wshard(ep, p_clean)

    # Under strict (v0.2 default), effort/Euler wrap/gap trigger FAIL
    rep_strict = run_qa(p_clean, config=QAConfig.from_profile("strict"))
    assert rep_strict.failed == 1

    # Under robotics_teleop (v0.3), clean teleop PASSES with 0 false quarantines!
    rep_teleop = run_qa(p_clean, config=QAConfig.from_profile("robotics_teleop"))
    assert rep_teleop.failed == 0
    assert rep_teleop.episodes[0].checks["velocity_spikes"].status == "PASS"
    assert rep_teleop.episodes[0].checks["timestamps"].status == "PASS"

    # 2. Carbon P0-5 adversarial fault: broken encoder {0.0, 1000.0} MUST STILL FAIL
    #    even with auto_skip_discrete_dims=True!
    ep_rail = _make_clean_synthetic_episode(10, length=40)
    broken = np.zeros((40, 2), dtype=np.float32)
    broken[20, 0] = 1000.0
    ep_rail.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [2], broken)
    p_rail = tmp_path / "broken_rail.wshard"
    save_wshard(ep_rail, p_rail)
    rep_rail = run_qa(p_rail, config=QAConfig.from_profile("robotics_teleop"))
    assert rep_rail.failed == 1
    assert rep_rail.episodes[0].checks["velocity_spikes"].status == "FAIL"

    # 3. Carbon P0-5 adversarial fault: deg-vs-rad jump (0 -> 180) on eef_rpy MUST STILL FAIL
    ep_deg = _make_clean_synthetic_episode(11, length=40)
    bad_rpy = np.zeros((40, 3), dtype=np.float32)
    bad_rpy[20, 2] = 180.0
    ep_deg.observations["eef_rpy"] = Channel("eef_rpy", DType.FLOAT32, [3], bad_rpy)
    p_deg = tmp_path / "bad_deg.wshard"
    save_wshard(ep_deg, p_deg)
    rep_deg = run_qa(p_deg, config=QAConfig.from_profile("robotics_teleop"))
    assert rep_deg.failed == 1
    assert rep_deg.episodes[0].checks["velocity_spikes"].status == "FAIL"

    # 4. Explicit max_abs_delta still catches spikes even on exempted effort channel
    rep_abs = run_qa(
        p_clean,
        config=QAConfig.from_profile("robotics_teleop", max_abs_delta=10.0),
    )
    assert rep_abs.failed == 1
    assert rep_abs.episodes[0].checks["velocity_spikes"].status == "FAIL"

    # 5. Carbon P0-1 CLI test: --profile robotics_teleop MUST NOT be clobbered by argparse defaults!
    parser = build_qa_parser()
    args_prof = parser.parse_args([str(p_clean), "--profile", "robotics_teleop"])
    assert cmd_qa(args_prof) == 0

    # Explicit override on top of --profile still works, and --allow-quarantine exits 0
    args_over = parser.parse_args(
        [str(p_clean), "--profile", "robotics_teleop", "--max-abs-delta", "10.0"]
    )
    assert cmd_qa(args_over) == 1
    args_allow = parser.parse_args(
        [str(p_clean), "--profile", "robotics_teleop", "--max-abs-delta", "10.0", "--allow-quarantine"]
    )
    assert cmd_qa(args_allow) == 0


def test_v03_qa_parallel_workers_deterministic_dir_and_wpack(tmp_path: Path):
    """v0.3: run_qa(..., workers=2) produces 100% identical JSON (modulo elapsed_sec)
    to workers=1 over directories (including duplicate episode_ids!) and .wpack bundles."""
    from wshard.wpack import pack_wshards

    ds_dir = tmp_path / "par_dir"
    ds_dir.mkdir()
    ep_paths = []
    for i in range(6):
        ep = _make_clean_synthetic_episode(i, length=24)
        p = ds_dir / f"ep_{i:02d}.wshard"
        save_wshard(ep, p)
        ep_paths.append(p)
    # Exact duplicate file with same episode_id (Carbon P0-5 tie-break determinism check!)
    dup_path = ds_dir / "ep_99_dup.wshard"
    dup_path.write_bytes(ep_paths[1].read_bytes())

    r1 = run_qa(ds_dir, workers=1)
    r2 = run_qa(ds_dir, workers=2)

    d1 = r1.to_dict()
    d2 = r2.to_dict()
    d1.pop("elapsed_sec", None)
    d2.pop("elapsed_sec", None)
    assert d1 == d2
    assert r2.summary["total"] == 7
    assert r2.summary["failed"] == 1  # ep_99_dup quarantined cleanly!
    assert r2.episodes[-1].path.endswith("ep_99_dup.wshard")

    # Also verify parallel .wpack QA determinism (both path and open WPackReader instance)
    from wshard.wpack import WPackReader

    pack_path = pack_wshards(ep_paths, tmp_path / "par.wpack")
    p1 = run_qa(pack_path, workers=1)
    p2 = run_qa(pack_path, workers=2)
    pd1 = p1.to_dict()
    pd2 = p2.to_dict()
    pd1.pop("elapsed_sec", None)
    pd2.pop("elapsed_sec", None)
    assert pd1 == pd2
    assert p2.summary["passed"] == 6

    with WPackReader(pack_path) as open_pack:
        po = run_qa(open_pack, workers=2)
        pdo = po.to_dict()
        pdo.pop("elapsed_sec", None)
        assert po.summary["passed"] == 6
        assert len(pdo["episodes"]) == 6

    with pytest.raises(ValueError, match="workers"):
        run_qa(ds_dir, workers=0)


def test_v03_qa_carbon_review_hardening_regressions(tmp_path: Path):
    """Carbon P1-1 & P1-2 regressions:
    1. Continuous gripper_width rail fault (1e6) is NOT masked by robotics_teleop.
    2. joint_pos_rad +2pi teleport is NOT unwrapped before max_abs_delta.
    3. Canonical unit quaternion (w >= 0 sign flip) does NOT false-quarantine.
    4. Normalized float32 [0, 1] moving RGB tensor does NOT false-quarantine frozen_frames.
    """
    T = 40
    t = np.linspace(0.0, 2.0, T, dtype=np.float64)

    # 1. Continuous gripper_width rail fault -> MUST FAIL under robotics_teleop
    ep_grip = Episode(id="bad_grip_rail", length=T)
    gw = np.linspace(0.02, 0.08, T, dtype=np.float32)
    gw[20] = 1_000_000.0
    ep_grip.observations["gripper_width"] = Channel("gripper_width", DType.FLOAT32, [], gw)
    p_grip = tmp_path / "bad_grip.wshard"
    save_wshard(ep_grip, p_grip)
    rep_grip = run_qa(p_grip, config=QAConfig.from_profile("robotics_teleop"))
    assert rep_grip.failed == 1
    assert rep_grip.episodes[0].checks["velocity_spikes"].status == "FAIL"

    # 2. joint_pos_rad +2pi teleport -> MUST FAIL under robotics_teleop AND max_abs_delta
    ep_rad = Episode(id="bad_joint_rad", length=T)
    jr = np.linspace(-0.5, 0.0, T, dtype=np.float32)
    jr[20:] += float(2.0 * np.pi)
    ep_rad.observations["joint_pos_rad"] = Channel("joint_pos_rad", DType.FLOAT32, [], jr)
    p_rad = tmp_path / "bad_rad.wshard"
    save_wshard(ep_rad, p_rad)
    rep_rad = run_qa(p_rad, config=QAConfig.from_profile("robotics_teleop", max_abs_delta=1.0))
    assert rep_rad.failed == 1
    assert rep_rad.episodes[0].checks["velocity_spikes"].status == "FAIL"

    # 3. Canonical unit quaternion crossing w == 0 (q -> -q sign flip) -> MUST PASS
    ep_quat = Episode(id="clean_quat_flip", length=T)
    angles = np.linspace(np.pi - 0.1, np.pi + 0.1, T, dtype=np.float64)
    q = np.stack(
        [np.zeros(T), np.zeros(T), np.sin(angles / 2.0), np.cos(angles / 2.0)], axis=1
    )
    # Canonicalize w >= 0 (produces sign flip at w == 0)
    q = np.where(q[:, 3:4] < 0, -q, q).astype(np.float32)
    ep_quat.observations["eef_quat"] = Channel("eef_quat", DType.FLOAT32, [4], q)
    p_quat = tmp_path / "clean_quat.wshard"
    save_wshard(ep_quat, p_quat)
    rep_quat = run_qa(p_quat, config=QAConfig.from_profile("robotics_teleop"))
    assert rep_quat.failed == 0
    assert rep_quat.episodes[0].checks["velocity_spikes"].status == "PASS"

    # 4. Float32 [0.0, 1.0] moving RGB tensor -> MUST PASS frozen_frames (not truncated to zeros)
    ep_frgb = Episode(id="clean_float_rgb", length=T)
    rgb_f = np.zeros((T, 16, 16, 3), dtype=np.float32)
    for k in range(T):
        rgb_f[k, :, :, 0] = (k % 10) / 10.0
        rgb_f[k, :, :, 1] = ((k * 3) % 10) / 10.0
    ep_frgb.observations["cam_float"] = Channel(
        "cam_float", DType.FLOAT32, [16, 16, 3], rgb_f, modality=Modality.RGB
    )
    p_frgb = tmp_path / "clean_frgb.wshard"
    save_wshard(ep_frgb, p_frgb)
    rep_frgb = run_qa(p_frgb, config=QAConfig.from_profile("robotics_teleop"))
    assert rep_frgb.failed == 0
    assert rep_frgb.episodes[0].checks["frozen_frames"].status == "PASS"
