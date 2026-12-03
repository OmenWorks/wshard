#!/usr/bin/env python3
"""Paired Before/After Benchmark Suite for W-SHARD Pre-v0.3 Architectural Upgrades.

Generates a machine-readable receipt at `bench/receipts/v03_upgrades.json`
with paired 90% bootstrap confidence intervals across:
  1. Python WPackReader.read_video_frames() random 480p H.264 & AV1 seeks
     (v0.2 uncached + fresh decoder vs v0.3 dual-budget LRU cache + decoder pool)
  2. Go WPackReader.ReadVideoGOP random seeks (uncached v0.2 vs cached v0.3)
  3. wshard qa parallel --workers 1 vs --workers 4 throughput & bit-identical
     determinism + strict vs robotics_teleop calibration accuracy (0% false
     quarantines on clean contact teleop, 100% recall on real faults).

Run safely under MemoryMax=3G:
    systemd-run --user --scope -p MemoryMax=3G /tmp/wshard-venv/bin/python bench/bench_v03.py
"""
from __future__ import annotations

import json
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from wshard import (
    Channel,
    DType,
    Episode,
    QAConfig,
    WPackReader,
    clear_video_decoder_pool,
    encode_video_channel,
    pack_wshards,
    run_qa,
    save_wshard,
)
from wshard.wpack import FileRangeReader


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = ROOT / "bench" / "receipts" / "v03_upgrades.json"


def _paired_bootstrap_speedup_ci(
    before_ms: List[float],
    after_ms: List[float],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute paired mean speedup ratio and 90% percentile bootstrap CI."""
    b = np.asarray(before_ms, dtype=np.float64)
    a = np.asarray(after_ms, dtype=np.float64)
    n = len(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = b[idx].mean(axis=1) / np.maximum(a[idx].mean(axis=1), 1e-12)
    return {
        "speedup_mean": round(float(b.mean() / max(a.mean(), 1e-12)), 4),
        "ci90_lo": round(float(np.percentile(ratios, 5.0)), 4),
        "ci90_hi": round(float(np.percentile(ratios, 95.0)), 4),
    }


def _make_textured_video(T: int, H: int, W: int, seed: int) -> np.ndarray:
    y = np.linspace(0, 255, H, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, W, dtype=np.float32)[None, :]
    out = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        out[t, :, :, 0] = ((x + t * 5 + seed * 17) % 256).astype(np.uint8)
        out[t, :, :, 1] = ((y + t * 3 + seed * 29) % 256).astype(np.uint8)
        out[t, :, :, 2] = ((0.5 * x + 0.5 * y + t * 7 + seed * 11) % 256).astype(np.uint8)
    return out


def bench_python_video_seek(tmp_dir: Path) -> Dict[str, Any]:
    """Paired 480x640 random GOP seek benchmark on H.264 & AV1 inside .wpack."""
    T, H, W, gop = 60, 480, 640, 15
    n_eps = 4
    n_seeks = 60
    rng = np.random.default_rng(42)

    results: Dict[str, Any] = {}
    for codec in ("h264", "av1"):
        ep_paths: List[Path] = []
        ideal_gop_sizes: Dict[Tuple[str, int], int] = {}
        for i in range(n_eps):
            ep_id = f"{codec}_ep_{i:02d}"
            frames = _make_textured_video(T, H, W, seed=i)
            ch = encode_video_channel(
                "cam_front", frames, codec=codec, fps=30.0, gop_size=gop, crf=23
            )
            for f in range(T):
                _, _, gop_len = ch.video_index.enclosing_gop(f)
                ideal_gop_sizes[(ep_id, f)] = gop_len
            ep = Episode(id=ep_id, env_id="bench_v03", length=T)
            ep.observations["cam_front"] = ch
            ep.observations["state"] = Channel(
                "state", DType.FLOAT32, [7], np.zeros((T, 7), dtype=np.float32)
            )
            p = tmp_dir / f"{ep_id}.wshard"
            save_wshard(ep, p)
            ep_paths.append(p)

        pack_path = pack_wshards(ep_paths, tmp_dir / f"{codec}_480p.wpack")
        ep_ids = [f"{codec}_ep_{i:02d}" for i in range(n_eps)]
        queries = [
            (ep_ids[int(rng.integers(0, n_eps))], int(rng.integers(0, T)))
            for _ in range(n_seeks)
        ]

        # Warm up OS page cache on the pack file so all arms measure pure reader+decode
        _ = pack_path.read_bytes()

        # Arm 1 (v0.3 cold-amortized): ZERO untimed warmup — counts every initial miss
        # (header, channels, WVID, and CodecContext.open) across the full 60-seek sequence.
        clear_video_decoder_pool()
        fr_cold = FileRangeReader(pack_path)
        cold_ms: List[float] = []
        cold_frames: List[np.ndarray] = []
        with WPackReader(fr_cold) as r_cold:
            req_start = fr_cold.request_count
            bytes_start = fr_cold.bytes_read
            for ep_id, fidx in queries:
                t0 = time.perf_counter()
                arr = r_cold.read_video_frames(
                    ep_id, "cam_front", [fidx], use_decoder_pool=True
                )
                cold_ms.append((time.perf_counter() - t0) * 1000.0)
                cold_frames.append(arr)
            cold_reqs = fr_cold.request_count - req_start
            cold_bytes = fr_cold.bytes_read - bytes_start
            cold_cstats = r_cold.cache_stats()

        # Paired ABBA interleaved trials: v0.2 baseline vs v0.3 warm steady-state
        # Eliminates block-order thermal/frequency drift between paired arms.
        clear_video_decoder_pool()
        fr_before = FileRangeReader(pack_path)
        fr_after = FileRangeReader(pack_path)
        before_ms: List[float] = []
        after_ms: List[float] = []
        before_frames: List[np.ndarray] = []
        after_frames: List[np.ndarray] = []
        with WPackReader(fr_before, meta_cache_max_entries=0) as r_before, WPackReader(
            fr_after
        ) as r_after:
            # Pre-warm steady-state v0.3 metadata/WVID caches (explicitly separated from cold_amortized above)
            for ep_id in ep_ids:
                _ = r_after.read_video_frames(ep_id, "cam_front", [0])
            b_req0, b_bytes0 = fr_before.request_count, fr_before.bytes_read
            a_req0, a_bytes0 = fr_after.request_count, fr_after.bytes_read
            for qi, (ep_id, fidx) in enumerate(queries):
                if qi % 2 == 0:
                    t0 = time.perf_counter()
                    b_arr = r_before.read_video_frames(
                        ep_id, "cam_front", [fidx], use_decoder_pool=False
                    )
                    b_dt = (time.perf_counter() - t0) * 1000.0
                    t0 = time.perf_counter()
                    a_arr = r_after.read_video_frames(
                        ep_id, "cam_front", [fidx], use_decoder_pool=True
                    )
                    a_dt = (time.perf_counter() - t0) * 1000.0
                else:
                    t0 = time.perf_counter()
                    a_arr = r_after.read_video_frames(
                        ep_id, "cam_front", [fidx], use_decoder_pool=True
                    )
                    a_dt = (time.perf_counter() - t0) * 1000.0
                    t0 = time.perf_counter()
                    b_arr = r_before.read_video_frames(
                        ep_id, "cam_front", [fidx], use_decoder_pool=False
                    )
                    b_dt = (time.perf_counter() - t0) * 1000.0
                before_ms.append(b_dt)
                after_ms.append(a_dt)
                before_frames.append(b_arr)
                after_frames.append(a_arr)
            before_reqs = fr_before.request_count - b_req0
            before_bytes = fr_before.bytes_read - b_bytes0
            after_reqs = fr_after.request_count - a_req0
            after_bytes = fr_after.bytes_read - a_bytes0
            cstats = r_after.cache_stats()

        # Verify 100% bit-exact frame parity across baseline, cold-amortized, and warm arms
        max_abs_diff = max(
            max(
                int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)))),
                int(np.max(np.abs(c.astype(np.int16) - b.astype(np.int16)))),
            )
            for a, b, c in zip(after_frames, before_frames, cold_frames)
        )
        assert max_abs_diff == 0, f"{codec} bit-exactness failed: max_abs_diff={max_abs_diff}"

        ideal_bytes = sum(ideal_gop_sizes[(eid, f)] for eid, f in queries)
        ci_warm = _paired_bootstrap_speedup_ci(before_ms, after_ms)
        ci_cold = _paired_bootstrap_speedup_ci(before_ms, cold_ms)

        results[codec] = {
            "resolution": f"{W}x{H}",
            "gop_size": gop,
            "episodes": n_eps,
            "seeks": n_seeks,
            "interleaving": "ABBA",
            "bit_exact_max_abs_diff": max_abs_diff,
            "v02_baseline": {
                "mean_ms_per_seek": round(float(np.mean(before_ms)), 4),
                "p50_ms_per_seek": round(float(np.percentile(before_ms, 50)), 4),
                "p95_ms_per_seek": round(float(np.percentile(before_ms, 95)), 4),
                "range_gets_total": int(before_reqs),
                "range_gets_per_seek": round(before_reqs / n_seeks, 4),
                "bytes_read_total": int(before_bytes),
                "actual_vs_ideal_gop_ratio": round(before_bytes / max(ideal_bytes, 1), 4),
            },
            "v03_cold_amortized": {
                "mean_ms_per_seek": round(float(np.mean(cold_ms)), 4),
                "p50_ms_per_seek": round(float(np.percentile(cold_ms, 50)), 4),
                "p95_ms_per_seek": round(float(np.percentile(cold_ms, 95)), 4),
                "range_gets_total": int(cold_reqs),
                "range_gets_per_seek": round(cold_reqs / n_seeks, 4),
                "bytes_read_total": int(cold_bytes),
                "actual_vs_ideal_gop_ratio": round(cold_bytes / max(ideal_bytes, 1), 4),
                "cache_stats": cold_cstats,
                "paired_bootstrap_speedup_vs_v02": ci_cold,
            },
            "v03_upgraded_warm": {
                "mean_ms_per_seek": round(float(np.mean(after_ms)), 4),
                "p50_ms_per_seek": round(float(np.percentile(after_ms, 50)), 4),
                "p95_ms_per_seek": round(float(np.percentile(after_ms, 95)), 4),
                "range_gets_total": int(after_reqs),
                "range_gets_per_seek": round(after_reqs / n_seeks, 4),
                "bytes_read_total": int(after_bytes),
                "actual_vs_ideal_gop_ratio": round(after_bytes / max(ideal_bytes, 1), 4),
                "cache_stats": cstats,
            },
            "ideal_gop_bytes_total": int(ideal_bytes),
            "paired_bootstrap_speedup": ci_warm,
        }
    clear_video_decoder_pool()
    return results


def bench_go_wpack_video_seek() -> Dict[str, Any]:
    """Run Go BenchmarkWPackReadVideoGOP (-count=5) and parse paired medians."""
    cmd = [
        "go",
        "test",
        "-bench=^BenchmarkWPackReadVideoGOP$",
        "-run=^$",
        "-benchmem",
        "-count=5",
        "./shard",
    ]
    go_env = dict(os.environ)
    go_env.setdefault("GOCACHE", "/tmp/go-build-cache")
    proc = subprocess.run(
        cmd, cwd=str(ROOT / "go"), env=go_env, capture_output=True, text=True, check=True
    )
    pattern = re.compile(
        r"BenchmarkWPackReadVideoGOP/(\S+?)(?:-\d+)?\s+\d+\s+([\d.]+)\s+ns/op\s+(\d+)\s+B/op\s+(\d+)\s+allocs/op"
    )
    samples: Dict[str, List[Tuple[float, int, int]]] = {}
    for line in proc.stdout.splitlines():
        m = pattern.search(line)
        if m:
            samples.setdefault(m.group(1), []).append(
                (float(m.group(2)), int(m.group(3)), int(m.group(4)))
            )
    base = samples["uncached_v02_baseline"]
    up = samples["cached_v03"]
    base_ns = statistics.median(x[0] for x in base)
    up_ns = statistics.median(x[0] for x in up)
    base_b = int(statistics.median(x[1] for x in base))
    up_b = int(statistics.median(x[1] for x in up))
    base_a = int(statistics.median(x[2] for x in base))
    up_a = int(statistics.median(x[2] for x in up))
    return {
        "runs": len(base),
        "v02_baseline": {"median_ns_per_op": round(base_ns, 2), "bytes_per_op": base_b, "allocs_per_op": base_a},
        "v03_cached": {"median_ns_per_op": round(up_ns, 2), "bytes_per_op": up_b, "allocs_per_op": up_a},
        "speedup_median": round(base_ns / max(up_ns, 1e-9), 4),
        "alloc_reduction_ratio": round(base_a / max(up_a, 1), 4),
    }


def bench_qa_parallel_and_calibration(tmp_dir: Path) -> Dict[str, Any]:
    """Paired wshard qa --workers 1 vs 4 throughput + strict vs robotics_teleop accuracy."""
    T = 120
    H, W = 224, 224
    n_clean = 24
    n_fault = 8
    rng = np.random.default_rng(123)
    ep_paths: List[Path] = []
    clean_ids: set = set()
    fault_ids: set = set()

    for i in range(n_clean):
        ep_id = f"teleop_clean_{i:03d}"
        clean_ids.add(ep_id)
        t = np.linspace(0.0, 4.5, T, dtype=np.float32)
        ep = Episode(id=ep_id, env_id="bimanual_contact", length=T)
        ep.observations["joint_pos"] = Channel(
            "joint_pos", DType.FLOAT32, [6],
            np.stack([np.sin(t + k * 0.4 + i * 0.1) for k in range(6)], axis=1).astype(np.float32),
        )
        # Binary gripper embedded in state vector
        grip = np.zeros((T, 1), dtype=np.float32)
        grip[25:65, 0] = 1.0
        ep.observations["state"] = Channel(
            "state", DType.FLOAT32, [3],
            np.concatenate([np.sin(t + i * 0.1)[:, None], np.cos(t)[:, None], grip], axis=1).astype(np.float32),
        )
        # Contact effort impulse
        effort = np.full((T, 2), 0.15, dtype=np.float32)
        effort[30, 0] = 38.0 + i * 0.2
        ep.observations["effort"] = Channel("effort", DType.FLOAT32, [2], effort)
        # Smooth Euler yaw crossing +π -> -π
        raw_yaw = np.linspace(2.4, 4.0, T, dtype=np.float64)
        wrapped = ((raw_yaw + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)
        ep.observations["eef_rpy"] = Channel(
            "eef_rpy", DType.FLOAT32, [3],
            np.stack([np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32), wrapped], axis=1),
        )
        # Realistic H.264 video camera (tests real video decode + frozen_frames check)
        rgb = _make_textured_video(T, H, W, seed=i)
        ep.observations["cam_rgb"] = encode_video_channel(
            "cam_rgb", rgb, codec="h264", fps=20.0, gop_size=15, crf=23
        )
        # 1 isolated dropped 20 Hz tick (50ms -> 170ms gap)
        ts = np.arange(T, dtype=np.int64) * 50_000_000
        ts[40:] += 120_000_000
        ep.timestamps_ns = ts
        p = tmp_dir / f"{ep_id}.wshard"
        save_wshard(ep, p)
        ep_paths.append(p)

    # 8 real faults (must be caught 8/8 under BOTH strict and robotics_teleop!)
    fault_specs = [
        ("fault_nan_0", "nan"),
        ("fault_inf_1", "inf"),
        ("fault_frozen_2", "frozen"),
        ("fault_frozen_3", "frozen"),
        ("fault_rail_4", "rail_1000"),
        ("fault_rail_5", "rail_1000"),
        ("fault_deg_6", "deg_180"),
        ("fault_chronic_gaps_7", "chronic_gaps"),
    ]
    for idx, (ep_id, kind) in enumerate(fault_specs):
        fault_ids.add(ep_id)
        t = np.linspace(0.0, 4.5, T, dtype=np.float32)
        ep = Episode(id=ep_id, env_id="bimanual_contact", length=T)
        jp = np.stack([np.sin(t + k * 0.4 + idx) for k in range(6)], axis=1).astype(np.float32)
        rpy = np.zeros((T, 3), dtype=np.float32)
        rgb = _make_textured_video(T, H, W, seed=100 + idx)
        ts = np.arange(T, dtype=np.int64) * 50_000_000

        if kind == "nan":
            jp[20, 0] = np.nan
        elif kind == "inf":
            jp[20, 1] = np.inf
        elif kind == "frozen":
            rgb[10:30] = rgb[10]
        elif kind == "rail_1000":
            jp[:] = 0.0
            jp[30, 0] = 1000.0
        elif kind == "deg_180":
            rpy[35, 2] = 180.0
        elif kind == "chronic_gaps":
            # 4 severe camera dropouts (>3x nominal dt -> exceeds max_gaps=2)
            for pos in (15, 30, 45, 60):
                ts[pos:] += 250_000_000

        ep.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [6], jp)
        ep.observations["eef_rpy"] = Channel("eef_rpy", DType.FLOAT32, [3], rpy)
        ep.observations["cam_rgb"] = encode_video_channel(
            "cam_rgb", rgb, codec="h264", fps=20.0, gop_size=15, crf=23
        )
        ep.timestamps_ns = ts
        p = tmp_dir / f"{ep_id}.wshard"
        save_wshard(ep, p)
        ep_paths.append(p)

    pack_path = pack_wshards(ep_paths, tmp_dir / "qa_corpus.wpack")

    cfg_strict = QAConfig.from_profile("strict")
    cfg_teleop = QAConfig.from_profile("robotics_teleop")

    rep_strict = run_qa(pack_path, config=cfg_strict, workers=1)
    rep_teleop_w1 = run_qa(pack_path, config=cfg_teleop, workers=1)

    strict_fp = sum(1 for e in rep_strict.episodes if e.episode_id in clean_ids and e.quarantined)
    strict_tp = sum(1 for e in rep_strict.episodes if e.episode_id in fault_ids and e.quarantined)
    teleop_fp = sum(1 for e in rep_teleop_w1.episodes if e.episode_id in clean_ids and e.quarantined)
    teleop_tp = sum(1 for e in rep_teleop_w1.episodes if e.episode_id in fault_ids and e.quarantined)

    assert teleop_fp == 0, f"Expected 0 false positives under robotics_teleop, got {teleop_fp}"
    assert teleop_tp == n_fault, f"Expected {n_fault}/{n_fault} fault recall, got {teleop_tp}"

    # Paired timing: match decoder_threads=1 across workers=1/4/8 for true CPU-thread
    # scaling (eliminating the tc=4 vs tc=1 confounder), AND separately record default
    # workers=1 auto-threads wall time. Pool is cleared cleanly before every run.
    w1_auto_secs: List[float] = []
    w1_tc1_secs: List[float] = []
    w4_secs: List[float] = []
    w8_secs: List[float] = []
    d_ref = rep_teleop_w1.to_dict()
    d_ref.pop("elapsed_sec", None)
    prev_env = os.environ.get("WSHARD_DECODER_THREADS")
    try:
        for _ in range(3):
            if "WSHARD_DECODER_THREADS" in os.environ:
                del os.environ["WSHARD_DECODER_THREADS"]
            clear_video_decoder_pool()
            t0 = time.perf_counter()
            r1a = run_qa(pack_path, config=cfg_teleop, workers=1)
            w1_auto_secs.append(time.perf_counter() - t0)

            os.environ["WSHARD_DECODER_THREADS"] = "1"
            clear_video_decoder_pool()
            t0 = time.perf_counter()
            r1 = run_qa(pack_path, config=cfg_teleop, workers=1)
            w1_tc1_secs.append(time.perf_counter() - t0)

            clear_video_decoder_pool()
            t0 = time.perf_counter()
            r4 = run_qa(pack_path, config=cfg_teleop, workers=4)
            w4_secs.append(time.perf_counter() - t0)

            clear_video_decoder_pool()
            t0 = time.perf_counter()
            r8 = run_qa(pack_path, config=cfg_teleop, workers=8)
            w8_secs.append(time.perf_counter() - t0)

            for r in (r1a, r1, r4, r8):
                rd = r.to_dict()
                rd.pop("elapsed_sec", None)
                assert rd == d_ref
    finally:
        if prev_env is None:
            os.environ.pop("WSHARD_DECODER_THREADS", None)
        else:
            os.environ["WSHARD_DECODER_THREADS"] = prev_env
        clear_video_decoder_pool()

    w1_auto_med = statistics.median(w1_auto_secs)
    w1_tc1_med = statistics.median(w1_tc1_secs)
    w4_med = statistics.median(w4_secs)
    w8_med = statistics.median(w8_secs)

    return {
        "corpus_kind": "synthetic_contact_teleop_stress",
        "corpus_episodes": n_clean + n_fault,
        "clean_teleop_episodes": n_clean,
        "injected_fault_episodes": n_fault,
        "video_spec": f"h264 {W}x{H} {T}f gop=15",
        "calibration": {
            "strict_v02": {
                "clean_false_quarantines": strict_fp,
                "clean_false_quarantine_rate": round(strict_fp / n_clean, 4),
                "real_fault_recall": f"{strict_tp}/{n_fault}",
            },
            "robotics_teleop_v03": {
                "clean_false_quarantines": teleop_fp,
                "clean_false_quarantine_rate": round(teleop_fp / n_clean, 4),
                "real_fault_recall": f"{teleop_tp}/{n_fault}",
            },
        },
        "parallel_throughput": {
            "rounds": 3,
            "workers_1_auto_decoder_threads_median_sec": round(w1_auto_med, 4),
            "workers_1_tc1_median_sec": round(w1_tc1_med, 4),
            "workers_4_tc1_median_sec": round(w4_med, 4),
            "workers_8_tc1_median_sec": round(w8_med, 4),
            "speedup_w4_vs_w1_tc1": round(w1_tc1_med / max(w4_med, 1e-9), 4),
            "speedup_w8_vs_w1_tc1": round(w1_tc1_med / max(w8_med, 1e-9), 4),
            "speedup_w8_vs_w1_auto": round(w1_auto_med / max(w8_med, 1e-9), 4),
            "bit_identical_json": True,
        },
    }


def _git_metadata() -> Tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(ROOT), text=True
            ).strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", True


def main() -> None:
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    git_sha, git_dirty = _git_metadata()
    with tempfile.TemporaryDirectory(prefix="wshard_v03_bench_") as td:
        tmp_dir = Path(td)
        py_vid = bench_python_video_seek(tmp_dir)
        go_vid = bench_go_wpack_video_seek()
        qa_res = bench_qa_parallel_and_calibration(tmp_dir)

    receipt: Dict[str, Any] = {
        "schema": "wshard.bench.v03.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "python_wpack_video_seek": py_vid,
        "go_wpack_video_seek": go_vid,
        "qa_calibration_and_workers": qa_res,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
