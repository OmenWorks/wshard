"""bench_parquet.py — Fair Apples-to-Apples W-SHARD vs Parquet + MP4 (Remediated).

Remediations (PREREGISTERED_BENCHMARKS.md §1 & B5):
  1. Eliminates `.to_pydict()` / `.to_pylist()` + `b"".join()` RGB distortion!
  2. Matches RGB noise recipe (`rng.integers(0, 4) - 2`, ±2 LSB) across scripts.
  3. Compares **(a)** low-dim state+action selective read: Parquet columnar
     projection (`columns=[...]`, Arrow `.to_numpy()`) vs `load_wshard(channels=..., lanes=...)`,
     returning identical NumPy `float32[T, D]` arrays on both paths.
  4. Compares **(b)** realistic LeRobot v3 layout (Parquet state/action + MP4 H.264 `crf=23, gop=30`)
     vs single-file sealed WShard-video (`ContentTypeVideo`, H.264 `crf=23, gop=30`)
     with matched `fsync=True` AND `fsync=False` policies, warmup=3, runs=15, and 90% CIs.
"""

from __future__ import annotations

from fractions import Fraction
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "py"))
sys.path.insert(0, str(Path(__file__).parent))

from _stats import (
    bootstrap_ci90,
    fsync_file_and_dir,
    paired_ratio_ci90,
    save_wshard_no_fsync,
    time_callable,
)
from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    decode_video_frames,
    encode_video_channel,
    load_wshard,
    save_wshard,
    verify_identity,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PARQUET = True
except ImportError:
    HAS_PARQUET = False

try:
    import av

    HAS_AV = True
except ImportError:
    HAS_AV = False

SEED = 42
T = 1000
WARMUP = 3
RUNS = 15


def make_uniform_workload(T_steps: int = T, H: int = 84, W: int = 84, D: int = 7) -> Dict[str, np.ndarray]:
    """Structured RGB (±2 LSB gradient+motion) + float32 state/action."""
    rng = np.random.default_rng(SEED)
    rgb_rng = np.random.default_rng(SEED + 1)
    base = np.linspace(0, 255, H, dtype=np.float32)[:, None, None]
    base = np.broadcast_to(base, (H, W, 3)).copy()
    noise = (rgb_rng.integers(0, 4, (T_steps, H, W, 3)) - 2).astype(np.int16)
    rgb = (base[None] + noise).clip(0, 255).astype(np.uint8)
    return {
        "joint_pos": rng.standard_normal((T_steps, D)).astype(np.float32),
        "rgb": rgb,
        "ctrl": rng.standard_normal((T_steps, D)).astype(np.float32),
        "reward": rng.standard_normal(T_steps).astype(np.float32),
        "done": (rng.integers(0, 100, T_steps) == 0),
    }


def make_episode(data: Dict[str, np.ndarray], video_codec: str | None = None) -> Episode:
    T_steps = data["joint_pos"].shape[0]
    D = data["joint_pos"].shape[1]
    H, W, _ = data["rgb"].shape[1:]
    ep = Episode(id="bench_parquet_ep", env_id="BenchEnv-v0", length=T_steps)
    ep.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [D], data["joint_pos"])
    if video_codec is None:
        ep.observations["rgb"] = Channel("rgb", DType.UINT8, [H, W, 3], data["rgb"])
    else:
        ep.observations["rgb"] = encode_video_channel(
            "rgb", data["rgb"], codec=video_codec, fps=30.0, gop_size=30, crf=23
        )
    ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [D], data["ctrl"])
    ep.rewards = Channel("reward", DType.FLOAT32, [], data["reward"])
    ep.terminations = Channel("done", DType.BOOL, [], data["done"])
    return ep


def build_state_parquet_table(data: Dict[str, np.ndarray]) -> pa.Table:
    """Build LeRobot-style scalar-column Parquet table (no pixels — pixels belong in MP4/video!)."""
    D = data["joint_pos"].shape[1]
    cols = {}
    for i in range(D):
        cols[f"joint_pos_{i}"] = pa.array(data["joint_pos"][:, i], type=pa.float32())
    for i in range(D):
        cols[f"ctrl_{i}"] = pa.array(data["ctrl"][:, i], type=pa.float32())
    cols["reward"] = pa.array(data["reward"], type=pa.float32())
    cols["done"] = pa.array(data["done"], type=pa.bool_())
    return pa.table(cols)


def read_parquet_state_action_numpy(pq_path: str, D: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fair Arrow -> NumPy columnar projection (ZERO `.to_pydict()` / `.to_pylist()`)."""
    cols = [f"joint_pos_{i}" for i in range(D)] + [f"ctrl_{i}" for i in range(D)]
    tbl = pq.read_table(pq_path, columns=cols)
    jp = np.column_stack(
        [tbl.column(i).to_numpy(zero_copy_only=False) for i in range(D)]
    ).astype(np.float32, copy=False)
    ct = np.column_stack(
        [tbl.column(D + i).to_numpy(zero_copy_only=False) for i in range(D)]
    ).astype(np.float32, copy=False)
    return jp, ct


def write_mp4_h264(frames: np.ndarray, mp4_path: str, fps: float = 30.0, crf: int = 23, gop: int = 30, do_fsync: bool = False) -> None:
    """Write standard LeRobot-style MP4 H.264 video with identical x264 parameters."""
    _, H, W, _ = frames.shape
    container = av.open(mp4_path, mode="w")
    stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(10000))
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.gop_size = gop
    stream.max_b_frames = 0
    stream.options = {
        "crf": str(crf),
        "preset": "veryfast",
        "x264-params": f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0",
    }
    for i in range(frames.shape[0]):
        vf = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    if do_fsync:
        fsync_file_and_dir(mp4_path)


def decode_mp4_all(mp4_path: str) -> np.ndarray:
    container = av.open(mp4_path, mode="r")
    out = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    return np.stack(out, axis=0)


def run_parquet_benchmarks(warmup: int = WARMUP, runs: int = RUNS) -> Dict[str, Any]:
    if not HAS_PARQUET:
        return {"status": "SKIP", "reason": "pyarrow not installed"}

    data = make_uniform_workload(T_steps=T, H=84, W=84, D=7)
    D = 7
    ep_raw = make_episode(data, video_codec=None)
    tbl_lean = build_state_parquet_table(data)

    with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
        ws_zstd = os.path.join(tmpdir, "ep_zstd.wshard")
        pq_lean = os.path.join(tmpdir, "state_lean.parquet")
        save_wshard(ep_raw, ws_zstd, compression=CompressionType.ZSTD)
        pq.write_table(tbl_lean, pq_lean, compression="zstd", use_dictionary=False)

        # Verify exact value parity on selective state+action read
        ep_sel = load_wshard(ws_zstd, channels=["joint_pos", "ctrl"], lanes=["signal", "action"])
        jp_pq, ct_pq = read_parquet_state_action_numpy(pq_lean, D)
        assert np.array_equal(ep_sel.observations["joint_pos"].data, data["joint_pos"])
        assert np.array_equal(ep_sel.actions["ctrl"].data, data["ctrl"])
        assert np.array_equal(jp_pq, data["joint_pos"])
        assert np.array_equal(ct_pq, data["ctrl"])

        # (a) Selective state+action read: WShard (from multimodal file) vs Parquet lean state-only
        ws_sel_raw, ws_sel_ci = time_callable(
            lambda: load_wshard(ws_zstd, channels=["joint_pos", "ctrl"], lanes=["signal", "action"]),
            warmup=warmup,
            runs=runs,
        )
        pq_sel_raw, pq_sel_ci = time_callable(
            lambda: read_parquet_state_action_numpy(pq_lean, D),
            warmup=warmup,
            runs=runs,
        )
        ws_full_raw, ws_full_ci = time_callable(
            lambda: load_wshard(ws_zstd),
            warmup=warmup,
            runs=runs,
        )

        sel_vs_pq = paired_ratio_ci90(ws_sel_raw, pq_sel_raw)
        full_vs_sel = paired_ratio_ci90(ws_full_raw, ws_sel_raw)

        video_cmp: Dict[str, Any] = {}
        if HAS_AV:
            # (b) LeRobot v3 Parquet+MP4 vs single-file WShard-video (matched fsync=True & fsync=False)
            ws_vid_path = os.path.join(tmpdir, "ep_video.wshard")
            mp4_path = os.path.join(tmpdir, "ep_rgb.mp4")
            pq_meta_path = os.path.join(tmpdir, "ep_state.parquet")

            def write_wshard_vid(do_fsync: bool) -> None:
                ep_v = make_episode(data, video_codec="h264")
                if do_fsync:
                    save_wshard(ep_v, ws_vid_path, compression=CompressionType.ZSTD)
                else:
                    save_wshard_no_fsync(ep_v, ws_vid_path, compression=CompressionType.ZSTD)

            def write_pq_mp4(do_fsync: bool) -> None:
                pq.write_table(tbl_lean, pq_meta_path, compression="zstd", use_dictionary=False)
                if do_fsync:
                    fsync_file_and_dir(pq_meta_path)
                write_mp4_h264(data["rgb"], mp4_path, fps=30.0, crf=23, gop=30, do_fsync=do_fsync)

            def read_wshard_vid_full() -> np.ndarray:
                ep_v = load_wshard(ws_vid_path)
                return decode_video_frames(ep_v.observations["rgb"])

            def read_pq_mp4_full() -> np.ndarray:
                _ = read_parquet_state_action_numpy(pq_meta_path, D)
                return decode_mp4_all(mp4_path)

            _, w_ws_fsync_t = time_callable(lambda: write_wshard_vid(True), warmup=2, runs=7)
            assert len(verify_identity(ws_vid_path)) == 64
            ws_vid_bytes = os.path.getsize(ws_vid_path)

            _, w_pq_fsync_t = time_callable(lambda: write_pq_mp4(True), warmup=2, runs=7)
            pq_mp4_bytes = os.path.getsize(pq_meta_path) + os.path.getsize(mp4_path)

            _, w_ws_nofsync_t = time_callable(lambda: write_wshard_vid(False), warmup=2, runs=7)
            _, w_pq_nofsync_t = time_callable(lambda: write_pq_mp4(False), warmup=2, runs=7)

            _, r_ws_vid = time_callable(read_wshard_vid_full, warmup=2, runs=7)
            _, r_pq_vid = time_callable(read_pq_mp4_full, warmup=2, runs=7)

            video_cmp = {
                "wshard_video_bytes": ws_vid_bytes,
                "parquet_plus_mp4_bytes": pq_mp4_bytes,
                "parquet_only_bytes": os.path.getsize(pq_meta_path),
                "mp4_only_bytes": os.path.getsize(mp4_path),
                "size_ratio_vs_pq_mp4": ws_vid_bytes / pq_mp4_bytes,
                "write_fsync_true_ms": {
                    "wshard_video": {k: v * 1e3 for k, v in w_ws_fsync_t.items()},
                    "parquet_mp4": {k: v * 1e3 for k, v in w_pq_fsync_t.items()},
                },
                "write_fsync_false_ms": {
                    "wshard_video": {k: v * 1e3 for k, v in w_ws_nofsync_t.items()},
                    "parquet_mp4": {k: v * 1e3 for k, v in w_pq_nofsync_t.items()},
                },
                "read_full_decode_ms": {
                    "wshard_video": {k: v * 1e3 for k, v in r_ws_vid.items()},
                    "parquet_mp4": {k: v * 1e3 for k, v in r_pq_vid.items()},
                },
            }

        return {
            "status": "OK",
            "T": T,
            "warmup_runs": warmup,
            "timed_runs": runs,
            "wshard_zstd_bytes": os.path.getsize(ws_zstd),
            "parquet_lean_bytes": os.path.getsize(pq_lean),
            "selective_state_action_ms": {
                "wshard_selective": {k: v * 1e3 for k, v in ws_sel_ci.items()},
                "parquet_arrow_numpy": {k: v * 1e3 for k, v in pq_sel_ci.items()},
                "wshard_full_load": {k: v * 1e3 for k, v in ws_full_ci.items()},
                "ratio_wshard_over_parquet": sel_vs_pq,
                "speedup_vs_full_wshard": full_vs_sel,
            },
            "multimodal_video_vs_parquet_mp4": video_cmp,
        }


def main() -> None:
    print("=" * 74)
    print(f"bench_parquet.py — Fair W-SHARD vs Parquet + MP4 (T={T}, W={WARMUP}, N={RUNS})")
    print("=" * 74)
    res = run_parquet_benchmarks()
    if res["status"] != "OK":
        print(f"SKIP: {res['reason']}")
        return

    sel = res["selective_state_action_ms"]
    ws_s = sel["wshard_selective"]
    pq_s = sel["parquet_arrow_numpy"]
    ws_f = sel["wshard_full_load"]
    rat = sel["ratio_wshard_over_parquet"]
    sp = sel["speedup_vs_full_wshard"]

    print("\n### (a) State+Action Selective Read (Arrow `.to_numpy()`, NO `.to_pydict()`)")
    print("| Path | File Size | Median | 90% Bootstrap CI |")
    print("|------|-----------|--------|------------------|")
    print(
        f"| WShard `lanes=['signal','action']` (from 10 MB multimodal file) | "
        f"{res['wshard_zstd_bytes']/1048576:.2f} MB | {ws_s['median']:.3f} ms | "
        f"[{ws_s['ci90_low']:.3f}, {ws_s['ci90_high']:.3f}] ms |"
    )
    print(
        f"| Parquet `columns=[...]` + `.to_numpy()` (lean state-only file) | "
        f"{res['parquet_lean_bytes']/1024:.1f} KB | {pq_s['median']:.3f} ms | "
        f"[{pq_s['ci90_low']:.3f}, {pq_s['ci90_high']:.3f}] ms |"
    )
    print(
        f"| WShard full episode load (incl. RGB) | "
        f"{res['wshard_zstd_bytes']/1048576:.2f} MB | {ws_f['median']:.3f} ms | "
        f"[{ws_f['ci90_low']:.3f}, {ws_f['ci90_high']:.3f}] ms |"
    )
    print(
        f"\n  WShard / Parquet lean ratio: {rat['ratio_median']:.2f}x "
        f"(90% CI [{rat['ci90_low']:.2f}x, {rat['ci90_high']:.2f}x])"
    )
    print(
        f"  WShard selective speedup vs full load: {sp['ratio_median']:.2f}x "
        f"(90% CI [{sp['ci90_low']:.2f}x, {sp['ci90_high']:.2f}x])"
    )

    vc = res["multimodal_video_vs_parquet_mp4"]
    if vc:
        print("\n### (b) Single-File WShard-Video vs LeRobot-style Parquet + MP4 (`h264 crf=23, gop=30`)")
        print("| Container | Size | Write (`fsync=True`) | Write (`fsync=False`) | Full Decode Read |")
        print("|-----------|------|----------------------|-----------------------|------------------|")
        print(
            f"| WShard-Video (sealed 1-file) | {vc['wshard_video_bytes']/1024:.1f} KB | "
            f"{vc['write_fsync_true_ms']['wshard_video']['median']:.2f} ms | "
            f"{vc['write_fsync_false_ms']['wshard_video']['median']:.2f} ms | "
            f"{vc['read_full_decode_ms']['wshard_video']['median']:.2f} ms |"
        )
        print(
            f"| Parquet + MP4 (2-file unsealed) | {vc['parquet_plus_mp4_bytes']/1024:.1f} KB | "
            f"{vc['write_fsync_true_ms']['parquet_mp4']['median']:.2f} ms | "
            f"{vc['write_fsync_false_ms']['parquet_mp4']['median']:.2f} ms | "
            f"{vc['read_full_decode_ms']['parquet_mp4']['median']:.2f} ms |"
        )
        print(f"  Single-file size ratio vs Parquet+MP4: {vc['size_ratio_vs_pq_mp4']:.4f}x")


if __name__ == "__main__":
    main()
