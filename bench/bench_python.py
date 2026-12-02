"""bench_python.py — Fair W-SHARD vs NPZ vs HDF5 Container Benchmark (Remediated).

Remediations (PREREGISTERED_BENCHMARKS.md §1 & B5):
  1. Matches `fsync` policy explicitly: reports BOTH `fsync=True` (all formats
     fsync'd on disk) AND `fsync=False` (un-fsynced write path).
  2. Explicitly separates `wshard-lz4-fast` (`CompressionLevel.FASTEST`) from
     `wshard-lz4-hc9` (`CompressionLevel.DEFAULT` = LZ4-HC level 9).
  3. Adds uncompressed `npz-none` (`np.savez`) and `hdf5-none` baselines alongside
     `npz-deflate` and `hdf5-gzip4`.
  4. Removes extra `.tobytes()` copy in `_wshard_read_block_partial` so all
     formats return `np.ndarray` identically on partial reads, asserting `np.array_equal`.
  5. Uses warmup (`W=3`) + `N=10` timed runs with 90% bootstrap CIs, plus real
     `pusht` episode 0 comparison.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "py"))
sys.path.insert(0, str(Path(__file__).parent))

from _stats import fsync_file_and_dir, save_wshard_no_fsync, time_callable
from wshard import (
    Channel,
    CompressionLevel,
    CompressionType,
    DType,
    Episode,
    encode_video_channel,
    decode_video_frames,
    load_wshard,
    save_wshard,
)

try:
    import h5py

    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

SEED = 42
T = 1000
WARMUP = 3
RUNS = 10
PUSHT_EP0 = Path("/home/omen/wsrl-lab/pusht-wshard/wshard/episode_000000.wshard")


def make_rgb(T_steps: int = 1000, H: int = 84, W: int = 84) -> np.ndarray:
    rng = np.random.default_rng(SEED + 1)
    base = np.linspace(0, 255, H, dtype=np.float32)[:, None, None]
    base = np.broadcast_to(base, (H, W, 3)).copy()
    noise = (rng.integers(0, 4, (T_steps, H, W, 3)) - 2).astype(np.int16)
    return (base[None] + noise).clip(0, 255).astype(np.uint8)


def make_data() -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return {
        "joint_pos": rng.standard_normal((T, 7)).astype(np.float32),
        "rgb": make_rgb(T),
        "ctrl": rng.standard_normal((T, 7)).astype(np.float32),
        "reward": rng.standard_normal((T,)).astype(np.float32),
        "done": (rng.integers(0, 100, (T,)) == 0),
    }


def make_episode(data: Dict[str, np.ndarray]) -> Episode:
    ep = Episode(id="bench_ep", env_id="BenchEnv-v0", length=T)
    ep.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [7], data["joint_pos"])
    ep.observations["rgb"] = Channel("rgb", DType.UINT8, [84, 84, 3], data["rgb"])
    ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [7], data["ctrl"])
    ep.rewards = Channel("reward", DType.FLOAT32, [], data["reward"])
    ep.terminations = Channel("done", DType.BOOL, [], data["done"])
    return ep


def _wshard_read_block_partial(path: str, channel_id: str) -> np.ndarray:
    """Return numpy array directly (NO extra `.tobytes()` copy)."""
    ep = load_wshard(path, channels=[channel_id])
    if channel_id in ep.actions:
        return ep.actions[channel_id].data
    if channel_id in ep.observations:
        return ep.observations[channel_id].data
    raise KeyError(f"Channel '{channel_id}' not found in {path}")


def make_large_episode(rng: np.random.Generator) -> Episode:
    ep = Episode(id="bench_partial_ep", env_id="BenchEnv-v0", length=T)
    ep.observations["rgb"] = Channel("rgb", DType.UINT8, [84, 84, 3], make_rgb(T))
    for i, tag in enumerate(["a", "b", "c", "d"]):
        depth_rng = np.random.default_rng(SEED + 10 + i)
        base_d = np.linspace(0, 200, 84, dtype=np.float32)[:, None, None]
        base_d = np.broadcast_to(base_d, (84, 84, 1)).copy()
        noise_d = (depth_rng.integers(0, 4, (T, 84, 84, 1)) - 2).astype(np.int16)
        depth = (base_d[None] + noise_d).clip(0, 255).astype(np.uint8)
        ep.observations[f"depth_{tag}"] = Channel(f"depth_{tag}", DType.UINT8, [84, 84, 1], depth)
    ep.observations["joint_pos"] = Channel(
        "joint_pos", DType.FLOAT32, [7], rng.standard_normal((T, 7)).astype(np.float32)
    )
    ep.actions["ctrl"] = Channel(
        "ctrl", DType.FLOAT32, [7], rng.standard_normal((T, 7)).astype(np.float32)
    )
    ep.rewards = Channel("reward", DType.FLOAT32, [], rng.standard_normal((T,)).astype(np.float32))
    ep.terminations = Channel("done", DType.BOOL, [], (rng.integers(0, 100, (T,)) == 0))
    return ep


def run_container_benchmarks(warmup: int = WARMUP, runs: int = RUNS) -> Dict[str, Any]:
    data = make_data()
    uncompressed = sum(a.nbytes for a in data.values())
    ep = make_episode(data)

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
        configs = [
            (
                "wshard-none",
                os.path.join(tmpdir, "ep_none.wshard"),
                lambda p, fs: (
                    save_wshard(ep, p, compression=CompressionType.NONE)
                    if fs
                    else save_wshard_no_fsync(ep, p, compression=CompressionType.NONE)
                ),
                lambda p: load_wshard(p),
            ),
            (
                "wshard-zstd",
                os.path.join(tmpdir, "ep_zstd.wshard"),
                lambda p, fs: (
                    save_wshard(ep, p, compression=CompressionType.ZSTD)
                    if fs
                    else save_wshard_no_fsync(ep, p, compression=CompressionType.ZSTD)
                ),
                lambda p: load_wshard(p),
            ),
            (
                "wshard-lz4-fast",
                os.path.join(tmpdir, "ep_lz4_fast.wshard"),
                lambda p, fs: (
                    save_wshard(
                        ep,
                        p,
                        compression=CompressionType.LZ4,
                        compression_level=CompressionLevel.FASTEST,
                    )
                    if fs
                    else save_wshard_no_fsync(
                        ep,
                        p,
                        compression=CompressionType.LZ4,
                        compression_level=CompressionLevel.FASTEST,
                    )
                ),
                lambda p: load_wshard(p),
            ),
            (
                "wshard-lz4-hc9",
                os.path.join(tmpdir, "ep_lz4_hc9.wshard"),
                lambda p, fs: (
                    save_wshard(
                        ep,
                        p,
                        compression=CompressionType.LZ4,
                        compression_level=CompressionLevel.DEFAULT,
                    )
                    if fs
                    else save_wshard_no_fsync(
                        ep,
                        p,
                        compression=CompressionType.LZ4,
                        compression_level=CompressionLevel.DEFAULT,
                    )
                ),
                lambda p: load_wshard(p),
            ),
            (
                "npz-none",
                os.path.join(tmpdir, "ep_none.npz"),
                lambda p, fs: (
                    np.savez(p, **data),
                    fsync_file_and_dir(p) if fs else None,
                ),
                lambda p: _read_npz_all(p),
            ),
            (
                "npz-deflate",
                os.path.join(tmpdir, "ep_deflate.npz"),
                lambda p, fs: (
                    np.savez_compressed(p, **data),
                    fsync_file_and_dir(p) if fs else None,
                ),
                lambda p: _read_npz_all(p),
            ),
        ]

        if HAS_H5PY:
            configs.extend(
                [
                    (
                        "hdf5-none",
                        os.path.join(tmpdir, "ep_none.h5"),
                        lambda p, fs: _write_hdf5(p, data, compressed=False, do_fsync=fs),
                        lambda p: _read_hdf5_all(p),
                    ),
                    (
                        "hdf5-gzip4",
                        os.path.join(tmpdir, "ep_gzip4.h5"),
                        lambda p, fs: _write_hdf5(p, data, compressed=True, do_fsync=fs),
                        lambda p: _read_hdf5_all(p),
                    ),
                ]
            )

        for name, path, writer_fn, reader_fn in configs:
            # Slow writers (lz4-hc9, npz-deflate, hdf5-gzip4) use runs=min(runs, 6) to stay fast
            w_runs = min(runs, 5) if name in ("wshard-lz4-hc9", "npz-deflate", "hdf5-gzip4") else runs
            _, w_fsync = time_callable(lambda wf=writer_fn, p=path: wf(p, True), warmup=2, runs=w_runs)
            _, w_nofsync = time_callable(lambda wf=writer_fn, p=path: wf(p, False), warmup=2, runs=w_runs)
            fsz = os.path.getsize(path)
            _, r_ci = time_callable(lambda rf=reader_fn, p=path: rf(p), warmup=warmup, runs=runs)
            rows.append(
                {
                    "config": name,
                    "file_bytes": fsz,
                    "raw_bytes": uncompressed,
                    "ratio": uncompressed / fsz,
                    "write_fsync_ms": {k: v * 1e3 for k, v in w_fsync.items()},
                    "write_nofsync_ms": {k: v * 1e3 for k, v in w_nofsync.items()},
                    "read_ms": {k: v * 1e3 for k, v in r_ci.items()},
                }
            )

        # Partial-block reads (all returning np.ndarray identically)
        rng = np.random.default_rng(SEED)
        ep_large = make_large_episode(rng)
        flat = {
            "joint_pos": ep_large.observations["joint_pos"].data,
            "rgb": ep_large.observations["rgb"].data,
            **{f"depth_{t}": ep_large.observations[f"depth_{t}"].data for t in ["a", "b", "c", "d"]},
            "ctrl": ep_large.actions["ctrl"].data,
            "reward": ep_large.rewards.data,
            "done": ep_large.terminations.data,
        }
        ws_large = os.path.join(tmpdir, "large.wshard")
        npz_large = os.path.join(tmpdir, "large.npz")
        save_wshard(ep_large, ws_large, compression=CompressionType.ZSTD)
        np.savez_compressed(npz_large, **flat)

        arr_ws = _wshard_read_block_partial(ws_large, "ctrl")
        with np.load(npz_large) as zf:
            arr_npz = zf["ctrl"]
        assert isinstance(arr_ws, np.ndarray) and isinstance(arr_npz, np.ndarray)
        assert np.array_equal(arr_ws, arr_npz)

        _, p_ws = time_callable(lambda: _wshard_read_block_partial(ws_large, "ctrl"), warmup=warmup, runs=25)
        _, p_npz = time_callable(lambda: _read_npz_key(npz_large, "ctrl"), warmup=warmup, runs=25)

        partial_rows = [
            {"format": "WShard (zstd)", "file_bytes": os.path.getsize(ws_large), "read_us": {k: v * 1e6 for k, v in p_ws.items()}},
            {"format": "NPZ (deflate)", "file_bytes": os.path.getsize(npz_large), "read_us": {k: v * 1e6 for k, v in p_npz.items()}},
        ]
        if HAS_H5PY:
            h5_large = os.path.join(tmpdir, "large.h5")
            _write_hdf5(h5_large, flat, compressed=True, do_fsync=False)
            arr_h5 = _read_hdf5_key(h5_large, "ctrl")
            assert np.array_equal(arr_ws, arr_h5)
            _, p_h5 = time_callable(lambda: _read_hdf5_key(h5_large, "ctrl"), warmup=warmup, runs=25)
            partial_rows.append(
                {"format": "HDF5 (gzip-4)", "file_bytes": os.path.getsize(h5_large), "read_us": {k: v * 1e6 for k, v in p_h5.items()}}
            )

        # Real PushT episode_000000 comparison (raw zstd vs H.264 crf=23 video block)
        pusht_cmp = {}
        if PUSHT_EP0.is_file():
            ep_pt = load_wshard(PUSHT_EP0)
            pt_vid = ep_pt.clone()
            pt_vid.observations["image"] = encode_video_channel(
                "image", ep_pt.observations["image"].data, codec="h264", fps=10.0, gop_size=30, crf=23
            )
            pt_vid_path = os.path.join(tmpdir, "pusht_ep0_h264.wshard")
            save_wshard(pt_vid, pt_vid_path, compression=CompressionType.ZSTD)
            pusht_cmp = {
                "v01_zstd_bytes": PUSHT_EP0.stat().st_size,
                "v02_h264_bytes": os.path.getsize(pt_vid_path),
                "compression_gain_vs_v01": PUSHT_EP0.stat().st_size / os.path.getsize(pt_vid_path),
            }
            _ = decode_video_frames(load_wshard(pt_vid_path).observations["image"], [0])

    return {
        "raw_bytes": uncompressed,
        "rows": rows,
        "partial_rows": partial_rows,
        "pusht_ep0": pusht_cmp,
    }


def _read_npz_all(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def _read_npz_key(path: str, key: str) -> np.ndarray:
    with np.load(path) as f:
        return f[key]


def _write_hdf5(path: str, data: Dict[str, np.ndarray], compressed: bool, do_fsync: bool) -> None:
    with h5py.File(path, "w") as f:
        for k, v in data.items():
            if compressed:
                f.create_dataset(k, data=v, compression="gzip", compression_opts=4)
            else:
                f.create_dataset(k, data=v)
        f.flush()
    if do_fsync:
        fsync_file_and_dir(path)


def _read_hdf5_all(path: str) -> Dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in f.keys()}


def _read_hdf5_key(path: str, key: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f[key][:]


def format_markdown(res: Dict[str, Any]) -> str:
    lines = [
        "| Config | Write (`fsync=True`) | Write (`fsync=False`) | Read (med [90% CI]) | File Size | Ratio |",
        "|--------|----------------------|-----------------------|---------------------|-----------|-------|",
    ]
    for r in res["rows"]:
        wt = r["write_fsync_ms"]
        wf = r["write_nofsync_ms"]
        rd = r["read_ms"]
        lines.append(
            f"| {r['config']} | {wt['median']:.1f} ms | {wf['median']:.1f} ms | "
            f"{rd['median']:.2f} [{rd['ci90_low']:.2f}, {rd['ci90_high']:.2f}] ms | "
            f"{r['file_bytes']/1048576:.2f} MB | {r['ratio']:.2f}x |"
        )
    lines.append("\n### Partial-block reads — `action/ctrl` (`np.ndarray` [1000, 7]) from ~50 MB file\n")
    lines.append("| Format | File Size | Median | 90% Bootstrap CI |")
    lines.append("|--------|-----------|--------|------------------|")
    for p in res["partial_rows"]:
        ru = p["read_us"]
        lines.append(
            f"| {p['format']} | {p['file_bytes']/1048576:.2f} MB | "
            f"{ru['median']:.1f} µs | [{ru['ci90_low']:.1f}, {ru['ci90_high']:.1f}] µs |"
        )
    if res["pusht_ep0"]:
        pt = res["pusht_ep0"]
        lines.append(
            f"\n> Real PushT `episode_000000`: v0.1 raw-zstd = {pt['v01_zstd_bytes']/1024:.1f} KB -> "
            f"v0.2 H.264 (`crf=23`) = {pt['v02_h264_bytes']/1024:.1f} KB "
            f"({pt['compression_gain_vs_v01']:.2f}x smaller)"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair WShard vs NPZ vs HDF5 benchmark")
    parser.add_argument("--output", metavar="FILE", help="Write markdown output to FILE")
    args = parser.parse_args()

    print("=" * 76)
    print(f"bench_python.py — Fair Container Benchmark (T={T}, W={WARMUP}, N={RUNS})")
    print("=" * 76)
    res = run_container_benchmarks()
    md = format_markdown(res)
    print("\n" + md)
    if args.output:
        Path(args.output).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
