"""bench_dataset.py — 1,000-Episode Dataset Scaling & .wpack vs Loose Files vs NPZ (Remediated).

Remediations (PREREGISTERED_BENCHMARKS.md §1, B4 & B5):
  1. Times WShard loose files, WShard `.wpack` bundle, and NPZ loose files
     INDEPENDENTLY (never interleaved in one combined loop).
  2. Runs discarded warmup (`W=3`) + `N=12` timed iterations with 90% bootstrap CIs.
  3. Measures real NPZ index-only baseline via `zipfile.ZipFile(p).namelist()`
     (instead of claiming `"n/a"`).
  4. Includes `.wpack` local mmap enumeration AND real local HTTP 206 Range-GET
     startup + selective episode read.
  5. Asserts exact `np.array_equal` value round-trip across ALL 1,000 episodes!
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "py"))
sys.path.insert(0, str(Path(__file__).parent))

from _stats import paired_ratio_ci90, time_callable
from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    HttpRangeReader,
    WPackReader,
    load_wshard,
    pack_wshards,
    save_wshard,
)
from wshard.wshard import HEADER_SIZE, INDEX_ENTRY_SIZE, MAGIC

SEED = 42
N_EPISODES = 1000
T = 200
JOINT_DIM = 14
CTRL_DIM = 14
WARMUP = 3
RUNS = 12


def make_episode(ep_idx: int, rng: np.random.Generator) -> Tuple[Episode, Dict[str, np.ndarray]]:
    """Deterministic `T=200`, 14-DoF robotics proprio+action episode (`D6-pack-1000` schema)."""
    joint_pos = rng.standard_normal((T, JOINT_DIM)).astype(np.float32)
    ctrl = rng.standard_normal((T, CTRL_DIM)).astype(np.float32)
    rew = rng.uniform(0.0, 1.0, T).astype(np.float32)
    done = np.zeros(T, dtype=np.bool_)
    done[-1] = True

    ep = Episode(id=f"ep_{ep_idx:04d}", env_id="AlohaArm-v0", length=T)
    ep.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [JOINT_DIM], joint_pos)
    ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [CTRL_DIM], ctrl)
    ep.rewards = Channel("reward", DType.FLOAT32, [], rew)
    ep.terminations = Channel("done", DType.BOOL, [], done)

    raw = {"joint_pos": joint_pos, "ctrl": ctrl, "reward": rew, "done": done}
    return ep, raw


def parse_wshard_header_and_index(path: str) -> List[str]:
    with open(path, "rb") as f:
        header = f.read(HEADER_SIZE)
        if len(header) < HEADER_SIZE or header[:4] != MAGIC:
            raise ValueError("Invalid WShard header")
        entry_count = struct.unpack("<I", header[12:16])[0]
        st_off = struct.unpack("<Q", header[16:24])[0]
        ds_off = struct.unpack("<Q", header[24:32])[0]
        index_data = f.read(entry_count * INDEX_ENTRY_SIZE)
        f.seek(st_off)
        st = f.read(ds_off - st_off)
        names = []
        for i in range(entry_count):
            off = i * INDEX_ENTRY_SIZE
            no = struct.unpack("<I", index_data[off + 8 : off + 12])[0]
            nl = struct.unpack("<H", index_data[off + 12 : off + 14])[0]
            names.append(st[no : no + nl].decode("utf-8"))
        return names


def parse_npz_index(path: str) -> List[str]:
    with zipfile.ZipFile(path, "r") as zf:
        return zf.namelist()


class _LocalRangeServer:
    def __init__(self, payload: bytes) -> None:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                rng_hdr = self.headers.get("Range", "")
                m = re.match(r"^bytes=(\d+)-(\d+)$", rng_hdr.strip())
                if not m:
                    self.send_response(416)
                    self.end_headers()
                    return
                s, e = int(m.group(1)), min(int(m.group(2)), len(payload) - 1)
                body = payload[s : e + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/pack1000.wpack"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_LocalRangeServer":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def run_dataset_benchmarks(
    n_episodes: int = N_EPISODES,
    warmup: int = WARMUP,
    runs: int = RUNS,
) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    episodes_and_raw = [make_episode(i, rng) for i in range(n_episodes)]

    with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
        ws_dir = os.path.join(tmpdir, "wshard_loose")
        npz_dir = os.path.join(tmpdir, "npz_loose")
        os.makedirs(ws_dir)
        os.makedirs(npz_dir)

        ws_paths = [os.path.join(ws_dir, f"ep_{i:04d}.wshard") for i in range(n_episodes)]
        npz_paths = [os.path.join(npz_dir, f"ep_{i:04d}.npz") for i in range(n_episodes)]
        wpack_path = os.path.join(tmpdir, "dataset.wpack")

        # 1. Independent write timing
        t0 = time.perf_counter()
        for i, (ep, _) in enumerate(episodes_and_raw):
            save_wshard(ep, ws_paths[i], compression=CompressionType.ZSTD)
        ws_write_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        for i, (_, raw) in enumerate(episodes_and_raw):
            np.savez_compressed(npz_paths[i], **raw)
        npz_write_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pack_wshards(ws_paths, wpack_path, compress_index=CompressionType.ZSTD)
        wpack_build_s = time.perf_counter() - t0

        # 2. Exact tensor round-trip verification across ALL 1,000 episodes!
        with WPackReader(wpack_path) as wp_reader:
            assert len(wp_reader.episode_ids()) == n_episodes
            for i, (_, raw) in enumerate(episodes_and_raw):
                ep_l = load_wshard(ws_paths[i])
                assert np.array_equal(ep_l.observations["joint_pos"].data, raw["joint_pos"])
                assert np.array_equal(ep_l.actions["ctrl"].data, raw["ctrl"])
                assert np.array_equal(ep_l.rewards.data, raw["reward"])
                assert np.array_equal(ep_l.terminations.data, raw["done"])

                ep_p = wp_reader.load_episode(f"ep_{i:04d}")
                assert np.array_equal(ep_p.actions["ctrl"].data, raw["ctrl"])

                with np.load(npz_paths[i]) as zf:
                    assert np.array_equal(zf["ctrl"], raw["ctrl"])

        # 3. Index-only enumeration (1,000 episodes) — independent timers + CIs
        def enum_wpack() -> List[str]:
            with WPackReader(wpack_path, use_mmap=True) as r:
                return r.episode_ids()

        def enum_wshard_loose() -> List[str]:
            # Equivalent episode-metadata enumeration (`episode_id`, `length_T`, CRC-verified meta)
            return [load_wshard(p, lanes=[]).id for p in ws_paths]

        def enum_wshard_raw_hdr() -> int:
            cnt = 0
            for p in ws_paths:
                cnt += len(parse_wshard_header_and_index(p))
            return cnt

        def enum_npz_loose() -> int:
            cnt = 0
            for p in npz_paths:
                cnt += len(parse_npz_index(p))
            return cnt

        wp_idx_raw, wp_idx_ci = time_callable(enum_wpack, warmup=warmup, runs=runs)
        ws_idx_raw, ws_idx_ci = time_callable(enum_wshard_loose, warmup=warmup, runs=runs)
        _, ws_hdr_ci = time_callable(enum_wshard_raw_hdr, warmup=warmup, runs=runs)
        npz_idx_raw, npz_idx_ci = time_callable(enum_npz_loose, warmup=warmup, runs=runs)

        # 4. Sequential full-read (1,000 episodes)
        def full_wpack() -> None:
            with WPackReader(wpack_path, use_mmap=True) as r:
                for eid in r.episode_ids():
                    _ = r.load_episode(eid)

        def full_wshard_loose() -> None:
            for p in ws_paths:
                _ = load_wshard(p)

        def full_npz_loose() -> None:
            for p in npz_paths:
                with np.load(p) as zf:
                    _ = {k: zf[k] for k in zf.files}

        _, wp_full_ci = time_callable(full_wpack, warmup=2, runs=5)
        _, ws_full_ci = time_callable(full_wshard_loose, warmup=2, runs=5)
        _, npz_full_ci = time_callable(full_npz_loose, warmup=2, runs=5)

        # 5. Real local HTTP Range-GET startup + single-episode selective read
        pack_bytes = Path(wpack_path).read_bytes()
        with _LocalRangeServer(pack_bytes) as srv:
            http_rr = HttpRangeReader(srv.url)
            with WPackReader(http_rr) as hr:
                startup_reqs = http_rr.request_count
                startup_bytes = http_rr.bytes_read
                ep_http = hr.load_episode("ep_0500", channels=["ctrl"], lanes=["action"])
                sel_reqs = http_rr.request_count - startup_reqs
                sel_bytes = http_rr.bytes_read - startup_bytes
                assert np.array_equal(ep_http.actions["ctrl"].data, episodes_and_raw[500][1]["ctrl"])

        return {
            "n_episodes": n_episodes,
            "T": T,
            "warmup_runs": warmup,
            "timed_runs": runs,
            "exact_roundtrip_verified": n_episodes,
            "disk_bytes": {
                "wpack": os.path.getsize(wpack_path),
                "wshard_loose": sum(os.path.getsize(p) for p in ws_paths),
                "npz_loose": sum(os.path.getsize(p) for p in npz_paths),
            },
            "write_sec": {
                "wshard_loose": ws_write_s,
                "npz_loose": npz_write_s,
                "wpack_from_loose": wpack_build_s,
            },
            "index_enum_ms": {
                "wpack": {k: v * 1e3 for k, v in wp_idx_ci.items()},
                "wshard_loose": {k: v * 1e3 for k, v in ws_idx_ci.items()},
                "wshard_loose_raw_header_only": {k: v * 1e3 for k, v in ws_hdr_ci.items()},
                "npz_namelist": {k: v * 1e3 for k, v in npz_idx_ci.items()},
                "speedup_wpack_vs_loose": paired_ratio_ci90(ws_idx_raw, wp_idx_raw),
                "speedup_wpack_vs_npz": paired_ratio_ci90(npz_idx_raw, wp_idx_raw),
            },
            "full_read_ms": {
                "wpack": {k: v * 1e3 for k, v in wp_full_ci.items()},
                "wshard_loose": {k: v * 1e3 for k, v in ws_full_ci.items()},
                "npz_loose": {k: v * 1e3 for k, v in npz_full_ci.items()},
            },
            "http_range": {
                "total_pack_bytes": len(pack_bytes),
                "startup_requests": startup_reqs,
                "startup_bytes": startup_bytes,
                "selective_ctrl_requests": sel_reqs,
                "selective_ctrl_bytes": sel_bytes,
            },
        }


def main() -> None:
    print("=" * 76)
    print(f"bench_dataset.py — {N_EPISODES}-Episode Scaling (.wpack vs Loose WShard vs NPZ)")
    print("=" * 76)
    res = run_dataset_benchmarks()
    idx = res["index_enum_ms"]
    fr = res["full_read_ms"]
    db = res["disk_bytes"]
    hr = res["http_range"]

    print(f"\nVerified exact np.array_equal round-trip across {res['exact_roundtrip_verified']}/{N_EPISODES} episodes.\n")
    print("| Metric (1,000 episodes) | WShard `.wpack` | WShard Loose | NPZ (`ZipFile.namelist`) |")
    print("|-------------------------|-----------------|--------------|--------------------------|")
    print(
        f"| Total disk size | {db['wpack']/1048576:.2f} MB | "
        f"{db['wshard_loose']/1048576:.2f} MB | {db['npz_loose']/1048576:.2f} MB |"
    )
    print(
        f"| Index scan (med [90% CI]) | "
        f"**{idx['wpack']['median']:.3f}** [{idx['wpack']['ci90_low']:.3f}, {idx['wpack']['ci90_high']:.3f}] ms | "
        f"{idx['wshard_loose']['median']:.2f} [{idx['wshard_loose']['ci90_low']:.2f}, {idx['wshard_loose']['ci90_high']:.2f}] ms | "
        f"{idx['npz_namelist']['median']:.2f} [{idx['npz_namelist']['ci90_low']:.2f}, {idx['npz_namelist']['ci90_high']:.2f}] ms |"
    )
    print(
        f"| Full read 1,000 eps (med) | {fr['wpack']['median']:.1f} ms | "
        f"{fr['wshard_loose']['median']:.1f} ms | {fr['npz_loose']['median']:.1f} ms |"
    )
    sp_l = idx["speedup_wpack_vs_loose"]
    sp_n = idx["speedup_wpack_vs_npz"]
    print(
        f"\n  `.wpack` index speedup vs loose `.wshard`: {sp_l['ratio_median']:.1f}x "
        f"(90% CI [{sp_l['ci90_low']:.1f}x, {sp_l['ci90_high']:.1f}x])"
    )
    print(
        f"  `.wpack` index speedup vs NPZ `namelist()`: {sp_n['ratio_median']:.1f}x "
        f"(90% CI [{sp_n['ci90_low']:.1f}x, {sp_n['ci90_high']:.1f}x])"
    )
    print(
        f"  HTTP 206 Range-GET: startup={hr['startup_requests']} reqs ({hr['startup_bytes']:,} B), "
        f"1-ep ctrl={hr['selective_ctrl_requests']} reqs ({hr['selective_ctrl_bytes']:,} B / "
        f"{100.0*hr['selective_ctrl_bytes']/hr['total_pack_bytes']:.3f}% of pack)"
    )


if __name__ == "__main__":
    main()
