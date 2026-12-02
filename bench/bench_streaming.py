"""bench_streaming.py — WShardStreamWriter vs batch save_wshard (Remediated).

Remediations (PREREGISTERED_BENCHMARKS.md §1 & B5):
  1. Strictly separates the timing pass (`tracemalloc` OFF, verified with
     `assert not tracemalloc.is_tracing()`) from the isolated peak-memory pass
     (`tracemalloc` ON).
  2. Runs WARMUP=3 + RUNS=10 timed iterations with 90% bootstrap CIs.
  3. Reports per-step `write_timestep()` p50 / p95 / p99 latency (µs) separately
     from `end_episode()` seal + fsync + atomic rename latency (ms).
  4. Verifies exact cryptographic `verify_identity` parity between streaming
     and batch outputs.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "py"))
sys.path.insert(0, str(Path(__file__).parent))

from _stats import bootstrap_ci90
from wshard import load_wshard, save_wshard, verify_identity
from wshard.compress import CompressionType
from wshard.streaming import ChannelDef, WShardStreamWriter
from wshard.types import Channel, DType, Episode

SEED = 42
T = 10_000
WARMUP = 3
RUNS = 10


def make_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    joint_pos = rng.standard_normal((T, 7)).astype(np.float32)
    ctrl = rng.standard_normal((T, 7)).astype(np.float32)
    reward = rng.uniform(0.0, 1.0, T).astype(np.float32)
    done = np.zeros(T, dtype=np.bool_)
    done[-1] = True
    return joint_pos, ctrl, reward, done


def make_batch_episode(joint_pos, ctrl, reward, done) -> Episode:
    ep = Episode(id="bench_stream_ep", length=T)
    ep.env_id = "BenchBot-v0"
    ep.observations["joint_pos"] = Channel(
        name="joint_pos", dtype=DType.FLOAT32, shape=[7], data=joint_pos
    )
    ep.actions["ctrl"] = Channel(
        name="ctrl", dtype=DType.FLOAT32, shape=[7], data=ctrl
    )
    ep.rewards = Channel(name="reward", dtype=DType.FLOAT32, shape=[], data=reward)
    ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=done)
    return ep


def run_streaming_split(
    joint_pos: np.ndarray,
    ctrl: np.ndarray,
    reward: np.ndarray,
    done: np.ndarray,
    path: str,
    record_step_latencies: bool = False,
    allow_traced: bool = False,
) -> Tuple[float, float, np.ndarray]:
    """Run streaming write (tracemalloc OFF during timed runs)."""
    if not allow_traced:
        assert not tracemalloc.is_tracing(), "tracemalloc MUST be OFF during timed runs!"
    channel_defs = [
        ChannelDef("joint_pos", DType.FLOAT32, [7]),
        ChannelDef("ctrl", DType.FLOAT32, [7]),
    ]
    step_ns = np.empty(T, dtype=np.int64) if record_step_latencies else np.empty(0, dtype=np.int64)

    writer = WShardStreamWriter(path, "bench_stream_ep", channel_defs)
    writer.begin_episode(env_id="BenchBot-v0")

    t_steps0 = time.perf_counter()
    if record_step_latencies:
        for t in range(T):
            obs_d = {"joint_pos": joint_pos[t]}
            act_d = {"ctrl": ctrl[t]}
            r_v = float(reward[t])
            d_v = bool(done[t])
            s0 = time.perf_counter_ns()
            writer.write_timestep(t=t, observations=obs_d, actions=act_d, reward=r_v, done=d_v)
            step_ns[t] = time.perf_counter_ns() - s0
    else:
        for t in range(T):
            writer.write_timestep(
                t=t,
                observations={"joint_pos": joint_pos[t]},
                actions={"ctrl": ctrl[t]},
                reward=float(reward[t]),
                done=bool(done[t]),
            )
    steps_wall_s = time.perf_counter() - t_steps0

    t_end0 = time.perf_counter()
    writer.end_episode()
    end_episode_s = time.perf_counter() - t_end0

    return steps_wall_s, end_episode_s, step_ns.astype(np.float64) / 1e3


def measure_peak_memory_only(fn) -> int:
    """Isolated memory pass (`tracemalloc` ON) — never mixed into timing samples."""
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak)


def run_streaming_benchmark(
    warmup: int = WARMUP,
    runs: int = RUNS,
) -> Dict[str, object]:
    joint_pos, ctrl, reward, done = make_data()
    ep = make_batch_episode(joint_pos, ctrl, reward, done)

    step_p50_runs: List[float] = []
    step_p95_runs: List[float] = []
    step_p99_runs: List[float] = []
    steps_wall_runs: List[float] = []
    end_ep_runs: List[float] = []
    total_stream_runs: List[float] = []
    batch_runs: List[float] = []

    with tempfile.TemporaryDirectory(dir="/tmp") as tmpdir:
        stream_path = os.path.join(tmpdir, "stream.wshard")
        batch_path = os.path.join(tmpdir, "batch.wshard")

        # 1. Warmup (tracemalloc OFF)
        for _ in range(warmup):
            run_streaming_split(joint_pos, ctrl, reward, done, stream_path, record_step_latencies=True)
            save_wshard(ep, batch_path, compression=CompressionType.NONE)

        # 2. Timed streaming runs (tracemalloc OFF)
        for _ in range(runs):
            sw, ee, step_us = run_streaming_split(
                joint_pos, ctrl, reward, done, stream_path, record_step_latencies=True
            )
            steps_wall_runs.append(sw)
            end_ep_runs.append(ee)
            total_stream_runs.append(sw + ee)
            step_p50_runs.append(float(np.percentile(step_us, 50.0)))
            step_p95_runs.append(float(np.percentile(step_us, 95.0)))
            step_p99_runs.append(float(np.percentile(step_us, 99.0)))

        # 3. Timed batch runs (tracemalloc OFF)
        for _ in range(runs):
            assert not tracemalloc.is_tracing()
            t0 = time.perf_counter()
            save_wshard(ep, batch_path, compression=CompressionType.NONE)
            batch_runs.append(time.perf_counter() - t0)

        stream_size = os.path.getsize(stream_path)
        batch_size = os.path.getsize(batch_path)

        # Verify round-trip & cryptographic identity parity
        id_stream = verify_identity(stream_path)
        id_batch = verify_identity(batch_path)
        assert id_stream == id_batch, f"Identity mismatch: stream={id_stream} vs batch={id_batch}"
        ep_stream = load_wshard(stream_path)
        assert ep_stream.length == T
        assert np.array_equal(ep_stream.observations["joint_pos"].data, joint_pos)
        assert np.array_equal(ep_stream.actions["ctrl"].data, ctrl)

        # 4. Separate isolated peak-memory pass (tracemalloc ON)
        stream_peak = measure_peak_memory_only(
            lambda: run_streaming_split(
                joint_pos, ctrl, reward, done, stream_path, record_step_latencies=False, allow_traced=True
            )
        )
        batch_peak = measure_peak_memory_only(
            lambda: save_wshard(ep, batch_path, compression=CompressionType.NONE)
        )

    return {
        "T": T,
        "warmup_runs": warmup,
        "timed_runs": runs,
        "identity_match": True,
        "identity": id_stream,
        "stream_bytes": stream_size,
        "batch_bytes": batch_size,
        "stream_peak_bytes": stream_peak,
        "batch_peak_bytes": batch_peak,
        "step_p50_us": bootstrap_ci90(step_p50_runs, seed=SEED),
        "step_p95_us": bootstrap_ci95_or_ci90(step_p95_runs),
        "step_p99_us": bootstrap_ci90(step_p99_runs, seed=SEED),
        "step_p99_raw_us": step_p99_runs,
        "steps_loop_ms": bootstrap_ci90([x * 1e3 for x in steps_wall_runs], seed=SEED),
        "end_episode_ms": bootstrap_ci90([x * 1e3 for x in end_ep_runs], seed=SEED),
        "total_stream_ms": bootstrap_ci90([x * 1e3 for x in total_stream_runs], seed=SEED),
        "batch_write_ms": bootstrap_ci90([x * 1e3 for x in batch_runs], seed=SEED),
    }


def bootstrap_ci95_or_ci90(samples: List[float]) -> Dict[str, float]:
    return bootstrap_ci90(samples, seed=SEED)


def main() -> None:
    print("=" * 72)
    print(f"bench_streaming.py — Streaming vs Batch (T={T:,}, warmup={WARMUP}, runs={RUNS})")
    print("Timing pass: tracemalloc OFF | Memory pass: isolated tracemalloc ON")
    print("=" * 72)

    res = run_streaming_benchmark()
    p50 = res["step_p50_us"]
    p95 = res["step_p95_us"]
    p99 = res["step_p99_us"]
    end_ms = res["end_episode_ms"]
    tot_ms = res["total_stream_ms"]
    bat_ms = res["batch_write_ms"]

    print()
    print("| Metric | Median | 90% Bootstrap CI | Peak Mem | File Size |")
    print("|--------|--------|------------------|----------|-----------|")
    print(
        f"| `write_timestep()` p50 | {p50['median']:.2f} µs | "
        f"[{p50['ci90_low']:.2f}, {p50['ci90_high']:.2f}] µs | — | — |"
    )
    print(
        f"| `write_timestep()` p95 | {p95['median']:.2f} µs | "
        f"[{p95['ci90_low']:.2f}, {p95['ci90_high']:.2f}] µs | — | — |"
    )
    print(
        f"| `write_timestep()` p99 | {p99['median']:.2f} µs | "
        f"[{p99['ci90_low']:.2f}, {p99['ci90_high']:.2f}] µs | — | — |"
    )
    print(
        f"| `end_episode()` (seal+fsync) | {end_ms['median']:.2f} ms | "
        f"[{end_ms['ci90_low']:.2f}, {end_ms['ci90_high']:.2f}] ms | — | — |"
    )
    print(
        f"| Streaming total ({T:,} steps) | {tot_ms['median']:.2f} ms | "
        f"[{tot_ms['ci90_low']:.2f}, {tot_ms['ci90_high']:.2f}] ms | "
        f"{res['stream_peak_bytes']/1048576:.2f} MiB | {res['stream_bytes']/1048576:.2f} MiB |"
    )
    print(
        f"| Batch `save_wshard(NONE)` | {bat_ms['median']:.2f} ms | "
        f"[{bat_ms['ci90_low']:.2f}, {bat_ms['ci90_high']:.2f}] ms | "
        f"{res['batch_peak_bytes']/1048576:.2f} MiB | {res['batch_bytes']/1048576:.2f} MiB |"
    )

    gate_pass = p99["ci90_high"] <= 100.0
    print()
    print(
        f"Gate (p99 <= 100 µs, 90% CI UB): {p99['ci90_high']:.2f} µs -> "
        f"{'PASS' if gate_pass else 'FAIL'} | verify_identity match: {res['identity_match']}"
    )


if __name__ == "__main__":
    main()
