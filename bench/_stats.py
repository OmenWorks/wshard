"""Shared statistical & I/O helpers for W-SHARD Robotics v0.2 benchmarks.

Implements Verdict Gates v2 & Tolerance Doctrine statistical protocol:
- Warmup + N timed runs
- Median, p95, and 90% bootstrap CIs (10,000 resamples, seed=42)
- Paired bootstrap ratio CIs (resampling matched run indices)
- Explicit fsync matching helpers for fair cross-container comparisons
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import time
from typing import Callable, Dict, Sequence, Tuple, Union

import numpy as np


def bootstrap_ci90(
    samples: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    stat: str = "median",
) -> Dict[str, float]:
    """Compute median, mean, p95, and 90% bootstrap CI [5th, 95th percentile]."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci90 requires non-empty samples")
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    p95 = float(np.percentile(arr, 95.0))
    p99 = float(np.percentile(arr, 99.0))
    mn = float(np.min(arr))
    mx = float(np.max(arr))

    if arr.size == 1:
        return {
            "median": med,
            "mean": mean,
            "min": mn,
            "max": mx,
            "p95": p95,
            "p99": p99,
            "ci90_low": med,
            "ci90_high": med,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    resamples = arr[idx]
    if stat == "mean":
        boots = np.mean(resamples, axis=1)
    else:
        boots = np.median(resamples, axis=1)
    ci_low, ci_high = np.percentile(boots, [5.0, 95.0])
    return {
        "median": med,
        "mean": mean,
        "min": mn,
        "max": mx,
        "p95": p95,
        "p99": p99,
        "ci90_low": float(ci_low),
        "ci90_high": float(ci_high),
    }


def paired_ratio_ci90(
    numer_samples: Sequence[float],
    denom_samples: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired bootstrap 90% CI for median(numer) / median(denom).

    When numer and denom have equal length, resamples matched run indices
    per Verdict Gates v2 paired-form requirement.
    """
    a = np.asarray(numer_samples, dtype=np.float64)
    b = np.asarray(denom_samples, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("paired_ratio_ci90 requires non-empty arrays")

    ratio_med = float(np.median(a) / np.median(b))
    rng = np.random.default_rng(seed)
    if a.size == b.size and a.size > 1:
        idx = rng.integers(0, a.size, size=(n_boot, a.size))
        boots = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
    else:
        ia = rng.integers(0, a.size, size=(n_boot, a.size))
        ib = rng.integers(0, b.size, size=(n_boot, b.size))
        boots = np.median(a[ia], axis=1) / np.median(b[ib], axis=1)

    ci_low, ci_high = np.percentile(boots, [5.0, 95.0])
    return {
        "ratio_median": ratio_med,
        "ci90_low": float(ci_low),
        "ci90_high": float(ci_high),
    }


def time_callable(
    fn: Callable[[], object],
    *,
    warmup: int = 3,
    runs: int = 15,
    seed: int = 42,
) -> Tuple[list[float], Dict[str, float]]:
    """Run discarded warmup iterations then N timed iterations (seconds)."""
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples, bootstrap_ci90(samples, seed=seed)


def fsync_file_and_dir(path: Union[str, Path]) -> None:
    """Flush and fsync a written file and its parent directory (matches save_wshard)."""
    p = Path(path)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        dfd = os.open(str(p.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def save_wshard_no_fsync(ep, path: Union[str, Path], **kwargs) -> None:
    """Write a sealed W-SHARD file via BytesIO without fsync, matching un-fsynced writers."""
    from wshard import save_wshard

    buf = io.BytesIO()
    save_wshard(ep, buf, **kwargs)
    with open(path, "wb") as f:
        f.write(buf.getbuffer())
