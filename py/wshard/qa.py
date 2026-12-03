"""
W-SHARD Automated Data-Hygiene Suite (`wshard qa`).

Implements ROBOTICS_V02_SPEC.md §5.1 and PREREGISTERED_BENCHMARKS.md Suite B6:
six deterministic, corpus-wide and per-episode robotics data-hygiene checks with
machine-readable JSON (`wshard.qa.v1`), quarantine manifest (`wshard.quarantine.v1`),
and human-readable Markdown (`## SUMMARY`) outputs.

The six automated checks are:
  1. ``integrity``       — Cryptographic & container verification via ``verify_identity``
                           (CRC32C per block + SHA-256 leaf map + canonical ``meta/identity``).
  2. ``nan_inf``         — Scans all floating-point channels (``f16``, ``bf16``, ``f32``, ``f64``)
                           across observations, actions, rewards, omens, and uncerts.
  3. ``frozen_frames``   — Consecutive frame MAD ``mean(|F[t] - F[t-1]|) < frozen_mad_eps``
                           paired with an ``8x8`` spatial patch guard
                           (``max_8x8_patch_mad(t) < 4 * frozen_mad_eps``) so sparse scenes
                           where a small robot effector moves actively over a static noiseless
                           background are never misclassified as dead/frozen cameras.
  4. ``velocity_spikes`` — Robust per-dimension velocity z-score over continuous ``action/*``
                           and proprioceptive ``signal/*`` channels (`[T, D]` or `[T]`,
                           ``T >= 4``, ``D <= 256``), combining ``1.4826 * MAD(|dv|)`` with a
                           trimmed upper-decile half-normal scale floor
                           ``(P90_trimmed(|dv|) - med) / Phi^{-1}(q)`` (trimming at least 2
                           upper transitions and 10% of samples) so bimodal contact/free-space
                           teleoperation never suffers ``MAD == 0`` scale collapse while
                           isolated velocity glitches retain 100% recall.
  5. ``timestamps``      — Monotonicity (``neg_dt``, ``zero_dt``), dropped-frame gaps
                           (``dt > gap_multiplier * med_dt``), and sampling jitter CV
                           (``std(dt) / med_dt``) across ``ep.timestamps_ns``, per-channel
                           ``time/<lane>/<ch>``, video ``pts_ns``, or ``time/ticks``.
  6. ``duplicates``      — Corpus-wide exact ``episode_identity`` deduplication (quarantining
                           later sorted paths while keeping the canonical first path) and
                           K=32 resampled trajectory near-duplicate detection
                           (``cos >= dup_cosine`` and ``mean(|v_a - v_b|) <= dup_l1``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
import fnmatch
import io
import json
import math
import struct
import sys
import threading
import time
from dataclasses import dataclass, field, fields as dataclass_fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .types import Channel, DType, Episode, Modality
from .wshard import (
    _episode_from_blocks,
    _read_blocks,
    _verify_identity_from_blocks,
    load_wshard,
    verify_identity as _orig_verify_identity,
)

# Public alias so callers/tests can inspect or monkeypatch wshard.qa.verify_identity.
verify_identity = _orig_verify_identity

QA_REPORT_SCHEMA = "wshard.qa.v1"
QUARANTINE_SCHEMA = "wshard.quarantine.v1"
ROLE_WPACK = 0x09

QA_CHECK_NAMES: Tuple[str, ...] = (
    "integrity",
    "nan_inf",
    "frozen_frames",
    "velocity_spikes",
    "timestamps",
    "duplicates",
)

_FLOAT_DTYPES = frozenset(
    {
        DType.FLOAT16,
        DType.BFLOAT16,
        DType.FLOAT32,
        DType.FLOAT64,
    }
)

_NON_PROPRIO_MODALITIES = frozenset(
    {
        Modality.RGB,
        Modality.VIDEO,
        Modality.DEPTH,
        Modality.LANGUAGE,
        Modality.AUDIO,
        Modality.POINTCLOUD,
    }
)

_VIDEO_INDEX_MAGIC = b"WVID"
_VIDEO_INDEX_HEADER_SIZE = 16
_VIDEO_INDEX_RECORD_SIZE = 32


# ===========================================================================
# Named Calibration Profiles (v0.3)
# ===========================================================================

QA_PROFILES: Dict[str, Dict[str, Any]] = {
    "strict": {
        "frozen_mad_eps": 0.5,
        "warn_frozen_run": 5,
        "max_frozen_run": 10,
        "max_frozen_frac": 0.5,
        "spike_sigma": 10.0,
        "fail_spike_sigma": 20.0,
        "max_spike_frac": 0.01,
        "max_abs_delta": None,
        "gap_multiplier": 2.5,
        "max_gaps": 0,
        "max_jitter_cv": 0.25,
        "dup_cosine": 0.9995,
        "dup_l1": 1e-3,
        "fail_on_near_dup": False,
        "video_stride": 1,
        "exempt_spike_patterns": (),
        "unwrap_angle_patterns": (),
        "channel_spike_overrides": {},
        "auto_skip_discrete_dims": False,
    },
    # Calibrated on DROID (100 ep) and XVLA-Soft-Fold (500 ep) real hardware corpora:
    # avoids false quarantines on contact forces/torques, binary grippers ({0, 1}),
    # wrapping Euler angles (±π), and isolated single-tick camera drops, while
    # preserving 100% fail-closed detection on integrity, NaN/Inf, frozen cameras,
    # non-monotonic timestamps, and catastrophic kinematic spikes.
    "robotics_teleop": {
        "frozen_mad_eps": 0.5,
        "warn_frozen_run": 5,
        "max_frozen_run": 10,
        "max_frozen_frac": 0.5,
        "spike_sigma": 25.0,
        "fail_spike_sigma": 60.0,
        "max_spike_frac": 0.01,
        "max_abs_delta": None,
        "gap_multiplier": 3.0,
        "max_gaps": 2,
        "max_jitter_cv": 0.35,
        "dup_cosine": 0.9995,
        "dup_l1": 1e-3,
        "fail_on_near_dup": False,
        "video_stride": 1,
        "exempt_spike_patterns": (
            "*effort*",
            "*torque*",
            "*force*",
            "*wrench*",
        ),
        "unwrap_angle_patterns": (
            "*rpy*",
            "*euler*",
            "*yaw*",
            "*pitch*",
            "*roll*",
        ),
        "channel_spike_overrides": {},
        "auto_skip_discrete_dims": True,
    },
    # Calibrated on Shofo TikTok internet video corpus (200 ep): faster stride-2
    # frozen-frame scanning and single-dropped-frame VFR tolerance.
    "web_video": {
        "frozen_mad_eps": 0.5,
        "warn_frozen_run": 5,
        "max_frozen_run": 10,
        "max_frozen_frac": 0.5,
        "spike_sigma": 25.0,
        "fail_spike_sigma": 60.0,
        "max_spike_frac": 0.01,
        "max_abs_delta": None,
        "gap_multiplier": 3.0,
        "max_gaps": 1,
        "max_jitter_cv": 0.35,
        "dup_cosine": 0.9995,
        "dup_l1": 1e-3,
        "fail_on_near_dup": False,
        "video_stride": 2,
        "exempt_spike_patterns": (),
        "unwrap_angle_patterns": (),
        "channel_spike_overrides": {},
        "auto_skip_discrete_dims": True,
    },
}


# ===========================================================================
# Dataclasses & Configuration
# ===========================================================================


@dataclass
class QAConfig:
    """Configuration thresholds for automated robotics dataset QA (§5.1)."""

    # Check 3: frozen_frames
    frozen_mad_eps: float = 0.5
    warn_frozen_run: int = 5
    max_frozen_run: int = 10
    max_frozen_frac: float = 0.5

    # Check 4: velocity_spikes
    spike_sigma: float = 10.0
    fail_spike_sigma: float = 20.0
    max_spike_frac: float = 0.01
    max_abs_delta: Optional[float] = None

    # Check 5: timestamps
    gap_multiplier: float = 2.5
    max_gaps: int = 0
    max_jitter_cv: float = 0.25

    # Check 6: duplicates
    dup_cosine: float = 0.9995
    dup_l1: float = 1e-3
    fail_on_near_dup: bool = False

    # Video frame sampling stride
    video_stride: int = 1

    # v0.3 modality-aware calibration extensions (all off under default "strict")
    profile: str = "strict"
    exempt_spike_patterns: Tuple[str, ...] = ()
    unwrap_angle_patterns: Tuple[str, ...] = ()
    channel_spike_overrides: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    auto_skip_discrete_dims: bool = False

    @classmethod
    def from_profile(cls, name: str, **overrides: Any) -> "QAConfig":
        """Construct a validated ``QAConfig`` from a named profile plus overrides."""
        if not isinstance(name, str) or name not in QA_PROFILES:
            raise ValueError(
                f"Unknown QA profile {name!r}; expected one of {sorted(QA_PROFILES)}"
            )
        valid_fields = {f.name for f in dataclass_fields(cls)} - {"profile"}
        unknown = sorted(set(overrides) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown QAConfig override(s): {unknown}")
        params = dict(QA_PROFILES[name])
        params["channel_spike_overrides"] = dict(params.get("channel_spike_overrides", {}))
        params.update(overrides)
        if isinstance(params.get("exempt_spike_patterns"), list):
            params["exempt_spike_patterns"] = tuple(params["exempt_spike_patterns"])
        if isinstance(params.get("unwrap_angle_patterns"), list):
            params["unwrap_angle_patterns"] = tuple(params["unwrap_angle_patterns"])
        cfg = cls(profile=name, **params)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Validate configuration parameters; raise ValueError on invalid inputs."""
        if self.frozen_mad_eps < 0.0 or not math.isfinite(self.frozen_mad_eps):
            raise ValueError(f"frozen_mad_eps must be finite and >= 0, got {self.frozen_mad_eps}")
        if self.warn_frozen_run < 0:
            raise ValueError(f"warn_frozen_run must be >= 0, got {self.warn_frozen_run}")
        if self.max_frozen_run < 0:
            raise ValueError(f"max_frozen_run must be >= 0, got {self.max_frozen_run}")
        if not (0.0 <= self.max_frozen_frac <= 1.0):
            raise ValueError(f"max_frozen_frac must be in [0, 1], got {self.max_frozen_frac}")
        if self.spike_sigma <= 0.0 or not math.isfinite(self.spike_sigma):
            raise ValueError(f"spike_sigma must be finite and > 0, got {self.spike_sigma}")
        if self.fail_spike_sigma <= 0.0 or not math.isfinite(self.fail_spike_sigma):
            raise ValueError(f"fail_spike_sigma must be finite and > 0, got {self.fail_spike_sigma}")
        if not (0.0 <= self.max_spike_frac <= 1.0):
            raise ValueError(f"max_spike_frac must be in [0, 1], got {self.max_spike_frac}")
        if self.max_abs_delta is not None and (
            self.max_abs_delta <= 0.0 or not math.isfinite(self.max_abs_delta)
        ):
            raise ValueError(f"max_abs_delta must be finite and > 0, got {self.max_abs_delta}")
        if self.gap_multiplier <= 1.0 or not math.isfinite(self.gap_multiplier):
            raise ValueError(f"gap_multiplier must be finite and > 1.0, got {self.gap_multiplier}")
        if self.max_gaps < 0:
            raise ValueError(f"max_gaps must be >= 0, got {self.max_gaps}")
        if self.max_jitter_cv < 0.0 or not math.isfinite(self.max_jitter_cv):
            raise ValueError(f"max_jitter_cv must be finite and >= 0, got {self.max_jitter_cv}")
        if not (-1.0 <= self.dup_cosine <= 1.0):
            raise ValueError(f"dup_cosine must be in [-1, 1], got {self.dup_cosine}")
        if self.dup_l1 < 0.0 or not math.isfinite(self.dup_l1):
            raise ValueError(f"dup_l1 must be finite and >= 0, got {self.dup_l1}")
        if self.video_stride < 1:
            raise ValueError(f"video_stride must be >= 1, got {self.video_stride}")
        if not isinstance(self.profile, str) or not self.profile:
            raise ValueError(f"profile must be a non-empty string, got {self.profile!r}")
        for pat in self.exempt_spike_patterns:
            if not isinstance(pat, str) or not pat:
                raise ValueError(f"exempt_spike_patterns entries must be non-empty strings, got {pat!r}")
        for pat in self.unwrap_angle_patterns:
            if not isinstance(pat, str) or not pat:
                raise ValueError(f"unwrap_angle_patterns entries must be non-empty strings, got {pat!r}")
        for ch_key, pair in self.channel_spike_overrides.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(
                    f"channel_spike_overrides[{ch_key!r}] must be (warn_sigma, fail_sigma), got {pair!r}"
                )
            w_s, f_s = float(pair[0]), float(pair[1])
            if w_s <= 0.0 or not math.isfinite(w_s) or f_s <= 0.0 or not math.isfinite(f_s):
                raise ValueError(
                    f"channel_spike_overrides[{ch_key!r}] thresholds must be finite and > 0, got {pair!r}"
                )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize thresholds dictionary for ``wshard.qa.v1``."""
        d: Dict[str, Any] = {
            "profile": self.profile,
            "frozen_mad_eps": self.frozen_mad_eps,
            "warn_frozen_run": self.warn_frozen_run,
            "max_frozen_run": self.max_frozen_run,
            "max_frozen_frac": self.max_frozen_frac,
            "spike_sigma": self.spike_sigma,
            "fail_spike_sigma": self.fail_spike_sigma,
            "max_spike_frac": self.max_spike_frac,
            "max_abs_delta": self.max_abs_delta,
            "gap_multiplier": self.gap_multiplier,
            "max_gaps": self.max_gaps,
            "max_jitter_cv": self.max_jitter_cv,
            "dup_cosine": self.dup_cosine,
            "dup_l1": self.dup_l1,
            "fail_on_near_dup": self.fail_on_near_dup,
            "video_stride": self.video_stride,
            "auto_skip_discrete_dims": self.auto_skip_discrete_dims,
        }
        if self.exempt_spike_patterns:
            d["exempt_spike_patterns"] = list(self.exempt_spike_patterns)
        if self.unwrap_angle_patterns:
            d["unwrap_angle_patterns"] = list(self.unwrap_angle_patterns)
        if self.channel_spike_overrides:
            d["channel_spike_overrides"] = {
                k: [float(v[0]), float(v[1])]
                for k, v in sorted(self.channel_spike_overrides.items())
            }
        return d


@dataclass
class CheckResult:
    """Outcome of a single QA check on an episode."""

    status: str  # "PASS" | "WARN" | "FAIL"
    metrics: Dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "status": self.status,
            "metrics": dict(self.metrics),
        }
        if self.message:
            d["message"] = self.message
        return d


@dataclass
class EpisodeQAReport:
    """QA report for a single episode."""

    path: str
    episode_id: str
    identity: str
    status: str  # "PASS" | "WARN" | "FAIL"
    checks: Dict[str, CheckResult] = field(default_factory=dict)

    @property
    def quarantined(self) -> bool:
        return self.status == "FAIL"

    @property
    def failed_checks(self) -> List[str]:
        return [k for k in QA_CHECK_NAMES if k in self.checks and self.checks[k].status == "FAIL"]

    @property
    def warned_checks(self) -> List[str]:
        return [k for k in QA_CHECK_NAMES if k in self.checks and self.checks[k].status == "WARN"]

    def recompute_status(self) -> str:
        statuses = [c.status for c in self.checks.values()]
        if "FAIL" in statuses:
            self.status = "FAIL"
        elif "WARN" in statuses:
            self.status = "WARN"
        else:
            self.status = "PASS"
        return self.status

    def to_dict(self) -> Dict[str, Any]:
        ordered_checks: Dict[str, Any] = {}
        for k in QA_CHECK_NAMES:
            if k in self.checks:
                ordered_checks[k] = self.checks[k].to_dict()
        for k, v in self.checks.items():
            if k not in ordered_checks:
                ordered_checks[k] = v.to_dict()
        return {
            "path": self.path,
            "episode_id": self.episode_id,
            "identity": self.identity,
            "status": self.status,
            "checks": ordered_checks,
        }


@dataclass
class QAReport:
    """Aggregate dataset QA report (`wshard.qa.v1`)."""

    schema: str = QA_REPORT_SCHEMA
    summary: Dict[str, int] = field(default_factory=dict)
    thresholds: Dict[str, Any] = field(default_factory=dict)
    episodes: List[EpisodeQAReport] = field(default_factory=list)
    duplicates: Dict[str, List[Any]] = field(
        default_factory=lambda: {"exact_groups": [], "near_pairs": []}
    )
    elapsed_sec: float = 0.0

    @property
    def total(self) -> int:
        return int(self.summary.get("total", len(self.episodes)))

    @property
    def passed(self) -> int:
        return int(self.summary.get("passed", 0))

    @property
    def warned(self) -> int:
        return int(self.summary.get("warned", 0))

    @property
    def failed(self) -> int:
        return int(self.summary.get("failed", 0))

    @property
    def quarantined(self) -> int:
        return int(self.summary.get("quarantined", 0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "summary": dict(self.summary),
            "thresholds": dict(self.thresholds),
            "episodes": [ep.to_dict() for ep in self.episodes],
            "duplicates": {
                "exact_groups": list(self.duplicates.get("exact_groups", [])),
                "near_pairs": list(self.duplicates.get("near_pairs", [])),
            },
        }

    def to_quarantine_dict(self) -> Dict[str, Any]:
        entries: List[Dict[str, Any]] = []
        for ep in self.episodes:
            if ep.status != "FAIL":
                continue
            reasons = ep.failed_checks
            details: Dict[str, Any] = {}
            for r in reasons:
                chk = ep.checks[r]
                det = dict(chk.metrics)
                if chk.message:
                    det["message"] = chk.message
                details[r] = det
            entries.append(
                {
                    "path": ep.path,
                    "episode_id": ep.episode_id,
                    "identity": ep.identity,
                    "reasons": reasons,
                    "details": details,
                }
            )
        return {
            "schema": QUARANTINE_SCHEMA,
            "quarantined_count": len(entries),
            "entries": entries,
        }


# ===========================================================================
# Numeric & Channel Unpacking Helpers
# ===========================================================================


def _norm_ppf_upper(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p) for p in (0.5, 0.999) via bisection on erf."""
    lo, hi = 0.0, 4.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid * inv_sqrt2)) < p:
            lo = mid
        else:
            hi = mid
    return max(0.5 * (lo + hi), 0.25)


def _is_video_channel(ch: Channel) -> bool:
    return bool(
        getattr(ch, "is_video", False)
        or getattr(ch, "video", None) is not None
        or getattr(ch, "video_index", None) is not None
        or (ch.modality == Modality.VIDEO and ch.data is not None and ch.data.ndim == 1)
    )


def _is_float_channel(ch: Channel) -> bool:
    if _is_video_channel(ch):
        return False
    if ch.dtype in _FLOAT_DTYPES:
        return True
    if ch.data is not None and np.issubdtype(ch.data.dtype, np.floating):
        return True
    return False


def _bf16_bits_to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert raw 16-bit bfloat16 array (or ml_dtypes.bfloat16) to exact IEEE float32."""
    contig = np.ascontiguousarray(arr)
    bits_u16 = contig.view(np.uint16)
    bits_u32 = bits_u16.astype(np.uint32) << 16
    return bits_u32.view(np.float32)


def _channel_as_float64(ch: Channel) -> np.ndarray:
    """Extract a floating-point channel's tensor data as float64, properly unpacking bf16."""
    arr = ch.data
    if ch.dtype == DType.BFLOAT16 and arr.dtype.itemsize == 2 and arr.dtype != np.float16:
        return _bf16_bits_to_f32(arr).astype(np.float64)
    return arr.astype(np.float64)


def _max_consecutive_true(mask: np.ndarray) -> int:
    """Compute longest contiguous run of True in a 1-D boolean array."""
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.view(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return int(np.max(ends - starts))


def _max_8x8_patch_mad(diff_u8: np.ndarray) -> float:
    """Compute maximum 8x8 spatial patch MAD for a single diff frame [H, W, C].

    Covers the entire [H, W] frame (including bottom-8 and right-8 strips when H or W
    is not an exact multiple of 8) in exact uint8 -> int32 arithmetic without
    allocating full-video temporary arrays.
    """
    height, width, channels = diff_u8.shape
    bh = height // 8
    bw = width // 8
    denom = float(64 * channels)

    max_sum = int(
        diff_u8[: bh * 8, : bw * 8, :]
        .reshape(bh, 8, bw, 8, channels)
        .sum(axis=(1, 3, 4), dtype=np.int32)
        .max()
    )

    if height % 8 != 0:
        bot = int(
            diff_u8[-8:, : bw * 8, :]
            .reshape(1, 8, bw, 8, channels)
            .sum(axis=(1, 3, 4), dtype=np.int32)
            .max()
        )
        if bot > max_sum:
            max_sum = bot

    if width % 8 != 0:
        right = int(
            diff_u8[: bh * 8, -8:, :]
            .reshape(bh, 8, 1, 8, channels)
            .sum(axis=(1, 3, 4), dtype=np.int32)
            .max()
        )
        if right > max_sum:
            max_sum = right

    if height % 8 != 0 and width % 8 != 0:
        corner = int(diff_u8[-8:, -8:, :].sum(dtype=np.int32))
        if corner > max_sum:
            max_sum = corner

    return float(max_sum) / denom


def _extract_fallback_episode_id(raw_bytes: bytes, fallback_stem: str) -> str:
    """Best-effort extraction of episode_id when a shard fails full integrity decoding."""
    try:
        blocks = _read_blocks(raw_bytes, block_names={"meta/episode"})
        if "meta/episode" in blocks:
            meta_ep = json.loads(blocks["meta/episode"].decode("utf-8"))
            if isinstance(meta_ep, dict) and isinstance(meta_ep.get("episode_id"), str):
                if meta_ep["episode_id"]:
                    return meta_ep["episode_id"]
    except Exception:
        pass
    return fallback_stem


# ===========================================================================
# Individual Hygiene Checks (Checks 2..6; Check 1 runs during load/verify)
# ===========================================================================


def _check_nan_inf(ep: Episode) -> CheckResult:
    """Check 2: Scan all floating-point channels (f16, bf16, f32, f64) for NaN / Inf."""
    nan_total = 0
    inf_total = 0
    affected: List[str] = []

    named_channels: List[Tuple[str, Channel]] = []
    for k in sorted(ep.observations):
        named_channels.append((f"signal/{k}", ep.observations[k]))
    for k in sorted(ep.actions):
        named_channels.append((f"action/{k}", ep.actions[k]))
    if ep.rewards is not None:
        named_channels.append(("reward", ep.rewards))
    for ch_id in sorted(ep.omens):
        for model_id in sorted(ep.omens[ch_id]):
            named_channels.append((f"omen/{ch_id}/{model_id}", ep.omens[ch_id][model_id]))
    for ch_id in sorted(ep.uncerts):
        for model_id in sorted(ep.uncerts[ch_id]):
            for utype in sorted(ep.uncerts[ch_id][model_id]):
                named_channels.append(
                    (
                        f"uncert/{ch_id}/{model_id}/{utype}",
                        ep.uncerts[ch_id][model_id][utype],
                    )
                )

    for full_name, ch in named_channels:
        if ch is None or ch.data is None or ch.data.size == 0:
            continue
        if not _is_float_channel(ch):
            continue

        arr = ch.data
        if ch.dtype == DType.BFLOAT16 and arr.dtype.itemsize == 2 and arr.dtype != np.float16:
            # Exact IEEE bfloat16 bit-level check: exponent bits [14:7] == 0xFF
            bits = np.ascontiguousarray(arr).view(np.uint16)
            exp_ff = (bits & 0x7F80) == 0x7F80
            if np.any(exp_ff):
                mant = bits & 0x007F
                c_nan = int(np.sum(exp_ff & (mant != 0)))
                c_inf = int(np.sum(exp_ff & (mant == 0)))
            else:
                c_nan = 0
                c_inf = 0
        else:
            c_nan = int(np.sum(np.isnan(arr)))
            c_inf = int(np.sum(np.isinf(arr)))

        if c_nan > 0 or c_inf > 0:
            nan_total += c_nan
            inf_total += c_inf
            affected.append(full_name)

    metrics: Dict[str, Any] = {
        "nan_count": nan_total,
        "inf_count": inf_total,
    }
    if affected:
        metrics["affected_channels"] = affected
        return CheckResult(
            status="FAIL",
            metrics=metrics,
            message=f"Found {nan_total} NaN and {inf_total} Inf across {affected}",
        )
    return CheckResult(status="PASS", metrics=metrics)


_QA_TLS = threading.local()


def _extract_visual_frames(
    ch: Channel,
    video_stride: int,
) -> Optional[np.ndarray]:
    """Return uint8[K, H, W, C] visual frames for Check 3, or None if not a visual channel."""
    stride = max(1, int(video_stride))

    if _is_video_channel(ch):
        v_idx = getattr(ch, "video_index", None)
        n_frames = len(v_idx.entries) if v_idx is not None else ch.length
        if n_frames < 2:
            return None
        indices = list(range(0, n_frames, stride))
        if len(indices) < 2:
            indices = [0, n_frames - 1]
        try:
            from .video import decode_video_frames  # Optional v0.2 video module
        except ImportError:
            return None
        dec_threads = getattr(_QA_TLS, "decoder_threads", None)
        if dec_threads is not None:
            try:
                frames = decode_video_frames(ch, indices=indices, decoder_threads=dec_threads)
            except TypeError:
                frames = decode_video_frames(ch, indices=indices)
        else:
            frames = decode_video_frames(ch, indices=indices)
        if frames is None or frames.ndim != 4 or len(frames) < 2:
            return None
        return np.asarray(frames, dtype=np.uint8)

    arr = ch.data
    if arr is None or arr.ndim != 4 or arr.shape[0] < 2:
        return None

    is_mod_visual = ch.modality in (Modality.RGB, Modality.VIDEO)
    is_u8 = ch.dtype == DType.UINT8 or arr.dtype == np.uint8
    if not is_u8 and not is_mod_visual:
        return None

    # Normalize layout to [K, H, W, C]
    if arr.shape[3] in (1, 3, 4) and arr.shape[1] >= 16 and arr.shape[2] >= 16:
        frames = arr[::stride] if stride > 1 else arr
    elif (
        is_mod_visual
        and arr.shape[1] in (1, 3, 4)
        and arr.shape[2] >= 16
        and arr.shape[3] >= 16
    ):
        sub = arr[::stride] if stride > 1 else arr
        frames = np.transpose(sub, (0, 2, 3, 1))
    else:
        return None

    if frames.shape[0] < 2:
        frames = arr[[0, -1]]
        if frames.shape[3] not in (1, 3, 4) and frames.shape[1] in (1, 3, 4):
            frames = np.transpose(frames, (0, 2, 3, 1))

    if frames.dtype != np.uint8:
        if np.issubdtype(frames.dtype, np.floating):
            finite = frames[np.isfinite(frames)]
            if finite.size > 0:
                f_min = float(np.min(finite))
                f_max = float(np.max(finite))
                if f_max <= 1.0 + 1e-3 and f_min >= -1e-3:
                    frames = np.round(frames * 255.0)
                elif f_max <= 1.0 + 1e-3 and f_min >= -1.0 - 1e-3:
                    frames = np.round((frames + 1.0) * 127.5)
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    return frames


def _check_frozen_frames(ep: Episode, config: QAConfig) -> CheckResult:
    """Check 3: Consecutive frame MAD with 8x8 localized-motion patch guard."""
    max_run = 0
    max_frac = 0.0
    worst_channel = ""
    decode_errors: List[str] = []
    stride = max(1, int(config.video_stride))

    for name in sorted(ep.observations):
        ch = ep.observations[name]
        if ch is None:
            continue
        try:
            frames = _extract_visual_frames(ch, stride)
        except Exception as exc:
            decode_errors.append(f"signal/{name}: {type(exc).__name__}: {exc}")
            continue
        if frames is None or frames.shape[0] < 2:
            continue

        # Determine effective inter-sample frame spacing so strided runs are
        # scaled back to native frame counts (prevents --video-stride bypass).
        if _is_video_channel(ch):
            v_idx = getattr(ch, "video_index", None)
            n_total = len(v_idx.entries) if v_idx is not None else ch.length
        else:
            n_total = int(ch.data.shape[0]) if ch.data is not None and ch.data.ndim >= 1 else frames.shape[0]
        eff_stride = min(stride, max(1, n_total - 1))

        n_frames, height, width, channels = frames.shape
        n_trans = n_frames - 1
        frame_denom = float(height * width * channels)
        eps = float(config.frozen_mad_eps)
        use_patch_guard = eps > 0.0 and height >= 8 and width >= 8
        patch_thresh = 4.0 * eps

        # Pairwise L2-cache exact uint8 |a - b| = max(a, b) - min(a, b):
        # avoids allocating 4x [T, H, W, C] int16 arrays (hundreds of MB per worker)
        # and only evaluates the 8x8 spatial patch guard on candidate frozen pairs.
        hi_buf = np.empty((height, width, channels), dtype=np.uint8)
        lo_buf = np.empty((height, width, channels), dtype=np.uint8)
        frozen_mask = np.zeros(n_trans, dtype=np.bool_)

        for idx in range(n_trans):
            a = frames[idx]
            b = frames[idx + 1]
            np.maximum(a, b, out=hi_buf)
            np.minimum(a, b, out=lo_buf)
            np.subtract(hi_buf, lo_buf, out=hi_buf)
            mad = int(hi_buf.sum(dtype=np.int64)) / frame_denom
            if eps <= 0.0:
                if mad <= 0.0:
                    frozen_mask[idx] = True
            elif mad < eps:
                if not use_patch_guard or _max_8x8_patch_mad(hi_buf) < patch_thresh:
                    frozen_mask[idx] = True

        ch_run = _max_consecutive_true(frozen_mask) * eff_stride
        ch_frac = float(np.mean(frozen_mask)) if frozen_mask.size > 0 else 0.0
        if ch_run > max_run or (ch_run == max_run and ch_frac > max_frac):
            max_run = ch_run
            worst_channel = f"signal/{name}"
        if ch_frac > max_frac:
            max_frac = ch_frac

    metrics: Dict[str, Any] = {
        "max_frozen_run": int(max_run),
        "frozen_frac": round(float(max_frac), 6),
    }

    if decode_errors:
        metrics["decode_error"] = True
        metrics["decode_errors"] = decode_errors
        return CheckResult(
            status="FAIL",
            metrics=metrics,
            message=f"Video decode error on {'; '.join(decode_errors)}",
        )

    if max_run > config.max_frozen_run or max_frac > config.max_frozen_frac:
        return CheckResult(
            status="FAIL",
            metrics=metrics,
            message=(
                f"Frozen frames on {worst_channel or 'visual'}: "
                f"max_frozen_run={max_run}, frozen_frac={max_frac:.4f}"
            ),
        )
    if max_run > config.warn_frozen_run:
        return CheckResult(
            status="WARN",
            metrics=metrics,
            message=(
                f"Stationary frame run on {worst_channel or 'visual'}: "
                f"max_frozen_run={max_run}"
            ),
        )
    return CheckResult(status="PASS", metrics=metrics)


def _iter_continuous_kinematic_channels(ep: Episode) -> List[Tuple[str, Channel, np.ndarray]]:
    """Return sorted continuous non-image floating-point channels ([T, D], D <= 256)."""
    selected: List[Tuple[str, Channel, np.ndarray]] = []
    for prefix, mapping in (("action", ep.actions), ("signal", ep.observations)):
        for name in sorted(mapping):
            ch = mapping[name]
            if ch is None or ch.data is None or not _is_float_channel(ch):
                continue
            if ch.modality in _NON_PROPRIO_MODALITIES:
                continue
            if ch.data.ndim not in (1, 2):
                continue
            t_len = ch.data.shape[0]
            dim = 1 if ch.data.ndim == 1 else ch.data.shape[1]
            if dim < 1 or dim > 256 or t_len < 2:
                continue
            arr = _channel_as_float64(ch)
            if arr.ndim == 1:
                arr = arr[:, None]
            selected.append((f"{prefix}/{name}", ch, arr))
    return selected


def _matches_channel_pattern(full_name: str, patterns: Tuple[str, ...]) -> bool:
    if not patterns:
        return False
    low_full = full_name.lower()
    short = low_full.split("/", 1)[1] if "/" in low_full else low_full
    for pat in patterns:
        lp = pat.lower()
        if fnmatch.fnmatchcase(low_full, lp) or fnmatch.fnmatchcase(short, lp):
            return True
    return False


def _looks_like_unit_quaternion(arr: np.ndarray) -> bool:
    """Return True if a 4-D channel has row L2 norms clustered around 1.0."""
    if arr.ndim != 2 or arr.shape[1] != 4:
        return False
    finite_rows = np.all(np.isfinite(arr), axis=1)
    if not np.any(finite_rows):
        return False
    norms = np.linalg.norm(arr[finite_rows], axis=1)
    med_norm = float(np.median(norms))
    return 0.95 <= med_norm <= 1.05 and float(np.max(np.abs(norms - 1.0))) < 0.25


def _unwrap_single_turn_radian_diffs(arr: np.ndarray, dv: np.ndarray) -> np.ndarray:
    """Apply safe single-turn 2π unwrapping ONLY on bounded radian-range dimensions.

    Never applies blind modulo-2π to unbounded jumps (catastrophic telemetry
    glitches or deg-vs-rad bugs like 0 -> 180 remain unmasked) and excludes
    4-D unit quaternions.
    """
    if _looks_like_unit_quaternion(arr):
        return dv
    two_pi = 2.0 * math.pi
    out = dv.copy()
    for d in range(arr.shape[1]):
        col = arr[:, d]
        fin = col[np.isfinite(col)]
        if fin.size == 0:
            continue
        max_abs = float(np.max(np.abs(fin)))
        # Gate: must look like radians in [-2π, 2π] exceeding normalized [-1, 1] range
        if max_abs <= 1.6 or max_abs > two_pi + 0.1:
            continue
        col_dv = out[:, d]
        abs_col_dv = np.abs(col_dv)
        wrap_mask = (abs_col_dv > math.pi) & (abs_col_dv < 3.0 * math.pi)
        if np.any(wrap_mask):
            out[:, d] = np.where(
                wrap_mask,
                col_dv - np.sign(col_dv) * two_pi,
                col_dv,
            )
    return out


def _detect_unit_discrete_dims(arr: np.ndarray) -> np.ndarray:
    """Return bool mask[D] of dims taking 2..3 discrete values within [-1, +1].

    Matches binary/tristate actuators ({0, 1}, {-1, 0, 1}) while NEVER masking
    broken encoders jumping to huge fault values (e.g. {0.0, 1000.0}).
    """
    D = arr.shape[1]
    mask = np.zeros(D, dtype=np.bool_)
    for d in range(D):
        col = arr[:, d]
        fin = col[np.isfinite(col)]
        if fin.size < 4:
            continue
        if float(np.max(np.abs(fin))) > 1.0 + 1e-6:
            continue
        uniq = np.unique(fin)
        if 2 <= uniq.size <= 3:
            mask[d] = True
    return mask


def _check_velocity_spikes(ep: Episode, config: QAConfig) -> CheckResult:
    """Check 4: Robust per-dimension velocity spike z-score across action/* & signal/*."""
    max_z = 0.0
    spike_count = 0
    max_spike_frac = 0.0
    max_abs_dv = 0.0
    worst_channel = ""
    any_fail_z = False
    any_warn_z = False
    exempted_channels = 0
    skipped_discrete_dims = 0

    for full_name, _ch, arr in _iter_continuous_kinematic_channels(ep):
        if arr.shape[0] < 4:
            continue
        short_name = full_name.split("/", 1)[1] if "/" in full_name else full_name

        if _looks_like_unit_quaternion(arr):
            # Align consecutive canonical unit quaternions (q ≡ -q hemisphere flips)
            # so smooth rotations crossing w == 0 do not produce fake |dv| ≈ 2 spikes.
            dots = np.sum(arr[1:] * arr[:-1], axis=1)
            q_next = np.where(dots[:, None] < 0.0, -arr[1:], arr[1:])
            dv = q_next - arr[:-1]
        else:
            dv = np.diff(arr, axis=0)
        # Exclude non-finite transitions (caught independently by Check 2 nan_inf)
        finite_rows = np.all(np.isfinite(dv), axis=1)
        if not np.all(finite_rows):
            dv = dv[finite_rows]
        if dv.shape[0] < 3:
            continue

        # Explicit max_abs_delta ALWAYS checks raw physical jumps BEFORE any
        # Euler 2π unwrapping or channel exemptions.
        raw_abs_dv = np.abs(dv)
        ch_abs_max_raw = float(np.max(raw_abs_dv)) if raw_abs_dv.size > 0 else 0.0
        if config.max_abs_delta is not None and ch_abs_max_raw > max_abs_dv:
            max_abs_dv = ch_abs_max_raw
            if ch_abs_max_raw > config.max_abs_delta:
                worst_channel = full_name

        if _matches_channel_pattern(full_name, config.exempt_spike_patterns):
            exempted_channels += 1
            if config.max_abs_delta is not None:
                abs_mask = raw_abs_dv > config.max_abs_delta
                spike_count += int(np.sum(abs_mask))
                ch_frac = float(np.mean(abs_mask)) if abs_mask.size > 0 else 0.0
                if ch_frac > max_spike_frac:
                    max_spike_frac = ch_frac
            continue

        if _matches_channel_pattern(full_name, config.unwrap_angle_patterns):
            dv = _unwrap_single_turn_radian_diffs(arr, dv)

        abs_dv = np.abs(dv)

        # Optional per-dimension filter for unit-range discrete actuators ({0, 1}, {-1, 0, 1})
        if config.auto_skip_discrete_dims:
            discrete_mask = _detect_unit_discrete_dims(arr)
            if np.any(discrete_mask):
                skipped_discrete_dims += int(np.sum(discrete_mask))
                if config.max_abs_delta is not None:
                    disc_abs_mask = raw_abs_dv[:, discrete_mask] > config.max_abs_delta
                    spike_count += int(np.sum(disc_abs_mask))
                keep = ~discrete_mask
                if not np.any(keep):
                    continue
                abs_dv = abs_dv[:, keep]

        # Resolve per-channel or global sigma thresholds
        override = config.channel_spike_overrides.get(
            full_name, config.channel_spike_overrides.get(short_name)
        )
        ch_warn_sigma = float(override[0]) if override is not None else config.spike_sigma
        ch_fail_sigma = float(override[1]) if override is not None else config.fail_spike_sigma

        n_steps = abs_dv.shape[0]
        med = np.median(abs_dv, axis=0)
        mad_sigma = 1.4826 * np.median(np.abs(abs_dv - med), axis=0)

        # Trimmed upper-decile scale floor: prevents MAD == 0 scale collapse on
        # bimodal contact/free-space teleop while trimming >= 2 top transitions
        # and >= 10% of samples so isolated impulse glitches never inflate sigma.
        trim = max(2, int(math.ceil(0.10 * n_steps)))
        if n_steps - 1 - trim >= 0:
            k_idx = n_steps - 1 - trim
            q_prob = k_idx / max(n_steps - 1, 1)
            if q_prob > 0.55:
                upper_val = np.partition(abs_dv, k_idx, axis=0)[k_idx]
                q_sigma = np.maximum(upper_val - med, 0.0) / _norm_ppf_upper(q_prob)
                mad_sigma = np.maximum(mad_sigma, q_sigma)

        sigma = np.maximum(mad_sigma, 1e-3)
        z = np.abs(abs_dv - med) / sigma
        active = abs_dv > 1e-3
        z_eff = np.where(active, z, 0.0)

        spike_mask = (z > ch_warn_sigma) & active
        if config.max_abs_delta is not None:
            spike_mask = spike_mask | (abs_dv > config.max_abs_delta)

        ch_max_z = float(np.max(z_eff)) if z_eff.size > 0 else 0.0
        ch_spikes = int(np.sum(spike_mask))
        ch_frac = float(np.mean(spike_mask)) if spike_mask.size > 0 else 0.0
        ch_abs_max = float(np.max(abs_dv)) if abs_dv.size > 0 else 0.0

        if ch_max_z > ch_fail_sigma:
            any_fail_z = True
        if ch_max_z > ch_warn_sigma:
            any_warn_z = True

        if ch_max_z > max_z:
            max_z = ch_max_z
            worst_channel = full_name
        spike_count += ch_spikes
        if ch_frac > max_spike_frac:
            max_spike_frac = ch_frac
            if not worst_channel:
                worst_channel = full_name
        if ch_abs_max > max_abs_dv:
            max_abs_dv = ch_abs_max
            if not worst_channel:
                worst_channel = full_name

    metrics: Dict[str, Any] = {
        "max_z": round(float(max_z), 4),
        "spike_count": int(spike_count),
        "spike_frac": round(float(max_spike_frac), 6),
    }
    if config.max_abs_delta is not None or max_abs_dv > 0.0:
        metrics["max_abs_delta"] = round(float(max_abs_dv), 6)
    if exempted_channels > 0:
        metrics["exempted_channels"] = int(exempted_channels)
    if skipped_discrete_dims > 0:
        metrics["skipped_discrete_dims"] = int(skipped_discrete_dims)

    exceeded_abs = (
        config.max_abs_delta is not None and max_abs_dv > config.max_abs_delta
    )
    if (
        any_fail_z
        or max_spike_frac > config.max_spike_frac
        or exceeded_abs
    ):
        return CheckResult(
            status="FAIL",
            metrics=metrics,
            message=(
                f"Velocity spike failure on {worst_channel or 'kinematics'}: "
                f"max_z={max_z:.2f}, spike_frac={max_spike_frac:.4f}"
            ),
        )
    if any_warn_z or spike_count > 0:
        return CheckResult(
            status="WARN",
            metrics=metrics,
            message=(
                f"Velocity spike warning on {worst_channel or 'kinematics'}: "
                f"max_z={max_z:.2f}, spike_count={spike_count}"
            ),
        )
    return CheckResult(status="PASS", metrics=metrics)


def _parse_wvid_pts_ns(index_bytes: bytes) -> Optional[np.ndarray]:
    """Extract pts_ns array from raw WVID v1 index/<cam> bytes."""
    if len(index_bytes) < _VIDEO_INDEX_HEADER_SIZE:
        return None
    magic, version, entry_size, frame_count, _flags = struct.unpack_from(
        "<4sHHII", index_bytes, 0
    )
    if (
        magic != _VIDEO_INDEX_MAGIC
        or version != 1
        or entry_size != _VIDEO_INDEX_RECORD_SIZE
        or len(index_bytes) != _VIDEO_INDEX_HEADER_SIZE + frame_count * _VIDEO_INDEX_RECORD_SIZE
    ):
        return None
    if frame_count == 0:
        return np.empty(0, dtype=np.int64)
    pts = np.empty(frame_count, dtype=np.int64)
    for i in range(frame_count):
        off = _VIDEO_INDEX_HEADER_SIZE + i * _VIDEO_INDEX_RECORD_SIZE + 8
        pts[i] = struct.unpack_from("<q", index_bytes, off)[0]
    return pts


def _collect_timelines(
    ep: Optional[Episode],
    blocks: Optional[Dict[str, bytes]],
) -> List[Tuple[str, np.ndarray]]:
    """Collect all nanosecond timelines (or fallback time/ticks) for Check 5."""
    ns_timelines: Dict[str, np.ndarray] = {}

    if ep is not None:
        ep_ts = getattr(ep, "timestamps_ns", None)
        if ep_ts is not None:
            ns_timelines["time/timestamps_ns"] = np.asarray(ep_ts, dtype=np.int64)

        for prefix, mapping in (("signal", ep.observations), ("action", ep.actions)):
            for name in sorted(mapping):
                ch = mapping[name]
                if ch is None:
                    continue
                ch_ts = getattr(ch, "timestamps_ns", None)
                ts_key = f"time/{prefix}/{name}"
                if ch_ts is not None:
                    ns_timelines[ts_key] = np.asarray(ch_ts, dtype=np.int64)
                v_idx = getattr(ch, "video_index", None)
                if v_idx is not None and getattr(v_idx, "entries", None):
                    pts = np.array(
                        [int(e.pts_ns) for e in v_idx.entries], dtype=np.int64
                    )
                    # Spec §1.5 mandates time/signal/<cam> == WVID pts_ns for async
                    # video; deduplicate when identical to avoid double-counting gaps.
                    existing = ns_timelines.get(ts_key)
                    if existing is None or not np.array_equal(existing, pts):
                        ns_timelines[f"index/{name}"] = pts

        for lane_name, ch_obj in (("reward", ep.rewards), ("done", ep.terminations)):
            if ch_obj is not None and getattr(ch_obj, "timestamps_ns", None) is not None:
                ns_timelines[f"time/{lane_name}"] = np.asarray(
                    ch_obj.timestamps_ns, dtype=np.int64
                )

    if blocks is not None:
        # First pass: collect explicit time/* blocks before index/* so deduplication
        # sees time/signal/<cam> regardless of alphabetical key ordering.
        for blk_name in sorted(blocks):
            raw = blocks[blk_name]
            if blk_name == "time/timestamps_ns" and blk_name not in ns_timelines:
                if len(raw) % 8 == 0:
                    ns_timelines[blk_name] = np.frombuffer(raw, dtype="<i8")
            elif (
                blk_name.startswith("time/")
                and blk_name != "time/ticks"
                and blk_name not in ns_timelines
            ):
                if len(raw) % 8 == 0:
                    ns_timelines[blk_name] = np.frombuffer(raw, dtype="<i8")

        # Second pass: collect index/<cam> WVID pts_ns only if not already covered
        # by an identical time/signal/<cam> timeline.
        for blk_name in sorted(blocks):
            if blk_name.startswith("index/") and blk_name not in ns_timelines:
                pts = _parse_wvid_pts_ns(blocks[blk_name])
                if pts is not None:
                    cam_name = blk_name[len("index/") :]
                    sig_ts = ns_timelines.get(f"time/signal/{cam_name}")
                    if sig_ts is None or not np.array_equal(sig_ts, pts):
                        ns_timelines[blk_name] = pts

    if ns_timelines:
        return [(k, ns_timelines[k]) for k in sorted(ns_timelines)]

    # Fallback when no nanosecond timestamps exist: check time/ticks monotonicity
    if blocks is not None and "time/ticks" in blocks:
        raw_ticks = blocks["time/ticks"]
        if len(raw_ticks) % 4 == 0:
            ticks = np.frombuffer(raw_ticks, dtype="<i4").astype(np.int64)
            return [("time/ticks", ticks)]

    if ep is not None and ep.length > 0:
        return [("time/ticks", np.arange(ep.length, dtype=np.int64))]

    return []


def _check_timestamps(
    ep: Optional[Episode],
    blocks: Optional[Dict[str, bytes]],
    config: QAConfig,
) -> CheckResult:
    """Check 5: Timestamp monotonicity, dropped-frame gaps, and sampling jitter CV."""
    timelines = _collect_timelines(ep, blocks)

    total_neg_dt = 0
    total_zero_dt = 0
    total_gaps = 0
    max_jitter_cv = 0.0
    worst_source = ""

    for src_name, ts in timelines:
        if ts is None or ts.size < 2:
            continue
        ts_i64 = np.asarray(ts, dtype=np.int64).reshape(-1)
        prev = ts_i64[:-1]
        curr = ts_i64[1:]

        neg_mask = curr < prev
        zero_mask = curr == prev
        neg_dt = int(np.sum(neg_mask))
        zero_dt = int(np.sum(zero_mask))

        # Exact integer delta when non-overflowing, preserving 1-ns precision at 1e18 epoch_ns
        with np.errstate(over="ignore"):
            dt_i64 = curr - prev
        overflow_mask = ((curr > prev) & (dt_i64 < 0)) | ((curr < prev) & (dt_i64 > 0))
        if np.any(overflow_mask):
            dt_f64 = np.array(
                [float(int(c) - int(p)) for p, c in zip(prev, curr)],
                dtype=np.float64,
            )
        else:
            dt_f64 = dt_i64.astype(np.float64)

        pos_dt = dt_f64[curr > prev]
        if pos_dt.size > 0:
            med_dt = float(np.median(pos_dt))
            gaps = int(np.sum(dt_f64 > config.gap_multiplier * med_dt))
            jitter_cv = float(np.std(dt_f64) / med_dt) if med_dt > 0.0 else 0.0
        else:
            gaps = 0
            jitter_cv = 0.0

        total_neg_dt += neg_dt
        total_zero_dt += zero_dt
        total_gaps += gaps
        if jitter_cv > max_jitter_cv:
            max_jitter_cv = jitter_cv
        if (neg_dt > 0 or gaps > config.max_gaps) and not worst_source:
            worst_source = src_name

    metrics: Dict[str, Any] = {
        "neg_dt": int(total_neg_dt),
        "zero_dt": int(total_zero_dt),
        "gaps": int(total_gaps),
        "jitter_cv": round(float(max_jitter_cv), 6),
    }

    if total_neg_dt > 0 or total_gaps > config.max_gaps:
        return CheckResult(
            status="FAIL",
            metrics=metrics,
            message=(
                f"Timestamp failure on {worst_source or 'timeline'}: "
                f"neg_dt={total_neg_dt}, gaps={total_gaps}"
            ),
        )
    if total_zero_dt > 0 or max_jitter_cv > config.max_jitter_cv:
        return CheckResult(
            status="WARN",
            metrics=metrics,
            message=(
                f"Timestamp warning: zero_dt={total_zero_dt}, "
                f"jitter_cv={max_jitter_cv:.4f}"
            ),
        )
    return CheckResult(status="PASS", metrics=metrics)


def _compute_near_dup_embedding(
    ep: Episode,
    k_points: int = 32,
) -> Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]:
    """Resample sorted continuous non-image channels to K=32 points -> flat float64 vector."""
    channels = _iter_continuous_kinematic_channels(ep)
    if not channels:
        return None

    sig_parts: List[Tuple[str, int]] = []
    vec_parts: List[np.ndarray] = []
    xq = np.linspace(0.0, 1.0, k_points)
    max_t = int(ep.length)

    for full_name, _ch, arr in channels:
        t_len, dim = arr.shape
        if not np.all(np.isfinite(arr)):
            return None
        if t_len > max_t:
            max_t = t_len
        sig_parts.append((full_name, dim))
        xp = np.linspace(0.0, 1.0, t_len)
        resampled = np.empty((k_points, dim), dtype=np.float64)
        for d_idx in range(dim):
            resampled[:, d_idx] = np.interp(xq, xp, arr[:, d_idx])
        vec_parts.append(resampled.reshape(-1))

    if max_t <= 0:
        return None
    return tuple(sig_parts), max_t, np.concatenate(vec_parts)


def _run_duplicates_check(
    ep_reports: List[EpisodeQAReport],
    embeddings: List[Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]],
    config: QAConfig,
) -> Dict[str, List[Any]]:
    """Check 6: Corpus-wide exact identity and resampled trajectory near-duplicate detection."""
    for rep in ep_reports:
        rep.checks["duplicates"] = CheckResult(
            status="PASS",
            metrics={"exact_duplicate": False, "near_duplicate": False},
        )

    if len(ep_reports) < 2:
        return {"exact_groups": [], "near_pairs": []}

    # (a) Exact identity duplicates (quarantines later sorted paths, keeping first)
    by_identity: Dict[str, List[int]] = {}
    for idx, rep in enumerate(ep_reports):
        if rep.identity and len(rep.identity) == 64:
            by_identity.setdefault(rep.identity, []).append(idx)

    exact_groups: List[Dict[str, Any]] = []
    exact_dup_pairs: set[Tuple[int, int]] = set()
    for ident in sorted(by_identity):
        idxs = by_identity[ident]
        if len(idxs) < 2:
            continue
        kept_idx = idxs[0]
        kept_path = ep_reports[kept_idx].path
        dup_paths = [ep_reports[j].path for j in idxs[1:]]
        exact_groups.append(
            {
                "identity": ident,
                "kept": kept_path,
                "duplicates": dup_paths,
                "paths": [kept_path] + dup_paths,
            }
        )
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                exact_dup_pairs.add((idxs[a_i], idxs[b_i]))
        for dup_idx in idxs[1:]:
            ep_reports[dup_idx].checks["duplicates"] = CheckResult(
                status="FAIL",
                metrics={
                    "exact_duplicate": True,
                    "near_duplicate": False,
                    "duplicate_of": kept_path,
                },
                message=f"Exact identity duplicate of {kept_path}",
            )

    # (b) Near-duplicates grouped by channel signature
    by_sig: Dict[Tuple[Tuple[str, int], ...], List[int]] = {}
    for idx, emb in enumerate(embeddings):
        if emb is None:
            continue
        sig, _length, _vec = emb
        by_sig.setdefault(sig, []).append(idx)

    near_pairs: List[Dict[str, Any]] = []
    near_status = "FAIL" if config.fail_on_near_dup else "WARN"

    for sig in sorted(by_sig):
        group_idxs = by_sig[sig]
        if len(group_idxs) < 2:
            continue
        lengths = np.array([embeddings[i][1] for i in group_idxs], dtype=np.float64)  # type: ignore[index]
        mat = np.stack([embeddings[i][2] for i in group_idxs], axis=0)  # type: ignore[index]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        zero_norm = (norms[:, 0] == 0.0)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        mat_norm = mat / safe_norms
        cos_mat = np.clip(mat_norm @ mat_norm.T, -1.0, 1.0)

        g_size = len(group_idxs)
        for pos_a in range(g_size):
            idx_a = group_idxs[pos_a]
            len_a = lengths[pos_a]
            for pos_b in range(pos_a + 1, g_size):
                idx_b = group_idxs[pos_b]
                if (idx_a, idx_b) in exact_dup_pairs:
                    continue
                len_b = lengths[pos_b]
                max_len = max(len_a, len_b)
                if max_len <= 0.0 or abs(len_a - len_b) / max_len > 0.05:
                    continue

                if zero_norm[pos_a] and zero_norm[pos_b]:
                    cos_val = 1.0
                elif zero_norm[pos_a] or zero_norm[pos_b]:
                    cos_val = 0.0
                else:
                    cos_val = float(cos_mat[pos_a, pos_b])

                if cos_val < config.dup_cosine:
                    continue

                l1_val = float(np.mean(np.abs(mat[pos_a] - mat[pos_b])))
                if l1_val > config.dup_l1:
                    continue

                rep_a = ep_reports[idx_a]
                rep_b = ep_reports[idx_b]
                near_pairs.append(
                    {
                        "path_a": rep_a.path,
                        "path_b": rep_b.path,
                        "episode_id_a": rep_a.episode_id,
                        "episode_id_b": rep_b.episode_id,
                        "cosine": round(cos_val, 8),
                        "mean_l1": round(l1_val, 8),
                    }
                )

                # Flag later sorted path (rep_b) while preserving canonical first path (rep_a),
                # never downgrading an existing FAIL from exact-duplicate detection.
                cur_b = rep_b.checks["duplicates"]
                if cur_b.status != "FAIL":
                    rep_b.checks["duplicates"] = CheckResult(
                        status=near_status,
                        metrics={
                            "exact_duplicate": False,
                            "near_duplicate": True,
                            "near_duplicate_of": rep_a.path,
                            "cosine": round(cos_val, 8),
                            "mean_l1": round(l1_val, 8),
                        },
                        message=(
                            f"Near-duplicate of {rep_a.path} "
                            f"(cosine={cos_val:.6f}, mean_l1={l1_val:.6g})"
                        ),
                    )

    return {
        "exact_groups": exact_groups,
        "near_pairs": near_pairs,
    }


# ===========================================================================
# Target Discovery & Episode Scanning (File, Directory, or .wpack)
# ===========================================================================


def _is_wpack_file(path: Path) -> bool:
    if path.suffix.lower() == ".wpack":
        return True
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(6)
        return len(hdr) == 6 and hdr[:4] == b"SHRD" and hdr[5] == ROLE_WPACK
    except OSError:
        return False


def _inspect_raw_wshard_bytes(
    display_path: str,
    fallback_stem: str,
    raw_bytes: bytes,
    config: QAConfig,
    expected_identity: Optional[str] = None,
    source_path_for_verify: Optional[Path] = None,
) -> Tuple[
    EpisodeQAReport,
    Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]],
]:
    """Run Checks 1..5 on a single episode's raw W-SHARD bytes in a single pass."""
    blocks: Optional[Dict[str, bytes]] = None
    ep: Optional[Episode] = None
    identity = ""

    # Check 1: integrity
    try:
        blocks = _read_blocks(raw_bytes)
        if verify_identity is _orig_verify_identity:
            identity = _verify_identity_from_blocks(blocks, expected=expected_identity)
        else:
            target_arg: Any = (
                source_path_for_verify
                if source_path_for_verify is not None
                else io.BytesIO(raw_bytes)
            )
            if expected_identity is not None:
                identity = verify_identity(target_arg, expected=expected_identity)
            else:
                identity = verify_identity(target_arg)
        integrity_res = CheckResult(status="PASS", metrics={"verified": True})
    except Exception as exc:
        integrity_res = CheckResult(
            status="FAIL",
            metrics={"verified": False},
            message=str(exc),
        )

    # Decode Episode from blocks (with fallback stripping non-monotonic time/* if needed)
    if blocks is not None:
        try:
            ep = _episode_from_blocks(blocks)
        except Exception:
            try:
                stripped = {
                    k: v
                    for k, v in blocks.items()
                    if not k.startswith("time/") or k == "time/ticks"
                }
                ep = _episode_from_blocks(stripped)
            except Exception:
                ep = None
        if ep is None:
            try:
                ep = load_wshard(io.BytesIO(raw_bytes))
            except Exception:
                ep = None

    if ep is not None:
        ep_id = ep.id or fallback_stem
        nan_res = _check_nan_inf(ep)
        frz_res = _check_frozen_frames(ep, config)
        spk_res = _check_velocity_spikes(ep, config)
        ts_res = _check_timestamps(ep, blocks, config)
        emb = _compute_near_dup_embedding(ep)
    else:
        ep_id = _extract_fallback_episode_id(raw_bytes, fallback_stem)
        skip_metrics = {"skipped_due_to_integrity": True}
        nan_res = CheckResult(status="PASS", metrics={"nan_count": 0, "inf_count": 0, **skip_metrics})
        frz_res = CheckResult(
            status="PASS",
            metrics={"max_frozen_run": 0, "frozen_frac": 0.0, **skip_metrics},
        )
        spk_res = CheckResult(
            status="PASS",
            metrics={"max_z": 0.0, "spike_count": 0, "spike_frac": 0.0, **skip_metrics},
        )
        ts_res = _check_timestamps(None, blocks, config) if blocks is not None else CheckResult(
            status="PASS",
            metrics={"neg_dt": 0, "zero_dt": 0, "gaps": 0, "jitter_cv": 0.0, **skip_metrics},
        )
        emb = None

    checks = {
        "integrity": integrity_res,
        "nan_inf": nan_res,
        "frozen_frames": frz_res,
        "velocity_spikes": spk_res,
        "timestamps": ts_res,
    }
    ep_rep = EpisodeQAReport(
        path=display_path,
        episode_id=ep_id,
        identity=identity,
        status="PASS",
        checks=checks,
    )
    ep_rep.recompute_status()
    return ep_rep, emb


def _scan_wpack_reader(
    reader: Any,
    label_prefix: str,
    config: QAConfig,
) -> Tuple[
    List[EpisodeQAReport],
    List[Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]],
]:
    """Scan all episodes exposed by a duck-typed ``WPackReader`` instance."""
    ep_ids = sorted(reader.episode_ids())
    if not ep_ids:
        raise ValueError(f"No episodes found in WPack bundle: {label_prefix}")

    reports: List[EpisodeQAReport] = []
    embeddings: List[Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]] = []

    has_raw = callable(getattr(reader, "read_raw_wshard", None))
    has_get_entry = callable(getattr(reader, "get_entry", None))

    for ep_id in ep_ids:
        display_path = f"{label_prefix}::{ep_id}"
        expected_id: Optional[str] = None
        if has_get_entry:
            try:
                entry = reader.get_entry(ep_id)
                rec_id = getattr(entry, "identity", "")
                if isinstance(rec_id, str) and len(rec_id) == 64:
                    expected_id = rec_id
            except Exception:
                expected_id = None

        if has_raw:
            try:
                raw_bytes = reader.read_raw_wshard(ep_id)
            except Exception as exc:
                rep = EpisodeQAReport(
                    path=display_path,
                    episode_id=ep_id,
                    identity="",
                    status="FAIL",
                    checks={
                        "integrity": CheckResult(
                            status="FAIL",
                            metrics={"verified": False},
                            message=str(exc),
                        ),
                        "nan_inf": CheckResult(status="PASS", metrics={"nan_count": 0, "inf_count": 0}),
                        "frozen_frames": CheckResult(
                            status="PASS", metrics={"max_frozen_run": 0, "frozen_frac": 0.0}
                        ),
                        "velocity_spikes": CheckResult(
                            status="PASS", metrics={"max_z": 0.0, "spike_count": 0, "spike_frac": 0.0}
                        ),
                        "timestamps": CheckResult(
                            status="PASS",
                            metrics={"neg_dt": 0, "zero_dt": 0, "gaps": 0, "jitter_cv": 0.0},
                        ),
                    },
                )
                rep.recompute_status()
                reports.append(rep)
                embeddings.append(None)
                continue

            rep, emb = _inspect_raw_wshard_bytes(
                display_path=display_path,
                fallback_stem=ep_id,
                raw_bytes=raw_bytes,
                config=config,
                expected_identity=expected_id,
            )
            reports.append(rep)
            embeddings.append(emb)
        else:
            # Duck-typed WPackReader fallback exposing load_episode() without read_raw_wshard()
            try:
                ep = reader.load_episode(ep_id, verify_identity=True)
                integrity_res = CheckResult(status="PASS", metrics={"verified": True})
                ident = expected_id or ""
            except TypeError:
                ep = reader.load_episode(ep_id)
                integrity_res = CheckResult(status="PASS", metrics={"verified": True})
                ident = expected_id or ""
            except Exception as exc:
                rep = EpisodeQAReport(
                    path=display_path,
                    episode_id=ep_id,
                    identity="",
                    status="FAIL",
                    checks={
                        "integrity": CheckResult(
                            status="FAIL",
                            metrics={"verified": False},
                            message=str(exc),
                        ),
                        "nan_inf": CheckResult(status="PASS", metrics={"nan_count": 0, "inf_count": 0}),
                        "frozen_frames": CheckResult(
                            status="PASS", metrics={"max_frozen_run": 0, "frozen_frac": 0.0}
                        ),
                        "velocity_spikes": CheckResult(
                            status="PASS", metrics={"max_z": 0.0, "spike_count": 0, "spike_frac": 0.0}
                        ),
                        "timestamps": CheckResult(
                            status="PASS",
                            metrics={"neg_dt": 0, "zero_dt": 0, "gaps": 0, "jitter_cv": 0.0},
                        ),
                    },
                )
                rep.recompute_status()
                reports.append(rep)
                embeddings.append(None)
                continue

            checks = {
                "integrity": integrity_res,
                "nan_inf": _check_nan_inf(ep),
                "frozen_frames": _check_frozen_frames(ep, config),
                "velocity_spikes": _check_velocity_spikes(ep, config),
                "timestamps": _check_timestamps(ep, None, config),
            }
            rep = EpisodeQAReport(
                path=display_path,
                episode_id=ep.id or ep_id,
                identity=ident,
                status="PASS",
                checks=checks,
            )
            rep.recompute_status()
            reports.append(rep)
            embeddings.append(_compute_near_dup_embedding(ep))

    return reports, embeddings


# ===========================================================================
# Thread-Safe Parallel QA Worker Pool (v0.3)
# ===========================================================================
# All heavy per-episode QA kernels (SHA-256, CRC32C, ZSTD/LZ4, PyAV/FFmpeg
# decode, NumPy MAD/diff) release the Python GIL in C. Using ThreadPoolExecutor
# avoids POSIX fork deadlocks, spawn startup latency, <stdin>/notebook crashes,
# and memory duplication while preserving 100% deterministic task_index order.


def _run_parallel_tasks(
    task_fns: Sequence[
        Callable[
            [],
            Tuple[
                EpisodeQAReport,
                Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]],
            ],
        ]
    ],
    workers: int,
) -> Tuple[
    List[EpisodeQAReport],
    List[Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]],
]:
    """Execute per-episode QA callables across bounded threads in deterministic order."""
    n = len(task_fns)
    max_workers = min(workers, n)
    max_in_flight = max(2, 2 * max_workers)
    ordered_reports: List[Optional[EpisodeQAReport]] = [None] * n
    ordered_embs: List[Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]] = [None] * n

    def _run_indexed(idx: int) -> Tuple[
        int,
        EpisodeQAReport,
        Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]],
    ]:
        # Pin 1 decoder thread per worker thread so W workers never oversubscribe CPU cores.
        prev_dt = getattr(_QA_TLS, "decoder_threads", None)
        _QA_TLS.decoder_threads = 1
        try:
            rep, emb = task_fns[idx]()
            return idx, rep, emb
        finally:
            _QA_TLS.decoder_threads = prev_dt

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            in_flight: set = set()
            next_idx = 0

            while next_idx < n or in_flight:
                while next_idx < n and len(in_flight) < max_in_flight:
                    in_flight.add(pool.submit(_run_indexed, next_idx))
                    next_idx += 1

                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    t_idx, rep, emb = fut.result()
                    ordered_reports[t_idx] = rep
                    ordered_embs[t_idx] = emb
    finally:
        # Release any thread-local decoder contexts allocated on pooled threads.
        try:
            from .video import clear_video_decoder_pool

            clear_video_decoder_pool()
        except Exception:
            pass

    return [r for r in ordered_reports if r is not None], ordered_embs


def _eval_wpack_episode_from_reader(
    reader: Any,
    label_prefix: str,
    ep_id: str,
    config: QAConfig,
) -> Tuple[
    EpisodeQAReport,
    Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]],
]:
    display_path = f"{label_prefix}::{ep_id}"
    expected_id: Optional[str] = None
    if callable(getattr(reader, "get_entry", None)):
        try:
            entry = reader.get_entry(ep_id)
            rec_id = getattr(entry, "identity", "")
            if isinstance(rec_id, str) and len(rec_id) == 64:
                expected_id = rec_id
        except Exception:
            expected_id = None

    try:
        raw_bytes = reader.read_raw_wshard(ep_id)
    except Exception as exc:
        rep = EpisodeQAReport(
            path=display_path,
            episode_id=ep_id,
            identity="",
            status="FAIL",
            checks={
                "integrity": CheckResult(
                    status="FAIL",
                    metrics={"verified": False},
                    message=str(exc),
                ),
                "nan_inf": CheckResult(status="PASS", metrics={"nan_count": 0, "inf_count": 0}),
                "frozen_frames": CheckResult(
                    status="PASS", metrics={"max_frozen_run": 0, "frozen_frac": 0.0}
                ),
                "velocity_spikes": CheckResult(
                    status="PASS", metrics={"max_z": 0.0, "spike_count": 0, "spike_frac": 0.0}
                ),
                "timestamps": CheckResult(
                    status="PASS",
                    metrics={"neg_dt": 0, "zero_dt": 0, "gaps": 0, "jitter_cv": 0.0},
                ),
            },
        )
        rep.recompute_status()
        return rep, None

    return _inspect_raw_wshard_bytes(
        display_path=display_path,
        fallback_stem=ep_id,
        raw_bytes=raw_bytes,
        config=config,
        expected_identity=expected_id,
    )


def run_qa(
    target: Union[str, Path, Sequence[Union[str, Path]], Any],
    config: Optional[QAConfig] = None,
    *,
    recursive: bool = False,
    workers: int = 1,
) -> QAReport:
    """Run all 6 automated data-hygiene checks over a file, directory, list, or ``.wpack``.

    Args:
        target: Single ``.wshard`` file, directory of ``.wshard`` files, ``.wpack``
            bundle path, sequence of ``.wshard`` paths, or duck-typed ``WPackReader``.
        config: Optional ``QAConfig`` (uses §5.1 calibrated defaults when None).
        recursive: Recurse into subdirectories when ``target`` is a directory.
        workers: Number of parallel worker threads (default ``1``; all heavy C
            kernels release the GIL and output order is 100% deterministic).

    Returns:
        ``QAReport`` with per-episode ``CheckResult`` entries, summary counts, and
        corpus-wide duplicate analysis.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError(f"workers must be an int >= 1, got {workers!r}")
    cfg = config if config is not None else QAConfig()
    cfg.validate()
    t0 = time.perf_counter()

    ep_reports: List[EpisodeQAReport] = []
    embeddings: List[Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]] = []

    def _make_file_task(fpath: Path):
        def _task():
            raw_bytes = fpath.read_bytes()
            return _inspect_raw_wshard_bytes(
                display_path=str(fpath),
                fallback_stem=fpath.stem,
                raw_bytes=raw_bytes,
                config=cfg,
                source_path_for_verify=fpath,
            )

        return _task

    # Case 1: Already-instantiated duck-typed WPackReader
    if callable(getattr(target, "episode_ids", None)) and (
        callable(getattr(target, "read_raw_wshard", None))
        or callable(getattr(target, "load_episode", None))
    ):
        ep_ids = sorted(target.episode_ids())
        if (
            workers > 1
            and len(ep_ids) > 1
            and callable(getattr(target, "read_raw_wshard", None))
        ):
            tasks = [
                (lambda eid=ep_id: _eval_wpack_episode_from_reader(target, "<wpack>", eid, cfg))
                for ep_id in ep_ids
            ]
            ep_reports, embeddings = _run_parallel_tasks(tasks, workers)
        else:
            ep_reports, embeddings = _scan_wpack_reader(target, "<wpack>", cfg)
    elif isinstance(target, (str, Path)):
        path = Path(target).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"QA target not found: {path}")

        if path.is_dir():
            pattern_iter = path.rglob("*.wshard") if recursive else path.glob("*.wshard")
            files = sorted((p for p in pattern_iter if p.is_file()), key=lambda p: str(p))
            if not files:
                raise ValueError(f"No .wshard files found in directory: {path}")
            if workers > 1 and len(files) > 1:
                ep_reports, embeddings = _run_parallel_tasks(
                    [_make_file_task(fp) for fp in files], workers
                )
            else:
                for fpath in files:
                    rep, emb = _make_file_task(fpath)()
                    ep_reports.append(rep)
                    embeddings.append(emb)
        elif _is_wpack_file(path):
            try:
                from .wpack import WPackReader  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ValueError(
                    f"Cannot read .wpack bundle {path}: wshard.wpack is not available"
                ) from exc
            try:
                reader = WPackReader(path, use_mmap=False, meta_cache_max_entries=0)
            except TypeError:
                reader = WPackReader(path)
            try:
                ep_ids = sorted(reader.episode_ids())
                if not ep_ids:
                    raise ValueError(f"No episodes found in WPack bundle: {path}")
                if (
                    workers > 1
                    and len(ep_ids) > 1
                    and callable(getattr(reader, "read_raw_wshard", None))
                ):
                    label_str = str(path)
                    tasks = [
                        (lambda eid=ep_id: _eval_wpack_episode_from_reader(reader, label_str, eid, cfg))
                        for ep_id in ep_ids
                    ]
                    ep_reports, embeddings = _run_parallel_tasks(tasks, workers)
                else:
                    ep_reports, embeddings = _scan_wpack_reader(reader, str(path), cfg)
            finally:
                close_fn = getattr(reader, "close", None)
                if callable(close_fn):
                    close_fn()
        else:
            rep, emb = _make_file_task(path)()
            ep_reports.append(rep)
            embeddings.append(emb)
    elif isinstance(target, Sequence):
        paths = sorted((Path(p).expanduser() for p in target), key=lambda p: str(p))
        if not paths:
            raise ValueError("Empty target sequence provided to run_qa")
        for fpath in paths:
            if not fpath.exists():
                raise FileNotFoundError(f"QA target not found: {fpath}")
        if workers > 1 and len(paths) > 1:
            ep_reports, embeddings = _run_parallel_tasks(
                [_make_file_task(fp) for fp in paths], workers
            )
        else:
            for fpath in paths:
                rep, emb = _make_file_task(fpath)()
                ep_reports.append(rep)
                embeddings.append(emb)
    else:
        raise TypeError(f"Unsupported QA target type: {type(target).__name__}")

    # Check 6: Corpus-wide duplicates
    duplicates = _run_duplicates_check(ep_reports, embeddings, cfg)

    # Release any thread-local video decoders left on the calling thread (workers=1)
    # so subsequent POSIX os.fork() calls never inherit live FFmpeg/libdav1d contexts.
    try:
        from .video import clear_video_decoder_pool

        clear_video_decoder_pool()
    except Exception:
        pass

    # Recompute final per-episode statuses and summary counts
    passed = 0
    warned = 0
    failed = 0
    for rep in ep_reports:
        st = rep.recompute_status()
        if st == "PASS":
            passed += 1
        elif st == "WARN":
            warned += 1
        else:
            failed += 1

    elapsed = time.perf_counter() - t0
    summary = {
        "total": len(ep_reports),
        "passed": passed,
        "warned": warned,
        "failed": failed,
        "quarantined": failed,
    }
    return QAReport(
        schema=QA_REPORT_SCHEMA,
        summary=summary,
        thresholds=cfg.to_dict(),
        episodes=ep_reports,
        duplicates=duplicates,
        elapsed_sec=elapsed,
    )


# ===========================================================================
# Report Formatters (JSON, Quarantine Manifest, Markdown)
# ===========================================================================


def format_qa_json(report: QAReport, *, indent: Optional[int] = 2) -> str:
    """Format ``QAReport`` as ``wshard.qa.v1`` JSON."""
    return json.dumps(report.to_dict(), indent=indent, sort_keys=False, allow_nan=False) + "\n"


def format_quarantine_json(report: QAReport, *, indent: Optional[int] = 2) -> str:
    """Format quarantined (`FAIL`) episodes as ``wshard.quarantine.v1`` JSON."""
    return (
        json.dumps(report.to_quarantine_dict(), indent=indent, sort_keys=False, allow_nan=False)
        + "\n"
    )


def format_qa_markdown(report: QAReport) -> str:
    """Format ``QAReport`` as a structured Markdown report ending with ``## SUMMARY``."""
    lines: List[str] = []
    s = report.summary
    total = s.get("total", len(report.episodes))
    passed = s.get("passed", 0)
    warned = s.get("warned", 0)
    failed = s.get("failed", 0)
    quarantined = s.get("quarantined", failed)

    lines.append("# W-SHARD Data Hygiene QA Report")
    lines.append("")
    lines.append(f"- **Schema:** `{report.schema}`")
    lines.append(f"- **Total Episodes:** {total}")
    lines.append(f"- **Passed:** {passed} | **Warned:** {warned} | **Failed (Quarantined):** {quarantined}")
    lines.append(f"- **Elapsed:** {report.elapsed_sec:.3f} s")
    lines.append("")

    # Per-check summary table
    lines.append("## Per-Check Breakdown")
    lines.append("")
    lines.append("| Check | PASS | WARN | FAIL |")
    lines.append("|---|---:|---:|---:|")
    for chk_name in QA_CHECK_NAMES:
        c_pass = sum(
            1 for e in report.episodes if e.checks.get(chk_name, CheckResult("PASS")).status == "PASS"
        )
        c_warn = sum(
            1 for e in report.episodes if e.checks.get(chk_name, CheckResult("PASS")).status == "WARN"
        )
        c_fail = sum(
            1 for e in report.episodes if e.checks.get(chk_name, CheckResult("PASS")).status == "FAIL"
        )
        lines.append(f"| `{chk_name}` | {c_pass} | {c_warn} | {c_fail} |")
    lines.append("")

    # Anomalies section
    anomalies = [e for e in report.episodes if e.status in ("FAIL", "WARN")]
    if anomalies:
        lines.append("## Anomalies & Quarantined Episodes")
        lines.append("")
        lines.append("| Status | Episode ID | Path | Triggered Checks |")
        lines.append("|---|---|---|---|")
        # Sort FAIL first, then WARN
        ordered = sorted(anomalies, key=lambda e: (0 if e.status == "FAIL" else 1, e.path))
        for ep in ordered[:50]:
            trig = ep.failed_checks + ep.warned_checks
            trig_str = ", ".join(f"`{c}`" for c in trig) if trig else "-"
            lines.append(f"| **{ep.status}** | `{ep.episode_id}` | `{ep.path}` | {trig_str} |")
        if len(ordered) > 50:
            lines.append(f"| ... | ... | *({len(ordered) - 50} additional episodes omitted)* | ... |")
        lines.append("")

    exact_groups = report.duplicates.get("exact_groups", [])
    near_pairs = report.duplicates.get("near_pairs", [])
    if exact_groups or near_pairs:
        lines.append("## Corpus Duplicates")
        lines.append("")
        lines.append(f"- **Exact identity duplicate groups:** {len(exact_groups)}")
        lines.append(f"- **Near-duplicate trajectory pairs:** {len(near_pairs)}")
        lines.append("")

    verdict = "PASS" if failed == 0 else "FAIL"
    lines.append("## SUMMARY")
    lines.append("")
    lines.append(
        f"- **Verdict:** **{verdict}** — scanned **{total}** episode(s) in **{report.elapsed_sec:.3f} s**: "
        f"**{passed}** PASS, **{warned}** WARN, **{failed}** FAIL (**{quarantined}** quarantined)."
    )
    lines.append(
        f"- **Duplicates:** **{len(exact_groups)}** exact identity group(s), "
        f"**{len(near_pairs)}** near-duplicate pair(s)."
    )
    return "\n".join(lines) + "\n"


# ===========================================================================
# CLI Subparser & Entry Point (`wshard qa`)
# ===========================================================================


def add_qa_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the ``wshard qa`` subcommand onto an ``argparse`` subparsers object."""
    p = subparsers.add_parser(
        "qa",
        help="Run automated robotics data-hygiene checks over .wshard / .wpack datasets",
        description=(
            "Run all 6 automated W-SHARD data-hygiene checks (integrity, nan_inf, "
            "frozen_frames, velocity_spikes, timestamps, duplicates) and optionally "
            "write JSON (wshard.qa.v1), quarantine (wshard.quarantine.v1), and "
            "Markdown reports. Exits 0 if 0 episodes FAIL, 1 if >= 1 episode FAILS, "
            "or 2 on CLI/IO usage errors."
        ),
    )
    _populate_qa_arguments(p)
    return p


def build_qa_parser() -> argparse.ArgumentParser:
    """Build a standalone ``ArgumentParser`` for ``wshard qa``."""
    p = argparse.ArgumentParser(
        prog="wshard qa",
        description="Automated data-hygiene QA suite for W-SHARD datasets",
    )
    _populate_qa_arguments(p)
    return p


def _populate_qa_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "path",
        metavar="<path_or_dir_or_wpack>",
        help="Single .wshard file, directory of .wshard files, or .wpack bundle",
    )
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories for .wshard files",
    )
    p.add_argument(
        "--json",
        metavar="<report.json>",
        default=None,
        dest="json_out",
        help="Write wshard.qa.v1 JSON report to this path",
    )
    p.add_argument(
        "--markdown",
        metavar="<report.md>",
        default=None,
        dest="markdown_out",
        help="Write Markdown QA report (ending with ## SUMMARY) to this path",
    )
    p.add_argument(
        "--quarantine",
        metavar="<quarantine.json>",
        default=None,
        dest="quarantine_out",
        help="Write wshard.quarantine.v1 manifest of failed episodes to this path",
    )

    p.add_argument(
        "--profile",
        choices=sorted(QA_PROFILES.keys()),
        default="strict",
        dest="profile",
        help="Named calibration profile (strict [default], robotics_teleop, web_video)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        dest="workers",
        help="Number of parallel worker threads (default: 1; deterministic order)",
    )
    p.add_argument(
        "--allow-quarantine",
        action="store_true",
        dest="allow_quarantine",
        help="Exit 0 even when episodes are quarantined (useful in set -e pipelines after writing --quarantine)",
    )

    # Check 3 thresholds (default=None so explicit CLI flags override --profile without clobbering it)
    p.add_argument("--frozen-mad-eps", type=float, default=None, dest="frozen_mad_eps")
    p.add_argument("--warn-frozen-run", type=int, default=None, dest="warn_frozen_run")
    p.add_argument("--max-frozen-run", type=int, default=None, dest="max_frozen_run")
    p.add_argument("--max-frozen-frac", type=float, default=None, dest="max_frozen_frac")

    # Check 4 thresholds
    p.add_argument("--spike-sigma", type=float, default=None, dest="spike_sigma")
    p.add_argument("--fail-spike-sigma", type=float, default=None, dest="fail_spike_sigma")
    p.add_argument("--max-spike-frac", type=float, default=None, dest="max_spike_frac")
    p.add_argument("--max-abs-delta", type=float, default=None, dest="max_abs_delta")

    # Check 5 thresholds
    p.add_argument("--gap-multiplier", type=float, default=None, dest="gap_multiplier")
    p.add_argument("--max-gaps", type=int, default=None, dest="max_gaps")
    p.add_argument("--max-jitter-cv", type=float, default=None, dest="max_jitter_cv")

    # Check 6 thresholds
    p.add_argument("--dup-cosine", type=float, default=None, dest="dup_cosine")
    p.add_argument("--dup-l1", type=float, default=None, dest="dup_l1")
    p.add_argument("--fail-on-near-dup", action="store_true", default=None, dest="fail_on_near_dup")

    # Video options
    p.add_argument("--video-stride", type=int, default=None, dest="video_stride")


def cmd_qa(args: argparse.Namespace) -> int:
    """CLI handler for ``wshard qa``.

    Exit codes:
      - ``0``: No ``FAIL`` episodes (warnings allowed), or ``--allow-quarantine`` set.
      - ``1``: ``>= 1`` ``FAIL`` (quarantined) episode (unless ``--allow-quarantine``).
      - ``2``: CLI / I/O usage error.
    """
    target_path = getattr(args, "path", None)
    if not target_path:
        print("error: missing target path for wshard qa", file=sys.stderr)
        return 2

    profile = getattr(args, "profile", None) or "strict"
    workers = getattr(args, "workers", 1)
    if workers is None:
        workers = 1

    override_specs: Tuple[Tuple[str, Any], ...] = (
        ("frozen_mad_eps", float),
        ("warn_frozen_run", int),
        ("max_frozen_run", int),
        ("max_frozen_frac", float),
        ("spike_sigma", float),
        ("fail_spike_sigma", float),
        ("max_spike_frac", float),
        ("max_abs_delta", float),
        ("gap_multiplier", float),
        ("max_gaps", int),
        ("max_jitter_cv", float),
        ("dup_cosine", float),
        ("dup_l1", float),
        ("fail_on_near_dup", bool),
        ("video_stride", int),
    )

    try:
        overrides: Dict[str, Any] = {}
        for attr, caster in override_specs:
            val = getattr(args, attr, None)
            if val is not None:
                overrides[attr] = caster(val)
        config = QAConfig.from_profile(profile, **overrides)
    except (TypeError, ValueError) as exc:
        print(f"error: invalid QA configuration: {exc}", file=sys.stderr)
        return 2

    recursive = bool(getattr(args, "recursive", False))
    try:
        report = run_qa(target_path, config=config, recursive=recursive, workers=int(workers))
    except (FileNotFoundError, ValueError, OSError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json_out = getattr(args, "json_out", None) or getattr(args, "json", None)
    md_out = getattr(args, "markdown_out", None) or getattr(args, "markdown", None)
    quar_out = getattr(args, "quarantine_out", None) or getattr(args, "quarantine", None)

    try:
        if json_out:
            p_json = Path(json_out).expanduser()
            p_json.parent.mkdir(parents=True, exist_ok=True)
            p_json.write_text(format_qa_json(report), encoding="utf-8")
        if md_out:
            p_md = Path(md_out).expanduser()
            p_md.parent.mkdir(parents=True, exist_ok=True)
            p_md.write_text(format_qa_markdown(report), encoding="utf-8")
        if quar_out:
            p_quar = Path(quar_out).expanduser()
            p_quar.parent.mkdir(parents=True, exist_ok=True)
            p_quar.write_text(format_quarantine_json(report), encoding="utf-8")
    except OSError as exc:
        print(f"error writing QA output: {exc}", file=sys.stderr)
        return 2

    s = report.summary
    verdict = "PASS" if s["failed"] == 0 else "FAIL"
    print(
        f"QA {verdict}  profile={config.profile}  total={s['total']}  passed={s['passed']}  "
        f"warned={s['warned']}  failed={s['failed']}  "
        f"quarantined={s['quarantined']}  elapsed={report.elapsed_sec:.3f}s"
    )
    if bool(getattr(args, "allow_quarantine", False)):
        return 0
    return 0 if s["failed"] == 0 else 1


__all__ = [
    "QA_REPORT_SCHEMA",
    "QUARANTINE_SCHEMA",
    "QA_CHECK_NAMES",
    "QA_PROFILES",
    "QAConfig",
    "CheckResult",
    "EpisodeQAReport",
    "QAReport",
    "run_qa",
    "format_qa_json",
    "format_qa_markdown",
    "format_quarantine_json",
    "add_qa_parser",
    "build_qa_parser",
    "cmd_qa",
]
