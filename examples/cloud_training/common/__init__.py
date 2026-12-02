"""Shared W-SHARD v0.2 + Cowrie v1.3.1 cloud training infrastructure."""
from __future__ import annotations

from .wshard_cowrie_bridge import (
    CowrieRunLedger,
    get_instrument_metadata,
    load_episode_statepage,
    paired_bootstrap_ci,
    probe_statepage_tamper_rejection,
    save_episode_statepage,
)
from .lerobot_v3_ingest import (
    deterministic_episode_split,
    encode_h264_annexb,
    ingest_droid_slice,
    ingest_tiktok_videos,
    ingest_xvla_soft_fold_slice,
)

try:
    from .wpack_dataset import ForkSafeWPackHandle, WPackWindowDataset
except ImportError:  # pragma: no cover - allow ingest-only environments without torch
    ForkSafeWPackHandle = None  # type: ignore[assignment,misc]
    WPackWindowDataset = None  # type: ignore[assignment,misc]

__all__ = [
    "CowrieRunLedger",
    "ForkSafeWPackHandle",
    "WPackWindowDataset",
    "deterministic_episode_split",
    "encode_h264_annexb",
    "get_instrument_metadata",
    "ingest_droid_slice",
    "ingest_tiktok_videos",
    "ingest_xvla_soft_fold_slice",
    "load_episode_statepage",
    "paired_bootstrap_ci",
    "probe_statepage_tamper_rejection",
    "save_episode_statepage",
]
