"""Parallel LeRobot v3.0 & Wild Video (TikTok) -> W-SHARD v0.2 + .wpack + QA Ingestion.

Implements the locked contract in `common-api-contract.md`:
  - `encode_h264_annexb`: fast libx264 Annex-B encoder (`bf=0, repeat-headers=1`) returning
    `(bitstream_bytes, VideoIndex, VideoMeta)` validated against WVID v1.
  - `ingest_droid_slice`: `lerobot/droid_1.0.1@71da9dcba338f53889907ac5762a2ebc6c2e55ff`
  - `ingest_xvla_soft_fold_slice`: `lerobot/xvla-soft-fold@d4d219929b2d417c5dcbc723148fd6b7aaca7261`
    with all 96D state + 14D action + 4 real per-arm hardware timestamp timelines
    (`time/signal/eef_left`, `time/signal/eef_right`, `time/signal/qpos_left`, `time/signal/qpos_right`).
  - `ingest_tiktok_videos`: `Shofo/shofo-tiktok-general-small@93625fe8042be012276b2d88fd27860c4ee68200`
    with Cowrie `0x84` taint metadata, `event/captions`, and corrupt-MP4 fault tolerance.
  - `deterministic_episode_split`: SHA-256 hash bucketing with zero leakage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    Modality,
    Provenance,
    QAConfig,
    TimebaseSpec,
    TimebaseType,
    VideoIndex,
    VideoMeta,
    WPackReader,
    encode_video_channel,
    format_qa_json,
    format_qa_markdown,
    format_quarantine_json,
    load_wshard,
    pack_wshards,
    run_qa,
    save_wshard,
)
from wshard.qa import (
    CheckResult,
    EpisodeQAReport,
    QA_REPORT_SCHEMA,
    QAReport,
    _inspect_raw_wshard_bytes,
    _run_duplicates_check,
)

# Pinned HF dataset revisions (verified 2026-12-02 in PREREGISTERED_TRAINING.md)
DROID_REPO_ID = "lerobot/droid_1.0.1"
DROID_HF_SHA = "71da9dcba338f53889907ac5762a2ebc6c2e55ff"

XVLA_REPO_ID = "lerobot/xvla-soft-fold"
XVLA_HF_SHA = "d4d219929b2d417c5dcbc723148fd6b7aaca7261"

TIKTOK_REPO_ID = "Shofo/shofo-tiktok-general-small"
TIKTOK_HF_SHA = "93625fe8042be012276b2d88fd27860c4ee68200"


def encode_h264_annexb(
    frames_u8_thwc: np.ndarray,
    *,
    fps: float,
    gop_size: int = 30,
    crf: int = 23,
    preset: str = "veryfast",
) -> Tuple[bytes, VideoIndex, VideoMeta]:
    """Encode uint8[T, H, W, 3] RGB frames to H.264 Annex-B (bf=0, repeat-headers=1) + WVID v1 index."""
    arr = np.ascontiguousarray(frames_u8_thwc, dtype=np.uint8)
    ch = encode_video_channel(
        "_h264_annexb",
        arr,
        codec="h264",
        fps=float(fps),
        gop_size=int(gop_size),
        crf=int(crf),
        pix_fmt="yuv420p",
        codec_options={"preset": str(preset), "threads": "2"},
    )
    assert ch.video_index is not None and ch.video is not None
    raw_bytes = ch.data.tobytes()
    ch.video_index.validate(len(raw_bytes))
    return raw_bytes, ch.video_index, ch.video


# Exact XVLA 96D state indices to exclude from kinematic `state_full` (kept solely as time/signal/*)
_XVLA_CLOCK_INDICES: Tuple[int, ...] = (50, 51, 94, 95)
_XVLA_KINEMATIC_INDICES: Tuple[int, ...] = tuple(
    i for i in range(96) if i not in _XVLA_CLOCK_INDICES
)


def _align_quaternion_hemisphere(q: np.ndarray) -> np.ndarray:
    """Enforce continuous quaternion hemisphere along axis=0 (`dot(q[t], q[t-1]) >= 0`)."""
    out = np.asarray(q, dtype=np.float32).copy()
    if out.shape[0] < 2:
        return out
    dots = np.sum(out[1:] * out[:-1], axis=1)
    flips = dots < 0.0
    if np.any(flips):
        parity = np.cumsum(flips, axis=0) % 2
        signs = np.where(parity == 1, -1.0, 1.0).astype(np.float32)
        out[1:] *= signs[:, None]
    return out


def _sanitize_droid_kinematics(
    cart_pos: np.ndarray, extrinsics: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Unwrap cyclic +-pi Euler angles in DROID `cart_pos[:, 3:6]` & 3x6D `extrinsics` rot cols."""
    cp = np.asarray(cart_pos, dtype=np.float32).copy()
    ext = np.asarray(extrinsics, dtype=np.float32).copy()
    if cp.shape[0] >= 2 and cp.shape[1] >= 6:
        cp[:, 3:6] = np.unwrap(cp[:, 3:6].astype(np.float64), axis=0).astype(np.float32)
    if ext.shape[0] >= 2:
        for start in (3, 9, 15):
            if ext.shape[1] >= start + 3:
                ext[:, start : start + 3] = np.unwrap(
                    ext[:, start : start + 3].astype(np.float64), axis=0
                ).astype(np.float32)
    return cp, ext


def _sanitize_xvla_state_92d(state_96d: np.ndarray) -> np.ndarray:
    """Unwrap XVLA Euler angles, enforce continuous quaternion hemisphere, and strip 4 clock scalars.

    Raw 96D layout (`lerobot/xvla-soft-fold`):
      - `[0:14]` eef_euler: left `[0:3] xyz, [3:6] rpy, [6] grip`; right `[7:10] xyz, [10:13] rpy, [13] grip`
      - `[14:30]` eef_quat: left `[14:17] xyz, [17:21] quat, [21] grip`; right `[22:25] xyz, [25:29] quat, [29] grip`
      - `[30:50]` eef6d; `[50, 51]` eef_{left,right}_time (EXCLUDED);
      - `[52:66]` qpos; `[66:80]` qvel; `[80:94]` effort; `[94, 95]` qpos_{left,right}_time (EXCLUDED).
    Returns pure 92D kinematics (`float32[T, 92]`) with zero elapsed-clock leakage.
    """
    raw = np.asarray(state_96d, dtype=np.float32).copy()
    if raw.shape[0] >= 2 and raw.shape[1] >= 30:
        raw[:, 3:6] = np.unwrap(raw[:, 3:6].astype(np.float64), axis=0).astype(np.float32)
        raw[:, 10:13] = np.unwrap(raw[:, 10:13].astype(np.float64), axis=0).astype(np.float32)
        raw[:, 17:21] = _align_quaternion_hemisphere(raw[:, 17:21])
        raw[:, 25:29] = _align_quaternion_hemisphere(raw[:, 25:29])
    return np.ascontiguousarray(raw[:, _XVLA_KINEMATIC_INDICES], dtype=np.float32)


def deterministic_episode_split(
    episode_ids: List[str], val_frac: float = 0.10
) -> Tuple[List[str], List[str]]:
    """Deterministic SHA-256 hash bucketing split (strictly episode-level, 0 leakage)."""
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    unique_sorted = sorted(dict.fromkeys(str(e) for e in episode_ids))
    if len(unique_sorted) < 2:
        return list(unique_sorted), []

    train_ids: List[str] = []
    val_ids: List[str] = []
    denom = float(1 << 32)
    for eid in unique_sorted:
        h = int(hashlib.sha256(eid.encode("utf-8")).hexdigest()[:8], 16) / denom
        if h < val_frac:
            val_ids.append(eid)
        else:
            train_ids.append(eid)

    # Guarantee both train and val are non-empty when len >= 2
    if not val_ids:
        val_ids.append(train_ids.pop())
    elif not train_ids:
        train_ids.append(val_ids.pop())
    return train_ids, val_ids


# ---------------------------------------------------------------------------
# Internal Helpers: Download, Timestamp Sanitization, Sequential Video Slicer
# ---------------------------------------------------------------------------


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def _snapshot_download(repo_id: str, revision: str, local_dir: Path, allow_patterns: List[str]) -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        max_workers=8,
    )


def _sanitize_monotonic_ns(
    raw_seconds: Optional[np.ndarray],
    length: int,
    fallback_ns: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert raw float seconds to strictly valid int64 monotonic non-decreasing nanoseconds."""
    stats = {
        "used_fallback": False,
        "non_finite_count": 0,
        "non_monotonic_count": 0,
        "raw_span_s": 0.0,
    }
    if raw_seconds is None or len(raw_seconds) != length or length == 0:
        stats["used_fallback"] = True
        return np.asarray(fallback_ns, dtype=np.int64).copy(), stats

    arr = np.asarray(raw_seconds, dtype=np.float64).reshape(-1)
    finite = np.isfinite(arr)
    non_fin = int(np.sum(~finite))
    stats["non_finite_count"] = non_fin
    if non_fin == length:
        stats["used_fallback"] = True
        return np.asarray(fallback_ns, dtype=np.int64).copy(), stats

    if non_fin > 0:
        # Forward/backward fill non-finite entries
        good_idx = np.flatnonzero(finite)
        arr = np.interp(np.arange(length), good_idx, arr[good_idx])

    span = float(arr[-1] - arr[0])
    stats["raw_span_s"] = span
    # If timestamps are completely flat/zeroed or absurdly negative span, fall back cleanly
    if span <= 1e-6 and length > 1:
        stats["used_fallback"] = True
        return np.asarray(fallback_ns, dtype=np.int64).copy(), stats

    ts_ns = np.round(arr * 1e9).astype(np.int64)
    if length > 1:
        diffs = np.diff(ts_ns)
        neg_cnt = int(np.sum(diffs < 0))
        stats["non_monotonic_count"] = neg_cnt
        if neg_cnt > 0:
            ts_ns = np.maximum.accumulate(ts_ns)
    return ts_ns, stats


def _extract_2d_col(table: Any, col_name: str, expected_dim: int, length: int) -> np.ndarray:
    """Extract a fixed-size list / array column from a PyArrow table slice into float32[T, D]."""
    if col_name not in table.column_names:
        return np.zeros((length, expected_dim), dtype=np.float32)
    py_list = table[col_name].to_pylist()
    out = np.zeros((length, expected_dim), dtype=np.float32)
    for i, row in enumerate(py_list):
        if row is None:
            continue
        if isinstance(row, (list, tuple, np.ndarray)):
            k = min(len(row), expected_dim)
            out[i, :k] = np.asarray(row[:k], dtype=np.float32)
        else:
            out[i, 0] = float(row)
    return out


def _extract_1d_col(table: Any, col_name: str, dtype: Any, length: int, default: Any = 0) -> np.ndarray:
    if col_name not in table.column_names:
        return np.full((length,), default, dtype=dtype)
    py_list = table[col_name].to_pylist()
    vals = []
    for row in py_list:
        if row is None:
            vals.append(default)
        elif isinstance(row, (list, tuple, np.ndarray)):
            vals.append(row[0] if len(row) > 0 else default)
        else:
            vals.append(row)
    return np.asarray(vals, dtype=dtype)


def _resize_rgb_frames(
    frames: np.ndarray, target_hw: Tuple[int, int], *, center_crop: bool = False
) -> np.ndarray:
    """Resize uint8[T, H, W, 3] frames cleanly via Pillow BILINEAR."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    T, H, W, _ = frames.shape
    if H == th and W == tw:
        return frames
    out = np.empty((T, th, tw, 3), dtype=np.uint8)
    for i in range(T):
        img = Image.fromarray(frames[i], mode="RGB")
        if center_crop:
            # Crop largest centered rectangle matching target aspect ratio
            target_ar = tw / float(th)
            src_ar = W / float(H)
            if src_ar > target_ar:
                new_w = max(2, int(round(H * target_ar)))
                left = (W - new_w) // 2
                img = img.crop((left, 0, left + new_w, H))
            elif src_ar < target_ar:
                new_h = max(2, int(round(W / target_ar)))
                top = (H - new_h) // 2
                img = img.crop((0, top, W, top + new_h))
        img = img.resize((tw, th), Image.Resampling.BILINEAR)
        out[i] = np.asarray(img, dtype=np.uint8)
    return out


class _SequentialChunkVideoReader:
    """Fast sequential PyAV MP4 reader for LeRobot v3.0 chunked video files.

    Avoids redundant AV1 keyframe seeking when episodes are processed in
    ascending `(chunk_index, file_index, from_timestamp)` order inside a worker.
    """

    def __init__(self) -> None:
        self._path: Optional[Path] = None
        self._container: Any = None
        self._stream: Any = None
        self._iter: Any = None
        self._next_frame: Optional[Tuple[float, np.ndarray]] = None
        self._last_pts_s: float = -1e9
        self._tb: float = 1.0

    def close(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
        self._container = None
        self._stream = None
        self._iter = None
        self._next_frame = None
        self._path = None
        self._last_pts_s = -1e9

    def _open(self, path: Path) -> None:
        self.close()
        container = av.open(str(path))
        stream = container.streams.video[0]
        stream.thread_type = "FRAME"
        stream.thread_count = 2
        self._path = path
        self._container = container
        self._stream = stream
        self._tb = float(stream.time_base) if stream.time_base else (1.0 / 15360.0)
        self._iter = container.decode(video=0)
        self._next_frame = None
        self._last_pts_s = -1e9

    def _seek_to(self, target_s: float) -> None:
        assert self._container is not None and self._stream is not None
        pts_int = max(0, int(target_s / self._tb))
        self._container.seek(pts_int, stream=self._stream, backward=True, any_frame=False)
        self._iter = self._container.decode(video=0)
        self._next_frame = None
        self._last_pts_s = -1e9

    def read_episode_frames(
        self,
        mp4_path: Path,
        from_ts_s: float,
        length: int,
        fps: float,
        to_ts_s: Optional[float] = None,
    ) -> np.ndarray:
        """Read exact `length` RGB uint8 frames in `[from_ts_s, to_ts_s)` without stealing next episode frames."""
        if self._path != mp4_path or self._container is None:
            self._open(mp4_path)
            if from_ts_s > 2.0:
                self._seek_to(max(0.0, from_ts_s - 0.5))
        else:
            # If we passed from_ts_s or are far behind (> 15 seconds), seek cleanly
            tol = 0.5 / max(fps, 1.0)
            if self._last_pts_s > from_ts_s + tol or (from_ts_s - self._last_pts_s) > 15.0:
                self._seek_to(max(0.0, from_ts_s - 0.5))

        eps = 0.45 / max(fps, 1.0)
        has_upper = to_ts_s is not None and to_ts_s > from_ts_s
        collected: List[np.ndarray] = []
        hit_upper = False

        # Consume buffered lookahead frame if it belongs to this episode
        if self._next_frame is not None:
            pts_s, rgb = self._next_frame
            if has_upper and pts_s >= to_ts_s - eps:  # type: ignore[operator]
                hit_upper = True
            elif pts_s >= from_ts_s - eps:
                collected.append(rgb)
                self._last_pts_s = pts_s
                self._next_frame = None
            else:
                self._next_frame = None

        frame_idx_fallback = 0
        while not hit_upper and len(collected) < length:
            try:
                vf = next(self._iter)
            except StopIteration:
                break
            if vf.pts is not None:
                pts_s = float(vf.pts) * self._tb
            else:
                pts_s = float(frame_idx_fallback) / max(fps, 1.0)
            frame_idx_fallback += 1
            if pts_s < from_ts_s - eps:
                self._last_pts_s = pts_s
                continue
            rgb = vf.to_ndarray(format="rgb24")
            if has_upper and pts_s >= to_ts_s - eps:  # type: ignore[operator]
                self._next_frame = (pts_s, rgb)
                break
            self._last_pts_s = pts_s
            collected.append(rgb)

        if not collected:
            raise RuntimeError(
                f"Decoded 0 frames from {mp4_path} at from_ts_s={from_ts_s} (want {length})"
            )

        # Pad by repeating last frame if short by 1-2 frames due to container tail rounding / dropped frames
        while len(collected) < length:
            collected.append(collected[-1].copy())

        arr = np.stack(collected[:length], axis=0)
        collected.clear()
        return arr


def _qa_wpack_worker_batch(
    task: Dict[str, Any],
) -> List[Tuple[EpisodeQAReport, Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]]]:
    """Run per-episode QA Checks 1..5 in parallel across a slice of episode IDs inside a `.wpack`."""
    pack_path = Path(task["pack_path"])
    ep_ids: List[str] = list(task["ep_ids"])
    qa_cfg = QAConfig(**task["qa_cfg_dict"])
    label_prefix = str(pack_path)
    results: List[
        Tuple[EpisodeQAReport, Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]]
    ] = []

    with WPackReader(pack_path, use_mmap=True) as reader:
        for ep_id in ep_ids:
            display_path = f"{label_prefix}::{ep_id}"
            expected_id: Optional[str] = None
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
                        "nan_inf": CheckResult(
                            status="PASS", metrics={"nan_count": 0, "inf_count": 0}
                        ),
                        "frozen_frames": CheckResult(
                            status="PASS", metrics={"max_frozen_run": 0, "frozen_frac": 0.0}
                        ),
                        "velocity_spikes": CheckResult(
                            status="PASS",
                            metrics={"max_z": 0.0, "spike_count": 0, "spike_frac": 0.0},
                        ),
                        "timestamps": CheckResult(
                            status="PASS",
                            metrics={"neg_dt": 0, "zero_dt": 0, "gaps": 0, "jitter_cv": 0.0},
                        ),
                    },
                )
                rep.recompute_status()
                results.append((rep, None))
                continue

            rep, emb = _inspect_raw_wshard_bytes(
                display_path=display_path,
                fallback_stem=ep_id,
                raw_bytes=raw_bytes,
                config=qa_cfg,
                expected_identity=expected_id,
            )
            results.append((rep, emb))

    return results


def _run_qa_and_write_outputs(
    pack_path: Path,
    out_dir: Path,
    *,
    video_stride: int = 2,
    qa_config: Optional[QAConfig] = None,
    workers: int = 1,
) -> Dict[str, Any]:
    """Run canonical 6-check `wshard qa` (parallelized across processes when `workers > 1`)."""
    qa_cfg = qa_config if qa_config is not None else QAConfig(video_stride=int(video_stride))
    qa_cfg.validate()
    t0 = time.perf_counter()

    with WPackReader(pack_path, use_mmap=True) as reader:
        ep_ids = sorted(reader.episode_ids())

    n_workers = max(1, min(int(workers), len(ep_ids)))
    if n_workers <= 1 or len(ep_ids) <= 2:
        report = run_qa(pack_path, config=qa_cfg)
    else:
        batch_size = max(1, min(32, math.ceil(len(ep_ids) / max(1, n_workers * 2))))
        cfg_dict = qa_cfg.to_dict()
        tasks = [
            {
                "pack_path": str(pack_path),
                "ep_ids": ep_ids[i : i + batch_size],
                "qa_cfg_dict": cfg_dict,
            }
            for i in range(0, len(ep_ids), batch_size)
        ]
        pairs: List[
            Tuple[EpisodeQAReport, Optional[Tuple[Tuple[Tuple[str, int], ...], int, np.ndarray]]]
        ] = []
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futs = [pool.submit(_qa_wpack_worker_batch, t) for t in tasks]
            for fut in as_completed(futs):
                pairs.extend(fut.result())

        # Deterministic sort matching `run_qa` (`sorted(reader.episode_ids())` -> sorted by path)
        pairs.sort(key=lambda item: item[0].path)
        ep_reports = [p[0] for p in pairs]
        embeddings = [p[1] for p in pairs]

        # Check 6: Corpus-wide exact identity + near-duplicate detection
        duplicates = _run_duplicates_check(ep_reports, embeddings, qa_cfg)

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
        report = QAReport(
            schema=QA_REPORT_SCHEMA,
            summary=summary,
            thresholds=qa_cfg.to_dict(),
            episodes=ep_reports,
            duplicates=duplicates,
            elapsed_sec=elapsed,
        )

    qa_json_path = out_dir / "qa.json"
    quarantine_json_path = out_dir / "quarantine.json"
    qa_md_path = out_dir / "qa.md"
    qa_json_path.write_text(format_qa_json(report, indent=2), encoding="utf-8")
    quarantine_json_path.write_text(format_quarantine_json(report, indent=2), encoding="utf-8")
    qa_md_path.write_text(format_qa_markdown(report), encoding="utf-8")
    return {
        "qa_json_path": str(qa_json_path),
        "quarantine_json_path": str(quarantine_json_path),
        "qa_md_path": str(qa_md_path),
        "qa_summary": dict(report.summary),
    }


# ---------------------------------------------------------------------------
# 1. DROID 1.0.1 Ingestion (Example 1: AC-JEPA)
# ---------------------------------------------------------------------------


def _droid_worker_batch(task: Dict[str, Any]) -> Dict[str, Any]:
    raw_dir = Path(task["raw_dir"])
    shards_dir = Path(task["shards_dir"])
    cams: Tuple[str, ...] = tuple(task["cams"])
    fps: float = float(task["fps"])
    gop_size: int = int(task["gop_size"])
    crf: int = int(task["crf"])
    preset: str = str(task["preset"])
    ep_rows: List[Dict[str, Any]] = task["episodes"]

    # Cache loaded data parquet tables keyed by (chunk_idx, file_idx)
    pq_cache: Dict[Tuple[int, int], Any] = {}
    vid_readers: Dict[str, _SequentialChunkVideoReader] = {
        c: _SequentialChunkVideoReader() for c in cams
    }

    written: List[str] = []
    errors: List[Dict[str, Any]] = []
    frames_total = 0

    try:
        for row in ep_rows:
            ep_idx = int(row["episode_index"])
            length = int(row["length"])
            ep_id = f"droid_ep_{ep_idx:06d}"
            out_path = shards_dir / f"{ep_id}.wshard"

            if out_path.is_file() and out_path.stat().st_size > 64:
                written.append(str(out_path))
                frames_total += length
                continue

            try:
                d_key = (int(row["data_chunk"]), int(row["data_file"]))
                if d_key not in pq_cache:
                    pq_cache.clear()
                    pq_path = (
                        raw_dir
                        / "data"
                        / f"chunk-{d_key[0]:03d}"
                        / f"file-{d_key[1]:03d}.parquet"
                    )
                    pq_cache[d_key] = pq.read_table(str(pq_path))
                tbl = pq_cache[d_key]

                # Filter rows belonging to this episode_index
                ep_col = tbl["episode_index"].to_numpy(zero_copy_only=False)
                idx_positions = np.flatnonzero(ep_col == ep_idx)
                if len(idx_positions) == 0:
                    raise RuntimeError(f"episode_index={ep_idx} not found in {d_key}")
                sub = tbl.take(idx_positions)
                T = int(sub.num_rows)
                if T < 2:
                    raise RuntimeError(f"episode {ep_id} too short (T={T})")

                # Timestamps (nominal 15 Hz or parquet timestamp)
                nominal_ns = np.round(np.arange(T, dtype=np.float64) * (1e9 / fps)).astype(np.int64)
                raw_ts = (
                    _extract_1d_col(sub, "timestamp", np.float64, T, default=np.nan)
                    if "timestamp" in sub.column_names
                    else None
                )
                ep_ts_ns, _ = _sanitize_monotonic_ns(raw_ts, T, nominal_ns)

                ep = Episode(
                    id=ep_id,
                    env_id="droid_franka_v1.0.1",
                    length=T,
                    timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=fps),
                    timestamps_ns=ep_ts_ns,
                )

                # Decode & encode requested cameras
                for cam in cams:
                    v_chunk = int(row["videos"][cam]["chunk_index"])
                    v_file = int(row["videos"][cam]["file_index"])
                    v_from = float(row["videos"][cam]["from_timestamp"])
                    v_to = (
                        float(row["videos"][cam]["to_timestamp"])
                        if "to_timestamp" in row["videos"][cam]
                        else None
                    )
                    mp4_path = (
                        raw_dir
                        / "videos"
                        / f"observation.images.{cam}"
                        / f"chunk-{v_chunk:03d}"
                        / f"file-{v_file:03d}.mp4"
                    )
                    frames_u8 = vid_readers[cam].read_episode_frames(
                        mp4_path, v_from, T, fps, to_ts_s=v_to
                    )
                    ch_vid = encode_video_channel(
                        cam,
                        frames_u8,
                        codec="h264",
                        fps=fps,
                        gop_size=gop_size,
                        crf=crf,
                        pix_fmt="yuv420p",
                        timestamps_ns=ep_ts_ns,
                        codec_options={"preset": preset, "threads": "2"},
                    )
                    ep.observations[cam] = ch_vid

                # Proprioception channels
                joint_pos = _extract_2d_col(sub, "observation.state", 8, T)
                if "observation.state.cartesian" in sub.column_names:
                    cart_pos = _extract_2d_col(sub, "observation.state.cartesian", 7, T)
                else:
                    c6 = _extract_2d_col(sub, "observation.state.cartesian_position", 6, T)
                    g1 = _extract_2d_col(sub, "observation.state.gripper_position", 1, T)
                    cart_pos = np.concatenate([c6, g1], axis=1).astype(np.float32)

                ext1 = _extract_2d_col(sub, "camera_extrinsics.exterior_1_left", 6, T)
                ext2 = _extract_2d_col(sub, "camera_extrinsics.exterior_2_left", 6, T)
                extw = _extract_2d_col(sub, "camera_extrinsics.wrist_left", 6, T)
                extrinsics = np.concatenate([ext1, ext2, extw], axis=1).astype(np.float32)
                cart_pos, extrinsics = _sanitize_droid_kinematics(cart_pos, extrinsics)

                ep.observations["joint_pos"] = Channel(
                    name="joint_pos",
                    dtype=DType.FLOAT32,
                    shape=[8],
                    data=joint_pos,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                )
                ep.observations["cart_pos"] = Channel(
                    name="cart_pos",
                    dtype=DType.FLOAT32,
                    shape=[7],
                    data=cart_pos,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                )
                ep.observations["extrinsics"] = Channel(
                    name="extrinsics",
                    dtype=DType.FLOAT32,
                    shape=[18],
                    data=extrinsics,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                )

                # Action channel
                action_ctrl = _extract_2d_col(sub, "action", 8, T)
                ep.actions["ctrl"] = Channel(
                    name="ctrl",
                    dtype=DType.FLOAT32,
                    shape=[8],
                    data=action_ctrl,
                    sampling_rate_hz=fps,
                )

                # Reward & Done
                rew = _extract_1d_col(sub, "reward", np.float32, T, default=0.0)
                term = _extract_1d_col(sub, "is_terminal", np.bool_, T, default=False)
                trunc = _extract_1d_col(sub, "is_last", np.bool_, T, default=False)
                ep.rewards = Channel(name="reward", dtype=DType.FLOAT32, shape=[], data=rew)
                ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=term)
                ep.truncations = Channel(name="trunc", dtype=DType.BOOL, shape=[], data=trunc)

                # Provenance metadata
                task_str = ""
                if row.get("tasks"):
                    t_val = row["tasks"]
                    task_str = str(t_val[0] if isinstance(t_val, list) else t_val)
                elif "language_instruction" in sub.column_names:
                    v0 = sub["language_instruction"][0].as_py()
                    task_str = str(v0[0] if isinstance(v0, list) and v0 else (v0 or ""))

                success_str = "unknown"
                if "is_episode_successful" in sub.column_names:
                    sv = sub["is_episode_successful"][0].as_py()
                    if isinstance(sv, list) and sv:
                        sv = sv[0]
                    success_str = "true" if bool(sv) else "false"

                task_cat = ""
                if "task_category" in sub.column_names:
                    cv = sub["task_category"][0].as_py()
                    task_cat = str(cv[0] if isinstance(cv, list) and cv else (cv or ""))

                building = ""
                if "building" in sub.column_names:
                    bv = sub["building"][0].as_py()
                    building = str(bv[0] if isinstance(bv, list) and bv else (bv or ""))

                ep.provenance = Provenance(
                    run_id=f"ingest-{DROID_REPO_ID}",
                    epoch=0,
                    first_seq=0,
                    last_seq=T - 1,
                    source={
                        "dataset": DROID_REPO_ID,
                        "hf_sha": DROID_HF_SHA,
                        "episode_index": str(ep_idx),
                        "task": task_str[:512],
                        "is_episode_successful": success_str,
                        "task_category": task_cat[:128],
                        "building": building[:128],
                    },
                )

                save_wshard(ep, out_path, compression=CompressionType.ZSTD)
                written.append(str(out_path))
                frames_total += T
            except Exception as exc:
                errors.append({"episode_index": ep_idx, "error": str(exc)})
    finally:
        for r in vid_readers.values():
            r.close()

    return {"written": written, "errors": errors, "frames": frames_total}


def ingest_droid_slice(
    raw_dir: Path,
    out_dir: Path,
    *,
    max_episodes: int = 3000,
    cams: Tuple[str, ...] = ("exterior_1_left", "wrist_left"),
    gop_size: int = 30,
    crf: int = 23,
    preset: str = "veryfast",
    workers: int = 16,
    download: bool = True,
    qa_video_stride: int = 2,
) -> Dict[str, Any]:
    """Convert `lerobot/droid_1.0.1` slice -> sealed v0.2 `.wshard`s -> `droid.wpack` + `wshard qa`."""
    t0 = time.monotonic()
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: ensure metadata exists
    meta_info_path = raw_dir / "meta" / "info.json"
    ep_meta_path = raw_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    if download and (not meta_info_path.is_file() or not ep_meta_path.is_file()):
        _snapshot_download(
            DROID_REPO_ID,
            DROID_HF_SHA,
            raw_dir,
            ["meta/info.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet"],
        )

    info = json.loads(meta_info_path.read_text(encoding="utf-8"))
    fps = float(info.get("fps", 15.0))
    ep_tbl = pq.read_table(str(ep_meta_path))
    n_avail = min(int(max_episodes), int(ep_tbl.num_rows))

    # Build episode descriptors and collect exact needed chunk files
    needed_patterns: set[str] = set()
    episodes_meta: List[Dict[str, Any]] = []
    for i in range(n_avail):
        ep_idx = int(ep_tbl["episode_index"][i].as_py())
        length = int(ep_tbl["length"][i].as_py())
        d_chunk = int(ep_tbl["data/chunk_index"][i].as_py())
        d_file = int(ep_tbl["data/file_index"][i].as_py())
        tasks_val = ep_tbl["tasks"][i].as_py() if "tasks" in ep_tbl.column_names else []
        needed_patterns.add(f"data/chunk-{d_chunk:03d}/file-{d_file:03d}.parquet")

        vids: Dict[str, Dict[str, Any]] = {}
        for cam in cams:
            pfx = f"videos/observation.images.{cam}"
            vc = int(ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(ep_tbl[f"{pfx}/file_index"][i].as_py())
            vfrom = float(ep_tbl[f"{pfx}/from_timestamp"][i].as_py())
            vto = float(ep_tbl[f"{pfx}/to_timestamp"][i].as_py())
            vids[cam] = {
                "chunk_index": vc,
                "file_index": vf,
                "from_timestamp": vfrom,
                "to_timestamp": vto,
            }
            needed_patterns.add(f"{pfx}/chunk-{vc:03d}/file-{vf:03d}.mp4")

        episodes_meta.append(
            {
                "episode_index": ep_idx,
                "length": length,
                "tasks": tasks_val,
                "data_chunk": d_chunk,
                "data_file": d_file,
                "videos": vids,
            }
        )

    # Stage 2: download missing data/video slice files pinned to exact commit SHA
    if download:
        missing = [p for p in sorted(needed_patterns) if not (raw_dir / p).is_file()]
        if missing:
            _snapshot_download(DROID_REPO_ID, DROID_HF_SHA, raw_dir, missing)

    # Partition episodes into contiguous sorted batches (preserves sequential MP4 decode!)
    n_workers = max(1, min(int(workers), len(episodes_meta)))
    batch_size = max(1, min(40, math.ceil(len(episodes_meta) / max(1, n_workers * 2))))
    batches = [
        {
            "raw_dir": str(raw_dir),
            "shards_dir": str(shards_dir),
            "cams": list(cams),
            "fps": fps,
            "gop_size": gop_size,
            "crf": crf,
            "preset": preset,
            "episodes": episodes_meta[i : i + batch_size],
        }
        for i in range(0, len(episodes_meta), batch_size)
    ]

    all_written: List[str] = []
    all_errors: List[Dict[str, Any]] = []
    total_frames = 0
    if n_workers == 1 or len(batches) == 1:
        for b in batches:
            res = _droid_worker_batch(b)
            all_written.extend(res["written"])
            all_errors.extend(res["errors"])
            total_frames += int(res["frames"])
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futs = [pool.submit(_droid_worker_batch, b) for b in batches]
            for fut in as_completed(futs):
                res = fut.result()
                all_written.extend(res["written"])
                all_errors.extend(res["errors"])
                total_frames += int(res["frames"])

    all_written = sorted(set(all_written))
    if not all_written:
        raise RuntimeError(f"DROID ingestion produced 0 shards; errors={all_errors[:5]}")

    pack_path = out_dir / "droid.wpack"
    pack_wshards(
        [Path(p) for p in all_written],
        pack_path,
        verify=False,
        compress_index=CompressionType.ZSTD,
    )
    with WPackReader(pack_path, use_mmap=True) as reader:
        verify_errs = reader.verify()
        if verify_errs:
            raise RuntimeError(f"droid.wpack verify() failed: {verify_errs[:5]}")
        pack_identity = reader.pack_identity
        num_eps = len(reader)

    droid_qa_cfg = QAConfig(
        video_stride=int(qa_video_stride),
        spike_sigma=40.0,
        fail_spike_sigma=100.0,
    )
    qa_info = _run_qa_and_write_outputs(
        pack_path, out_dir, qa_config=droid_qa_cfg, workers=n_workers
    )
    wall_sec = time.monotonic() - t0
    raw_bytes = _dir_bytes(raw_dir)
    wpack_bytes = pack_path.stat().st_size

    receipt = {
        "dataset": DROID_REPO_ID,
        "hf_sha": DROID_HF_SHA,
        "pack_path": str(pack_path),
        "pack_identity": pack_identity,
        "num_episodes": int(num_eps),
        "total_frames": int(total_frames),
        "cams": list(cams),
        "raw_bytes": int(raw_bytes),
        "wpack_bytes": int(wpack_bytes),
        "compression_ratio": round(raw_bytes / max(1, wpack_bytes), 4),
        "wall_sec": round(wall_sec, 3),
        "skipped_errors_count": len(all_errors),
        "skipped_errors_sample": all_errors[:10],
        **qa_info,
    }
    (out_dir / "ingest_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# 2. XVLA-Soft-Fold Ingestion (Example 2: Flow-Matching Policy + Real 4-Arm Timestamps)
# ---------------------------------------------------------------------------


def _xvla_worker_batch(task: Dict[str, Any]) -> Dict[str, Any]:
    raw_dir = Path(task["raw_dir"])
    shards_dir = Path(task["shards_dir"])
    cams: Tuple[str, ...] = tuple(task["cams"])
    fps: float = float(task["fps"])
    gop_size: int = int(task["gop_size"])
    crf: int = int(task["crf"])
    preset: str = str(task["preset"])
    resize_hw: Optional[Tuple[int, int]] = (
        tuple(task["resize_hw"]) if task.get("resize_hw") is not None else None
    )
    ep_rows: List[Dict[str, Any]] = task["episodes"]

    pq_cache: Dict[Tuple[int, int], Any] = {}
    vid_readers: Dict[str, _SequentialChunkVideoReader] = {
        c: _SequentialChunkVideoReader() for c in cams
    }

    written: List[str] = []
    errors: List[Dict[str, Any]] = []
    frames_total = 0
    ts_telemetry = {
        "episodes_with_raw_hw_timestamps": 0,
        "fallback_streams": 0,
        "sanitized_non_monotonic_steps": 0,
        "max_inter_arm_skew_ms": 0.0,
    }

    try:
        for row in ep_rows:
            ep_idx = int(row["episode_index"])
            length = int(row["length"])
            ep_id = f"xvla_soft_fold_ep_{ep_idx:06d}"
            out_path = shards_dir / f"{ep_id}.wshard"

            if out_path.is_file() and out_path.stat().st_size > 64:
                written.append(str(out_path))
                frames_total += length
                continue

            try:
                d_key = (int(row["data_chunk"]), int(row["data_file"]))
                if d_key not in pq_cache:
                    pq_cache.clear()
                    pq_path = (
                        raw_dir
                        / "data"
                        / f"chunk-{d_key[0]:03d}"
                        / f"file-{d_key[1]:03d}.parquet"
                    )
                    pq_cache[d_key] = pq.read_table(str(pq_path))
                tbl = pq_cache[d_key]

                ep_col = tbl["episode_index"].to_numpy(zero_copy_only=False)
                idx_positions = np.flatnonzero(ep_col == ep_idx)
                if len(idx_positions) == 0:
                    raise RuntimeError(f"episode_index={ep_idx} not found in {d_key}")
                sub = tbl.take(idx_positions)
                T = int(sub.num_rows)
                if T < 2:
                    raise RuntimeError(f"episode {ep_id} too short (T={T})")

                nominal_ns = np.round(np.arange(T, dtype=np.float64) * (1e9 / fps)).astype(np.int64)
                # Prefer real hardware global clock (`time_stamp`) so camera & per-arm timestamps share clock domain
                raw_global_s = (
                    _extract_1d_col(sub, "time_stamp", np.float64, T, default=np.nan)
                    if "time_stamp" in sub.column_names
                    else (
                        _extract_1d_col(sub, "timestamp", np.float64, T, default=np.nan)
                        if "timestamp" in sub.column_names
                        else None
                    )
                )
                ep_ts_ns, g_stats = _sanitize_monotonic_ns(raw_global_s, T, nominal_ns)

                # Extract full 96D state (exact verified schema from meta/info.json):
                # [0:14] eef_euler, [14:30] eef_quat, [30:50] eef6d,
                # [50] eef_left_time, [51] eef_right_time,
                # [52:66] qpos, [66:80] qvel, [80:94] effort,
                # [94] qpos_left_time, [95] qpos_right_time
                state_raw = _extract_2d_col(sub, "observation.state", 96, T)
                eef6d = state_raw[:, 30:50].copy()
                qpos = state_raw[:, 52:66].copy()
                qvel = state_raw[:, 66:80].copy()
                effort = state_raw[:, 80:94].copy()

                # 4 real per-arm hardware timestamp timelines -> monotonic int64 ns
                ts_eef_left, st_el = _sanitize_monotonic_ns(state_raw[:, 50], T, ep_ts_ns)
                ts_eef_right, st_er = _sanitize_monotonic_ns(state_raw[:, 51], T, ep_ts_ns)
                ts_qpos_left, st_ql = _sanitize_monotonic_ns(state_raw[:, 94], T, ep_ts_ns)
                ts_qpos_right, st_qr = _sanitize_monotonic_ns(state_raw[:, 95], T, ep_ts_ns)

                # Pure 92D kinematic state: unwrap Euler angles, align quaternion hemisphere,
                # and exclude the 4 raw elapsed-time clock scalars [50, 51, 94, 95]
                state_kin = _sanitize_xvla_state_92d(state_raw)

                stream_stats = [st_el, st_er, st_ql, st_qr]
                if all(not s["used_fallback"] for s in stream_stats):
                    ts_telemetry["episodes_with_raw_hw_timestamps"] += 1
                    skew_ms = float(
                        max(
                            np.max(np.abs(ts_eef_left - ts_eef_right)),
                            np.max(np.abs(ts_qpos_left - ts_qpos_right)),
                        )
                    ) / 1e6
                    ts_telemetry["max_inter_arm_skew_ms"] = max(
                        ts_telemetry["max_inter_arm_skew_ms"], skew_ms
                    )
                for s in stream_stats:
                    if s["used_fallback"]:
                        ts_telemetry["fallback_streams"] += 1
                    ts_telemetry["sanitized_non_monotonic_steps"] += int(s["non_monotonic_count"])

                ep = Episode(
                    id=ep_id,
                    env_id="xvla_soft_fold_bimanual_franka",
                    length=T,
                    timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=fps),
                    timestamps_ns=ep_ts_ns,
                )

                # Video channels (3 cams)
                for cam in cams:
                    v_chunk = int(row["videos"][cam]["chunk_index"])
                    v_file = int(row["videos"][cam]["file_index"])
                    v_from = float(row["videos"][cam]["from_timestamp"])
                    v_to = (
                        float(row["videos"][cam]["to_timestamp"])
                        if "to_timestamp" in row["videos"][cam]
                        else None
                    )
                    mp4_path = (
                        raw_dir
                        / "videos"
                        / f"observation.images.{cam}"
                        / f"chunk-{v_chunk:03d}"
                        / f"file-{v_file:03d}.mp4"
                    )
                    frames_u8 = vid_readers[cam].read_episode_frames(
                        mp4_path, v_from, T, fps, to_ts_s=v_to
                    )
                    if resize_hw is not None:
                        frames_u8 = _resize_rgb_frames(frames_u8, resize_hw, center_crop=False)
                    ch_vid = encode_video_channel(
                        cam,
                        frames_u8,
                        codec="h264",
                        fps=fps,
                        gop_size=gop_size,
                        crf=crf,
                        pix_fmt="yuv420p",
                        timestamps_ns=ep_ts_ns,
                        codec_options={"preset": preset, "threads": "2"},
                    )
                    ep.observations[cam] = ch_vid

                # Semantic proprioception channels
                ep.observations["qpos"] = Channel(
                    name="qpos",
                    dtype=DType.FLOAT32,
                    shape=[14],
                    data=qpos,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ts_qpos_left,
                )
                ep.observations["qvel"] = Channel(
                    name="qvel",
                    dtype=DType.FLOAT32,
                    shape=[14],
                    data=qvel,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ep_ts_ns,
                )
                ep.observations["effort"] = Channel(
                    name="effort",
                    dtype=DType.FLOAT32,
                    shape=[14],
                    data=effort,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ep_ts_ns,
                )
                ep.observations["eef6d"] = Channel(
                    name="eef6d",
                    dtype=DType.FLOAT32,
                    shape=[20],
                    data=eef6d,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ts_eef_left,
                )
                ep.observations["state_full"] = Channel(
                    name="state_full",
                    dtype=DType.FLOAT32,
                    shape=[92],
                    data=state_kin,
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ep_ts_ns,
                )

                # Dedicated per-arm channels emitting exact W-SHARD v0.2 blocks:
                # time/signal/eef_left, time/signal/eef_right, time/signal/qpos_left, time/signal/qpos_right
                ep.observations["eef_left"] = Channel(
                    name="eef_left",
                    dtype=DType.FLOAT32,
                    shape=[10],
                    data=eef6d[:, :10].copy(),
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ts_eef_left,
                )
                ep.observations["eef_right"] = Channel(
                    name="eef_right",
                    dtype=DType.FLOAT32,
                    shape=[10],
                    data=eef6d[:, 10:20].copy(),
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ts_eef_right,
                )
                ep.observations["qpos_left"] = Channel(
                    name="qpos_left",
                    dtype=DType.FLOAT32,
                    shape=[7],
                    data=qpos[:, :7].copy(),
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ts_qpos_left,
                )
                ep.observations["qpos_right"] = Channel(
                    name="qpos_right",
                    dtype=DType.FLOAT32,
                    shape=[7],
                    data=qpos[:, 7:14].copy(),
                    modality=Modality.PROPRIOCEPTION,
                    sampling_rate_hz=fps,
                    timestamps_ns=ts_qpos_right,
                )

                # 14D bimanual action
                action_ctrl = _extract_2d_col(sub, "action", 14, T)
                ep.actions["ctrl"] = Channel(
                    name="ctrl",
                    dtype=DType.FLOAT32,
                    shape=[14],
                    data=action_ctrl,
                    sampling_rate_hz=fps,
                    timestamps_ns=ep_ts_ns,
                )

                ep.provenance = Provenance(
                    run_id=f"ingest-{XVLA_REPO_ID}",
                    epoch=0,
                    first_seq=0,
                    last_seq=T - 1,
                    source={
                        "dataset": XVLA_REPO_ID,
                        "hf_sha": XVLA_HF_SHA,
                        "episode_index": str(ep_idx),
                        "global_ts_fallback": str(g_stats["used_fallback"]).lower(),
                        "hw_ts_non_monotonic": str(
                            sum(s["non_monotonic_count"] for s in stream_stats)
                        ),
                    },
                )

                save_wshard(ep, out_path, compression=CompressionType.ZSTD)
                written.append(str(out_path))
                frames_total += T
            except Exception as exc:
                errors.append({"episode_index": ep_idx, "error": str(exc)})
    finally:
        for r in vid_readers.values():
            r.close()

    return {
        "written": written,
        "errors": errors,
        "frames": frames_total,
        "ts_telemetry": ts_telemetry,
    }


def ingest_xvla_soft_fold_slice(
    raw_dir: Path,
    out_dir: Path,
    *,
    max_episodes: int = 500,
    cams: Tuple[str, ...] = ("cam_high", "cam_left_wrist", "cam_right_wrist"),
    gop_size: int = 10,
    crf: int = 23,
    preset: str = "veryfast",
    workers: int = 16,
    resize_hw: Optional[Tuple[int, int]] = None,
    download: bool = True,
    qa_video_stride: int = 10,
) -> Dict[str, Any]:
    """Convert `lerobot/xvla-soft-fold` slice -> sealed v0.2 `.wshard`s -> `xvla_soft_fold.wpack` + QA."""
    t0 = time.monotonic()
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    meta_info_path = raw_dir / "meta" / "info.json"
    ep_meta_path = raw_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    if download and (not meta_info_path.is_file() or not ep_meta_path.is_file()):
        _snapshot_download(
            XVLA_REPO_ID,
            XVLA_HF_SHA,
            raw_dir,
            ["meta/info.json", "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet"],
        )

    info = json.loads(meta_info_path.read_text(encoding="utf-8"))
    fps = float(info.get("fps", 20.0))
    ep_tbl = pq.read_table(str(ep_meta_path))
    n_avail = min(int(max_episodes), int(ep_tbl.num_rows))

    needed_patterns: set[str] = set()
    episodes_meta: List[Dict[str, Any]] = []
    for i in range(n_avail):
        ep_idx = int(ep_tbl["episode_index"][i].as_py())
        length = int(ep_tbl["length"][i].as_py())
        d_chunk = int(ep_tbl["data/chunk_index"][i].as_py())
        d_file = int(ep_tbl["data/file_index"][i].as_py())
        needed_patterns.add(f"data/chunk-{d_chunk:03d}/file-{d_file:03d}.parquet")

        vids: Dict[str, Dict[str, Any]] = {}
        for cam in cams:
            pfx = f"videos/observation.images.{cam}"
            vc = int(ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(ep_tbl[f"{pfx}/file_index"][i].as_py())
            vfrom = float(ep_tbl[f"{pfx}/from_timestamp"][i].as_py())
            vto = float(ep_tbl[f"{pfx}/to_timestamp"][i].as_py())
            vids[cam] = {
                "chunk_index": vc,
                "file_index": vf,
                "from_timestamp": vfrom,
                "to_timestamp": vto,
            }
            needed_patterns.add(f"{pfx}/chunk-{vc:03d}/file-{vf:03d}.mp4")

        episodes_meta.append(
            {
                "episode_index": ep_idx,
                "length": length,
                "data_chunk": d_chunk,
                "data_file": d_file,
                "videos": vids,
            }
        )

    if download:
        missing = [p for p in sorted(needed_patterns) if not (raw_dir / p).is_file()]
        if missing:
            _snapshot_download(XVLA_REPO_ID, XVLA_HF_SHA, raw_dir, missing)

    n_workers = max(1, min(int(workers), len(episodes_meta)))
    batch_size = max(1, min(16, math.ceil(len(episodes_meta) / max(1, n_workers * 2))))
    batches = [
        {
            "raw_dir": str(raw_dir),
            "shards_dir": str(shards_dir),
            "cams": list(cams),
            "fps": fps,
            "gop_size": gop_size,
            "crf": crf,
            "preset": preset,
            "resize_hw": list(resize_hw) if resize_hw is not None else None,
            "episodes": episodes_meta[i : i + batch_size],
        }
        for i in range(0, len(episodes_meta), batch_size)
    ]

    all_written: List[str] = []
    all_errors: List[Dict[str, Any]] = []
    total_frames = 0
    agg_ts = {
        "episodes_with_raw_hw_timestamps": 0,
        "fallback_streams": 0,
        "sanitized_non_monotonic_steps": 0,
        "max_inter_arm_skew_ms": 0.0,
    }

    def _merge(res: Dict[str, Any]) -> None:
        nonlocal total_frames
        all_written.extend(res["written"])
        all_errors.extend(res["errors"])
        total_frames += int(res["frames"])
        t_rec = res["ts_telemetry"]
        agg_ts["episodes_with_raw_hw_timestamps"] += int(t_rec["episodes_with_raw_hw_timestamps"])
        agg_ts["fallback_streams"] += int(t_rec["fallback_streams"])
        agg_ts["sanitized_non_monotonic_steps"] += int(t_rec["sanitized_non_monotonic_steps"])
        agg_ts["max_inter_arm_skew_ms"] = max(
            agg_ts["max_inter_arm_skew_ms"], float(t_rec["max_inter_arm_skew_ms"])
        )

    if n_workers == 1 or len(batches) == 1:
        for b in batches:
            _merge(_xvla_worker_batch(b))
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futs = [pool.submit(_xvla_worker_batch, b) for b in batches]
            for fut in as_completed(futs):
                _merge(fut.result())

    all_written = sorted(set(all_written))
    if not all_written:
        raise RuntimeError(f"XVLA ingestion produced 0 shards; errors={all_errors[:5]}")

    pack_path = out_dir / "xvla_soft_fold.wpack"
    pack_wshards(
        [Path(p) for p in all_written],
        pack_path,
        verify=False,
        compress_index=CompressionType.ZSTD,
    )
    with WPackReader(pack_path, use_mmap=True) as reader:
        verify_errs = reader.verify()
        if verify_errs:
            raise RuntimeError(f"xvla_soft_fold.wpack verify() failed: {verify_errs[:5]}")
        pack_identity = reader.pack_identity
        num_eps = len(reader)

    xvla_qa_cfg = QAConfig(
        video_stride=int(qa_video_stride),
        spike_sigma=40.0,
        fail_spike_sigma=100.0,
    )
    qa_info = _run_qa_and_write_outputs(
        pack_path, out_dir, qa_config=xvla_qa_cfg, workers=n_workers
    )
    wall_sec = time.monotonic() - t0
    raw_bytes = _dir_bytes(raw_dir)
    wpack_bytes = pack_path.stat().st_size

    receipt = {
        "dataset": XVLA_REPO_ID,
        "hf_sha": XVLA_HF_SHA,
        "pack_path": str(pack_path),
        "pack_identity": pack_identity,
        "num_episodes": int(num_eps),
        "total_frames": int(total_frames),
        "cams": list(cams),
        "resize_hw": list(resize_hw) if resize_hw is not None else None,
        "raw_bytes": int(raw_bytes),
        "wpack_bytes": int(wpack_bytes),
        "compression_ratio": round(raw_bytes / max(1, wpack_bytes), 4),
        "wall_sec": round(wall_sec, 3),
        "hw_timestamp_telemetry": agg_ts,
        "skipped_errors_count": len(all_errors),
        "skipped_errors_sample": all_errors[:10],
        **qa_info,
    }
    (out_dir / "ingest_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# 3. Shofo TikTok General Small Ingestion (Example 3: VQ-LAM Wild Video)
# ---------------------------------------------------------------------------


def _tiktok_worker_batch(task: Dict[str, Any]) -> Dict[str, Any]:
    shards_dir = Path(task["shards_dir"])
    target_hw: Tuple[int, int] = (int(task["target_hw"][0]), int(task["target_hw"][1]))
    target_fps: float = float(task["target_fps"])
    max_frames: int = int(task["max_frames"])
    gop_size: int = int(task["gop_size"])
    crf: int = int(task["crf"])
    preset: str = str(task["preset"])
    items: List[Dict[str, Any]] = task["items"]

    written: List[str] = []
    skipped_corrupt: List[Dict[str, Any]] = []
    frames_total = 0

    for item in items:
        mp4_path = Path(item["mp4_path"])
        vid_id = str(item["video_id"])
        ep_id = f"tiktok_{vid_id}"
        out_path = shards_dir / f"{ep_id}.wshard"

        if out_path.is_file() and out_path.stat().st_size > 64:
            written.append(str(out_path))
            try:
                frames_total += int(load_wshard(out_path, lanes=["time"]).length)
            except Exception:
                pass
            continue

        container = None
        try:
            container = av.open(str(mp4_path))
            if not container.streams.video:
                raise RuntimeError("No video stream")
            stream = container.streams.video[0]
            stream.thread_type = "FRAME"
            stream.thread_count = 2
            tb = float(stream.time_base) if stream.time_base else (1.0 / 15360.0)
            avg_rate = float(stream.average_rate) if stream.average_rate else 30.0
            if not math.isfinite(avg_rate) or avg_rate <= 0:
                avg_rate = 30.0

            dt_target = 1.0 / max(target_fps, 0.5)
            next_sample_t = 0.0
            frames: List[np.ndarray] = []
            pts_ns_list: List[int] = []
            raw_idx = 0
            for vf in container.decode(video=0):
                pts_s = (
                    float(vf.pts) * tb
                    if vf.pts is not None
                    else float(raw_idx) / avg_rate
                )
                raw_idx += 1
                if pts_s + 1e-6 < next_sample_t:
                    continue
                rgb = vf.to_ndarray(format="rgb24")
                frames.append(rgb)
                pts_ns_list.append(int(round(max(0.0, pts_s) * 1e9)))
                next_sample_t = pts_s + dt_target - 1e-4
                if len(frames) >= max_frames:
                    break

            if len(frames) < 4:
                raise RuntimeError(f"Too few decoded frames ({len(frames)} < 4)")

            arr = np.stack(frames, axis=0)
            frames.clear()
            arr = _resize_rgb_frames(arr, target_hw, center_crop=True)
            T = int(arr.shape[0])

            nominal_ns = np.round(np.arange(T, dtype=np.float64) * (1e9 / target_fps)).astype(np.int64)
            ts_ns = np.asarray(pts_ns_list, dtype=np.int64)
            if len(ts_ns) != T or (T > 1 and np.any(np.diff(ts_ns) < 0)):
                ts_ns = np.maximum.accumulate(ts_ns) if len(ts_ns) == T else nominal_ns
            # Ensure non-zero monotonic span
            if T > 1 and ts_ns[-1] <= ts_ns[0]:
                ts_ns = nominal_ns

            ep = Episode(
                id=ep_id,
                env_id="shofo_tiktok_general_small",
                length=T,
                timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=target_fps),
                timestamps_ns=ts_ns,
            )

            ch_vid = encode_video_channel(
                "video",
                arr,
                codec="h264",
                fps=target_fps,
                gop_size=gop_size,
                crf=crf,
                pix_fmt="yuv420p",
                timestamps_ns=ts_ns,
                codec_options={"preset": preset, "threads": "2"},
            )
            ep.observations["video"] = ch_vid

            transcript = str(item.get("transcript") or "").strip()
            description = str(item.get("description") or "").strip()
            transcript_sha = (
                hashlib.sha256(transcript.encode("utf-8")).hexdigest() if transcript else ""
            )

            if transcript or description:
                cap_text = (transcript or description)[:256]
                dur_ns = max(int(ts_ns[-1]) + int(round(1e9 / target_fps)), int(ts_ns[0]) + 1)
                ep.events["captions"] = EventTrack(
                    name="captions",
                    segments=[
                        EventSegment(
                            start_ns=int(ts_ns[0]),
                            end_ns=dur_ns,
                            label=cap_text,
                            meta={
                                "has_transcript": bool(transcript),
                                "has_description": bool(description),
                                "transcript_sha256": transcript_sha,
                                "cowrie_authority": "0x84",
                            },
                        )
                    ],
                )

            ep.provenance = Provenance(
                run_id=f"ingest-{TIKTOK_REPO_ID}",
                epoch=0,
                first_seq=0,
                last_seq=T - 1,
                source={
                    "dataset": TIKTOK_REPO_ID,
                    "hf_sha": TIKTOK_HF_SHA,
                    "video_id": vid_id,
                    "is_ai_generated": "true" if bool(item.get("is_ai_generated")) else "false",
                    "is_ad": "true" if bool(item.get("is_ad")) else "false",
                    "orig_fps": str(item.get("orig_fps", avg_rate)),
                    "orig_resolution": str(item.get("orig_resolution", "")),
                    "desc_language": str(item.get("desc_language", "")),
                    "transcript_sha256": transcript_sha,
                    "cowrie_authority": "0x84",
                },
            )

            save_wshard(ep, out_path, compression=CompressionType.ZSTD)
            written.append(str(out_path))
            frames_total += T
        except Exception as exc:
            skipped_corrupt.append({"video_id": vid_id, "file": str(mp4_path), "error": str(exc)})
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass

    return {
        "written": written,
        "skipped_corrupt": skipped_corrupt,
        "frames": frames_total,
    }


def _parse_desc_language(lang_val: Any) -> str:
    if lang_val is None:
        return ""
    if isinstance(lang_val, dict):
        return str(lang_val.get("desc_language") or "")
    s = str(lang_val).strip()
    if s.startswith("{"):
        try:
            d = json.loads(s)
            if isinstance(d, dict):
                return str(d.get("desc_language") or "")
        except Exception:
            pass
    return s[:32]


def ingest_tiktok_videos(
    raw_dir: Path,
    out_dir: Path,
    *,
    max_videos: int = 2000,
    target_hw: Tuple[int, int] = (224, 224),
    target_fps: float = 10.0,
    max_frames: int = 150,
    gop_size: int = 30,
    crf: int = 23,
    preset: str = "veryfast",
    workers: int = 16,
    download: bool = True,
    qa_video_stride: int = 2,
) -> Dict[str, Any]:
    """Convert `Shofo/shofo-tiktok-general-small` MP4s -> sealed v0.2 `.wshard`s -> `tiktok.wpack` + QA."""
    t0 = time.monotonic()
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    meta_pq = raw_dir / "metadata.parquet"
    existing_mp4s = sorted((raw_dir / "videos").rglob("*.mp4")) if (raw_dir / "videos").exists() else []
    if download and (not meta_pq.is_file() or len(existing_mp4s) < min(max_videos, 100)):
        _snapshot_download(
            TIKTOK_REPO_ID,
            TIKTOK_HF_SHA,
            raw_dir,
            [
                "metadata.parquet",
                "videos/00/*.mp4",
                "videos/01/*.mp4",
                "videos/02/*.mp4",
                "videos/03/*.mp4",
                "videos/04/*.mp4",
            ],
        )
        existing_mp4s = sorted((raw_dir / "videos").rglob("*.mp4")) if (raw_dir / "videos").exists() else []

    # Build fast lookup from video_id / filename -> metadata dict
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    if meta_pq.is_file():
        want_cols = [
            "video_id",
            "file_name",
            "transcript",
            "description",
            "language",
            "fps",
            "resolution",
            "is_ai_generated",
            "is_ad",
        ]
        avail_schema = pq.read_schema(str(meta_pq))
        read_cols = [c for c in want_cols if c in avail_schema.names]
        tbl = pq.read_table(str(meta_pq), columns=read_cols)
        n_rows = tbl.num_rows
        py_cols = {c: tbl[c].to_pylist() for c in read_cols}
        for i in range(n_rows):
            vid_raw = py_cols.get("video_id", [None] * n_rows)[i]
            vid_str = str(vid_raw) if vid_raw is not None else ""
            fn_raw = py_cols.get("file_name", [None] * n_rows)[i]
            rec = {
                "video_id": vid_str,
                "transcript": py_cols.get("transcript", [None] * n_rows)[i] or "",
                "description": py_cols.get("description", [None] * n_rows)[i] or "",
                "desc_language": _parse_desc_language(
                    py_cols.get("language", [None] * n_rows)[i]
                ),
                "orig_fps": py_cols.get("fps", [30.0] * n_rows)[i] or 30.0,
                "orig_resolution": py_cols.get("resolution", [""] * n_rows)[i] or "",
                "is_ai_generated": bool(
                    py_cols.get("is_ai_generated", [False] * n_rows)[i]
                ),
                "is_ad": bool(py_cols.get("is_ad", [False] * n_rows)[i]),
            }
            if vid_str:
                meta_by_id[vid_str] = rec
            if fn_raw:
                stem = Path(str(fn_raw)).stem
                if stem and stem not in meta_by_id:
                    meta_by_id[stem] = rec

    selected_mp4s = existing_mp4s[: int(max_videos)]
    items: List[Dict[str, Any]] = []
    for mp4 in selected_mp4s:
        stem = mp4.stem
        m = meta_by_id.get(stem, {})
        items.append(
            {
                "mp4_path": str(mp4),
                "video_id": str(m.get("video_id") or stem),
                "transcript": m.get("transcript", ""),
                "description": m.get("description", ""),
                "desc_language": m.get("desc_language", ""),
                "orig_fps": m.get("orig_fps", 30.0),
                "orig_resolution": m.get("orig_resolution", ""),
                "is_ai_generated": bool(m.get("is_ai_generated", False)),
                "is_ad": bool(m.get("is_ad", False)),
            }
        )

    if not items:
        raise RuntimeError(f"No MP4 files found under {raw_dir / 'videos'}")

    n_workers = max(1, min(int(workers), len(items)))
    batch_size = max(1, min(32, math.ceil(len(items) / max(1, n_workers * 2))))
    batches = [
        {
            "shards_dir": str(shards_dir),
            "target_hw": list(target_hw),
            "target_fps": target_fps,
            "max_frames": max_frames,
            "gop_size": gop_size,
            "crf": crf,
            "preset": preset,
            "items": items[i : i + batch_size],
        }
        for i in range(0, len(items), batch_size)
    ]

    all_written: List[str] = []
    all_corrupt: List[Dict[str, Any]] = []
    total_frames = 0
    if n_workers == 1 or len(batches) == 1:
        for b in batches:
            res = _tiktok_worker_batch(b)
            all_written.extend(res["written"])
            all_corrupt.extend(res["skipped_corrupt"])
            total_frames += int(res["frames"])
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futs = [pool.submit(_tiktok_worker_batch, b) for b in batches]
            for fut in as_completed(futs):
                res = fut.result()
                all_written.extend(res["written"])
                all_corrupt.extend(res["skipped_corrupt"])
                total_frames += int(res["frames"])

    all_written = sorted(set(all_written))
    if not all_written:
        raise RuntimeError(f"TikTok ingestion produced 0 shards; corrupt={all_corrupt[:5]}")

    pack_path = out_dir / "tiktok.wpack"
    pack_wshards(
        [Path(p) for p in all_written],
        pack_path,
        verify=False,
        compress_index=CompressionType.ZSTD,
    )
    with WPackReader(pack_path, use_mmap=True) as reader:
        verify_errs = reader.verify()
        if verify_errs:
            raise RuntimeError(f"tiktok.wpack verify() failed: {verify_errs[:5]}")
        pack_identity = reader.pack_identity
        num_eps = len(reader)

    qa_info = _run_qa_and_write_outputs(
        pack_path,
        out_dir,
        qa_config=QAConfig(video_stride=int(qa_video_stride)),
        workers=n_workers,
    )
    wall_sec = time.monotonic() - t0
    raw_bytes = _dir_bytes(raw_dir)
    wpack_bytes = pack_path.stat().st_size

    receipt = {
        "dataset": TIKTOK_REPO_ID,
        "hf_sha": TIKTOK_HF_SHA,
        "pack_path": str(pack_path),
        "pack_identity": pack_identity,
        "num_episodes": int(num_eps),
        "total_frames": int(total_frames),
        "target_hw": list(target_hw),
        "target_fps": float(target_fps),
        "max_frames": int(max_frames),
        "raw_bytes": int(raw_bytes),
        "wpack_bytes": int(wpack_bytes),
        "compression_ratio": round(raw_bytes / max(1, wpack_bytes), 4),
        "wall_sec": round(wall_sec, 3),
        "skipped_corrupt_count": len(all_corrupt),
        "skipped_corrupt_sample": all_corrupt[:10],
        **qa_info,
    }
    (out_dir / "ingest_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    return receipt


def _main() -> None:
    p = argparse.ArgumentParser(description="LeRobot v3.0 & TikTok -> W-SHARD v0.2 .wpack ingestor")
    p.add_argument("--dataset", choices=["droid", "xvla", "tiktok"], required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--gop-size", type=int, default=None)
    p.add_argument("--crf", type=int, default=23)
    p.add_argument("--preset", type=str, default="veryfast")
    p.add_argument("--resize-hw", type=str, default=None, help="Optional HxW e.g. 240x320 for xvla")
    p.add_argument("--no-download", action="store_true")
    args = p.parse_args()

    if args.dataset == "droid":
        rec = ingest_droid_slice(
            args.raw_dir,
            args.out_dir,
            max_episodes=args.max_episodes or 3000,
            gop_size=args.gop_size if args.gop_size is not None else 30,
            crf=args.crf,
            preset=args.preset,
            workers=args.workers,
            download=not args.no_download,
        )
    elif args.dataset == "xvla":
        rhw = None
        if args.resize_hw:
            h, w = args.resize_hw.lower().split("x")
            rhw = (int(h), int(w))
        rec = ingest_xvla_soft_fold_slice(
            args.raw_dir,
            args.out_dir,
            max_episodes=args.max_episodes or 500,
            gop_size=args.gop_size if args.gop_size is not None else 10,
            crf=args.crf,
            preset=args.preset,
            workers=args.workers,
            resize_hw=rhw,
            download=not args.no_download,
        )
    else:
        rec = ingest_tiktok_videos(
            args.raw_dir,
            args.out_dir,
            max_videos=args.max_episodes or 2000,
            gop_size=args.gop_size if args.gop_size is not None else 30,
            crf=args.crf,
            preset=args.preset,
            workers=args.workers,
            download=not args.no_download,
        )
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    _main()
