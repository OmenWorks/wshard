#!/usr/bin/env python3
"""Conventional-Format Matched Retraining Baselines (Apples-to-Apples vs W-SHARD v0.2 + Cowrie v1.3.1).

Retrains ALL 3 exact cloud-training models directly from conventional formats — using the
EXACT SAME model classes, deterministic episode splits, normalization, hyperparameters, seeds,
and evaluation metrics imported directly from:
  - `01_ac_jepa/train_ac_jepa.py`       (ACJEPAPredictor + DINOv2-ViT-S/14)
  - `02_flow_policy/train_flow_policy.py` (FlowActionChunkPolicy: ResNet-18 + AdaLN-Zero DiT)
  - `03_vq_lam/train_vq_lam.py`         (VQLatentActionWorldModel: EMA VQ-VAE IDM + FDM)
  - `common/lerobot_v3_ingest.py`       (deterministic_episode_split + Parquet/PyAV helpers)

NO `.wshard`, NO `.wpack`, NO Cowrie `CWSP`/`CWRF`/`0x84` are used for storage, loading,
caching, or lineage. All conventional loaders use clean, idiomatic `pyarrow.parquet` + `av`
(`stream.thread_type="FRAME"`, `stream.thread_count=2`, per-PID LRU container handle caching,
proper keyframe seek `any_frame=False`, zero artificial slowdowns).

Subcommands:
  python3 conventional_baselines.py --task ac_jepa     [--smoke] --raw-dir ... --out-dir ... --device cuda --bf16
  python3 conventional_baselines.py --task flow_policy [--smoke] --raw-dir ... --out-dir ... --device cuda --bf16
  python3 conventional_baselines.py --task vq_lam      [--smoke] --raw-dir ... [--droid-raw-dir ...] --out-dir ... --device cuda --bf16
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue as _q
import random
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Ensure `examples/cloud_training` is importable regardless of cwd
_CLOUD_DIR = Path(__file__).resolve().parent
if str(_CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(_CLOUD_DIR))

from common.lerobot_v3_ingest import (
    _SequentialChunkVideoReader,
    _extract_1d_col,
    _extract_2d_col,
    _parse_desc_language,
    _resize_rgb_frames,
    _sanitize_droid_kinematics,
    _sanitize_monotonic_ns,
    _sanitize_xvla_state_92d,
    deterministic_episode_split,
)
from common.wshard_cowrie_bridge import (
    get_instrument_metadata,
    json_sanitize,
    paired_bootstrap_ci,
)


# ---------------------------------------------------------------------------
# Lazy Module Loader for Sibling Training Scripts (Exact Class/Helper Reuse)
# ---------------------------------------------------------------------------


def _load_sibling_module(mod_name: str, rel_path: str) -> Any:
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    full_path = _CLOUD_DIR / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(full_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load sibling module {mod_name} from {full_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _peak_gpu_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
    return 0.0


def _reset_gpu_peak_mem(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _load_quarantine_ids(qpath: Optional[Path]) -> set[str]:
    q_ids: set[str] = set()
    if qpath is None or not Path(qpath).is_file():
        return q_ids
    qdoc = json.loads(Path(qpath).read_text(encoding="utf-8"))
    for ent in qdoc.get("entries", qdoc.get("quarantined", qdoc.get("episodes", []))):
        if isinstance(ent, dict) and ent.get("episode_id"):
            q_ids.add(str(ent["episode_id"]))
        elif isinstance(ent, str) and ent:
            q_ids.add(ent)
    return q_ids


def _resolve_quarantine_path(
    explicit_path: Optional[Path],
    raw_dir: Optional[Path],
    dataset_subdir: str,
    smoke: bool,
) -> Optional[Path]:
    """Resolve quarantine.json explicitly or auto-discover ../wpacks/<dataset>/quarantine.json."""
    if explicit_path is not None:
        return Path(explicit_path)
    if smoke or raw_dir is None:
        return None
    rd = Path(raw_dir).resolve()
    candidates = [
        rd.parent.parent / "wpacks" / dataset_subdir / "quarantine.json",
        rd.parent / "wpacks" / dataset_subdir / "quarantine.json",
        rd / "quarantine.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _np_2d_to_pa_fixed_size_list(arr: np.ndarray, pa_type: pa.DataType) -> pa.FixedSizeListArray:
    """Convert 2D NumPy array directly to typed PyArrow FixedSizeListArray (avoids float64 .tolist() bloat)."""
    if pa_type == pa.float16():
        np_dtype = np.float16
    elif pa_type == pa.float32():
        np_dtype = np.float32
    else:
        raise ValueError(f"Unsupported pa_type for FixedSizeListArray: {pa_type}")
    a = np.ascontiguousarray(arr, dtype=np_dtype)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array for FixedSizeListArray, got shape {a.shape}")
    return pa.FixedSizeListArray.from_arrays(pa.array(a.reshape(-1), type=pa_type), int(a.shape[1]))


def _put_with_stop(q: "_q.Queue[Any]", item: Any, stop_event: threading.Event) -> bool:
    """Bounded queue put that exits immediately if consumer sets stop_event on error."""
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.25)
            return True
        except _q.Full:
            continue
    return False


def _signal_queue_done(q: "_q.Queue[Any]", stop_event: threading.Event) -> None:
    """Deliver None sentinel without deadlocking even if consumer already aborted."""
    while not stop_event.is_set():
        try:
            q.put(None, timeout=0.25)
            return
        except _q.Full:
            continue
    try:
        q.put_nowait(None)
    except _q.Full:
        pass


def _drain_queue_and_join(
    q: "_q.Queue[Any]",
    stop_event: threading.Event,
    prod_thread: threading.Thread,
) -> None:
    """Signal stop_event, drain queued items so blocked producers unblock, and join cleanly."""
    stop_event.set()
    while True:
        try:
            q.get_nowait()
        except _q.Empty:
            break
    prod_thread.join(timeout=15.0)


class SharedTensorACJEPAWindowDataset(Dataset):
    """Spawn-safe AC-JEPA window dataset backed by 3 contiguous shared-memory float32 tensors.

    Avoids per-window float16->float32 conversion and normalization overhead while using only
    3 shared-memory segments total (zero FD exhaustion across num_workers=4 spawn workers).
    Mathematically bit-identical to `VerifiedCWSPWindowDataset`.
    """

    def __init__(
        self,
        episodes: Dict[str, Dict[str, Any]],
        episode_ids: Sequence[str],
        *,
        ctx_len: int = 4,
        horizon: int = 8,
        stride: int = 1,
        z_mean: np.ndarray,
        z_std: np.ndarray,
        s_mean: np.ndarray,
        s_std: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
        share_memory: bool = True,
    ) -> None:
        self.ctx_len = int(ctx_len)
        self.horizon = int(horizon)
        zm = z_mean.astype(np.float32)
        zs = z_std.astype(np.float32)
        sm = s_mean.astype(np.float32)
        ss = s_std.astype(np.float32)
        am = a_mean.astype(np.float32)
        a_s = a_std.astype(np.float32)

        z_parts: List[np.ndarray] = []
        s_parts: List[np.ndarray] = []
        a_parts: List[np.ndarray] = []
        self.windows: List[Tuple[str, int]] = []
        win_bases: List[int] = []
        win_ts: List[int] = []
        offset = 0
        st = max(1, int(stride))

        for eid in episode_ids:
            ep = episodes[eid]
            T = int(ep["z"].shape[0])
            if T < self.ctx_len + self.horizon:
                continue
            z_norm = (ep["z"].astype(np.float32) - zm) / zs
            s_norm = (ep["s"].astype(np.float32) - sm) / ss
            a_norm = (ep["a"].astype(np.float32) - am) / a_s
            z_parts.append(np.ascontiguousarray(z_norm, dtype=np.float32))
            s_parts.append(np.ascontiguousarray(s_norm, dtype=np.float32))
            a_parts.append(np.ascontiguousarray(a_norm, dtype=np.float32))
            for t in range(self.ctx_len - 1, T - self.horizon, st):
                self.windows.append((eid, t))
                win_bases.append(offset)
                win_ts.append(t)
            offset += T

        if not z_parts:
            raise RuntimeError("SharedTensorACJEPAWindowDataset built 0 valid training windows")

        self.z_all = torch.from_numpy(np.ascontiguousarray(np.concatenate(z_parts, axis=0), dtype=np.float32))
        self.s_all = torch.from_numpy(np.ascontiguousarray(np.concatenate(s_parts, axis=0), dtype=np.float32))
        self.a_all = torch.from_numpy(np.ascontiguousarray(np.concatenate(a_parts, axis=0), dtype=np.float32))
        self.win_bases = np.asarray(win_bases, dtype=np.int64)
        self.win_ts = np.asarray(win_ts, dtype=np.int64)
        if share_memory:
            self.z_all.share_memory_()
            self.s_all.share_memory_()
            self.a_all.share_memory_()

    def __len__(self) -> int:
        return int(self.win_ts.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        base = int(self.win_bases[idx])
        t = int(self.win_ts[idx])
        c0 = t - self.ctx_len + 1
        c1 = t + 1
        f0 = t + 1
        f1 = t + 1 + self.horizon

        # Strictly past transition actions [a_{tau-1} for tau in c0..c1-1] with left-pad at local t=0
        a_ctx_local = [base + max(0, tau - 1) for tau in range(c0, c1)]
        return {
            "z_ctx": self.z_all[base + c0 : base + c1].clone(),
            "z_fut": self.z_all[base + f0 : base + f1].clone(),
            "s_ctx": self.s_all[base + c0 : base + c1].clone(),
            "s_fut": self.s_all[base + f0 : base + f1].clone(),
            "a_ctx": self.a_all[a_ctx_local].clone(),
            "a_fut": self.a_all[base + t : base + t + self.horizon].clone(),
        }


# ---------------------------------------------------------------------------
# Shared PyAV MP4 Utilities (Encoding for Fixtures/Derived Copies + Random Seek)
# ---------------------------------------------------------------------------


def _write_mp4_from_frames(
    frames_thwc: np.ndarray,
    out_path: Path,
    *,
    fps: float,
    gop_size: int = 30,
    crf: int = 23,
    preset: str = "veryfast",
) -> int:
    """Write uint8[T, H, W, 3] RGB frames into a standard H.264 MP4 container via PyAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(frames_thwc, dtype=np.uint8)
    T, H, W, _ = arr.shape
    fps_int = max(1, int(round(fps)))

    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps_int)
        stream.width = int(W)
        stream.height = int(H)
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "preset": str(preset),
            "crf": str(int(crf)),
            "g": str(int(gop_size)),
            "threads": "2",
        }
        for i in range(T):
            vf = av.VideoFrame.from_ndarray(arr[i], format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    return int(out_path.stat().st_size)


class ForkSafePyAVRandomSeeker:
    """Idiomatic, fork-safe per-PID PyAV random-frame seeker over LeRobot v3.0 MP4 chunks.

    Engineering fairness guarantees:
      - Maintains a per-PID LRU cache of open `av.Container` handles (avoids moov re-parse).
      - Uses `stream.thread_type = "FRAME"` and `stream.thread_count = 2`.
      - Uses proper backward keyframe seek (`any_frame=False`).
      - Converts ONLY the matched target frame to RGB24 (skips RGB conversion on intermediate GOP frames).
    """

    def __init__(self, max_open_handles: int = 64) -> None:
        self.max_open_handles = max(1, int(max_open_handles))
        self._pid: int = -1
        self._handles: OrderedDict[str, Tuple[Any, Any, float]] = OrderedDict()

    def __getstate__(self) -> Dict[str, Any]:
        return {"max_open_handles": self.max_open_handles}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.max_open_handles = int(state["max_open_handles"])
        self._pid = -1
        self._handles = OrderedDict()

    def _ensure_pid(self) -> None:
        cur_pid = os.getpid()
        if self._pid != cur_pid:
            # Never inherit open PyAV file descriptors across fork()
            self._handles = OrderedDict()
            self._pid = cur_pid

    def _get_handle(self, mp4_path: Path) -> Tuple[Any, Any, float]:
        self._ensure_pid()
        key = str(mp4_path)
        if key in self._handles:
            self._handles.move_to_end(key)
            return self._handles[key]
        while len(self._handles) >= self.max_open_handles:
            _, (old_c, _, _) = self._handles.popitem(last=False)
            try:
                old_c.close()
            except Exception:
                pass
        container = av.open(key)
        stream = container.streams.video[0]
        stream.thread_type = "FRAME"
        stream.thread_count = 2
        tb = float(stream.time_base) if stream.time_base else (1.0 / 15360.0)
        entry = (container, stream, tb)
        self._handles[key] = entry
        return entry

    def close(self) -> None:
        for _, (c, _, _) in list(self._handles.items()):
            try:
                c.close()
            except Exception:
                pass
        self._handles.clear()

    def read_frame_at_timestamp(
        self,
        mp4_path: Path,
        target_ts_s: float,
        fps: float,
    ) -> Tuple[np.ndarray, int]:
        """Seek to keyframe <= target_ts_s and decode forward to first frame with pts >= target_ts_s.

        Returns `(rgb_hwc_uint8, frames_decoded_in_seek)`.
        """
        container, stream, tb = self._get_handle(mp4_path)
        tol = 0.45 / max(float(fps), 1.0)
        pts_int = max(0, int(round(target_ts_s / tb)))
        container.seek(pts_int, stream=stream, backward=True, any_frame=False)

        decoded = 0
        last_vf = None
        for vf in container.decode(video=0):
            decoded += 1
            last_vf = vf
            if vf.pts is not None:
                pts_s = float(vf.pts) * tb
                if pts_s >= target_ts_s - tol:
                    return vf.to_ndarray(format="rgb24"), decoded
            else:
                return vf.to_ndarray(format="rgb24"), decoded

        if last_vf is not None:
            return last_vf.to_ndarray(format="rgb24"), decoded

        # Rare edge case: target_ts_s past last keyframe/duration; step back 1.0s and grab tail frame
        back_pts = max(0, int(round(max(0.0, target_ts_s - 1.0) / tb)))
        container.seek(back_pts, stream=stream, backward=True, any_frame=False)
        for vf in container.decode(video=0):
            decoded += 1
            last_vf = vf
        if last_vf is None:
            raise RuntimeError(f"PyAV decoded 0 frames from {mp4_path} at ts={target_ts_s:.4f}s")
        return last_vf.to_ndarray(format="rgb24"), decoded


def _probe_npy_silent_tamper(npy_path: Path, orig_arr: np.ndarray) -> Dict[str, Any]:
    """Negative tamper/drift probe for conventional unverified `.npy` cache.

    Flips 1 byte inside the `.npy` payload region and calls `np.load(...)`.
    Unlike Cowrie `CWSP` (which fails closed with `ERR_HASH_MISMATCH`), `.npy` silently
    loads corrupted numeric garbage with zero error.
    """
    raw = bytearray(npy_path.read_bytes())
    # NumPy `.npy` v1/v2 header is <= 128 bytes (padded to 64B alignment)
    flip_pos = min(len(raw) - 1, max(128, len(raw) // 2))
    raw[flip_pos] ^= 0x55

    with tempfile.NamedTemporaryFile(
        dir=str(npy_path.parent), prefix=".npy_tamper_", suffix=".npy", delete=False
    ) as tf:
        tf.write(raw)
        tmp_p = Path(tf.name)

    silent_corruption_accepted = False
    payload_mutated = False
    error_msg = ""
    non_finite_introduced = False
    max_abs_drift: Optional[float] = None
    try:
        loaded = np.load(str(tmp_p))
        silent_corruption_accepted = True
        payload_mutated = bool(not np.array_equal(orig_arr, loaded))
        a = orig_arr.astype(np.float64)
        b = loaded.astype(np.float64)
        if not np.all(np.isfinite(b)):
            non_finite_introduced = True
            fin_mask = np.isfinite(a) & np.isfinite(b)
            max_abs_drift = float(np.max(np.abs(a[fin_mask] - b[fin_mask]))) if np.any(fin_mask) else None
        else:
            max_abs_drift = float(np.max(np.abs(a - b)))
    except Exception as exc:
        silent_corruption_accepted = False
        error_msg = str(exc)
    finally:
        tmp_p.unlink(missing_ok=True)

    return {
        "tested_file": str(npy_path),
        "flipped_byte_offset": int(flip_pos),
        "silent_corruption_accepted": bool(silent_corruption_accepted),
        "payload_mutated": bool(payload_mutated),
        "non_finite_introduced": bool(non_finite_introduced),
        "max_abs_drift": max_abs_drift,
        "error_if_rejected": error_msg,
        "hash_verified_on_read": False,
        "model_sha_bound": False,
        "episode_identity_bound": False,
        "wrong_model_swap_rejected": False,
    }


def _read_lerobot_episodes_meta(raw_dir: Path) -> Tuple[float, pa.Table, List[Path]]:
    """Read LeRobot v3.0 `meta/info.json` and `meta/episodes/**/*.parquet`."""
    meta_info_path = raw_dir / "meta" / "info.json"
    if not meta_info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot v3.0 meta/info.json at {meta_info_path}")
    info = json.loads(meta_info_path.read_text(encoding="utf-8"))
    fps = float(info.get("fps", 15.0))

    ep_meta_files = sorted((raw_dir / "meta" / "episodes").rglob("*.parquet"))
    if not ep_meta_files:
        raise FileNotFoundError(f"No meta/episodes/**/*.parquet found under {raw_dir}")
    tables = [pq.read_table(str(p)) for p in ep_meta_files]
    ep_tbl = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    return fps, ep_tbl, [meta_info_path] + ep_meta_files


# ---------------------------------------------------------------------------
# Synthetic Conventional Fixtures for CPU `--smoke` Mode (<20s total)
# ---------------------------------------------------------------------------


def _build_smoke_raw_droid(raw_dir: Path, *, num_episodes: int = 14, T: int = 36, hw: Tuple[int, int] = (128, 128)) -> Path:
    """Synthesize a realistic LeRobot v3.0 DROID directory (Parquet + multi-episode MP4 chunks)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (raw_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    cams = ("exterior_1_left", "wrist_left")
    for c in cams:
        (raw_dir / "videos" / f"observation.images.{c}" / "chunk-000").mkdir(parents=True, exist_ok=True)

    fps = 15.0
    H, W = hw
    rng = np.random.default_rng(12345)
    (raw_dir / "meta" / "info.json").write_text(json.dumps({"fps": fps, "robot_type": "franka_smoke"}, indent=2))

    data_rows: Dict[str, List[Any]] = {
        "episode_index": [],
        "timestamp": [],
        "observation.state": [],
        "observation.state.cartesian": [],
        "action": [],
    }
    ep_meta_rows: Dict[str, List[Any]] = {
        "episode_index": [],
        "length": [],
        "data/chunk_index": [],
        "data/file_index": [],
        "tasks": [],
    }
    for c in cams:
        ep_meta_rows[f"videos/observation.images.{c}/chunk_index"] = []
        ep_meta_rows[f"videos/observation.images.{c}/file_index"] = []
        ep_meta_rows[f"videos/observation.images.{c}/from_timestamp"] = []
        ep_meta_rows[f"videos/observation.images.{c}/to_timestamp"] = []

    all_frames: Dict[str, List[np.ndarray]] = {c: [] for c in cams}
    yy, xx = np.meshgrid(
        np.linspace(0, 1, H, dtype=np.float32),
        np.linspace(0, 1, W, dtype=np.float32),
        indexing="ij",
    )

    cur_frame_offset = 0
    for ep_i in range(num_episodes):
        pos = rng.uniform(0.25, 0.75, size=(2,)).astype(np.float32)
        vel = rng.uniform(-0.04, 0.04, size=(2,)).astype(np.float32)
        bg_hue = rng.integers(30, 80, size=(3,), dtype=np.int32)
        obj_color = rng.integers(170, 250, size=(3,), dtype=np.int32)
        tex = rng.normal(0.0, 18.0, size=(H, W, 3)).astype(np.float32)
        base_bg = np.clip(
            np.stack(
                [bg_hue[0] + 45.0 * xx, bg_hue[1] + 45.0 * yy, bg_hue[2] + 30.0 * (1.0 - xx)],
                axis=-1,
            )
            + tex,
            0,
            255,
        ).astype(np.uint8)

        frames_ext = np.zeros((T, H, W, 3), dtype=np.uint8)
        frames_wrist = np.zeros((T, H, W, 3), dtype=np.uint8)

        for t in range(T):
            accel = rng.normal(0.0, 0.015, size=(2,)).astype(np.float32) - 0.08 * (pos - 0.5)
            vel = np.clip(0.85 * vel + accel, -0.08, 0.08)
            next_pos = np.clip(pos + vel, 0.12, 0.88)
            gripper = float(0.5 * (1.0 + math.tanh((t - T * 0.5) / 4.0)))
            next_gripper = float(0.5 * (1.0 + math.tanh((t + 1 - T * 0.5) / 4.0)))

            jp = np.zeros((8,), dtype=np.float32)
            jp[:2] = pos
            jp[2:4] = vel * 5.0
            jp[4:7] = np.sin(pos[0] * 3.14 + np.arange(3) * 0.5)
            jp[7] = gripper

            cp = np.zeros((7,), dtype=np.float32)
            cp[:2] = pos
            cp[2] = 0.3 + 0.2 * math.sin(t * 0.15)
            cp[3:6] = vel[0] * 2.0
            cp[6] = gripper

            act = np.zeros((8,), dtype=np.float32)
            act[:2] = next_pos
            act[2:4] = vel * 5.0
            act[4:7] = np.sin(next_pos[0] * 3.14 + np.arange(3) * 0.5)
            act[7] = next_gripper

            img1 = np.clip(
                base_bg.astype(np.int16) + rng.integers(-6, 7, size=(H, W, 3), dtype=np.int16),
                0,
                255,
            ).astype(np.uint8)
            cy, cx = int(round(pos[0] * (H - 28))) + 14, int(round(pos[1] * (W - 28))) + 14
            img1[max(0, cy - 12) : min(H, cy + 12), max(0, cx - 12) : min(W, cx + 12)] = obj_color.astype(np.uint8)
            frames_ext[t] = img1

            img2 = np.roll(base_bg, shift=(int(pos[0] * 32), int(pos[1] * 32)), axis=(0, 1))
            wy, wx = int(round((1.0 - pos[1]) * (H - 24))) + 12, int(round(pos[0] * (W - 24))) + 12
            img2[max(0, wy - 10) : min(H, wy + 10), max(0, wx - 10) : min(W, wx + 10)] = (255 - obj_color).astype(np.uint8)
            frames_wrist[t] = img2

            data_rows["episode_index"].append(ep_i)
            data_rows["timestamp"].append(float(t) / fps)
            data_rows["observation.state"].append(jp.tolist())
            data_rows["observation.state.cartesian"].append(cp.tolist())
            data_rows["action"].append(act.tolist())
            pos = next_pos

        all_frames["exterior_1_left"].append(frames_ext)
        all_frames["wrist_left"].append(frames_wrist)

        from_ts = float(cur_frame_offset) / fps
        to_ts = float(cur_frame_offset + T) / fps
        cur_frame_offset += T

        ep_meta_rows["episode_index"].append(ep_i)
        ep_meta_rows["length"].append(T)
        ep_meta_rows["data/chunk_index"].append(0)
        ep_meta_rows["data/file_index"].append(0)
        ep_meta_rows["tasks"].append(["move block"])
        for c in cams:
            ep_meta_rows[f"videos/observation.images.{c}/chunk_index"].append(0)
            ep_meta_rows[f"videos/observation.images.{c}/file_index"].append(0)
            ep_meta_rows[f"videos/observation.images.{c}/from_timestamp"].append(from_ts)
            ep_meta_rows[f"videos/observation.images.{c}/to_timestamp"].append(to_ts)

    pq.write_table(pa.table(data_rows), str(raw_dir / "data" / "chunk-000" / "file-000.parquet"))
    pq.write_table(pa.table(ep_meta_rows), str(raw_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"))
    for c in cams:
        cat = np.concatenate(all_frames[c], axis=0)
        _write_mp4_from_frames(
            cat,
            raw_dir / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4",
            fps=fps,
            gop_size=30,
            crf=23,
            preset="ultrafast",
        )
    return raw_dir


def _build_smoke_raw_xvla(raw_dir: Path, *, num_episodes: int = 12, T: int = 44) -> Path:
    """Synthesize a realistic LeRobot v3.0 xvla-soft-fold directory (96D state + 4 async clocks + 3 multi-ep MP4s)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (raw_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    cams = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    for c in cams:
        (raw_dir / "videos" / f"observation.images.{c}" / "chunk-000").mkdir(parents=True, exist_ok=True)

    fps = 20.0
    H, W = 64, 64
    rng = np.random.default_rng(1234)
    (raw_dir / "meta" / "info.json").write_text(json.dumps({"fps": fps, "robot_type": "xvla_smoke"}, indent=2))

    data_rows: Dict[str, List[Any]] = {
        "episode_index": [],
        "time_stamp": [],
        "observation.state": [],
        "action": [],
    }
    ep_meta_rows: Dict[str, List[Any]] = {
        "episode_index": [],
        "length": [],
        "data/chunk_index": [],
        "data/file_index": [],
    }
    for c in cams:
        ep_meta_rows[f"videos/observation.images.{c}/chunk_index"] = []
        ep_meta_rows[f"videos/observation.images.{c}/file_index"] = []
        ep_meta_rows[f"videos/observation.images.{c}/from_timestamp"] = []
        ep_meta_rows[f"videos/observation.images.{c}/to_timestamp"] = []

    all_frames: Dict[str, List[np.ndarray]] = {c: [] for c in cams}
    cur_frame_offset = 0

    for ep_i in range(num_episodes):
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        freq = float(rng.uniform(0.8, 1.4))
        mode_sign = 1.0 if (ep_i % 2 == 0) else -1.0
        t_grid = np.linspace(0.0, 1.0, T, dtype=np.float32)

        action = np.zeros((T, 14), dtype=np.float32)
        for d in range(14):
            w_d = freq * (1.0 + 0.15 * (d % 4))
            action[:, d] = (
                0.6 * mode_sign * np.sin(2.0 * np.pi * w_d * t_grid + phase + 0.25 * d)
                + 0.3 * np.cos(np.pi * t_grid + 0.1 * d)
            )
        vel = np.gradient(action, axis=0).astype(np.float32)

        # Populate realistic 96D layout matching real `lerobot/xvla-soft-fold`
        base_s = 100.0 + ep_i * 10.0 + np.arange(T, dtype=np.float64) / fps
        state_96 = np.zeros((T, 96), dtype=np.float32)
        state_96[:, 0:14] = action + rng.normal(0.0, 0.02, size=(T, 14)).astype(np.float32)
        state_96[:, 14:30] = rng.normal(0.0, 0.05, size=(T, 16)).astype(np.float32)
        state_96[:, 30:44] = action + rng.normal(0.0, 0.02, size=(T, 14)).astype(np.float32)  # eef6d[0:14]
        state_96[:, 44:50] = np.tile(np.array([mode_sign, math.sin(phase), math.cos(phase)], dtype=np.float32), (T, 2))
        state_96[:, 52:66] = action + rng.normal(0.0, 0.02, size=(T, 14)).astype(np.float32)  # qpos
        state_96[:, 66:80] = vel  # qvel
        state_96[:, 80:94] = 0.5 * action + 0.2 * vel  # effort

        # 4 async hardware clocks with realistic +/- jitter (some slightly ahead of cam clock -> raw future leak!)
        for idx_c, col_idx in enumerate((50, 51, 94, 95)):
            jit = rng.uniform(-0.008, 0.008, size=T)
            arm_s = np.maximum.accumulate(base_s + jit - idx_c * 0.001)
            state_96[:, col_idx] = arm_s.astype(np.float32)

        for cam_idx, cam_name in enumerate(cams):
            frames = np.zeros((T, H, W, 3), dtype=np.uint8)
            frames[:, :, :, 0] = 40 + 40 * cam_idx
            frames[:, :, :, 1] = 140 if mode_sign > 0 else 50
            frames[:, :, :, 2] = 50 if mode_sign > 0 else 150
            for t in range(T):
                cx = int(np.clip(32 + 18 * action[t, cam_idx % 14], 8, W - 9))
                cy = int(np.clip(32 + 18 * action[t, (cam_idx + 7) % 14], 8, H - 9))
                frames[t, cy - 6 : cy + 6, cx - 6 : cx + 6, :] = np.array([230, 210, 40], dtype=np.uint8)
            all_frames[cam_name].append(frames)

        for t in range(T):
            data_rows["episode_index"].append(ep_i)
            data_rows["time_stamp"].append(float(base_s[t]))
            data_rows["observation.state"].append(state_96[t].tolist())
            data_rows["action"].append(action[t].tolist())

        from_ts = float(cur_frame_offset) / fps
        to_ts = float(cur_frame_offset + T) / fps
        cur_frame_offset += T

        ep_meta_rows["episode_index"].append(ep_i)
        ep_meta_rows["length"].append(T)
        ep_meta_rows["data/chunk_index"].append(0)
        ep_meta_rows["data/file_index"].append(0)
        for c in cams:
            ep_meta_rows[f"videos/observation.images.{c}/chunk_index"].append(0)
            ep_meta_rows[f"videos/observation.images.{c}/file_index"].append(0)
            ep_meta_rows[f"videos/observation.images.{c}/from_timestamp"].append(from_ts)
            ep_meta_rows[f"videos/observation.images.{c}/to_timestamp"].append(to_ts)

    pq.write_table(pa.table(data_rows), str(raw_dir / "data" / "chunk-000" / "file-000.parquet"))
    pq.write_table(pa.table(ep_meta_rows), str(raw_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"))
    for c in cams:
        cat = np.concatenate(all_frames[c], axis=0)
        _write_mp4_from_frames(
            cat,
            raw_dir / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4",
            fps=fps,
            gop_size=30,
            crf=23,
            preset="ultrafast",
        )
    return raw_dir


def _build_smoke_raw_tiktok(raw_dir: Path, *, n_tiktok: int = 16, T_tiktok: int = 50) -> Path:
    """Synthesize a loose directory of raw TikTok MP4s + metadata.parquet (+1 corrupt MP4)."""
    vids_dir = raw_dir / "videos" / "00"
    vids_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    H, W = 96, 96
    fps = 10.0
    palettes = [
        np.array([220, 60, 60], dtype=np.uint8),
        np.array([50, 200, 80], dtype=np.uint8),
        np.array([60, 90, 225], dtype=np.uint8),
        np.array([225, 200, 40], dtype=np.uint8),
        np.array([190, 60, 210], dtype=np.uint8),
    ]

    meta_rows: Dict[str, List[Any]] = {
        "video_id": [],
        "file_name": [],
        "transcript": [],
        "description": [],
        "language": [],
        "fps": [],
        "resolution": [],
        "is_ai_generated": [],
        "is_ad": [],
    }

    for i in range(n_tiktok):
        vid_id = f"smoke_{i:04d}"
        is_frozen = i in (0, 1)
        is_ai = i in (2, 3)
        frames = np.zeros((T_tiktok, H, W, 3), dtype=np.uint8)
        if is_frozen:
            frames[:, :, :, :] = np.array([120, 120, 120], dtype=np.uint8)
        else:
            cut1 = int(rng.integers(14, 19))
            cut2 = int(rng.integers(32, 38))
            p_order = rng.permutation(len(palettes))
            for s_idx, (s0, s1) in enumerate([(0, cut1), (cut1, cut2), (cut2, T_tiktok)]):
                bg = palettes[p_order[s_idx]].astype(np.int16)
                shot_tex = rng.integers(-22, 23, size=(H, W, 3), dtype=np.int16)
                vx = float(rng.choice([-3.0, -1.5, 1.5, 3.0]))
                vy = float(rng.choice([-2.5, 0.0, 2.5]))
                for t in range(s0, s1):
                    grain = rng.integers(-10, 11, size=(H, W, 3), dtype=np.int16)
                    frames[t] = np.clip(bg[None, None, :] + shot_tex + grain, 0, 255).astype(np.uint8)
                    cx = int(np.clip(48.0 + vx * (t - s0), 8, W - 9))
                    cy = int(np.clip(48.0 + vy * (t - s0), 8, H - 9))
                    frames[t, cy - 6 : cy + 6, cx - 6 : cx + 6] = 255 - palettes[p_order[s_idx]]
                    frames[t, :6, :, :] = np.uint8((t * 17 + s_idx * 50) % 255)

        mp4_p = vids_dir / f"{vid_id}.mp4"
        _write_mp4_from_frames(frames, mp4_p, fps=fps, gop_size=15, crf=23, preset="ultrafast")

        meta_rows["video_id"].append(vid_id)
        meta_rows["file_name"].append(f"videos/00/{vid_id}.mp4")
        meta_rows["transcript"].append(f"synthetic clip {i}")
        meta_rows["description"].append(f"smoke tiktok {i}")
        meta_rows["language"].append("en")
        meta_rows["fps"].append(fps)
        meta_rows["resolution"].append(f"{W}x{H}")
        meta_rows["is_ai_generated"].append(is_ai)
        meta_rows["is_ad"].append(False)

    # Add 1 intentionally corrupt/truncated MP4 file to test real corrupt_mp4_failures handling
    corrupt_p = vids_dir / "smoke_corrupt_9999.mp4"
    corrupt_p.write_bytes(b"\x00\x00\x00\x18ftypisomcorrupt_truncated_payload")
    meta_rows["video_id"].append("smoke_corrupt_9999")
    meta_rows["file_name"].append("videos/00/smoke_corrupt_9999.mp4")
    meta_rows["transcript"].append("")
    meta_rows["description"].append("corrupt clip")
    meta_rows["language"].append("en")
    meta_rows["fps"].append(fps)
    meta_rows["resolution"].append(f"{W}x{H}")
    meta_rows["is_ai_generated"].append(False)
    meta_rows["is_ad"].append(False)

    pq.write_table(pa.table(meta_rows), str(raw_dir / "metadata.parquet"))
    return raw_dir


# ===========================================================================
# TASK 1: Conventional AC-JEPA (LeRobot v3.0 Parquet + AV1 MP4 + .npy Cache)
# ===========================================================================


def run_conv_ac_jepa(args: argparse.Namespace) -> Dict[str, Any]:
    t_run_start = time.monotonic()
    _seed_everything(args.seed)

    ac_mod = _load_sibling_module("_wshard_train_ac_jepa", "01_ac_jepa/train_ac_jepa.py")
    ACJEPAPredictor = ac_mod.ACJEPAPredictor
    FrozenDINOv2Encoder = ac_mod.FrozenDINOv2Encoder
    TinyFrozenConvEncoder = ac_mod.TinyFrozenConvEncoder
    encode_decoded_frames_to_latents = ac_mod.encode_decoded_frames_to_latents
    vicreg_loss = ac_mod.vicreg_loss
    update_ema = ac_mod.update_ema
    fit_ridge = ac_mod.fit_ridge
    r2_score_np = ac_mod.r2_score_np
    spearman_corr_np = ac_mod.spearman_corr_np
    _slice_past_ctx_actions = ac_mod._slice_past_ctx_actions

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (out_dir / "npy_cache")
    npy_cache_dir.mkdir(parents=True, exist_ok=True)
    cams = tuple(c.strip() for c in args.cams.split(",") if c.strip())

    if args.smoke:
        device = torch.device("cpu")
        use_bf16 = False
        backbone_name = "tiny_conv_smoke"
        d_model = 64
        num_layers = 2
        nhead = 4
        epochs = min(args.epochs if args.epochs is not None else 6, 6)
        batch_size = min(args.batch_size if args.batch_size is not None else 32, 32)
        lr = args.lr if args.lr is not None else 3e-4
        train_stride = 1
        eval_overlay_count = 3
        max_episodes = args.max_episodes or 14
        decode_workers = min(args.decode_workers, 2)
        raw_dir = (
            Path(args.raw_dir).resolve()
            if args.raw_dir is not None and Path(args.raw_dir).exists()
            else _build_smoke_raw_droid(out_dir / "smoke_raw_droid", num_episodes=14, T=36)
        )
    else:
        device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        backbone_name = args.backbone
        d_model = args.d_model
        num_layers = args.num_layers
        nhead = args.nhead
        epochs = args.epochs if args.epochs is not None else 25
        batch_size = args.batch_size if args.batch_size is not None else 256
        lr = args.lr if args.lr is not None else 3e-4
        train_stride = args.train_stride
        eval_overlay_count = args.eval_overlay_count
        max_episodes = args.max_episodes if args.max_episodes is not None else 3000
        decode_workers = args.decode_workers
        if args.raw_dir is None or not Path(args.raw_dir).exists():
            raise FileNotFoundError(f"--raw-dir is required for --task ac_jepa; got {args.raw_dir}")
        raw_dir = Path(args.raw_dir).resolve()

    instrument = get_instrument_metadata()

    # -----------------------------------------------------------------------
    # Stage 0: Startup enumeration of LeRobot v3.0 Parquet + MP4 chunk paths
    # -----------------------------------------------------------------------
    t_enum0 = time.perf_counter()
    fps, ep_tbl, meta_files = _read_lerobot_episodes_meta(raw_dir)
    n_total_rows = int(ep_tbl.num_rows)
    n_avail = n_total_rows if (max_episodes <= 0) else min(int(max_episodes), n_total_rows)
    quarantine_path = _resolve_quarantine_path(args.quarantine_json, raw_dir, "droid", args.smoke)
    quarantined_ids = _load_quarantine_ids(quarantine_path)

    ep_descriptors: List[Dict[str, Any]] = []
    used_parquet_files: set[Path] = set()
    used_video_files: set[Path] = set()
    video_chunk_total_frames: Dict[Path, int] = {}
    parquet_chunk_total_frames: Dict[Path, int] = {}

    # Compute exact full-chunk frame counts across ALL rows in ep_tbl (not just range(n_avail))
    for i in range(n_total_rows):
        length = int(ep_tbl["length"][i].as_py())
        d_chunk = int(ep_tbl["data/chunk_index"][i].as_py())
        d_file = int(ep_tbl["data/file_index"][i].as_py())
        pq_path = raw_dir / "data" / f"chunk-{d_chunk:03d}" / f"file-{d_file:03d}.parquet"
        parquet_chunk_total_frames[pq_path] = parquet_chunk_total_frames.get(pq_path, 0) + length
        for cam in cams:
            pfx = f"videos/observation.images.{cam}"
            vc = int(ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(ep_tbl[f"{pfx}/file_index"][i].as_py())
            mp_path = raw_dir / "videos" / f"observation.images.{cam}" / f"chunk-{vc:03d}" / f"file-{vf:03d}.mp4"
            video_chunk_total_frames[mp_path] = video_chunk_total_frames.get(mp_path, 0) + length

    for i in range(n_avail):
        ep_idx = int(ep_tbl["episode_index"][i].as_py())
        length = int(ep_tbl["length"][i].as_py())
        eid = f"droid_ep_{ep_idx:06d}"
        d_chunk = int(ep_tbl["data/chunk_index"][i].as_py())
        d_file = int(ep_tbl["data/file_index"][i].as_py())
        pq_path = raw_dir / "data" / f"chunk-{d_chunk:03d}" / f"file-{d_file:03d}.parquet"
        if not pq_path.is_file():
            continue

        vids: Dict[str, Dict[str, Any]] = {}
        missing_cam = False
        for cam in cams:
            pfx = f"videos/observation.images.{cam}"
            vc = int(ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(ep_tbl[f"{pfx}/file_index"][i].as_py())
            vfrom = float(ep_tbl[f"{pfx}/from_timestamp"][i].as_py())
            vto = float(ep_tbl[f"{pfx}/to_timestamp"][i].as_py())
            mp4_path = raw_dir / "videos" / f"observation.images.{cam}" / f"chunk-{vc:03d}" / f"file-{vf:03d}.mp4"
            if not mp4_path.is_file():
                missing_cam = True
                break
            vids[cam] = {
                "mp4_path": mp4_path,
                "chunk_index": vc,
                "file_index": vf,
                "from_timestamp": vfrom,
                "to_timestamp": vto,
            }
        if missing_cam:
            continue

        used_parquet_files.add(pq_path)
        for cam in cams:
            mp = vids[cam]["mp4_path"]
            used_video_files.add(mp)

        if eid in quarantined_ids:
            continue
        if length < args.ctx_len + args.horizon + 1:
            continue

        ep_descriptors.append(
            {
                "ep_id": eid,
                "episode_index": ep_idx,
                "length": length,
                "pq_path": pq_path,
                "videos": vids,
            }
        )

    raw_meta_bytes = sum(p.stat().st_size for p in meta_files if p.is_file())
    raw_parquet_bytes = sum(p.stat().st_size for p in used_parquet_files if p.is_file())
    raw_video_bytes = sum(p.stat().st_size for p in used_video_files if p.is_file())
    raw_storage_bytes = raw_meta_bytes + raw_parquet_bytes + raw_video_bytes
    startup_enum_sec = time.perf_counter() - t_enum0

    if len(ep_descriptors) < 2:
        raise RuntimeError(f"Need >= 2 valid DROID episodes in {raw_dir}, found {len(ep_descriptors)}")

    ep_desc_by_id = {d["ep_id"]: d for d in ep_descriptors}
    valid_ep_ids = [d["ep_id"] for d in ep_descriptors]
    train_ids, val_ids = deterministic_episode_split(valid_ep_ids, val_frac=0.10)
    if args.smoke and len(val_ids) < 3 and len(valid_ep_ids) >= 6:
        train_ids, val_ids = deterministic_episode_split(valid_ep_ids, val_frac=0.25)

    print(
        f"[conv:ac-jepa] Enumerated {len(valid_ep_ids)} valid eps in {startup_enum_sec:.3f}s "
        f"(train={len(train_ids)}, val={len(val_ids)}, raw={raw_storage_bytes / (1024**2):.1f} MB, "
        f"pq_files={len(used_parquet_files)}, mp4_files={len(used_video_files)})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Load Proprioception & Actions from Raw LeRobot v3.0 Parquet Files
    # -----------------------------------------------------------------------
    t_pq0 = time.perf_counter()
    episodes_data: Dict[str, Dict[str, np.ndarray]] = {}
    by_pq: Dict[Path, List[Dict[str, Any]]] = {}
    for d in ep_descriptors:
        by_pq.setdefault(d["pq_path"], []).append(d)

    for pq_path, rows in sorted(by_pq.items()):
        tbl = pq.read_table(str(pq_path))
        ep_col = tbl["episode_index"].to_numpy(zero_copy_only=False)
        for d in rows:
            eid = d["ep_id"]
            ep_idx = int(d["episode_index"])
            pos = np.flatnonzero(ep_col == ep_idx)
            if len(pos) < args.ctx_len + args.horizon + 1:
                continue
            sub = tbl.take(pos)
            T = int(sub.num_rows)
            jp = np.nan_to_num(_extract_2d_col(sub, "observation.state", 8, T), nan=0.0, posinf=0.0, neginf=0.0)
            if "observation.state.cartesian" in sub.column_names:
                cp = np.nan_to_num(_extract_2d_col(sub, "observation.state.cartesian", 7, T), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                c6 = np.nan_to_num(_extract_2d_col(sub, "observation.state.cartesian_position", 6, T), nan=0.0, posinf=0.0, neginf=0.0)
                g1 = np.nan_to_num(_extract_2d_col(sub, "observation.state.gripper_position", 1, T), nan=0.0, posinf=0.0, neginf=0.0)
                cp = np.concatenate([c6, g1], axis=1).astype(np.float32)
            cp, _ = _sanitize_droid_kinematics(cp, np.zeros((T, 18), dtype=np.float32))
            state_arr = np.nan_to_num(np.concatenate([jp, cp], axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            act_arr = np.nan_to_num(_extract_2d_col(sub, "action", 8, T), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            episodes_data[eid] = {"s": state_arr, "a": act_arr, "T": T}
            d["T_actual"] = T
    parquet_load_sec = time.perf_counter() - t_pq0

    # Keep only episodes that successfully loaded from Parquet
    valid_ep_ids = [eid for eid in valid_ep_ids if eid in episodes_data]
    train_ids = [eid for eid in train_ids if eid in episodes_data]
    val_ids = [eid for eid in val_ids if eid in episodes_data]
    if len(train_ids) < 1 or len(val_ids) < 1:
        raise RuntimeError(
            f"Insufficient DROID episodes after Parquet load: train={len(train_ids)}, val={len(val_ids)}"
        )

    # -----------------------------------------------------------------------
    # Stage 1: Raw AV1 MP4 Decode + Frozen Vision Backbone -> Unverified .npy Cache
    # -----------------------------------------------------------------------
    t_stage1 = time.monotonic()
    if args.smoke:
        encoder: nn.Module = TinyFrozenConvEncoder(out_dim=32).to(device)
        encoder_backend = "tiny_conv_smoke"
    else:
        encoder = FrozenDINOv2Encoder(backbone_name=backbone_name).to(device)
        encoder_backend = encoder.backend
    encoder.eval()
    z_dim = int(encoder.out_dim) * len(cams)

    npy_paths: Dict[str, Path] = {}
    npy_cache_hits = 0
    npy_cache_writes = 0
    to_encode: List[str] = []

    for eid in valid_ep_ids:
        T = int(episodes_data[eid]["T"])
        npy_p = npy_cache_dir / f"{eid}.npy"
        if npy_p.is_file():
            try:
                z_loaded = np.load(str(npy_p))
                if z_loaded.shape == (T, z_dim) and z_loaded.dtype == np.float16:
                    episodes_data[eid]["z"] = z_loaded
                    npy_paths[eid] = npy_p
                    npy_cache_hits += 1
                    continue
            except Exception:
                pass
        to_encode.append(eid)

    if to_encode:
        # Partition into contiguous slices in ascending MP4 order so each thread decodes sequentially!
        n_dec_workers = max(1, min(int(decode_workers), len(to_encode)))
        frame_bs = 256 if device.type == "cuda" else 64
        slices: List[List[str]] = []
        slice_sz = max(1, math.ceil(len(to_encode) / max(1, n_dec_workers * 2)))
        for i in range(0, len(to_encode), slice_sz):
            slices.append(to_encode[i : i + slice_sz])

        decoded_q: _q.Queue[Optional[Tuple[str, List[np.ndarray]]]] = _q.Queue(
            maxsize=max(4, n_dec_workers * 2)
        )
        stop_event = threading.Event()
        decode_errors: List[Tuple[str, str]] = []
        decode_err_lock = threading.Lock()

        def _decode_slice_worker(ep_slice: List[str]) -> None:
            readers = {c: _SequentialChunkVideoReader() for c in cams}
            try:
                for eid in ep_slice:
                    if stop_event.is_set():
                        break
                    desc = ep_desc_by_id[eid]
                    T = int(episodes_data[eid]["T"])
                    try:
                        cam_frames = [
                            readers[c].read_episode_frames(
                                desc["videos"][c]["mp4_path"],
                                desc["videos"][c]["from_timestamp"],
                                T,
                                fps,
                                to_ts_s=desc["videos"][c]["to_timestamp"],
                            )
                            for c in cams
                        ]
                        if not _put_with_stop(decoded_q, (eid, cam_frames), stop_event):
                            break
                    except Exception as exc:
                        with decode_err_lock:
                            decode_errors.append((eid, str(exc)))
            finally:
                for r in readers.values():
                    r.close()

        def _producer_driver() -> None:
            try:
                with ThreadPoolExecutor(max_workers=n_dec_workers) as pool:
                    futs = [pool.submit(_decode_slice_worker, sl) for sl in slices]
                    for fut in futs:
                        fut.result()
            finally:
                _signal_queue_done(decoded_q, stop_event)

        prod_thread = threading.Thread(target=_producer_driver, daemon=True)
        prod_thread.start()

        processed = 0
        try:
            while True:
                item = decoded_q.get()
                if item is None:
                    break
                eid, cam_frames = item
                z_f16 = encode_decoded_frames_to_latents(
                    cam_frames,
                    encoder,
                    device,
                    use_bf16=use_bf16,
                    frame_batch_size=frame_bs,
                )
                del cam_frames
                npy_p = npy_cache_dir / f"{eid}.npy"
                np.save(str(npy_p), z_f16)
                episodes_data[eid]["z"] = z_f16
                npy_paths[eid] = npy_p
                npy_cache_writes += 1
                processed += 1
                if processed % 200 == 0 or processed == len(to_encode):
                    print(
                        f"[conv:ac-jepa:stage1] extracted {processed}/{len(to_encode)} eps -> .npy "
                        f"({time.monotonic() - t_stage1:.1f}s)",
                        flush=True,
                    )
        finally:
            _drain_queue_and_join(decoded_q, stop_event, prod_thread)
        if decode_errors:
            print(f"[conv:ac-jepa:stage1] WARNING: {len(decode_errors)} decode errors: {decode_errors[:3]}", flush=True)

    valid_ep_ids = [eid for eid in valid_ep_ids if "z" in episodes_data[eid]]
    train_ids = [eid for eid in train_ids if "z" in episodes_data[eid]]
    val_ids = [eid for eid in val_ids if "z" in episodes_data[eid]]
    if len(train_ids) < 1 or len(val_ids) < 1:
        raise RuntimeError(
            f"Insufficient decoded DROID episodes after Stage 1: train={len(train_ids)}, val={len(val_ids)}"
        )
    feature_extract_sec = time.monotonic() - t_stage1

    # -----------------------------------------------------------------------
    # Cache Read Bench (20 eps: live AV1 decode+encode vs unverified np.load) + Tamper Check
    # -----------------------------------------------------------------------
    bench_ids = valid_ep_ids[: min(20, len(valid_ep_ids))]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_live0 = time.perf_counter()
    bench_readers = {c: _SequentialChunkVideoReader() for c in cams}
    try:
        for eid in bench_ids:
            desc = ep_desc_by_id[eid]
            T = int(episodes_data[eid]["T"])
            cam_frames = [
                bench_readers[c].read_episode_frames(
                    desc["videos"][c]["mp4_path"],
                    desc["videos"][c]["from_timestamp"],
                    T,
                    fps,
                    to_ts_s=desc["videos"][c]["to_timestamp"],
                )
                for c in cams
            ]
            _ = encode_decoded_frames_to_latents(
                cam_frames,
                encoder,
                device,
                use_bf16=use_bf16,
                frame_batch_size=256 if device.type == "cuda" else 64,
            )
    finally:
        for r in bench_readers.values():
            r.close()
    if device.type == "cuda":
        torch.cuda.synchronize()
    live_av1_decode_encode_sec = max(1e-6, time.perf_counter() - t_live0)

    t_npy0 = time.perf_counter()
    for eid in bench_ids:
        _ = np.load(str(npy_paths[eid]))
    npy_unverified_read_sec = max(1e-6, time.perf_counter() - t_npy0)
    npy_speedup_x = live_av1_decode_encode_sec / npy_unverified_read_sec
    npy_total_bytes = sum(p.stat().st_size for p in npy_paths.values() if p.is_file())

    tamper_probe = _probe_npy_silent_tamper(npy_paths[bench_ids[0]], episodes_data[bench_ids[0]]["z"])
    print(
        f"[conv:ac-jepa] Stage 1 done ({feature_extract_sec:.1f}s) | .npy unverified speedup={npy_speedup_x:.1f}x "
        f"(live={live_av1_decode_encode_sec:.3f}s vs npy={npy_unverified_read_sec:.4f}s) | "
        f"silent_corruption_accepted={tamper_probe['silent_corruption_accepted']}",
        flush=True,
    )

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Stage 2: Matched H100 Training (Exact ACJEPAPredictor, Seed, Optimizer, Split)
    # -----------------------------------------------------------------------
    z_train_cat = np.concatenate([episodes_data[e]["z"].astype(np.float32) for e in train_ids], axis=0)
    s_train_cat = np.concatenate([episodes_data[e]["s"] for e in train_ids], axis=0)
    a_train_cat = np.concatenate([episodes_data[e]["a"] for e in train_ids], axis=0)

    z_mean = z_train_cat.mean(axis=0)
    z_std = np.maximum(z_train_cat.std(axis=0), 1e-3)
    s_mean = s_train_cat.mean(axis=0)
    s_std = np.maximum(s_train_cat.std(axis=0), 1e-3)
    a_mean = a_train_cat.mean(axis=0)
    a_std = np.maximum(a_train_cat.std(axis=0), 1e-3)
    state_dim = int(s_train_cat.shape[1])
    action_dim = int(a_train_cat.shape[1])

    _seed_everything(args.seed)
    ac_jepa_workers = int(args.num_workers) if args.num_workers is not None else (0 if args.smoke else 4)
    train_ds = SharedTensorACJEPAWindowDataset(
        episodes_data,
        train_ids,
        ctx_len=args.ctx_len,
        horizon=args.horizon,
        stride=train_stride,
        z_mean=z_mean,
        z_std=z_std,
        s_mean=s_mean,
        s_std=s_std,
        a_mean=a_mean,
        a_std=a_std,
        share_memory=(ac_jepa_workers > 0),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=ac_jepa_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=(ac_jepa_workers > 0),
        multiprocessing_context="spawn" if ac_jepa_workers > 0 else None,
        worker_init_fn=_flow_worker_init_fn if ac_jepa_workers > 0 else None,
    )

    model = ACJEPAPredictor(
        latent_dim=z_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        ctx_len=args.ctx_len,
        horizon=args.horizon,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=0.1,
    ).to(device)
    ema_model = ACJEPAPredictor(
        latent_dim=z_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        ctx_len=args.ctx_len,
        horizon=args.horizon,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=0.1,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    epoch_history: List[Dict[str, Any]] = []
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[conv:ac-jepa] Stage 2: training {n_params:,} params on {len(train_ds):,} windows for {epochs} epochs...", flush=True)

    _reset_gpu_peak_mem(device)
    t_train0 = time.perf_counter()
    loader_wait_sec = 0.0

    for ep_num in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        sum_loss = sum_sl1 = sum_cos = sum_nll = 0.0
        n_batches = 0
        t_wait_start = time.perf_counter()
        for batch in train_loader:
            loader_wait_sec += time.perf_counter() - t_wait_start

            z_ctx = batch["z_ctx"].to(device, non_blocking=True)
            z_fut = batch["z_fut"].to(device, non_blocking=True)
            s_ctx = batch["s_ctx"].to(device, non_blocking=True)
            a_ctx = batch["a_ctx"].to(device, non_blocking=True)
            a_fut = batch["a_fut"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                z_hat, log_var = model(z_ctx, s_ctx, a_ctx, a_fut)
                loss_sl1 = F.smooth_l1_loss(z_hat, z_fut, beta=0.5)
                cos_sim = F.cosine_similarity(z_hat.float(), z_fut.float(), dim=-1).mean()
                loss_cos = 1.0 - cos_sim
                sq_err = (z_hat.detach().float() - z_fut.float()).pow(2)
                loss_nll = 0.5 * (torch.exp(-log_var.float()) * sq_err + log_var.float()).mean()
                v_loss, c_loss = (
                    vicreg_loss(z_hat)
                    if (args.vicreg_var_weight > 0.0 or args.vicreg_cov_weight > 0.0)
                    else (loss_sl1.new_tensor(0.0), loss_sl1.new_tensor(0.0))
                )
                loss = (
                    loss_sl1
                    + 0.5 * loss_cos
                    + 0.05 * loss_nll
                    + float(args.vicreg_var_weight) * v_loss
                    + float(args.vicreg_cov_weight) * c_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, decay=0.98 if args.smoke else 0.995)

            sum_loss += float(loss.item())
            sum_sl1 += float(loss_sl1.item())
            sum_cos += float(cos_sim.item())
            sum_nll += float(loss_nll.item())
            n_batches += 1
            t_wait_start = time.perf_counter()

        ep_sec = time.perf_counter() - t_ep
        rec = {
            "epoch": ep_num,
            "loss": round(sum_loss / max(1, n_batches), 5),
            "smooth_l1": round(sum_sl1 / max(1, n_batches), 5),
            "train_cos": round(sum_cos / max(1, n_batches), 5),
            "nll": round(sum_nll / max(1, n_batches), 5),
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "wall_sec": round(ep_sec, 3),
        }
        epoch_history.append(rec)
        if ep_num == 1 or ep_num % max(epochs // 5, 1) == 0 or ep_num == epochs:
            print(
                f"  epoch {ep_num:02d}/{epochs} | loss={rec['loss']:.4f} "
                f"sl1={rec['smooth_l1']:.4f} cos={rec['train_cos']:.4f} ({ep_sec:.2f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_wall_sec = time.perf_counter() - t_train0
    peak_vram_mb = _peak_gpu_vram_mb(device)

    ckpt_path = out_dir / "conv_ac_jepa_ema.pt"
    torch.save({"model_state_dict": ema_model.state_dict(), "z_mean": z_mean, "z_std": z_std}, ckpt_path)

    # -----------------------------------------------------------------------
    # Stage 3: Matched Held-Out Evaluation (Exact Protocol from train_ac_jepa.py)
    # -----------------------------------------------------------------------
    ema_model.eval()
    rng_eval = np.random.default_rng(args.seed + 7)
    n_lin_train = min(len(train_ds), 15000 if not args.smoke else len(train_ds))
    lin_indices = rng_eval.choice(len(train_ds), size=n_lin_train, replace=False)
    lin_X_list: List[np.ndarray] = []
    lin_Y_list: List[np.ndarray] = []
    for wi in lin_indices:
        eid, t = train_ds.windows[int(wi)]
        ep = episodes_data[eid]
        zt = (ep["z"][t].astype(np.float32) - z_mean) / z_std
        st = (ep["s"][t].astype(np.float32) - s_mean) / s_std
        af = (ep["a"][t : t + args.horizon].astype(np.float32) - a_mean) / a_std
        zf = (ep["z"][t + 1 : t + 1 + args.horizon].astype(np.float32) - z_mean) / z_std
        lin_X_list.append(np.concatenate([zt, st, af.reshape(-1)], axis=0))
        lin_Y_list.append((zf - zt[None, :]).reshape(-1))
    lin_X = np.stack(lin_X_list, axis=0)
    lin_Y = np.stack(lin_Y_list, axis=0)
    lin_W, lin_b = fit_ridge(lin_X, lin_Y, lam=max(10.0, float(lin_X.shape[1]) * 0.5))

    n_probe_pts = min(len(z_train_cat), 50000 if not args.smoke else len(z_train_cat))
    p_idx = rng_eval.choice(len(z_train_cat), size=n_probe_pts, replace=False)
    probe_W, probe_b = fit_ridge((z_train_cat[p_idx] - z_mean[None, :]) / z_std[None, :], s_train_cat[p_idx], lam=10.0)

    ep_cos_jepa: List[float] = []
    ep_cos_pers: List[float] = []
    ep_cos_lin: List[float] = []
    ep_cos_shuf: List[float] = []
    ep_l2_jepa: List[float] = []
    ep_l2_pers: List[float] = []
    ep_l2_lin: List[float] = []
    ep_l2_shuf: List[float] = []
    ep_k8_l2_jepa: List[float] = []
    ep_k8_l2_shuf: List[float] = []
    ep_k8_cos_jepa: List[float] = []
    ep_k8_cos_shuf: List[float] = []

    horizon_cos_jepa = np.zeros(args.horizon, dtype=np.float64)
    horizon_cos_pers = np.zeros(args.horizon, dtype=np.float64)
    horizon_cos_shuf = np.zeros(args.horizon, dtype=np.float64)
    horizon_count = 0

    all_pred_z_for_std: List[np.ndarray] = []
    all_delta_z_for_std: List[np.ndarray] = []
    all_pred_std_pairs: List[np.ndarray] = []
    all_pred_err_pairs: List[np.ndarray] = []

    probe_s_true_k4: List[np.ndarray] = []
    probe_s_jepa_k4: List[np.ndarray] = []
    probe_s_pers_k4: List[np.ndarray] = []
    probe_s_oracle_k4: List[np.ndarray] = []
    probe_s_shuf_k4: List[np.ndarray] = []

    retr_z_true_k4: List[np.ndarray] = []
    retr_z_jepa_k4: List[np.ndarray] = []
    retr_z_pers_k4: List[np.ndarray] = []
    retr_z_shuf_k4: List[np.ndarray] = []

    k4_idx = min(3, args.horizon - 1)
    k8_idx = args.horizon - 1

    with torch.no_grad():
        for idx_ep, eid in enumerate(val_ids):
            ep = episodes_data[eid]
            shuf_ep = episodes_data[val_ids[(idx_ep + 1) % len(val_ids)]]
            T = int(ep["z"].shape[0])
            T_shuf = int(shuf_ep["a"].shape[0])
            t_start = args.ctx_len - 1
            t_end = T - args.horizon
            if t_end <= t_start:
                continue
            win_ts = np.unique(np.linspace(t_start, t_end - 1, num=min(8, t_end - t_start), dtype=int))

            zc_b, zf_b, sc_b, sf_b, ac_b, af_b, ac_shuf_b, af_shuf_b = [], [], [], [], [], [], [], []
            for t in win_ts:
                c0, c1 = t - args.ctx_len + 1, t + 1
                f0, f1 = t + 1, t + 1 + args.horizon
                zc_b.append((ep["z"][c0:c1].astype(np.float32) - z_mean) / z_std)
                zf_b.append((ep["z"][f0:f1].astype(np.float32) - z_mean) / z_std)
                sc_b.append((ep["s"][c0:c1].astype(np.float32) - s_mean) / s_std)
                sf_b.append(ep["s"][f0:f1].astype(np.float32))
                ac_b.append((_slice_past_ctx_actions(ep["a"], c0, c1).astype(np.float32) - a_mean) / a_std)
                af_b.append((ep["a"][t : t + args.horizon].astype(np.float32) - a_mean) / a_std)

                if T_shuf >= args.ctx_len + args.horizon:
                    shuf_span = max(1, T_shuf - args.horizon - (args.ctx_len - 1))
                    ts_shuf = (args.ctx_len - 1) + int((t + 7) % shuf_span)
                else:
                    ts_shuf = int((t + 7) % max(1, T_shuf - args.horizon))
                sc0_shuf, sc1_shuf = ts_shuf - args.ctx_len + 1, ts_shuf + 1
                ac_shuf_b.append((_slice_past_ctx_actions(shuf_ep["a"], sc0_shuf, sc1_shuf).astype(np.float32) - a_mean) / a_std)
                af_shuf_b.append((shuf_ep["a"][ts_shuf : ts_shuf + args.horizon].astype(np.float32) - a_mean) / a_std)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                z_hat_t, logvar_t = ema_model(
                    torch.from_numpy(np.stack(zc_b)).to(device),
                    torch.from_numpy(np.stack(sc_b)).to(device),
                    torch.from_numpy(np.stack(ac_b)).to(device),
                    torch.from_numpy(np.stack(af_b)).to(device),
                )
                z_shuf_t, _ = ema_model(
                    torch.from_numpy(np.stack(zc_b)).to(device),
                    torch.from_numpy(np.stack(sc_b)).to(device),
                    torch.from_numpy(np.stack(ac_shuf_b)).to(device),
                    torch.from_numpy(np.stack(af_shuf_b)).to(device),
                )

            z_hat = z_hat_t.float().cpu().numpy()
            z_shuf = z_shuf_t.float().cpu().numpy()
            z_true = np.stack(zf_b)
            z_pers = np.repeat(np.stack(zc_b)[:, -1:, :], args.horizon, axis=1)
            pred_std = np.sqrt(np.exp(logvar_t.float().cpu().numpy()))

            x_lin_ev = np.concatenate(
                [np.stack(zc_b)[:, -1, :], np.stack(sc_b)[:, -1, :], np.stack(af_b).reshape(len(win_ts), -1)],
                axis=1,
            )
            z_lin = z_pers + (x_lin_ev @ lin_W + lin_b[None, :]).reshape(len(win_ts), args.horizon, z_dim)

            def _cos(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
                return np.sum(a_arr * b_arr, axis=-1) / (
                    np.linalg.norm(a_arr, axis=-1) * np.linalg.norm(b_arr, axis=-1) + 1e-8
                )

            def _l2(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
                return np.sqrt(np.mean((a_arr - b_arr) ** 2, axis=-1))

            c_j, c_p, c_l, c_s = _cos(z_hat, z_true), _cos(z_pers, z_true), _cos(z_lin, z_true), _cos(z_shuf, z_true)
            l_j, l_p, l_l, l_s = _l2(z_hat, z_true), _l2(z_pers, z_true), _l2(z_lin, z_true), _l2(z_shuf, z_true)

            ep_cos_jepa.append(float(c_j.mean()))
            ep_cos_pers.append(float(c_p.mean()))
            ep_cos_lin.append(float(c_l.mean()))
            ep_cos_shuf.append(float(c_s.mean()))
            ep_l2_jepa.append(float(l_j.mean()))
            ep_l2_pers.append(float(l_p.mean()))
            ep_l2_lin.append(float(l_l.mean()))
            ep_l2_shuf.append(float(l_s.mean()))
            ep_k8_l2_jepa.append(float(l_j[:, k8_idx].mean()))
            ep_k8_l2_shuf.append(float(l_s[:, k8_idx].mean()))
            ep_k8_cos_jepa.append(float(c_j[:, k8_idx].mean()))
            ep_k8_cos_shuf.append(float(c_s[:, k8_idx].mean()))

            horizon_cos_jepa += c_j.mean(axis=0)
            horizon_cos_pers += c_p.mean(axis=0)
            horizon_cos_shuf += c_s.mean(axis=0)
            horizon_count += 1

            all_pred_z_for_std.append(z_hat.reshape(-1, z_dim))
            all_delta_z_for_std.append((z_hat - z_pers).reshape(-1, z_dim))
            all_pred_std_pairs.append(pred_std.mean(axis=-1).reshape(-1))
            all_pred_err_pairs.append(l_j.reshape(-1))

            probe_s_true_k4.append(np.stack(sf_b)[:, k4_idx, :])
            probe_s_jepa_k4.append(z_hat[:, k4_idx, :] @ probe_W + probe_b[None, :])
            probe_s_pers_k4.append(z_pers[:, k4_idx, :] @ probe_W + probe_b[None, :])
            probe_s_oracle_k4.append(z_true[:, k4_idx, :] @ probe_W + probe_b[None, :])
            probe_s_shuf_k4.append(z_shuf[:, k4_idx, :] @ probe_W + probe_b[None, :])

            mid_w = len(win_ts) // 2
            retr_z_true_k4.append(z_true[mid_w, k4_idx])
            retr_z_jepa_k4.append(z_hat[mid_w, k4_idx])
            retr_z_pers_k4.append(z_pers[mid_w, k4_idx])
            retr_z_shuf_k4.append(z_shuf[mid_w, k4_idx])

    n_boot = 1000 if args.smoke else 10000
    ci_cos_vs_pers = paired_bootstrap_ci(np.array(ep_cos_jepa), np.array(ep_cos_pers), n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")
    ci_cos_vs_lin = paired_bootstrap_ci(np.array(ep_cos_jepa), np.array(ep_cos_lin), n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")
    ci_k8_l2_vs_shuf = paired_bootstrap_ci(np.array(ep_k8_l2_jepa), np.array(ep_k8_l2_shuf), n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")
    ci_k8_cos_vs_shuf = paired_bootstrap_ci(np.array(ep_k8_cos_jepa), np.array(ep_k8_cos_shuf), n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")
    ci_mean_l2_vs_shuf = paired_bootstrap_ci(np.array(ep_l2_jepa), np.array(ep_l2_shuf), n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")

    pred_z_all = np.concatenate(all_pred_z_for_std, axis=0)
    per_dim_std = pred_z_all.std(axis=0)
    latent_std_mean = float(per_dim_std.mean())
    latent_std_median = float(np.median(per_dim_std))
    latent_std_min = float(per_dim_std.min())
    delta_z_std_mean = float(np.concatenate(all_delta_z_for_std, axis=0).std(axis=0).mean())

    per_horizon = {
        "k": list(range(1, args.horizon + 1)),
        "cos_ac_jepa": [round(float(x), 5) for x in (horizon_cos_jepa / max(1, horizon_count))],
        "cos_persistence": [round(float(x), 5) for x in (horizon_cos_pers / max(1, horizon_count))],
        "cos_shuffled_action": [round(float(x), 5) for x in (horizon_cos_shuf / max(1, horizon_count))],
    }

    s_t4_all = np.concatenate(probe_s_true_k4, axis=0)
    r2_jepa_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_jepa_k4, axis=0))
    r2_pers_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_pers_k4, axis=0))
    r2_oracle_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_oracle_k4, axis=0))
    r2_shuf_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_shuf_k4, axis=0))

    def _retrieval_acc(queries: np.ndarray, gallery: np.ndarray) -> Dict[str, Any]:
        q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8)
        g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-8)
        sims = q @ g.T
        N = sims.shape[0]
        top1 = float(np.mean(np.argmax(sims, axis=1) == np.arange(N)))
        top5_idx = np.argsort(-sims, axis=1)[:, : min(5, N)]
        top5 = float(np.mean([i in top5_idx[i] for i in range(N)]))
        return {"gallery_n": int(N), "top1": round(top1, 4), "top5": round(top5, 4)}

    gal = np.stack(retr_z_true_k4, axis=0)
    retr_jepa = _retrieval_acc(np.stack(retr_z_jepa_k4, axis=0), gal)
    retr_pers = _retrieval_acc(np.stack(retr_z_pers_k4, axis=0), gal)
    retr_shuf = _retrieval_acc(np.stack(retr_z_shuf_k4, axis=0), gal)
    uncert_spearman = spearman_corr_np(np.concatenate(all_pred_std_pairs), np.concatenate(all_pred_err_pairs))

    # -----------------------------------------------------------------------
    # Stage 4: Conventional Derived Output Cost (Standalone Parquet + Copied Episode MP4s)
    # -----------------------------------------------------------------------
    derived_dir = out_dir / "conventional_derived_outputs"
    derived_dir.mkdir(parents=True, exist_ok=True)
    ov_ep_ids = val_ids[: min(eval_overlay_count, len(val_ids))]
    ov_latent_dim = min(32, z_dim)

    derived_parquet_bytes = 0
    derived_omen_only_parquet_bytes = 0
    derived_video_copy_bytes = 0
    raw_episode_est_bytes = 0
    derived_file_count = 0

    ov_readers = {c: _SequentialChunkVideoReader() for c in cams}
    try:
        with torch.no_grad():
            for eid in ov_ep_ids:
                ep_data = episodes_data[eid]
                desc = ep_desc_by_id[eid]
                T = int(ep_data["z"].shape[0])
                z_norm = (ep_data["z"].astype(np.float32) - z_mean[None, :]) / z_std[None, :]
                s_norm = (ep_data["s"] - s_mean[None, :]) / s_std[None, :]
                a_norm = (ep_data["a"] - a_mean[None, :]) / a_std[None, :]

                pred_z_full = z_norm.copy()
                pred_std_full = np.zeros((T, 1), dtype=np.float32)
                win_indices = list(range(args.ctx_len - 1, T - args.horizon))
                if win_indices:
                    zc = np.stack([z_norm[t - args.ctx_len + 1 : t + 1] for t in win_indices])
                    sc = np.stack([s_norm[t - args.ctx_len + 1 : t + 1] for t in win_indices])
                    ac = np.stack([_slice_past_ctx_actions(a_norm, t - args.ctx_len + 1, t + 1) for t in win_indices])
                    af = np.stack([a_norm[t : t + args.horizon] for t in win_indices])
                    z_hat_all, lv_all = ema_model(
                        torch.from_numpy(zc).to(device),
                        torch.from_numpy(sc).to(device),
                        torch.from_numpy(ac).to(device),
                        torch.from_numpy(af).to(device),
                    )
                    zh_np = z_hat_all.float().cpu().numpy()
                    st_np = np.sqrt(np.exp(lv_all.float().cpu().numpy()))
                    for j, t in enumerate(win_indices):
                        pred_z_full[t + 1] = zh_np[j, 0]
                        pred_std_full[t + 1, 0] = float(st_np[j, 0].mean())
                    last_t = win_indices[-1]
                    for h_i in range(1, args.horizon):
                        if last_t + 1 + h_i < T:
                            pred_z_full[last_t + 1 + h_i] = zh_np[-1, h_i]
                            pred_std_full[last_t + 1 + h_i, 0] = float(st_np[-1, h_i].mean())

                pred_state_full = (pred_z_full @ probe_W + probe_b[None, :]).astype(np.float32)

                # Typed PyArrow FixedSizeListArray Parquet (zero float64 .tolist() bloat)
                pa_omen_latent = _np_2d_to_pa_fixed_size_list(pred_z_full[:, :ov_latent_dim], pa.float16())
                pa_omen_state = _np_2d_to_pa_fixed_size_list(pred_state_full, pa.float16())
                pa_uncert_std = pa.array(np.ascontiguousarray(pred_std_full[:, 0], dtype=np.float16), type=pa.float16())

                # Standalone conventional Parquet with original state/action + derived predictions
                pq_out = derived_dir / f"{eid}_derived.parquet"
                tbl_out = pa.table(
                    {
                        "state": _np_2d_to_pa_fixed_size_list(ep_data["s"], pa.float32()),
                        "action": _np_2d_to_pa_fixed_size_list(ep_data["a"], pa.float32()),
                        "omen_jepa_latent": pa_omen_latent,
                        "omen_state": pa_omen_state,
                        "uncert_std": pa_uncert_std,
                    }
                )
                pq.write_table(tbl_out, str(pq_out), compression="zstd")
                derived_parquet_bytes += int(pq_out.stat().st_size)
                derived_file_count += 1

                # Omen-only Parquet sidecar (without duplicating state/action; fair apples-to-apples vs overlay)
                pq_omen_out = derived_dir / f"{eid}_omen_only.parquet"
                tbl_omen_out = pa.table(
                    {
                        "omen_jepa_latent": pa_omen_latent,
                        "omen_state": pa_omen_state,
                        "uncert_std": pa_uncert_std,
                    }
                )
                pq.write_table(tbl_omen_out, str(pq_omen_out), compression="zstd")
                derived_omen_only_parquet_bytes += int(pq_omen_out.stat().st_size)

                # Proportional raw chunk byte share for this episode
                pq_chunk_sz = desc["pq_path"].stat().st_size
                raw_episode_est_bytes += int(
                    round(pq_chunk_sz * (T / max(1, parquet_chunk_total_frames.get(desc["pq_path"], T))))
                )

                # Standalone copied per-episode MP4 sidecars (conventional self-contained derived output)
                for cam in cams:
                    mp_src = desc["videos"][cam]["mp4_path"]
                    vid_chunk_sz = mp_src.stat().st_size
                    raw_episode_est_bytes += int(
                        round(vid_chunk_sz * (T / max(1, video_chunk_total_frames.get(mp_src, T))))
                    )
                    fr = ov_readers[cam].read_episode_frames(
                        mp_src,
                        desc["videos"][cam]["from_timestamp"],
                        T,
                        fps,
                        to_ts_s=desc["videos"][cam]["to_timestamp"],
                    )
                    mp_out = derived_dir / f"{eid}_{cam}.mp4"
                    derived_video_copy_bytes += _write_mp4_from_frames(
                        fr, mp_out, fps=fps, gop_size=30, crf=23, preset="ultrafast" if args.smoke else "veryfast"
                    )
                    derived_file_count += 1
    finally:
        for r in ov_readers.values():
            r.close()

    full_copy_derived_bytes = derived_parquet_bytes + derived_video_copy_bytes
    total_wall_sec = time.monotonic() - t_run_start

    receipt = json_sanitize(
        {
            "schema": "omen.conv_baseline_receipt.v1",
            "task": "ac_jepa",
            "format_stack": "lerobot_v3_parquet_av1_mp4_npy",
            "smoke": bool(args.smoke),
            "instrument": instrument,
            "config": {
                "raw_dir": str(raw_dir),
                "cache_dir": str(npy_cache_dir),
                "cams": list(cams),
                "backbone": backbone_name,
                "backbone_backend": encoder_backend,
                "ctx_len": args.ctx_len,
                "horizon": args.horizon,
                "d_model": d_model,
                "num_layers": num_layers,
                "nhead": nhead,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "vicreg_var_weight": float(args.vicreg_var_weight),
                "vicreg_cov_weight": float(args.vicreg_cov_weight),
                "train_stride": train_stride,
                "num_workers": ac_jepa_workers,
                "device": str(device),
                "bf16": use_bf16,
                "seed": args.seed,
                "quarantine_json": str(quarantine_path) if quarantine_path else None,
            },
            "dataset": {
                "episodes_valid": len(valid_ep_ids),
                "episodes_train": len(train_ids),
                "episodes_val": len(val_ids),
                "parquet_files_used": len(used_parquet_files),
                "mp4_files_used": len(used_video_files),
                "startup_enum_sec": round(startup_enum_sec, 4),
                "parquet_load_sec": round(parquet_load_sec, 4),
                "raw_storage_bytes": int(raw_storage_bytes),
                "raw_meta_bytes": int(raw_meta_bytes),
                "raw_parquet_bytes": int(raw_parquet_bytes),
                "raw_video_bytes": int(raw_video_bytes),
            },
            "cache_and_integrity": {
                "cache_format": "unverified_numpy_npy",
                "feature_extract_sec": round(feature_extract_sec, 3),
                "npy_cache_writes": npy_cache_writes,
                "npy_cache_hits": npy_cache_hits,
                "npy_total_bytes": int(npy_total_bytes),
                "cache_read_bench": {
                    "bench_episodes": len(bench_ids),
                    "live_av1_decode_encode_sec": round(live_av1_decode_encode_sec, 4),
                    "npy_unverified_read_sec": round(npy_unverified_read_sec, 4),
                    "npy_speedup_x": round(npy_speedup_x, 2),
                },
                "negative_tamper_probe": tamper_probe,
                "silent_corruption_accepted": bool(tamper_probe["silent_corruption_accepted"]),
                "parent_link_verified": False,
                "parent_tamper_rejected": False,
                "offline_bundle_verified": False,
            },
            "training": {
                "num_params": int(n_params),
                "num_train_windows": len(train_ds),
                "train_wall_sec": round(train_wall_sec, 3),
                "loader_wait_sec": round(loader_wait_sec, 3),
                "loader_wait_pct": round(100.0 * loader_wait_sec / max(train_wall_sec, 1e-6), 2),
                "peak_gpu_vram_mb": peak_vram_mb,
                "history": epoch_history,
            },
            "metrics": {
                "primary": {
                    "eval_episodes": len(ep_cos_jepa),
                    "cos_ac_jepa_mean": float(np.mean(ep_cos_jepa)),
                    "cos_persistence_mean": float(np.mean(ep_cos_pers)),
                    "cos_linear_dynamics_mean": float(np.mean(ep_cos_lin)),
                    "cos_shuffled_action_mean": float(np.mean(ep_cos_shuf)),
                    "l2_ac_jepa_mean": float(np.mean(ep_l2_jepa)),
                    "l2_persistence_mean": float(np.mean(ep_l2_pers)),
                    "l2_linear_dynamics_mean": float(np.mean(ep_l2_lin)),
                    "l2_shuffled_action_mean": float(np.mean(ep_l2_shuf)),
                    "latent_std_mean": latent_std_mean,
                    "latent_std_median": latent_std_median,
                    "latent_std_min": latent_std_min,
                    "delta_z_std_mean": delta_z_std_mean,
                    "r2_proprio_probe_k4_ac_jepa": r2_jepa_k4,
                    "r2_proprio_probe_k4_persistence": r2_pers_k4,
                    "r2_proprio_probe_k4_oracle": r2_oracle_k4,
                    "r2_proprio_probe_k4_shuffled": r2_shuf_k4,
                    "uncert_spearman_rho": uncert_spearman,
                },
                "per_horizon": per_horizon,
                "retrieval_k4": {
                    "ac_jepa": retr_jepa,
                    "persistence": retr_pers,
                    "shuffled_action": retr_shuf,
                },
                "ci90": {
                    "cos_ac_jepa_minus_persistence": ci_cos_vs_pers,
                    "cos_ac_jepa_minus_linear": ci_cos_vs_lin,
                    "k8_l2_true_minus_shuffled": ci_k8_l2_vs_shuf,
                    "k8_cos_true_minus_shuffled": ci_k8_cos_vs_shuf,
                    "mean_l2_true_minus_shuffled": ci_mean_l2_vs_shuf,
                },
            },
            "derived_output": {
                "episodes_exported": len(ov_ep_ids),
                "file_count": derived_file_count,
                "derived_omen_only_parquet_bytes": int(derived_omen_only_parquet_bytes),
                "derived_parquet_only_bytes": int(derived_parquet_bytes),
                "derived_video_copy_bytes": int(derived_video_copy_bytes),
                "derived_output_bytes": int(full_copy_derived_bytes),
                "raw_episode_est_bytes": int(raw_episode_est_bytes),
                "omen_only_to_raw_ratio": round(derived_omen_only_parquet_bytes / max(1, raw_episode_est_bytes), 6),
                "parquet_only_to_raw_ratio": round(derived_parquet_bytes / max(1, raw_episode_est_bytes), 6),
                "derived_to_raw_ratio": round(full_copy_derived_bytes / max(1, raw_episode_est_bytes), 4),
                "parent_link_verified": False,
            },
            "cost": {
                "total_wall_sec": round(total_wall_sec, 3),
                "startup_enum_sec": round(startup_enum_sec, 4),
                "feature_extract_sec": round(feature_extract_sec, 3),
                "train_wall_sec": round(train_wall_sec, 3),
            },
        }
    )

    receipt_path = out_dir / "receipt_conv_ac_jepa.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[conv:ac-jepa] DONE in {total_wall_sec:.2f}s | cos JEPA={np.mean(ep_cos_jepa):.4f} "
        f"vs Pers={np.mean(ep_cos_pers):.4f} | Probe R2={r2_jepa_k4:.4f} | "
        f"derived={full_copy_derived_bytes:,} B | receipt={receipt_path}",
        flush=True,
    )
    return receipt


# ===========================================================================
# TASK 2: Conventional Flow-Matching Policy (Live LeRobot v3.0 AV1 MP4 Seek)
# ===========================================================================


def _causal_align_array(
    data: np.ndarray,
    src_ts_ns: np.ndarray,
    target_ts_ns: np.ndarray,
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """Causal nearest-past alignment (src_ts <= target_ts) + count raw future leaks."""
    n_min = min(len(src_ts_ns), len(target_ts_ns))
    raw_future_leaks = int(np.sum(src_ts_ns[:n_min] > target_ts_ns[:n_min]))
    idx = np.searchsorted(src_ts_ns, target_ts_ns, side="right").astype(np.int64) - 1
    valid = idx >= 0
    out = np.full(data.shape, fill_value, dtype=np.float32)
    if np.any(valid):
        out[valid] = data[idx[valid]]
    return out, raw_future_leaks


def _preprocess_frame_conv(frame_u8: np.ndarray, img_size: int) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(frame_u8)).permute(2, 0, 1).float() / 255.0
    if t.shape[1] != img_size or t.shape[2] != img_size:
        t = F.interpolate(t.unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False).squeeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    return (t - mean) / std


def _flow_worker_init_fn(_worker_id: int) -> None:
    """Keep PyTorch intra-op threads at 1 inside spawned PyAV decode workers to prevent oversubscription."""
    torch.set_num_threads(1)


class ConventionalLeRobotFlowDataset(Dataset):
    """Fork-safe PyTorch Dataset performing live random-timestamp seeks into LeRobot v3.0 AV1 MP4 chunks.

    Uses the EXACT SAME per-sample RNG draw formula as `FlowPolicyWPackDataset.__getitem__` so
    sampled `(ep_id, t)` windows are 100% apples-to-apples given matched `(seed, num_workers)`.
    """

    def __init__(
        self,
        ep_cache: Dict[str, Dict[str, Any]],
        ep_ids: Sequence[str],
        cams: Sequence[str],
        fps: float,
        chunk_horizon: int,
        state_mean: np.ndarray,
        state_std: np.ndarray,
        action_mean: np.ndarray,
        action_std: np.ndarray,
        img_size: int = 224,
        samples_per_epoch: int = 4096,
        seed: int = 42,
        max_open_handles: int = 64,
    ) -> None:
        super().__init__()
        self.ep_cache = ep_cache
        self.ep_ids = [eid for eid in ep_ids if int(ep_cache[eid]["T"]) >= 2]
        self.cams = tuple(cams)
        self.fps = float(fps)
        self.chunk_horizon = int(chunk_horizon)
        self.state_mean = state_mean.astype(np.float32)
        self.state_std = state_std.astype(np.float32)
        self.action_mean = action_mean.astype(np.float32)
        self.action_std = action_std.astype(np.float32)
        self.img_size = int(img_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        self.ep_lengths = np.array([int(ep_cache[eid]["T"]) for eid in self.ep_ids], dtype=np.int64)
        self.ep_probs = self.ep_lengths / float(np.sum(self.ep_lengths))
        self.seeker = ForkSafePyAVRandomSeeker(max_open_handles=max_open_handles)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = int(worker_info.id) if worker_info is not None else 0
        rng = np.random.default_rng((self.seed * 1_000_003 + worker_id * 997 + idx * 31) & 0xFFFFFFFF)
        ep_idx = int(rng.choice(len(self.ep_ids), p=self.ep_probs))
        ep_id = self.ep_ids[ep_idx]
        rec = self.ep_cache[ep_id]
        T = int(rec["T"])
        t = int(rng.integers(0, T))

        imgs: List[torch.Tensor] = []
        t_seek0 = time.perf_counter()
        frames_decoded_total = 0
        for cam in self.cams:
            vmeta = rec["videos"][cam]
            target_ts = float(vmeta["from_timestamp"]) + float(t) / self.fps
            if vmeta.get("to_timestamp") is not None:
                target_ts = min(target_ts, max(float(vmeta["from_timestamp"]), float(vmeta["to_timestamp"]) - 0.5 / self.fps))
            frame_rgb, n_dec = self.seeker.read_frame_at_timestamp(vmeta["mp4_path"], target_ts, self.fps)
            frames_decoded_total += n_dec
            imgs.append(_preprocess_frame_conv(frame_rgb, self.img_size))
        seek_ms = (time.perf_counter() - t_seek0) * 1000.0
        images = torch.stack(imgs, dim=0)

        state = (rec["state"][t] - self.state_mean) / self.state_std
        H = self.chunk_horizon
        act_raw = rec["action"]
        D_a = act_raw.shape[1]
        chunk = np.zeros((H, D_a), dtype=np.float32)
        valid = np.zeros((H,), dtype=np.float32)
        end_t = min(T, t + H)
        span = end_t - t
        chunk[:span] = act_raw[t:end_t]
        if span < H:
            chunk[span:] = act_raw[end_t - 1]
        valid[:span] = 1.0
        chunk_norm = (chunk - self.action_mean) / self.action_std

        return {
            "images": images,
            "state": torch.from_numpy(state),
            "action_chunk": torch.from_numpy(chunk_norm),
            "valid_mask": torch.from_numpy(valid),
            "seek_decode_ms": torch.tensor(seek_ms, dtype=torch.float32),
            "frames_decoded": torch.tensor(frames_decoded_total, dtype=torch.int32),
        }


def run_conv_flow_policy(args: argparse.Namespace) -> Dict[str, Any]:
    t_run_start = time.monotonic()
    _seed_everything(args.seed)

    fp_mod = _load_sibling_module("_wshard_train_flow_policy", "02_flow_policy/train_flow_policy.py")
    FlowActionChunkPolicy = fp_mod.FlowActionChunkPolicy
    evaluate_simple_baselines = fp_mod.evaluate_simple_baselines
    evaluate_policy_on_heldout = fp_mod.evaluate_policy_on_heldout
    _extract_ci_bounds = fp_mod._extract_ci_bounds

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cams_3 = ("cam_high", "cam_left_wrist", "cam_right_wrist")

    if args.smoke:
        device = torch.device("cpu")
        use_bf16 = False
        steps = min(args.steps if args.steps is not None else 60, 60)
        batch_size = min(args.batch_size if args.batch_size is not None else 8, 8)
        lr = max(float(args.lr if args.lr is not None else 1e-3), 1e-3)
        num_workers = int(args.num_workers) if args.num_workers is not None else 0
        img_size = 64
        d_model = 64
        n_heads = 4
        n_layers = 2
        eval_windows_per_ep = 4
        overlay_n = 2
        n_boot = 1000
        max_episodes = args.max_episodes or 12
        raw_dir = (
            Path(args.raw_dir).resolve()
            if args.raw_dir is not None and Path(args.raw_dir).exists()
            else _build_smoke_raw_xvla(out_dir / "smoke_raw_xvla", num_episodes=12, T=44)
        )
    else:
        device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        steps = int(args.steps if args.steps is not None else 1500)
        batch_size = int(args.batch_size if args.batch_size is not None else 64)
        lr = float(args.lr if args.lr is not None else 3e-4)
        num_workers = int(args.num_workers) if args.num_workers is not None else 8
        img_size = int(args.img_size)
        d_model = 256
        n_heads = 4
        n_layers = 4
        eval_windows_per_ep = int(args.eval_windows_per_ep)
        overlay_n = int(args.eval_overlay_count)
        n_boot = 10000
        max_episodes = args.max_episodes if args.max_episodes is not None else 500
        if args.raw_dir is None or not Path(args.raw_dir).exists():
            raise FileNotFoundError(f"--raw-dir is required for --task flow_policy; got {args.raw_dir}")
        raw_dir = Path(args.raw_dir).resolve()

    instrument = get_instrument_metadata()

    # -----------------------------------------------------------------------
    # Stage 0: Startup enumeration of LeRobot v3.0 Parquet + multi-ep AV1 MP4s
    # -----------------------------------------------------------------------
    t_enum0 = time.perf_counter()
    fps, ep_tbl, meta_files = _read_lerobot_episodes_meta(raw_dir)
    n_total_rows = int(ep_tbl.num_rows)
    n_avail = n_total_rows if (max_episodes <= 0) else min(int(max_episodes), n_total_rows)
    quarantine_path = _resolve_quarantine_path(args.quarantine_json, raw_dir, "xvla_soft_fold", args.smoke)
    quarantined_ids = _load_quarantine_ids(quarantine_path)

    ep_descriptors: List[Dict[str, Any]] = []
    used_parquet_files: set[Path] = set()
    used_video_files: set[Path] = set()
    video_chunk_total_frames: Dict[Path, int] = {}
    parquet_chunk_total_frames: Dict[Path, int] = {}

    # Compute exact full-chunk frame counts across ALL rows in ep_tbl (not just range(n_avail))
    for i in range(n_total_rows):
        length = int(ep_tbl["length"][i].as_py())
        d_chunk = int(ep_tbl["data/chunk_index"][i].as_py())
        d_file = int(ep_tbl["data/file_index"][i].as_py())
        pq_path = raw_dir / "data" / f"chunk-{d_chunk:03d}" / f"file-{d_file:03d}.parquet"
        parquet_chunk_total_frames[pq_path] = parquet_chunk_total_frames.get(pq_path, 0) + length
        for cam in cams_3:
            pfx = f"videos/observation.images.{cam}"
            vc = int(ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(ep_tbl[f"{pfx}/file_index"][i].as_py())
            mp_path = raw_dir / "videos" / f"observation.images.{cam}" / f"chunk-{vc:03d}" / f"file-{vf:03d}.mp4"
            video_chunk_total_frames[mp_path] = video_chunk_total_frames.get(mp_path, 0) + length

    for i in range(n_avail):
        ep_idx = int(ep_tbl["episode_index"][i].as_py())
        length = int(ep_tbl["length"][i].as_py())
        eid = f"xvla_soft_fold_ep_{ep_idx:06d}"
        d_chunk = int(ep_tbl["data/chunk_index"][i].as_py())
        d_file = int(ep_tbl["data/file_index"][i].as_py())
        pq_path = raw_dir / "data" / f"chunk-{d_chunk:03d}" / f"file-{d_file:03d}.parquet"
        if not pq_path.is_file():
            continue

        vids: Dict[str, Dict[str, Any]] = {}
        missing_cam = False
        for cam in cams_3:
            pfx = f"videos/observation.images.{cam}"
            vc = int(ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(ep_tbl[f"{pfx}/file_index"][i].as_py())
            vfrom = float(ep_tbl[f"{pfx}/from_timestamp"][i].as_py())
            vto = float(ep_tbl[f"{pfx}/to_timestamp"][i].as_py())
            mp4_path = raw_dir / "videos" / f"observation.images.{cam}" / f"chunk-{vc:03d}" / f"file-{vf:03d}.mp4"
            if not mp4_path.is_file():
                missing_cam = True
                break
            vids[cam] = {
                "mp4_path": mp4_path,
                "chunk_index": vc,
                "file_index": vf,
                "from_timestamp": vfrom,
                "to_timestamp": vto,
            }
        if missing_cam:
            continue

        used_parquet_files.add(pq_path)
        for cam in cams_3:
            mp = vids[cam]["mp4_path"]
            used_video_files.add(mp)

        if eid in quarantined_ids or length < 2:
            continue

        ep_descriptors.append(
            {
                "ep_id": eid,
                "episode_index": ep_idx,
                "length": length,
                "pq_path": pq_path,
                "videos": vids,
            }
        )

    raw_meta_bytes = sum(p.stat().st_size for p in meta_files if p.is_file())
    raw_parquet_bytes = sum(p.stat().st_size for p in used_parquet_files if p.is_file())
    raw_video_bytes = sum(p.stat().st_size for p in used_video_files if p.is_file())
    raw_storage_bytes = raw_meta_bytes + raw_parquet_bytes + raw_video_bytes
    startup_enum_sec = time.perf_counter() - t_enum0

    if len(ep_descriptors) < 2:
        raise RuntimeError(f"Need >= 2 valid XVLA episodes in {raw_dir}, found {len(ep_descriptors)}")

    ep_desc_by_id = {d["ep_id"]: d for d in ep_descriptors}
    usable_ids = [d["ep_id"] for d in ep_descriptors]
    train_ids, val_ids = deterministic_episode_split(usable_ids, val_frac=0.10)
    val_ids_eval = val_ids[: args.eval_episodes] if (not args.smoke and len(val_ids) > args.eval_episodes) else list(val_ids)

    print(
        f"[conv:flow-policy] Enumerated {len(usable_ids)} eps in {startup_enum_sec:.3f}s "
        f"(train={len(train_ids)}, val_eval={len(val_ids_eval)}, raw={raw_storage_bytes / (1024**3):.2f} GB, "
        f"mp4_chunks={len(used_video_files)})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 1: Load Numeric Proprio & Action from Raw Parquet + Audit Causal Skew
    # -----------------------------------------------------------------------
    t_pq0 = time.perf_counter()
    causal_align = not bool(args.no_causal_align)
    needed_ids = set(train_ids + val_ids_eval)
    by_pq: Dict[Path, List[Dict[str, Any]]] = {}
    for d in ep_descriptors:
        if d["ep_id"] in needed_ids:
            by_pq.setdefault(d["pq_path"], []).append(d)

    ep_cache: Dict[str, Dict[str, Any]] = {}
    raw_future_leaks_total = 0
    raw_timesteps_checked = 0

    for pq_path, rows in sorted(by_pq.items()):
        tbl = pq.read_table(str(pq_path))
        ep_col = tbl["episode_index"].to_numpy(zero_copy_only=False)
        for d in rows:
            eid = d["ep_id"]
            ep_idx = int(d["episode_index"])
            pos = np.flatnonzero(ep_col == ep_idx)
            if len(pos) < 2:
                continue
            sub = tbl.take(pos)
            T = int(sub.num_rows)
            nominal_ns = np.round(np.arange(T, dtype=np.float64) * (1e9 / fps)).astype(np.int64)
            raw_global_s = (
                _extract_1d_col(sub, "time_stamp", np.float64, T, default=np.nan)
                if "time_stamp" in sub.column_names
                else (
                    _extract_1d_col(sub, "timestamp", np.float64, T, default=np.nan)
                    if "timestamp" in sub.column_names
                    else None
                )
            )
            ep_ts_ns, _ = _sanitize_monotonic_ns(raw_global_s, T, nominal_ns)

            state_raw = _extract_2d_col(sub, "observation.state", 96, T)
            ts_eef_left, _ = _sanitize_monotonic_ns(state_raw[:, 50], T, ep_ts_ns)
            ts_eef_right, _ = _sanitize_monotonic_ns(state_raw[:, 51], T, ep_ts_ns)
            ts_qpos_left, _ = _sanitize_monotonic_ns(state_raw[:, 94], T, ep_ts_ns)
            ts_qpos_right, _ = _sanitize_monotonic_ns(state_raw[:, 95], T, ep_ts_ns)

            eef_left = state_raw[:, 30:40].copy()
            eef_right = state_raw[:, 40:50].copy()
            qpos_left = state_raw[:, 52:59].copy()
            qpos_right = state_raw[:, 59:66].copy()
            qvel = state_raw[:, 66:80].copy()
            effort = state_raw[:, 80:94].copy()

            # Always measure raw Parquet future-timestamp leaks across all 4 hardware arm clocks
            al_el, lk_el = _causal_align_array(eef_left, ts_eef_left, ep_ts_ns)
            al_er, lk_er = _causal_align_array(eef_right, ts_eef_right, ep_ts_ns)
            al_ql, lk_ql = _causal_align_array(qpos_left, ts_qpos_left, ep_ts_ns)
            al_qr, lk_qr = _causal_align_array(qpos_right, ts_qpos_right, ep_ts_ns)
            raw_future_leaks_total += lk_el + lk_er + lk_ql + lk_qr
            raw_timesteps_checked += 4 * T

            if args.state_mode == "92d":
                state_kin = _sanitize_xvla_state_92d(state_raw)
                if causal_align:
                    # Causally align per-arm slices inside the 92D vector (cols 30:50 -> eef6d, 50:64 -> qpos after stripping 50,51)
                    state_kin[:, 30:40] = al_el
                    state_kin[:, 40:50] = al_er
                    state_kin[:, 50:57] = al_ql
                    state_kin[:, 57:64] = al_qr
                state = state_kin
            else:
                # Exact matched 62D layout matching `train_flow_policy.py` (`eef_left, eef_right, qpos_left, qpos_right, qvel, effort`)
                if causal_align:
                    state = np.concatenate([al_el, al_er, al_ql, al_qr, qvel, effort], axis=-1)
                else:
                    state = np.concatenate([eef_left, eef_right, qpos_left, qpos_right, qvel, effort], axis=-1)

            state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            act = np.nan_to_num(_extract_2d_col(sub, "action", 14, T), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            ep_cache[eid] = {
                "state": state,
                "action": act,
                "T": T,
                "videos": d["videos"],
                "pq_path": d["pq_path"],
            }

    parquet_load_sec = time.perf_counter() - t_pq0
    train_ids = [eid for eid in train_ids if eid in ep_cache]
    val_ids_eval = [eid for eid in val_ids_eval if eid in ep_cache]
    if len(train_ids) < 1 or len(val_ids_eval) < 1:
        raise RuntimeError(
            f"Insufficient XVLA episodes after Parquet load: train={len(train_ids)}, val_eval={len(val_ids_eval)}"
        )
    state_dim = int(ep_cache[train_ids[0]]["state"].shape[1])
    action_dim = int(ep_cache[train_ids[0]]["action"].shape[1])

    # Zero-handicap PyAV handle LRU: keep every used MP4 chunk cached per worker (0% LRU thrash)
    max_open_handles = max(64, len(used_video_files) + 8)

    # Train-only normalization stats (exact match to train_flow_policy.py)
    train_states = np.concatenate([ep_cache[e]["state"] for e in train_ids], axis=0)
    train_actions = np.concatenate([ep_cache[e]["action"] for e in train_ids], axis=0)
    state_mean = np.mean(train_states, axis=0).astype(np.float32)
    state_std = np.maximum(np.std(train_states, axis=0), 1e-4).astype(np.float32)
    action_mean = np.mean(train_actions, axis=0).astype(np.float32)
    action_std = np.maximum(np.std(train_actions, axis=0), 1e-4).astype(np.float32)

    # -----------------------------------------------------------------------
    # Stage 2: Random-Seek Micro-Probe (20 random draws x 3 cams matching train_flow_policy.py)
    # -----------------------------------------------------------------------
    rng_probe = np.random.default_rng(args.seed)
    probe_seeker = ForkSafePyAVRandomSeeker(max_open_handles=max_open_handles)
    probe_lat_ms: List[float] = []
    probe_frames_dec: List[int] = []
    try:
        for _ in range(min(20, len(train_ids) * 2)):
            pe = train_ids[int(rng_probe.integers(0, len(train_ids)))]
            pt = int(rng_probe.integers(0, ep_cache[pe]["T"]))
            for cam in cams_3:
                vm = ep_cache[pe]["videos"][cam]
                ts_s = float(vm["from_timestamp"]) + float(pt) / fps
                if vm.get("to_timestamp") is not None:
                    ts_s = min(ts_s, max(float(vm["from_timestamp"]), float(vm["to_timestamp"]) - 0.5 / fps))
                t_s0 = time.perf_counter()
                _, n_dec = probe_seeker.read_frame_at_timestamp(vm["mp4_path"], ts_s, fps)
                probe_lat_ms.append((time.perf_counter() - t_s0) * 1000.0)
                probe_frames_dec.append(n_dec)
    finally:
        probe_seeker.close()

    seek_probe_telemetry = {
        "probe_calls": len(probe_lat_ms),
        "avg_seek_decode_ms": round(float(np.mean(probe_lat_ms)), 3) if probe_lat_ms else 0.0,
        "p50_seek_decode_ms": round(float(np.median(probe_lat_ms)), 3) if probe_lat_ms else 0.0,
        "p95_seek_decode_ms": round(float(np.percentile(probe_lat_ms, 95)), 3) if probe_lat_ms else 0.0,
        "frames_decoded_per_seek_mean": round(float(np.mean(probe_frames_dec)), 2) if probe_frames_dec else 0.0,
        "frames_decoded_per_seek_p95": round(float(np.percentile(probe_frames_dec, 95)), 2) if probe_frames_dec else 0.0,
    }
    print(
        f"[conv:flow-policy] PyAV random-seek probe ({len(probe_lat_ms)} calls): "
        f"avg={seek_probe_telemetry['avg_seek_decode_ms']:.2f}ms/cam, "
        f"p95={seek_probe_telemetry['p95_seek_decode_ms']:.2f}ms/cam, "
        f"frames_decoded/seek={seek_probe_telemetry['frames_decoded_per_seek_mean']:.1f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 3: Live Random-Seek Training (Exact FlowActionChunkPolicy, Steps, Batch, Workers)
    # -----------------------------------------------------------------------
    samples_per_epoch = max(steps * batch_size, batch_size * 4)
    ds_3cam = ConventionalLeRobotFlowDataset(
        ep_cache=ep_cache,
        ep_ids=train_ids,
        cams=cams_3,
        fps=fps,
        chunk_horizon=int(args.chunk_horizon),
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        img_size=img_size,
        samples_per_epoch=samples_per_epoch,
        seed=args.seed,
        max_open_handles=max_open_handles,
    )

    _seed_everything(args.seed)
    model = FlowActionChunkPolicy(
        num_cams=len(cams_3),
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_horizon=int(args.chunk_horizon),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        vision_backbone=args.vision_backbone,
        smoke=args.smoke,
        mode="flow",
    ).to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(args.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    loader = DataLoader(
        ds_3cam,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=(num_workers > 0),
        multiprocessing_context="spawn" if num_workers > 0 else None,
        worker_init_fn=_flow_worker_init_fn if num_workers > 0 else None,
    )

    losses: List[float] = []
    data_wait_ms: List[float] = []
    step_ms: List[float] = []
    sample_seek_ms_sum = 0.0
    sample_seek_count = 0
    sample_frames_dec_sum = 0

    _reset_gpu_peak_mem(device)
    t_train0 = time.perf_counter()
    step = 0
    total_samples = 0

    while step < steps:
        t_iter = time.perf_counter()
        for batch in loader:
            if step >= steps:
                break
            t_got = time.perf_counter()
            data_wait_ms.append((t_got - t_iter) * 1000.0)

            s_ms = batch["seek_decode_ms"]
            f_dec = batch["frames_decoded"]
            sample_seek_ms_sum += float(s_ms.sum().item())
            sample_seek_count += int(s_ms.numel())
            sample_frames_dec_sum += int(f_dec.sum().item())

            images = batch["images"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            a1 = batch["action_chunk"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True)
            total_samples += int(images.shape[0])

            opt.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if (use_bf16 and device.type == "cuda")
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                loss = model.compute_loss(images, state, a1, valid)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()

            t_done = time.perf_counter()
            step_ms.append((t_done - t_got) * 1000.0)
            losses.append(float(loss.detach().cpu().item()))
            step += 1

            if step == 1 or step % max(steps // 5, 1) == 0 or step == steps:
                recent = float(np.mean(losses[-min(20, len(losses)) :]))
                print(
                    f"[conv:flow-3cam] step {step}/{steps} | loss={recent:.5f} | "
                    f"data_wait={np.median(data_wait_ms):.1f}ms | step={np.median(step_ms):.1f}ms",
                    flush=True,
                )
            t_iter = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_wall_sec = time.perf_counter() - t_train0
    peak_vram_mb = _peak_gpu_vram_mb(device)
    loader_wait_sec = float(np.sum(data_wait_ms)) / 1000.0
    loader_wait_pct = 100.0 * loader_wait_sec / max(train_wall_sec, 1e-6)
    samples_per_sec = float(total_samples) / max(train_wall_sec, 1e-6)
    avg_seek_decode_ms_3cam = sample_seek_ms_sum / max(1, sample_seek_count)
    avg_seek_decode_ms_per_cam = avg_seek_decode_ms_3cam / float(len(cams_3))
    ds_3cam.seeker.close()

    ckpt_path = out_dir / "conv_flow_policy_3cam.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    # -----------------------------------------------------------------------
    # Stage 4: Held-Out Evaluation (Exact Same Windows & Protocol as train_flow_policy.py)
    # -----------------------------------------------------------------------
    eval_windows: List[Tuple[str, int]] = []
    for eid in val_ids_eval:
        T = int(ep_cache[eid]["T"])
        max_t = max(T - int(args.chunk_horizon), 1)
        ts = np.linspace(1 if max_t > 1 else 0, max_t - 1, min(eval_windows_per_ep, max_t), dtype=int)
        for t in np.unique(ts):
            eval_windows.append((eid, int(t)))

    simple_b = evaluate_simple_baselines(ep_cache, eval_windows, int(args.chunk_horizon), action_mean)

    # Materialize eval windows once via conventional PyAV seeker
    t_mat0 = time.perf_counter()
    eval_seeker = ForkSafePyAVRandomSeeker(max_open_handles=max_open_handles)
    cam_lists: Dict[str, List[torch.Tensor]] = {c: [] for c in cams_3}
    st_list: List[np.ndarray] = []
    gt_list: List[np.ndarray] = []
    valid_list: List[np.ndarray] = []
    try:
        for eid, t in eval_windows:
            rec = ep_cache[eid]
            T = int(rec["T"])
            for cam in cams_3:
                vm = rec["videos"][cam]
                ts_s = float(vm["from_timestamp"]) + float(t) / fps
                if vm.get("to_timestamp") is not None:
                    ts_s = min(ts_s, max(float(vm["from_timestamp"]), float(vm["to_timestamp"]) - 0.5 / fps))
                fr_rgb, _ = eval_seeker.read_frame_at_timestamp(vm["mp4_path"], ts_s, fps)
                cam_lists[cam].append(_preprocess_frame_conv(fr_rgb, img_size))
            st_list.append((rec["state"][t] - state_mean) / state_std)
            act_raw = rec["action"]
            D_a = act_raw.shape[1]
            gt = np.zeros((int(args.chunk_horizon), D_a), dtype=np.float32)
            vm_arr = np.zeros((int(args.chunk_horizon),), dtype=np.float32)
            end_t = min(T, t + int(args.chunk_horizon))
            span = end_t - t
            gt[:span] = act_raw[t:end_t]
            if span < int(args.chunk_horizon):
                gt[span:] = act_raw[end_t - 1]
            vm_arr[:span] = 1.0
            gt_list.append(gt)
            valid_list.append(vm_arr)
    finally:
        eval_seeker.close()
    eval_materialize_sec = time.perf_counter() - t_mat0

    preloaded_eval = {
        "cam_imgs": {c: torch.stack(fs, dim=0) for c, fs in cam_lists.items()},
        "states": torch.from_numpy(np.stack(st_list, axis=0)),
        "gts": gt_list,
        "valids": valid_list,
    }

    eval_s1 = evaluate_policy_on_heldout(
        model=model,
        reader=None,
        ep_cache=ep_cache,
        eval_windows=eval_windows,
        cams=cams_3,
        chunk_horizon=int(args.chunk_horizon),
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        img_size=img_size,
        device=device,
        use_bf16=use_bf16,
        ode_steps=1,
        n_draws=1,
        seed=args.seed + 1,
        preloaded_eval=preloaded_eval,
    )
    eval_s4 = evaluate_policy_on_heldout(
        model=model,
        reader=None,
        ep_cache=ep_cache,
        eval_windows=eval_windows,
        cams=cams_3,
        chunk_horizon=int(args.chunk_horizon),
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        img_size=img_size,
        device=device,
        use_bf16=use_bf16,
        ode_steps=4,
        n_draws=1,
        seed=args.seed + 4,
        preloaded_eval=preloaded_eval,
    )
    eval_s10 = evaluate_policy_on_heldout(
        model=model,
        reader=None,
        ep_cache=ep_cache,
        eval_windows=eval_windows,
        cams=cams_3,
        chunk_horizon=int(args.chunk_horizon),
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        img_size=img_size,
        device=device,
        use_bf16=use_bf16,
        ode_steps=10,
        n_draws=8,
        seed=args.seed + 10,
        preloaded_eval=preloaded_eval,
    )
    del preloaded_eval

    ci_vs_pers_ratio = paired_bootstrap_ci(
        eval_s10["ep_mse"], simple_b["persistence"]["ep_mse"], n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="ratio"
    )
    ci_vs_mean_ratio = paired_bootstrap_ci(
        eval_s10["ep_mse"], simple_b["mean_action"]["ep_mse"], n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="ratio"
    )
    ci_s10_vs_s1 = paired_bootstrap_ci(
        eval_s10["ep_mse"], eval_s1["ep_mse"], n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff"
    )
    ci_s10_vs_s4 = paired_bootstrap_ci(
        eval_s10["ep_mse"], eval_s4["ep_mse"], n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff"
    )

    # -----------------------------------------------------------------------
    # Stage 5: Conventional Full-Copy Derived Output Cost (10 eval episodes)
    # -----------------------------------------------------------------------
    derived_dir = out_dir / "conventional_derived_outputs"
    derived_dir.mkdir(parents=True, exist_ok=True)
    ov_ep_ids = val_ids_eval[: min(overlay_n, len(val_ids_eval))]

    derived_parquet_bytes = 0
    derived_omen_only_parquet_bytes = 0
    derived_video_copy_bytes = 0
    raw_episode_est_bytes = 0
    derived_file_count = 0

    ov_readers = {c: _SequentialChunkVideoReader() for c in cams_3}
    gen = torch.Generator(device=device)
    gen.manual_seed(777)
    model.eval()
    try:
        with torch.no_grad():
            for eid in ov_ep_ids:
                rec = ep_cache[eid]
                T = int(rec["T"])
                D_a = int(rec["action"].shape[1])

                # Decode full episode frames once for both rollout & standalone MP4 copy
                cam_frames_map: Dict[str, np.ndarray] = {}
                for cam in cams_3:
                    vm = rec["videos"][cam]
                    mp_src = vm["mp4_path"]
                    raw_episode_est_bytes += int(
                        round(mp_src.stat().st_size * (T / max(1, video_chunk_total_frames.get(mp_src, T))))
                    )
                    fr = ov_readers[cam].read_episode_frames(
                        mp_src, vm["from_timestamp"], T, fps, to_ts_s=vm["to_timestamp"]
                    )
                    cam_frames_map[cam] = fr
                    mp_out = derived_dir / f"{eid}_{cam}.mp4"
                    derived_video_copy_bytes += _write_mp4_from_frames(
                        fr, mp_out, fps=fps, gop_size=10, crf=23, preset="ultrafast" if args.smoke else "veryfast"
                    )
                    derived_file_count += 1

                raw_episode_est_bytes += int(
                    round(rec["pq_path"].stat().st_size * (T / max(1, parquet_chunk_total_frames.get(rec["pq_path"], T))))
                )

                pred_full = np.zeros((T, D_a), dtype=np.float32)
                std_full = np.zeros((T, D_a), dtype=np.float32)
                starts = list(range(0, T, int(args.chunk_horizon)))
                for s0 in range(0, len(starts), 16):
                    batch_starts = starts[s0 : s0 + 16]
                    imgs_b = [
                        torch.stack([_preprocess_frame_conv(cam_frames_map[c][t], img_size) for c in cams_3], dim=0)
                        for t in batch_starts
                    ]
                    st_b = [(rec["state"][t] - state_mean) / state_std for t in batch_starts]
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if (use_bf16 and device.type == "cuda")
                        else torch.autocast(device_type="cpu", enabled=False)
                    )
                    with amp_ctx:
                        draws_norm = model.sample_chunk(
                            torch.stack(imgs_b, dim=0).to(device),
                            torch.from_numpy(np.stack(st_b, axis=0)).to(device),
                            n_steps=10,
                            n_draws=8,
                            generator=gen,
                        )
                    draws = (
                        draws_norm.float().cpu().numpy() * action_std[None, None, None, :]
                        + action_mean[None, None, None, :]
                    )
                    pm, ps = np.mean(draws, axis=1), np.std(draws, axis=1)
                    for bi, t in enumerate(batch_starts):
                        end_t = min(T, t + int(args.chunk_horizon))
                        span = end_t - t
                        pred_full[t:end_t] = pm[bi, :span]
                        std_full[t:end_t] = ps[bi, :span]

                # Typed PyArrow FixedSizeListArray Parquet (zero float64 .tolist() bloat)
                pa_omen_flow = _np_2d_to_pa_fixed_size_list(pred_full, pa.float32())
                pa_uncert_flow = _np_2d_to_pa_fixed_size_list(std_full, pa.float32())

                pq_out = derived_dir / f"{eid}_derived.parquet"
                pq.write_table(
                    pa.table(
                        {
                            "state": _np_2d_to_pa_fixed_size_list(rec["state"], pa.float32()),
                            "action": _np_2d_to_pa_fixed_size_list(rec["action"], pa.float32()),
                            "omen_flow_act_v1": pa_omen_flow,
                            "uncert_flow_act_std": pa_uncert_flow,
                        }
                    ),
                    str(pq_out),
                    compression="zstd",
                )
                derived_parquet_bytes += int(pq_out.stat().st_size)
                derived_file_count += 1

                # Omen-only Parquet sidecar (without duplicating state/action; fair apples-to-apples vs overlay)
                pq_omen_out = derived_dir / f"{eid}_omen_only.parquet"
                pq.write_table(
                    pa.table(
                        {
                            "omen_flow_act_v1": pa_omen_flow,
                            "uncert_flow_act_std": pa_uncert_flow,
                        }
                    ),
                    str(pq_omen_out),
                    compression="zstd",
                )
                derived_omen_only_parquet_bytes += int(pq_omen_out.stat().st_size)
    finally:
        for r in ov_readers.values():
            r.close()

    full_copy_derived_bytes = derived_parquet_bytes + derived_video_copy_bytes
    total_wall_sec = time.monotonic() - t_run_start

    receipt = json_sanitize(
        {
            "schema": "omen.conv_baseline_receipt.v1",
            "task": "flow_policy",
            "format_stack": "lerobot_v3_parquet_av1_mp4_live_seek",
            "smoke": bool(args.smoke),
            "instrument": instrument,
            "config": {
                "raw_dir": str(raw_dir),
                "cams": list(cams_3),
                "state_mode": args.state_mode,
                "state_dim": state_dim,
                "action_dim": action_dim,
                "causal_aligned": causal_align,
                "chunk_horizon": int(args.chunk_horizon),
                "d_model": d_model,
                "n_heads": n_heads,
                "n_layers": n_layers,
                "vision_backbone": args.vision_backbone if not args.smoke else "tiny_cnn",
                "img_size": img_size,
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": float(args.weight_decay),
                "num_workers": num_workers,
                "max_open_handles": int(max_open_handles),
                "device": str(device),
                "bf16": use_bf16,
                "seed": args.seed,
                "quarantine_json": str(quarantine_path) if quarantine_path else None,
            },
            "dataset": {
                "episodes_usable": len(usable_ids),
                "episodes_train": len(train_ids),
                "episodes_eval": len(val_ids_eval),
                "eval_windows": len(eval_windows),
                "parquet_files_used": len(used_parquet_files),
                "mp4_files_used": len(used_video_files),
                "startup_enum_sec": round(startup_enum_sec, 4),
                "parquet_load_sec": round(parquet_load_sec, 4),
                "raw_storage_bytes": int(raw_storage_bytes),
                "raw_meta_bytes": int(raw_meta_bytes),
                "raw_parquet_bytes": int(raw_parquet_bytes),
                "raw_video_bytes": int(raw_video_bytes),
                "raw_parquet_future_timestamp_leaks": int(raw_future_leaks_total),
                "raw_parquet_arm_timesteps_checked": int(raw_timesteps_checked),
                "raw_parquet_future_leak_pct": round(100.0 * raw_future_leaks_total / max(1, raw_timesteps_checked), 3),
            },
            "live_streaming_io": {
                "seek_probe": seek_probe_telemetry,
                "train_wall_sec": round(train_wall_sec, 3),
                "loader_wait_sec": round(loader_wait_sec, 3),
                "loader_wait_pct": round(loader_wait_pct, 2),
                "data_wait_ms_median": round(float(np.median(data_wait_ms)), 3) if data_wait_ms else 0.0,
                "data_wait_ms_p95": round(float(np.percentile(data_wait_ms, 95)), 3) if data_wait_ms else 0.0,
                "step_ms_median": round(float(np.median(step_ms)), 3) if step_ms else 0.0,
                "samples_per_sec": round(samples_per_sec, 2),
                "avg_seek_decode_ms": round(avg_seek_decode_ms_per_cam, 3),
                "avg_seek_decode_ms_3cam": round(avg_seek_decode_ms_3cam, 3),
                "avg_frames_decoded_per_sample_3cam": round(sample_frames_dec_sum / max(1, sample_seek_count), 2),
                "eval_materialize_sec": round(eval_materialize_sec, 3),
            },
            "training": {
                "steps": step,
                "total_samples": total_samples,
                "train_wall_sec": round(train_wall_sec, 3),
                "initial_loss": round(float(losses[0]), 6) if losses else None,
                "final_loss": round(float(np.mean(losses[-min(20, len(losses)) :])), 6) if losses else None,
                "peak_gpu_vram_mb": peak_vram_mb,
            },
            "metrics": {
                "primary": {
                    "flow_3cam_s10": {
                        "mse": eval_s10["mse_mean"],
                        "l1": eval_s10["l1_mean"],
                        "jerk": eval_s10["jerk_mean"],
                        "latency_ms_per_chunk": eval_s10["latency_ms_per_chunk"],
                        "dispersion_spearman_rho": float(eval_s10.get("dispersion_spearman_rho", 0.0)),
                        "dispersion_spearman_p": float(eval_s10.get("dispersion_spearman_p", 1.0)),
                        "dispersion_mean_std": float(eval_s10.get("dispersion_mean_std", 0.0)),
                    },
                    "flow_3cam_s4": {
                        "mse": eval_s4["mse_mean"],
                        "l1": eval_s4["l1_mean"],
                        "jerk": eval_s4["jerk_mean"],
                        "latency_ms_per_chunk": eval_s4["latency_ms_per_chunk"],
                    },
                    "flow_3cam_s1": {
                        "mse": eval_s1["mse_mean"],
                        "l1": eval_s1["l1_mean"],
                        "jerk": eval_s1["jerk_mean"],
                        "latency_ms_per_chunk": eval_s1["latency_ms_per_chunk"],
                    },
                    "persistence": {
                        "mse": simple_b["persistence"]["mse_mean"],
                        "l1": simple_b["persistence"]["l1_mean"],
                        "gt_jerk": simple_b["persistence"]["gt_jerk_mean"],
                    },
                    "mean_action": {
                        "mse": simple_b["mean_action"]["mse_mean"],
                        "l1": simple_b["mean_action"]["l1_mean"],
                    },
                },
                "ci90": {
                    "flow_vs_persistence_ratio": ci_vs_pers_ratio,
                    "flow_vs_mean_action_ratio": ci_vs_mean_ratio,
                    "ode_10_vs_1_diff": ci_s10_vs_s1,
                    "ode_10_vs_4_diff": ci_s10_vs_s4,
                },
            },
            "derived_output": {
                "episodes_exported": len(ov_ep_ids),
                "file_count": derived_file_count,
                "derived_omen_only_parquet_bytes": int(derived_omen_only_parquet_bytes),
                "derived_parquet_only_bytes": int(derived_parquet_bytes),
                "derived_video_copy_bytes": int(derived_video_copy_bytes),
                "derived_output_bytes": int(full_copy_derived_bytes),
                "raw_episode_est_bytes": int(raw_episode_est_bytes),
                "omen_only_to_raw_ratio": round(derived_omen_only_parquet_bytes / max(1, raw_episode_est_bytes), 6),
                "parquet_only_to_raw_ratio": round(derived_parquet_bytes / max(1, raw_episode_est_bytes), 6),
                "derived_to_raw_ratio": round(full_copy_derived_bytes / max(1, raw_episode_est_bytes), 4),
                "parent_link_verified": False,
                "parent_tamper_rejected": False,
                "offline_bundle_verified": False,
            },
            "cost": {
                "total_wall_sec": round(total_wall_sec, 3),
                "startup_enum_sec": round(startup_enum_sec, 4),
                "train_wall_sec": round(train_wall_sec, 3),
            },
        }
    )

    receipt_path = out_dir / "receipt_conv_flow_policy.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[conv:flow-policy] DONE in {total_wall_sec:.2f}s | train={train_wall_sec:.1f}s "
        f"(loader_wait={loader_wait_pct:.1f}%, {samples_per_sec:.1f} samp/s) | "
        f"Flow(10) MSE={eval_s10['mse_mean']:.5f} vs Pers={simple_b['persistence']['mse_mean']:.5f} | "
        f"receipt={receipt_path}",
        flush=True,
    )
    return receipt


# ===========================================================================
# TASK 3: Conventional VQ-LAM (Loose Raw TikTok MP4 Dir + .npy + JSON Sidecars)
# ===========================================================================


def _decode_raw_tiktok_mp4(
    mp4_path: Path,
    *,
    target_hw: Tuple[int, int],
    target_fps: float,
    max_frames: int,
) -> Tuple[np.ndarray, float]:
    """Decode a loose TikTok MP4 identically to `lerobot_v3_ingest._tiktok_worker_batch`."""
    container = av.open(str(mp4_path))
    try:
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
        raw_idx = 0
        for vf in container.decode(video=0):
            pts_s = float(vf.pts) * tb if vf.pts is not None else float(raw_idx) / avg_rate
            raw_idx += 1
            if pts_s + 1e-6 < next_sample_t:
                continue
            frames.append(vf.to_ndarray(format="rgb24"))
            next_sample_t = pts_s + dt_target - 1e-4
            if len(frames) >= max_frames:
                break

        if len(frames) < 4:
            raise RuntimeError(f"Too few decoded frames ({len(frames)} < 4)")

        arr = np.stack(frames, axis=0)
        frames.clear()
        arr = _resize_rgb_frames(arr, target_hw, center_crop=True)
        return arr, float(target_fps)
    finally:
        container.close()


@torch.no_grad()
def _encode_frames_vqlam(
    frames_u8: np.ndarray,
    encoder: nn.Module,
    img_size: int,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    """Run frozen vision encoder identically to `train_vq_lam.extract_and_cache_cwsp_features`."""
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    T = int(frames_u8.shape[0])
    chunks: List[np.ndarray] = []
    bs = 64
    for s0 in range(0, T, bs):
        fr = frames_u8[s0 : s0 + bs]
        x = torch.from_numpy(np.ascontiguousarray(fr)).permute(0, 3, 1, 2).to(device).float() / 255.0
        if x.shape[2] != img_size or x.shape[3] != img_size:
            x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
        x = (x - mean_t) / std_t
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            z = encoder(x)
        chunks.append(z.float().cpu().numpy())
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def run_conv_vq_lam(args: argparse.Namespace) -> Dict[str, Any]:
    t_run_start = time.monotonic()
    _seed_everything(args.seed)

    vq_mod = _load_sibling_module("_wshard_train_vq_lam", "03_vq_lam/train_vq_lam.py")
    VQLatentActionWorldModel = vq_mod.VQLatentActionWorldModel
    load_frozen_vision_encoder = vq_mod.load_frozen_vision_encoder
    _compute_hsv_ssim_shot_cuts = vq_mod._compute_hsv_ssim_shot_cuts
    _build_pair_arrays = vq_mod._build_pair_arrays
    train_vq_lam_arm = vq_mod.train_vq_lam_arm
    eval_fdm_and_codebook = vq_mod.eval_fdm_and_codebook
    _fit_ridge_and_eval = vq_mod._fit_ridge_and_eval
    detect_shot_boundaries_from_latents = vq_mod.detect_shot_boundaries_from_latents
    evaluate_shot_boundary_discovery = vq_mod.evaluate_shot_boundary_discovery

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (out_dir / "npy_cache")
    (npy_cache_dir / "tiktok").mkdir(parents=True, exist_ok=True)
    (npy_cache_dir / "droid").mkdir(parents=True, exist_ok=True)

    if args.smoke:
        device = torch.device("cpu")
        use_bf16 = False
        steps = min(args.steps if args.steps is not None else 60, 60)
        batch_size = min(args.batch_size if args.batch_size is not None else 32, 32)
        lr = float(args.lr if args.lr is not None else 1e-3)
        num_codes = int(args.num_codes)
        code_dim = 64
        hidden_dim = 128
        stride_k = 3
        target_hw = (96, 96)
        target_fps = 10.0
        max_frames = 50
        overlay_tt_n = 2
        overlay_dr_n = 2
        n_boot = 1000
        max_tiktok = args.max_episodes or 0
        max_droid = min(args.max_droid_eps, 12)
        decode_workers = min(args.decode_workers, 2)
        raw_dir = (
            Path(args.raw_dir).resolve()
            if args.raw_dir is not None and Path(args.raw_dir).exists()
            else _build_smoke_raw_tiktok(out_dir / "smoke_raw_tiktok", n_tiktok=16, T_tiktok=50)
        )
        droid_raw_dir: Optional[Path] = (
            Path(args.droid_raw_dir).resolve()
            if args.droid_raw_dir is not None and Path(args.droid_raw_dir).exists()
            else _build_smoke_raw_droid(out_dir / "smoke_raw_droid", num_episodes=12, T=36, hw=(96, 96))
        )
    else:
        device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        steps = int(args.steps if args.steps is not None else 2500)
        batch_size = int(args.batch_size if args.batch_size is not None else 256)
        lr = float(args.lr if args.lr is not None else 1e-3)
        num_codes = int(args.num_codes)
        code_dim = int(args.code_dim)
        hidden_dim = 384
        stride_k = int(args.frame_stride)
        target_hw = (224, 224)
        target_fps = float(args.tiktok_target_fps)
        max_frames = int(args.tiktok_max_frames)
        overlay_tt_n = int(args.eval_overlay_count)
        overlay_dr_n = 5
        n_boot = 10000
        max_tiktok = args.max_episodes if args.max_episodes is not None else 2000
        max_droid = int(args.max_droid_eps)
        decode_workers = int(args.decode_workers)
        if args.raw_dir is None or not Path(args.raw_dir).exists():
            raise FileNotFoundError(f"--raw-dir is required for --task vq_lam; got {args.raw_dir}")
        raw_dir = Path(args.raw_dir).resolve()
        if args.droid_raw_dir is not None and Path(args.droid_raw_dir).exists():
            droid_raw_dir = Path(args.droid_raw_dir).resolve()
        elif (raw_dir.parent / "droid").is_dir():
            droid_raw_dir = (raw_dir.parent / "droid").resolve()
        else:
            droid_raw_dir = None

    instrument = get_instrument_metadata()

    # -----------------------------------------------------------------------
    # Stage 0: Scan Loose Raw TikTok MP4 Directory + metadata.parquet
    # -----------------------------------------------------------------------
    t_scan0 = time.perf_counter()
    vids_root = (raw_dir / "videos") if (raw_dir / "videos").is_dir() else raw_dir
    all_mp4s = sorted(vids_root.rglob("*.mp4"))
    meta_pq = raw_dir / "metadata.parquet"
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    meta_pq_bytes = 0
    if meta_pq.is_file():
        meta_pq_bytes = int(meta_pq.stat().st_size)
        want_cols = ["video_id", "file_name", "transcript", "description", "language", "fps", "resolution", "is_ai_generated", "is_ad"]
        avail = pq.read_schema(str(meta_pq)).names
        read_cols = [c for c in want_cols if c in avail]
        tbl = pq.read_table(str(meta_pq), columns=read_cols)
        n_rows = tbl.num_rows
        py_cols = {c: tbl[c].to_pylist() for c in read_cols}
        for i in range(n_rows):
            vid_raw = py_cols.get("video_id", [None] * n_rows)[i]
            vid_str = str(vid_raw) if vid_raw is not None else ""
            fn_raw = py_cols.get("file_name", [None] * n_rows)[i]
            rec = {
                "video_id": vid_str,
                "is_ai_generated": bool(py_cols.get("is_ai_generated", [False] * n_rows)[i]),
                "desc_language": _parse_desc_language(py_cols.get("language", [None] * n_rows)[i]),
            }
            if vid_str:
                meta_by_id[vid_str] = rec
            if fn_raw:
                stem = Path(str(fn_raw)).stem
                if stem and stem not in meta_by_id:
                    meta_by_id[stem] = rec

    selected_mp4s = all_mp4s if max_tiktok <= 0 else all_mp4s[: int(max_tiktok)]
    raw_mp4_bytes = sum(p.stat().st_size for p in selected_mp4s if p.is_file())
    raw_storage_bytes = raw_mp4_bytes + meta_pq_bytes
    startup_scan_sec = time.perf_counter() - t_scan0

    if not selected_mp4s:
        raise RuntimeError(f"No .mp4 files found under {vids_root}")

    tt_items: List[Dict[str, Any]] = []
    for mp4 in selected_mp4s:
        m = meta_by_id.get(mp4.stem, {})
        vid_id = str(m.get("video_id") or mp4.stem)
        tt_items.append(
            {
                "ep_id": f"tiktok_{vid_id}",
                "video_id": vid_id,
                "mp4_path": mp4,
                "is_ai_generated": bool(m.get("is_ai_generated", False)),
            }
        )

    print(
        f"[conv:vq-lam] Scanned {len(all_mp4s)} loose MP4s (selected {len(tt_items)}) in {startup_scan_sec:.3f}s "
        f"(raw={raw_storage_bytes / (1024**2):.1f} MB)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 1: Decode Loose TikTok MP4s + Frozen DINOv2 -> Loose Unverified .npy Cache
    # -----------------------------------------------------------------------
    t_feat0 = time.perf_counter()
    encoder, feat_dim, img_size, backbone_tag, _ = load_frozen_vision_encoder(
        args.backbone if args.backbone != "dinov2_vits14" else "vit_small_patch14_dinov2.lvd142m",
        args.smoke,
        device,
    )

    tt_quar_path = _resolve_quarantine_path(args.quarantine_json, raw_dir, "tiktok", args.smoke)
    dr_quar_path = _resolve_quarantine_path(args.droid_quarantine_json, droid_raw_dir, "droid", args.smoke)

    # Pre-determine val candidate IDs so we compute GT shot cuts on held-out episodes during the single decode pass
    candidate_ids = [it["ep_id"] for it in tt_items]
    _, approx_val_set_list = deterministic_episode_split(candidate_ids, val_frac=0.10)
    approx_val_set = set(approx_val_set_list)

    tt_records: Dict[str, Dict[str, Any]] = {}
    corrupt_mp4s: List[Dict[str, str]] = []
    first_npy_path: Optional[Tuple[Path, np.ndarray]] = None
    tt_npy_cache_hits = 0
    tt_npy_cache_writes = 0
    tt_to_encode: List[Dict[str, Any]] = []

    for it in tt_items:
        eid = it["ep_id"]
        npy_p = npy_cache_dir / "tiktok" / f"{eid}.npy"
        if npy_p.is_file():
            try:
                cached = np.load(str(npy_p))
                if cached.ndim == 2 and cached.shape[1] == feat_dim and cached.dtype == np.float32 and cached.shape[0] >= 6:
                    if first_npy_path is None:
                        first_npy_path = (npy_p, cached)
                    tt_records[eid] = {
                        "feats": cached,
                        "T": int(cached.shape[0]),
                        "fps": float(target_fps),
                        "mp4_path": it["mp4_path"],
                        "npy_path": str(npy_p),
                        "is_ai_generated": it["is_ai_generated"],
                        "gt_shot_times_s": [],
                        "gt_cuts_computed": False,
                    }
                    tt_npy_cache_hits += 1
                    continue
            except Exception:
                pass
        tt_to_encode.append(it)

    if tt_to_encode:
        dec_q: _q.Queue[Optional[Tuple[Dict[str, Any], np.ndarray, float, List[float], bool]]] = _q.Queue(
            maxsize=max(4, decode_workers * 2)
        )
        tt_stop_event = threading.Event()
        corrupt_lock = threading.Lock()

        def _decode_one_tt(item: Dict[str, Any]) -> None:
            if tt_stop_event.is_set():
                return
            try:
                frames, fps_eff = _decode_raw_tiktok_mp4(
                    item["mp4_path"],
                    target_hw=target_hw,
                    target_fps=target_fps,
                    max_frames=max_frames,
                )
                if frames.shape[0] < 6:
                    raise RuntimeError(f"Too few frames ({frames.shape[0]} < 6)")
                compute_cuts = item["ep_id"] in approx_val_set
                gt_cuts = _compute_hsv_ssim_shot_cuts(frames, fps_eff) if compute_cuts else []
                _put_with_stop(dec_q, (item, frames, fps_eff, gt_cuts, compute_cuts), tt_stop_event)
            except Exception as exc:
                with corrupt_lock:
                    corrupt_mp4s.append({"ep_id": item["ep_id"], "file": str(item["mp4_path"]), "error": str(exc)})

        def _tt_producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool:
                    futs = [pool.submit(_decode_one_tt, it) for it in tt_to_encode]
                    for f in futs:
                        f.result()
            finally:
                _signal_queue_done(dec_q, tt_stop_event)

        tt_prod = threading.Thread(target=_tt_producer, daemon=True)
        tt_prod.start()

        done_tt = 0
        try:
            while True:
                got = dec_q.get()
                if got is None:
                    break
                item, frames, fps_eff, gt_cuts, cuts_done = got
                eid = item["ep_id"]
                feats = _encode_frames_vqlam(frames, encoder, img_size, device, use_bf16)
                del frames
                npy_p = npy_cache_dir / "tiktok" / f"{eid}.npy"
                np.save(str(npy_p), feats)
                if first_npy_path is None:
                    first_npy_path = (npy_p, feats)
                tt_records[eid] = {
                    "feats": feats,
                    "T": int(feats.shape[0]),
                    "fps": fps_eff,
                    "mp4_path": item["mp4_path"],
                    "npy_path": str(npy_p),
                    "is_ai_generated": item["is_ai_generated"],
                    "gt_shot_times_s": gt_cuts,
                    "gt_cuts_computed": bool(cuts_done),
                }
                tt_npy_cache_writes += 1
                done_tt += 1
                if done_tt % 200 == 0 or done_tt == len(tt_to_encode):
                    print(
                        f"[conv:vq-lam:stage1] TikTok decoded+encoded {done_tt}/{len(tt_to_encode)} "
                        f"(hits={tt_npy_cache_hits}, corrupt={len(corrupt_mp4s)}, {time.perf_counter() - t_feat0:.1f}s)",
                        flush=True,
                    )
        finally:
            _drain_queue_and_join(dec_q, tt_stop_event, tt_prod)
    tiktok_feature_extract_sec = time.perf_counter() - t_feat0

    # Recompute exact deterministic split over all successfully decoded raw TikTok episodes
    tt_all_ids = sorted(tt_records.keys())
    if len(tt_all_ids) < 2:
        raise RuntimeError(f"Need >= 2 valid TikTok clips, got {len(tt_all_ids)}")
    tt_quarantined = _load_quarantine_ids(tt_quar_path)
    tt_ai_gen_ids = {eid for eid, rec in tt_records.items() if rec["is_ai_generated"]}
    tt_excluded = tt_quarantined | tt_ai_gen_ids

    tt_train_raw, tt_val_raw = deterministic_episode_split(tt_all_ids, val_frac=0.10)
    tt_val_clean = [e for e in tt_val_raw if e not in tt_excluded]
    if args.smoke and len(tt_val_clean) < 2 and len(tt_all_ids) >= 6:
        tt_train_raw, tt_val_raw = deterministic_episode_split(tt_all_ids, val_frac=0.25)
        tt_val_clean = [e for e in tt_val_raw if e not in tt_excluded]
    if len(tt_val_clean) < 1:
        if args.smoke:
            tt_val_clean = list(tt_val_raw)
        else:
            raise RuntimeError(
                f"TikTok clean validation set is empty after quarantine/AI exclusion ({len(tt_val_clean)}/{len(tt_val_raw)})"
            )

    # Ensure GT shot cuts exist for every episode in tt_val_raw (superset of tt_val_clean)
    for eid in tt_val_raw:
        if not tt_records[eid].get("gt_cuts_computed", False):
            try:
                fr, fps_eff = _decode_raw_tiktok_mp4(
                    tt_records[eid]["mp4_path"], target_hw=target_hw, target_fps=target_fps, max_frames=max_frames
                )
                tt_records[eid]["gt_shot_times_s"] = _compute_hsv_ssim_shot_cuts(fr, fps_eff)
                tt_records[eid]["fps"] = fps_eff
                tt_records[eid]["gt_cuts_computed"] = True
            except Exception:
                pass

    # 20-episode TikTok cache read benchmark (live MP4 decode+encode vs unverified np.load)
    tt_bench_ids = tt_all_ids[: min(20, len(tt_all_ids))]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_tt_live0 = time.perf_counter()
    for eid in tt_bench_ids:
        fr_b, _ = _decode_raw_tiktok_mp4(
            tt_records[eid]["mp4_path"],
            target_hw=target_hw,
            target_fps=target_fps,
            max_frames=max_frames,
        )
        _ = _encode_frames_vqlam(fr_b, encoder, img_size, device, use_bf16)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tt_live_decode_encode_sec = max(1e-6, time.perf_counter() - t_tt_live0)

    t_tt_npy0 = time.perf_counter()
    for eid in tt_bench_ids:
        _ = np.load(str(tt_records[eid]["npy_path"]))
    tt_npy_read_sec = max(1e-6, time.perf_counter() - t_tt_npy0)
    tt_npy_speedup_x = tt_live_decode_encode_sec / tt_npy_read_sec

    npy_tamper_probe = (
        _probe_npy_silent_tamper(first_npy_path[0], first_npy_path[1])
        if first_npy_path is not None
        else {"silent_corruption_accepted": True}
    )

    # -----------------------------------------------------------------------
    # Stage 1b: Optional DROID Raw Parquet + MP4 Feature & Action Extraction (for Zero-Shot Probe)
    # -----------------------------------------------------------------------
    dr_records: Dict[str, Dict[str, Any]] = {}
    dr_actions: Dict[str, np.ndarray] = {}
    dr_train_ids: List[str] = []
    dr_val_ids: List[str] = []
    dr_quarantined: set[str] = set()
    dr_decode_errors: List[Tuple[str, str]] = []
    dr_npy_cache_hits = 0
    dr_npy_cache_writes = 0
    dr_video_chunk_total_frames: Dict[Path, int] = {}
    dr_parquet_chunk_total_frames: Dict[Path, int] = {}
    droid_extract_sec = 0.0

    if droid_raw_dir is not None:
        if not (droid_raw_dir / "meta" / "info.json").is_file():
            raise RuntimeError(f"DROID raw dir {droid_raw_dir} is missing meta/info.json")
        t_dr0 = time.perf_counter()
        dr_fps, dr_ep_tbl, _ = _read_lerobot_episodes_meta(droid_raw_dir)
        dr_quarantined = _load_quarantine_ids(dr_quar_path)
        n_dr_total_rows = int(dr_ep_tbl.num_rows)
        n_dr = n_dr_total_rows if max_droid <= 0 else min(int(max_droid), n_dr_total_rows)

        # Full-chunk frame counts across ALL dr_ep_tbl rows (not just range(n_dr))
        pfx = "videos/observation.images.exterior_1_left"
        for i in range(n_dr_total_rows):
            length = int(dr_ep_tbl["length"][i].as_py())
            d_c = int(dr_ep_tbl["data/chunk_index"][i].as_py())
            d_f = int(dr_ep_tbl["data/file_index"][i].as_py())
            pq_p = droid_raw_dir / "data" / f"chunk-{d_c:03d}" / f"file-{d_f:03d}.parquet"
            dr_parquet_chunk_total_frames[pq_p] = dr_parquet_chunk_total_frames.get(pq_p, 0) + length
            vc = int(dr_ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(dr_ep_tbl[f"{pfx}/file_index"][i].as_py())
            mp4_p = droid_raw_dir / "videos" / "observation.images.exterior_1_left" / f"chunk-{vc:03d}" / f"file-{vf:03d}.mp4"
            dr_video_chunk_total_frames[mp4_p] = dr_video_chunk_total_frames.get(mp4_p, 0) + length

        dr_descs: List[Dict[str, Any]] = []
        for i in range(n_dr):
            ep_idx = int(dr_ep_tbl["episode_index"][i].as_py())
            eid = f"droid_ep_{ep_idx:06d}"
            if eid in dr_quarantined:
                continue
            length = int(dr_ep_tbl["length"][i].as_py())
            d_c = int(dr_ep_tbl["data/chunk_index"][i].as_py())
            d_f = int(dr_ep_tbl["data/file_index"][i].as_py())
            pq_p = droid_raw_dir / "data" / f"chunk-{d_c:03d}" / f"file-{d_f:03d}.parquet"
            vc = int(dr_ep_tbl[f"{pfx}/chunk_index"][i].as_py())
            vf = int(dr_ep_tbl[f"{pfx}/file_index"][i].as_py())
            mp4_p = droid_raw_dir / "videos" / "observation.images.exterior_1_left" / f"chunk-{vc:03d}" / f"file-{vf:03d}.mp4"
            if pq_p.is_file() and mp4_p.is_file() and length > stride_k:
                dr_descs.append(
                    {
                        "ep_id": eid,
                        "episode_index": ep_idx,
                        "length": length,
                        "pq_path": pq_p,
                        "mp4_path": mp4_p,
                        "from_timestamp": float(dr_ep_tbl[f"{pfx}/from_timestamp"][i].as_py()),
                        "to_timestamp": float(dr_ep_tbl[f"{pfx}/to_timestamp"][i].as_py()),
                    }
                )

        # Read raw DROID Parquet actions (conventional: no lane isolation!)
        dr_by_pq: Dict[Path, List[Dict[str, Any]]] = {}
        for d in dr_descs:
            dr_by_pq.setdefault(d["pq_path"], []).append(d)
        for pq_p, rows in sorted(dr_by_pq.items()):
            tbl = pq.read_table(str(pq_p))
            ep_col = tbl["episode_index"].to_numpy(zero_copy_only=False)
            for d in rows:
                pos = np.flatnonzero(ep_col == int(d["episode_index"]))
                if len(pos) <= stride_k:
                    continue
                sub = tbl.take(pos)
                T = int(sub.num_rows)
                act = np.nan_to_num(_extract_2d_col(sub, "action", 8, T), nan=0.0, posinf=0.0, neginf=0.0)
                dr_actions[d["ep_id"]] = act
                d["T_actual"] = T

        # Decode DROID exterior_1_left sequentially per contiguous slice (multi-threaded PyAV prefetch)
        dr_valid_descs = [d for d in dr_descs if d["ep_id"] in dr_actions]
        dr_to_encode: List[Dict[str, Any]] = []
        for d in dr_valid_descs:
            eid = d["ep_id"]
            T = int(d["T_actual"])
            npy_p = npy_cache_dir / "droid" / f"{eid}.npy"
            if npy_p.is_file():
                try:
                    cached = np.load(str(npy_p))
                    if cached.shape == (T, feat_dim) and cached.dtype == np.float32:
                        dr_records[eid] = {
                            "feats": cached,
                            "T": T,
                            "fps": dr_fps,
                            "npy_path": str(npy_p),
                            "mp4_path": d["mp4_path"],
                            "pq_path": d["pq_path"],
                            "from_timestamp": d["from_timestamp"],
                            "to_timestamp": d["to_timestamp"],
                        }
                        dr_npy_cache_hits += 1
                        continue
                except Exception:
                    pass
            dr_to_encode.append(d)

        if dr_to_encode:
            n_dr_w = max(1, min(int(decode_workers), len(dr_to_encode)))
            dr_slice_sz = max(1, math.ceil(len(dr_to_encode) / max(1, n_dr_w * 2)))
            dr_slices = [dr_to_encode[i : i + dr_slice_sz] for i in range(0, len(dr_to_encode), dr_slice_sz)]
            dr_q: _q.Queue[Optional[Tuple[Dict[str, Any], np.ndarray]]] = _q.Queue(maxsize=max(4, n_dr_w * 2))
            dr_stop_event = threading.Event()
            dr_err_lock = threading.Lock()

            def _dr_slice_worker(sl: List[Dict[str, Any]]) -> None:
                rdr = _SequentialChunkVideoReader()
                try:
                    for d_item in sl:
                        if dr_stop_event.is_set():
                            break
                        try:
                            fr_arr = rdr.read_episode_frames(
                                d_item["mp4_path"],
                                d_item["from_timestamp"],
                                int(d_item["T_actual"]),
                                dr_fps,
                                to_ts_s=d_item["to_timestamp"],
                            )
                            if not _put_with_stop(dr_q, (d_item, fr_arr), dr_stop_event):
                                break
                        except Exception as exc:
                            with dr_err_lock:
                                dr_decode_errors.append((d_item["ep_id"], str(exc)))
                finally:
                    rdr.close()

            def _dr_prod() -> None:
                try:
                    with ThreadPoolExecutor(max_workers=n_dr_w) as pool:
                        futs = [pool.submit(_dr_slice_worker, sl) for sl in dr_slices]
                        for f in futs:
                            f.result()
                finally:
                    _signal_queue_done(dr_q, dr_stop_event)

            dr_t = threading.Thread(target=_dr_prod, daemon=True)
            dr_t.start()
            try:
                while True:
                    got_dr = dr_q.get()
                    if got_dr is None:
                        break
                    d_item, fr_arr = got_dr
                    eid = d_item["ep_id"]
                    feats = _encode_frames_vqlam(fr_arr, encoder, img_size, device, use_bf16)
                    del fr_arr
                    npy_p = npy_cache_dir / "droid" / f"{eid}.npy"
                    np.save(str(npy_p), feats)
                    dr_records[eid] = {
                        "feats": feats,
                        "T": int(feats.shape[0]),
                        "fps": dr_fps,
                        "npy_path": str(npy_p),
                        "mp4_path": d_item["mp4_path"],
                        "pq_path": d_item["pq_path"],
                        "from_timestamp": d_item["from_timestamp"],
                        "to_timestamp": d_item["to_timestamp"],
                    }
                    dr_npy_cache_writes += 1
            finally:
                _drain_queue_and_join(dr_q, dr_stop_event, dr_t)

        if dr_decode_errors:
            print(
                f"[conv:vq-lam:stage1b] WARNING: {len(dr_decode_errors)} DROID decode errors: {dr_decode_errors[:3]}",
                flush=True,
            )

        dr_avail = sorted(dr_records.keys())
        if len(dr_avail) < 2:
            raise RuntimeError(
                f"DROID probe decode yielded < 2 episodes ({len(dr_avail)}) from {droid_raw_dir}; "
                f"decode_errors={dr_decode_errors[:5]}"
            )
        dr_train_ids, dr_val_ids = deterministic_episode_split(dr_avail, val_frac=0.20)
        if len(dr_train_ids) < 1 or len(dr_val_ids) < 1:
            raise RuntimeError(
                f"DROID probe split insufficient: train={len(dr_train_ids)}, val={len(dr_val_ids)}"
            )
        droid_extract_sec = time.perf_counter() - t_dr0
        print(
            f"[conv:vq-lam:stage1b] DROID raw probe features extracted: {len(dr_records)} eps "
            f"(train={len(dr_train_ids)}, val={len(dr_val_ids)}, hits={dr_npy_cache_hits}, "
            f"errs={len(dr_decode_errors)}, {droid_extract_sec:.1f}s)",
            flush=True,
        )

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Stage 2: Matched VQ-LAM Training on Raw Unfiltered Loose TikTok (Matches Arm A!)
    # -----------------------------------------------------------------------
    tr_stack = np.concatenate([tt_records[e]["feats"] for e in tt_train_raw], axis=0)
    feat_mean = np.mean(tr_stack, axis=0, keepdims=True).astype(np.float32)
    feat_std = np.maximum(np.std(tr_stack, axis=0, keepdims=True), 1e-4).astype(np.float32)
    pairs_raw = _build_pair_arrays(tt_records, tt_train_raw, stride_k, feat_mean, feat_std)

    _seed_everything(args.seed)
    m_raw = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="vq_lam"
    )
    _reset_gpu_peak_mem(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train0 = time.perf_counter()
    train_log_raw = train_vq_lam_arm(
        arm_name="conv_raw_unfiltered_tiktok",
        model=m_raw,
        primary_pairs=pairs_raw,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_wall_sec = time.perf_counter() - t_train0
    peak_vram_mb = _peak_gpu_vram_mb(device)

    # Negative controls on same raw pairs (matched seed & steps)
    _seed_everything(args.seed)
    m_no_act = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="no_action"
    )
    train_log_no_act = train_vq_lam_arm(
        arm_name="conv_ctrl_no_action",
        model=m_no_act,
        primary_pairs=pairs_raw,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )

    _seed_everything(args.seed)
    m_rand_cb = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="random_codebook"
    )
    train_log_rand = train_vq_lam_arm(
        arm_name="conv_ctrl_random_codebook",
        model=m_rand_cb,
        primary_pairs=pairs_raw,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )

    ckpt_path = out_dir / "conv_vq_lam_raw.pt"
    torch.save({"model": m_raw.state_dict(), "feat_mean": feat_mean, "feat_std": feat_std}, ckpt_path)

    # -----------------------------------------------------------------------
    # Stage 3: Matched Held-Out Evaluation (TikTok FDM on tt_val_clean + tt_val_raw, DROID Probe R^2, Shot F1)
    # -----------------------------------------------------------------------
    # Primary evaluation strictly on tt_val_clean (1-to-1 with 03_vq_lam/train_vq_lam.py)
    fdm_raw = eval_fdm_and_codebook(
        model=m_raw, records=tt_records, val_ep_ids=tt_val_clean, stride_k=stride_k, feat_mean=feat_mean, feat_std=feat_std, device=device
    )
    fdm_no_act = eval_fdm_and_codebook(
        model=m_no_act, records=tt_records, val_ep_ids=tt_val_clean, stride_k=stride_k, feat_mean=feat_mean, feat_std=feat_std, device=device
    )
    fdm_rand = eval_fdm_and_codebook(
        model=m_rand_cb, records=tt_records, val_ep_ids=tt_val_clean, stride_k=stride_k, feat_mean=feat_mean, feat_std=feat_std, device=device
    )

    # Also evaluate on unfiltered tt_val_raw for full transparency
    fdm_raw_unfiltered_val = eval_fdm_and_codebook(
        model=m_raw, records=tt_records, val_ep_ids=tt_val_raw, stride_k=stride_k, feat_mean=feat_mean, feat_std=feat_std, device=device
    )
    fdm_no_act_unfiltered_val = eval_fdm_and_codebook(
        model=m_no_act, records=tt_records, val_ep_ids=tt_val_raw, stride_k=stride_k, feat_mean=feat_mean, feat_std=feat_std, device=device
    )
    fdm_rand_unfiltered_val = eval_fdm_and_codebook(
        model=m_rand_cb, records=tt_records, val_ep_ids=tt_val_raw, stride_k=stride_k, feat_mean=feat_mean, feat_std=feat_std, device=device
    )

    ci_vs_noact = paired_bootstrap_ci(fdm_raw["ep_mse"], fdm_no_act["ep_mse"], n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")
    ci_vs_rand = paired_bootstrap_ci(fdm_raw["ep_mse"], fdm_rand["ep_mse"], n_resamples=n_boot, alpha=0.10, seed=args.seed, mode="diff")

    # DROID Zero-Shot Action Linear Probe (reading raw DROID Parquet actions)
    droid_probe_res: Dict[str, Any] = {}
    probe_ci: Dict[str, Any] = {}
    if dr_train_ids and dr_val_ids:
        def _target_y(eid: str) -> np.ndarray:
            a = dr_actions[eid]
            T = min(dr_records[eid]["T"], a.shape[0])
            return np.stack([np.mean(a[t : t + stride_k], axis=0) for t in range(T - stride_k)], axis=0)

        valid_tr = [e for e in dr_train_ids if min(dr_records[e]["T"], dr_actions[e].shape[0]) > stride_k]
        valid_va = [e for e in dr_val_ids if min(dr_records[e]["T"], dr_actions[e].shape[0]) > stride_k]
        if valid_tr and valid_va:
            Y_tr = np.concatenate([_target_y(e) for e in valid_tr], axis=0)
            Y_va = {e: _target_y(e) for e in valid_va}

            Xtr_vis = np.concatenate(
                [((dr_records[e]["feats"][: min(dr_records[e]["T"], dr_actions[e].shape[0]) - stride_k] - feat_mean) / feat_std) for e in valid_tr],
                axis=0,
            )
            Xva_vis = {
                e: ((dr_records[e]["feats"][: min(dr_records[e]["T"], dr_actions[e].shape[0]) - stride_k] - feat_mean) / feat_std)
                for e in valid_va
            }
            droid_probe_res["visual_only"] = _fit_ridge_and_eval(Xtr_vis, Y_tr, Xva_vis, Y_va)

            with torch.no_grad():
                for pname, mdl in (("conv_raw_unfiltered_tiktok", m_raw), ("ctrl_random_codebook", m_rand_cb)):
                    mdl.eval()
                    Xtr_l = []
                    for e in valid_tr:
                        T = min(dr_records[e]["T"], dr_actions[e].shape[0])
                        f = (dr_records[e]["feats"][:T] - feat_mean) / feat_std
                        eq, _, _, _ = mdl.encode_latent_action(
                            torch.from_numpy(f[:-stride_k]).to(device),
                            torch.from_numpy(f[stride_k:]).to(device),
                            update_ema=False,
                        )
                        Xtr_l.append(eq.float().cpu().numpy())
                    Xva_d = {}
                    for e in valid_va:
                        T = min(dr_records[e]["T"], dr_actions[e].shape[0])
                        f = (dr_records[e]["feats"][:T] - feat_mean) / feat_std
                        eq, _, _, _ = mdl.encode_latent_action(
                            torch.from_numpy(f[:-stride_k]).to(device),
                            torch.from_numpy(f[stride_k:]).to(device),
                            update_ema=False,
                        )
                        Xva_d[e] = eq.float().cpu().numpy()
                    droid_probe_res[pname] = _fit_ridge_and_eval(np.concatenate(Xtr_l, axis=0), Y_tr, Xva_d, Y_va)

            if "conv_raw_unfiltered_tiktok" in droid_probe_res and "ctrl_random_codebook" in droid_probe_res:
                probe_ci["conv_raw_vs_random_r2_diff"] = paired_bootstrap_ci(
                    droid_probe_res["conv_raw_unfiltered_tiktok"]["ep_r2"],
                    droid_probe_res["ctrl_random_codebook"]["ep_r2"],
                    n_resamples=n_boot,
                    alpha=0.10,
                    seed=args.seed,
                    mode="diff",
                )
            if "conv_raw_unfiltered_tiktok" in droid_probe_res and "visual_only" in droid_probe_res:
                probe_ci["conv_raw_vs_visual_only_r2_diff"] = paired_bootstrap_ci(
                    droid_probe_res["conv_raw_unfiltered_tiktok"]["ep_r2"],
                    droid_probe_res["visual_only"]["ep_r2"],
                    n_resamples=n_boot,
                    alpha=0.10,
                    seed=args.seed,
                    mode="diff",
                )

    shot_eval = evaluate_shot_boundary_discovery(
        model=m_raw,
        tiktok_records=tt_records,
        val_ep_ids=tt_val_clean,
        stride_k=stride_k,
        feat_mean=feat_mean,
        feat_std=feat_std,
        device=device,
        seed=args.seed,
    )
    shot_eval_raw_val = evaluate_shot_boundary_discovery(
        model=m_raw,
        tiktok_records=tt_records,
        val_ep_ids=tt_val_raw,
        stride_k=stride_k,
        feat_mean=feat_mean,
        feat_std=feat_std,
        device=device,
        seed=args.seed,
    )
    if shot_eval["episodes_with_gt_cuts"] >= 2:
        ci_shot_vs_unif = paired_bootstrap_ci(
            shot_eval["ep_f1_model"],
            shot_eval["ep_f1_uniform"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
        ci_shot_vs_rand = paired_bootstrap_ci(
            shot_eval["ep_f1_model"],
            shot_eval["ep_f1_random"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
    else:
        ci_shot_vs_unif = {"mean": shot_eval["f1_model_mean"] - shot_eval["f1_uniform_mean"], "ci_lo": 0.0, "ci_hi": 0.0}
        ci_shot_vs_rand = {"mean": shot_eval["f1_model_mean"] - shot_eval["f1_random_mean"], "ci_lo": 0.0, "ci_hi": 0.0}

    # -----------------------------------------------------------------------
    # Stage 4: Loose JSON + .npy Sidecars (and Full-Copy MP4 Size) for 10 TikTok + 5 DROID Eval Clips
    # -----------------------------------------------------------------------
    sidecar_dir = out_dir / "conventional_sidecars"
    tt_sidecar_dir = sidecar_dir / "tiktok"
    dr_sidecar_dir = sidecar_dir / "droid"
    tt_sidecar_dir.mkdir(parents=True, exist_ok=True)
    dr_sidecar_dir.mkdir(parents=True, exist_ok=True)
    ov_tt_ids = tt_val_clean[: min(overlay_tt_n, len(tt_val_clean))]
    ov_dr_ids = dr_val_ids[: min(overlay_dr_n, len(dr_val_ids))]
    ov_dim = min(32, code_dim)

    sidecar_file_count = 0
    tiktok_sidecar_bytes = 0
    droid_sidecar_bytes = 0
    tiktok_copied_mp4_bytes = 0
    droid_copied_mp4_bytes = 0
    raw_eval_tiktok_mp4_bytes = 0
    raw_eval_droid_est_bytes = 0

    def _write_sidecar_arrays(
        target_dir: Path,
        eid: str,
        rec: Dict[str, Any],
    ) -> Tuple[int, int]:
        T = int(rec["T"])
        fps_e = float(rec["fps"])
        f = (rec["feats"] - feat_mean) / feat_std
        eq_t, q_t, _, ent_t = m_raw.encode_latent_action(
            torch.from_numpy(f[:-stride_k]).to(device),
            torch.from_numpy(f[stride_k:]).to(device),
            update_ema=False,
        )
        eq_np = eq_t.float().cpu().numpy()
        q_np = q_t.cpu().numpy().astype(np.int32)
        ent_np = ent_t.float().cpu().numpy().astype(np.float32)

        eq_full = np.zeros((T, ov_dim), dtype=np.float16)
        q_full = np.zeros((T,), dtype=np.int32)
        ent_full = np.zeros((T,), dtype=np.float16)
        n_eff = eq_np.shape[0]
        eq_full[:n_eff] = eq_np[:, :ov_dim].astype(np.float16)
        eq_full[n_eff:] = eq_full[n_eff - 1]
        q_full[:n_eff] = q_np
        q_full[n_eff:] = q_np[-1]
        ent_full[:n_eff] = ent_np.astype(np.float16)
        ent_full[n_eff:] = ent_full[n_eff - 1]

        cut_times, cut_frames = detect_shot_boundaries_from_latents(eq_np, ent_np, fps=fps_e)
        p_emb = target_dir / f"{eid}_embeddings.npy"
        p_codes = target_dir / f"{eid}_codes.npy"
        p_ent = target_dir / f"{eid}_entropy.npy"
        p_json = target_dir / f"{eid}_shots.json"
        np.save(str(p_emb), eq_full)
        np.save(str(p_codes), q_full)
        np.save(str(p_ent), ent_full)
        p_json.write_text(
            json.dumps(
                {
                    "episode_id": eid,
                    "source_mp4": str(rec["mp4_path"]),
                    "T": T,
                    "fps": fps_e,
                    "cut_times_s": cut_times,
                    "cut_frames": cut_frames,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        sz = sum(int(sp.stat().st_size) for sp in (p_emb, p_codes, p_ent, p_json))
        return sz, 4

    m_raw.eval()
    dr_ov_reader = _SequentialChunkVideoReader()
    try:
        with torch.no_grad():
            for eid in ov_tt_ids:
                rec = tt_records[eid]
                sz, n_files = _write_sidecar_arrays(tt_sidecar_dir, eid, rec)
                tiktok_sidecar_bytes += sz
                sidecar_file_count += n_files

                # Copy standalone MP4 to measure conventional full-copy derived dataset size
                src_mp4 = Path(rec["mp4_path"])
                raw_eval_tiktok_mp4_bytes += int(src_mp4.stat().st_size)
                dst_mp4 = tt_sidecar_dir / f"{eid}.mp4"
                shutil.copy2(src_mp4, dst_mp4)
                tiktok_copied_mp4_bytes += int(dst_mp4.stat().st_size)

            for eid in ov_dr_ids:
                rec = dr_records[eid]
                T = int(rec["T"])
                fps_e = float(rec["fps"])
                sz, n_files = _write_sidecar_arrays(dr_sidecar_dir, eid, rec)
                droid_sidecar_bytes += sz
                sidecar_file_count += n_files

                mp_src = Path(rec["mp4_path"])
                pq_src = Path(rec["pq_path"])
                raw_eval_droid_est_bytes += int(
                    round(mp_src.stat().st_size * (T / max(1, dr_video_chunk_total_frames.get(mp_src, T))))
                )
                raw_eval_droid_est_bytes += int(
                    round(pq_src.stat().st_size * (T / max(1, dr_parquet_chunk_total_frames.get(pq_src, T))))
                )
                fr_dr = dr_ov_reader.read_episode_frames(
                    mp_src,
                    float(rec["from_timestamp"]),
                    T,
                    fps_e,
                    to_ts_s=float(rec["to_timestamp"]),
                )
                dst_dr_mp4 = dr_sidecar_dir / f"{eid}_exterior_1_left.mp4"
                droid_copied_mp4_bytes += _write_mp4_from_frames(
                    fr_dr,
                    dst_dr_mp4,
                    fps=fps_e,
                    gop_size=30,
                    crf=23,
                    preset="ultrafast" if args.smoke else "veryfast",
                )
    finally:
        dr_ov_reader.close()

    sidecar_only_bytes = tiktok_sidecar_bytes + droid_sidecar_bytes
    copied_mp4_bytes = tiktok_copied_mp4_bytes + droid_copied_mp4_bytes
    raw_eval_mp4_bytes = raw_eval_tiktok_mp4_bytes + raw_eval_droid_est_bytes

    def _clean_dict(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray) and k != "ep_order"}

    npy_tiktok_bytes = sum(Path(r["npy_path"]).stat().st_size for r in tt_records.values() if Path(r["npy_path"]).is_file())
    npy_droid_bytes = sum(Path(r["npy_path"]).stat().st_size for r in dr_records.values() if Path(r["npy_path"]).is_file())
    total_wall_sec = time.monotonic() - t_run_start

    receipt = json_sanitize(
        {
            "schema": "omen.conv_baseline_receipt.v1",
            "task": "vq_lam",
            "format_stack": "loose_raw_mp4_dir_parquet_npy_json_sidecars",
            "smoke": bool(args.smoke),
            "instrument": instrument,
            "config": {
                "raw_dir": str(raw_dir),
                "droid_raw_dir": str(droid_raw_dir) if droid_raw_dir else None,
                "quarantine_json": str(tt_quar_path) if tt_quar_path else None,
                "droid_quarantine_json": str(dr_quar_path) if dr_quar_path else None,
                "cache_dir": str(npy_cache_dir),
                "backbone_tag": backbone_tag,
                "feat_dim": feat_dim,
                "num_codes": num_codes,
                "code_dim": code_dim,
                "hidden_dim": hidden_dim,
                "frame_stride": stride_k,
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "device": str(device),
                "bf16": use_bf16,
                "seed": args.seed,
            },
            "dataset": {
                "raw_mp4_discovered": len(all_mp4s),
                "raw_mp4_selected": len(tt_items),
                "tiktok_decoded_valid": len(tt_all_ids),
                "tiktok_quarantined": len(tt_quarantined),
                "tiktok_ai_generated": len(tt_ai_gen_ids),
                "tiktok_train_raw": len(tt_train_raw),
                "tiktok_val_raw": len(tt_val_raw),
                "tiktok_val_clean": len(tt_val_clean),
                "corrupt_mp4_failures": len(corrupt_mp4s),
                "corrupt_mp4_sample": corrupt_mp4s[:10],
                "startup_scan_sec": round(startup_scan_sec, 4),
                "raw_storage_bytes": int(raw_storage_bytes),
                "raw_mp4_bytes": int(raw_mp4_bytes),
                "metadata_parquet_bytes": int(meta_pq_bytes),
                "droid_quarantined": len(dr_quarantined),
                "droid_decode_errors": len(dr_decode_errors),
                "droid_probe_train": len(dr_train_ids),
                "droid_probe_val": len(dr_val_ids),
            },
            "cache_and_lineage": {
                "feature_extract_sec": round(tiktok_feature_extract_sec, 3),
                "droid_feature_extract_sec": round(droid_extract_sec, 3),
                "tiktok_npy_cache_writes": int(tt_npy_cache_writes),
                "tiktok_npy_cache_hits": int(tt_npy_cache_hits),
                "droid_npy_cache_writes": int(dr_npy_cache_writes),
                "droid_npy_cache_hits": int(dr_npy_cache_hits),
                "npy_tiktok_bytes": int(npy_tiktok_bytes),
                "npy_droid_bytes": int(npy_droid_bytes),
                "cache_read_bench": {
                    "bench_episodes": len(tt_bench_ids),
                    "live_mp4_decode_encode_sec": round(tt_live_decode_encode_sec, 4),
                    "npy_unverified_read_sec": round(tt_npy_read_sec, 4),
                    "npy_speedup_x": round(tt_npy_speedup_x, 2),
                },
                "npy_tamper_probe": npy_tamper_probe,
                "silent_corruption_accepted": bool(npy_tamper_probe.get("silent_corruption_accepted", True)),
                "lane_isolation_enforced": False,
                "qa_quarantine_applied": False,
                "taint_enforced": False,
                "parent_link_verified": False,
                "offline_bundle_verified": False,
            },
            "training": {
                "conv_raw_unfiltered_tiktok": train_log_raw,
                "conv_ctrl_no_action": train_log_no_act,
                "conv_ctrl_random_codebook": train_log_rand,
                "train_wall_sec": round(train_wall_sec, 3),
                "peak_gpu_vram_mb": peak_vram_mb,
            },
            "metrics": {
                "primary": {
                    "eval_val_set": "tt_val_clean",
                    "tiktok_fdm": {
                        "conv_raw_unfiltered_tiktok": _clean_dict(fdm_raw),
                        "conv_ctrl_no_action": _clean_dict(fdm_no_act),
                        "conv_ctrl_random_codebook": _clean_dict(fdm_rand),
                    },
                    "droid_linear_probe": {k: _clean_dict(v) for k, v in droid_probe_res.items()},
                    "shot_boundary_f1": {
                        "episodes_with_gt_cuts": int(shot_eval["episodes_with_gt_cuts"]),
                        "vq_lam_f1": round(float(shot_eval["f1_model_mean"]), 4),
                        "uniform_f1": round(float(shot_eval["f1_uniform_mean"]), 4),
                        "random_f1": round(float(shot_eval["f1_random_mean"]), 4),
                    },
                },
                "raw_val_diagnostic": {
                    "eval_val_set": "tt_val_raw",
                    "tiktok_fdm": {
                        "conv_raw_unfiltered_tiktok": _clean_dict(fdm_raw_unfiltered_val),
                        "conv_ctrl_no_action": _clean_dict(fdm_no_act_unfiltered_val),
                        "conv_ctrl_random_codebook": _clean_dict(fdm_rand_unfiltered_val),
                    },
                    "shot_boundary_f1": {
                        "episodes_with_gt_cuts": int(shot_eval_raw_val["episodes_with_gt_cuts"]),
                        "vq_lam_f1": round(float(shot_eval_raw_val["f1_model_mean"]), 4),
                        "uniform_f1": round(float(shot_eval_raw_val["f1_uniform_mean"]), 4),
                        "random_f1": round(float(shot_eval_raw_val["f1_random_mean"]), 4),
                    },
                },
                "ci90": {
                    "raw_vs_no_action_mse_diff": ci_vs_noact,
                    "raw_vs_random_codebook_mse_diff": ci_vs_rand,
                    "droid_probe": probe_ci,
                    "shot_f1_vs_uniform_diff": ci_shot_vs_unif,
                    "shot_f1_vs_random_diff": ci_shot_vs_rand,
                },
            },
            "derived_output": {
                "episodes_exported": len(ov_tt_ids) + len(ov_dr_ids),
                "tiktok_episodes_exported": len(ov_tt_ids),
                "droid_episodes_exported": len(ov_dr_ids),
                "loose_sidecar_file_count": int(sidecar_file_count),
                "loose_sidecar_bytes": int(sidecar_only_bytes),
                "tiktok_sidecar_bytes": int(tiktok_sidecar_bytes),
                "droid_sidecar_bytes": int(droid_sidecar_bytes),
                "full_copy_with_mp4_bytes": int(sidecar_only_bytes + copied_mp4_bytes),
                "tiktok_full_copy_bytes": int(tiktok_sidecar_bytes + tiktok_copied_mp4_bytes),
                "droid_full_copy_bytes": int(droid_sidecar_bytes + droid_copied_mp4_bytes),
                "raw_eval_mp4_bytes": int(raw_eval_mp4_bytes),
                "raw_eval_tiktok_mp4_bytes": int(raw_eval_tiktok_mp4_bytes),
                "raw_eval_droid_est_bytes": int(raw_eval_droid_est_bytes),
                "sidecar_to_raw_ratio": round(sidecar_only_bytes / max(1, raw_eval_mp4_bytes), 4),
                "full_copy_to_raw_ratio": round((sidecar_only_bytes + copied_mp4_bytes) / max(1, raw_eval_mp4_bytes), 4),
                "tiktok_sidecar_to_raw_ratio": round(tiktok_sidecar_bytes / max(1, raw_eval_tiktok_mp4_bytes), 4),
                "tiktok_full_copy_to_raw_ratio": round(
                    (tiktok_sidecar_bytes + tiktok_copied_mp4_bytes) / max(1, raw_eval_tiktok_mp4_bytes), 4
                ),
                "parent_link_verified": False,
            },
            "cost": {
                "total_wall_sec": round(total_wall_sec, 3),
                "startup_scan_sec": round(startup_scan_sec, 4),
                "feature_extract_sec": round(tiktok_feature_extract_sec, 3),
                "train_wall_sec": round(train_wall_sec, 3),
            },
        }
    )

    receipt_path = out_dir / "receipt_conv_vq_lam.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    dr_r2_str = (
        f"{droid_probe_res['conv_raw_unfiltered_tiktok']['r2_global']:.4f}"
        if "conv_raw_unfiltered_tiktok" in droid_probe_res
        else "n/a"
    )
    print(
        f"[conv:vq-lam] DONE in {total_wall_sec:.2f}s | FDM MSE(clean)={fdm_raw['mse_mean']:.4f} "
        f"(codes={fdm_raw['active_codes']}/{num_codes}, ppl={fdm_raw['perplexity']:.1f}) | "
        f"DROID probe R2={dr_r2_str} | ShotF1(clean)={shot_eval['f1_model_mean']:.3f} | "
        f"sidecars={len(ov_tt_ids)}+{len(ov_dr_ids)} | corrupt_mp4={len(corrupt_mp4s)} | receipt={receipt_path}",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Matched Conventional-Format Retraining Harness (LeRobot v3.0 Parquet+AV1 MP4 & Loose MP4+NPY)"
    )
    p.add_argument("--task", choices=["ac_jepa", "flow_policy", "vq_lam"], required=True)
    p.add_argument("--smoke", action="store_true", help="Synthesize tiny conventional fixtures & run CPU smoke (<20s)")
    p.add_argument("--raw-dir", type=Path, default=None, help="Raw dataset directory (DROID, XVLA, or TikTok)")
    p.add_argument("--droid-raw-dir", type=Path, default=None, help="Raw DROID dir for --task vq_lam zero-shot action probe")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/conv_baselines_out"))
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional .npy cache directory (ac_jepa, vq_lam)")
    p.add_argument("--quarantine-json", type=Path, default=None, help="Optional quarantine.json for exact split matching")
    p.add_argument(
        "--droid-quarantine-json",
        type=Path,
        default=None,
        help="Optional DROID quarantine.json for exact DROID probe split matching in vq_lam",
    )
    p.add_argument("--max-episodes", type=int, default=None, help="Max episodes/videos (0 = all; defaults match run_all_h100.sh)")
    p.add_argument("--max-droid-eps", type=int, default=500, help="Max DROID episodes for --task vq_lam linear probe")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--decode-workers", type=int, default=8, help="PyAV decode threads for Stage 1 feature extraction")

    # Shared / per-task training hyperparameters (defaults match exact W-SHARD runs)
    p.add_argument("--epochs", type=int, default=None, help="Epochs for ac_jepa (default 25 full / 6 smoke)")
    p.add_argument("--steps", type=int, default=None, help="Steps for flow_policy (1500) / vq_lam (2500)")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size (256 ac_jepa/vq_lam, 64 flow_policy)")
    p.add_argument("--lr", type=float, default=None, help="Learning rate (3e-4 ac_jepa/flow_policy, 1e-3 vq_lam)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eval-overlay-count", type=int, default=10, help="Number of eval episodes for derived output size check")

    # Task 1 (ac_jepa) knobs
    p.add_argument("--cams", type=str, default="exterior_1_left,wrist_left")
    p.add_argument("--backbone", type=str, default="dinov2_vits14")
    p.add_argument("--ctx-len", type=int, default=4)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--train-stride", type=int, default=2)
    p.add_argument("--vicreg-var-weight", type=float, default=0.0, help="VICReg variance penalty weight (default 0.0 matching 814774b)")
    p.add_argument("--vicreg-cov-weight", type=float, default=0.0, help="VICReg covariance penalty weight (default 0.0 matching 814774b)")

    # Task 2 (flow_policy) knobs
    p.add_argument("--chunk-horizon", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (flow_policy default 8 full / 0 smoke; ac_jepa default 4 full / 0 smoke)")
    p.add_argument("--vision-backbone", type=str, default="resnet18")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--eval-windows-per-ep", type=int, default=8)
    p.add_argument(
        "--state-mode",
        choices=["matched", "92d"],
        default="matched",
        help="'matched' = exact 62D per-arm channels matching train_flow_policy.py; '92d' = full 92D sanitized kinematics",
    )
    p.add_argument(
        "--no-causal-align",
        action="store_true",
        help="Disable causal hardware-timestamp alignment (measure raw unaligned LeRobot Parquet rows)",
    )

    # Task 3 (vq_lam) knobs
    p.add_argument("--num-codes", type=int, default=64)
    p.add_argument("--code-dim", type=int, default=128)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--tiktok-target-fps", type=float, default=10.0)
    p.add_argument("--tiktok-max-frames", type=int, default=150)

    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.task == "ac_jepa":
        run_conv_ac_jepa(args)
    elif args.task == "flow_policy":
        run_conv_flow_policy(args)
    elif args.task == "vq_lam":
        run_conv_vq_lam(args)
    else:
        raise ValueError(f"Unknown task: {args.task}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
