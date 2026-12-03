"""LeRobot <-> W-SHARD: one sealed ``.wshard`` file per episode (Robotics v0.2 Hardened).

Two halves that share one naming rule:

* :func:`convert_dataset` writes a ``LeRobotDataset`` out as one file per
  episode (with real ``meta.fps`` preserved in ``ep.timebase``, all 13 W-SHARD
  dtypes supported including ``uint16`` depth maps and ``bfloat16``, and
  optional short-GOP ``ContentTypeVideo`` encoding via ``video_codec``).
* :class:`WShardDatasetReader` reads those files back *through LeRobot itself*
  (or standalone in pure NumPy environments without ``lerobot`` / ``torch``),
  automatically decoding video channels via minimal enclosing GOPs and bounding
  memory strictly with a per-instance byte-accurate ``OrderedDict`` LRU cache.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .compress import CompressionType
from .types import (
    Channel,
    DType,
    Episode,
    Modality,
    Provenance,
    TimebaseSpec,
    TimebaseType,
    VIDEO_CODEC_CONTENT_TYPE,
)
from .video import decode_video_frames, encode_video_channel
from .wshard import episode_identity, load_wshard, save_wshard

DEFAULT_LEROBOT_CACHE_MB = 512.0


def _build_np_to_dtype() -> Dict[np.dtype, DType]:
    mapping: Dict[np.dtype, DType] = {
        np.dtype("float64"): DType.FLOAT64,
        np.dtype("float32"): DType.FLOAT32,
        np.dtype("float16"): DType.FLOAT16,
        np.dtype("int64"): DType.INT64,
        np.dtype("int32"): DType.INT32,
        np.dtype("int16"): DType.INT16,
        np.dtype("int8"): DType.INT8,
        np.dtype("uint64"): DType.UINT64,
        np.dtype("uint32"): DType.UINT32,
        np.dtype("uint16"): DType.UINT16,
        np.dtype("uint8"): DType.UINT8,
        np.dtype("bool"): DType.BOOL,
    }
    try:
        import ml_dtypes  # type: ignore

        mapping[np.dtype(ml_dtypes.bfloat16)] = DType.BFLOAT16
    except ImportError:
        pass
    return mapping


# All 13 W-SHARD dtypes mapped from NumPy dtypes
_NP_TO_DTYPE: Dict[np.dtype, DType] = _build_np_to_dtype()

# All 13 W-SHARD dtypes mapped from LeRobot / W-SHARD feature dtype strings
_TORCH_DTYPE: Dict[str, str] = {
    "float64": "float64",
    "f64": "float64",
    "float32": "float32",
    "f32": "float32",
    "float16": "float16",
    "f16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "int64": "int64",
    "i64": "int64",
    "int32": "int32",
    "i32": "int32",
    "int16": "int16",
    "i16": "int16",
    "int8": "int8",
    "i8": "int8",
    "uint64": "uint64",
    "u64": "uint64",
    "uint32": "uint32",
    "u32": "uint32",
    "uint16": "uint16",
    "u16": "uint16",
    "uint8": "uint8",
    "u8": "uint8",
    "bool": "bool",
}

_STR_TO_WSHARD_DTYPE: Dict[str, DType] = {
    "float64": DType.FLOAT64,
    "f64": DType.FLOAT64,
    "float32": DType.FLOAT32,
    "f32": DType.FLOAT32,
    "float16": DType.FLOAT16,
    "f16": DType.FLOAT16,
    "bfloat16": DType.BFLOAT16,
    "bf16": DType.BFLOAT16,
    "int64": DType.INT64,
    "i64": DType.INT64,
    "int32": DType.INT32,
    "i32": DType.INT32,
    "int16": DType.INT16,
    "i16": DType.INT16,
    "int8": DType.INT8,
    "i8": DType.INT8,
    "uint64": DType.UINT64,
    "u64": DType.UINT64,
    "uint32": DType.UINT32,
    "u32": DType.UINT32,
    "uint16": DType.UINT16,
    "u16": DType.UINT16,
    "uint8": DType.UINT8,
    "u8": DType.UINT8,
    "bool": DType.BOOL,
}


def _np_dtype_for_canon(canon_name: str) -> np.dtype:
    if canon_name == "bfloat16":
        return DType.BFLOAT16.numpy_dtype
    return np.dtype(canon_name)


def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


# --------------------------------------------------------------------------
# The naming rule. Both directions import it from here, so they cannot drift.
# --------------------------------------------------------------------------


def block_name(lerobot_key: str) -> str:
    """``observation.image`` -> ``signal/image``; ``action`` -> ``action/ctrl``.

    ``reward`` and ``done`` are bare block names in W-SHARD, not namespaced.
    """
    if lerobot_key == "action":
        return "action/ctrl"
    if lerobot_key in ("next.reward", "reward"):
        return "reward"
    if lerobot_key in ("next.done", "done"):
        return "done"
    if lerobot_key.startswith("observation."):
        return "signal/" + lerobot_key[len("observation.") :]
    # next.success and anything else the dataset carries: keep it, under signal/.
    return "signal/" + lerobot_key.replace("next.", "")


def channel_id(lerobot_key: str) -> str:
    """The bare id inside the lane -- what ``load_wshard(channels=[...])`` filters on."""
    name = block_name(lerobot_key)
    for lane in ("signal/", "action/"):
        if name.startswith(lane):
            return name[len(lane) :]
    return name


# --------------------------------------------------------------------------
# Lightweight Local Metadata Loader (works without lerobot or pandas)
# --------------------------------------------------------------------------


@dataclass
class LocalLeRobotMeta:
    """Standalone LeRobot v3 metadata view over ``<root>/meta/``."""

    fps: float
    total_episodes: int
    total_frames: int
    features: Dict[str, Dict[str, Any]]
    episodes: List[Dict[str, Any]]
    tasks: Dict[int, str] = field(default_factory=dict)
    camera_keys: List[str] = field(default_factory=list)
    depth_keys: List[str] = field(default_factory=list)


def load_local_lerobot_meta(root: Union[str, Path]) -> LocalLeRobotMeta:
    """Load LeRobot v3 ``meta/`` from disk without requiring ``lerobot`` or ``pandas``."""
    root_path = Path(root).expanduser()
    meta_dir = root_path / "meta"
    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    features: Dict[str, Dict[str, Any]] = dict(info["features"])
    fps = float(info["fps"])
    total_episodes = int(info["total_episodes"])
    total_frames = int(info.get("total_frames", 0))

    camera_keys: List[str] = []
    depth_keys: List[str] = []
    for k, feat in features.items():
        f_dtype = feat.get("dtype", "")
        vinfo = feat.get("video_info") or {}
        if f_dtype in ("image", "video"):
            camera_keys.append(k)
            if vinfo.get("video.is_depth_map", False):
                depth_keys.append(k)

    episodes: List[Dict[str, Any]] = []
    tasks_map: Dict[int, str] = {}

    ep_dir = meta_dir / "episodes"
    if ep_dir.is_dir():
        import pyarrow.parquet as pq  # type: ignore

        pq_files = sorted(ep_dir.rglob("*.parquet"))
        ep_by_idx: Dict[int, Dict[str, Any]] = {}
        for pqf in pq_files:
            tbl = pq.read_table(
                pqf,
                columns=["episode_index", "dataset_from_index", "dataset_to_index"],
            )
            cols = tbl.to_pydict()
            for idx_i, ep_idx in enumerate(cols["episode_index"]):
                ep_by_idx[int(ep_idx)] = {
                    "episode_index": int(ep_idx),
                    "dataset_from_index": int(cols["dataset_from_index"][idx_i]),
                    "dataset_to_index": int(cols["dataset_to_index"][idx_i]),
                }
        episodes = [ep_by_idx[i] for i in range(total_episodes)]

    tasks_pq = meta_dir / "tasks.parquet"
    tasks_json = meta_dir / "tasks.json"
    if tasks_pq.is_file():
        import pyarrow.parquet as pq  # type: ignore

        ttbl = pq.read_table(tasks_pq)
        tcols = ttbl.to_pydict()
        t_indices = tcols.get("task_index", list(range(ttbl.num_rows)))
        # LeRobot v3 stores task string in pandas index column (__index_level_0__) or 'task'
        t_names = (
            tcols.get("task")
            or tcols.get("__index_level_0__")
            or [str(i) for i in t_indices]
        )
        for ti, tn in zip(t_indices, t_names):
            tasks_map[int(ti)] = str(tn)
    elif tasks_json.is_file():
        tdoc = json.loads(tasks_json.read_text(encoding="utf-8"))
        if isinstance(tdoc, dict):
            for k, v in tdoc.items():
                tasks_map[int(k)] = str(v)

    return LocalLeRobotMeta(
        fps=fps,
        total_episodes=total_episodes,
        total_frames=total_frames,
        features=features,
        episodes=episodes,
        tasks=tasks_map,
        camera_keys=camera_keys,
        depth_keys=depth_keys,
    )


# --------------------------------------------------------------------------
# LeRobot -> W-SHARD
# --------------------------------------------------------------------------


def _data_keys(meta: Any) -> List[str]:
    """Feature keys worth storing: everything except what meta/ already knows."""
    derivable = {"episode_index", "frame_index", "index", "timestamp"}
    return [k for k in meta.features if k not in derivable]


def _as_numpy(value: Any, key: str, meta: Any) -> np.ndarray:
    """One frame's value as the numpy array W-SHARD stores.

    Camera frames arrive CHW from LeRobot's decoder; store HWC, which is the
    layout the feature shape in ``meta`` declares. Safely extracts PyTorch
    ``bfloat16`` and unsigned integer tensors even when ``tensor.numpy()``
    lacks direct ScalarType support.
    """
    camera_keys = set(getattr(meta, "camera_keys", ()))
    if hasattr(value, "numpy"):
        torch = _try_import_torch()
        if (
            torch is not None
            and hasattr(value, "dtype")
            and value.dtype == getattr(torch, "bfloat16", None)
        ):
            raw_u16 = value.detach().cpu().contiguous().view(torch.uint16).numpy()
            bf16_dt = DType.BFLOAT16.numpy_dtype
            arr = raw_u16.view(bf16_dt) if bf16_dt != np.dtype(np.uint16) else raw_u16
        else:
            arr = (
                value.detach().cpu().numpy()
                if hasattr(value, "detach")
                else value.numpy()
            )
    else:
        arr = np.asarray(value)

    if key in camera_keys and arr.ndim == 3:
        # Convert CHW -> HWC when first dim is channels (1, 3, or 4) and H, W > C
        feat_shape = meta.features.get(key, {}).get("shape")
        if feat_shape and len(feat_shape) == 3 and tuple(arr.shape) != tuple(feat_shape):
            arr = np.transpose(arr, (1, 2, 0))
        elif not feat_shape and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
    return arr


def _resolve_channel_wshard_dtype(
    stacked: np.ndarray, key: str, meta: Any
) -> Tuple[DType, np.ndarray]:
    feat_dtype_str = str(meta.features.get(key, {}).get("dtype", "")).strip()
    if feat_dtype_str in ("bfloat16", "bf16"):
        target_np = DType.BFLOAT16.numpy_dtype
        if stacked.dtype == np.dtype(np.float32):
            from .align import _f32_to_bf16

            stacked = _f32_to_bf16(stacked, target_np)
        return DType.BFLOAT16, stacked

    norm_dt = stacked.dtype.newbyteorder("=")
    if norm_dt in _NP_TO_DTYPE:
        return _NP_TO_DTYPE[norm_dt], stacked
    if feat_dtype_str in _STR_TO_WSHARD_DTYPE:
        wdt = _STR_TO_WSHARD_DTYPE[feat_dtype_str]
        return wdt, stacked.astype(wdt.numpy_dtype)
    raise KeyError(
        f"Unsupported feature dtype for {key!r}: array dtype={stacked.dtype}, "
        f"feature dtype={feat_dtype_str!r}"
    )


def convert_dataset(
    repo_id: str,
    out_root: str | Path,
    episodes: Optional[List[int]] = None,
    compression: CompressionType = CompressionType.ZSTD,
    root: Optional[str | Path] = None,
    *,
    video_codec: Optional[str] = None,
    gop_size: int = 30,
    crf: int = 23,
    dataset: Optional[Any] = None,
) -> List[Path]:
    """Write ``repo_id`` as a ``.wshard`` dataset root, one sealed file per episode.

    Produces ``out_root/meta/`` (LeRobot's own, copied verbatim except for
    ``storage_format``) and ``out_root/wshard/episode_%06d.wshard``.

    Args:
        repo_id: LeRobot dataset repository identifier (e.g. ``"lerobot/pusht"``).
        out_root: Destination directory for ``meta/`` + ``wshard/``.
        episodes: Optional subset of episode indices to convert.
        compression: Block compression for tensor blocks (default ``ZSTD``).
        root: Optional local source dataset root passed to ``LeRobotDataset``.
        video_codec: Optional ``"h264"``, ``"av1"``, or ``"mjpeg"`` to encode RGB
            camera streams as keyframe-indexed ``ContentTypeVideo`` blocks instead
            of raw ``uint8[T, H, W, 3]`` tensors.
        gop_size: Keyframe interval when ``video_codec`` is set (default ``30``).
        crf: Video quality parameter when ``video_codec`` is set (default ``23``).
        dataset: Optional pre-instantiated (or duck-typed) ``LeRobotDataset``
            instance, allowing conversion in environments without ``lerobot``.
    """
    import shutil  # noqa: PLC0415

    if video_codec is not None and video_codec not in VIDEO_CODEC_CONTENT_TYPE:
        raise ValueError(
            f"Unsupported video_codec {video_codec!r}; "
            f"expected None or one of {sorted(VIDEO_CODEC_CONTENT_TYPE)}"
        )

    out_root = Path(out_root).expanduser()
    out_dir = out_root / "wshard"
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset is not None:
        ds = dataset
    else:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

        ds = LeRobotDataset(repo_id, root=root, episodes=episodes, return_uint8=True)

    meta = ds.meta
    keys = _data_keys(meta)
    camera_keys = set(getattr(meta, "camera_keys", ()))
    depth_keys = set(getattr(meta, "depth_keys", ()))
    ep_indices = (
        list(episodes) if episodes is not None else list(range(meta.total_episodes))
    )

    offsets: Dict[int, int] = {}
    _acc = 0
    for e in ep_indices:
        offsets[e] = _acc
        r = meta.episodes[e]
        _acc += r["dataset_to_index"] - r["dataset_from_index"]

    src_meta_dir = Path(ds.root) / "meta"
    dst_meta_dir = out_root / "meta"
    if src_meta_dir.is_dir() and src_meta_dir.resolve() != dst_meta_dir.resolve():
        if dst_meta_dir.exists():
            shutil.rmtree(dst_meta_dir)
        shutil.copytree(src_meta_dir, dst_meta_dir)
    if (dst_meta_dir / "info.json").is_file():
        info_path = dst_meta_dir / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["storage_format"] = "wshard"
        info_path.write_text(json.dumps(info, indent=4), encoding="utf-8")

    fps = float(meta.fps)
    written: List[Path] = []
    prev_identity = ""

    for ep_idx in ep_indices:
        row = meta.episodes[ep_idx]
        start, stop = row["dataset_from_index"], row["dataset_to_index"]
        length = stop - start

        frames = [ds[offsets[ep_idx] + i] for i in range(length)]

        ep = Episode(
            id=f"{repo_id.replace('/', '_')}_ep{ep_idx:06d}",
            env_id=repo_id,
            length=length,
            timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=fps),
        )

        for key in keys:
            stacked = np.stack([_as_numpy(f[key], key, meta) for f in frames])
            name = block_name(key)
            ch_short = channel_id(key)

            if name == "reward":
                ep.rewards = Channel(
                    name="reward",
                    dtype=DType.FLOAT32,
                    shape=[],
                    data=stacked.reshape(length).astype(np.float32),
                )
                continue

            if name == "done":
                ep.terminations = Channel(
                    name="done",
                    dtype=DType.UINT8,
                    shape=[],
                    data=stacked.reshape(length).astype(np.uint8),
                )
                continue

            # Optional ContentTypeVideo mode for RGB camera keys
            if (
                video_codec is not None
                and key in camera_keys
                and key not in depth_keys
                and stacked.ndim == 4
                and stacked.shape[3] == 3
                and stacked.dtype == np.uint8
            ):
                ep.observations[ch_short] = encode_video_channel(
                    ch_short,
                    stacked,
                    codec=video_codec,
                    fps=fps,
                    gop_size=gop_size,
                    crf=crf,
                )
                continue

            w_dtype, stacked_typed = _resolve_channel_wshard_dtype(stacked, key, meta)
            modality: Optional[Modality] = None
            if key in depth_keys or (w_dtype == DType.UINT16 and stacked_typed.ndim >= 3):
                modality = Modality.DEPTH
            elif key in camera_keys and w_dtype == DType.UINT8 and stacked_typed.ndim == 4:
                modality = Modality.RGB

            # Collapse trailing [1] scalar shapes on 1-element scalar features if needed?
            # Preserve exact stacked.shape[1:] so reader sees identical feature shape!
            ch = Channel(
                name=ch_short,
                dtype=w_dtype,
                shape=list(stacked_typed.shape[1:]),
                data=stacked_typed,
                modality=modality,
            )
            if name.startswith("action/"):
                ep.actions[ch.name] = ch
            else:
                ep.observations[ch.name] = ch

        ep.provenance = Provenance(
            run_id=f"lerobot_to_wshard:{repo_id}",
            prev_identity=prev_identity,
            source={
                "repo_id": repo_id,
                "episode_index": str(ep_idx),
                "fps": str(meta.fps),
                "dataset_from_index": str(start),
                "keys": json.dumps(keys, sort_keys=True),
            },
        )

        path = out_dir / f"episode_{ep_idx:06d}.wshard"
        save_wshard(ep, path, compression=compression)
        prev_identity = episode_identity(path)
        written.append(path)

    return written


# --------------------------------------------------------------------------
# W-SHARD -> LeRobot (the storage backend)
# --------------------------------------------------------------------------


def _channel_for(ep: Episode, lerobot_key: str) -> Optional[Channel]:
    """The channel in ``ep`` holding ``lerobot_key``, or None if absent."""
    name = block_name(lerobot_key)
    if name == "reward":
        return ep.rewards
    if name == "done":
        return ep.terminations
    cid = channel_id(lerobot_key)
    return ep.actions.get(cid) if name.startswith("action/") else ep.observations.get(cid)


def _resolve_lerobot_helpers():
    """Import LeRobot helper functions when available, else use pure-Python equivalents."""
    try:
        from lerobot.datasets.feature_utils import (  # noqa: PLC0415
            check_delta_timestamps,
            get_delta_indices,
        )
        from lerobot.datasets.utils import resolve_episode_indices  # noqa: PLC0415

        return resolve_episode_indices, check_delta_timestamps, get_delta_indices
    except ImportError:

        def _resolve_episode_indices(
            episodes: Optional[List[int]], total_episodes: int
        ) -> Optional[List[int]]:
            if episodes is None:
                return None
            resolved = [int(e) for e in episodes]
            for e in resolved:
                if e < 0 or e >= total_episodes:
                    raise ValueError(
                        f"Episode index {e} out of range [0, {total_episodes})"
                    )
            return resolved

        def _check_delta_timestamps(
            delta_timestamps: Dict[str, List[float]], fps: float, tolerance_s: float
        ) -> None:
            for key, dts in delta_timestamps.items():
                for dt in dts:
                    err = abs(dt * fps - round(dt * fps)) / fps
                    if err > tolerance_s + 1e-9:
                        raise ValueError(
                            f"delta_timestamp {dt} for {key!r} violates tolerance {tolerance_s}s at {fps} fps"
                        )

        def _get_delta_indices(
            delta_timestamps: Dict[str, List[float]], fps: float
        ) -> Dict[str, List[int]]:
            return {
                key: [round(dt * fps) for dt in dts]
                for key, dts in delta_timestamps.items()
            }

        return _resolve_episode_indices, _check_delta_timestamps, _get_delta_indices


@dataclass
class _LoadedEpisodeBundle:
    """In-memory representation of a loaded episode (arrays + undecoded video channels)."""

    arrays: Dict[str, np.ndarray]
    video_channels: Dict[str, Channel]
    nbytes: int


def _lookup_task_name(tasks_obj: Any, task_idx: int) -> str:
    if tasks_obj is None:
        return ""
    if hasattr(tasks_obj, "iloc"):
        return str(tasks_obj.iloc[task_idx].name)
    if isinstance(tasks_obj, dict):
        return str(tasks_obj.get(task_idx, tasks_obj.get(str(task_idx), "")))
    if isinstance(tasks_obj, (list, tuple)):
        return str(tasks_obj[task_idx])
    return str(task_idx)


def _to_torch_tensor(raw: np.ndarray, canon_dtype: str, torch: Any) -> Any:
    """Convert a NumPy array to a PyTorch tensor across all 13 W-SHARD dtypes."""
    contig = np.ascontiguousarray(raw)
    if canon_dtype == "bfloat16":
        u16 = contig.view(np.uint16)
        return torch.from_numpy(np.array(u16, copy=True)).view(torch.bfloat16)

    target_torch_dt = getattr(torch, canon_dtype, None)
    if canon_dtype in ("uint16", "uint32", "uint64"):
        if target_torch_dt is not None:
            try:
                return torch.from_numpy(np.array(contig, copy=True)).to(target_torch_dt)
            except (TypeError, RuntimeError):
                pass
        # Fallback for older PyTorch (<2.3) lacking unsigned tensor storage
        widen = np.int32 if canon_dtype == "uint16" else np.int64
        return torch.from_numpy(contig.astype(widen, copy=True))

    np_target = _np_dtype_for_canon(canon_dtype)
    casted = np.array(contig, dtype=np_target, copy=True)
    t = torch.from_numpy(casted)
    return t.to(target_torch_dt) if target_torch_dt is not None else t


class WShardDatasetReader:
    """Serve a LeRobot dataset out of one sealed ``.wshard`` file per episode.

    Features in v0.2:
      - Complete 13-dtype support (including ``uint16`` depth maps and ``bfloat16``).
      - Automatic detection of ``ContentTypeVideo`` camera channels, decoding
        requested frames via minimal enclosing GOPs (``decode_video_frames``).
      - Per-instance byte-bounded ``OrderedDict`` LRU cache (``cache_max_mb``,
        defaulting to ``WSHARD_LEROBOT_CACHE_MB`` or ``512`` MiB) with zero
        cross-instance cache leakage and strict ``cache_bytes <= cache_max_bytes``.
    """

    def __init__(
        self,
        meta: Any = None,
        root: Union[str, Path] = "",
        episodes: Optional[List[int]] = None,
        tolerance_s: float = 1e-4,
        delta_timestamps: Optional[Dict[str, List[float]]] = None,
        image_transforms: Optional[Callable] = None,
        return_uint8: bool = False,
        depth_output_unit: str = "mm",
        revision: Optional[str] = None,
        token: Any = None,
        video_backend: Optional[str] = None,
        *,
        cache_max_mb: Optional[float] = None,
    ):
        resolve_episode_indices, check_delta_timestamps, get_delta_indices = (
            _resolve_lerobot_helpers()
        )

        self.root = Path(root).expanduser()
        if meta is None:
            meta = load_local_lerobot_meta(self.root)
        self._meta = meta

        if cache_max_mb is None:
            env_val = os.environ.get("WSHARD_LEROBOT_CACHE_MB")
            resolved_mb = (
                float(env_val)
                if (env_val is not None and env_val.strip() != "")
                else DEFAULT_LEROBOT_CACHE_MB
            )
        else:
            resolved_mb = float(cache_max_mb)

        if not math.isfinite(resolved_mb) or resolved_mb < 0.0:
            raise ValueError(
                f"cache_max_mb must be finite and >= 0, got {cache_max_mb!r}"
            )
        self._cache_max_bytes: int = int(resolved_mb * 1024 * 1024)
        self._cache: "OrderedDict[Any, Tuple[int, Any]]" = OrderedDict()
        self._cache_bytes: int = 0

        self.episodes = resolve_episode_indices(episodes, meta.total_episodes)
        self._image_transforms = image_transforms
        self._return_uint8 = return_uint8
        self._depth_output_unit = depth_output_unit
        self._keys = tuple(_data_keys(meta))
        self._camera_keys = set(getattr(meta, "camera_keys", ()))
        self._depth_keys = set(getattr(meta, "depth_keys", ()))
        self._dtypes: Dict[str, str] = {}
        for k in self._keys:
            if k not in self._camera_keys:
                raw_dt = meta.features[k]["dtype"]
                if raw_dt not in _TORCH_DTYPE:
                    raise KeyError(
                        f"Unsupported feature dtype {raw_dt!r} for key {k!r}"
                    )
                self._dtypes[k] = _TORCH_DTYPE[raw_dt]

        self.delta_indices = None
        if delta_timestamps is not None:
            check_delta_timestamps(delta_timestamps, meta.fps, tolerance_s)
            self.delta_indices = get_delta_indices(delta_timestamps, meta.fps)

        selected = (
            self.episodes
            if self.episodes is not None
            else range(meta.total_episodes)
        )
        rows = [meta.episodes[e] for e in selected]
        self._ep_ids = list(selected)
        self._ep_start = np.array(
            [r["dataset_from_index"] for r in rows], dtype=np.int64
        )
        lengths = np.array(
            [r["dataset_to_index"] - r["dataset_from_index"] for r in rows],
            dtype=np.int64,
        )
        self._lengths = lengths
        self._cum = np.concatenate([[0], np.cumsum(lengths)])

    # -- Cache introspection & management ----------------------------------

    @property
    def cache_bytes(self) -> int:
        """Exact byte count currently held in this reader instance's LRU cache."""
        return self._cache_bytes

    @property
    def cache_max_bytes(self) -> int:
        """Maximum byte budget configured for this reader instance's LRU cache."""
        return self._cache_max_bytes

    def clear_cache(self) -> None:
        """Evict all cached episode arrays and decoded video frames."""
        self._cache.clear()
        self._cache_bytes = 0

    def _cache_get(self, key: Any) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry is None:
            return None
        self._cache.move_to_end(key)
        return entry[1]

    def _cache_put(self, key: Any, value: Any, nbytes: int) -> None:
        if self._cache_max_bytes <= 0 or nbytes > self._cache_max_bytes:
            # Exceeds total cache budget: serve uncached without evicting or overflowing!
            return
        if key in self._cache:
            old_bytes, _ = self._cache.pop(key)
            self._cache_bytes -= old_bytes
        while self._cache and self._cache_bytes + nbytes > self._cache_max_bytes:
            _, (ev_bytes, _) = self._cache.popitem(last=False)
            self._cache_bytes -= ev_bytes
        self._cache[key] = (nbytes, value)
        self._cache_bytes += nbytes

    # -- BaseDatasetReader surface -----------------------------------------

    @property
    def num_frames(self) -> int:
        return int(self._cum[-1])

    @property
    def num_episodes(self) -> int:
        return len(self._ep_ids)

    @property
    def absolute_to_relative_idx(self) -> Optional[Dict[int, int]]:
        if self.episodes is None:
            return None
        return {
            int(self._ep_start[s]) + off: int(self._cum[s]) + off
            for s in range(len(self._ep_ids))
            for off in range(int(self._lengths[s]))
        }

    def get_items(self, indices: List[int]) -> List[dict]:
        return [self.get_item(i) for i in indices]

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int) -> dict:
        return self.get_item(idx)

    def set_image_transforms(self, image_transforms: Optional[Callable]) -> None:
        if image_transforms is not None and not callable(image_transforms):
            raise TypeError("image_transforms must be callable or None.")
        self._image_transforms = image_transforms

    def clear_image_transforms(self) -> None:
        self._image_transforms = None

    # -- Episode & Video GOP loading ---------------------------------------

    def episode_path(self, ep_idx: int) -> Path:
        return self.root / "wshard" / f"episode_{ep_idx:06d}.wshard"

    def _load_episode_bundle(self, ep_idx: int) -> _LoadedEpisodeBundle:
        cache_key = ("ep", ep_idx)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        ep = load_wshard(str(self.episode_path(ep_idx)))
        arrays: Dict[str, np.ndarray] = {}
        video_channels: Dict[str, Channel] = {}
        total_bytes = 0

        for key in self._keys:
            ch = _channel_for(ep, key)
            if ch is None:
                continue
            if ch.is_video:
                video_channels[key] = ch
                total_bytes += int(ch.data.nbytes)
                if ch.video_index is not None:
                    total_bytes += 16 + 32 * len(ch.video_index.entries)
            else:
                arr = np.array(ch.data, copy=True)
                arrays[key] = arr
                total_bytes += int(arr.nbytes)

        bundle = _LoadedEpisodeBundle(
            arrays=arrays, video_channels=video_channels, nbytes=total_bytes
        )
        self._cache_put(cache_key, bundle, total_bytes)
        return bundle

    def _read_video_selection(
        self, ep_idx: int, key: str, ch: Channel, sel: Union[int, List[int]]
    ) -> np.ndarray:
        """Decode requested frame(s) via minimal enclosing GOPs with bounded frame caching."""
        is_single = isinstance(sel, int)
        req_indices = [int(sel)] if is_single else [int(x) for x in sel]

        frames_by_idx: Dict[int, np.ndarray] = {}
        missing: List[int] = []
        seen_missing = set()

        for f_idx in req_indices:
            f_cached = self._cache_get(("vf", ep_idx, key, f_idx))
            if f_cached is not None:
                frames_by_idx[f_idx] = f_cached
            elif f_idx not in seen_missing:
                seen_missing.add(f_idx)
                missing.append(f_idx)

        if missing:
            decoded = decode_video_frames(ch, missing)
            for pos, f_idx in enumerate(missing):
                frame_arr = np.array(decoded[pos], copy=True)
                frames_by_idx[f_idx] = frame_arr
                self._cache_put(("vf", ep_idx, key, f_idx), frame_arr, int(frame_arr.nbytes))

        if is_single:
            return frames_by_idx[req_indices[0]]
        return np.stack([frames_by_idx[i] for i in req_indices], axis=0)

    # -- the actual read ---------------------------------------------------

    def get_item(self, idx: int) -> dict:
        if idx < 0 or idx >= self.num_frames:
            raise IndexError(f"Frame index {idx} out of range [0, {self.num_frames})")

        torch = _try_import_torch()

        slot = int(np.searchsorted(self._cum, idx, side="right") - 1)
        off = idx - int(self._cum[slot])
        ep_idx = self._ep_ids[slot]
        length = int(self._lengths[slot])
        bundle = self._load_episode_bundle(ep_idx)

        item: Dict[str, Any] = {}
        for key in self._keys:
            deltas = None if self.delta_indices is None else self.delta_indices.get(key)
            if deltas is None:
                sel: Union[int, List[int]] = off
            else:
                sel = [min(max(off + d, 0), length - 1) for d in deltas]
                pad_flags = [(off + d < 0) or (off + d >= length) for d in deltas]
                item[f"{key}_is_pad"] = (
                    torch.BoolTensor(pad_flags)
                    if torch is not None
                    else np.asarray(pad_flags, dtype=np.bool_)
                )

            if key in bundle.video_channels:
                raw = self._read_video_selection(
                    ep_idx, key, bundle.video_channels[key], sel
                )
            else:
                raw = bundle.arrays[key][sel]

            if key in self._camera_keys:
                raw_arr = np.asarray(raw)
                chw = (
                    np.transpose(raw_arr, (2, 0, 1))
                    if raw_arr.ndim == 3
                    else np.transpose(raw_arr, (0, 3, 1, 2))
                )
                is_depth = key in self._depth_keys or raw_arr.dtype == np.uint16
                if is_depth:
                    if self._return_uint8:
                        item[key] = (
                            _to_torch_tensor(chw, "uint16", torch)
                            if torch is not None
                            else np.ascontiguousarray(chw)
                        )
                    else:
                        scale = 1000.0 if self._depth_output_unit == "m" else 1.0
                        depth_f32 = np.ascontiguousarray(chw, dtype=np.float32) / scale
                        item[key] = (
                            torch.from_numpy(depth_f32)
                            if torch is not None
                            else depth_f32
                        )
                elif self._return_uint8:
                    u8_chw = np.ascontiguousarray(chw, dtype=np.uint8)
                    item[key] = (
                        torch.from_numpy(u8_chw.copy())
                        if torch is not None
                        else u8_chw.copy()
                    )
                else:
                    f32_chw = np.ascontiguousarray(chw, dtype=np.float32) / np.float32(
                        255.0
                    )
                    item[key] = (
                        torch.from_numpy(f32_chw) if torch is not None else f32_chw
                    )
            else:
                canon_dt = self._dtypes[key]
                if torch is not None:
                    item[key] = _to_torch_tensor(np.asarray(raw), canon_dt, torch)
                else:
                    target_np = _np_dtype_for_canon(canon_dt)
                    if canon_dt == "bfloat16" and np.asarray(raw).dtype == np.uint16:
                        item[key] = np.array(raw, copy=True).view(target_np)
                    else:
                        item[key] = np.asarray(raw, dtype=target_np).copy()

        abs_idx = int(self._ep_start[slot]) + off
        if torch is not None:
            item["episode_index"] = torch.tensor(ep_idx, dtype=torch.int64)
            item["frame_index"] = torch.tensor(off, dtype=torch.int64)
            item["index"] = torch.tensor(abs_idx, dtype=torch.int64)
            item["timestamp"] = torch.tensor(
                off / float(self._meta.fps), dtype=torch.float32
            )
        else:
            item["episode_index"] = np.int64(ep_idx)
            item["frame_index"] = np.int64(off)
            item["index"] = np.int64(abs_idx)
            item["timestamp"] = np.float32(off / float(self._meta.fps))

        if "task_index" in bundle.arrays:
            task_idx = int(np.asarray(bundle.arrays["task_index"][off]).reshape(-1)[0])
            item["task"] = _lookup_task_name(
                getattr(self._meta, "tasks", None), task_idx
            )

        if self._image_transforms is not None:
            for cam in self._camera_keys:
                if cam in item and cam not in self._depth_keys:
                    item[cam] = self._image_transforms(item[cam])
        return item


DATASET_READER = WShardDatasetReader


def localize_root(
    repo_id: str,
    root: Any,
    revision: Optional[str] = None,
    token: Any = None,
    force_cache_sync: bool = False,
) -> Path:
    """Object-store roots are not supported; ``.wshard`` datasets are read locally."""
    raise ValueError("wshard datasets are read from a local root, not an object store")


def register() -> None:
    """Make ``storage_format: "wshard"`` resolvable. Idempotent."""
    from lerobot.datasets.storage import register_dataset_reader  # noqa: PLC0415

    register_dataset_reader("wshard", "wshard.lerobot")
