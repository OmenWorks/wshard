"""ALOHA / ACT & robomimic HDF5 -> W-SHARD Robotics v0.2 Bridge.

Implements ``aloha_hdf5_to_wshard`` per ``docs/ROBOTICS_V02_SPEC.md`` §5.2A:
- Auto-detects single-episode ALOHA / ACT HDF5 (``/observations``) vs multi-demo
  robomimic HDF5 (``/data/demo_*``).
- Supports both uncompressed ``uint8[T, H, W, 3]`` RGB camera datasets and
  ALOHA compressed JPEG camera datasets (``compress=True``), including
  zero-recompression passthrough into ``ContentTypeVideo`` (``codec="mjpeg"``)
  when ``video_codec="mjpeg"``, or short-GOP H.264/AV1 encoding via
  ``encode_video_channel``.
- Preserves timestamps (``/timestamps`` or ``/observations/timestamps``),
  language task annotations (``attrs["task"]`` / ``/language_raw`` -> ``event/language``),
  and cryptographic ``Provenance`` (including SHA-256 of the source HDF5 file).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from .compress import CompressionType
from .types import (
    Channel,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_PACKET_BYTES,
    Modality,
    Provenance,
    TimebaseSpec,
    TimebaseType,
    VIDEO_CODEC_CONTENT_TYPE,
    VIDEO_FLAG_KEYFRAME,
    VideoFrameEntry,
    VideoIndex,
    VideoMeta,
)
from .video import _import_pil_image, encode_video_channel
from .wshard import episode_identity, save_wshard


def _import_h5py():
    try:
        import h5py  # type: ignore

        return h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required for ALOHA / robomimic HDF5 conversion. "
            "Install with: pip install h5py"
        ) from exc


def _build_np_to_dtype_map() -> Dict[np.dtype, DType]:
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


_NP_TO_DTYPE = _build_np_to_dtype_map()


def _np_to_wshard_dtype(dt: np.dtype, context: str) -> DType:
    norm = dt.newbyteorder("=")
    if norm in _NP_TO_DTYPE:
        return _NP_TO_DTYPE[norm]
    raise ValueError(f"Unsupported NumPy dtype {dt!r} for {context}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _decode_str_attr(val: Any) -> str:
    """Normalize an HDF5 attribute or scalar/1-element dataset value to UTF-8 str."""
    if val is None:
        return ""
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return ""
        if val.ndim == 0:
            val = val.item()
        else:
            # Join or pick first non-empty string if constant across episode
            flat = [_decode_str_attr(x) for x in val.flat]
            non_empty = [s for s in flat if s]
            return non_empty[0] if non_empty else ""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).rstrip(b"\x00").decode("utf-8", errors="replace").strip()
    if isinstance(val, str):
        return val.rstrip("\x00").strip()
    return str(val).strip()


def _extract_jpeg_bytes(item: Any, explicit_len: Optional[int] = None) -> bytes:
    """Extract standalone JPEG frame bytes from an HDF5 compressed image entry.

    Handles:
      - variable-length ``bytes`` / ``np.bytes_`` / ``vlen uint8`` arrays
      - Mobile ALOHA fixed-width zero-padded ``uint8[T, max_len]`` rows (with or
        without ``compress_len``).
    """
    if isinstance(item, (bytes, bytearray, np.bytes_)):
        raw = bytes(item)
    else:
        arr = np.asarray(item)
        if arr.dtype == object and arr.size == 1:
            return _extract_jpeg_bytes(arr.flat[0], explicit_len=explicit_len)
        raw = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()

    if explicit_len is not None:
        if explicit_len < 0 or explicit_len > len(raw):
            raise ValueError(
                f"Invalid compress_len {explicit_len} for buffer of size {len(raw)}"
            )
        return raw[:explicit_len]

    # Trim zero-padding added by fixed-width HDF5 uint8[T, max_len] tables:
    # JPEG EOI marker is 0xFF 0xD9 (0xD9 != 0x00, so rstrip(b"\\x00") never eats EOI).
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8" and raw[-2:] != b"\xff\xd9":
        trimmed = raw.rstrip(b"\x00")
        if trimmed.endswith(b"\xff\xd9"):
            return trimmed
    return raw


def _build_passthrough_mjpeg_channel(
    name: str,
    jpeg_packets: Sequence[bytes],
    *,
    fps: float,
    timestamps_ns: Optional[np.ndarray] = None,
    pts_only_ns: Optional[np.ndarray] = None,
) -> Channel:
    """Build a ``ContentTypeVideo`` MJPEG channel directly from compressed JPEG frames
    with ZERO pixel recompression (Spec §1.2 & §5.2A)."""
    T = len(jpeg_packets)
    if T > MAX_VIDEO_FRAMES:
        raise ValueError(
            f"Camera '{name}' frame count {T} exceeds MAX_VIDEO_FRAMES ({MAX_VIDEO_FRAMES})"
        )
    if T == 0:
        raise ValueError(f"Camera '{name}' contains 0 frames")

    Image = _import_pil_image()
    with Image.open(io.BytesIO(jpeg_packets[0])) as img0:
        W, H = img0.size
    if W <= 0 or H <= 0:
        raise ValueError(f"Invalid JPEG dimensions {W}x{H} for camera '{name}'")

    ch_ts: Optional[np.ndarray] = None
    if timestamps_ns is not None:
        pts_ns_arr = np.asarray(timestamps_ns, dtype=np.int64).copy()
        ch_ts = pts_ns_arr.copy()
    elif pts_only_ns is not None:
        pts_ns_arr = np.asarray(pts_only_ns, dtype=np.int64).copy()
    else:
        pts_ns_arr = np.round(
            np.arange(T, dtype=np.float64) * (1e9 / float(fps))
        ).astype(np.int64)

    bitstream_buf = bytearray()
    entries: List[VideoFrameEntry] = []

    for i, pkt in enumerate(jpeg_packets):
        if not pkt:
            raise ValueError(f"Empty JPEG packet at frame {i} for camera '{name}'")
        if len(pkt) > MAX_VIDEO_PACKET_BYTES:
            raise ValueError(
                f"JPEG packet at frame {i} size {len(pkt)} exceeds "
                f"MAX_VIDEO_PACKET_BYTES ({MAX_VIDEO_PACKET_BYTES})"
            )
        with Image.open(io.BytesIO(pkt)) as im:
            pw, ph = im.size
        if (pw, ph) != (W, H):
            raise ValueError(
                f"Camera '{name}' frame {i} dimensions {pw}x{ph} != frame 0 {W}x{H}"
            )
        byte_offset = len(bitstream_buf)
        bitstream_buf.extend(pkt)
        entries.append(
            VideoFrameEntry(
                frame_idx=i,
                flags=VIDEO_FLAG_KEYFRAME,
                pts_ns=int(pts_ns_arr[i]),
                byte_offset=byte_offset,
                byte_len=len(pkt),
            )
        )

    bitstream = bytes(bitstream_buf)
    vidx = VideoIndex(entries=entries)
    vidx.validate(bitstream_len=len(bitstream))

    vmeta = VideoMeta(
        codec="mjpeg",
        pix_fmt="yuv420p",
        width=int(W),
        height=int(H),
        gop_size=1,
        fps=float(fps),
        codec_config_b64=None,
    )

    return Channel(
        name=name,
        dtype=DType.UINT8,
        shape=[int(H), int(W), 3],
        data=np.frombuffer(bitstream, dtype=np.uint8).copy(),
        modality=Modality.VIDEO,
        content_type=VIDEO_CODEC_CONTENT_TYPE["mjpeg"],
        video=vmeta,
        video_index=vidx,
        timestamps_ns=ch_ts,
    )


def _decode_jpeg_packets_to_rgb(name: str, jpeg_packets: Sequence[bytes]) -> np.ndarray:
    """Decode compressed JPEG packets into a contiguous ``uint8[T, H, W, 3]`` RGB array."""
    Image = _import_pil_image()
    frames: List[np.ndarray] = []
    expected_shape: Optional[Tuple[int, int, int]] = None
    for i, pkt in enumerate(jpeg_packets):
        with Image.open(io.BytesIO(pkt)) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if expected_shape is None:
            expected_shape = rgb.shape
        elif rgb.shape != expected_shape:
            raise ValueError(
                f"Camera '{name}' frame {i} shape {rgb.shape} != expected {expected_shape}"
            )
        frames.append(rgb)
    if not frames:
        raise ValueError(f"Camera '{name}' contains 0 frames")
    return np.stack(frames, axis=0)


def _convert_timestamps_dataset(raw_ts: np.ndarray, expected_len: int) -> np.ndarray:
    """Convert HDF5 timestamps (seconds float or ns int64) to 1-D int64 nanoseconds."""
    arr = np.asarray(raw_ts)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"Timestamps dataset must be 1-D, got shape {arr.shape}")
    if len(arr) != expected_len:
        raise ValueError(
            f"Timestamps length {len(arr)} does not match episode length {expected_len}"
        )
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Timestamps dataset contains NaN or Inf")
        ts_ns = np.array([round(float(t) * 1e9) for t in arr], dtype=np.int64)
    elif np.issubdtype(arr.dtype, np.integer):
        ts_ns = arr.astype(np.int64)
    else:
        raise ValueError(f"Unsupported timestamps dtype: {arr.dtype}")

    if len(ts_ns) > 1 and bool(np.any(ts_ns[1:] < ts_ns[:-1])):
        raise ValueError("Timestamps in HDF5 must be monotonic non-decreasing")
    return ts_ns


def _detect_layout(h5_root: Any, h5py_mod: Any) -> Literal["aloha", "robomimic"]:
    if "observations" in h5_root and isinstance(
        h5_root["observations"], h5py_mod.Group
    ):
        return "aloha"
    if "data" in h5_root and isinstance(h5_root["data"], h5py_mod.Group):
        data_grp = h5_root["data"]
        if any(
            k.startswith("demo_") and isinstance(data_grp[k], h5py_mod.Group)
            for k in data_grp.keys()
        ):
            return "robomimic"
    raise ValueError(
        "Unable to auto-detect HDF5 layout: expected '/observations' group (aloha) "
        "or '/data/demo_*' groups (robomimic)"
    )


def _convert_aloha_single(
    h5_root: Any,
    h5py_mod: Any,
    hdf5_path: Path,
    output_path: Path,
    *,
    fps: float,
    video_codec: Optional[str],
    gop_size: int,
    crf: int,
    compression: CompressionType,
    env_id: str,
    source_sha256: str,
) -> List[Path]:
    if "observations" not in h5_root or not isinstance(
        h5_root["observations"], h5py_mod.Group
    ):
        raise ValueError(f"ALOHA HDF5 {hdf5_path} missing '/observations' group")

    obs_grp = h5_root["observations"]
    root_compress = bool(h5_root.attrs.get("compress", False))

    observations: Dict[str, Channel] = {}
    actions: Dict[str, Channel] = {}
    inferred_length: Optional[int] = None

    def _record_len(n: int, label: str) -> None:
        nonlocal inferred_length
        if n <= 0:
            raise ValueError(f"{label} has invalid length {n}")
        if inferred_length is None:
            inferred_length = n
        elif n != inferred_length:
            raise ValueError(
                f"{label} length {n} mismatches episode length {inferred_length}"
            )

    # 1. Proprioception & non-image observations under /observations
    proprio_keys = ("qpos", "qvel", "effort")
    for key in sorted(obs_grp.keys()):
        if key in ("images", "timestamps"):
            continue
        obj = obs_grp[key]
        if not isinstance(obj, h5py_mod.Dataset):
            continue
        arr = np.asarray(obj[...])
        if arr.ndim == 0:
            continue
        _record_len(int(arr.shape[0]), f"/observations/{key}")
        dt = _np_to_wshard_dtype(arr.dtype, f"/observations/{key}")
        modality = (
            Modality.PROPRIOCEPTION
            if key in proprio_keys or dt in (DType.FLOAT32, DType.FLOAT64, DType.FLOAT16)
            else None
        )
        observations[key] = Channel(
            name=key,
            dtype=dt,
            shape=list(arr.shape[1:]),
            data=arr,
            modality=modality,
        )

    # Resolve optional /timestamps or /observations/timestamps early so video WVID
    # pts_ns matches episode-level timestamps_ns when both are present.
    ts_ds = None
    if "timestamps" in h5_root and isinstance(h5_root["timestamps"], h5py_mod.Dataset):
        ts_ds = h5_root["timestamps"]
    elif "timestamps" in obs_grp and isinstance(
        obs_grp["timestamps"], h5py_mod.Dataset
    ):
        ts_ds = obs_grp["timestamps"]

    early_ts_ns: Optional[np.ndarray] = None
    if ts_ds is not None:
        raw_ts_arr = np.asarray(ts_ds[...])
        _record_len(
            int(raw_ts_arr.shape[0]), "/timestamps"
        )
        early_ts_ns = _convert_timestamps_dataset(raw_ts_arr, int(raw_ts_arr.shape[0]))

    # 2. Camera observations under /observations/images/<cam>
    if "images" in obs_grp and isinstance(obs_grp["images"], h5py_mod.Group):
        img_grp = obs_grp["images"]
        grp_compress = bool(img_grp.attrs.get("compress", False))
        cam_names = sorted(img_grp.keys())

        # Optional Mobile ALOHA /compress_len [num_cams, T] table
        global_compress_len: Optional[np.ndarray] = None
        if "compress_len" in h5_root and isinstance(
            h5_root["compress_len"], h5py_mod.Dataset
        ):
            cl = np.asarray(h5_root["compress_len"][...])
            if cl.ndim == 2 and cl.shape[0] == len(cam_names):
                global_compress_len = cl

        for cam_idx, cam in enumerate(cam_names):
            ds = img_grp[cam]
            if not isinstance(ds, h5py_mod.Dataset):
                continue
            ds_compress = bool(ds.attrs.get("compress", False))
            is_compressed = (
                ds_compress
                or grp_compress
                or root_compress
                or ds.ndim in (1, 2)
                or ds.dtype == object
            )

            T_cam = int(ds.shape[0])
            _record_len(T_cam, f"/observations/images/{cam}")

            if is_compressed:
                per_cam_lens: Optional[np.ndarray] = None
                if "compress_len" in ds.attrs:
                    attr_cl = np.asarray(ds.attrs["compress_len"])
                    if attr_cl.ndim == 1 and len(attr_cl) == T_cam:
                        per_cam_lens = attr_cl
                elif (
                    global_compress_len is not None
                    and global_compress_len.shape[1] == T_cam
                ):
                    per_cam_lens = global_compress_len[cam_idx]

                raw_rows = ds[...]
                jpeg_packets = [
                    _extract_jpeg_bytes(
                        raw_rows[t],
                        explicit_len=(
                            int(per_cam_lens[t]) if per_cam_lens is not None else None
                        ),
                    )
                    for t in range(T_cam)
                ]

                if video_codec == "mjpeg":
                    observations[cam] = _build_passthrough_mjpeg_channel(
                        cam, jpeg_packets, fps=fps, pts_only_ns=early_ts_ns
                    )
                elif video_codec is not None:
                    rgb_frames = _decode_jpeg_packets_to_rgb(cam, jpeg_packets)
                    vch = encode_video_channel(
                        cam,
                        rgb_frames,
                        codec=video_codec,
                        fps=fps,
                        gop_size=gop_size,
                        crf=crf,
                        timestamps_ns=early_ts_ns,
                    )
                    vch.timestamps_ns = None
                    observations[cam] = vch
                else:
                    rgb_frames = _decode_jpeg_packets_to_rgb(cam, jpeg_packets)
                    observations[cam] = Channel(
                        name=cam,
                        dtype=DType.UINT8,
                        shape=list(rgb_frames.shape[1:]),
                        data=rgb_frames,
                        modality=Modality.RGB,
                    )
            else:
                rgb_frames = np.asarray(ds[...])
                if rgb_frames.ndim != 4 or rgb_frames.shape[3] != 3 or rgb_frames.dtype != np.uint8:
                    raise ValueError(
                        f"/observations/images/{cam} expected uint8[T, H, W, 3], "
                        f"got shape={rgb_frames.shape}, dtype={rgb_frames.dtype}"
                    )
                if video_codec is not None:
                    vch = encode_video_channel(
                        cam,
                        rgb_frames,
                        codec=video_codec,
                        fps=fps,
                        gop_size=gop_size,
                        crf=crf,
                        timestamps_ns=early_ts_ns,
                    )
                    vch.timestamps_ns = None
                    observations[cam] = vch
                else:
                    observations[cam] = Channel(
                        name=cam,
                        dtype=DType.UINT8,
                        shape=list(rgb_frames.shape[1:]),
                        data=rgb_frames,
                        modality=Modality.RGB,
                    )

    # 3. Action dataset (/action or /actions)
    for act_key in ("action", "actions"):
        if act_key in h5_root and isinstance(h5_root[act_key], h5py_mod.Dataset):
            act_arr = np.asarray(h5_root[act_key][...])
            _record_len(int(act_arr.shape[0]), f"/{act_key}")
            actions["ctrl"] = Channel(
                name="ctrl",
                dtype=_np_to_wshard_dtype(act_arr.dtype, f"/{act_key}"),
                shape=list(act_arr.shape[1:]),
                data=act_arr,
            )
            break

    if inferred_length is None:
        raise ValueError(f"ALOHA HDF5 {hdf5_path} contains no non-empty datasets")

    ep_id = hdf5_path.stem or "aloha_ep0"
    resolved_env_id = env_id or _decode_str_attr(h5_root.attrs.get("env_id"))
    ep = Episode(
        id=ep_id,
        env_id=resolved_env_id,
        length=inferred_length,
        timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=float(fps)),
    )
    ep.observations = observations
    ep.actions = actions

    if early_ts_ns is not None:
        ep.timestamps_ns = early_ts_ns
        if len(early_ts_ns) > 0 and int(early_ts_ns[0]) > 0:
            ep.timebase.epoch_ns_str = str(int(early_ts_ns[0]))

    # 5. Optional attrs["task"] / /language_raw -> event/language covering [0, duration_ns)
    task_str = _decode_str_attr(h5_root.attrs.get("task"))
    if not task_str and "language_instruction" in h5_root.attrs:
        task_str = _decode_str_attr(h5_root.attrs.get("language_instruction"))
    if not task_str and "language_raw" in h5_root:
        lr_obj = h5_root["language_raw"]
        if isinstance(lr_obj, h5py_mod.Dataset):
            task_str = _decode_str_attr(lr_obj[...])

    if task_str:
        step_ns = max(1, round(1e9 / float(fps)))
        if ep.timestamps_ns is not None and len(ep.timestamps_ns) > 0:
            span_ns = int(ep.timestamps_ns[-1]) - int(ep.timestamps_ns[0])
            duration_ns = max(step_ns, span_ns + step_ns)
        else:
            duration_ns = max(1, round(inferred_length * 1e9 / float(fps)))
        ep.events["language"] = EventTrack(
            name="language",
            segments=[
                EventSegment(start_ns=0, end_ns=duration_ns, label=task_str, meta={})
            ],
        )

    ep.provenance = Provenance(
        run_id="aloha_hdf5_to_wshard",
        source={
            "layout": "aloha",
            "source_file": hdf5_path.name,
            "source_sha256": source_sha256,
        },
    )

    out_file = (
        output_path / f"{ep_id}.wshard" if output_path.is_dir() else output_path
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_wshard(ep, out_file, compression=compression)
    return [out_file]


def _demo_sort_key(name: str) -> Tuple[int, int, str]:
    suffix = name[5:] if name.startswith("demo_") else name
    if suffix.isdigit():
        return (0, int(suffix), name)
    return (1, 0, name)


def _resolve_robomimic_env_id(data_grp: Any, env_id: str) -> str:
    if env_id:
        return env_id
    env_attr = _decode_str_attr(data_grp.attrs.get("env"))
    if env_attr:
        return env_attr
    env_args_raw = _decode_str_attr(data_grp.attrs.get("env_args"))
    if env_args_raw:
        try:
            doc = json.loads(env_args_raw)
            if isinstance(doc, dict) and isinstance(doc.get("env_name"), str):
                return doc["env_name"]
        except Exception:
            pass
    return ""


def _convert_robomimic_multi(
    h5_root: Any,
    h5py_mod: Any,
    hdf5_path: Path,
    output_dir: Path,
    *,
    fps: float,
    video_codec: Optional[str],
    gop_size: int,
    crf: int,
    compression: CompressionType,
    env_id: str,
    source_sha256: str,
) -> List[Path]:
    if "data" not in h5_root or not isinstance(h5_root["data"], h5py_mod.Group):
        raise ValueError(f"robomimic HDF5 {hdf5_path} missing '/data' group")

    data_grp = h5_root["data"]
    demo_names = sorted(
        [
            k
            for k in data_grp.keys()
            if k.startswith("demo_") and isinstance(data_grp[k], h5py_mod.Group)
        ],
        key=_demo_sort_key,
    )
    if not demo_names:
        raise ValueError(f"robomimic HDF5 {hdf5_path} contains no '/data/demo_*' groups")

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_env_id = _resolve_robomimic_env_id(data_grp, env_id)
    global_task = _decode_str_attr(data_grp.attrs.get("task")) or _decode_str_attr(
        h5_root.attrs.get("task")
    )

    written: List[Path] = []
    prev_identity = ""

    for demo_name in demo_names:
        demo_grp = data_grp[demo_name]
        observations: Dict[str, Channel] = {}
        actions: Dict[str, Channel] = {}
        rewards: Optional[Channel] = None
        terminations: Optional[Channel] = None
        inferred_length: Optional[int] = None

        def _record_len(n: int, label: str) -> None:
            nonlocal inferred_length
            if n <= 0:
                raise ValueError(f"{label} has invalid length {n}")
            if inferred_length is None:
                inferred_length = n
            elif n != inferred_length:
                raise ValueError(
                    f"{label} length {n} mismatches demo '{demo_name}' length {inferred_length}"
                )

        if "obs" in demo_grp and isinstance(demo_grp["obs"], h5py_mod.Group):
            obs_grp = demo_grp["obs"]
            for obs_key in sorted(obs_grp.keys()):
                ds = obs_grp[obs_key]
                if not isinstance(ds, h5py_mod.Dataset):
                    continue
                arr = np.asarray(ds[...])
                _record_len(int(arr.shape[0]), f"/data/{demo_name}/obs/{obs_key}")

                if arr.ndim == 4 and arr.shape[3] == 3 and arr.dtype == np.uint8:
                    if video_codec is not None:
                        observations[obs_key] = encode_video_channel(
                            obs_key,
                            arr,
                            codec=video_codec,
                            fps=fps,
                            gop_size=gop_size,
                            crf=crf,
                        )
                    else:
                        observations[obs_key] = Channel(
                            name=obs_key,
                            dtype=DType.UINT8,
                            shape=list(arr.shape[1:]),
                            data=arr,
                            modality=Modality.RGB,
                        )
                elif arr.ndim in (3, 4) and arr.dtype == np.uint16:
                    observations[obs_key] = Channel(
                        name=obs_key,
                        dtype=DType.UINT16,
                        shape=list(arr.shape[1:]),
                        data=arr,
                        modality=Modality.DEPTH,
                    )
                else:
                    dt = _np_to_wshard_dtype(
                        arr.dtype, f"/data/{demo_name}/obs/{obs_key}"
                    )
                    observations[obs_key] = Channel(
                        name=obs_key,
                        dtype=dt,
                        shape=list(arr.shape[1:]),
                        data=arr,
                        modality=Modality.PROPRIOCEPTION,
                    )

        if "actions" in demo_grp and isinstance(demo_grp["actions"], h5py_mod.Dataset):
            act_arr = np.asarray(demo_grp["actions"][...])
            _record_len(int(act_arr.shape[0]), f"/data/{demo_name}/actions")
            actions["ctrl"] = Channel(
                name="ctrl",
                dtype=_np_to_wshard_dtype(act_arr.dtype, f"/data/{demo_name}/actions"),
                shape=list(act_arr.shape[1:]),
                data=act_arr,
            )

        if "rewards" in demo_grp and isinstance(demo_grp["rewards"], h5py_mod.Dataset):
            rew_raw = np.asarray(demo_grp["rewards"][...])
            T_rew = int(rew_raw.shape[0])
            _record_len(T_rew, f"/data/{demo_name}/rewards")
            if rew_raw.size != T_rew:
                raise ValueError(
                    f"/data/{demo_name}/rewards must be scalar per step, got shape {rew_raw.shape}"
                )
            rewards = Channel(
                name="reward",
                dtype=DType.FLOAT32,
                shape=[],
                data=rew_raw.reshape(T_rew).astype(np.float32),
            )

        if "dones" in demo_grp and isinstance(demo_grp["dones"], h5py_mod.Dataset):
            done_raw = np.asarray(demo_grp["dones"][...])
            T_done = int(done_raw.shape[0])
            _record_len(T_done, f"/data/{demo_name}/dones")
            if done_raw.size != T_done:
                raise ValueError(
                    f"/data/{demo_name}/dones must be scalar per step, got shape {done_raw.shape}"
                )
            terminations = Channel(
                name="done",
                dtype=DType.BOOL,
                shape=[],
                data=done_raw.reshape(T_done).astype(np.bool_),
            )

        if inferred_length is None:
            raise ValueError(f"robomimic demo '{demo_name}' contains no datasets")

        ep = Episode(
            id=f"{hdf5_path.stem}_{demo_name}" if hdf5_path.stem else demo_name,
            env_id=resolved_env_id,
            length=inferred_length,
            timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=float(fps)),
        )
        ep.observations = observations
        ep.actions = actions
        ep.rewards = rewards
        ep.terminations = terminations

        demo_task = _decode_str_attr(demo_grp.attrs.get("task")) or global_task
        if demo_task:
            duration_ns = max(1, round(inferred_length * 1e9 / float(fps)))
            ep.events["language"] = EventTrack(
                name="language",
                segments=[
                    EventSegment(
                        start_ns=0, end_ns=duration_ns, label=demo_task, meta={}
                    )
                ],
            )

        ep.provenance = Provenance(
            run_id="aloha_hdf5_to_wshard",
            prev_identity=prev_identity,
            source={
                "demo": demo_name,
                "layout": "robomimic",
                "source_file": hdf5_path.name,
                "source_sha256": source_sha256,
            },
        )

        out_path = output_dir / f"{demo_name}.wshard"
        save_wshard(ep, out_path, compression=compression)
        prev_identity = episode_identity(out_path)
        written.append(out_path)

    return written


def aloha_hdf5_to_wshard(
    hdf5_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    layout: Literal["auto", "aloha", "robomimic"] = "auto",
    fps: float = 50.0,
    video_codec: Optional[str] = None,
    gop_size: int = 30,
    crf: int = 23,
    compression: CompressionType = CompressionType.ZSTD,
    env_id: str = "",
) -> List[Path]:
    """Convert an ALOHA / ACT or robomimic HDF5 file to sealed ``.wshard`` episode(s).

    Args:
        hdf5_path: Source ``.hdf5`` / ``.h5`` path.
        output_path: Destination ``.wshard`` file path (for ``"aloha"``) or output
            directory (for ``"robomimic"``).
        layout: ``"auto"``, ``"aloha"``, or ``"robomimic"``.
        fps: Nominal sampling rate in Hz (default ``50.0`` for ALOHA).
        video_codec: ``None`` (store raw ``uint8[T, H, W, 3]`` RGB tensors) or
            ``"h264"`` / ``"av1"`` / ``"mjpeg"`` (store ``ContentTypeVideo``).
            When ``video_codec == "mjpeg"`` and the ALOHA dataset already stores
            compressed JPEG frames, JPEG payloads pass straight into
            ``ContentTypeVideo`` with zero recompression.
        gop_size: Keyframe interval for video encoding (default ``30``).
        crf: Video quality parameter (default ``23``).
        compression: Block compression for non-video blocks (default ``ZSTD``).
        env_id: Optional environment identifier override.

    Returns:
        Sorted list of written ``Path`` objects.
    """
    if layout not in ("auto", "aloha", "robomimic"):
        raise ValueError(
            f"Unsupported layout {layout!r}; expected 'auto', 'aloha', or 'robomimic'"
        )
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if video_codec is not None and video_codec not in VIDEO_CODEC_CONTENT_TYPE:
        raise ValueError(
            f"Unsupported video_codec {video_codec!r}; "
            f"expected None or one of {sorted(VIDEO_CODEC_CONTENT_TYPE)}"
        )

    src_path = Path(hdf5_path).expanduser()
    if not src_path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {src_path}")

    h5py_mod = _import_h5py()
    source_sha256 = _sha256_file(src_path)
    dst_path = Path(output_path).expanduser()

    with h5py_mod.File(src_path, "r") as h5f:
        resolved_layout: Literal["aloha", "robomimic"] = (
            _detect_layout(h5f, h5py_mod) if layout == "auto" else layout
        )
        if resolved_layout == "aloha":
            return _convert_aloha_single(
                h5f,
                h5py_mod,
                src_path,
                dst_path,
                fps=float(fps),
                video_codec=video_codec,
                gop_size=gop_size,
                crf=crf,
                compression=compression,
                env_id=env_id,
                source_sha256=source_sha256,
            )
        return _convert_robomimic_multi(
            h5f,
            h5py_mod,
            src_path,
            dst_path,
            fps=float(fps),
            video_codec=video_codec,
            gop_size=gop_size,
            crf=crf,
            compression=compression,
            env_id=env_id,
            source_sha256=source_sha256,
        )


__all__ = ["aloha_hdf5_to_wshard"]
