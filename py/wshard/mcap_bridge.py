"""ROS2 / MCAP Multi-Rate -> W-SHARD Robotics v0.2 Bridge.

Implements ``mcap_to_wshard`` per ``docs/ROBOTICS_V02_SPEC.md`` §5.2B & §2.3:
- Reads multi-rate MCAP files via ``mcap.reader.make_reader``, ordering messages
  by ``publish_time`` (when > 0) else ``log_time`` in nanoseconds.
- Built-in decoders for JSON-encoded MCAP channels (``message_encoding == "json"``)
  AND standard ROS2 OMG XCDR1 (``cdr``) schemas:
    * ``sensor_msgs/msg/JointState``
    * ``sensor_msgs/msg/Imu``
    * ``sensor_msgs/msg/Image``
    * ``sensor_msgs/msg/CompressedImage``
    * ``geometry_msgs/msg/Twist`` (and ``TwistStamped``)
    * ``std_msgs/msg/Float32MultiArray``
    * ``std_msgs/msg/Float64MultiArray``
    * ``std_msgs/msg/String``
  plus caller-supplied ``decoders`` override.
- Stores every sensor/action topic at its native sampling rate with its own
  ``time/<lane>/<ch>`` ``int64`` ns block and estimated ``sampling_rate_hz``.
- Zero-recompression MJPEG passthrough for ``CompressedImage`` JPEG streams when
  ``video_codec == "mjpeg"``.
- Enforces the §2.3 coordinate-frame rule: always records ``epoch_ns_str = str(t0_ns)``
  and always stores ``event/*`` segment timestamps relative to ``t0_ns`` (even when
  ``relative_timestamps=False`` keeps raw Unix ``int64`` ns in ``time/*`` blocks),
  guaranteeing canonical JSON ``±(2^53 - 1)`` safety and seamless ``active_events()``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .aloha import (
    _build_passthrough_mjpeg_channel,
    _decode_jpeg_packets_to_rgb,
    _np_to_wshard_dtype,
    _sha256_file,
)
from .compress import CompressionType
from .types import (
    Channel,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    Modality,
    Provenance,
    TimebaseSpec,
    TimebaseType,
    VIDEO_CODEC_CONTENT_TYPE,
    _validate_event_track_name,
)
from .video import encode_video_channel
from .wshard import save_wshard


def _import_mcap_reader():
    try:
        from mcap.reader import make_reader  # type: ignore

        return make_reader
    except ImportError as exc:
        raise ImportError(
            "mcap is required for ROS2 / MCAP conversion. Install with: pip install mcap"
        ) from exc


# ============================================================
# Internal Decoded Payload Envelopes
# ============================================================


@dataclass
class _DecodedNumeric:
    array: np.ndarray
    modality: Optional[Modality] = None


@dataclass
class _DecodedRawImage:
    array: np.ndarray
    modality: Modality = Modality.RGB


@dataclass
class _DecodedCompressedImage:
    fmt: str
    data: bytes


@dataclass
class _DecodedEvent:
    label: str
    end_ns: Optional[int] = None
    duration_ns: Optional[int] = None
    point: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


_DecodedItem = Union[
    _DecodedNumeric, _DecodedRawImage, _DecodedCompressedImage, _DecodedEvent
]


# ============================================================
# OMG XCDR1 (ROS2 "cdr") Reader & Writer Helpers
# ============================================================


class _CdrReader:
    """Zero-dependency OMG XCDR1 binary reader for ROS2 serialized messages."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 4:
            raise ValueError(
                f"CDR payload too short ({len(data)} bytes < 4-byte encapsulation header)"
            )
        encap_hi = data[0]
        encap_lo = data[1]
        if encap_hi != 0x00 or encap_lo not in (0x00, 0x01):
            raise ValueError(
                f"Unsupported CDR encapsulation header (only XCDR1 CDR_BE/CDR_LE supported): {data[:4].hex()}"
            )
        self._endian = "<" if (encap_lo & 0x01) else ">"
        self._buf = memoryview(data)
        self._origin = 4
        self._pos = 4

    @property
    def endian(self) -> str:
        return self._endian

    def _align(self, alignment: int) -> None:
        if alignment > 1:
            rel = self._pos - self._origin
            rem = rel % alignment
            if rem != 0:
                self._pos += alignment - rem
            if self._pos > len(self._buf):
                raise ValueError("CDR payload truncated during alignment")

    def _need(self, n: int) -> None:
        if self._pos + n > len(self._buf):
            raise ValueError(
                f"CDR payload truncated: need {n} bytes at offset {self._pos}, "
                f"buffer size {len(self._buf)}"
            )

    def read_u8(self) -> int:
        self._need(1)
        val = int(self._buf[self._pos])
        self._pos += 1
        return val

    def read_i32(self) -> int:
        self._align(4)
        self._need(4)
        val = struct.unpack_from(f"{self._endian}i", self._buf, self._pos)[0]
        self._pos += 4
        return int(val)

    def read_u32(self) -> int:
        self._align(4)
        self._need(4)
        val = struct.unpack_from(f"{self._endian}I", self._buf, self._pos)[0]
        self._pos += 4
        return int(val)

    def read_f32_array(self, count: int) -> np.ndarray:
        if count == 0:
            return np.empty((0,), dtype=np.float32)
        self._align(4)
        nbytes = count * 4
        self._need(nbytes)
        arr = np.frombuffer(
            self._buf[self._pos : self._pos + nbytes], dtype=f"{self._endian}f4"
        ).astype(np.float32, copy=True)
        self._pos += nbytes
        return arr

    def read_f64_array(self, count: int) -> np.ndarray:
        if count == 0:
            return np.empty((0,), dtype=np.float64)
        self._align(8)
        nbytes = count * 8
        self._need(nbytes)
        arr = np.frombuffer(
            self._buf[self._pos : self._pos + nbytes], dtype=f"{self._endian}f8"
        ).astype(np.float64, copy=True)
        self._pos += nbytes
        return arr

    def read_bytes(self, count: int) -> bytes:
        if count == 0:
            return b""
        self._need(count)
        out = bytes(self._buf[self._pos : self._pos + count])
        self._pos += count
        return out

    def read_string(self) -> str:
        slen = self.read_u32()
        if slen == 0:
            return ""
        raw = self.read_bytes(slen)
        if raw.endswith(b"\x00"):
            raw = raw[:-1]
        return raw.decode("utf-8", errors="replace")

    def read_ros_header(self) -> Tuple[int, int, str]:
        sec = self.read_i32()
        nanosec = self.read_u32()
        frame_id = self.read_string()
        return sec, nanosec, frame_id


class CdrWriter:
    """OMG XCDR1 little-endian serializer for standard ROS2 messages (for tests & tooling)."""

    def __init__(self, little_endian: bool = True) -> None:
        self._endian = "<" if little_endian else ">"
        self._buf = bytearray(b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00")
        self._origin = 4

    def _align(self, alignment: int) -> None:
        if alignment > 1:
            rel = len(self._buf) - self._origin
            rem = rel % alignment
            if rem != 0:
                self._buf.extend(b"\x00" * (alignment - rem))

    def write_u8(self, val: int) -> None:
        self._buf.append(int(val) & 0xFF)

    def write_i32(self, val: int) -> None:
        self._align(4)
        self._buf.extend(struct.pack(f"{self._endian}i", int(val)))

    def write_u32(self, val: int) -> None:
        self._align(4)
        self._buf.extend(struct.pack(f"{self._endian}I", int(val)))

    def write_f32_array(self, values: Sequence[float]) -> None:
        arr = np.asarray(values, dtype=f"{self._endian}f4")
        if arr.size == 0:
            return
        self._align(4)
        self._buf.extend(arr.tobytes())

    def write_f64_array(self, values: Sequence[float]) -> None:
        arr = np.asarray(values, dtype=f"{self._endian}f8")
        if arr.size == 0:
            return
        self._align(8)
        self._buf.extend(arr.tobytes())

    def write_bytes(self, data: bytes) -> None:
        self._buf.extend(data)

    def write_string(self, s: str) -> None:
        enc = s.encode("utf-8") + b"\x00"
        self.write_u32(len(enc))
        self._buf.extend(enc)

    def write_ros_header(
        self, sec: int = 0, nanosec: int = 0, frame_id: str = ""
    ) -> None:
        self.write_i32(sec)
        self.write_u32(nanosec)
        self.write_string(frame_id)

    def to_bytes(self) -> bytes:
        return bytes(self._buf)


def _normalize_schema_name(schema_name: str) -> str:
    """Normalize ROS2 schema names (e.g. 'sensor_msgs/Imu' -> 'sensor_msgs/msg/Imu')."""
    s = schema_name.strip()
    parts = s.split("/")
    if len(parts) == 2 and parts[0] in ("sensor_msgs", "geometry_msgs", "std_msgs"):
        return f"{parts[0]}/msg/{parts[1]}"
    return s


def _read_multiarray_dims(r: _CdrReader) -> Tuple[List[int], int]:
    dim_len = r.read_u32()
    sizes: List[int] = []
    for _ in range(dim_len):
        _label = r.read_string()
        size = r.read_u32()
        _stride = r.read_u32()
        sizes.append(size)
    data_offset = r.read_u32()
    return sizes, data_offset


def _decode_ros_raw_image(
    height: int,
    width: int,
    encoding: str,
    is_bigendian: int,
    step: int,
    raw: bytes,
) -> _DecodedRawImage:
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid sensor_msgs/Image dimensions: {width}x{height}")
    enc = encoding.strip().lower()

    if enc in ("rgb8", "bgr8", "rgba8", "bgra8", "mono8", "8uc1"):
        channels = 4 if enc in ("rgba8", "bgra8") else (1 if enc in ("mono8", "8uc1") else 3)
        row_bytes = width * channels
        eff_step = step if step >= row_bytes else row_bytes
        if len(raw) < height * eff_step:
            raise ValueError(
                f"sensor_msgs/Image payload too short ({len(raw)} < {height * eff_step})"
            )
        rows = np.frombuffer(raw[: height * eff_step], dtype=np.uint8).reshape(
            height, eff_step
        )
        img = rows[:, :row_bytes].reshape(height, width, channels).copy()
        if enc == "bgr8":
            img = img[:, :, ::-1].copy()
        elif enc == "rgba8":
            img = img[:, :, :3].copy()
        elif enc == "bgra8":
            img = img[:, :, 2::-1].copy()
        modality = Modality.RGB if img.shape[2] == 3 else Modality.PROPRIOCEPTION
        return _DecodedRawImage(array=img, modality=modality)

    if enc in ("16uc1", "mono16"):
        dt = ">u2" if is_bigendian else "<u2"
        row_bytes = width * 2
        eff_step = step if step >= row_bytes else row_bytes
        if len(raw) < height * eff_step:
            raise ValueError(
                f"sensor_msgs/Image 16-bit payload too short ({len(raw)} < {height * eff_step})"
            )
        rows = np.frombuffer(raw[: height * eff_step], dtype=np.uint8).reshape(
            height, eff_step
        )
        depth = (
            np.frombuffer(rows[:, :row_bytes].tobytes(), dtype=dt)
            .astype(np.uint16)
            .reshape(height, width)
        )
        return _DecodedRawImage(array=depth, modality=Modality.DEPTH)

    raise ValueError(f"Unsupported sensor_msgs/Image encoding: {encoding!r}")


def _decode_cdr_message(data: bytes, schema_name: str) -> _DecodedItem:
    norm = _normalize_schema_name(schema_name)
    r = _CdrReader(data)

    if norm == "sensor_msgs/msg/JointState":
        r.read_ros_header()
        n_names = r.read_u32()
        for _ in range(n_names):
            r.read_string()
        pos = r.read_f64_array(r.read_u32())
        vel = r.read_f64_array(r.read_u32())
        eff = r.read_f64_array(r.read_u32())
        non_empty = [a for a in (pos, vel, eff) if a.size > 0]
        vec = (
            np.concatenate(non_empty)
            if non_empty
            else np.empty((0,), dtype=np.float64)
        )
        return _DecodedNumeric(array=vec, modality=Modality.PROPRIOCEPTION)

    if norm == "sensor_msgs/msg/Imu":
        r.read_ros_header()
        orient = r.read_f64_array(4)
        _orient_cov = r.read_f64_array(9)
        ang_vel = r.read_f64_array(3)
        _ang_vel_cov = r.read_f64_array(9)
        lin_acc = r.read_f64_array(3)
        _lin_acc_cov = r.read_f64_array(9)
        vec = np.concatenate([orient, ang_vel, lin_acc])
        return _DecodedNumeric(array=vec, modality=Modality.PROPRIOCEPTION)

    if norm == "sensor_msgs/msg/Image":
        r.read_ros_header()
        height = r.read_u32()
        width = r.read_u32()
        encoding = r.read_string()
        is_bigendian = r.read_u8()
        step = r.read_u32()
        raw = r.read_bytes(r.read_u32())
        return _decode_ros_raw_image(height, width, encoding, is_bigendian, step, raw)

    if norm == "sensor_msgs/msg/CompressedImage":
        r.read_ros_header()
        fmt = r.read_string()
        payload = r.read_bytes(r.read_u32())
        return _DecodedCompressedImage(fmt=fmt, data=payload)

    if norm in ("geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped"):
        if norm.endswith("Stamped"):
            r.read_ros_header()
        vals = r.read_f64_array(6)
        return _DecodedNumeric(array=vals, modality=Modality.PROPRIOCEPTION)

    if norm == "std_msgs/msg/Float32MultiArray":
        dims, data_offset = _read_multiarray_dims(r)
        vals = r.read_f32_array(r.read_u32())
        if data_offset > vals.size:
            raise ValueError(
                f"Float32MultiArray layout.data_offset ({data_offset}) exceeds data length ({vals.size})"
            )
        if data_offset > 0:
            vals = vals[data_offset:]
        if len(dims) > 1 and math.prod(dims) == vals.size:
            vals = vals.reshape(dims)
        return _DecodedNumeric(array=vals, modality=None)

    if norm == "std_msgs/msg/Float64MultiArray":
        dims, data_offset = _read_multiarray_dims(r)
        vals = r.read_f64_array(r.read_u32())
        if data_offset > vals.size:
            raise ValueError(
                f"Float64MultiArray layout.data_offset ({data_offset}) exceeds data length ({vals.size})"
            )
        if data_offset > 0:
            vals = vals[data_offset:]
        if len(dims) > 1 and math.prod(dims) == vals.size:
            vals = vals.reshape(dims)
        return _DecodedNumeric(array=vals, modality=None)

    if norm == "std_msgs/msg/String":
        text = r.read_string()
        return _DecodedEvent(label=text)

    raise ValueError(
        f"No built-in CDR decoder for schema {schema_name!r}; supply a custom decoder via decoders=..."
    )


# ============================================================
# JSON Message Decoder
# ============================================================


def _extract_xyz_or_seq(val: Any, expected_len: int, keys: Tuple[str, ...]) -> List[float]:
    if isinstance(val, dict):
        return [float(val[k]) for k in keys]
    seq = list(val)
    if len(seq) != expected_len:
        raise ValueError(f"Expected {expected_len} elements, got {len(seq)}")
    return [float(x) for x in seq]


def _decode_json_value(obj: Any, schema_name: str, forced_event: bool) -> _DecodedItem:
    norm = _normalize_schema_name(schema_name)

    if isinstance(obj, str):
        return _DecodedEvent(label=obj)

    if isinstance(obj, (list, tuple)):
        arr = np.asarray(obj, dtype=np.float64)
        return _DecodedNumeric(array=arr, modality=Modality.PROPRIOCEPTION)

    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported JSON message payload type: {type(obj).__name__}")

    # Event / String schemas or explicit event structures
    if (
        forced_event
        or norm == "std_msgs/msg/String"
        or "label" in obj
        or ("data" in obj and isinstance(obj["data"], str) and "format" not in obj)
    ):
        label = str(obj.get("label", obj.get("data", obj.get("text", ""))))
        end_ns = int(obj["end_ns"]) if "end_ns" in obj and obj["end_ns"] is not None else None
        dur_ns = (
            int(obj["duration_ns"])
            if "duration_ns" in obj and obj["duration_ns"] is not None
            else None
        )
        point = bool(obj.get("point", False))
        meta = dict(obj["meta"]) if isinstance(obj.get("meta"), dict) else {}
        return _DecodedEvent(
            label=label, end_ns=end_ns, duration_ns=dur_ns, point=point, meta=meta
        )

    # CompressedImage in JSON
    if norm == "sensor_msgs/msg/CompressedImage" or (
        "format" in obj and "data" in obj
    ):
        fmt = str(obj.get("format", "jpeg"))
        raw_field = obj["data"]
        if isinstance(raw_field, str):
            img_bytes = base64.b64decode(raw_field)
        else:
            img_bytes = bytes(raw_field)
        return _DecodedCompressedImage(fmt=fmt, data=img_bytes)

    # Raw Image in JSON
    if norm == "sensor_msgs/msg/Image" or (
        "height" in obj and "width" in obj and "encoding" in obj and "data" in obj
    ):
        h = int(obj["height"])
        w = int(obj["width"])
        enc = str(obj["encoding"])
        be = int(obj.get("is_bigendian", 0))
        step = int(obj.get("step", 0))
        raw_field = obj["data"]
        raw_bytes = (
            base64.b64decode(raw_field)
            if isinstance(raw_field, str)
            else bytes(raw_field)
        )
        return _decode_ros_raw_image(h, w, enc, be, step, raw_bytes)

    # JointState in JSON
    if norm == "sensor_msgs/msg/JointState" or "position" in obj:
        parts: List[np.ndarray] = []
        for k in ("position", "velocity", "effort"):
            if k in obj and obj[k] is not None and len(obj[k]) > 0:
                parts.append(np.asarray(obj[k], dtype=np.float64))
        vec = np.concatenate(parts) if parts else np.empty((0,), dtype=np.float64)
        return _DecodedNumeric(array=vec, modality=Modality.PROPRIOCEPTION)

    # Imu in JSON
    if norm == "sensor_msgs/msg/Imu" or (
        "angular_velocity" in obj and "linear_acceleration" in obj
    ):
        vals: List[float] = []
        if "orientation" in obj and obj["orientation"] is not None:
            vals.extend(
                _extract_xyz_or_seq(obj["orientation"], 4, ("x", "y", "z", "w"))
            )
        vals.extend(
            _extract_xyz_or_seq(obj["angular_velocity"], 3, ("x", "y", "z"))
        )
        vals.extend(
            _extract_xyz_or_seq(obj["linear_acceleration"], 3, ("x", "y", "z"))
        )
        dtype = np.float32 if obj.get("dtype") == "f32" else np.float64
        return _DecodedNumeric(
            array=np.asarray(vals, dtype=dtype), modality=Modality.PROPRIOCEPTION
        )

    # Twist / TwistStamped in JSON
    if (
        norm in ("geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped")
        or ("linear" in obj and "angular" in obj)
        or (
            isinstance(obj.get("twist"), dict)
            and "linear" in obj["twist"]
            and "angular" in obj["twist"]
        )
    ):
        twist_obj = obj["twist"] if isinstance(obj.get("twist"), dict) else obj
        lin = _extract_xyz_or_seq(twist_obj["linear"], 3, ("x", "y", "z"))
        ang = _extract_xyz_or_seq(twist_obj["angular"], 3, ("x", "y", "z"))
        return _DecodedNumeric(
            array=np.asarray(lin + ang, dtype=np.float64),
            modality=Modality.PROPRIOCEPTION,
        )

    # Float32MultiArray / Float64MultiArray / generic {"data": [...]} / {"values": [...]}
    for arr_key in ("data", "values"):
        if arr_key in obj and isinstance(obj[arr_key], (list, tuple)):
            dt = (
                np.float32
                if norm == "std_msgs/msg/Float32MultiArray"
                else np.float64
            )
            return _DecodedNumeric(
                array=np.asarray(obj[arr_key], dtype=dt), modality=None
            )

    # Fallback: deterministic sorted numeric fields (excluding header/timestamp keys)
    num_keys = sorted(
        k
        for k, v in obj.items()
        if k not in ("header", "stamp", "sec", "nanosec", "frame_id")
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
    )
    if num_keys:
        return _DecodedNumeric(
            array=np.asarray([float(obj[k]) for k in num_keys], dtype=np.float64),
            modality=Modality.PROPRIOCEPTION,
        )

    raise ValueError(
        f"Cannot decode JSON message on schema {schema_name!r} with keys {sorted(obj.keys())}"
    )


def _coerce_custom_decoded(val: Any, schema_name: str, forced_event: bool) -> _DecodedItem:
    if isinstance(
        val, (_DecodedNumeric, _DecodedRawImage, _DecodedCompressedImage, _DecodedEvent)
    ):
        return val
    if isinstance(val, str):
        return _DecodedEvent(label=val)
    if isinstance(val, EventSegment):
        return _DecodedEvent(
            label=val.label,
            end_ns=val.end_ns,
            meta=dict(val.meta),
        )
    if isinstance(val, (bytes, bytearray)):
        return _DecodedCompressedImage(fmt="jpeg", data=bytes(val))
    if isinstance(val, np.ndarray):
        if val.ndim == 3 and val.shape[2] == 3 and val.dtype == np.uint8:
            return _DecodedRawImage(array=val, modality=Modality.RGB)
        return _DecodedNumeric(array=val, modality=None)
    if isinstance(val, dict):
        return _decode_json_value(val, schema_name, forced_event=forced_event)
    if isinstance(val, (list, tuple)):
        return _DecodedNumeric(array=np.asarray(val), modality=None)
    raise ValueError(
        f"Unsupported return value of type {type(val).__name__} from custom MCAP decoder"
    )


# ============================================================
# Topic Routing & Sampling Rate Helpers
# ============================================================


def _sanitize_topic_path(topic: str) -> str:
    clean = topic.strip().strip("/")
    if not clean:
        raise ValueError(f"Invalid empty MCAP topic name: {topic!r}")
    parts = [p for p in clean.split("/") if p]
    for seg in parts:
        if seg in (".", ".."):
            raise ValueError(
                f"MCAP topic {topic!r} contains invalid path segment {seg!r}"
            )
    return "/".join(parts)


def _resolve_target_block(
    topic: str,
    topic_map: Optional[Dict[str, str]],
    is_event_payload: bool,
) -> Tuple[str, str]:
    """Return ``(lane, name_in_lane)`` for a topic.

    ``lane`` is one of ``"signal"``, ``"action"``, ``"event"``, ``"reward"``, ``"done"``.
    """
    mapped: Optional[str] = None
    if topic_map is not None:
        if topic in topic_map:
            mapped = topic_map[topic]
        else:
            stripped = "/" + topic.strip("/")
            if stripped in topic_map:
                mapped = topic_map[stripped]
            elif topic.strip("/") in topic_map:
                mapped = topic_map[topic.strip("/")]

    if mapped is not None:
        target = mapped.strip().strip("/")
        if target == "reward":
            return ("reward", "reward")
        if target == "done":
            return ("done", "done")
        for prefix, lane in (
            ("signal/", "signal"),
            ("action/", "action"),
            ("event/", "event"),
        ):
            if target.startswith(prefix):
                rem = _sanitize_topic_path(target[len(prefix) :])
                if lane == "event":
                    _validate_event_track_name(rem)
                return (lane, rem)
        rem = _sanitize_topic_path(target)
        if is_event_payload:
            _validate_event_track_name(rem)
            return ("event", rem)
        return ("signal", rem)

    clean = _sanitize_topic_path(topic)
    if is_event_payload:
        _validate_event_track_name(clean)
        return ("event", clean)
    if clean == "action":
        return ("action", "ctrl")
    if clean.startswith("action/"):
        return ("action", _sanitize_topic_path(clean[len("action/") :]))
    return ("signal", clean)


def _estimate_sampling_rate_hz(raw_ts_ns: np.ndarray) -> Optional[float]:
    if len(raw_ts_ns) < 2:
        return None
    dt = np.diff(raw_ts_ns)
    median_dt = float(np.median(dt))
    if median_dt <= 0.0 or not math.isfinite(median_dt):
        return None
    rate = float(1e9 / median_dt)
    return rate if (math.isfinite(rate) and rate > 0.0) else None


def _is_jpeg_stream(items: Sequence[_DecodedCompressedImage]) -> bool:
    for item in items:
        fmt_low = item.fmt.lower()
        is_jpg_fmt = "jpeg" in fmt_low or "jpg" in fmt_low or fmt_low == ""
        starts_soi = len(item.data) >= 2 and item.data[:2] == b"\xff\xd8"
        if not (is_jpg_fmt and starts_soi):
            return False
    return True


def _decode_compressed_images_any_format(
    name: str, items: Sequence[_DecodedCompressedImage]
) -> np.ndarray:
    """Decode JPEG/PNG/etc. CompressedImage payloads via Pillow to uint8[T, H, W, 3]."""
    from .video import _import_pil_image

    Image = _import_pil_image()
    frames: List[np.ndarray] = []
    expected_shape: Optional[Tuple[int, int, int]] = None
    for i, item in enumerate(items):
        with Image.open(io.BytesIO(item.data)) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if expected_shape is None:
            expected_shape = rgb.shape
        elif rgb.shape != expected_shape:
            raise ValueError(
                f"CompressedImage topic '{name}' frame {i} shape {rgb.shape} != {expected_shape}"
            )
        frames.append(rgb)
    return np.stack(frames, axis=0)


# ============================================================
# Public Entry Point: mcap_to_wshard
# ============================================================


def mcap_to_wshard(
    mcap_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    topic_map: Optional[Dict[str, str]] = None,
    decoders: Optional[Dict[str, Callable[[bytes, str], Any]]] = None,
    video_codec: Optional[str] = None,
    gop_size: int = 30,
    crf: int = 23,
    relative_timestamps: bool = True,
    compression: CompressionType = CompressionType.ZSTD,
    episode_id: Optional[str] = None,
    env_id: str = "ros2",
) -> Path:
    """Convert a multi-rate ROS2 / MCAP file into a sealed ``.wshard`` v0.2 episode.

    Args:
        mcap_path: Source ``.mcap`` file path.
        output_path: Destination ``.wshard`` file path.
        topic_map: Optional mapping ``{"/topic": "signal/imu" | "action/ctrl" | "event/..."}``.
        decoders: Optional custom decoder map keyed by topic name, schema name,
            or message encoding: ``fn(payload_bytes, schema_name) -> value``.
        video_codec: ``None`` (raw ``uint8[T, H, W, 3]`` RGB) or ``"h264"`` / ``"av1"`` /
            ``"mjpeg"`` (``ContentTypeVideo``). When ``video_codec == "mjpeg"``,
            JPEG ``CompressedImage`` streams pass straight into ``ContentTypeVideo``
            with zero recompression.
        gop_size: Keyframe interval for video encoding (default ``30``).
        crf: Video quality parameter (default ``23``).
        relative_timestamps: When ``True`` (default), subtracts ``t0_ns = min_ts_ns``
            from both ``time/*`` and ``event/*`` and records ``epoch_ns_str = str(t0_ns)``.
            When ``False``, keeps raw Unix ``int64`` ns in ``time/*`` blocks while
            STILL recording ``epoch_ns_str = str(t0_ns)`` and keeping ``event/*``
            segment bounds relative to ``t0_ns`` (§2.3).
        compression: Block compression for non-video blocks (default ``ZSTD``).
        episode_id: Optional episode ID (defaults to ``Path(mcap_path).stem``).
        env_id: Environment identifier (default ``"ros2"``).

    Returns:
        Written ``Path`` to the sealed ``.wshard`` file.
    """
    if video_codec is not None and video_codec not in VIDEO_CODEC_CONTENT_TYPE:
        raise ValueError(
            f"Unsupported video_codec {video_codec!r}; "
            f"expected None or one of {sorted(VIDEO_CODEC_CONTENT_TYPE)}"
        )

    src_path = Path(mcap_path).expanduser()
    if not src_path.is_file():
        raise FileNotFoundError(f"MCAP file not found: {src_path}")

    make_reader = _import_mcap_reader()
    source_sha256 = _sha256_file(src_path)

    # Per-topic collected tuples: (ts_ns, seq_order, decoded_item)
    per_topic: Dict[str, List[Tuple[int, int, _DecodedItem]]] = {}
    all_ts_min: Optional[int] = None
    all_ts_max: Optional[int] = None

    with open(src_path, "rb") as fh:
        reader = make_reader(fh)
        seq_counter = 0
        for schema, channel, message in reader.iter_messages(log_time_order=True):
            pub_t = int(message.publish_time)
            log_t = int(message.log_time)
            ts_ns = pub_t if pub_t > 0 else log_t

            topic = channel.topic
            schema_name = schema.name if schema is not None else ""
            msg_enc = (channel.message_encoding or "").lower()

            mapped_hint = (topic_map or {}).get(topic, "")
            forced_event = mapped_hint.strip("/").startswith("event/")

            custom_fn: Optional[Callable[..., Any]] = None
            if decoders:
                custom_fn = (
                    decoders.get(topic)
                    or decoders.get(schema_name)
                    or decoders.get(msg_enc)
                )

            if custom_fn is not None:
                raw_decoded = custom_fn(bytes(message.data), schema_name)
                decoded = _coerce_custom_decoded(
                    raw_decoded, schema_name, forced_event=forced_event
                )
            elif msg_enc == "json":
                doc = json.loads(bytes(message.data).decode("utf-8"))
                decoded = _decode_json_value(
                    doc, schema_name, forced_event=forced_event
                )
            elif msg_enc in ("cdr", "ros2msg", ""):
                decoded = _decode_cdr_message(bytes(message.data), schema_name)
            else:
                raise ValueError(
                    f"Unsupported MCAP message_encoding {channel.message_encoding!r} "
                    f"on topic {topic!r} (schema={schema_name!r}); provide decoders=..."
                )

            per_topic.setdefault(topic, []).append((ts_ns, seq_counter, decoded))
            seq_counter += 1

            if all_ts_min is None or ts_ns < all_ts_min:
                all_ts_min = ts_ns
            if all_ts_max is None or ts_ns > all_ts_max:
                all_ts_max = ts_ns

    if not per_topic or all_ts_min is None or all_ts_max is None:
        raise ValueError(f"MCAP file {src_path} contains no messages")

    t0_ns = int(all_ts_min)
    max_ts_ns = int(all_ts_max)

    ep_id = episode_id if episode_id else (src_path.stem or "mcap_ep0")
    ep = Episode(
        id=ep_id,
        env_id=env_id,
        length=0,  # Multi-rate episode: each channel carries its own time/<lane>/<ch>
        timebase=TimebaseSpec(
            type=TimebaseType.TIMESTAMPS_NS,
            epoch_ns=t0_ns,
            epoch_ns_str=str(t0_ns),
        ),
    )

    for topic in sorted(per_topic.keys()):
        records = per_topic[topic]
        # Order messages strictly by timestamp (preserving arrival order on ties)
        records.sort(key=lambda item: (item[0], item[1]))

        raw_ts_ns = np.array([r[0] for r in records], dtype=np.int64)
        ch_ts_ns = raw_ts_ns - np.int64(t0_ns) if relative_timestamps else raw_ts_ns.copy()
        items = [r[2] for r in records]
        first_item = items[0]

        is_event = isinstance(first_item, _DecodedEvent)
        lane, target_name = _resolve_target_block(
            topic, topic_map, is_event_payload=is_event
        )

        # Event / String track (§2.3: ALWAYS relative to t0_ns / epoch_ns_str!)
        if lane == "event" or is_event:
            ev_items: List[_DecodedEvent] = []
            for it in items:
                if isinstance(it, _DecodedEvent):
                    ev_items.append(it)
                else:
                    ev_items.append(_DecodedEvent(label=str(it)))

            segments: List[EventSegment] = []
            n_ev = len(ev_items)
            for idx, ev in enumerate(ev_items):
                rel_start = int(raw_ts_ns[idx] - t0_ns)
                if ev.point:
                    rel_end = rel_start
                elif ev.duration_ns is not None:
                    rel_end = rel_start + int(ev.duration_ns)
                elif ev.end_ns is not None:
                    raw_end = int(ev.end_ns)
                    rel_end = (
                        raw_end - t0_ns
                        if (t0_ns > 0 and raw_end >= t0_ns // 2)
                        else raw_end
                    )
                elif idx + 1 < n_ev:
                    rel_end = int(raw_ts_ns[idx + 1] - t0_ns)
                else:
                    # Last annotation extends through the end of the episode
                    rel_max = int(max_ts_ns - t0_ns)
                    rel_end = rel_max + 1 if rel_max > rel_start else rel_start

                if rel_end < rel_start:
                    rel_end = rel_start
                segments.append(
                    EventSegment(
                        start_ns=rel_start,
                        end_ns=rel_end,
                        label=ev.label,
                        meta=dict(ev.meta),
                    )
                )

            existing = ep.events.get(target_name)
            if existing is not None:
                existing.segments.extend(segments)
            else:
                ep.events[target_name] = EventTrack(
                    name=target_name, segments=segments
                )
            continue

        est_hz = _estimate_sampling_rate_hz(raw_ts_ns)
        eff_fps = est_hz if (est_hz is not None and est_hz > 0.0) else 30.0

        # CompressedImage channel
        if isinstance(first_item, _DecodedCompressedImage):
            comp_items: List[_DecodedCompressedImage] = []
            for it in items:
                if not isinstance(it, _DecodedCompressedImage):
                    raise ValueError(
                        f"Mixed payload kinds on CompressedImage topic {topic!r}"
                    )
                comp_items.append(it)

            if video_codec == "mjpeg" and _is_jpeg_stream(comp_items):
                ch = _build_passthrough_mjpeg_channel(
                    target_name,
                    [ci.data for ci in comp_items],
                    fps=eff_fps,
                    timestamps_ns=ch_ts_ns,
                )
                ch.sampling_rate_hz = est_hz
            elif video_codec is not None:
                rgb_frames = (
                    _decode_jpeg_packets_to_rgb(
                        target_name, [ci.data for ci in comp_items]
                    )
                    if _is_jpeg_stream(comp_items)
                    else _decode_compressed_images_any_format(target_name, comp_items)
                )
                ch = encode_video_channel(
                    target_name,
                    rgb_frames,
                    codec=video_codec,
                    fps=eff_fps,
                    gop_size=gop_size,
                    crf=crf,
                    timestamps_ns=ch_ts_ns,
                )
                ch.sampling_rate_hz = est_hz
            else:
                rgb_frames = (
                    _decode_jpeg_packets_to_rgb(
                        target_name, [ci.data for ci in comp_items]
                    )
                    if _is_jpeg_stream(comp_items)
                    else _decode_compressed_images_any_format(target_name, comp_items)
                )
                ch = Channel(
                    name=target_name,
                    dtype=DType.UINT8,
                    shape=list(rgb_frames.shape[1:]),
                    data=rgb_frames,
                    modality=Modality.RGB,
                    sampling_rate_hz=est_hz,
                    timestamps_ns=ch_ts_ns,
                )

            ep.observations[target_name] = ch
            continue

        # Raw Image channel
        if isinstance(first_item, _DecodedRawImage):
            raw_imgs: List[np.ndarray] = []
            for it in items:
                if not isinstance(it, _DecodedRawImage):
                    raise ValueError(f"Mixed payload kinds on Image topic {topic!r}")
                raw_imgs.append(it.array)
            stacked = np.stack(raw_imgs, axis=0)

            if (
                video_codec is not None
                and stacked.ndim == 4
                and stacked.shape[3] in (1, 3)
                and stacked.dtype == np.uint8
            ):
                rgb_in = (
                    np.repeat(stacked, 3, axis=3)
                    if stacked.shape[3] == 1
                    else stacked
                )
                ch = encode_video_channel(
                    target_name,
                    rgb_in,
                    codec=video_codec,
                    fps=eff_fps,
                    gop_size=gop_size,
                    crf=crf,
                    timestamps_ns=ch_ts_ns,
                )
                ch.sampling_rate_hz = est_hz
            else:
                ch = Channel(
                    name=target_name,
                    dtype=_np_to_wshard_dtype(stacked.dtype, f"topic {topic!r}"),
                    shape=list(stacked.shape[1:]),
                    data=stacked,
                    modality=first_item.modality,
                    sampling_rate_hz=est_hz,
                    timestamps_ns=ch_ts_ns,
                )
            ep.observations[target_name] = ch
            continue

        # Numeric sensor / action / reward / done channel
        num_arrays: List[np.ndarray] = []
        for it in items:
            if not isinstance(it, _DecodedNumeric):
                raise ValueError(f"Mixed payload kinds on numeric topic {topic!r}")
            num_arrays.append(np.asarray(it.array))
        stacked_num = np.stack(num_arrays, axis=0)

        if lane == "reward":
            if stacked_num.size != len(records):
                raise ValueError(
                    f"Reward topic {topic!r} must have 1 scalar per message, got {stacked_num.shape}"
                )
            ep.rewards = Channel(
                name="reward",
                dtype=DType.FLOAT32,
                shape=[],
                data=stacked_num.reshape(len(records)).astype(np.float32),
                sampling_rate_hz=est_hz,
                timestamps_ns=ch_ts_ns,
            )
        elif lane == "done":
            if stacked_num.size != len(records):
                raise ValueError(
                    f"Done topic {topic!r} must have 1 scalar per message, got {stacked_num.shape}"
                )
            ep.terminations = Channel(
                name="done",
                dtype=DType.BOOL,
                shape=[],
                data=stacked_num.reshape(len(records)).astype(np.bool_),
                sampling_rate_hz=est_hz,
                timestamps_ns=ch_ts_ns,
            )
        elif lane == "action":
            ep.actions[target_name] = Channel(
                name=target_name,
                dtype=_np_to_wshard_dtype(stacked_num.dtype, f"topic {topic!r}"),
                shape=list(stacked_num.shape[1:]),
                data=stacked_num,
                sampling_rate_hz=est_hz,
                timestamps_ns=ch_ts_ns,
            )
        else:
            ep.observations[target_name] = Channel(
                name=target_name,
                dtype=_np_to_wshard_dtype(stacked_num.dtype, f"topic {topic!r}"),
                shape=list(stacked_num.shape[1:]),
                data=stacked_num,
                modality=first_item.modality,
                sampling_rate_hz=est_hz,
                timestamps_ns=ch_ts_ns,
            )

    if not ep._iter_all_channels():
        raise ValueError(
            f"MCAP file {src_path} contains no numeric or image/video channels"
        )

    ep.provenance = Provenance(
        run_id="mcap_to_wshard",
        source={
            "source_file": src_path.name,
            "source_sha256": source_sha256,
        },
    )

    dst_path = Path(output_path).expanduser()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_wshard(ep, dst_path, compression=compression)
    return dst_path


__all__ = [
    "CdrWriter",
    "mcap_to_wshard",
]
