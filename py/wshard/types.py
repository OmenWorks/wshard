"""
W-SHARD Types - Core data structures for world model episodes.
"""

from bisect import bisect_right
import copy
from dataclasses import dataclass, field
from enum import Enum
import math
import re
import struct
import sys
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

_DC_SLOTS: Dict[str, Any] = {"slots": True} if sys.version_info >= (3, 10) else {}


# ============================================================
# Pillar 1: Opaque Keyframe-Indexed Video Constants (WVID v1)
# ============================================================

VIDEO_INDEX_MAGIC = b"WVID"
VIDEO_INDEX_VERSION = 1
VIDEO_INDEX_HEADER_SIZE = 16
VIDEO_INDEX_RECORD_SIZE = 32
VIDEO_FLAG_KEYFRAME = 0x00000001
MAX_VIDEO_FRAMES = 1_000_000
MAX_VIDEO_PACKET_BYTES = 64 * 1024 * 1024
MAX_VIDEO_PACKET_GAP_BYTES = 64
MAX_VIDEO_GOP_BYTES = 256 * 1024 * 1024

VIDEO_CODEC_CONTENT_TYPE: Dict[str, str] = {
    "h264": "video/h264",
    "av1": "video/av1",
    "mjpeg": "video/mjpeg",
}

_VIDEO_HEADER_STRUCT = struct.Struct("<4sHHII")
_VIDEO_RECORD_STRUCT = struct.Struct("<IIqQII")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_EPOCH_NS_STR_RE = re.compile(r"^-?[0-9]+$")
_MAX_SAFE_INT = (1 << 53) - 1


def _validate_event_track_name(name: str) -> None:
    """Validate event/<name> track name against empty/path-traversal rules."""
    if not isinstance(name, str) or not name:
        raise ValueError("Event track name must be a non-empty string")
    try:
        name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Event track name is not valid UTF-8: {exc}") from exc
    if name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Event track name {name!r} must not start or end with '/'")
    parts = name.split("/")
    for seg in parts:
        if not seg or seg in (".", ".."):
            raise ValueError(
                f"Event track name {name!r} contains invalid path segment {seg!r}"
            )


class Format(str, Enum):
    """Episode format identifiers."""

    UNKNOWN = ""
    WSHARD = "wshard"
    DREAMER_V3 = "dreamerv3"


class DType(str, Enum):
    """Tensor data types."""

    FLOAT64 = "f64"
    FLOAT32 = "f32"
    FLOAT16 = "f16"
    BFLOAT16 = "bf16"
    INT64 = "i64"
    INT32 = "i32"
    INT16 = "i16"
    INT8 = "i8"
    UINT64 = "u64"
    UINT32 = "u32"
    UINT16 = "u16"
    UINT8 = "u8"
    BOOL = "bool"

    @property
    def numpy_dtype(self) -> np.dtype:
        """Convert to NumPy dtype."""
        mapping = {
            DType.FLOAT64: np.float64,
            DType.FLOAT32: np.float32,
            DType.FLOAT16: np.float16,
            DType.INT64: np.int64,
            DType.INT32: np.int32,
            DType.INT16: np.int16,
            DType.INT8: np.int8,
            DType.UINT64: np.uint64,
            DType.UINT32: np.uint32,
            DType.UINT16: np.uint16,
            DType.UINT8: np.uint8,
            DType.BOOL: np.bool_,
        }
        # Handle bfloat16: prefer ml_dtypes if available, else uint16 for byte-preserving storage
        if self == DType.BFLOAT16:
            try:
                import ml_dtypes

                return np.dtype(ml_dtypes.bfloat16)
            except ImportError:
                return np.dtype(np.uint16)  # Preserves 2-byte layout
        return np.dtype(mapping.get(self, np.float32))

    @property
    def size(self) -> int:
        """Bytes per element."""
        sizes = {
            DType.FLOAT64: 8,
            DType.INT64: 8,
            DType.UINT64: 8,
            DType.FLOAT32: 4,
            DType.INT32: 4,
            DType.UINT32: 4,
            DType.FLOAT16: 2,
            DType.BFLOAT16: 2,
            DType.INT16: 2,
            DType.UINT16: 2,
            DType.INT8: 1,
            DType.UINT8: 1,
            DType.BOOL: 1,
        }
        return sizes.get(self, 4)

    @classmethod
    def from_numpy(cls, dtype: np.dtype) -> "DType":
        """Convert NumPy dtype to DType."""
        # Check for ml_dtypes bfloat16 first
        try:
            import ml_dtypes

            if dtype == np.dtype(ml_dtypes.bfloat16):
                return cls.BFLOAT16
        except ImportError:
            pass
        mapping = {
            np.float64: cls.FLOAT64,
            np.float32: cls.FLOAT32,
            np.float16: cls.FLOAT16,
            np.int64: cls.INT64,
            np.int32: cls.INT32,
            np.int16: cls.INT16,
            np.int8: cls.INT8,
            np.uint64: cls.UINT64,
            np.uint32: cls.UINT32,
            np.uint16: cls.UINT16,
            np.uint8: cls.UINT8,
            np.bool_: cls.BOOL,
        }
        return mapping.get(dtype.type, cls.FLOAT32)


class Modality(str, Enum):
    """Sensor modality types for VLA multi-modal observations."""

    RGB = "rgb"
    DEPTH = "depth"
    LANGUAGE = "language"
    PROPRIOCEPTION = "proprioception"
    AUDIO = "audio"
    VIDEO = "video"
    POINTCLOUD = "pointcloud"

    @property
    def content_type(self) -> int:
        """Map modality to shard v2 content type code."""
        mapping = {
            Modality.RGB: 0x0006,  # IMAGE
            Modality.DEPTH: 0x0001,  # TENSOR
            Modality.LANGUAGE: 0x0005,  # TEXT
            Modality.PROPRIOCEPTION: 0x0001,  # TENSOR
            Modality.AUDIO: 0x0007,  # AUDIO
            Modality.VIDEO: 0x0008,  # VIDEO
            Modality.POINTCLOUD: 0x0001,  # TENSOR
        }
        return mapping.get(self, 0x0000)


class TimebaseType(str, Enum):
    """Time representation types."""

    TICKS = "ticks"
    TIMESTAMPS_NS = "timestamps_ns"
    TIMESTAMPS_US = "timestamps_us"


@dataclass
class TimebaseSpec:
    """Timebase specification for an episode."""

    type: TimebaseType = TimebaseType.TICKS
    tick_hz: float = 30.0
    epoch_ns: int = 0
    epoch_ns_str: str = ""


@dataclass(frozen=True)
class VideoMeta:
    """Metadata for a keyframe-indexed opaque video channel."""

    codec: str  # "h264" | "av1" | "mjpeg"
    pix_fmt: str  # "yuv420p" | "yuvj420p" | "rgb24"
    width: int
    height: int
    gop_size: int
    fps: float
    codec_config_b64: Optional[str] = None

    def __post_init__(self) -> None:
        if self.codec not in VIDEO_CODEC_CONTENT_TYPE:
            raise ValueError(
                f"Unsupported video codec {self.codec!r}; "
                f"expected one of {sorted(VIDEO_CODEC_CONTENT_TYPE)}"
            )
        if not isinstance(self.pix_fmt, str) or not self.pix_fmt:
            raise ValueError("VideoMeta.pix_fmt must be a non-empty string")
        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or self.width <= 0
        ):
            raise ValueError(f"VideoMeta.width must be a positive int, got {self.width!r}")
        if (
            not isinstance(self.height, int)
            or isinstance(self.height, bool)
            or self.height <= 0
        ):
            raise ValueError(
                f"VideoMeta.height must be a positive int, got {self.height!r}"
            )
        if (
            not isinstance(self.gop_size, int)
            or isinstance(self.gop_size, bool)
            or self.gop_size < 1
        ):
            raise ValueError(
                f"VideoMeta.gop_size must be an int >= 1, got {self.gop_size!r}"
            )
        if (
            not isinstance(self.fps, (int, float))
            or isinstance(self.fps, bool)
            or not math.isfinite(self.fps)
            or self.fps <= 0
        ):
            raise ValueError(f"VideoMeta.fps must be finite and > 0, got {self.fps!r}")
        if self.codec_config_b64 is not None and not isinstance(
            self.codec_config_b64, str
        ):
            raise ValueError("VideoMeta.codec_config_b64 must be a string or None")


@dataclass(frozen=True, **_DC_SLOTS)
class VideoFrameEntry:
    """Single 32-byte record in a WVID v1 video index."""

    frame_idx: int
    flags: int
    pts_ns: int
    byte_offset: int
    byte_len: int

    @property
    def is_keyframe(self) -> bool:
        return bool(self.flags & VIDEO_FLAG_KEYFRAME)


@dataclass
class VideoIndex:
    """Fixed-stride WVID v1 binary frame index for an opaque video channel."""

    entries: List[VideoFrameEntry]
    version: int = VIDEO_INDEX_VERSION
    flags: int = 0
    _cached_kfs: Optional[Tuple[int, ...]] = field(
        default=None, init=False, repr=False, compare=False
    )
    _cached_kfs_len: int = field(default=-1, init=False, repr=False, compare=False)

    def validate(self, bitstream_len: Optional[int] = None) -> None:
        """Validate all WVID v1 security and monotonicity invariants (fail-closed)."""
        if self.version != VIDEO_INDEX_VERSION:
            raise ValueError(
                f"Unsupported WVID version: {self.version} (expected {VIDEO_INDEX_VERSION})"
            )
        if self.flags != 0:
            raise ValueError(
                f"Unsupported WVID header flags: 0x{self.flags:08x} (expected 0)"
            )
        frame_count = len(self.entries)
        if frame_count > MAX_VIDEO_FRAMES:
            raise ValueError(
                f"WVID frame_count {frame_count} exceeds MAX_VIDEO_FRAMES ({MAX_VIDEO_FRAMES})"
            )
        if frame_count == 0:
            return

        if (self.entries[0].flags & VIDEO_FLAG_KEYFRAME) == 0:
            raise ValueError(
                "WVID entry 0 must have VIDEO_FLAG_KEYFRAME set (stream must start with keyframe)"
            )

        current_kf_offset = self.entries[0].byte_offset
        prev: Optional[VideoFrameEntry] = None

        for i, rec in enumerate(self.entries):
            if rec.frame_idx != i:
                raise ValueError(
                    f"WVID entry {i} has frame_idx={rec.frame_idx} (expected {i})"
                )
            if rec.flags < 0 or (rec.flags & ~VIDEO_FLAG_KEYFRAME) != 0:
                raise ValueError(
                    f"WVID entry {i} has reserved flag bits set: 0x{rec.flags:08x}"
                )
            if rec.pts_ns < -(1 << 63) or rec.pts_ns >= (1 << 63):
                raise ValueError(f"WVID entry {i} pts_ns out of int64 range: {rec.pts_ns}")
            if rec.byte_offset < 0 or rec.byte_offset >= (1 << 64):
                raise ValueError(
                    f"WVID entry {i} byte_offset out of uint64 range: {rec.byte_offset}"
                )
            if rec.byte_len < 0 or rec.byte_len > MAX_VIDEO_PACKET_BYTES:
                raise ValueError(
                    f"WVID entry {i} byte_len {rec.byte_len} exceeds "
                    f"MAX_VIDEO_PACKET_BYTES ({MAX_VIDEO_PACKET_BYTES})"
                )
            if rec.byte_offset + rec.byte_len >= (1 << 64):
                raise ValueError(f"WVID entry {i} byte span overflows uint64")

            if prev is None:
                if rec.byte_offset > MAX_VIDEO_PACKET_GAP_BYTES:
                    raise ValueError(
                        f"WVID initial byte_offset {rec.byte_offset} at frame 0 exceeds "
                        f"MAX_VIDEO_PACKET_GAP_BYTES ({MAX_VIDEO_PACKET_GAP_BYTES})"
                    )
            else:
                if rec.pts_ns < prev.pts_ns:
                    raise ValueError(
                        f"WVID non-monotonic pts_ns at frame {i}: "
                        f"{rec.pts_ns} < {prev.pts_ns}"
                    )
                prev_end = prev.byte_offset + prev.byte_len
                if rec.byte_offset < prev_end:
                    raise ValueError(
                        f"WVID overlapping or non-monotonic byte_offset at frame {i}: "
                        f"{rec.byte_offset} < prev_end {prev_end}"
                    )
                gap = rec.byte_offset - prev_end
                if gap > MAX_VIDEO_PACKET_GAP_BYTES:
                    raise ValueError(
                        f"WVID inter-packet gap {gap} bytes at frame {i} exceeds "
                        f"MAX_VIDEO_PACKET_GAP_BYTES ({MAX_VIDEO_PACKET_GAP_BYTES})"
                    )

            if rec.flags & VIDEO_FLAG_KEYFRAME:
                current_kf_offset = rec.byte_offset

            gop_span = (rec.byte_offset + rec.byte_len) - current_kf_offset
            if gop_span > MAX_VIDEO_GOP_BYTES:
                raise ValueError(
                    f"WVID GOP byte span {gop_span} at frame {i} exceeds "
                    f"MAX_VIDEO_GOP_BYTES ({MAX_VIDEO_GOP_BYTES})"
                )

            if bitstream_len is not None:
                if (
                    rec.byte_offset > bitstream_len
                    or rec.byte_len > bitstream_len - rec.byte_offset
                ):
                    raise ValueError(
                        f"WVID entry {i} span [{rec.byte_offset}, "
                        f"{rec.byte_offset + rec.byte_len}) exceeds bitstream_len ({bitstream_len})"
                    )

            prev = rec

    def to_bytes(self) -> bytes:
        """Serialize to canonical little-endian WVID v1 bytes (fail-closed)."""
        self.validate()
        frame_count = len(self.entries)
        buf = bytearray(VIDEO_INDEX_HEADER_SIZE + VIDEO_INDEX_RECORD_SIZE * frame_count)
        _VIDEO_HEADER_STRUCT.pack_into(
            buf,
            0,
            VIDEO_INDEX_MAGIC,
            self.version,
            VIDEO_INDEX_RECORD_SIZE,
            frame_count,
            self.flags,
        )
        off = VIDEO_INDEX_HEADER_SIZE
        for rec in self.entries:
            _VIDEO_RECORD_STRUCT.pack_into(
                buf,
                off,
                rec.frame_idx,
                rec.flags,
                rec.pts_ns,
                rec.byte_offset,
                rec.byte_len,
                0,
            )
            off += VIDEO_INDEX_RECORD_SIZE
        return bytes(buf)

    @classmethod
    def from_bytes(
        cls, data: bytes, bitstream_len: Optional[int] = None
    ) -> "VideoIndex":
        """Parse and strictly validate WVID v1 bytes (fail-closed)."""
        if len(data) < VIDEO_INDEX_HEADER_SIZE:
            raise ValueError(
                f"WVID buffer too short: got {len(data)} bytes, need at least {VIDEO_INDEX_HEADER_SIZE}"
            )
        magic, version, entry_size, frame_count, hdr_flags = (
            _VIDEO_HEADER_STRUCT.unpack_from(data, 0)
        )
        if magic != VIDEO_INDEX_MAGIC:
            raise ValueError(f"Invalid WVID magic: {magic!r}")
        if version != VIDEO_INDEX_VERSION:
            raise ValueError(
                f"Unsupported WVID version: {version} (expected {VIDEO_INDEX_VERSION})"
            )
        if entry_size != VIDEO_INDEX_RECORD_SIZE:
            raise ValueError(
                f"Invalid WVID entry_size: {entry_size} (expected {VIDEO_INDEX_RECORD_SIZE})"
            )
        if hdr_flags != 0:
            raise ValueError(
                f"Unsupported WVID header flags: 0x{hdr_flags:08x} (expected 0)"
            )
        if frame_count > MAX_VIDEO_FRAMES:
            raise ValueError(
                f"WVID frame_count {frame_count} exceeds MAX_VIDEO_FRAMES ({MAX_VIDEO_FRAMES})"
            )
        expected_len = VIDEO_INDEX_HEADER_SIZE + VIDEO_INDEX_RECORD_SIZE * frame_count
        if len(data) != expected_len:
            raise ValueError(
                f"WVID buffer length mismatch: got {len(data)} bytes, expected {expected_len}"
            )

        entries: List[VideoFrameEntry] = []
        kfs: List[int] = []
        off = VIDEO_INDEX_HEADER_SIZE
        current_kf_offset = 0
        prev_end = 0
        prev_pts = 0
        unpack_rec = _VIDEO_RECORD_STRUCT.unpack_from

        for i in range(frame_count):
            frame_idx, flags, pts_ns, byte_offset, byte_len, reserved = unpack_rec(
                data, off
            )
            if reserved != 0:
                raise ValueError(
                    f"WVID entry {i} has non-zero reserved field: 0x{reserved:08x}"
                )
            if frame_idx != i:
                raise ValueError(
                    f"WVID entry {i} has frame_idx={frame_idx} (expected {i})"
                )
            if (flags & ~VIDEO_FLAG_KEYFRAME) != 0:
                raise ValueError(
                    f"WVID entry {i} has reserved flag bits set: 0x{flags:08x}"
                )
            if byte_len > MAX_VIDEO_PACKET_BYTES:
                raise ValueError(
                    f"WVID entry {i} byte_len {byte_len} exceeds "
                    f"MAX_VIDEO_PACKET_BYTES ({MAX_VIDEO_PACKET_BYTES})"
                )
            if byte_offset + byte_len >= (1 << 64):
                raise ValueError(f"WVID entry {i} byte span overflows uint64")

            if i == 0:
                if (flags & VIDEO_FLAG_KEYFRAME) == 0:
                    raise ValueError(
                        "WVID entry 0 must have VIDEO_FLAG_KEYFRAME set (stream must start with keyframe)"
                    )
                if byte_offset > MAX_VIDEO_PACKET_GAP_BYTES:
                    raise ValueError(
                        f"WVID initial byte_offset {byte_offset} at frame 0 exceeds "
                        f"MAX_VIDEO_PACKET_GAP_BYTES ({MAX_VIDEO_PACKET_GAP_BYTES})"
                    )
                current_kf_offset = byte_offset
            else:
                if pts_ns < prev_pts:
                    raise ValueError(
                        f"WVID non-monotonic pts_ns at frame {i}: "
                        f"{pts_ns} < {prev_pts}"
                    )
                if byte_offset < prev_end:
                    raise ValueError(
                        f"WVID overlapping or non-monotonic byte_offset at frame {i}: "
                        f"{byte_offset} < prev_end {prev_end}"
                    )
                gap = byte_offset - prev_end
                if gap > MAX_VIDEO_PACKET_GAP_BYTES:
                    raise ValueError(
                        f"WVID inter-packet gap {gap} bytes at frame {i} exceeds "
                        f"MAX_VIDEO_PACKET_GAP_BYTES ({MAX_VIDEO_PACKET_GAP_BYTES})"
                    )

            if flags & VIDEO_FLAG_KEYFRAME:
                current_kf_offset = byte_offset
                kfs.append(i)

            end_off = byte_offset + byte_len
            gop_span = end_off - current_kf_offset
            if gop_span > MAX_VIDEO_GOP_BYTES:
                raise ValueError(
                    f"WVID GOP byte span {gop_span} at frame {i} exceeds "
                    f"MAX_VIDEO_GOP_BYTES ({MAX_VIDEO_GOP_BYTES})"
                )

            if bitstream_len is not None:
                if byte_offset > bitstream_len or byte_len > bitstream_len - byte_offset:
                    raise ValueError(
                        f"WVID entry {i} span [{byte_offset}, "
                        f"{end_off}) exceeds bitstream_len ({bitstream_len})"
                    )

            entries.append(
                VideoFrameEntry(
                    frame_idx=frame_idx,
                    flags=flags,
                    pts_ns=pts_ns,
                    byte_offset=byte_offset,
                    byte_len=byte_len,
                )
            )
            prev_end = end_off
            prev_pts = pts_ns
            off += VIDEO_INDEX_RECORD_SIZE

        idx = cls(entries=entries, version=version, flags=hdr_flags)
        idx._cached_kfs = tuple(kfs)
        idx._cached_kfs_len = frame_count
        return idx

    def _keyframe_indices(self) -> Tuple[int, ...]:
        n = len(self.entries)
        if self._cached_kfs is not None and self._cached_kfs_len == n:
            return self._cached_kfs
        kfs = tuple(
            i for i, rec in enumerate(self.entries) if (rec.flags & VIDEO_FLAG_KEYFRAME)
        )
        self._cached_kfs = kfs
        self._cached_kfs_len = n
        return kfs

    def enclosing_gop(self, frame_idx: int) -> Tuple[int, int, int]:
        """Return ``(keyframe_idx, byte_offset, byte_len_up_to_frame)``."""
        if not isinstance(frame_idx, int) or isinstance(frame_idx, bool):
            raise ValueError(f"frame_idx must be an int, got {type(frame_idx).__name__}")
        n = len(self.entries)
        if frame_idx < 0 or frame_idx >= n:
            raise IndexError(f"frame_idx {frame_idx} out of range [0, {n})")
        kfs = self._keyframe_indices()
        pos = bisect_right(kfs, frame_idx) - 1
        if pos < 0:
            raise ValueError(f"No preceding keyframe found for frame {frame_idx}")
        kf = kfs[pos]
        start_byte = self.entries[kf].byte_offset
        end_byte = self.entries[frame_idx].byte_offset + self.entries[frame_idx].byte_len
        span_len = end_byte - start_byte
        if span_len > MAX_VIDEO_GOP_BYTES:
            raise ValueError(
                f"Enclosing GOP byte span {span_len} exceeds MAX_VIDEO_GOP_BYTES ({MAX_VIDEO_GOP_BYTES})"
            )
        return (kf, start_byte, span_len)

    def minimal_gop_runs(
        self, indices: Sequence[int]
    ) -> List[Tuple[int, int, List[int]]]:
        """Return sorted list of ``(kf_idx, end_idx, sorted_target_indices_in_gop)``."""
        n = len(self.entries)
        if not indices:
            return []
        unique_targets: List[int] = []
        seen = set()
        for q in indices:
            if not isinstance(q, (int, np.integer)) or isinstance(q, bool):
                raise ValueError(f"Frame index must be an int, got {type(q).__name__}")
            qi = int(q)
            if qi < 0 or qi >= n:
                raise IndexError(f"Frame index {qi} out of range [0, {n})")
            if qi not in seen:
                seen.add(qi)
                unique_targets.append(qi)

        kfs = self._keyframe_indices()
        if not kfs:
            raise ValueError("VideoIndex contains no keyframes")

        groups: Dict[int, List[int]] = {}
        for qi in unique_targets:
            pos = bisect_right(kfs, qi) - 1
            if pos < 0:
                raise ValueError(f"No preceding keyframe found for frame {qi}")
            kf = kfs[pos]
            groups.setdefault(kf, []).append(qi)

        runs: List[Tuple[int, int, List[int]]] = []
        for kf in sorted(groups):
            targets = sorted(groups[kf])
            end_idx = targets[-1]
            span_len = (
                self.entries[end_idx].byte_offset + self.entries[end_idx].byte_len
            ) - self.entries[kf].byte_offset
            if span_len > MAX_VIDEO_GOP_BYTES:
                raise ValueError(
                    f"GOP byte span {span_len} for kf={kf}..{end_idx} exceeds "
                    f"MAX_VIDEO_GOP_BYTES ({MAX_VIDEO_GOP_BYTES})"
                )
            runs.append((kf, end_idx, targets))
        return runs


@dataclass
class EventSegment:
    """Single labeled temporal interval ``[start_ns, end_ns)`` (or point if equal)."""

    start_ns: int
    end_ns: int
    label: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EventTrack:
    """Named collection of temporal event/subtask segments (``event/<name>``)."""

    name: str
    segments: List[EventSegment] = field(default_factory=list)


@dataclass(frozen=True)
class OverlayMeta:
    """Cryptographic parent link metadata for a derived overlay shard (``meta/overlay``)."""

    parent_identity: str  # 64-hex SHA-256 of source episode
    parent_episode_id: str
    overlay_kind: str
    allow_override: bool = False


class OverlayLinkError(ValueError):
    """Raised when overlay link verification or parent binding fails."""


class OverlayConflictError(ValueError):
    """Raised when an overlay collides with an existing channel/lane and allow_override=False."""


@dataclass
class Channel:
    """A single named data channel (observation, action, etc)."""

    name: str
    dtype: DType
    shape: List[int]  # Per-timestep shape (excluding T)
    data: np.ndarray  # Raw data, shape [T, ...shape] (or 1-D uint8 bitstream for video)
    semantics: str = ""
    # VLA multi-modal fields (Gap 5)
    modality: Optional["Modality"] = None
    sampling_rate_hz: Optional[float] = None
    content_type: Optional[str] = None
    # Robotics v0.2 fields (Pillars 1 & 2)
    video: Optional[VideoMeta] = None
    video_index: Optional[VideoIndex] = None
    timestamps_ns: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None
    aligned_frame_indices: Optional[np.ndarray] = None

    def __post_init__(self):
        """Validate and convert data if needed."""
        if not isinstance(self.data, np.ndarray):
            self.data = np.array(self.data)
        if self.timestamps_ns is not None and not isinstance(
            self.timestamps_ns, np.ndarray
        ):
            self.timestamps_ns = np.array(self.timestamps_ns)
        if self.valid_mask is not None and not isinstance(self.valid_mask, np.ndarray):
            self.valid_mask = np.asarray(self.valid_mask, dtype=np.bool_)
        if self.aligned_frame_indices is not None and not isinstance(
            self.aligned_frame_indices, np.ndarray
        ):
            self.aligned_frame_indices = np.asarray(
                self.aligned_frame_indices, dtype=np.int64
            )

    @property
    def is_video(self) -> bool:
        """Whether this channel holds an opaque keyframe-indexed video bitstream."""
        return self.video is not None

    @property
    def length(self) -> int:
        """Number of timesteps in the channel."""
        if self.video_index is not None:
            if self.aligned_frame_indices is not None:
                return int(len(self.aligned_frame_indices))
            return len(self.video_index.entries)
        if self.data is None or self.data.ndim == 0:
            return 0
        return int(self.data.shape[0])

    def clone(self) -> "Channel":
        """Create a deep copy."""
        return Channel(
            name=self.name,
            dtype=self.dtype,
            shape=self.shape.copy(),
            data=self.data.copy(),
            semantics=self.semantics,
            modality=self.modality,
            sampling_rate_hz=self.sampling_rate_hz,
            content_type=self.content_type,
            video=self.video,
            video_index=(
                VideoIndex(
                    entries=list(self.video_index.entries),
                    version=self.video_index.version,
                    flags=self.video_index.flags,
                )
                if self.video_index is not None
                else None
            ),
            timestamps_ns=(
                self.timestamps_ns.copy() if self.timestamps_ns is not None else None
            ),
            valid_mask=self.valid_mask.copy() if self.valid_mask is not None else None,
            aligned_frame_indices=(
                self.aligned_frame_indices.copy()
                if self.aligned_frame_indices is not None
                else None
            ),
        )


@dataclass
class Residual:
    """Compact residual encoding for a channel."""

    channel_id: str
    type: str  # "sign2nddiff" or "delta_q"
    data: bytes
    scales: Optional[List[float]] = None
    mask: Optional[bytes] = None


@dataclass
class Provenance:
    """Where an episode came from: which run, which slice of it, what it left.

    Serialized to the ``meta/provenance`` block in glyph canonical JSON, so
    ``sha256`` of that block is the glyph fingerprint of this value. Written
    before ``meta/identity``, which therefore commits to it -- editing
    provenance after the fact breaks ``verify_identity``.

    ``prev_identity`` is the ``episode_identity`` of the preceding episode of
    the same run, which is what turns a set of chunks into a chain. Empty means
    "first, or unchained".

    Every field is always written, even when empty: an omitted key and a key
    holding "" are different canonical JSON, so omitting would make two equal
    provenances hash differently across producers.
    """

    run_id: str = ""
    epoch: int = 0
    first_seq: int = 0
    last_seq: int = 0
    start_state: str = ""  # 64-hex glyph fingerprint of state before first_seq
    end_state: str = ""  # 64-hex glyph fingerprint of state after last_seq
    prev_identity: str = ""  # 64-hex episode_identity of the preceding episode
    # Free-form producer facts: git_commit, schema_fp, and whatever a later
    # producer needs. A string map rather than a struct so both languages sort
    # its keys the same way without anyone maintaining a field order.
    source: Dict[str, str] = field(default_factory=dict)


def _validate_timestamps_array(label: str, ts: np.ndarray, expected_len: int) -> None:
    """Validate a 1-D int64 monotonic non-decreasing timestamp array."""
    if not isinstance(ts, np.ndarray):
        raise ValueError(f"{label} timestamps_ns must be a numpy ndarray")
    if ts.ndim != 1:
        raise ValueError(f"{label} timestamps_ns must be 1-D, got {ts.ndim}-D")
    if ts.dtype != np.dtype(np.int64):
        raise ValueError(
            f"{label} timestamps_ns must have dtype int64, got {ts.dtype}"
        )
    if len(ts) != expected_len:
        raise ValueError(
            f"{label} timestamps_ns length mismatch: got {len(ts)}, want {expected_len}"
        )
    if len(ts) > 1 and bool(np.any(ts[1:] < ts[:-1])):
        raise ValueError(f"{label} timestamps_ns must be monotonic non-decreasing")


def _validate_overlay_meta(ov: OverlayMeta) -> None:
    if not isinstance(ov.parent_identity, str) or not _HEX64_RE.match(
        ov.parent_identity
    ):
        raise OverlayLinkError(
            f"overlay parent_identity must be 64 lowercase hex chars, got {ov.parent_identity!r}"
        )
    if not isinstance(ov.parent_episode_id, str) or not ov.parent_episode_id:
        raise OverlayLinkError("overlay parent_episode_id must be a non-empty string")
    if not isinstance(ov.overlay_kind, str) or not ov.overlay_kind:
        raise OverlayLinkError("overlay overlay_kind must be a non-empty string")
    if not isinstance(ov.allow_override, bool):
        raise OverlayLinkError("overlay allow_override must be a bool")


@dataclass
class Episode:
    """
    Universal episode interchange format.

    Captures all common episode data across formats:
    - Observations: named channels (e.g., "image", "state/pos")
    - Actions: discrete and/or continuous action channels
    - Rewards: scalar reward signal
    - Terminations/Truncations: episode boundary flags
    - Omens: cached model predictions per channel per model
    - Residuals: compact innovation representations
    - Events: temporal event / subtask segment tracks (v0.2)
    - Metadata: format-specific auxiliary data
    """

    # Identity
    id: str
    env_id: str = ""

    # Temporal info
    length: int = 0
    timebase: TimebaseSpec = field(default_factory=TimebaseSpec)
    timestamps_ns: Optional[np.ndarray] = None

    # Core data streams
    observations: Dict[str, Channel] = field(default_factory=dict)
    actions: Dict[str, Channel] = field(default_factory=dict)
    rewards: Optional[Channel] = None
    terminations: Optional[Channel] = None
    truncations: Optional[Channel] = None

    # W-SHARD specific: cached predictions
    # Key structure: channel_id -> model_id -> Channel
    omens: Dict[str, Dict[str, Channel]] = field(default_factory=dict)

    # Predictive uncertainty for an omen, one level deeper than omens because
    # the block name is uncert/{channel_id}/{model_id}/{uncert_type}: one model
    # can publish several kinds (variance, entropy, ...) for the same channel.
    # Key structure: channel_id -> model_id -> uncert_type -> Channel
    uncerts: Dict[str, Dict[str, Dict[str, Channel]]] = field(default_factory=dict)

    # W-SHARD specific: residual encodings
    residuals: Dict[str, Residual] = field(default_factory=dict)

    # Robotics v0.2: temporal event / subtask segment tracks (event/<name>)
    events: Dict[str, EventTrack] = field(default_factory=dict)

    # Robotics v0.2: derived overlay metadata (meta/overlay) and merged overlay IDs
    overlay: Optional[OverlayMeta] = None
    overlay_identities: List[str] = field(default_factory=list)

    # Format-specific metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Source format (set on load, informational)
    source_format: Format = Format.UNKNOWN

    # Run provenance (meta/provenance). None means the block is not written.
    provenance: Optional[Provenance] = None

    # Chunked episode fields (Gap 1)
    chunk_index: Optional[int] = None
    total_chunks: Optional[int] = None
    timestep_range: Optional[List[int]] = None  # [start_t, end_t]

    @property
    def is_chunked(self) -> bool:
        """Whether this episode is a chunk of a larger episode."""
        return self.chunk_index is not None

    def _iter_all_channels(self) -> List[Tuple[str, Optional[Channel]]]:
        """Return (label, channel) pairs across every tensor/video lane."""
        out: List[Tuple[str, Optional[Channel]]] = []
        for name, ch in self.observations.items():
            out.append((f"Observation '{name}'", ch))
        for name, ch in self.actions.items():
            out.append((f"Action '{name}'", ch))
        if self.rewards is not None:
            out.append(("Rewards", self.rewards))
        if self.terminations is not None:
            out.append(("Terminations", self.terminations))
        if self.truncations is not None:
            out.append(("Truncations", self.truncations))
        for ch_id, models in self.omens.items():
            for model_id, ch in models.items():
                out.append((f"Omen '{ch_id}/{model_id}'", ch))
        for ch_id, models in self.uncerts.items():
            for model_id, utypes in models.items():
                for utype, ch in utypes.items():
                    out.append((f"Uncert '{ch_id}/{model_id}/{utype}'", ch))
        return out

    def validate(self) -> None:
        """
        Validate episode for internal consistency.

        Raises:
            ValueError: If validation fails
        """
        if not self.id:
            raise ValueError("Episode ID is required")

        all_channels = self._iter_all_channels()
        for label, ch in all_channels:
            if ch is None:
                raise ValueError(f"Nil channel: {label}")

        has_per_channel_ts = any(
            ch is not None and ch.timestamps_ns is not None for _, ch in all_channels
        )

        # Length validation (§2.2 & §3.1)
        if self.overlay is None:
            if not has_per_channel_ts:
                if self.length <= 0:
                    raise ValueError(f"Invalid episode length: {self.length}")
            else:
                if self.length < 0:
                    raise ValueError(f"Invalid episode length: {self.length}")
        else:
            if self.length < 0:
                raise ValueError(f"Invalid episode length: {self.length}")
            _validate_overlay_meta(self.overlay)

        # Validate epoch_ns_str if set
        if self.timebase.epoch_ns_str:
            if not isinstance(
                self.timebase.epoch_ns_str, str
            ) or not _EPOCH_NS_STR_RE.match(self.timebase.epoch_ns_str):
                raise ValueError(
                    f"timebase.epoch_ns_str must be a base-10 integer string, "
                    f"got {self.timebase.epoch_ns_str!r}"
                )

        # Validate episode-level timestamps_ns if present
        if self.timestamps_ns is not None:
            _validate_timestamps_array("Episode", self.timestamps_ns, self.length)

        # Validate chunk fields if present
        if self.chunk_index is not None:
            if self.chunk_index < 0:
                raise ValueError(f"chunk_index must be >= 0, got {self.chunk_index}")
            if self.total_chunks is not None:
                if self.total_chunks <= 0:
                    raise ValueError(
                        f"total_chunks must be > 0, got {self.total_chunks}"
                    )
                if self.chunk_index >= self.total_chunks:
                    raise ValueError(
                        f"chunk_index {self.chunk_index} out of range "
                        f"[0, {self.total_chunks})"
                    )
            if self.timestep_range is not None:
                if len(self.timestep_range) != 2:
                    raise ValueError("timestep_range must be [start_t, end_t]")
                if self.timestep_range[0] > self.timestep_range[1]:
                    raise ValueError("timestep_range start must be <= end")

        # Validate all channels
        for label, ch in all_channels:
            assert ch is not None
            if ch.is_video:
                assert ch.video is not None
                if ch.video_index is None:
                    raise ValueError(f"{label} video channel missing video_index")
                if ch.dtype != DType.UINT8:
                    raise ValueError(
                        f"{label} video channel must have dtype u8, got {ch.dtype.value}"
                    )
                expected_shape = [ch.video.height, ch.video.width, 3]
                if ch.shape != expected_shape:
                    raise ValueError(
                        f"{label} video channel shape mismatch: "
                        f"got {ch.shape}, want {expected_shape}"
                    )
                if ch.data.ndim != 1 or ch.data.dtype != np.uint8:
                    raise ValueError(
                        f"{label} video channel data must be 1-D uint8 bitstream"
                    )
                ch.video_index.validate(bitstream_len=int(ch.data.nbytes))

            if ch.timestamps_ns is None:
                if ch.length != self.length and not (
                    self.overlay is not None and self.length == 0
                ):
                    raise ValueError(
                        f"{label} length mismatch: "
                        f"got {ch.length}, want {self.length}"
                    )
            else:
                _validate_timestamps_array(label, ch.timestamps_ns, ch.length)
                if (
                    ch.is_video
                    and ch.video_index is not None
                    and ch.aligned_frame_indices is None
                ):
                    pts = np.array(
                        [e.pts_ns for e in ch.video_index.entries], dtype=np.int64
                    )
                    if not np.array_equal(ch.timestamps_ns, pts):
                        raise ValueError(
                            f"{label} timestamps_ns must equal video_index pts_ns"
                        )

        # Validate event tracks (§2.3)
        for track_name, track in self.events.items():
            _validate_event_track_name(track_name)
            if track is None:
                raise ValueError(f"Nil event track: {track_name}")
            for idx, seg in enumerate(track.segments):
                if (
                    not isinstance(seg.start_ns, int)
                    or isinstance(seg.start_ns, bool)
                    or abs(seg.start_ns) > _MAX_SAFE_INT
                ):
                    raise ValueError(
                        f"Event '{track_name}' segment {idx} invalid start_ns: {seg.start_ns!r}"
                    )
                if (
                    not isinstance(seg.end_ns, int)
                    or isinstance(seg.end_ns, bool)
                    or abs(seg.end_ns) > _MAX_SAFE_INT
                ):
                    raise ValueError(
                        f"Event '{track_name}' segment {idx} invalid end_ns: {seg.end_ns!r}"
                    )
                if seg.start_ns > seg.end_ns:
                    raise ValueError(
                        f"Event '{track_name}' segment {idx} start_ns ({seg.start_ns}) > "
                        f"end_ns ({seg.end_ns})"
                    )
                if not isinstance(seg.label, str):
                    raise ValueError(
                        f"Event '{track_name}' segment {idx} label must be str"
                    )
                if not isinstance(seg.meta, dict):
                    raise ValueError(
                        f"Event '{track_name}' segment {idx} meta must be dict"
                    )

    def align(
        self,
        to: Union[str, np.ndarray, Sequence[int]],
        policy: Union[
            Literal["causal_nearest", "nearest", "linear", "hold"], Dict[str, str]
        ] = "causal_nearest",
        max_gap_ns: Optional[int] = None,
        channels: Optional[Sequence[str]] = None,
        fill_value: Optional[Union[float, int, bool]] = None,
        return_masks: bool = False,
    ) -> Union["Episode", Tuple["Episode", Dict[str, np.ndarray]]]:
        """Align a multi-rate episode onto a common target timestamp grid."""
        from .align import align_episode

        return align_episode(
            self,
            to=to,
            policy=policy,
            max_gap_ns=max_gap_ns,
            channels=channels,
            fill_value=fill_value,
            return_masks=return_masks,
        )

    def active_events(
        self,
        track_name: str,
        timestamps_ns: Optional[Sequence[int]] = None,
    ) -> List[List[EventSegment]]:
        """Query active event segments at each timestamp (handling ``epoch_ns_str``)."""
        from .align import active_events as _active_events

        return _active_events(self, track_name, timestamps_ns=timestamps_ns)

    def clone(self) -> "Episode":
        """Create a deep copy."""
        ep = Episode(
            id=self.id,
            env_id=self.env_id,
            length=self.length,
            timebase=TimebaseSpec(
                type=self.timebase.type,
                tick_hz=self.timebase.tick_hz,
                epoch_ns=self.timebase.epoch_ns,
                epoch_ns_str=self.timebase.epoch_ns_str,
            ),
            timestamps_ns=(
                self.timestamps_ns.copy() if self.timestamps_ns is not None else None
            ),
            source_format=self.source_format,
            overlay=self.overlay,
            overlay_identities=list(self.overlay_identities),
            chunk_index=self.chunk_index,
            total_chunks=self.total_chunks,
            timestep_range=self.timestep_range.copy() if self.timestep_range else None,
        )

        # Clone observations
        for k, v in self.observations.items():
            ep.observations[k] = v.clone()

        # Clone actions
        for k, v in self.actions.items():
            ep.actions[k] = v.clone()

        # Clone rewards, terminations, truncations
        if self.rewards:
            ep.rewards = self.rewards.clone()
        if self.terminations:
            ep.terminations = self.terminations.clone()
        if self.truncations:
            ep.truncations = self.truncations.clone()

        # Clone omens
        for ch_id, models in self.omens.items():
            ep.omens[ch_id] = {}
            for model_id, ch in models.items():
                ep.omens[ch_id][model_id] = ch.clone()

        # Clone uncerts
        for ch_id, models in self.uncerts.items():
            ep.uncerts[ch_id] = {}
            for model_id, types in models.items():
                ep.uncerts[ch_id][model_id] = {
                    t: ch.clone() for t, ch in types.items()
                }

        # Clone residuals (shallow - data is bytes)
        for k, v in self.residuals.items():
            ep.residuals[k] = Residual(
                channel_id=v.channel_id,
                type=v.type,
                data=v.data,
                scales=v.scales.copy() if v.scales else None,
                mask=v.mask,
            )

        # Clone events
        for k, trk in self.events.items():
            ep.events[k] = EventTrack(
                name=trk.name,
                segments=[
                    EventSegment(
                        start_ns=s.start_ns,
                        end_ns=s.end_ns,
                        label=s.label,
                        meta=copy.deepcopy(s.meta),
                    )
                    for s in trk.segments
                ],
            )

        # Clone provenance (deep)
        if self.provenance is not None:
            ep.provenance = Provenance(
                run_id=self.provenance.run_id,
                epoch=self.provenance.epoch,
                first_seq=self.provenance.first_seq,
                last_seq=self.provenance.last_seq,
                start_state=self.provenance.start_state,
                end_state=self.provenance.end_state,
                prev_identity=self.provenance.prev_identity,
                source=dict(self.provenance.source),
            )

        # Clone metadata (deep)
        ep.metadata = copy.deepcopy(self.metadata)

        return ep
