"""
W-SHARD native format adapter.

W-SHARD is a single-file episode container for action-conditioned world modeling.
It standardizes three lanes per channel:
  - Signal: Ground truth observations
  - Omen: Cached model predictions
  - Residual: Compact innovation representation

Container format: Shard v2 with role=0x05
"""

import hashlib
import io
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Union, BinaryIO, Dict, Any, Optional, List, Sequence, Set, Tuple
import numpy as np

import crc32c
import xxhash

from ._canonjson import canon_json, from_json_loose, is_canonical

from .types import (
    Episode,
    Channel,
    DType,
    EventSegment,
    EventTrack,
    Format,
    OverlayConflictError,
    OverlayLinkError,
    OverlayMeta,
    TimebaseSpec,
    TimebaseType,
    Residual,
    Modality,
    Provenance,
    VIDEO_CODEC_CONTENT_TYPE,
    VideoIndex,
    VideoMeta,
    _EPOCH_NS_STR_RE,
    _HEX64_RE,
    _validate_event_track_name,
    _validate_overlay_meta,
    _validate_timestamps_array,
)
from .compress import (
    CompressionType,
    CompressionLevel,
    Compressor,
    compression_byte,
    compression_from_byte,
    BLOCK_FLAG_COMPRESSED,
    BLOCK_FLAG_ZSTD,
    BLOCK_FLAG_LZ4,
    BLOCK_FLAG_CHUNKED,
    KNOWN_BLOCK_FLAGS,
    MAX_DECOMPRESS_SIZE,
    should_compress,
)
from .residual import (
    pack_residual_bitmask,
    unpack_residual_bitmask,
    HAS_COWRIE,
)

# meta/wshard's "version". Distinct from VERSION below, which is the binary
# container revision in the header; this one names the metadata schema and must
# match what the Go writer emits, since it is inside the seal.
WSHARD_VERSION = "0.1"
WSHARD_VERSION_V02 = "0.2"
SUPPORTED_WSHARD_VERSIONS = frozenset({WSHARD_VERSION, WSHARD_VERSION_V02})

# Robotics v0.2 canonical block names & schemas
OVERLAY_BLOCK = "meta/overlay"
OVERLAY_SCHEMA = "wshard.overlay.v1"
EVENT_SCHEMA = "wshard.event.v1"

# Residual encoding identifiers
RESIDUAL_ENCODING_RAW = "raw"
RESIDUAL_ENCODING_COWRIE_BITMASK = "cowrie_bitmask"


# W-SHARD magic bytes
MAGIC = b"SHRD"
VERSION = 0x02
ROLE_WSHARD = 0x05

# Header size
HEADER_SIZE = 64
INDEX_ENTRY_SIZE = 48

# Default alignment
DEFAULT_ALIGNMENT = 32

# Header feature flags (matching FORMAT.md & go/shard/shard_format.go)
SHARD_FLAG_HAS_SCHEMA = 0x0010
SHARD_FLAG_HAS_CHECKSUMS = 0x0020
SHARD_FLAG_STREAMING = 0x0040
SHARD_FLAG_HAS_CONTENT_TYPES = 0x0080

# Content types for entry[44:46] (lower 16 bits of reserved, LE uint16)
CONTENT_TYPE_UNKNOWN = 0x0000
CONTENT_TYPE_TENSOR = 0x0001
CONTENT_TYPE_JSON = 0x0002
CONTENT_TYPE_VIDEO = 0x0008
CONTENT_TYPE_BLOB = 0x000A

# Security limits (matching SECURITY.md & go/shard/shard_format.go)
MAX_ENTRY_COUNT = 10_000_000
MAX_INDEX_SIZE = 1 << 30  # 1 GiB
MAX_STRING_TABLE_SIZE = 100 * 1024 * 1024  # 100 MiB

# Closed canonical 9-lane set (ROBOTICS_V02_SPEC.md §3.2)
CANONICAL_LANES = frozenset(
    {
        "signal",
        "action",
        "reward",
        "done",
        "omen",
        "uncert",
        "residual",
        "event",
        "time",
    }
)

# Identity leaf map over every other block's uncompressed bytes (glyph
# SPEC-CANON.md §4): {"v":1,"leaf":"sha256","entries":{name: hex}} as canonical
# JSON, so sha256(block) == glyph.fingerprint(value). Written last by
# _encode_wshard, and by streaming.WShardStreamWriter.end_episode from leaves
# it hashes per block as it writes. ponytail: flat leaf map; switch to an
# RFC 6962 tree when a dataset needs O(log n) proofs.
IDENTITY_BLOCK = "meta/identity"

# Run provenance: which run and epoch produced this episode, which sequence
# range it covers, the state fingerprints it starts and ends on, and the
# identity of the episode before it. Canonical JSON like the identity block, so
# sha256(block) == glyph.fingerprint(value). Written immediately before
# meta/identity so the identity commits to it. Optional: files without a
# producer that knows these facts simply omit the block.
PROVENANCE_BLOCK = "meta/provenance"


def _validate_lanes(lanes: Optional[List[str]]) -> Optional[Set[str]]:
    """Validate requested lanes against the closed 9-lane canonical set."""
    if lanes is None:
        return None
    lane_set = set(lanes)
    unknown = lane_set - CANONICAL_LANES
    if unknown:
        raise ValueError(
            f"Unknown lane(s): {sorted(unknown)}. "
            f"Valid lanes are: {sorted(CANONICAL_LANES)}"
        )
    return lane_set


def _block_filter_keep(
    name: str,
    channel_filter: Optional[Set[str]] = None,
    lane_filter: Optional[Set[str]] = None,
) -> bool:
    """Return True if ``name`` passes both ``lane_filter`` and ``channel_filter``.

    Implements ROBOTICS_V02_SPEC.md §3.2 intersection semantics:
      - ``meta/*`` always loads.
      - ``signal/<rem>`` and ``index/<rem>`` belong to lane ``"signal"``;
        channel matches if ``<rem>`` or its first path segment is in ``channel_filter``.
      - ``action/<rem>`` belongs to lane ``"action"``; same channel match rule.
      - ``omen/<id>/...``, ``uncert/<id>/...``, ``residual/<id>/...`` belong to
        their respective lanes; channel matches on first segment ``<id>``.
      - ``event/<name>`` belongs to lane ``"event"``; channel matches on ``<name>``.
      - ``time/<lane>/<rem>`` belongs to lane ``"time"``; channel matches on ``<rem>``
        (or its first segment). Episode-level ``time/ticks`` / ``time/timestamps_ns``
        load whenever ``"time"`` passes ``lane_filter``.
      - ``reward`` belongs to lane ``"reward"``; ``done`` and ``truncation``
        belong to lane ``"done"`` (controlled solely by ``lane_filter``).
    """
    if name.startswith("meta/"):
        return True

    if name.startswith("signal/") or name.startswith("index/"):
        if lane_filter is not None and "signal" not in lane_filter:
            return False
        if channel_filter is not None:
            rem = name.split("/", 1)[1]
            return rem in channel_filter or rem.split("/", 1)[0] in channel_filter
        return True

    if name.startswith("action/"):
        if lane_filter is not None and "action" not in lane_filter:
            return False
        if channel_filter is not None:
            rem = name[7:]
            return rem in channel_filter or rem.split("/", 1)[0] in channel_filter
        return True

    if name == "reward":
        return lane_filter is None or "reward" in lane_filter

    if name in ("done", "truncation"):
        return lane_filter is None or "done" in lane_filter

    for lane_name, prefix in (
        ("omen", "omen/"),
        ("uncert", "uncert/"),
        ("residual", "residual/"),
    ):
        if name.startswith(prefix):
            if lane_filter is not None and lane_name not in lane_filter:
                return False
            if channel_filter is not None:
                rem = name[len(prefix) :]
                if lane_name == "residual" and rem.endswith("/sign2nddiff"):
                    if rem[:-12] in channel_filter:
                        return True
                return rem in channel_filter or rem.split("/", 1)[0] in channel_filter
            return True

    if name.startswith("event/"):
        if lane_filter is not None and "event" not in lane_filter:
            return False
        if channel_filter is not None:
            return name[6:] in channel_filter
        return True

    if name.startswith("time/"):
        if lane_filter is not None and "time" not in lane_filter:
            return False
        if channel_filter is not None:
            rest = name[5:]
            if "/" in rest:
                _, rem = rest.split("/", 1)
                return rem in channel_filter or rem.split("/", 1)[0] in channel_filter
        return True

    # Unknown custom prefix: excluded under an explicit lane filter, kept otherwise.
    return lane_filter is None


def _channel_filter_keep(name: str, allowed: set) -> bool:
    """Return True if ``name`` should be loaded under a ``channels=`` filter."""
    return _block_filter_keep(name, channel_filter=allowed, lane_filter=None)


def _write_atomic(
    data: bytes, path_or_file: Union[str, Path, BinaryIO]
) -> None:
    """Write bytes atomically on filesystem paths (temp file + fsync + os.replace)."""
    if isinstance(path_or_file, (str, Path)):
        target = Path(path_or_file)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = Path(f.name)
                f.write(data)
                # On the disk before the rename publishes the file.
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(tmp_path), str(target))
            tmp_path = None
            try:
                dir_fd = os.open(str(target.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    else:
        # Caller owns the handle, so it owns the durability too.
        path_or_file.write(data)


def _merge_overlay_into(
    base: Episode, ov: Episode, allow_override: bool
) -> None:
    """Deterministically merge an overlay Episode into ``base`` with collision guards."""
    # Uniform length compatibility check (§3.3):
    # If both base and overlay declare positive uniform lengths and the overlay
    # carries uniform (non-per-channel-timestamped) channels, lengths must match.
    if base.length > 0 and ov.length > 0 and ov.length != base.length:
        ov_channels = ov._iter_all_channels()
        has_uniform_ch = any(
            ch is not None and ch.timestamps_ns is None for _, ch in ov_channels
        )
        if has_uniform_ch or not ov_channels:
            raise OverlayLinkError(
                f"Overlay '{ov.id}' length mismatch: overlay length_T={ov.length}, "
                f"base length_T={base.length}"
            )

    for name, ch in ov.observations.items():
        if name in base.observations and not allow_override:
            raise OverlayConflictError(
                f"Overlay conflicts with existing observation channel 'signal/{name}' "
                "(pass allow_override=True to overwrite)"
            )
        base.observations[name] = ch

    for name, ch in ov.actions.items():
        if name in base.actions and not allow_override:
            raise OverlayConflictError(
                f"Overlay conflicts with existing action channel 'action/{name}' "
                "(pass allow_override=True to overwrite)"
            )
        base.actions[name] = ch

    for ch_id, models in ov.omens.items():
        for model_id, ch in models.items():
            if model_id in base.omens.get(ch_id, {}) and not allow_override:
                raise OverlayConflictError(
                    f"Overlay conflicts with existing omen 'omen/{ch_id}/{model_id}' "
                    "(pass allow_override=True to overwrite)"
                )
            base.omens.setdefault(ch_id, {})[model_id] = ch

    for ch_id, models in ov.uncerts.items():
        for model_id, utypes in models.items():
            for utype, ch in utypes.items():
                if (
                    utype in base.uncerts.get(ch_id, {}).get(model_id, {})
                    and not allow_override
                ):
                    raise OverlayConflictError(
                        f"Overlay conflicts with existing uncert "
                        f"'uncert/{ch_id}/{model_id}/{utype}' "
                        "(pass allow_override=True to overwrite)"
                    )
                base.uncerts.setdefault(ch_id, {}).setdefault(model_id, {})[utype] = ch

    for ch_id, res in ov.residuals.items():
        if ch_id in base.residuals and not allow_override:
            raise OverlayConflictError(
                f"Overlay conflicts with existing residual 'residual/{ch_id}' "
                "(pass allow_override=True to overwrite)"
            )
        base.residuals[ch_id] = res

    for tname, track in ov.events.items():
        if tname in base.events and not allow_override:
            raise OverlayConflictError(
                f"Overlay conflicts with existing event track 'event/{tname}' "
                "(pass allow_override=True to overwrite)"
            )
        base.events[tname] = track

    if ov.rewards is not None:
        if base.rewards is not None and not allow_override:
            raise OverlayConflictError(
                "Overlay conflicts with existing 'reward' block "
                "(pass allow_override=True to overwrite)"
            )
        base.rewards = ov.rewards

    if ov.terminations is not None:
        if base.terminations is not None and not allow_override:
            raise OverlayConflictError(
                "Overlay conflicts with existing 'done' block "
                "(pass allow_override=True to overwrite)"
            )
        base.terminations = ov.terminations

    if ov.truncations is not None:
        if base.truncations is not None and not allow_override:
            raise OverlayConflictError(
                "Overlay conflicts with existing 'truncation' block "
                "(pass allow_override=True to overwrite)"
            )
        base.truncations = ov.truncations


def _load_single_wshard(
    path_or_file: Union[str, Path, BinaryIO],
    channel_filter: Optional[Set[str]],
    lane_filter: Optional[Set[str]],
    channels: Optional[List[str]],
    lanes: Optional[List[str]],
) -> Episode:
    if isinstance(path_or_file, (str, Path)) and (
        channel_filter is not None or lane_filter is not None
    ):
        return _decode_wshard_streaming(
            str(path_or_file), channel_filter=channel_filter, lane_filter=lane_filter
        )

    if isinstance(path_or_file, (str, Path)):
        with open(path_or_file, "rb") as f:
            data = f.read()
    else:
        data = path_or_file.read()

    return _decode_wshard(data, channels=channels, lanes=lanes)


def load_wshard(
    path_or_file: Union[str, Path, BinaryIO],
    channels: Optional[List[str]] = None,
    lanes: Optional[List[str]] = None,
    overlays: Optional[Sequence[Union[str, Path]]] = None,
    verify_links: bool = True,
    allow_override: bool = False,
) -> Episode:
    """
    Load an episode from W-SHARD format, optionally verifying and merging derived overlays.

    Args:
        path_or_file: File path or file-like object
        channels: Optional list of channel ids to load (e.g. ``["state", "ctrl"]``).
        lanes: Optional list of canonical lane names to load (closed set of 9:
            ``signal``, ``action``, ``reward``, ``done``, ``omen``, ``uncert``,
            ``residual``, ``event``, ``time``). Unknown lane names raise ValueError.
            Evaluated before seeking/reading/decompressing payload blocks.
        overlays: Optional sequence of overlay ``.wshard`` paths to merge in order.
        verify_links: When True (default, fail-closed), runs full on-disk
            ``verify_identity`` on source AND every overlay and asserts every
            overlay's ``meta/overlay.parent_identity == src_identity``.
        allow_override: When False (default, fail-closed), raises
            ``OverlayConflictError`` on any channel/lane collision.

    Returns:
        Episode with loaded (and merged) data.
    """
    lane_filter = _validate_lanes(lanes)
    channel_filter = set(channels) if channels is not None else None

    if not overlays:
        return _load_single_wshard(
            path_or_file, channel_filter, lane_filter, channels, lanes
        )

    overlay_paths = list(overlays)
    applied_identities: List[str] = []

    # Handle BinaryIO seekability under verify_links=True (§3.3)
    is_path = isinstance(path_or_file, (str, Path))
    start_pos = 0
    if not is_path:
        is_seekable = hasattr(path_or_file, "seekable") and bool(
            path_or_file.seekable()
        )
        if verify_links and not is_seekable:
            raise OverlayLinkError(
                "verify_links=True requires a file path or seekable BinaryIO stream"
            )
        if is_seekable:
            start_pos = path_or_file.tell()

    if verify_links:
        try:
            src_identity = verify_identity(path_or_file)
        except Exception as exc:
            raise OverlayLinkError(
                f"Source episode identity verification failed: {exc}"
            ) from exc
        if not is_path:
            path_or_file.seek(start_pos)

        for ov_path in overlay_paths:
            try:
                ov_identity = verify_identity(ov_path)
            except Exception as exc:
                raise OverlayLinkError(
                    f"Overlay {ov_path} identity verification failed: {exc}"
                ) from exc
            raw_ov = _read_single_block(ov_path, OVERLAY_BLOCK)
            if raw_ov is None:
                raise OverlayLinkError(
                    f"Overlay {ov_path} missing required '{OVERLAY_BLOCK}' block"
                )
            ov_meta = _overlay_from_block(raw_ov)
            if ov_meta.parent_identity != src_identity:
                raise OverlayLinkError(
                    f"Overlay {ov_path} parent_identity mismatch: "
                    f"expected {src_identity}, got {ov_meta.parent_identity}"
                )
            applied_identities.append(ov_identity)
    else:
        for ov_path in overlay_paths:
            raw_ov = _read_single_block(ov_path, OVERLAY_BLOCK)
            if raw_ov is None:
                raise OverlayLinkError(
                    f"Overlay {ov_path} missing required '{OVERLAY_BLOCK}' block"
                )
            _overlay_from_block(raw_ov)
            try:
                applied_identities.append(episode_identity(ov_path))
            except Exception:
                pass

    base = _load_single_wshard(
        path_or_file, channel_filter, lane_filter, channels, lanes
    )
    for ov_path in overlay_paths:
        ov_ep = _load_single_wshard(
            ov_path, channel_filter, lane_filter, channels, lanes
        )
        _merge_overlay_into(base, ov_ep, allow_override=allow_override)

    base.overlay = None
    base.overlay_identities = applied_identities
    return base


def compute_crc32(data: bytes) -> int:
    """
    Compute CRC32C (Castagnoli) checksum, matching Go's crc32.Castagnoli.
    """
    return crc32c.crc32c(data)


def save_wshard(
    ep: Episode,
    path_or_file: Union[str, Path, BinaryIO],
    compression: CompressionType = CompressionType.NONE,
    compression_level: CompressionLevel = CompressionLevel.DEFAULT,
) -> None:
    """
    Save an episode to W-SHARD format.

    On filesystem paths, writes atomically via a sibling temp file, fsyncs
    before rename, and replaces the target path via ``os.replace``.

    Args:
        ep: Episode to save
        path_or_file: Output file path or file-like object
        compression: Compression algorithm to use
        compression_level: Compression level
    """
    ep.validate()
    data = _encode_wshard(ep, compression, compression_level)
    _write_atomic(data, path_or_file)


def save_overlay(
    overlay_ep: Episode,
    path_or_file: Union[str, Path, BinaryIO],
    *,
    parent_identity: Optional[str] = None,
    parent_path: Optional[Union[str, Path]] = None,
    overlay_kind: Optional[str] = None,
    compression: CompressionType = CompressionType.ZSTD,
    compression_level: CompressionLevel = CompressionLevel.DEFAULT,
) -> str:
    """Save a derived overlay shard (``meta/overlay`` + ``meta/identity``) and return its 64-hex identity.

    If ``parent_path`` is provided and ``parent_identity`` is None, verifies the
    parent on disk via ``verify_identity(parent_path)`` and extracts its
    ``episode_id`` when not already set on ``overlay_ep.overlay``.
    """
    resolved_parent_id = parent_identity
    if resolved_parent_id is None:
        if parent_path is not None:
            try:
                resolved_parent_id = verify_identity(parent_path)
            except Exception as exc:
                raise OverlayLinkError(
                    f"Parent episode verification failed for {parent_path}: {exc}"
                ) from exc
        elif overlay_ep.overlay is not None:
            resolved_parent_id = overlay_ep.overlay.parent_identity
        else:
            raise OverlayLinkError(
                "save_overlay requires parent_identity, parent_path, or overlay_ep.overlay"
            )

    if not isinstance(resolved_parent_id, str) or not _HEX64_RE.match(
        resolved_parent_id
    ):
        raise OverlayLinkError(
            f"parent_identity must be 64 lowercase hex chars, got {resolved_parent_id!r}"
        )

    parent_episode_id = (
        overlay_ep.overlay.parent_episode_id
        if overlay_ep.overlay is not None and overlay_ep.overlay.parent_episode_id
        else ""
    )
    if not parent_episode_id and parent_path is not None:
        raw_meta_ep = _read_single_block(parent_path, "meta/episode")
        if raw_meta_ep is not None:
            try:
                parent_episode_id = str(
                    json.loads(raw_meta_ep.decode("utf-8")).get("episode_id", "")
                )
            except Exception:
                parent_episode_id = ""
    if not parent_episode_id:
        parent_episode_id = overlay_ep.id

    resolved_kind = (
        overlay_kind
        if overlay_kind is not None
        else (overlay_ep.overlay.overlay_kind if overlay_ep.overlay is not None else "")
    )
    allow_ov = (
        overlay_ep.overlay.allow_override
        if overlay_ep.overlay is not None
        else False
    )

    ov_meta = OverlayMeta(
        parent_identity=resolved_parent_id,
        parent_episode_id=parent_episode_id,
        overlay_kind=resolved_kind,
        allow_override=allow_ov,
    )
    _validate_overlay_meta(ov_meta)

    prev_overlay = overlay_ep.overlay
    try:
        overlay_ep.overlay = ov_meta
        overlay_ep.validate()
        data, identity_hex = _encode_wshard_with_identity(
            overlay_ep, compression, compression_level
        )
    finally:
        overlay_ep.overlay = prev_overlay

    _write_atomic(data, path_or_file)
    return identity_hex


def _parse_and_validate_header(
    header: bytes,
    file_size: int,
    expected_role: Optional[int] = ROLE_WSHARD,
) -> Dict[str, Any]:
    """Parse and strictly validate a 64-byte Shard v2 header against SECURITY.md limits."""
    if len(header) < HEADER_SIZE:
        raise ValueError("Data too short for W-SHARD header")

    if header[:4] != MAGIC:
        raise ValueError(f"Invalid W-SHARD magic: {header[:4]!r}")

    version = header[4]
    role = header[5]
    if version != VERSION:
        raise ValueError(f"Unsupported W-SHARD version: {version}")
    if expected_role is not None and role != expected_role:
        raise ValueError(f"Invalid W-SHARD role: {role}")

    flags = struct.unpack_from("<H", header, 6)[0]
    alignment = header[8]
    if alignment not in (0, 16, 32, 64):
        raise ValueError(
            f"Invalid W-SHARD alignment: {alignment} (expected 0, 16, 32, or 64)"
        )
    compression_default = compression_from_byte(header[9])
    index_entry_size = struct.unpack_from("<H", header, 10)[0]
    entry_count = struct.unpack_from("<I", header, 12)[0]
    string_table_offset = struct.unpack_from("<Q", header, 16)[0]
    data_section_offset = struct.unpack_from("<Q", header, 24)[0]
    schema_offset = struct.unpack_from("<Q", header, 32)[0]
    total_file_size = struct.unpack_from("<Q", header, 40)[0]

    if index_entry_size != INDEX_ENTRY_SIZE:
        raise ValueError(
            f"Invalid index_entry_size: {index_entry_size} (expected {INDEX_ENTRY_SIZE})"
        )
    if entry_count > MAX_ENTRY_COUNT:
        raise ValueError(
            f"Entry count {entry_count} exceeds limit {MAX_ENTRY_COUNT}"
        )

    index_size = entry_count * index_entry_size
    if index_size > MAX_INDEX_SIZE:
        raise ValueError(
            f"Index size {index_size} exceeds limit {MAX_INDEX_SIZE}"
        )

    index_end = HEADER_SIZE + index_size
    if index_end > file_size:
        raise ValueError(
            f"Index section extends past EOF (need {index_end}, file size {file_size})"
        )

    if string_table_offset < index_end:
        raise ValueError(
            f"string_table_offset ({string_table_offset}) overlaps index (end={index_end})"
        )
    if string_table_offset > file_size:
        raise ValueError(
            f"string_table_offset ({string_table_offset}) exceeds file size ({file_size})"
        )

    if data_section_offset < string_table_offset:
        raise ValueError(
            f"data_section_offset ({data_section_offset}) < string_table_offset ({string_table_offset})"
        )
    if data_section_offset > file_size:
        raise ValueError(
            f"data_section_offset ({data_section_offset}) exceeds file size ({file_size})"
        )

    string_table_size = data_section_offset - string_table_offset
    if string_table_size > MAX_STRING_TABLE_SIZE:
        raise ValueError(
            f"String table size {string_table_size} exceeds limit {MAX_STRING_TABLE_SIZE}"
        )

    if total_file_size > 0:
        if file_size < total_file_size:
            raise ValueError(
                f"File truncated: actual size {file_size} < header total_file_size {total_file_size}"
            )
        if file_size > total_file_size:
            raise ValueError(
                f"Trailing data after shard: actual size {file_size} > header total_file_size {total_file_size}"
            )

    return {
        "version": version,
        "role": role,
        "flags": flags,
        "alignment": alignment,
        "compression_default": compression_default,
        "compression_default_byte": header[9],
        "index_entry_size": index_entry_size,
        "entry_count": entry_count,
        "string_table_offset": string_table_offset,
        "data_section_offset": data_section_offset,
        "schema_offset": schema_offset,
        "total_file_size": total_file_size,
    }


def _resolve_block_compression(
    entry_flags: int,
    compression_default: CompressionType,
    name: str,
) -> Optional[CompressionType]:
    """Validate entry flags and resolve the block's compression codec (or None if uncompressed)."""
    if entry_flags & ~KNOWN_BLOCK_FLAGS:
        raise ValueError(
            f"Unknown block flag bits 0x{entry_flags:04x} for block {name!r}"
        )
    has_zstd = bool(entry_flags & BLOCK_FLAG_ZSTD)
    has_lz4 = bool(entry_flags & BLOCK_FLAG_LZ4)
    if has_zstd and has_lz4:
        raise ValueError(
            f"Conflicting compression flags (ZSTD and LZ4 both set) for block {name!r}"
        )
    if not (entry_flags & BLOCK_FLAG_COMPRESSED):
        if has_zstd or has_lz4:
            raise ValueError(
                f"Block {name!r} sets codec flag (0x{entry_flags:04x}) without BLOCK_FLAG_COMPRESSED"
            )
        return None
    if has_lz4:
        return CompressionType.LZ4
    if has_zstd:
        return CompressionType.ZSTD
    if compression_default == CompressionType.NONE:
        raise ValueError(
            f"Block {name!r} marked compressed without codec flag and header compression_default is NONE"
        )
    return compression_default


def _parse_and_validate_entries(
    index_data: bytes,
    string_table: bytes,
    hdr: Dict[str, Any],
    file_size: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Parse all index entries and validate names, duplicates, bounds, and flags."""
    entry_count = hdr["entry_count"]
    expected_index_bytes = entry_count * INDEX_ENTRY_SIZE
    if len(index_data) != expected_index_bytes:
        raise ValueError(
            f"Index data truncated: got {len(index_data)} bytes, expected {expected_index_bytes}"
        )

    data_section_offset = hdr["data_section_offset"]
    compression_default = hdr["compression_default"]
    st_len = len(string_table)
    seen_names: Set[str] = set()
    named_entries: List[Tuple[str, Dict[str, Any]]] = []
    non_empty_spans: List[Tuple[int, int, str]] = []

    for i in range(entry_count):
        off = i * INDEX_ENTRY_SIZE
        entry = _parse_index_entry(index_data[off : off + INDEX_ENTRY_SIZE])

        name_offset = entry["name_offset"]
        name_len = entry["name_len"]
        if name_offset > st_len or name_len > st_len - name_offset:
            raise ValueError(
                f"Entry {i} name span [{name_offset}, {name_offset + name_len}) "
                f"exceeds string table length ({st_len})"
            )
        try:
            name = string_table[name_offset : name_offset + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Entry {i} name is not valid UTF-8: {exc}") from exc

        if name in seen_names:
            raise ValueError(f"Duplicate block name in index: {name!r}")
        seen_names.add(name)

        block_offset = int(entry["data_offset"])
        disk_size = int(entry["disk_size"])
        orig_size = int(entry["orig_size"])

        if block_offset < data_section_offset:
            raise ValueError(
                f"Block {name!r} data_offset ({block_offset}) < data_section_offset ({data_section_offset})"
            )
        if block_offset > file_size or disk_size > file_size - block_offset:
            raise ValueError(
                f"Block {name!r} extent [{block_offset}, {block_offset + disk_size}) "
                f"exceeds file size ({file_size})"
            )

        comp_type = _resolve_block_compression(
            entry["flags"], compression_default, name
        )
        if entry["content_type"] == CONTENT_TYPE_VIDEO and comp_type is not None:
            raise ValueError(
                f"Video block {name!r} must be stored uncompressed (Spec §1.1)"
            )
        if comp_type is not None:
            if orig_size > MAX_DECOMPRESS_SIZE:
                raise ValueError(
                    f"Block {name!r} orig_size ({orig_size}) exceeds MAX_DECOMPRESS_SIZE ({MAX_DECOMPRESS_SIZE})"
                )
        elif disk_size != orig_size:
            raise ValueError(
                f"Uncompressed block {name!r} has disk_size ({disk_size}) != orig_size ({orig_size})"
            )

        if disk_size > 0:
            non_empty_spans.append((block_offset, block_offset + disk_size, name))

        named_entries.append((name, entry))

    if len(non_empty_spans) > 1:
        non_empty_spans.sort(key=lambda s: (s[0], s[1]))
        for k in range(1, len(non_empty_spans)):
            prev_start, prev_end, prev_name = non_empty_spans[k - 1]
            cur_start, cur_end, cur_name = non_empty_spans[k]
            if cur_start < prev_end:
                raise ValueError(
                    f"Overlapping block spans: {prev_name!r} [{prev_start}, {prev_end}) "
                    f"overlaps {cur_name!r} [{cur_start}, {cur_end})"
                )

    return named_entries


def _decode_block_payload(
    block_data: bytes,
    entry: Dict[str, Any],
    name: str,
    compression_default: CompressionType,
    header_flags: int = 0,
) -> bytes:
    """Decompress (if flagged) and CRC32C-verify a single block payload."""
    orig_size = int(entry["orig_size"])
    comp_type = _resolve_block_compression(entry["flags"], compression_default, name)
    if comp_type is not None:
        if orig_size > MAX_DECOMPRESS_SIZE:
            raise ValueError(
                f"Block {name!r} orig_size ({orig_size}) exceeds MAX_DECOMPRESS_SIZE ({MAX_DECOMPRESS_SIZE})"
            )
        block_data = Compressor(comp_type).decompress(block_data, orig_size)
    elif len(block_data) != orig_size:
        raise ValueError(
            f"Uncompressed block {name!r} has size ({len(block_data)}) != orig_size ({orig_size})"
        )

    checksum = entry["checksum"]
    if (header_flags & SHARD_FLAG_HAS_CHECKSUMS) or checksum != 0:
        actual = compute_crc32(block_data)
        if actual != checksum:
            raise ValueError(
                f"Checksum mismatch for {name}: "
                f"expected {checksum:08x}, got {actual:08x}"
            )
    return block_data


def _read_blocks_with_flags(
    data: bytes,
    channels: Optional[List[str]] = None,
    lanes: Optional[List[str]] = None,
    block_names: Optional[Set[str]] = None,
) -> Tuple[Dict[str, bytes], Set[str]]:
    """Read blocks of W-SHARD binary data, returning ``(blocks, compressed_names)``."""
    lane_filter = _validate_lanes(lanes)
    channel_filter = set(channels) if channels is not None else None
    file_size = len(data)

    hdr = _parse_and_validate_header(data[:HEADER_SIZE], file_size)
    index_end = HEADER_SIZE + hdr["entry_count"] * INDEX_ENTRY_SIZE
    index_data = data[HEADER_SIZE:index_end]
    st_off = hdr["string_table_offset"]
    ds_off = hdr["data_section_offset"]
    string_table = data[st_off:ds_off]

    named_entries = _parse_and_validate_entries(index_data, string_table, hdr, file_size)
    compression_default = hdr["compression_default"]
    header_flags = hdr["flags"]

    blocks: Dict[str, bytes] = {}
    compressed_names: Set[str] = set()
    for name, entry in named_entries:
        if block_names is not None:
            if name not in block_names:
                continue
        elif channel_filter is not None or lane_filter is not None:
            if not _block_filter_keep(name, channel_filter, lane_filter):
                continue

        if _resolve_block_compression(entry["flags"], compression_default, name) is not None:
            compressed_names.add(name)

        block_offset = int(entry["data_offset"])
        disk_size = int(entry["disk_size"])
        raw_block = data[block_offset : block_offset + disk_size]
        blocks[name] = _decode_block_payload(
            raw_block, entry, name, compression_default, header_flags
        )

    return blocks, compressed_names


def _read_blocks(
    data: bytes,
    channels: Optional[List[str]] = None,
    lanes: Optional[List[str]] = None,
    block_names: Optional[Set[str]] = None,
) -> Dict[str, bytes]:
    """Read blocks of W-SHARD binary data, uncompressed and CRC-verified.

    When ``channels`` and/or ``lanes`` is provided, only blocks passing both
    filters (plus ``meta/*``) are decoded. When ``block_names`` is provided,
    only those exact block names are decoded.
    """
    blocks, _ = _read_blocks_with_flags(
        data, channels=channels, lanes=lanes, block_names=block_names
    )
    return blocks


def _decode_wshard(
    data: bytes,
    channels: Optional[List[str]] = None,
    lanes: Optional[List[str]] = None,
) -> Episode:
    """Decode W-SHARD binary data to Episode."""
    blocks, compressed_names = _read_blocks_with_flags(
        data, channels=channels, lanes=lanes
    )
    return _episode_from_blocks(blocks, compressed_blocks=compressed_names)


# glyph SPEC-CANON.md §4 makes an integer past this an error rather than a
# silent float64 collapse, but the from_json_loose path reaches canon_json as a
# float and never raises: 2**53 and 2**53+1 both render 9.007199254740992e+15
# and so share a fingerprint. Provenance is the first block to carry integers
# that could plausibly get there, so it checks its own before encoding.
_MAX_SAFE_INT = 2**53 - 1


def _check_safe_int(field: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"provenance {field} must be an int, got {type(value).__name__}"
        )
    if abs(value) > _MAX_SAFE_INT:
        raise ValueError(
            f"provenance {field}={value} exceeds +/-2^53; canonical JSON would "
            "render it as a float and lose the exact value"
        )
    return value


def _provenance_block(prov: Provenance) -> bytes:
    doc = {
        "v": 1,
        "run_id": prov.run_id,
        "epoch": _check_safe_int("epoch", prov.epoch),
        "first_seq": _check_safe_int("first_seq", prov.first_seq),
        "last_seq": _check_safe_int("last_seq", prov.last_seq),
        "start_state": prov.start_state,
        "end_state": prov.end_state,
        "prev_identity": prov.prev_identity,
        "source": dict(prov.source),
    }
    return canon_json(from_json_loose(doc)).encode("utf-8")


def _meta_block(doc: Dict[str, Any]) -> bytes:
    """Serialize a metadata block for the leaf map, canonically.

    Every block ``meta/identity`` commits to has to be byte-identical across
    writers and languages, or two implementations compute two identities for
    one episode and the identity stops meaning "this content". ``json.dumps``
    is not that: it keeps insertion order and emits ``", "`` where Go's
    ``json.Marshal`` sorts keys and emits ``","``. Same document, different
    hash. This is the same path ``meta/provenance`` has always used.
    """
    return canon_json(from_json_loose(doc)).encode("utf-8")


def _timebase_meta(tb: TimebaseSpec) -> Dict[str, Any]:
    """The ``timebase`` sub-object of ``meta/episode``, as Go writes it.

    Carries ``tick_hz`` as well as ``dt_ns``: both writers have to emit the same
    keys or the block hashes differently, and ``tick_hz`` is the lossless one of
    the pair -- 30 Hz round-trips through ``dt_ns`` as 30.0000003. Mirrors
    ``episodeTimebaseMeta`` in go/shard/wshard.go, omitting ``tick_hz`` and
    ``dt_ns`` when not ``ticks`` or ``tick_hz <= 0``.
    """
    meta: Dict[str, Any] = {"type": tb.type.value}
    if tb.type == TimebaseType.TICKS and tb.tick_hz > 0:
        meta["tick_hz"] = tb.tick_hz
        meta["dt_ns"] = round(1e9 / tb.tick_hz)
    if tb.epoch_ns_str:
        if not isinstance(tb.epoch_ns_str, str) or not _EPOCH_NS_STR_RE.match(
            tb.epoch_ns_str
        ):
            raise ValueError(
                f"timebase.epoch_ns_str must be a base-10 integer string, "
                f"got {tb.epoch_ns_str!r}"
            )
        meta["epoch_ns_str"] = tb.epoch_ns_str
    return meta


def _uses_v02_features(ep: Episode) -> bool:
    """Return True iff the episode uses any Robotics v0.2 feature (§0.1)."""
    if ep.overlay is not None:
        return True
    if ep.events:
        return True
    if ep.timebase.epoch_ns_str:
        return True
    for _, ch in ep._iter_all_channels():
        if ch is not None and (ch.is_video or ch.timestamps_ns is not None):
            return True
    return False


def _encode_int64_le(arr: np.ndarray) -> bytes:
    """Encode a 1-D int64 numpy array to contiguous little-endian bytes."""
    a = np.ascontiguousarray(arr)
    if a.ndim != 1 or a.dtype != np.dtype(np.int64):
        raise ValueError(
            f"Timestamp block must be 1-D int64, got shape={a.shape}, dtype={a.dtype}"
        )
    if a.dtype.byteorder == ">":
        a = a.astype("<i8")
    return a.tobytes()


def _parse_int64_le(data: bytes, name: str) -> np.ndarray:
    """Decode a contiguous little-endian int64 timestamp block."""
    if len(data) % 8 != 0:
        raise ValueError(
            f"Timestamp block {name!r} byte length {len(data)} is not a multiple of 8"
        )
    arr = np.frombuffer(data, dtype="<i8").astype(np.int64, copy=True)
    if len(arr) > 1 and bool(np.any(arr[1:] < arr[:-1])):
        raise ValueError(
            f"Timestamp block {name!r} is not monotonic non-decreasing"
        )
    return arr


def _parse_video_meta(vdoc: Any) -> VideoMeta:
    """Parse and strictly validate a ``video`` sub-object from ``meta/channels``."""
    if not isinstance(vdoc, dict):
        raise ValueError(
            f"meta/channels video field must be an object, got {type(vdoc).__name__}"
        )
    required = ("codec", "pix_fmt", "width", "height", "gop_size", "fps")
    for k in required:
        if k not in vdoc:
            raise ValueError(f"meta/channels video object missing required key {k!r}")
    cfg = vdoc.get("codec_config_b64")
    if cfg == "":
        cfg = None
    return VideoMeta(
        codec=vdoc["codec"],
        pix_fmt=vdoc["pix_fmt"],
        width=vdoc["width"],
        height=vdoc["height"],
        gop_size=vdoc["gop_size"],
        fps=float(vdoc["fps"]),
        codec_config_b64=cfg,
    )


def _event_block(track_name: str, track: EventTrack) -> bytes:
    """Serialize an ``event/<name>`` track to canonical JSON (``wshard.event.v1``)."""
    _validate_event_track_name(track_name)
    sorted_segs = sorted(
        track.segments, key=lambda s: (s.start_ns, s.end_ns, s.label)
    )
    seg_docs = []
    for idx, seg in enumerate(sorted_segs):
        s_ns = _check_safe_int(f"event/{track_name}[{idx}].start_ns", seg.start_ns)
        e_ns = _check_safe_int(f"event/{track_name}[{idx}].end_ns", seg.end_ns)
        if s_ns > e_ns:
            raise ValueError(
                f"event/{track_name}[{idx}] start_ns ({s_ns}) > end_ns ({e_ns})"
            )
        if not isinstance(seg.label, str):
            raise ValueError(f"event/{track_name}[{idx}].label must be a string")
        if not isinstance(seg.meta, dict):
            raise ValueError(f"event/{track_name}[{idx}].meta must be a dict")
        seg_docs.append(
            {
                "start_ns": s_ns,
                "end_ns": e_ns,
                "label": seg.label,
                "meta": dict(seg.meta) if seg.meta else {},
            }
        )
    return _meta_block({"schema": EVENT_SCHEMA, "segments": seg_docs})


def _event_from_block(track_name: str, data: bytes) -> EventTrack:
    """Decode and strictly validate an ``event/<name>`` JSON block."""
    _validate_event_track_name(track_name)
    doc = json.loads(data.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(
            f"event/{track_name} must be a JSON object, got {type(doc).__name__}"
        )
    schema = doc.get("schema")
    if schema != EVENT_SCHEMA:
        raise ValueError(
            f"event/{track_name} invalid schema: {schema!r} (expected {EVENT_SCHEMA!r})"
        )
    raw_segs = doc.get("segments")
    if not isinstance(raw_segs, list):
        raise ValueError(f"event/{track_name} 'segments' must be a list")

    segments: List[EventSegment] = []
    for idx, item in enumerate(raw_segs):
        if not isinstance(item, dict):
            raise ValueError(
                f"event/{track_name} segment {idx} must be a JSON object"
            )
        for req_key in ("start_ns", "end_ns", "label", "meta"):
            if req_key not in item:
                raise ValueError(
                    f"event/{track_name} segment {idx} missing required key {req_key!r}"
                )
        s_ns = _check_safe_int(
            f"event/{track_name}[{idx}].start_ns", item["start_ns"]
        )
        e_ns = _check_safe_int(f"event/{track_name}[{idx}].end_ns", item["end_ns"])
        if s_ns > e_ns:
            raise ValueError(
                f"event/{track_name}[{idx}] start_ns ({s_ns}) > end_ns ({e_ns})"
            )
        label = item["label"]
        if not isinstance(label, str):
            raise ValueError(
                f"event/{track_name}[{idx}].label must be a string, got {type(label).__name__}"
            )
        meta = item["meta"]
        if not isinstance(meta, dict):
            raise ValueError(
                f"event/{track_name}[{idx}].meta must be an object, got {type(meta).__name__}"
            )
        segments.append(
            EventSegment(start_ns=s_ns, end_ns=e_ns, label=label, meta=dict(meta))
        )

    return EventTrack(name=track_name, segments=segments)


def _overlay_block(ov: OverlayMeta) -> bytes:
    """Serialize ``meta/overlay`` to canonical JSON (``wshard.overlay.v1``)."""
    _validate_overlay_meta(ov)
    doc = {
        "schema": OVERLAY_SCHEMA,
        "parent_identity": ov.parent_identity,
        "parent_episode_id": ov.parent_episode_id,
        "overlay_kind": ov.overlay_kind,
        "allow_override": ov.allow_override,
    }
    return _meta_block(doc)


def _overlay_from_block(data: bytes) -> OverlayMeta:
    """Decode and strictly validate ``meta/overlay`` (fail-closed with OverlayLinkError)."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise OverlayLinkError(f"Invalid meta/overlay JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise OverlayLinkError(
            f"meta/overlay must be a JSON object, got {type(doc).__name__}"
        )
    schema = doc.get("schema")
    if schema != OVERLAY_SCHEMA:
        raise OverlayLinkError(
            f"Unsupported meta/overlay schema: {schema!r} (expected {OVERLAY_SCHEMA!r})"
        )
    for key in ("parent_identity", "parent_episode_id", "overlay_kind", "allow_override"):
        if key not in doc:
            raise OverlayLinkError(f"meta/overlay missing required key {key!r}")
    ov = OverlayMeta(
        parent_identity=doc["parent_identity"],
        parent_episode_id=doc["parent_episode_id"],
        overlay_kind=doc["overlay_kind"],
        allow_override=doc["allow_override"],
    )
    _validate_overlay_meta(ov)
    return ov


def _check_str(field: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"provenance {field} must be a string, got {type(value).__name__}"
        )
    return value


def _provenance_from_block(data: bytes) -> Provenance:
    """Decode meta/provenance, rejecting anything the encoder would not emit.

    A file is a trust boundary: Go's json.Unmarshal refuses a wrong-typed field
    by construction, so Python checks rather than handing a caller a Provenance
    whose first_seq is a string.
    """
    doc = json.loads(data.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"meta/provenance must be an object, got {type(doc).__name__}")
    v = doc.get("v")
    if v != 1:
        raise ValueError(f"unsupported meta/provenance version: {v!r}")

    source = doc.get("source", {})
    if source is None:
        source = {}
    if not isinstance(source, dict):
        raise ValueError(
            f"provenance source must be an object, got {type(source).__name__}"
        )
    for k, val in source.items():
        _check_str(f"source[{k!r}]", val)

    return Provenance(
        run_id=_check_str("run_id", doc.get("run_id", "")),
        epoch=_check_safe_int("epoch", doc.get("epoch", 0)),
        first_seq=_check_safe_int("first_seq", doc.get("first_seq", 0)),
        last_seq=_check_safe_int("last_seq", doc.get("last_seq", 0)),
        start_state=_check_str("start_state", doc.get("start_state", "")),
        end_state=_check_str("end_state", doc.get("end_state", "")),
        prev_identity=_check_str("prev_identity", doc.get("prev_identity", "")),
        source=dict(source),
    )


def _identity_leaves(blocks: Dict[str, bytes]) -> Dict[str, str]:
    return {
        n: hashlib.sha256(b).hexdigest()
        for n, b in blocks.items()
        if n != IDENTITY_BLOCK
    }


def _identity_block_from_leaves(leaves: Dict[str, str]) -> bytes:
    """Build the identity block from an already-computed leaf map.

    streaming.WShardStreamWriter hashes each block as it writes it and drops the
    bytes, so it never has the ``blocks`` dict _identity_block wants.
    """
    doc = {"v": 1, "leaf": "sha256", "entries": dict(leaves)}
    return canon_json(from_json_loose(doc)).encode("utf-8")


def _identity_block(blocks: Dict[str, bytes]) -> bytes:
    return _identity_block_from_leaves(_identity_leaves(blocks))


def _read_all(path_or_file: Union[str, Path, BinaryIO]) -> bytes:
    if isinstance(path_or_file, (str, Path)):
        return Path(path_or_file).read_bytes()
    return path_or_file.read()


def _read_single_block_streaming(
    path: Union[str, Path], target_name: str
) -> Optional[bytes]:
    """Seek directly to a single block via the Shard v2 index without reading the file."""
    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        header = fh.read(HEADER_SIZE)
        hdr = _parse_and_validate_header(header, file_size)

        index_size = hdr["entry_count"] * INDEX_ENTRY_SIZE
        index_data = fh.read(index_size)

        st_off = hdr["string_table_offset"]
        st_size = hdr["data_section_offset"] - st_off
        fh.seek(st_off)
        string_table = fh.read(st_size)
        if len(string_table) != st_size:
            raise ValueError("String table truncated")

        named_entries = _parse_and_validate_entries(
            index_data, string_table, hdr, file_size
        )

        for name, entry in named_entries:
            if name == target_name:
                block_offset = int(entry["data_offset"])
                disk_size = int(entry["disk_size"])
                fh.seek(block_offset)
                raw_block = fh.read(disk_size)
                if len(raw_block) != disk_size:
                    raise ValueError(
                        f"Block {name!r} truncated: expected {disk_size} bytes, got {len(raw_block)}"
                    )
                return _decode_block_payload(
                    raw_block, entry, name, hdr["compression_default"], hdr["flags"]
                )
    return None


def _read_single_block(
    path_or_file: Union[str, Path, BinaryIO], target_name: str
) -> Optional[bytes]:
    """Read a single named block, seeking directly on filesystem paths."""
    if isinstance(path_or_file, (str, Path)):
        return _read_single_block_streaming(path_or_file, target_name)
    blocks = _read_blocks(_read_all(path_or_file), block_names={target_name})
    return blocks.get(target_name)


def episode_identity(path_or_file: Union[str, Path, BinaryIO]) -> str:
    """64-hex identity of a W-SHARD file: sha256 of its ``meta/identity`` block.

    Compression, alignment and index layout do not change it; any block's
    content does. Seeks directly to ``meta/identity`` on filesystem paths.
    Trusts the block as written — use verify_identity to re-hash.
    """
    ident = _read_single_block(path_or_file, IDENTITY_BLOCK)
    if ident is None:
        raise ValueError("no meta/identity block (written before identity existed?)")
    return hashlib.sha256(ident).hexdigest()


def episode_provenance(
    path_or_file: Union[str, Path, BinaryIO],
) -> Optional[Provenance]:
    """Read just the ``meta/provenance`` block, or None if the file has none.

    Seeks directly to ``meta/provenance`` on filesystem paths without reading
    the rest of the file, so walking a ``prev_identity`` chain over multi-GB
    episodes is O(header + index + provenance block).
    """
    raw = _read_single_block(path_or_file, PROVENANCE_BLOCK)
    if raw is None:
        return None
    return _provenance_from_block(raw)


def _verify_identity_from_leaves(
    ident: Optional[bytes],
    got_leaves: Dict[str, str],
    expected: Optional[str] = None,
) -> str:
    """Verify ``meta/identity`` bytes against pre-computed block SHA-256 leaves."""
    if expected is not None:
        expected = expected.strip().lower()
        if len(expected) != 64 or not all(c in "0123456789abcdef" for c in expected):
            raise ValueError(f"expected must be 64 hex characters, got {expected!r}")
    if ident is None:
        raise ValueError("no meta/identity block (written before identity existed?)")
    if not is_canonical(ident):
        raise ValueError("meta/identity is not canonical JSON")
    parsed = json.loads(ident)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("entries"), dict):
        raise ValueError("meta/identity has invalid structure")
    want = parsed["entries"]
    for name in sorted(set(want) | set(got_leaves)):
        if want.get(name) != got_leaves.get(name):
            raise ValueError(
                f"identity mismatch at {name}: committed {want.get(name)}, file has {got_leaves.get(name)}"
            )
    identity = hashlib.sha256(ident).hexdigest()
    if expected is not None and identity != expected:
        raise ValueError(
            f"identity is {identity}, expected {expected}: the file is "
            f"internally consistent but is not the one that identity names"
        )
    return identity


def _verify_identity_from_blocks(
    blocks: Dict[str, bytes],
    expected: Optional[str] = None,
) -> str:
    """Verify ``meta/identity`` against an already-decoded ``blocks`` dict."""
    return _verify_identity_from_leaves(
        blocks.get(IDENTITY_BLOCK),
        _identity_leaves(blocks),
        expected=expected,
    )


def verify_identity(
    path_or_file: Union[str, Path, BinaryIO],
    expected: Optional[str] = None,
) -> str:
    """Re-hash every block and check it against ``meta/identity``; return the identity.

    CRC32C only proves a block matches its own index entry, which whoever edits
    the file can rewrite. This proves every block matches what the identity
    committed to. Raises ValueError naming the first block that differs.

    Two different questions, and which one you asked depends on ``expected``:

    - Omitted, this proves the file is *internally consistent* — not bit-rotted,
      truncated or partially written, across recompression, which CRC32C cannot
      do. It proves nothing about origin: whoever rewrote a block also rewrote
      ``meta/identity``, and the file re-verifies happily.
    - Given the 64-hex you obtained *out of band* — a signature, a manifest, a
      git commit, the ``prev_identity`` of the next chunk — this additionally
      proves the file is the one that identity names. That is the check that
      detects an edit, and it is the reason to prefer this over CRC32C.

    Raises ValueError on a mismatch against ``expected``.
    """
    if expected is not None:
        expected = expected.strip().lower()
        if len(expected) != 64 or not all(c in "0123456789abcdef" for c in expected):
            raise ValueError(f"expected must be 64 hex characters, got {expected!r}")
    blocks = _read_blocks(_read_all(path_or_file))
    return _verify_identity_from_blocks(blocks, expected=expected)


def _episode_from_blocks(
    blocks: Dict[str, bytes],
    *,
    compressed_blocks: Optional[Set[str]] = None,
) -> Episode:
    """Build an Episode from a fully-decoded ``blocks`` dict.

    Shared by the in-memory and streaming decoders. Assumes blocks have already
    been decompressed and CRC-verified.
    """
    meta_wshard: Dict[str, Any] = {}
    meta_episode: Dict[str, Any] = {}
    meta_channels: Dict[str, Any] = {}

    if "meta/wshard" in blocks:
        meta_wshard = json.loads(blocks["meta/wshard"].decode("utf-8"))
        if not isinstance(meta_wshard, dict):
            raise ValueError("meta/wshard must be a JSON object")
        ws_ver = meta_wshard.get("version", WSHARD_VERSION)
        if ws_ver not in SUPPORTED_WSHARD_VERSIONS:
            raise ValueError(
                f"Unsupported meta/wshard version: {ws_ver!r} "
                f"(supported: {sorted(SUPPORTED_WSHARD_VERSIONS)})"
            )
    if "meta/episode" in blocks:
        meta_episode = json.loads(blocks["meta/episode"].decode("utf-8"))
        if not isinstance(meta_episode, dict):
            raise ValueError("meta/episode must be a JSON object")
    if "meta/channels" in blocks:
        meta_channels = json.loads(blocks["meta/channels"].decode("utf-8"))
        if not isinstance(meta_channels, dict):
            raise ValueError("meta/channels must be a JSON object")

    ep_id = meta_episode.get("episode_id", "unknown")
    length_t = meta_episode.get("length_T", 0)

    ep = Episode(id=ep_id, length=length_t)
    ep.source_format = Format.WSHARD
    ep.env_id = meta_episode.get("env_id", "")

    if "chunk_index" in meta_episode:
        ep.chunk_index = meta_episode["chunk_index"]
        ep.total_chunks = meta_episode.get("total_chunks")
    if "timestep_range" in meta_episode:
        ep.timestep_range = meta_episode["timestep_range"]

    timebase_meta = meta_episode.get("timebase", {})
    tb_type = timebase_meta.get("type", "ticks")
    if tb_type == "ticks":
        ep.timebase.type = TimebaseType.TICKS
        # tick_hz first, dt_ns only as the fallback -- matching Go's
        # wshardTimebaseJ.toPublic. Deriving from dt_ns when tick_hz is right
        # there loses precision (30 Hz -> 33333333 ns -> 30.0000003), and since
        # the writer puts tick_hz back into the seal, that made load -> save
        # change a file's identity.
        tick_hz = timebase_meta.get("tick_hz", 0)
        dt_ns = timebase_meta.get("dt_ns", 33333333)
        if tick_hz > 0:
            ep.timebase.tick_hz = tick_hz
        else:
            ep.timebase.tick_hz = 1e9 / dt_ns if dt_ns > 0 else 30.0
    elif tb_type == "timestamps_ns":
        ep.timebase.type = TimebaseType.TIMESTAMPS_NS
    if "epoch_ns_str" in timebase_meta:
        epoch_str = timebase_meta["epoch_ns_str"]
        if not isinstance(epoch_str, str) or not _EPOCH_NS_STR_RE.match(epoch_str):
            raise ValueError(
                f"Invalid meta/episode timebase.epoch_ns_str: {epoch_str!r}"
            )
        ep.timebase.epoch_ns_str = epoch_str
        ep.timebase.epoch_ns = int(epoch_str)

    if "time/timestamps_ns" in blocks:
        ep.timestamps_ns = _parse_int64_le(
            blocks["time/timestamps_ns"], "time/timestamps_ns"
        )

    def _attach_channel_time(ch: Channel, block_name: str, ch_def: Optional[Dict[str, Any]] = None) -> None:
        tb_name = (
            ch_def.get("time_block")
            if ch_def is not None and ch_def.get("time_block")
            else f"time/{block_name}"
        )
        if tb_name in blocks:
            ts_arr = _parse_int64_le(blocks[tb_name], tb_name)
            if len(ts_arr) != ch.length:
                raise ValueError(
                    f"Per-channel timestamp block {tb_name!r} length {len(ts_arr)} != "
                    f"channel length {ch.length}"
                )
            if ch.is_video and ch.video_index is not None:
                pts = np.array(
                    [e.pts_ns for e in ch.video_index.entries], dtype=np.int64
                )
                if not np.array_equal(ts_arr, pts):
                    raise ValueError(
                        f"Video channel '{ch.name}' {tb_name!r} does not match WVID pts_ns"
                    )
            ch.timestamps_ns = ts_arr

    def _apply_channel_meta(ch: Channel, ch_def: Optional[Dict[str, Any]]) -> None:
        if not ch_def:
            return
        modality_str = ch_def.get("modality")
        if modality_str:
            try:
                ch.modality = Modality(modality_str)
            except ValueError:
                pass
        if "sampling_rate_hz" in ch_def:
            ch.sampling_rate_hz = ch_def["sampling_rate_hz"]
        if "content_type" in ch_def:
            ch.content_type = ch_def["content_type"]

    channels_list = meta_channels.get("channels", [])
    meta_parsed_actions = set()
    for ch_def in channels_list:
        ch_id = ch_def.get("id", "")
        signal_block = ch_def.get("signal_block", f"signal/{ch_id}")

        if signal_block in blocks:
            if "video" in ch_def:
                if compressed_blocks is not None and signal_block in compressed_blocks:
                    raise ValueError(
                        f"Video block {signal_block!r} must be stored uncompressed (Spec §1.1)"
                    )
                vmeta = _parse_video_meta(ch_def["video"])
                idx_block = ch_def.get("index_block", f"index/{ch_id}")
                if idx_block not in blocks:
                    raise ValueError(
                        f"Video channel '{ch_id}' missing required index block {idx_block!r}"
                    )
                raw_bitstream = np.frombuffer(
                    blocks[signal_block], dtype=np.uint8
                ).copy()
                vidx = VideoIndex.from_bytes(
                    blocks[idx_block], bitstream_len=len(raw_bitstream)
                )
                ch = Channel(
                    name=ch_id,
                    dtype=DType.UINT8,
                    shape=[vmeta.height, vmeta.width, 3],
                    data=raw_bitstream,
                    modality=Modality.VIDEO,
                    sampling_rate_hz=ch_def.get("sampling_rate_hz"),
                    content_type=ch_def.get("content_type")
                    or VIDEO_CODEC_CONTENT_TYPE[vmeta.codec],
                    video=vmeta,
                    video_index=vidx,
                )
                _attach_channel_time(ch, signal_block, ch_def)
                ep.observations[ch_id] = ch
                continue

            ch = _parse_tensor_block(blocks[signal_block], ch_def)
            if ch:
                _apply_channel_meta(ch, ch_def)
                if signal_block.startswith(("omen/", "uncert/")):
                    continue  # routed below, into ep.omens / ep.uncerts
                _attach_channel_time(ch, signal_block, ch_def)
                if signal_block.startswith("action/"):
                    ep.actions[ch_id] = ch
                    meta_parsed_actions.add(signal_block)
                else:
                    ep.observations[ch_id] = ch

    for name, block_data in blocks.items():
        if name.startswith("action/") and name not in meta_parsed_actions:
            action_name = name[7:]
            action_spaces = meta_episode.get("action_spaces", [])
            action_def = next((a for a in action_spaces if a.get("name") == name), None)
            if action_def:
                ch = _parse_tensor_block(
                    block_data,
                    {
                        "id": action_name,
                        "dtype": action_def.get("dtype", "f32"),
                        "shape": action_def.get("shape", []),
                    },
                )
            else:
                ch = _parse_simple_tensor(block_data, action_name)
            if ch:
                _attach_channel_time(ch, name)
                ep.actions[action_name] = ch

    if "reward" in blocks:
        ep.rewards = _parse_simple_tensor(blocks["reward"], "reward")
        _attach_channel_time(ep.rewards, "reward")

    if "done" in blocks:
        ep.terminations = _parse_simple_tensor(blocks["done"], "done", DType.UINT8)
        ep.terminations.data = ep.terminations.data.astype(np.bool_)
        ep.terminations.dtype = DType.BOOL
        _attach_channel_time(ep.terminations, "done")

    if "truncation" in blocks:
        ep.truncations = _parse_simple_tensor(
            blocks["truncation"], "truncation", DType.UINT8
        )
        ep.truncations.data = ep.truncations.data.astype(np.bool_)
        ep.truncations.dtype = DType.BOOL
        _attach_channel_time(ep.truncations, "truncation")

    # Omen blocks: omen/{channel_id}/{model_id}. Seed chan_defs from legacy
    # meta/wshard omen_channels / uncert_channels (e.g. Phase-3 pusht-derived)
    # before overlaying meta/channels, mirroring go/shard/wshard.go; a file
    # whose writer declared neither falls back to raw uint8 bytes.
    chan_defs: Dict[str, Dict[str, Any]] = {}
    for legacy_key in ("omen_channels", "uncert_channels"):
        legacy_entries = meta_wshard.get(legacy_key)
        if isinstance(legacy_entries, list):
            for entry in legacy_entries:
                if isinstance(entry, dict) and entry.get("block"):
                    blk = entry["block"]
                    chan_defs[blk] = {
                        "id": blk,
                        "dtype": entry.get("dtype", "f32"),
                        "shape": entry.get("shape") or [],
                        "signal_block": blk,
                    }
    for d in channels_list:
        key = d.get("signal_block", d.get("id"))
        if key:
            chan_defs[key] = d
    for name, block_data in blocks.items():
        if not name.startswith("omen/"):
            continue
        parts = name[5:].rsplit("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            continue
        ch_id, model_id = parts
        omen_def = chan_defs.get(name)
        if omen_def is not None:
            ch = _parse_tensor_block(
                block_data,
                {
                    "id": name,
                    "dtype": omen_def.get("dtype", "f32"),
                    "shape": omen_def.get("shape", []),
                },
            )
            _apply_channel_meta(ch, omen_def)
        else:
            ch = Channel(
                name=name,
                dtype=DType.UINT8,
                shape=[],
                data=np.frombuffer(block_data, dtype=np.uint8),
            )
        _attach_channel_time(ch, name, omen_def)
        ep.omens.setdefault(ch_id, {})[model_id] = ch

    # Uncert blocks: uncert/{channel_id}/{model_id}/{uncert_type}. Same
    # dtype/shape story as omens; rsplit("/", 2) preserves hierarchical channel_id.
    for name, block_data in blocks.items():
        if not name.startswith("uncert/"):
            continue
        parts = name[len("uncert/") :].rsplit("/", 2)
        if len(parts) != 3 or any(not p for p in parts):
            continue
        ch_id, model_id, uncert_type = parts
        d = chan_defs.get(name)
        if d is not None:
            ch = _parse_tensor_block(
                block_data,
                {
                    "id": name,
                    "dtype": d.get("dtype", "f32"),
                    "shape": d.get("shape", []),
                },
            )
            _apply_channel_meta(ch, d)
        else:
            ch = Channel(
                name=name,
                dtype=DType.UINT8,
                shape=[],
                data=np.frombuffer(block_data, dtype=np.uint8),
            )
        _attach_channel_time(ch, name, d)
        ep.uncerts.setdefault(ch_id, {}).setdefault(model_id, {})[uncert_type] = ch

    residual_encoding = meta_wshard.get("residual_encoding", RESIDUAL_ENCODING_RAW)

    for name, block_data in blocks.items():
        if name.startswith("residual/") and name.endswith("/sign2nddiff"):
            channel_id = name[9:-12]
            ep.residuals[channel_id] = Residual(
                channel_id=channel_id,
                type="sign2nddiff",
                data=bytes(block_data),
            )
            ep.metadata.setdefault("_residual_encoding", residual_encoding)

    # Event tracks: event/<name> (v0.2)
    for name, block_data in blocks.items():
        if name.startswith("event/"):
            track_name = name[6:]
            ep.events[track_name] = _event_from_block(track_name, block_data)

    if OVERLAY_BLOCK in blocks:
        ep.overlay = _overlay_from_block(blocks[OVERLAY_BLOCK])

    if PROVENANCE_BLOCK in blocks:
        ep.provenance = _provenance_from_block(blocks[PROVENANCE_BLOCK])

    return ep


def _decode_wshard_streaming(
    path: str,
    channel_filter: Optional[Set[str]] = None,
    lane_filter: Optional[Set[str]] = None,
) -> Episode:
    """Stream-decode a wshard file, reading only header + index + string table
    + the blocks selected by ``channel_filter`` and ``lane_filter``.

    Evaluates the lane and channel filters BEFORE seeking to ``data_offset``,
    reading payload bytes, or decompressing.
    """
    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        header = fh.read(HEADER_SIZE)
        hdr = _parse_and_validate_header(header, file_size)

        index_size = hdr["entry_count"] * INDEX_ENTRY_SIZE
        index_data = fh.read(index_size)

        st_off = hdr["string_table_offset"]
        st_size = hdr["data_section_offset"] - st_off
        fh.seek(st_off)
        string_table = fh.read(st_size)
        if len(string_table) != st_size:
            raise ValueError("String table truncated")

        named_entries = _parse_and_validate_entries(
            index_data, string_table, hdr, file_size
        )
        compression_default = hdr["compression_default"]
        header_flags = hdr["flags"]

        blocks: Dict[str, bytes] = {}
        compressed_names: Set[str] = set()
        for name, entry in named_entries:
            if not _block_filter_keep(name, channel_filter, lane_filter):
                continue

            if _resolve_block_compression(entry["flags"], compression_default, name) is not None:
                compressed_names.add(name)

            block_offset = int(entry["data_offset"])
            disk_size = int(entry["disk_size"])
            fh.seek(block_offset)
            raw_block = fh.read(disk_size)
            if len(raw_block) != disk_size:
                raise ValueError(
                    f"Block {name!r} truncated: expected {disk_size} bytes, got {len(raw_block)}"
                )
            blocks[name] = _decode_block_payload(
                raw_block, entry, name, compression_default, header_flags
            )

    return _episode_from_blocks(blocks, compressed_blocks=compressed_names)


def _encode_wshard_with_identity(
    ep: Episode,
    compression: CompressionType = CompressionType.NONE,
    compression_level: CompressionLevel = CompressionLevel.DEFAULT,
    content_types: Optional[Dict[str, int]] = None,
) -> Tuple[bytes, str]:
    """Encode Episode to W-SHARD binary format and return ``(bytes, identity_64hex)``."""
    # Build blocks
    blocks: Dict[str, bytes] = {}
    block_content_types: Dict[str, int] = dict(content_types) if content_types else {}

    # Meta/wshard (§0.1: strictly "0.1" when no v0.2 features are present; "0.2" otherwise)
    ws_version = WSHARD_VERSION_V02 if _uses_v02_features(ep) else WSHARD_VERSION
    meta_wshard = {
        "format": "W-SHARD",
        "version": ws_version,
        "endianness": "little",
        "residual_edges": "pad",
    }
    blocks["meta/wshard"] = _meta_block(meta_wshard)

    # Meta/episode
    meta_episode: Dict[str, Any] = {
        "episode_id": ep.id,
        "env_id": ep.env_id,
        "length_T": ep.length,
        "timebase": _timebase_meta(ep.timebase),
    }
    # Gap 1: Chunked episode fields (optional, backward compat)
    if ep.chunk_index is not None:
        meta_episode["chunk_index"] = ep.chunk_index
        if ep.total_chunks is not None:
            meta_episode["total_chunks"] = ep.total_chunks
    if ep.timestep_range is not None:
        meta_episode["timestep_range"] = ep.timestep_range
    blocks["meta/episode"] = _meta_block(meta_episode)

    # Meta/channels. Sorted by block name, and the sole home for every channel's
    # dtype/shape -- including omen/ and uncert/, whose blocks are bare tensor
    # bytes on disk. Optional v0.2 keys (video, index_block, time_block, length)
    # are omitted on v0.1 channels to guarantee bit-exact v0.1 identity parity.
    def _ch_def(ch_id: str, block: str, ch: Channel) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": ch_id,
            "dtype": ch.dtype.value,
            "shape": ch.shape,
            "signal_block": block,
        }
        if ch.is_video:
            assert ch.video is not None and ch.video_index is not None
            n_entries = len(ch.video_index.entries)
            if ch.aligned_frame_indices is not None and ch.timestamps_ns is None:
                if n_entries != ep.length or not np.array_equal(
                    ch.aligned_frame_indices, np.arange(n_entries, dtype=np.int64)
                ):
                    raise ValueError(
                        f"Cannot save lazily-aligned video channel '{ch_id}' "
                        f"(aligned length {len(ch.aligned_frame_indices)}, native video frames "
                        f"{n_entries}, episode length {ep.length}) without native timestamps_ns: "
                        f"lazily-aligned video channels must either keep their native timestamps_ns "
                        f"or be decoded before saving"
                    )
            d["modality"] = Modality.VIDEO.value
            d["content_type"] = ch.content_type or VIDEO_CODEC_CONTENT_TYPE[ch.video.codec]
            d["index_block"] = f"index/{ch_id}"
            d["length"] = n_entries
            vdoc: Dict[str, Any] = {
                "codec": ch.video.codec,
                "fps": ch.video.fps,
                "gop_size": ch.video.gop_size,
                "height": ch.video.height,
                "pix_fmt": ch.video.pix_fmt,
                "width": ch.video.width,
            }
            if ch.video.codec_config_b64:
                vdoc["codec_config_b64"] = ch.video.codec_config_b64
            d["video"] = vdoc
        else:
            if ch.modality is not None:
                d["modality"] = ch.modality.value
            if ch.content_type is not None:
                d["content_type"] = ch.content_type

        if ch.sampling_rate_hz is not None:
            d["sampling_rate_hz"] = ch.sampling_rate_hz

        if ch.timestamps_ns is not None:
            d["time_block"] = f"time/{block}"
            d["length"] = (
                len(ch.video_index.entries)
                if ch.is_video and ch.video_index is not None
                else ch.length
            )
        elif not ch.is_video and ch.length != ep.length:
            d["length"] = ch.length
        return d

    channels_list = [
        _ch_def(name, f"signal/{name}", ep.observations[name])
        for name in sorted(ep.observations)
    ]
    channels_list += [
        _ch_def(name, f"action/{name}", ep.actions[name]) for name in sorted(ep.actions)
    ]
    omen_blocks = {
        f"omen/{ch_id}/{model_id}": ch
        for ch_id, models in ep.omens.items()
        for model_id, ch in models.items()
    }
    channels_list += [
        _ch_def(block, block, omen_blocks[block]) for block in sorted(omen_blocks)
    ]
    uncert_blocks = {
        f"uncert/{ch_id}/{model_id}/{utype}": ch
        for ch_id, models in ep.uncerts.items()
        for model_id, types in models.items()
        for utype, ch in types.items()
    }
    channels_list += [
        _ch_def(block, block, uncert_blocks[block]) for block in sorted(uncert_blocks)
    ]
    blocks["meta/channels"] = _meta_block({"channels": channels_list})

    # Signal blocks (observations, including opaque video + WVID index)
    for name, ch in ep.observations.items():
        sig_name = f"signal/{name}"
        if ch.is_video:
            assert ch.video_index is not None
            bitstream = np.ascontiguousarray(ch.data, dtype=np.uint8).tobytes()
            ch.video_index.validate(bitstream_len=len(bitstream))
            idx_name = f"index/{name}"
            blocks[sig_name] = bitstream
            blocks[idx_name] = ch.video_index.to_bytes()
            block_content_types[sig_name] = CONTENT_TYPE_VIDEO
            block_content_types[idx_name] = CONTENT_TYPE_BLOB
        else:
            blocks[sig_name] = _encode_tensor(ch)
        if ch.timestamps_ns is not None:
            blocks[f"time/{sig_name}"] = _encode_int64_le(ch.timestamps_ns)

    # Action blocks
    for name, ch in ep.actions.items():
        act_name = f"action/{name}"
        blocks[act_name] = _encode_tensor(ch)
        if ch.timestamps_ns is not None:
            blocks[f"time/{act_name}"] = _encode_int64_le(ch.timestamps_ns)

    # Reward
    if ep.rewards is not None:
        blocks["reward"] = _encode_tensor(ep.rewards)
        if ep.rewards.timestamps_ns is not None:
            blocks["time/reward"] = _encode_int64_le(ep.rewards.timestamps_ns)

    # Done
    if ep.terminations is not None:
        blocks["done"] = _encode_tensor(ep.terminations)
        if ep.terminations.timestamps_ns is not None:
            blocks["time/done"] = _encode_int64_le(ep.terminations.timestamps_ns)

    # Truncation (optional; omitted when None to preserve v0.1 identity parity)
    if ep.truncations is not None:
        blocks["truncation"] = _encode_tensor(ep.truncations)
        if ep.truncations.timestamps_ns is not None:
            blocks["time/truncation"] = _encode_int64_le(ep.truncations.timestamps_ns)

    # Omen blocks (cached model predictions): omen/{channel_id}/{model_id}
    for ch_id, models in ep.omens.items():
        for model_id, ch in models.items():
            blk = f"omen/{ch_id}/{model_id}"
            blocks[blk] = _encode_tensor(ch)
            if ch.timestamps_ns is not None:
                blocks[f"time/{blk}"] = _encode_int64_le(ch.timestamps_ns)

    # Uncert blocks: uncert/{channel_id}/{model_id}/{uncert_type}
    for ch_id, models in ep.uncerts.items():
        for model_id, types in models.items():
            for utype, ch in types.items():
                blk = f"uncert/{ch_id}/{model_id}/{utype}"
                blocks[blk] = _encode_tensor(ch)
                if ch.timestamps_ns is not None:
                    blocks[f"time/{blk}"] = _encode_int64_le(ch.timestamps_ns)

    # Residual blocks: residual/{channel_id}/sign2nddiff
    for ch_id, res in ep.residuals.items():
        if res.type != "sign2nddiff":
            raise ValueError(
                f"residual '{ch_id}' has type '{res.type}'; only 'sign2nddiff' "
                "is supported by the wshard on-disk format"
            )
        blocks[f"residual/{ch_id}/sign2nddiff"] = res.data

    # Event tracks: event/<name> (v0.2 canonical JSON)
    for track_name in sorted(ep.events):
        blk = f"event/{track_name}"
        blocks[blk] = _event_block(track_name, ep.events[track_name])
        block_content_types[blk] = CONTENT_TYPE_JSON

    # Episode-level time/ticks (§2.2 & §3.1: omitted on overlays or when length == 0)
    if ep.overlay is None and ep.length > 0:
        ticks = np.arange(ep.length, dtype="<i4")
        blocks["time/ticks"] = ticks.tobytes()

    # Episode-level time/timestamps_ns (optional)
    if ep.timestamps_ns is not None:
        blocks["time/timestamps_ns"] = _encode_int64_le(ep.timestamps_ns)

    # Overlay metadata (written before meta/identity so the seal commits to it)
    if ep.overlay is not None:
        blocks[OVERLAY_BLOCK] = _overlay_block(ep.overlay)
        block_content_types[OVERLAY_BLOCK] = CONTENT_TYPE_JSON

    if ep.provenance is not None:
        blocks[PROVENANCE_BLOCK] = _provenance_block(ep.provenance)

    # Written last: commits to every other block's uncompressed bytes,
    # including video, index, time/*, event/*, meta/overlay, and meta/provenance.
    ident_bytes = _identity_block(blocks)
    blocks[IDENTITY_BLOCK] = ident_bytes
    identity_hex = hashlib.sha256(ident_bytes).hexdigest()

    # Sort block names for consistent ordering
    sorted_names = sorted(blocks.keys())

    # Build string table (Go format: concatenated strings without length prefix)
    string_table = bytearray()
    string_offsets = {}

    for name in sorted_names:
        string_offsets[name] = len(string_table)
        name_bytes = name.encode("utf-8")
        string_table.extend(name_bytes)

    # Create compressor if needed
    compressor = None
    if compression != CompressionType.NONE:
        compressor = Compressor(compression, compression_level)

    # Compress blocks and track sizes
    compressed_blocks = {}
    block_flags = {}
    orig_sizes = {}

    # Per-block compression type flags (matching Go's EntryFlag bits)
    comp_type_flag = 0
    if compression == CompressionType.ZSTD:
        comp_type_flag = BLOCK_FLAG_ZSTD
    elif compression == CompressionType.LZ4:
        comp_type_flag = BLOCK_FLAG_LZ4

    for name in sorted_names:
        orig_data = blocks[name]
        orig_sizes[name] = len(orig_data)

        # Pillar 1 (§1.1): NEVER compress ContentTypeVideo or index/* blocks
        is_uncompressible = (
            block_content_types.get(name, 0) == CONTENT_TYPE_VIDEO
            or name.startswith("index/")
        )

        if compressor and not is_uncompressible and should_compress(name, orig_data):
            compressed = compressor.compress(orig_data)
            if len(compressed) < len(orig_data):
                compressed_blocks[name] = compressed
                block_flags[name] = BLOCK_FLAG_COMPRESSED | comp_type_flag
            else:
                compressed_blocks[name] = orig_data
                block_flags[name] = 0
        else:
            compressed_blocks[name] = orig_data
            block_flags[name] = 0

    # Calculate offsets
    entry_count = len(sorted_names)
    index_size = entry_count * INDEX_ENTRY_SIZE
    string_table_offset = HEADER_SIZE + index_size

    # Align data section to 32 bytes
    data_section_offset = string_table_offset + len(string_table)
    padding = (
        DEFAULT_ALIGNMENT - (data_section_offset % DEFAULT_ALIGNMENT)
    ) % DEFAULT_ALIGNMENT
    data_section_offset += padding

    # Calculate data offsets (absolute positions)
    current_offset = data_section_offset
    block_offsets = {}

    for name in sorted_names:
        block_offsets[name] = current_offset
        disk_size = len(compressed_blocks[name])
        padded_size = (
            disk_size
            + (DEFAULT_ALIGNMENT - (disk_size % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
        )
        current_offset += padded_size

    total_size = current_offset

    # Content types map (default 0 on v0.1; sets ShardFlagHasContentTypes when non-zero)
    has_content_types = any(
        block_content_types.get(name, 0) != 0 for name in sorted_names
    )
    header_flags = SHARD_FLAG_HAS_CHECKSUMS | (
        SHARD_FLAG_HAS_CONTENT_TYPES if has_content_types else 0
    )

    # Build header
    header = bytearray(HEADER_SIZE)
    header[0:4] = MAGIC
    header[4] = VERSION
    header[5] = ROLE_WSHARD
    struct.pack_into("<H", header, 6, header_flags)  # flags
    header[8] = DEFAULT_ALIGNMENT  # alignment
    header[9] = compression_byte(compression)  # compression
    struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", header, 12, entry_count)
    struct.pack_into("<Q", header, 16, string_table_offset)
    struct.pack_into("<Q", header, 24, data_section_offset)
    struct.pack_into("<Q", header, 32, 0)  # schema_offset
    struct.pack_into("<Q", header, 40, total_size)

    # Build index
    index = bytearray()
    for name in sorted_names:
        disk_data = compressed_blocks[name]
        disk_size = len(disk_data)
        orig_size = orig_sizes[name]
        flags = block_flags[name]
        checksum = compute_crc32(blocks[name])
        ct = int(block_content_types.get(name, 0)) & 0xFFFF

        entry = bytearray(INDEX_ENTRY_SIZE)
        # xxHash64 name hash, matching Go's xxhash.Sum64String()
        h = xxhash.xxh64(name.encode("utf-8")).intdigest()
        struct.pack_into("<Q", entry, 0, h)
        struct.pack_into("<I", entry, 8, string_offsets[name])
        struct.pack_into("<H", entry, 12, len(name.encode("utf-8")))
        struct.pack_into("<H", entry, 14, flags)
        struct.pack_into("<Q", entry, 16, block_offsets[name])  # absolute offset
        struct.pack_into("<Q", entry, 24, disk_size)
        struct.pack_into("<Q", entry, 32, orig_size)
        struct.pack_into("<I", entry, 40, checksum)
        struct.pack_into("<H", entry, 44, ct)
        index.extend(entry)

    # Assemble file
    result = bytearray()
    result.extend(header)
    result.extend(index)
    result.extend(string_table)
    result.extend(b"\x00" * padding)

    # Write data blocks with alignment padding
    for name in sorted_names:
        disk_data = compressed_blocks[name]
        result.extend(disk_data)
        # Pad to alignment
        pad_size = (
            DEFAULT_ALIGNMENT - (len(disk_data) % DEFAULT_ALIGNMENT)
        ) % DEFAULT_ALIGNMENT
        result.extend(b"\x00" * pad_size)

    return bytes(result), identity_hex


def _encode_wshard(
    ep: Episode,
    compression: CompressionType = CompressionType.NONE,
    compression_level: CompressionLevel = CompressionLevel.DEFAULT,
    content_types: Optional[Dict[str, int]] = None,
) -> bytes:
    """Encode Episode to W-SHARD binary format."""
    data, _ = _encode_wshard_with_identity(
        ep,
        compression=compression,
        compression_level=compression_level,
        content_types=content_types,
    )
    return data


def _parse_index_entry(data: bytes) -> Dict[str, Any]:
    """Parse a single 48-byte index entry."""
    if len(data) < INDEX_ENTRY_SIZE:
        raise ValueError(
            f"Index entry too short: got {len(data)} bytes, expected {INDEX_ENTRY_SIZE}"
        )
    return {
        "name_hash": struct.unpack("<Q", data[0:8])[0],
        "name_offset": struct.unpack("<I", data[8:12])[0],
        "name_len": struct.unpack("<H", data[12:14])[0],
        "flags": struct.unpack("<H", data[14:16])[0],
        "data_offset": struct.unpack("<Q", data[16:24])[0],
        "disk_size": struct.unpack("<Q", data[24:32])[0],
        "orig_size": struct.unpack("<Q", data[32:40])[0],
        "checksum": struct.unpack("<I", data[40:44])[0],
        "content_type": struct.unpack("<H", data[44:46])[0],
        "reserved_hi": struct.unpack("<H", data[46:48])[0],
    }


def _parse_tensor_block(data: bytes, ch_def: Dict) -> Channel:
    """Parse a tensor block using channel definition."""
    dtype_str = ch_def.get("dtype", "f32")
    shape = ch_def.get("shape", [])
    name = ch_def.get("id", "unknown")

    dtype = DType(dtype_str)
    np_dtype = dtype.numpy_dtype

    arr = np.frombuffer(data, dtype=np_dtype)

    # Reshape if shape is defined
    if shape:
        full_shape = [-1] + shape
        try:
            arr = arr.reshape(full_shape)
        except ValueError as e:
            raise ValueError(
                f"Cannot reshape block '{name}': data has {arr.size} elements, "
                f"shape {full_shape} requires a multiple of {np.prod(shape)}"
            ) from e

    return Channel(
        name=name,
        dtype=dtype,
        shape=shape,
        data=arr,
    )


# ============================================================
# Gap 5: VLA Multi-Modal helpers
# ============================================================


def add_multimodal_observation(
    ep: Episode,
    group: str,
    modality: Modality,
    channel: Channel,
) -> None:
    """
    Add a multi-modal observation to an episode using hierarchical naming.

    Convention: signal/{group}/{modality} e.g. signal/obs/rgb, signal/obs/language

    Args:
        ep: Episode to add observation to
        group: Observation group (e.g. "obs", "goal")
        modality: Sensor modality type
        channel: Channel data to add
    """
    key = f"{group}/{modality.value}"
    channel.modality = modality
    ep.observations[key] = channel


def get_multimodal_observations(
    ep: Episode,
    group: Optional[str] = None,
    modality: Optional[Modality] = None,
) -> Dict[str, Channel]:
    """
    Get multi-modal observations, optionally filtered by group and/or modality.

    Args:
        ep: Episode to query
        group: Filter by group (e.g. "obs"), or None for all
        modality: Filter by modality, or None for all

    Returns:
        Dict of matching observation channels
    """
    result = {}
    for key, ch in ep.observations.items():
        parts = key.split("/")
        if group is not None and (len(parts) < 1 or parts[0] != group):
            continue
        if modality is not None and ch.modality != modality:
            continue
        result[key] = ch
    return result


# ============================================================
# Gap 2: Latent Action Storage helpers
# ============================================================

# Channel name conventions for latent actions
LATENT_ACTION_CHANNEL = "latent_action"
LATENT_CODEBOOK_CHANNEL = "latent_action_codebook"


def set_latent_actions(
    ep: Episode,
    model_id: str,
    embeddings: Channel,
    codebook_indices: Optional[Channel] = None,
) -> None:
    """
    Store latent action embeddings (and optional codebook indices) in the omen lane.

    Convention:
      - omen/latent_action/{model_id} for continuous embeddings
      - omen/latent_action_codebook/{model_id} for VQ-VAE indices

    Args:
        ep: Episode to add latent actions to
        model_id: Model identifier (e.g. "genie3_v1")
        embeddings: Continuous latent action embeddings [T, latent_dim]
        codebook_indices: Optional VQ-VAE codebook indices [T]
    """
    if LATENT_ACTION_CHANNEL not in ep.omens:
        ep.omens[LATENT_ACTION_CHANNEL] = {}
    ep.omens[LATENT_ACTION_CHANNEL][model_id] = embeddings

    if codebook_indices is not None:
        if LATENT_CODEBOOK_CHANNEL not in ep.omens:
            ep.omens[LATENT_CODEBOOK_CHANNEL] = {}
        ep.omens[LATENT_CODEBOOK_CHANNEL][model_id] = codebook_indices


def get_latent_actions(
    ep: Episode,
    model_id: str,
) -> Optional[Channel]:
    """Get latent action embeddings for a model."""
    return ep.omens.get(LATENT_ACTION_CHANNEL, {}).get(model_id)


def get_latent_codebook(
    ep: Episode,
    model_id: str,
) -> Optional[Channel]:
    """Get latent action codebook indices for a model."""
    return ep.omens.get(LATENT_CODEBOOK_CHANNEL, {}).get(model_id)


def _parse_simple_tensor(
    data: bytes, name: str, dtype: DType = DType.FLOAT32
) -> Channel:
    """Parse a simple tensor block."""
    np_dtype = dtype.numpy_dtype
    arr = np.frombuffer(data, dtype=np_dtype)
    return Channel(
        name=name,
        dtype=dtype,
        shape=[],
        data=arr,
    )


def _encode_tensor(ch: Channel) -> bytes:
    """Encode a channel to raw little-endian bytes, rejecting dtype mismatches."""
    expected = ch.dtype.numpy_dtype
    actual = ch.data.dtype
    # Allow uint16 raw storage for bfloat16 regardless of whether ml_dtypes is installed
    if ch.dtype == DType.BFLOAT16 and actual.newbyteorder("=") == np.dtype(np.uint16):
        arr = np.ascontiguousarray(ch.data)
        if arr.dtype.byteorder == ">":
            arr = arr.astype("<u2")
        return arr.tobytes()
    if actual != expected and actual.newbyteorder("=") != expected.newbyteorder("="):
        raise ValueError(
            f"Channel '{ch.name}' dtype mismatch: declared {ch.dtype.value} "
            f"({expected}), got {actual}"
        )
    arr = np.ascontiguousarray(ch.data)
    if arr.dtype.itemsize > 1 and arr.dtype.byteorder == ">":
        arr = arr.astype(arr.dtype.newbyteorder("<"))
    return arr.tobytes()


def decode_residuals(ep: Episode) -> None:
    """
    Auto-decode residual blocks based on residual_encoding metadata.

    Dispatches to the appropriate unpacking function based on the
    encoding type stored in the episode metadata.
    """
    encoding = ep.metadata.get("_residual_encoding", RESIDUAL_ENCODING_RAW)
    for ch_id, residual in ep.residuals.items():
        if residual.type == "sign2nddiff":
            if encoding == RESIDUAL_ENCODING_COWRIE_BITMASK and HAS_COWRIE:
                residual.mask = bytes(unpack_residual_bitmask(residual.data, ep.length))
            else:
                residual.mask = bytes(unpack_residual_bitmask(residual.data, ep.length))
