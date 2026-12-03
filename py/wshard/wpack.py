"""
Packed dataset bundles (``.wpack``) & S3/HTTP Range-GET reader for W-SHARD v0.2.

Implements ROBOTICS_V02_SPEC.md §4:
  - Container: Shard v2 with ``role = 0x09`` (``SHARD_ROLE_WPACK``), ``alignment = 64``,
    ``SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES``.
  - Entry 0 is ALWAYS ``"meta/pack_index"`` (``ContentTypeJSON = 0x0002``), enabling
    <= 2 Range-GET startup over S3/HTTP regardless of episode count (100k+ episodes)
    without downloading the outer Shard index or string table.
  - Entries 1..N are ``"ep/<episode_id>"`` (``ContentTypeBlob = 0x000A``), sorted
    strictly by UTF-8 byte order of ``episode_id``, stored uncompressed at 64-byte
    aligned offsets so inner ``.wshard`` blocks are directly addressable at
    ``ep.offset + inner_entry.data_offset``.
  - Dedicated ``WPackWriter`` resolves ``ep0_offset`` via a monotonic non-decreasing
    fixed-point loop (zero ZSTD oscillation) and streams episode payloads in 1 MiB
    chunks via atomic sibling temp file + ``fsync`` + ``os.replace``.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import weakref
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)
import urllib.error
import urllib.parse
import urllib.request

import crc32c
import numpy as np
import xxhash

from ._canonjson import (
    _no_duplicate_keys,
    _reject_constant,
    canon_json,
    from_json_loose,
    is_canonical,
)
from .compress import (
    BLOCK_FLAG_COMPRESSED,
    BLOCK_FLAG_LZ4,
    BLOCK_FLAG_ZSTD,
    CompressionLevel,
    CompressionType,
    Compressor,
    compression_byte,
)
from .types import Episode, VideoIndex, VideoMeta
from .video import _decode_gop_run
from .wshard import (
    CONTENT_TYPE_BLOB,
    CONTENT_TYPE_JSON,
    HEADER_SIZE,
    IDENTITY_BLOCK,
    INDEX_ENTRY_SIZE,
    MAGIC,
    MAX_INDEX_SIZE,
    MAX_STRING_TABLE_SIZE,
    ROLE_WSHARD,
    SHARD_FLAG_HAS_CHECKSUMS,
    SHARD_FLAG_HAS_CONTENT_TYPES,
    VERSION,
    _block_filter_keep,
    _decode_block_payload,
    _episode_from_blocks,
    _parse_and_validate_entries,
    _parse_and_validate_header,
    _parse_index_entry,
    _parse_video_meta,
    _read_blocks,
    _resolve_block_compression,
    _validate_lanes,
    _verify_identity_from_blocks,
    compute_crc32,
    episode_identity as _read_wshard_identity,
    verify_identity as _verify_wshard_identity,
)

# ============================================================
# Constants & Limits (ROBOTICS_V02_SPEC.md §4.1–§4.2)
# ============================================================

SHARD_ROLE_WPACK = 0x09
WPACK_SCHEMA = "wshard.pack.v1"
WPACK_ALIGNMENT = 64
MAX_PACK_EPISODES = 1_000_000
MAX_PACK_INDEX_BYTES = 512 * 1024 * 1024  # 512 MiB
# Upper bound on any valid inner .wshard header+index+string-table size (P1-2).
MAX_WPACK_HEADER_BYTES = HEADER_SIZE + MAX_INDEX_SIZE + MAX_STRING_TABLE_SIZE + 4096
# Speculative single-RTT prefetch cap; larger header_bytes validate the 64B inner
# Shard header FIRST before allocating/fetching the remainder (prevents OOM DoS).
MAX_HEADER_PREFETCH_BYTES = 1 * 1024 * 1024  # 1 MiB

PACK_INDEX_BLOCK = "meta/pack_index"
PACK_EPISODE_PREFIX = "ep/"
PACK_INDEX_NAME_HASH = xxhash.xxh64(PACK_INDEX_BLOCK.encode("utf-8")).intdigest()

_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming I/O buffer
_STARTUP_PREFIX_BYTES = HEADER_SIZE + INDEX_ENTRY_SIZE  # 64B header + 48B Entry 0 = 112B
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)

DEFAULT_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_META_CACHE_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB

# Process-wide weak registry for deadlock-free os.fork() lock/cache resets on POSIX.
_FORK_RESET_OBJECTS: "weakref.WeakSet[Any]" = weakref.WeakSet()
_FORK_REGISTRY_LOCK = threading.Lock()


def _register_fork_reset(obj: Any) -> None:
    with _FORK_REGISTRY_LOCK:
        _FORK_RESET_OBJECTS.add(obj)


def _after_fork_in_child() -> None:
    global _FORK_REGISTRY_LOCK
    _FORK_REGISTRY_LOCK = threading.Lock()
    for obj in list(_FORK_RESET_OBJECTS):
        try:
            obj._reset_after_fork()
        except Exception:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _expand_path(path: Union[str, Path]) -> Path:
    """Expand ``~`` on string/Path filesystem paths."""
    return Path(path).expanduser()


def _align64(offset: int) -> int:
    """Align non-negative byte offset up to a 64-byte boundary."""
    return (offset + (WPACK_ALIGNMENT - 1)) & ~(WPACK_ALIGNMENT - 1)


def _is_strict_int(val: Any) -> bool:
    """Return True iff *val* is an ``int`` and not a ``bool``."""
    return isinstance(val, int) and not isinstance(val, bool)


def _read_exact(
    reader: "RangeReader",
    offset: int,
    length: int,
    label: str = "range",
) -> bytes:
    """Read exactly *length* bytes from *reader* at *offset*, failing closed on short/oversized reads."""
    buf = reader.read_range(offset, length)
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        raise ValueError(
            f"RangeReader returned non-bytes ({type(buf).__name__}) for {label}"
        )
    if len(buf) != length:
        raise ValueError(
            f"Range read length mismatch for {label} at [{offset}, {offset + length}): "
            f"expected {length} bytes, got {len(buf)}"
        )
    return buf if isinstance(buf, bytes) else bytes(buf)


# ============================================================
# Data Structures & RangeReader Implementations (§4.4)
# ============================================================


@dataclass(frozen=True)
class PackEpisodeEntry:
    """Metadata record for one embedded ``.wshard`` inside ``meta/pack_index``."""

    episode_id: str
    env_id: str
    offset: int
    size: int
    header_bytes: int
    length_T: int
    identity: str


@runtime_checkable
class RangeReader(Protocol):
    """Random-access byte-range reader abstraction (local file, mmap, HTTP/S3)."""

    def read_range(self, offset: int, length: int) -> bytes: ...
    def size(self) -> int: ...
    def close(self) -> None: ...


class FileRangeReader:
    """Local file ``RangeReader`` using ``os.pread`` on POSIX (locked seek+read fallback)."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = _expand_path(path)
        self._fh = open(self.path, "rb")
        self._fd = self._fh.fileno()
        self._size = os.fstat(self._fd).st_size
        self._lock = threading.Lock()
        self._closed = False
        self.bytes_read: int = 0
        self.request_count: int = 0
        _register_fork_reset(self)

    def _reset_after_fork(self) -> None:
        self._lock = threading.Lock()

    def size(self) -> int:
        return self._size

    def read_range(self, offset: int, length: int) -> bytes:
        if self._closed:
            raise ValueError("FileRangeReader is closed")
        if offset < 0 or length < 0:
            raise ValueError(f"Negative range: offset={offset}, length={length}")
        if offset + length > self._size:
            raise ValueError(
                f"Range [{offset}, {offset + length}) exceeds file size {self._size}"
            )
        if length == 0:
            return b""

        if hasattr(os, "pread"):
            chunks: List[bytes] = []
            rem = length
            pos = offset
            while rem > 0:
                part = os.pread(self._fd, rem, pos)
                if not part:
                    raise ValueError(
                        f"Short pread at offset {pos}: expected {length} bytes, "
                        f"got {length - rem}"
                    )
                chunks.append(part)
                pos += len(part)
                rem -= len(part)
            data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
            with self._lock:
                self.request_count += 1
                self.bytes_read += len(data)
            return data

        with self._lock:
            self._fh.seek(offset)
            data = self._fh.read(length)
            if len(data) != length:
                raise ValueError(
                    f"Short read at offset {offset}: expected {length} bytes, got {len(data)}"
                )
            self.request_count += 1
            self.bytes_read += len(data)
            return data

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._fh.close()

    def __enter__(self) -> "FileRangeReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MmapRangeReader:
    """Local file ``RangeReader`` backed by read-only ``mmap.mmap`` slicing."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = _expand_path(path)
        self._fh = open(self.path, "rb")
        self._size = os.fstat(self._fh.fileno()).st_size
        self._mm: Optional[mmap.mmap] = None
        if self._size > 0:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._lock = threading.Lock()
        self._closed = False
        self.bytes_read: int = 0
        self.request_count: int = 0
        _register_fork_reset(self)

    def _reset_after_fork(self) -> None:
        self._lock = threading.Lock()

    def size(self) -> int:
        return self._size

    def read_range(self, offset: int, length: int) -> bytes:
        if self._closed:
            raise ValueError("MmapRangeReader is closed")
        if offset < 0 or length < 0:
            raise ValueError(f"Negative range: offset={offset}, length={length}")
        if offset + length > self._size:
            raise ValueError(
                f"Range [{offset}, {offset + length}) exceeds file size {self._size}"
            )
        if length == 0:
            return b""
        assert self._mm is not None
        data = self._mm[offset : offset + length]
        with self._lock:
            self.request_count += 1
            self.bytes_read += len(data)
        return data

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                if self._mm is not None:
                    self._mm.close()
                    self._mm = None
            finally:
                self._fh.close()

    def __enter__(self) -> "MmapRangeReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class _NoRedirectToNonHttpHandler(urllib.request.HTTPRedirectHandler):
    """Ensure HTTP redirects cannot pivot to non-HTTP(S) schemes like ``file://``."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() not in ("http", "https"):
            raise urllib.error.URLError(
                f"Refusing redirect to unsupported URL scheme: {parsed.scheme!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpRangeReader:
    """Stdlib ``urllib.request`` HTTP/S3 Range-GET reader (RFC 7233 ``206 Partial Content``).

    Fail-closed guarantees:
      - Only ``http://`` and ``https://`` URLs are accepted.
      - Rejects ``200 OK`` full-file responses on range requests without reading the body.
      - Validates ``Content-Range`` start/end/total against the requested byte span
        and caches total object size directly from ``Content-Range`` so ``WPackReader``
        startup requires ZERO extra ``HEAD`` requests (exact 2 HTTP requests total).
      - Bounds response reads to ``length + 1`` bytes and requires exact byte count.
    """

    def __init__(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"HttpRangeReader requires an http:// or https:// URL, got {url!r}"
            )
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        self.url = url
        self._headers: Dict[str, str] = dict(headers) if headers else {}
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(_NoRedirectToNonHttpHandler)
        self._total_size: Optional[int] = None
        self._closed = False
        self._lock = threading.Lock()
        self.bytes_read: int = 0
        self.request_count: int = 0
        _register_fork_reset(self)

    def _reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(_NoRedirectToNonHttpHandler)

    def _build_headers(self, range_header: Optional[str] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {}
        for k, v in self._headers.items():
            if k.lower() != "range":
                hdrs[k] = v
        hdrs.setdefault("Accept-Encoding", "identity")
        if range_header is not None:
            hdrs["Range"] = range_header
        return hdrs

    def _record_total_size(self, total: int) -> None:
        if total < 0:
            raise ValueError(f"Negative Content-Range total size: {total}")
        with self._lock:
            if self._total_size is not None and self._total_size != total:
                raise ValueError(
                    f"Remote resource size changed mid-read: "
                    f"expected {self._total_size}, got {total}"
                )
            self._total_size = total

    def size(self) -> int:
        if self._closed:
            raise ValueError("HttpRangeReader is closed")
        if self._total_size is not None:
            return self._total_size

        # Probe via HEAD first; fall back to 1-byte Range GET if HEAD is unsupported.
        req = urllib.request.Request(
            self.url, headers=self._build_headers(), method="HEAD"
        )
        try:
            with self._lock:
                self.request_count += 1
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                cl = resp.headers.get("Content-Length")
                if status in (200, 204) and cl is not None:
                    total = int(cl.strip())
                    self._record_total_size(total)
                    return total
        except urllib.error.HTTPError as exc:
            if exc.code not in (405, 501):
                raise ValueError(
                    f"HTTP HEAD failed for {self.url!r}: status {exc.code}"
                ) from exc
        except urllib.error.URLError as exc:
            raise ValueError(f"HTTP HEAD failed for {self.url!r}: {exc}") from exc

        # Fallback: 1-byte range probe
        probe = self.read_range(0, 1)
        if self._total_size is None:
            raise ValueError(
                f"Server did not disclose total size in Content-Range for {self.url!r} "
                f"(probe returned {len(probe)}B)"
            )
        return self._total_size

    def read_range(self, offset: int, length: int) -> bytes:
        if self._closed:
            raise ValueError("HttpRangeReader is closed")
        if offset < 0 or length < 0:
            raise ValueError(f"Negative range: offset={offset}, length={length}")
        if self._total_size is not None and offset + length > self._total_size:
            raise ValueError(
                f"Range [{offset}, {offset + length}) exceeds remote size {self._total_size}"
            )
        if length == 0:
            return b""

        end = offset + length - 1
        req = urllib.request.Request(
            self.url,
            headers=self._build_headers(f"bytes={offset}-{end}"),
            method="GET",
        )
        with self._lock:
            self.request_count += 1

        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                if status != 206:
                    # Fail closed immediately without reading full-file 200 payload!
                    raise ValueError(
                        f"HTTP Range GET expected 206 Partial Content, got {status}"
                    )

                cr_raw = resp.headers.get("Content-Range")
                if not cr_raw:
                    raise ValueError(
                        "HTTP 206 response missing mandatory Content-Range header"
                    )
                m = _CONTENT_RANGE_RE.match(cr_raw.strip())
                if not m:
                    raise ValueError(f"Malformed HTTP Content-Range header: {cr_raw!r}")
                got_start = int(m.group(1))
                got_end = int(m.group(2))
                total_token = m.group(3)
                if got_start != offset or got_end != end:
                    raise ValueError(
                        f"HTTP Content-Range mismatch: requested {offset}-{end}, "
                        f"got {got_start}-{got_end}"
                    )
                if total_token != "*":
                    total_int = int(total_token)
                    if got_end >= total_int:
                        raise ValueError(
                            f"Invalid HTTP Content-Range {cr_raw!r}: end >= total"
                        )
                    self._record_total_size(total_int)

                data = resp.read(length + 1)
        except urllib.error.HTTPError as exc:
            raise ValueError(
                f"HTTP Range GET [{offset}, {offset + length}) failed with status {exc.code}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ValueError(
                f"HTTP Range GET [{offset}, {offset + length}) failed: {exc}"
            ) from exc

        if len(data) != length:
            raise ValueError(
                f"HTTP Range GET [{offset}, {offset + length}) returned {len(data)} bytes, "
                f"expected {length}"
            )
        with self._lock:
            self.bytes_read += len(data)
        return data

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "HttpRangeReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ============================================================
# Dedicated WPackWriter & pack_wshards / unpack_wpack (§4.1.1)
# ============================================================


@dataclass(frozen=True)
class _StagedEpisode:
    sort_key: bytes
    path: Path
    episode_id: str
    env_id: str
    size: int
    header_bytes: int
    length_T: int
    identity: str


def _inspect_input_wshard(
    path: Path,
    *,
    verify: bool,
    allow_unsealed: bool,
) -> _StagedEpisode:
    """Inspect a single ``.wshard`` file for packing without retaining its payload in RAM."""
    if not path.is_file():
        raise ValueError(f"Not a regular .wshard file: {path}")

    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        header = fh.read(HEADER_SIZE)
        hdr = _parse_and_validate_header(header, file_size, expected_role=ROLE_WSHARD)
        header_bytes = int(hdr["data_section_offset"])
        if header_bytes < HEADER_SIZE or header_bytes > file_size:
            raise ValueError(
                f"Invalid data_section_offset ({header_bytes}) in {path}"
            )

        index_size = int(hdr["entry_count"]) * INDEX_ENTRY_SIZE
        index_data = fh.read(index_size)
        st_off = int(hdr["string_table_offset"])
        st_size = header_bytes - st_off
        fh.seek(st_off)
        string_table = fh.read(st_size)
        if len(string_table) != st_size:
            raise ValueError(f"Truncated string table in {path}")

        named_entries = _parse_and_validate_entries(
            index_data, string_table, hdr, file_size
        )
        entry_map = {name: entry for name, entry in named_entries}

        if "meta/episode" not in entry_map:
            raise ValueError(f"Missing required 'meta/episode' block in {path}")

        ep_meta_entry = entry_map["meta/episode"]
        fh.seek(int(ep_meta_entry["data_offset"]))
        raw_meta = fh.read(int(ep_meta_entry["disk_size"]))
        if len(raw_meta) != int(ep_meta_entry["disk_size"]):
            raise ValueError(f"Truncated 'meta/episode' block in {path}")
        meta_bytes = _decode_block_payload(
            raw_meta,
            ep_meta_entry,
            "meta/episode",
            hdr["compression_default"],
            int(hdr["flags"]) | SHARD_FLAG_HAS_CHECKSUMS,
        )
        meta_ep = json.loads(
            meta_bytes.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
        if not isinstance(meta_ep, dict):
            raise ValueError(f"'meta/episode' must be a JSON object in {path}")

        episode_id = meta_ep.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError(f"Invalid or empty episode_id in {path}: {episode_id!r}")
        env_id = meta_ep.get("env_id", "")
        if not isinstance(env_id, str):
            raise ValueError(f"Invalid env_id in {path}: {env_id!r}")
        length_t = meta_ep.get("length_T", 0)
        if not _is_strict_int(length_t) or length_t < 0:
            raise ValueError(f"Invalid length_T in {path}: {length_t!r}")

        has_identity = IDENTITY_BLOCK in entry_map

    if verify:
        if has_identity:
            identity = _verify_wshard_identity(path)
        elif allow_unsealed:
            # Still verify decompression & CRC32C of every block even when unsealed!
            _read_blocks(path.read_bytes())
            identity = ""
        else:
            raise ValueError(
                f"Unsealed .wshard {path} has no {IDENTITY_BLOCK!r} block "
                f"(pass allow_unsealed=True to pack legacy unsealed shards)"
            )
    else:
        if has_identity:
            identity = _read_wshard_identity(path)
        elif allow_unsealed:
            identity = ""
        else:
            raise ValueError(
                f"Unsealed .wshard {path} has no {IDENTITY_BLOCK!r} block "
                f"(pass allow_unsealed=True to pack legacy unsealed shards)"
            )

    return _StagedEpisode(
        sort_key=episode_id.encode("utf-8"),
        path=path,
        episode_id=episode_id,
        env_id=env_id,
        size=file_size,
        header_bytes=header_bytes,
        length_T=length_t,
        identity=identity,
    )


class WPackWriter:
    """Dedicated ``.wpack`` Shard-v2 writer (ROBOTICS_V02_SPEC.md §4.1.1).

    Resolves ``ep0_offset`` via a monotonic non-decreasing fixed-point loop so
    ZSTD-compressed ``meta/pack_index`` never oscillates, preserves ``Entry[0] =
    "meta/pack_index"`` first followed by UTF-8 sorted ``"ep/<episode_id>"``
    uncompressed 64B-aligned entries, and streams payloads in 1 MiB chunks.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        *,
        verify: bool = True,
        allow_unsealed: bool = False,
        compress_index: CompressionType = CompressionType.ZSTD,
    ) -> None:
        self.output_path = _expand_path(output_path)
        self.verify = bool(verify)
        self.allow_unsealed = bool(allow_unsealed)
        self.compress_index = CompressionType(compress_index)
        self._staged: List[_StagedEpisode] = []
        self._seen_ids: Set[str] = set()
        self._finalized = False
        self.fixed_point_iterations: int = 0

    def add_wshard(self, path: Union[str, Path]) -> None:
        if self._finalized:
            raise ValueError("WPackWriter is already finalized")
        if len(self._staged) >= MAX_PACK_EPISODES:
            raise ValueError(
                f"Cannot exceed MAX_PACK_EPISODES ({MAX_PACK_EPISODES})"
            )
        rec = _inspect_input_wshard(
            _expand_path(path),
            verify=self.verify,
            allow_unsealed=self.allow_unsealed,
        )
        if rec.episode_id in self._seen_ids:
            raise ValueError(
                f"Duplicate episode_id {rec.episode_id!r} in .wpack inputs"
            )
        self._seen_ids.add(rec.episode_id)
        self._staged.append(rec)

    def finalize(self) -> Path:
        if self._finalized:
            raise ValueError("WPackWriter is already finalized")
        if not self._staged:
            raise ValueError("Cannot write .wpack with zero episodes")
        self._finalized = True

        # 1. Sort strictly by UTF-8 byte order of episode_id (§4.1.1 rule 1).
        sorted_eps = sorted(self._staged, key=lambda r: r.sort_key)
        n_eps = len(sorted_eps)
        entry_count = 1 + n_eps

        if entry_count * INDEX_ENTRY_SIZE > MAX_INDEX_SIZE:
            raise ValueError(
                f"Outer Shard index size ({entry_count * INDEX_ENTRY_SIZE}) "
                f"exceeds MAX_INDEX_SIZE ({MAX_INDEX_SIZE})"
            )

        # 2. Build string table with Entry 0 = "meta/pack_index" FIRST (§4.1.1 rule 1–2).
        entry_names: List[str] = [PACK_INDEX_BLOCK] + [
            f"{PACK_EPISODE_PREFIX}{rec.episode_id}" for rec in sorted_eps
        ]
        string_table = bytearray()
        name_offsets: List[int] = []
        name_lens: List[int] = []
        name_hashes: List[int] = []
        for name in entry_names:
            nb = name.encode("utf-8")
            name_offsets.append(len(string_table))
            name_lens.append(len(nb))
            name_hashes.append(xxhash.xxh64(nb).intdigest())
            string_table.extend(nb)

        string_table_offset = HEADER_SIZE + entry_count * INDEX_ENTRY_SIZE
        data_section_offset = _align64(string_table_offset + len(string_table))
        if data_section_offset - string_table_offset > MAX_STRING_TABLE_SIZE:
            raise ValueError(
                f"Outer string table ({data_section_offset - string_table_offset}B) "
                f"exceeds MAX_STRING_TABLE_SIZE ({MAX_STRING_TABLE_SIZE})"
            )

        # 3. Monotonic non-decreasing fixed-point loop for ep0_offset (§4.1.1 rule 3).
        compressor = (
            Compressor(self.compress_index, CompressionLevel.DEFAULT)
            if self.compress_index != CompressionType.NONE
            else None
        )
        comp_flag = 0
        if self.compress_index == CompressionType.ZSTD:
            comp_flag = BLOCK_FLAG_ZSTD
        elif self.compress_index == CompressionType.LZ4:
            comp_flag = BLOCK_FLAG_LZ4

        ep0_offset = _align64(data_section_offset + WPACK_ALIGNMENT)
        raw_index_bytes = b""
        disk_index_bytes = b""
        entry0_flags = 0
        ep_offsets: List[int] = []
        total_size = 0

        for it in range(1, 33):
            self.fixed_point_iterations = it
            cur = ep0_offset
            ep_offsets = []
            for rec in sorted_eps:
                cur = _align64(cur)
                ep_offsets.append(cur)
                cur += rec.size
            total_size = cur

            pack_doc = {
                "alignment": WPACK_ALIGNMENT,
                "episode_count": n_eps,
                "episodes": [
                    {
                        "env_id": rec.env_id,
                        "episode_id": rec.episode_id,
                        "header_bytes": rec.header_bytes,
                        "identity": rec.identity,
                        "length_T": rec.length_T,
                        "offset": ep_offsets[idx],
                        "size": rec.size,
                    }
                    for idx, rec in enumerate(sorted_eps)
                ],
                "schema": WPACK_SCHEMA,
            }
            raw_index_bytes = canon_json(from_json_loose(pack_doc)).encode("utf-8")
            if len(raw_index_bytes) > MAX_PACK_INDEX_BYTES:
                raise ValueError(
                    f"meta/pack_index size ({len(raw_index_bytes)}) "
                    f"exceeds MAX_PACK_INDEX_BYTES ({MAX_PACK_INDEX_BYTES})"
                )

            disk_index_bytes = raw_index_bytes
            entry0_flags = 0
            if compressor is not None and len(raw_index_bytes) >= 64:
                compressed = compressor.compress(raw_index_bytes)
                if len(compressed) < len(raw_index_bytes):
                    disk_index_bytes = compressed
                    entry0_flags = BLOCK_FLAG_COMPRESSED | comp_flag

            needed = _align64(data_section_offset + len(disk_index_bytes))
            if needed <= ep0_offset:
                break
            ep0_offset = max(ep0_offset, needed)
        else:  # pragma: no cover - mathematically unreachable
            raise RuntimeError("WPackWriter fixed-point layout failed to converge")

        entry0_crc = compute_crc32(raw_index_bytes)

        # 4. Stream out to sibling temp file, fsync, and atomically rename.
        target = self.output_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        ep_crcs: List[int] = [0] * n_eps

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as out_fh:
                tmp_path = Path(out_fh.name)

                # Seek past header + index (filled in once streamed CRCs are computed).
                out_fh.seek(string_table_offset)
                out_fh.write(string_table)
                st_pad = data_section_offset - (string_table_offset + len(string_table))
                if st_pad > 0:
                    out_fh.write(b"\x00" * st_pad)

                if out_fh.tell() != data_section_offset:
                    raise RuntimeError("Internal layout mismatch at data_section_offset")

                # Entry 0: meta/pack_index + zero-padding slack up to ep0_offset
                out_fh.write(disk_index_bytes)
                slack = ep0_offset - (data_section_offset + len(disk_index_bytes))
                if slack < 0:
                    raise RuntimeError("Internal layout negative slack")
                if slack > 0:
                    out_fh.write(b"\x00" * slack)

                # Entries 1..N: stream raw .wshard files in 1 MiB chunks
                for idx, rec in enumerate(sorted_eps):
                    cur_pos = out_fh.tell()
                    want_pos = ep_offsets[idx]
                    if want_pos < cur_pos:
                        raise RuntimeError(
                            f"Internal layout overlap before episode {idx}"
                        )
                    if want_pos > cur_pos:
                        out_fh.write(b"\x00" * (want_pos - cur_pos))

                    crc = 0
                    copied = 0
                    with open(rec.path, "rb") as in_fh:
                        while True:
                            chunk = in_fh.read(_STREAM_CHUNK_SIZE)
                            if not chunk:
                                break
                            out_fh.write(chunk)
                            crc = crc32c.crc32c(chunk, crc)
                            copied += len(chunk)
                    if copied != rec.size:
                        raise ValueError(
                            f"Input .wshard {rec.path} changed size during pack "
                            f"(expected {rec.size} bytes, read {copied})"
                        )
                    ep_crcs[idx] = crc

                if out_fh.tell() != total_size:
                    raise RuntimeError(
                        f"Final .wpack size mismatch: expected {total_size}, got {out_fh.tell()}"
                    )

                # Build 64B Shard v2 header + (1 + N) * 48B index
                header_flags = SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES
                header = bytearray(HEADER_SIZE)
                header[0:4] = MAGIC
                header[4] = VERSION
                header[5] = SHARD_ROLE_WPACK
                struct.pack_into("<H", header, 6, header_flags)
                header[8] = WPACK_ALIGNMENT
                header[9] = compression_byte(self.compress_index)
                struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
                struct.pack_into("<I", header, 12, entry_count)
                struct.pack_into("<Q", header, 16, string_table_offset)
                struct.pack_into("<Q", header, 24, data_section_offset)
                struct.pack_into("<Q", header, 32, 0)
                struct.pack_into("<Q", header, 40, total_size)

                index_buf = bytearray(entry_count * INDEX_ENTRY_SIZE)

                # Entry 0: meta/pack_index
                struct.pack_into("<Q", index_buf, 0, name_hashes[0])
                struct.pack_into("<I", index_buf, 8, name_offsets[0])
                struct.pack_into("<H", index_buf, 12, name_lens[0])
                struct.pack_into("<H", index_buf, 14, entry0_flags)
                struct.pack_into("<Q", index_buf, 16, data_section_offset)
                struct.pack_into("<Q", index_buf, 24, len(disk_index_bytes))
                struct.pack_into("<Q", index_buf, 32, len(raw_index_bytes))
                struct.pack_into("<I", index_buf, 40, entry0_crc)
                struct.pack_into("<H", index_buf, 44, CONTENT_TYPE_JSON)

                # Entries 1..N: ep/<episode_id> (ALWAYS uncompressed, ContentTypeBlob)
                for idx, rec in enumerate(sorted_eps):
                    i = 1 + idx
                    base = i * INDEX_ENTRY_SIZE
                    struct.pack_into("<Q", index_buf, base + 0, name_hashes[i])
                    struct.pack_into("<I", index_buf, base + 8, name_offsets[i])
                    struct.pack_into("<H", index_buf, base + 12, name_lens[i])
                    struct.pack_into("<H", index_buf, base + 14, 0)
                    struct.pack_into("<Q", index_buf, base + 16, ep_offsets[idx])
                    struct.pack_into("<Q", index_buf, base + 24, rec.size)
                    struct.pack_into("<Q", index_buf, base + 32, rec.size)
                    struct.pack_into("<I", index_buf, base + 40, ep_crcs[idx])
                    struct.pack_into("<H", index_buf, base + 44, CONTENT_TYPE_BLOB)

                out_fh.seek(0)
                out_fh.write(header)
                out_fh.write(index_buf)
                out_fh.flush()
                os.fsync(out_fh.fileno())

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

        return target


def pack_wshards(
    inputs: Union[str, Path, Sequence[Union[str, Path]]],
    output_path: Union[str, Path],
    *,
    verify: bool = True,
    allow_unsealed: bool = False,
    compress_index: CompressionType = CompressionType.ZSTD,
) -> Path:
    """Pack ``.wshard`` files and/or directories into an aligned ``.wpack`` bundle."""
    if isinstance(inputs, (str, Path)):
        raw_inputs: Sequence[Union[str, Path]] = [inputs]
    else:
        raw_inputs = inputs

    shard_paths: List[Path] = []
    for item in raw_inputs:
        p = _expand_path(item)
        if not p.exists():
            raise FileNotFoundError(f"Pack input path not found: {p}")
        if p.is_dir():
            shard_paths.extend(sorted(p.glob("*.wshard")))
        else:
            shard_paths.append(p)

    if not shard_paths:
        raise ValueError("No .wshard files found in inputs")

    writer = WPackWriter(
        output_path,
        verify=verify,
        allow_unsealed=allow_unsealed,
        compress_index=compress_index,
    )
    for sp in shard_paths:
        writer.add_wshard(sp)
    return writer.finalize()


def _validate_safe_episode_filename(episode_id: str) -> str:
    """Validate *episode_id* produces a single safe, non-hidden filename with zero traversal."""
    if (
        not isinstance(episode_id, str)
        or not episode_id
        or episode_id.strip() == ""
        or "\x00" in episode_id
        or "/" in episode_id
        or "\\" in episode_id
        or episode_id.startswith(".")
        or ".." in episode_id
        or episode_id in (".", "..")
    ):
        raise ValueError(f"Unsafe episode_id for unpack_wpack: {episode_id!r}")

    fname = episode_id if episode_id.endswith(".wshard") else f"{episode_id}.wshard"
    rel = Path(fname)
    if (
        rel.is_absolute()
        or len(rel.parts) != 1
        or rel.name in ("", ".", "..", ".wshard")
        or rel.name.startswith(".")
        or ".." in rel.name
    ):
        raise ValueError(f"Unsafe episode_id for unpack_wpack: {episode_id!r}")
    return rel.name


def _safe_unpack_target(out_dir: Path, episode_id: str) -> Path:
    """Validate and construct a path-traversal-proof output path for *episode_id*."""
    safe_name = _validate_safe_episode_filename(episode_id)
    base_resolved = out_dir.resolve()
    candidate = out_dir / safe_name
    if candidate.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink during unpack: {candidate}")
    if candidate.is_dir():
        raise ValueError(f"Refusing to overwrite directory during unpack: {candidate}")
    resolved = candidate.resolve()
    if resolved.parent != base_resolved:
        raise ValueError(f"Unpack target escapes output_dir: {episode_id!r}")
    return candidate


def unpack_wpack(
    wpack_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    episode_ids: Optional[Sequence[str]] = None,
    verify: bool = True,
) -> List[Path]:
    """Extract selected (or all) episodes from a ``.wpack`` bundle atomically."""
    out_dir = _expand_path(output_dir)

    with WPackReader(wpack_path, use_mmap=False, meta_cache_max_entries=0) as reader:
        target_ids = (
            list(episode_ids) if episode_ids is not None else reader.episode_ids()
        )
        # Validate every episode_id BEFORE creating directories or writing files.
        for ep_id in target_ids:
            _validate_safe_episode_filename(ep_id)
            reader.get_entry(ep_id)

        out_dir.mkdir(parents=True, exist_ok=True)
        plan: List[Tuple[PackEpisodeEntry, Path]] = []
        seen_targets: Set[Path] = set()
        for ep_id in target_ids:
            dst = _safe_unpack_target(out_dir, ep_id)
            entry = reader.get_entry(ep_id)
            if dst in seen_targets:
                raise ValueError(f"Duplicate unpack target path: {dst}")
            seen_targets.add(dst)
            plan.append((entry, dst))

        written: List[Path] = []
        for entry, dst in plan:
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=str(out_dir),
                    prefix=f".{dst.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as out_fh:
                    tmp_path = Path(out_fh.name)
                    rem = entry.size
                    pos = entry.offset
                    while rem > 0:
                        step = min(_STREAM_CHUNK_SIZE, rem)
                        chunk = _read_exact(
                            reader._reader, pos, step, f"episode {entry.episode_id!r}"
                        )
                        out_fh.write(chunk)
                        pos += len(chunk)
                        rem -= len(chunk)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())

                if verify:
                    if entry.identity:
                        _verify_wshard_identity(tmp_path, expected=entry.identity)
                    else:
                        _read_blocks(tmp_path.read_bytes())

                if dst.is_symlink():
                    raise ValueError(f"Refusing to overwrite symlink during unpack: {dst}")
                os.replace(str(tmp_path), str(dst))
                tmp_path = None
                written.append(dst)
            finally:
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        try:
            dir_fd = os.open(str(out_dir), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

        return written


# ============================================================
# Dual-Budget Bounded LRU Cache & Cached Video Track (v0.3)
# ============================================================


_DC_SLOTS: Dict[str, Any] = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(frozen=True, **_DC_SLOTS)
class _CachedVideoTrack:
    ch_def: Dict[str, Any]
    vmeta: VideoMeta
    vidx: VideoIndex
    sig_abs_base: int
    sig_orig_size: int
    height: int
    width: int


class _BoundedLRUCache:
    """Entry-count and byte-budget bounded LRU cache (caller holds lock)."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._items: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self.bytes_used: int = 0
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: Any) -> Any:
        if self.max_entries <= 0 or self.max_bytes <= 0:
            self.misses += 1
            return None
        pair = self._items.get(key)
        if pair is None:
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return pair[0]

    def put(self, key: Any, value: Any, est_bytes: int) -> None:
        if self.max_entries <= 0 or self.max_bytes <= 0:
            return
        size = max(1, int(est_bytes))
        old = self._items.pop(key, None)
        if old is not None:
            self.bytes_used -= old[1]
        if size > self.max_bytes:
            return
        while (
            len(self._items) >= self.max_entries
            or self.bytes_used + size > self.max_bytes
        ) and self._items:
            _, (_, evicted_sz) = self._items.popitem(last=False)
            self.bytes_used -= evicted_sz
        self._items[key] = (value, size)
        self.bytes_used += size

    def pop(self, key: Any) -> None:
        old = self._items.pop(key, None)
        if old is not None:
            self.bytes_used -= old[1]

    def pop_prefix(self, episode_id: str) -> None:
        to_remove = [
            k
            for k in self._items
            if k == episode_id or (isinstance(k, tuple) and k and k[0] == episode_id)
        ]
        for k in to_remove:
            self.pop(k)

    def clear(self) -> None:
        self._items.clear()
        self.bytes_used = 0

    def __len__(self) -> int:
        return len(self._items)


# ============================================================
# Range Coalescing Helper (§4.3)
# ============================================================


def _coalesce_entries(
    base_offset: int,
    selected: Sequence[Tuple[str, Dict[str, Any]]],
    coalesce_gap_bytes: int,
) -> Tuple[
    List[Tuple[str, Dict[str, Any]]],
    List[Tuple[int, int, List[Tuple[str, Dict[str, Any], int, int]]]],
]:
    """Partition selected entries into empty blocks and coalesced byte-range spans."""
    empty_entries: List[Tuple[str, Dict[str, Any]]] = []
    non_empty: List[Tuple[int, int, str, Dict[str, Any]]] = []

    for name, entry in selected:
        disk_sz = int(entry["disk_size"])
        if disk_sz == 0:
            empty_entries.append((name, entry))
        else:
            s = base_offset + int(entry["data_offset"])
            non_empty.append((s, s + disk_sz, name, entry))

    non_empty.sort(key=lambda t: (t[0], t[1]))
    spans: List[Tuple[int, int, List[Tuple[str, Dict[str, Any], int, int]]]] = []
    for s, e, name, entry in non_empty:
        if not spans:
            spans.append((s, e, [(name, entry, s, e)]))
            continue
        prev_s, prev_e, items = spans[-1]
        if s - prev_e <= coalesce_gap_bytes:
            items.append((name, entry, s, e))
            spans[-1] = (prev_s, max(prev_e, e), items)
        else:
            spans.append((s, e, [(name, entry, s, e)]))

    return empty_entries, spans


# ============================================================
# WPackReader (§4.3–§4.4)
# ============================================================


class WPackReader:
    """Random-access ``.wpack`` bundle reader over local file, mmap, or HTTP/S3 Range-GET.

    Startup executes at most **2** ``read_range`` calls:
      1. ``[0, 112)``: 64-byte Shard v2 header + 48-byte Entry 0 descriptor.
      2. ``[Entry[0].data_offset, Entry[0].data_offset + Entry[0].disk_size)``:
         ``meta/pack_index`` payload (ZSTD/LZ4 decompressed and CRC32C verified).
    """

    def __init__(
        self,
        source: Union[str, Path, RangeReader],
        *,
        use_mmap: bool = True,
        meta_cache_max_entries: int = DEFAULT_META_CACHE_MAX_ENTRIES,
        meta_cache_max_bytes: int = DEFAULT_META_CACHE_MAX_BYTES,
    ) -> None:
        if not _is_strict_int(meta_cache_max_entries) or meta_cache_max_entries < 0:
            raise ValueError(
                f"meta_cache_max_entries must be a non-negative int, got {meta_cache_max_entries!r}"
            )
        if not _is_strict_int(meta_cache_max_bytes) or meta_cache_max_bytes < 0:
            raise ValueError(
                f"meta_cache_max_bytes must be a non-negative int, got {meta_cache_max_bytes!r}"
            )

        if isinstance(source, (str, Path)):
            self._owns_reader = True
            self._reader: RangeReader = (
                MmapRangeReader(source) if use_mmap else FileRangeReader(source)
            )
        else:
            if not (
                hasattr(source, "read_range")
                and hasattr(source, "size")
                and hasattr(source, "close")
            ):
                raise TypeError(
                    f"source must be a path or RangeReader, got {type(source).__name__}"
                )
            self._owns_reader = False
            self._reader = source

        self._closed = False
        self._cache_lock = threading.Lock()
        self._meta_cache_max_entries = meta_cache_max_entries
        self._meta_cache_max_bytes = meta_cache_max_bytes
        self._inner_header_cache = _BoundedLRUCache(
            meta_cache_max_entries, meta_cache_max_bytes
        )
        self._channels_meta_cache = _BoundedLRUCache(
            meta_cache_max_entries, meta_cache_max_bytes
        )
        self._video_index_cache = _BoundedLRUCache(
            meta_cache_max_entries, meta_cache_max_bytes
        )
        _register_fork_reset(self)

        try:
            self._hdr, self._pack_identity, self._ordered_ids, self._entries_by_id, self._raw_pack_index = (
                self._open_and_parse_index()
            )
        except Exception:
            if self._owns_reader:
                self._reader.close()
            raise

    def _reset_after_fork(self) -> None:
        self._cache_lock = threading.Lock()
        self._inner_header_cache.clear()
        self._channels_meta_cache.clear()
        self._video_index_cache.clear()

    def clear_caches(self) -> None:
        """Clear all bounded inner-header, ``meta/channels``, and ``WVID`` caches."""
        with self._cache_lock:
            self._inner_header_cache.clear()
            self._channels_meta_cache.clear()
            self._video_index_cache.clear()

    def _evict_episode_caches(self, episode_id: str) -> None:
        with self._cache_lock:
            self._inner_header_cache.pop(episode_id)
            self._channels_meta_cache.pop(episode_id)
            self._video_index_cache.pop_prefix(episode_id)

    def cache_stats(self) -> Dict[str, int]:
        """Return per-cache bounded metadata/WVID hit, miss, entry, and byte counters.

        Note: ``meta_cache_max_entries`` and ``meta_cache_max_bytes`` apply
        independently to each of the 3 metadata caches (inner headers, channel
        tables, and parsed WVID video tracks), matching Go ``WPackReader``.
        """
        with self._cache_lock:
            return {
                "header_hits": self._inner_header_cache.hits,
                "header_misses": self._inner_header_cache.misses,
                "header_entries": len(self._inner_header_cache),
                "header_bytes": self._inner_header_cache.bytes_used,
                "channels_hits": self._channels_meta_cache.hits,
                "channels_misses": self._channels_meta_cache.misses,
                "channels_entries": len(self._channels_meta_cache),
                "channels_bytes": self._channels_meta_cache.bytes_used,
                "video_hits": self._video_index_cache.hits,
                "video_misses": self._video_index_cache.misses,
                "video_entries": len(self._video_index_cache),
                "video_bytes": self._video_index_cache.bytes_used,
            }

    def _open_and_parse_index(
        self,
    ) -> Tuple[
        Dict[str, Any],
        str,
        List[str],
        Dict[str, PackEpisodeEntry],
        bytes,
    ]:
        # Range-GET #1: read [0, 112) FIRST so HttpRangeReader learns total file size
        # from Content-Range without an extra HEAD roundtrip!
        prefix = _read_exact(
            self._reader, 0, _STARTUP_PREFIX_BYTES, ".wpack startup prefix"
        )
        file_size = self._reader.size()

        hdr = _parse_and_validate_header(
            prefix[:HEADER_SIZE], file_size, expected_role=SHARD_ROLE_WPACK
        )
        if hdr["alignment"] != WPACK_ALIGNMENT:
            raise ValueError(
                f"Invalid .wpack alignment: {hdr['alignment']} (expected {WPACK_ALIGNMENT})"
            )
        entry_count = int(hdr["entry_count"])
        if entry_count < 1:
            raise ValueError("Invalid .wpack: entry_count must be >= 1")
        if entry_count - 1 > MAX_PACK_EPISODES:
            raise ValueError(
                f"Episode entry count {entry_count - 1} exceeds MAX_PACK_EPISODES ({MAX_PACK_EPISODES})"
            )

        entry0 = _parse_index_entry(prefix[HEADER_SIZE:_STARTUP_PREFIX_BYTES])
        if entry0["name_hash"] != PACK_INDEX_NAME_HASH:
            raise ValueError(
                f"Invalid .wpack Entry[0]: expected name_hash for {PACK_INDEX_BLOCK!r} "
                f"(0x{PACK_INDEX_NAME_HASH:016x}), got 0x{entry0['name_hash']:016x}"
            )

        e0_offset = int(entry0["data_offset"])
        e0_disk_size = int(entry0["disk_size"])
        e0_orig_size = int(entry0["orig_size"])
        if e0_disk_size > MAX_PACK_INDEX_BYTES or e0_orig_size > MAX_PACK_INDEX_BYTES:
            raise ValueError(
                f"meta/pack_index size (disk={e0_disk_size}, orig={e0_orig_size}) "
                f"exceeds MAX_PACK_INDEX_BYTES ({MAX_PACK_INDEX_BYTES})"
            )
        if e0_offset < int(hdr["data_section_offset"]):
            raise ValueError(
                f"Entry[0] data_offset ({e0_offset}) < data_section_offset ({hdr['data_section_offset']})"
            )
        if e0_offset > file_size or e0_disk_size > file_size - e0_offset:
            raise ValueError(
                f"Entry[0] extent [{e0_offset}, {e0_offset + e0_disk_size}) exceeds file size ({file_size})"
            )

        # Range-GET #2: read meta/pack_index payload
        e0_raw = _read_exact(self._reader, e0_offset, e0_disk_size, PACK_INDEX_BLOCK)
        pack_index_bytes = _decode_block_payload(
            e0_raw,
            entry0,
            PACK_INDEX_BLOCK,
            hdr["compression_default"],
            int(hdr["flags"]) | SHARD_FLAG_HAS_CHECKSUMS,
        )

        try:
            doc = json.loads(
                pack_index_bytes.decode("utf-8"),
                parse_constant=_reject_constant,
                object_pairs_hook=_no_duplicate_keys,
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"Malformed {PACK_INDEX_BLOCK} JSON: {exc}") from exc

        if not isinstance(doc, dict):
            raise ValueError(f"{PACK_INDEX_BLOCK} must be a JSON object")
        if doc.get("schema") != WPACK_SCHEMA:
            raise ValueError(
                f"Unsupported pack schema: {doc.get('schema')!r} (expected {WPACK_SCHEMA!r})"
            )
        if doc.get("alignment") != WPACK_ALIGNMENT:
            raise ValueError(
                f"Invalid pack alignment in index: {doc.get('alignment')!r}"
            )
        ep_count = doc.get("episode_count")
        episodes_raw = doc.get("episodes")
        if not _is_strict_int(ep_count) or ep_count < 0 or ep_count > MAX_PACK_EPISODES:
            raise ValueError(f"Invalid episode_count in {PACK_INDEX_BLOCK}: {ep_count!r}")
        if not isinstance(episodes_raw, list) or len(episodes_raw) != ep_count:
            raise ValueError(
                f"episode_count ({ep_count}) != len(episodes) "
                f"({len(episodes_raw) if isinstance(episodes_raw, list) else 'non-list'})"
            )
        if entry_count != 1 + ep_count:
            raise ValueError(
                f"Outer Shard entry_count ({entry_count}) != 1 + episode_count ({1 + ep_count})"
            )

        e0_end = e0_offset + e0_disk_size
        ordered_ids: List[str] = []
        entries_by_id: Dict[str, PackEpisodeEntry] = {}
        prev_end = e0_end

        for idx, item in enumerate(episodes_raw):
            if not isinstance(item, dict):
                raise ValueError(f"Episode entry {idx} in {PACK_INDEX_BLOCK} is not an object")

            ep_id = item.get("episode_id")
            env_id = item.get("env_id", "")
            offset = item.get("offset")
            size = item.get("size")
            header_bytes = item.get("header_bytes")
            length_t = item.get("length_T")
            identity = item.get("identity")

            if not isinstance(ep_id, str) or not ep_id:
                raise ValueError(f"Invalid episode_id at index {idx}: {ep_id!r}")
            if ep_id in entries_by_id:
                raise ValueError(f"Duplicate episode_id in {PACK_INDEX_BLOCK}: {ep_id!r}")
            if not isinstance(env_id, str):
                raise ValueError(f"Invalid env_id for {ep_id!r}: {env_id!r}")
            if not _is_strict_int(offset) or offset < e0_end:
                raise ValueError(
                    f"Episode {ep_id!r} offset ({offset}) overlaps header/pack_index (end={e0_end})"
                )
            if offset % WPACK_ALIGNMENT != 0:
                raise ValueError(
                    f"Episode {ep_id!r} offset ({offset}) is not {WPACK_ALIGNMENT}-byte aligned"
                )
            if not _is_strict_int(size) or size < HEADER_SIZE:
                raise ValueError(
                    f"Episode {ep_id!r} size ({size}) < {HEADER_SIZE}"
                )
            if offset > file_size or size > file_size - offset:
                raise ValueError(
                    f"Episode {ep_id!r} extent [{offset}, {offset + size}) "
                    f"exceeds .wpack file size ({file_size})"
                )
            if offset < prev_end:
                raise ValueError(
                    f"Episode {ep_id!r} offset ({offset}) overlaps previous episode (end={prev_end})"
                )
            if (
                not _is_strict_int(header_bytes)
                or header_bytes < HEADER_SIZE
                or header_bytes > size
                or header_bytes > MAX_WPACK_HEADER_BYTES
            ):
                raise ValueError(
                    f"Episode {ep_id!r} invalid header_bytes ({header_bytes}) for size ({size})"
                )
            if not _is_strict_int(length_t) or length_t < 0:
                raise ValueError(f"Episode {ep_id!r} invalid length_T: {length_t!r}")
            if not isinstance(identity, str) or (
                identity != "" and not _HEX64_RE.match(identity)
            ):
                raise ValueError(
                    f"Episode {ep_id!r} invalid identity (expected 64 lowercase hex or ''): {identity!r}"
                )

            prev_end = offset + size
            entry_obj = PackEpisodeEntry(
                episode_id=ep_id,
                env_id=env_id,
                offset=offset,
                size=size,
                header_bytes=header_bytes,
                length_T=length_t,
                identity=identity,
            )
            ordered_ids.append(ep_id)
            entries_by_id[ep_id] = entry_obj

        pack_id = hashlib.sha256(pack_index_bytes).hexdigest()
        return hdr, pack_id, ordered_ids, entries_by_id, pack_index_bytes

    @property
    def pack_identity(self) -> str:
        """64-hex SHA-256 of the uncompressed ``meta/pack_index`` block."""
        return self._pack_identity

    @property
    def reader(self) -> RangeReader:
        """Underlying ``RangeReader`` instance."""
        return self._reader

    def episode_ids(self) -> List[str]:
        """Return sorted list of ``episode_id``s in the bundle."""
        return list(self._ordered_ids)

    def entries(self) -> List[PackEpisodeEntry]:
        """Return ``PackEpisodeEntry`` descriptors in pack order."""
        return [self._entries_by_id[eid] for eid in self._ordered_ids]

    def get_entry(self, episode_id: str) -> PackEpisodeEntry:
        """Look up ``PackEpisodeEntry`` by ``episode_id`` in O(1)."""
        try:
            return self._entries_by_id[episode_id]
        except KeyError:
            raise KeyError(f"Episode {episode_id!r} not found in .wpack") from None

    def __len__(self) -> int:
        return len(self._ordered_ids)

    def __contains__(self, episode_id: object) -> bool:
        return episode_id in self._entries_by_id

    def __iter__(self) -> Iterator[str]:
        return iter(self._ordered_ids)

    def read_raw_wshard(self, episode_id: str) -> bytes:
        """Read the complete raw ``.wshard`` bytes for *episode_id*."""
        if self._closed:
            raise ValueError("WPackReader is closed")
        meta = self.get_entry(episode_id)
        return _read_exact(
            self._reader, meta.offset, meta.size, f"episode {episode_id!r}"
        )

    def _parse_inner_header_and_entries(
        self, meta: PackEpisodeEntry
    ) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]]]:
        """Range-GET #1: read ``[meta.offset, meta.offset + meta.header_bytes)`` and parse inner index.

        Bounds speculative single-RTT prefetch to ``MAX_HEADER_PREFETCH_BYTES`` (1 MiB):
        when ``meta.header_bytes`` exceeds that cap, reads ONLY the 64-byte inner Shard
        header first to verify ``entry_count``, ``string_table_offset``, and
        ``data_section_offset == meta.header_bytes`` before allocating the remainder.
        """
        if meta.header_bytes < HEADER_SIZE or meta.header_bytes > min(
            meta.size, MAX_WPACK_HEADER_BYTES
        ):
            raise ValueError(
                f"Invalid header_bytes ({meta.header_bytes}) for {meta.episode_id!r}"
            )

        if meta.header_bytes <= MAX_HEADER_PREFETCH_BYTES:
            hdr_buf = _read_exact(
                self._reader,
                meta.offset,
                meta.header_bytes,
                f"inner header for {meta.episode_id!r}",
            )
            inner_hdr = _parse_and_validate_header(
                hdr_buf[:HEADER_SIZE], meta.size, expected_role=ROLE_WSHARD
            )
            ds_off = int(inner_hdr["data_section_offset"])
            if ds_off != meta.header_bytes:
                raise ValueError(
                    f"Inner data_section_offset ({ds_off}) != recorded header_bytes "
                    f"({meta.header_bytes}) for {meta.episode_id!r}"
                )
        else:
            # Two-step safe read: validate 64B inner header BEFORE allocating >1 MiB!
            inner_hdr_raw = _read_exact(
                self._reader,
                meta.offset,
                HEADER_SIZE,
                f"inner 64B header for {meta.episode_id!r}",
            )
            inner_hdr = _parse_and_validate_header(
                inner_hdr_raw, meta.size, expected_role=ROLE_WSHARD
            )
            ds_off = int(inner_hdr["data_section_offset"])
            if ds_off != meta.header_bytes:
                raise ValueError(
                    f"Inner data_section_offset ({ds_off}) != recorded header_bytes "
                    f"({meta.header_bytes}) for {meta.episode_id!r}"
                )
            rem = meta.header_bytes - HEADER_SIZE
            rest = _read_exact(
                self._reader,
                meta.offset + HEADER_SIZE,
                rem,
                f"inner index/string table for {meta.episode_id!r}",
            )
            hdr_buf = inner_hdr_raw + rest

        idx_end = HEADER_SIZE + int(inner_hdr["entry_count"]) * INDEX_ENTRY_SIZE
        st_off = int(inner_hdr["string_table_offset"])
        named_entries = _parse_and_validate_entries(
            hdr_buf[HEADER_SIZE:idx_end],
            hdr_buf[st_off:ds_off],
            inner_hdr,
            meta.size,
        )
        return inner_hdr, named_entries

    def _get_inner_header_cached(
        self, meta: PackEpisodeEntry
    ) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
        """Fetch inner header/index, reusing the bounded LRU cache when warm."""
        with self._cache_lock:
            cached = self._inner_header_cache.get(meta.episode_id)
        if cached is not None:
            return cached

        inner_hdr, named_entries = self._parse_inner_header_and_entries(meta)
        entry_by_name = {name: entry for name, entry in named_entries}
        val = (inner_hdr, named_entries, entry_by_name)
        est_bytes = meta.header_bytes + len(named_entries) * 256
        with self._cache_lock:
            if not self._closed:
                self._inner_header_cache.put(meta.episode_id, val, est_bytes)
        return val

    def load_episode(
        self,
        episode_id: str,
        *,
        channels: Optional[List[str]] = None,
        lanes: Optional[List[str]] = None,
        verify_identity: bool = False,
        coalesce_gap_bytes: int = 4096,
    ) -> Episode:
        """Load an ``Episode`` (or selective lanes/channels) with minimal Range-GETs (§4.3)."""
        if self._closed:
            raise ValueError("WPackReader is closed")
        lane_filter = _validate_lanes(lanes)
        channel_filter = set(channels) if channels is not None else None
        if coalesce_gap_bytes < 0:
            raise ValueError(
                f"coalesce_gap_bytes must be >= 0, got {coalesce_gap_bytes}"
            )

        meta = self.get_entry(episode_id)

        if verify_identity:
            if not meta.identity:
                raise ValueError(
                    f"Episode {episode_id!r} has no recorded identity in meta/pack_index"
                )
            try:
                raw_ep = self.read_raw_wshard(episode_id)
                inner_hdr = _parse_and_validate_header(
                    raw_ep[:HEADER_SIZE], len(raw_ep), expected_role=ROLE_WSHARD
                )
                idx_end = HEADER_SIZE + int(inner_hdr["entry_count"]) * INDEX_ENTRY_SIZE
                st_off = int(inner_hdr["string_table_offset"])
                ds_off = int(inner_hdr["data_section_offset"])
                named = _parse_and_validate_entries(
                    raw_ep[HEADER_SIZE:idx_end],
                    raw_ep[st_off:ds_off],
                    inner_hdr,
                    len(raw_ep),
                )
                all_blocks: Dict[str, bytes] = {}
                all_compressed: Set[str] = set()
                for bname, bentry in named:
                    if _resolve_block_compression(bentry["flags"], inner_hdr["compression_default"], bname) is not None:
                        all_compressed.add(bname)
                    boff = int(bentry["data_offset"])
                    bsz = int(bentry["disk_size"])
                    all_blocks[bname] = _decode_block_payload(
                        raw_ep[boff : boff + bsz],
                        bentry,
                        bname,
                        inner_hdr["compression_default"],
                        int(inner_hdr["flags"]) | SHARD_FLAG_HAS_CHECKSUMS,
                    )
                _verify_identity_from_blocks(all_blocks, expected=meta.identity)
                if "meta/episode" not in all_blocks:
                    raise ValueError(
                        f"Episode {episode_id!r} missing 'meta/episode' block"
                    )
                inner_ep_doc = json.loads(all_blocks["meta/episode"].decode("utf-8"))
                if inner_ep_doc.get("episode_id") != episode_id:
                    raise ValueError(
                        f"Embedded episode_id {inner_ep_doc.get('episode_id')!r} != "
                        f"pack_index episode_id {episode_id!r}"
                    )
            except Exception:
                self._evict_episode_caches(episode_id)
                raise
            if channel_filter is not None or lane_filter is not None:
                filtered = {
                    k: v
                    for k, v in all_blocks.items()
                    if _block_filter_keep(k, channel_filter, lane_filter)
                }
            else:
                filtered = all_blocks
            return _episode_from_blocks(filtered, compressed_blocks=all_compressed)

        # Minimal Range-GET path (§4.3):
        # 1. Range-GET #1: inner header + index + string table (0 RTTs when cached!)
        inner_hdr, named_entries, _entry_by_name = self._get_inner_header_cached(meta)

        # 2. Filter entries BEFORE issuing payload Range-GETs
        if channel_filter is not None or lane_filter is not None:
            selected = [
                (name, entry)
                for name, entry in named_entries
                if _block_filter_keep(name, channel_filter, lane_filter)
            ]
        else:
            selected = list(named_entries)

        # 3. Coalesce adjacent ranges within coalesce_gap_bytes and fetch
        empty_entries, spans = _coalesce_entries(
            meta.offset, selected, coalesce_gap_bytes
        )
        comp_default = inner_hdr["compression_default"]
        enforced_flags = int(inner_hdr["flags"]) | SHARD_FLAG_HAS_CHECKSUMS

        blocks: Dict[str, bytes] = {}
        compressed_names: Set[str] = set()
        for name, entry in empty_entries:
            if _resolve_block_compression(entry["flags"], comp_default, name) is not None:
                compressed_names.add(name)
            blocks[name] = _decode_block_payload(
                b"", entry, name, comp_default, enforced_flags
            )

        for span_start, span_end, items in spans:
            span_buf = _read_exact(
                self._reader,
                span_start,
                span_end - span_start,
                f"episode {episode_id!r} span",
            )
            for name, entry, abs_s, abs_e in items:
                if _resolve_block_compression(entry["flags"], comp_default, name) is not None:
                    compressed_names.add(name)
                raw_block = span_buf[abs_s - span_start : abs_e - span_start]
                blocks[name] = _decode_block_payload(
                    raw_block, entry, name, comp_default, enforced_flags
                )

        return _episode_from_blocks(blocks, compressed_blocks=compressed_names)

    def _get_video_track_cached(
        self,
        meta: PackEpisodeEntry,
        cam: str,
        coalesce_gap_bytes: int,
    ) -> _CachedVideoTrack:
        cache_key = (meta.episode_id, cam)
        with self._cache_lock:
            cached_track = self._video_index_cache.get(cache_key)
        if cached_track is not None:
            return cached_track

        inner_hdr, _named_entries, entry_by_name = self._get_inner_header_cached(meta)
        if "meta/channels" not in entry_by_name:
            raise ValueError(f"Episode {meta.episode_id!r} missing 'meta/channels'")

        comp_default = inner_hdr["compression_default"]
        enforced_flags = int(inner_hdr["flags"]) | SHARD_FLAG_HAS_CHECKSUMS
        default_idx_name = f"index/{cam}"

        with self._cache_lock:
            meta_channels = self._channels_meta_cache.get(meta.episode_id)

        fetched: Dict[str, bytes] = {}
        initial_targets: List[Tuple[str, Dict[str, Any]]] = []
        if meta_channels is None:
            initial_targets.append(("meta/channels", entry_by_name["meta/channels"]))
        if default_idx_name in entry_by_name:
            initial_targets.append((default_idx_name, entry_by_name[default_idx_name]))

        if initial_targets:
            empty_init, init_spans = _coalesce_entries(
                meta.offset, initial_targets, coalesce_gap_bytes
            )
            for name, entry in empty_init:
                fetched[name] = _decode_block_payload(
                    b"", entry, name, comp_default, enforced_flags
                )
            for s, e, items in init_spans:
                buf = _read_exact(
                    self._reader,
                    s,
                    e - s,
                    f"episode {meta.episode_id!r} video meta/index span",
                )
                for name, entry, abs_s, abs_e in items:
                    fetched[name] = _decode_block_payload(
                        buf[abs_s - s : abs_e - s],
                        entry,
                        name,
                        comp_default,
                        enforced_flags,
                    )

        if meta_channels is None:
            raw_mc = fetched["meta/channels"]
            meta_channels = json.loads(
                raw_mc.decode("utf-8"),
                parse_constant=_reject_constant,
                object_pairs_hook=_no_duplicate_keys,
            )
            with self._cache_lock:
                if not self._closed:
                    self._channels_meta_cache.put(
                        meta.episode_id, meta_channels, max(256, len(raw_mc) * 2)
                    )

        ch_def: Optional[Dict[str, Any]] = None
        for d in meta_channels.get("channels", []):
            if d.get("id") == cam or d.get("signal_block") == f"signal/{cam}":
                ch_def = d
                break
        if ch_def is None:
            raise KeyError(
                f"Video channel {cam!r} not found in episode {meta.episode_id!r}"
            )

        sig_name = str(ch_def.get("signal_block", f"signal/{cam}"))
        idx_name = str(ch_def.get("index_block", default_idx_name))
        if sig_name not in entry_by_name:
            raise ValueError(
                f"Video bitstream block {sig_name!r} missing in episode {meta.episode_id!r}"
            )
        if idx_name not in entry_by_name:
            raise ValueError(
                f"Video index block {idx_name!r} missing in episode {meta.episode_id!r}"
            )

        if idx_name not in fetched:
            idx_entry = entry_by_name[idx_name]
            raw_idx = _read_exact(
                self._reader,
                meta.offset + int(idx_entry["data_offset"]),
                int(idx_entry["disk_size"]),
                f"video index {idx_name!r}",
            )
            fetched[idx_name] = _decode_block_payload(
                raw_idx, idx_entry, idx_name, comp_default, enforced_flags
            )

        sig_entry = entry_by_name[sig_name]
        if _resolve_block_compression(
            int(sig_entry["flags"]), comp_default, sig_name
        ) is not None:
            raise ValueError(
                f"Video bitstream block {sig_name!r} MUST be uncompressed inside .wshard"
            )
        bitstream_len = int(sig_entry["orig_size"])
        if int(sig_entry["disk_size"]) != bitstream_len:
            raise ValueError(
                f"Video bitstream block {sig_name!r} disk_size != orig_size"
            )

        vidx = VideoIndex.from_bytes(fetched[idx_name], bitstream_len=bitstream_len)
        vmeta_raw = ch_def.get("video")
        if vmeta_raw is None:
            raise ValueError(
                f"Channel {cam!r} in episode {meta.episode_id!r} missing video metadata"
            )
        vmeta = _parse_video_meta(vmeta_raw)
        height, width = int(vmeta.height), int(vmeta.width)
        sig_abs_base = meta.offset + int(sig_entry["data_offset"])

        track = _CachedVideoTrack(
            ch_def=ch_def,
            vmeta=vmeta,
            vidx=vidx,
            sig_abs_base=sig_abs_base,
            sig_orig_size=bitstream_len,
            height=height,
            width=width,
        )
        # Estimate in-memory footprint (slotted VideoFrameEntry ~80B + list/tuple overhead)
        est_bytes = 512 + len(vidx.entries) * 96
        with self._cache_lock:
            if not self._closed:
                self._video_index_cache.put(cache_key, track, est_bytes)
        return track

    def read_video_frames(
        self,
        episode_id: str,
        cam: str,
        indices: Sequence[int],
        *,
        coalesce_gap_bytes: int = 4096,
        use_decoder_pool: bool = True,
        decoder_threads: Optional[int] = None,
    ) -> np.ndarray:
        """Seek-only GOP video frame reader inside a ``.wpack`` (§4.3 step 4).

        Cold first access for ``(episode_id, cam)`` issues:
          - 1 Range-GET for the inner ``header_bytes``
          - Coalesced Range-GET(s) for ``meta/channels`` + ``index/<cam>``
          - Exactly **1** Range-GET per minimal enclosing GOP in ``signal/<cam>``.

        Warm repeat accesses reuse the bounded LRU metadata & WVID cache and
        issue ONLY **1** Range-GET per enclosing GOP (0 Range-GETs when ``indices``
        is empty).
        """
        if self._closed:
            raise ValueError("WPackReader is closed")
        if coalesce_gap_bytes < 0:
            raise ValueError(
                f"coalesce_gap_bytes must be >= 0, got {coalesce_gap_bytes}"
            )

        # Strictly validate & materialize indices upfront (rejecting bool/float).
        req: List[int] = []
        for q in indices:
            if not isinstance(q, (int, np.integer)) or isinstance(q, bool):
                raise ValueError(f"Frame index must be an int, got {type(q).__name__}")
            req.append(int(q))

        meta = self.get_entry(episode_id)
        track = self._get_video_track_cached(meta, cam, coalesce_gap_bytes)

        H, W = track.height, track.width
        if not req:
            return np.empty((0, H, W, 3), dtype=np.uint8)

        gop_runs = track.vidx.minimal_gop_runs(req)
        entries = track.vidx.entries
        vmeta = track.vmeta

        decoded_by_idx: Dict[int, np.ndarray] = {}
        for kf, end_idx, gop_targets in gop_runs:
            start_byte = entries[kf].byte_offset
            end_byte = entries[end_idx].byte_offset + entries[end_idx].byte_len
            span_len = end_byte - start_byte
            # Issue ONLY 1 Range-GET for this enclosing GOP!
            gop_buf = _read_exact(
                self._reader,
                track.sig_abs_base + start_byte,
                span_len,
                f"video GOP [{kf}..{end_idx}]",
            )
            decoded_by_idx.update(
                _decode_gop_run(
                    vmeta.codec,
                    W,
                    H,
                    entries,
                    gop_buf,
                    kf,
                    end_idx,
                    gop_targets,
                    base_byte_offset=start_byte,
                    pix_fmt=vmeta.pix_fmt,
                    codec_config_b64=vmeta.codec_config_b64,
                    use_decoder_pool=use_decoder_pool,
                    decoder_threads=decoder_threads,
                )
            )

        out = np.empty((len(req), H, W, 3), dtype=np.uint8)
        for pos, q in enumerate(req):
            out[pos] = decoded_by_idx[q]
        return out

    def verify(self) -> List[str]:
        """Verify outer Shard v2 structure and every episode's cryptographic identity.

        Returns:
            List of human-readable error strings (empty list means all clean).
        """
        if self._closed:
            raise ValueError("WPackReader is closed")
        errors: List[str] = []

        if not is_canonical(self._raw_pack_index):
            errors.append(f"{PACK_INDEX_BLOCK}: payload is not canonical JSON")

        file_size = self._reader.size()
        ds_off = int(self._hdr["data_section_offset"])
        outer_by_name: Dict[str, Dict[str, Any]] = {}
        try:
            outer_prefix = _read_exact(self._reader, 0, ds_off, "outer header/index")
            idx_end = HEADER_SIZE + int(self._hdr["entry_count"]) * INDEX_ENTRY_SIZE
            st_off = int(self._hdr["string_table_offset"])
            outer_named = _parse_and_validate_entries(
                outer_prefix[HEADER_SIZE:idx_end],
                outer_prefix[st_off:ds_off],
                self._hdr,
                file_size,
            )
            if not outer_named or outer_named[0][0] != PACK_INDEX_BLOCK:
                errors.append("outer index: Entry[0] is not 'meta/pack_index'")
            for idx, ep_id in enumerate(self._ordered_ids):
                want_name = f"{PACK_EPISODE_PREFIX}{ep_id}"
                if 1 + idx >= len(outer_named):
                    errors.append(f"{ep_id}: missing outer index entry {want_name!r}")
                    continue
                got_name, got_entry = outer_named[1 + idx]
                outer_by_name[got_name] = got_entry
                if got_name != want_name:
                    errors.append(
                        f"{ep_id}: outer Entry[{1 + idx}] is {got_name!r}, expected {want_name!r}"
                    )
        except Exception as exc:
            errors.append(f"outer index: {exc}")

        # Check UTF-8 sort order of episode_ids
        for i in range(1, len(self._ordered_ids)):
            if self._ordered_ids[i - 1].encode("utf-8") >= self._ordered_ids[i].encode(
                "utf-8"
            ):
                errors.append(
                    f"pack_index: episode_ids not sorted by UTF-8 bytes at "
                    f"{self._ordered_ids[i - 1]!r} >= {self._ordered_ids[i]!r}"
                )

        for ep_id in self._ordered_ids:
            meta = self._entries_by_id[ep_id]
            want_outer_name = f"{PACK_EPISODE_PREFIX}{ep_id}"
            try:
                raw = self.read_raw_wshard(ep_id)
                if want_outer_name in outer_by_name:
                    oe = outer_by_name[want_outer_name]
                    if int(oe["flags"]) & BLOCK_FLAG_COMPRESSED:
                        errors.append(
                            f"{ep_id}: outer entry {want_outer_name!r} must not be compressed"
                        )
                    if int(oe["data_offset"]) != meta.offset or int(
                        oe["disk_size"]
                    ) != meta.size:
                        errors.append(
                            f"{ep_id}: outer entry offset/size mismatch with meta/pack_index"
                        )
                    actual_outer_crc = compute_crc32(raw)
                    if actual_outer_crc != int(oe["checksum"]):
                        errors.append(
                            f"{ep_id}: outer CRC32C mismatch "
                            f"(expected 0x{int(oe['checksum']):08x}, got 0x{actual_outer_crc:08x})"
                        )

                inner_hdr = _parse_and_validate_header(
                    raw[:HEADER_SIZE], len(raw), expected_role=ROLE_WSHARD
                )
                if int(inner_hdr["data_section_offset"]) != meta.header_bytes:
                    errors.append(
                        f"{ep_id}: inner data_section_offset "
                        f"({inner_hdr['data_section_offset']}) != header_bytes ({meta.header_bytes})"
                    )
                idx_end = HEADER_SIZE + int(inner_hdr["entry_count"]) * INDEX_ENTRY_SIZE
                st_off = int(inner_hdr["string_table_offset"])
                inner_ds = int(inner_hdr["data_section_offset"])
                inner_named = _parse_and_validate_entries(
                    raw[HEADER_SIZE:idx_end],
                    raw[st_off:inner_ds],
                    inner_hdr,
                    len(raw),
                )
                blocks: Dict[str, bytes] = {}
                for bname, bentry in inner_named:
                    boff = int(bentry["data_offset"])
                    bsz = int(bentry["disk_size"])
                    blocks[bname] = _decode_block_payload(
                        raw[boff : boff + bsz],
                        bentry,
                        bname,
                        inner_hdr["compression_default"],
                        int(inner_hdr["flags"]) | SHARD_FLAG_HAS_CHECKSUMS,
                    )

                if "meta/episode" not in blocks:
                    errors.append(f"{ep_id}: missing 'meta/episode' block")
                else:
                    inner_ep_doc = json.loads(blocks["meta/episode"].decode("utf-8"))
                    if inner_ep_doc.get("episode_id") != ep_id:
                        errors.append(
                            f"{ep_id}: embedded episode_id {inner_ep_doc.get('episode_id')!r} "
                            f"!= pack_index episode_id {ep_id!r}"
                        )

                if meta.identity:
                    _verify_identity_from_blocks(blocks, expected=meta.identity)
                elif IDENTITY_BLOCK in blocks:
                    errors.append(
                        f"{ep_id}: pack_index records empty identity, "
                        f"but embedded .wshard has {IDENTITY_BLOCK!r}"
                    )
            except Exception as exc:
                self._evict_episode_caches(ep_id)
                errors.append(f"{ep_id}: {exc}")

        if errors:
            self.clear_caches()
        return errors

    def close(self) -> None:
        if not self._closed:
            with self._cache_lock:
                self._closed = True
                self._inner_header_cache.clear()
                self._channels_meta_cache.clear()
                self._video_index_cache.clear()
            self._reader.close()

    def __enter__(self) -> "WPackReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "SHARD_ROLE_WPACK",
    "WPACK_SCHEMA",
    "WPACK_ALIGNMENT",
    "MAX_PACK_EPISODES",
    "MAX_PACK_INDEX_BYTES",
    "PACK_INDEX_BLOCK",
    "PackEpisodeEntry",
    "RangeReader",
    "FileRangeReader",
    "MmapRangeReader",
    "HttpRangeReader",
    "WPackWriter",
    "pack_wshards",
    "unpack_wpack",
    "WPackReader",
]
