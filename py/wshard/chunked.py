"""
Chunked episode support for W-SHARD (Gap 1).

Enables long-horizon episodes spanning multiple shard files.
Each chunk is a normal wshard file. A manifest shard (role=0x04) indexes
all chunks with URIs, SHA-256 hashes, identities, and timestep ranges.

Chunks written from one episode form a chain: each carries the identity of
the one before it in its own meta/provenance, so a missing or swapped chunk
is detectable without trusting the manifest that lists them. See
validate_chunk_chain.
"""

import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Iterator, List, Optional, Dict, Any

import numpy as np

from ._canonjson import canon_json, from_json_loose
from .types import Episode, Channel, Residual, Provenance
from .residual import (
    pack_residual_bits,
    unpack_residual_bits,
    pack_multidim_residual_bits,
    unpack_multidim_residual_bits,
    pack_multidim_residual_bitmask,
    unpack_multidim_residual_bitmask,
)
from .wshard import (
    save_wshard,
    load_wshard,
    episode_identity,
    episode_provenance,
    verify_identity,
    _read_blocks,
    _episode_from_blocks,
    _verify_identity_from_blocks,
    _parse_and_validate_header,
    _parse_and_validate_entries,
    _decode_block_payload,
    IDENTITY_BLOCK,
    MAGIC,
    VERSION,
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    DEFAULT_ALIGNMENT,
    SHARD_FLAG_HAS_CHECKSUMS,
)
from .compress import CompressionType, CompressionLevel

# Manifest shard role
ROLE_MANIFEST = 0x04


def _resolve_safe_chunk_path(base_dir: Path, uri: str) -> Path:
    """Resolve a manifest chunk URI strictly inside ``base_dir``.

    Rejects empty/dot URIs, absolute paths, ``..`` traversal segments, and
    symlinks whose resolved target escapes ``base_dir`` (or points to
    ``base_dir`` itself).
    """
    if not isinstance(uri, str) or not uri or uri in (".", "./") or "\x00" in uri:
        raise ValueError(f"Unsafe chunk URI in manifest: {uri!r}")
    p = Path(uri)
    if p.is_absolute() or ".." in p.parts or p == Path("."):
        raise ValueError(f"Unsafe chunk URI in manifest: {uri!r}")
    base_resolved = base_dir.resolve()
    resolved = (base_dir / p).resolve()
    if not resolved.is_relative_to(base_resolved) or resolved == base_resolved:
        raise ValueError(f"Unsafe chunk URI in manifest: {uri!r}")
    return resolved


class ChunkManifest:
    """Manifest describing all chunks of a chunked episode."""

    def __init__(self, episode_id: str, env_id: str = ""):
        self.episode_id = episode_id
        self.env_id = env_id
        self.chunks: List[Dict[str, Any]] = []
        self.total_timesteps: int = 0

    def add_chunk(
        self,
        chunk_index: int,
        uri: str,
        sha256: str,
        timestep_range: List[int],
        length_t: int,
        identity: str = "",
    ) -> None:
        """Add a chunk entry to the manifest.

        ``sha256`` is over the chunk file's bytes, so recompressing a chunk
        breaks it. ``identity`` is the chunk's ``episode_identity``, over its
        block contents, which survives that; readers prefer it when present.
        """
        self.chunks.append(
            {
                "chunk_index": chunk_index,
                "uri": uri,
                "sha256": sha256,
                "identity": identity,
                "timestep_range": timestep_range,
                "length_T": length_t,
            }
        )
        self.total_timesteps += length_t

    def to_json(self) -> bytes:
        """Serialize the manifest as glyph canonical JSON.

        Canonical rather than pretty-printed: the manifest is the root of the
        chunk chain, so sha256 of these bytes is its fingerprint, and that only
        means anything if two producers of the same manifest emit the same
        bytes. Key order and number rendering are the canon's, not dict order.
        """
        manifest = {
            "episode_id": self.episode_id,
            "env_id": self.env_id,
            "total_chunks": len(self.chunks),
            "total_timesteps": self.total_timesteps,
            "chunks": self.chunks,
        }
        return canon_json(from_json_loose(manifest)).encode("utf-8")

    @classmethod
    def from_json(cls, data: bytes) -> "ChunkManifest":
        """Deserialize manifest from JSON bytes."""
        obj = json.loads(data.decode("utf-8"))
        manifest = cls(
            episode_id=obj["episode_id"],
            env_id=obj.get("env_id", ""),
        )
        manifest.total_timesteps = obj.get("total_timesteps", 0)
        manifest.chunks = obj.get("chunks", [])
        return manifest


class ChunkedEpisodeWriter:
    """
    Writes a long episode as multiple chunk files plus a manifest.

    Usage:
        writer = ChunkedEpisodeWriter("output/", "ep_001", chunk_size_t=10000)
        for chunk_ep in chunk_episodes:
            writer.write_chunk(chunk_ep)
        writer.finalize_manifest()
    """

    def __init__(
        self,
        base_path: str,
        episode_id: str,
        chunk_size_t: int = 10000,
        env_id: str = "",
        compression: CompressionType = CompressionType.NONE,
        compression_level: CompressionLevel = CompressionLevel.DEFAULT,
    ):
        self.base_path = Path(base_path).expanduser()
        self.episode_id = episode_id
        self.chunk_size_t = chunk_size_t
        self.compression = compression
        self.compression_level = compression_level
        self.manifest = ChunkManifest(episode_id, env_id)
        self._chunk_count = 0
        # Identity of the last chunk written, which the next one links back to.
        # Follows write order, not chunk_index: a caller writing chunks out of
        # order gets a chain in the order it wrote them.
        self._prev_identity = ""

        self.base_path.mkdir(parents=True, exist_ok=True)

    def _chunk_filename(self, chunk_index: int) -> str:
        return f"{self.episode_id}_chunk_{chunk_index:04d}.wshard"

    def write_chunk(
        self, episode_slice: Episode, chunk_index: Optional[int] = None
    ) -> Path:
        """
        Write one chunk file.

        Args:
            episode_slice: Episode containing this chunk's data
            chunk_index: Explicit index, or auto-incremented

        Returns:
            Path to the written chunk file
        """
        if chunk_index is None:
            chunk_index = self._chunk_count

        # Set chunk metadata on the episode
        episode_slice.chunk_index = chunk_index

        # Compute timestep range before sealing so unprov chunks carry {first_seq, last_seq}.
        global_start = chunk_index * self.chunk_size_t
        timestep_range = [global_start, global_start + episode_slice.length - 1]
        if episode_slice.timestep_range is not None:
            timestep_range = episode_slice.timestep_range

        # Link this chunk to the previous one before writing: prev_identity is
        # inside meta/provenance, which meta/identity commits to, so it has to
        # be right at save time -- it cannot be patched in afterwards without
        # invalidating the chunk's own identity. Always attach {first_seq, last_seq}
        # provenance when none was supplied (including chunk 0), matching Go's
        # ChunkedEpisodeWriter.WriteChunk so Python and Go produce bit-exact
        # chunk 0..K identities.
        prov = episode_slice.provenance
        if prov is None:
            episode_slice.provenance = Provenance(
                first_seq=int(timestep_range[0]),
                last_seq=int(timestep_range[1]),
                prev_identity=self._prev_identity,
            )
        elif self._prev_identity and not prov.prev_identity:
            episode_slice.provenance = replace(prov, prev_identity=self._prev_identity)

        filename = self._chunk_filename(chunk_index)
        chunk_path = self.base_path / filename

        save_wshard(episode_slice, chunk_path, self.compression, self.compression_level)

        # Compute SHA-256
        with open(chunk_path, "rb") as f:
            sha256 = hashlib.sha256(f.read()).hexdigest()

        identity = episode_identity(chunk_path)
        self._prev_identity = identity

        self.manifest.add_chunk(
            chunk_index=chunk_index,
            uri=filename,
            sha256=sha256,
            timestep_range=timestep_range,
            length_t=episode_slice.length,
            identity=identity,
        )

        self._chunk_count = max(self._chunk_count, chunk_index + 1)
        return chunk_path

    def write_episode_chunked(self, episode: Episode) -> List[Path]:
        """
        Split a full episode into chunks and write all of them.

        Args:
            episode: Full episode to split

        Returns:
            List of chunk file paths
        """
        T = episode.length
        total_chunks = (T + self.chunk_size_t - 1) // self.chunk_size_t
        paths = []

        for ci in range(total_chunks):
            start_t = ci * self.chunk_size_t
            end_t = min(start_t + self.chunk_size_t, T)
            chunk_len = end_t - start_t

            chunk_ep = Episode(
                id=episode.id,
                env_id=episode.env_id,
                length=chunk_len,
                timebase=episode.timebase,
                chunk_index=ci,
                total_chunks=total_chunks,
                timestep_range=[start_t, end_t - 1],
            )

            if episode.provenance is not None:
                base = episode.provenance
                chunk_ep.provenance = replace(
                    base,
                    first_seq=base.first_seq + start_t,
                    last_seq=base.first_seq + end_t - 1,
                    # Only the first chunk starts where the episode started, and
                    # only the last one ends where it ended. The states either
                    # side of an interior cut are not known here, and "" is the
                    # encoding for "unknown" -- better than repeating a
                    # fingerprint that describes a different point in the run.
                    start_state=base.start_state if ci == 0 else "",
                    end_state=base.end_state if ci == total_chunks - 1 else "",
                    # Preserve episode's prev_identity on chunk 0 (cross-episode chain);
                    # subsequent chunks are filled by write_chunk.
                    prev_identity=base.prev_identity if ci == 0 else "",
                )

            # Slice observations
            for name, ch in episode.observations.items():
                chunk_ep.observations[name] = Channel(
                    name=ch.name,
                    dtype=ch.dtype,
                    shape=ch.shape,
                    data=ch.data[start_t:end_t].copy(),
                    semantics=ch.semantics,
                    modality=ch.modality,
                    sampling_rate_hz=ch.sampling_rate_hz,
                    content_type=ch.content_type,
                )

            # Slice actions
            for name, ch in episode.actions.items():
                chunk_ep.actions[name] = Channel(
                    name=ch.name,
                    dtype=ch.dtype,
                    shape=list(ch.shape),
                    data=ch.data[start_t:end_t].copy(),
                    semantics=ch.semantics,
                    modality=ch.modality,
                    sampling_rate_hz=ch.sampling_rate_hz,
                    content_type=ch.content_type,
                )

            # Slice rewards
            if episode.rewards is not None:
                chunk_ep.rewards = Channel(
                    name=episode.rewards.name,
                    dtype=episode.rewards.dtype,
                    shape=list(episode.rewards.shape),
                    data=episode.rewards.data[start_t:end_t].copy(),
                )

            # Slice terminations
            if episode.terminations is not None:
                chunk_ep.terminations = Channel(
                    name=episode.terminations.name,
                    dtype=episode.terminations.dtype,
                    shape=list(episode.terminations.shape),
                    data=episode.terminations.data[start_t:end_t].copy(),
                )

            # Slice truncations
            if episode.truncations is not None:
                chunk_ep.truncations = Channel(
                    name=episode.truncations.name,
                    dtype=episode.truncations.dtype,
                    shape=list(episode.truncations.shape),
                    data=episode.truncations.data[start_t:end_t].copy(),
                )

            # Slice omens
            for ch_id, models in episode.omens.items():
                chunk_ep.omens[ch_id] = {}
                for model_id, ch in models.items():
                    chunk_ep.omens[ch_id][model_id] = Channel(
                        name=ch.name,
                        dtype=ch.dtype,
                        shape=list(ch.shape),
                        data=ch.data[start_t:end_t].copy(),
                        semantics=ch.semantics,
                        modality=ch.modality,
                        sampling_rate_hz=ch.sampling_rate_hz,
                        content_type=ch.content_type,
                    )

            # Slice uncerts
            for ch_id, models in episode.uncerts.items():
                chunk_ep.uncerts[ch_id] = {}
                for model_id, types in models.items():
                    chunk_ep.uncerts[ch_id][model_id] = {}
                    for utype, ch in types.items():
                        chunk_ep.uncerts[ch_id][model_id][utype] = Channel(
                            name=ch.name,
                            dtype=ch.dtype,
                            shape=list(ch.shape),
                            data=ch.data[start_t:end_t].copy(),
                            semantics=ch.semantics,
                            modality=ch.modality,
                            sampling_rate_hz=ch.sampling_rate_hz,
                            content_type=ch.content_type,
                        )

            # Slice residuals
            for ch_id, res in episode.residuals.items():
                chunk_ep.residuals[ch_id] = _slice_residual(
                    res, episode, start_t, end_t
                )

            paths.append(self.write_chunk(chunk_ep, ci))

        return paths

    def finalize_manifest(self) -> Path:
        """
        Write the manifest shard file.

        Returns:
            Path to the manifest file
        """
        # Update total_chunks on all chunks
        total = len(self.manifest.chunks)
        for chunk in self.manifest.chunks:
            chunk["total_chunks"] = total

        manifest_path = self.base_path / f"{self.episode_id}_manifest.wshard"
        manifest_data = self.manifest.to_json()

        # Write a minimal shard v2 file with role=0x04 containing the manifest JSON
        _write_manifest_shard(manifest_path, manifest_data)

        return manifest_path


class ChunkedEpisodeReader:
    """
    Reads a chunked episode from a manifest shard.

    Usage:
        reader = ChunkedEpisodeReader("output/ep_001_manifest.wshard")
        for chunk_ep in reader.iter_chunks():
            process(chunk_ep)
    """

    def __init__(self, manifest_path: str):
        self.manifest_path = Path(manifest_path).expanduser()
        self.base_dir = self.manifest_path.parent
        self.manifest: Optional[ChunkManifest] = None

    def load_manifest(self) -> ChunkManifest:
        """Load and parse the manifest shard with full header, bounds, and CRC32C checks."""
        data = self.manifest_path.read_bytes()
        file_size = len(data)

        hdr = _parse_and_validate_header(
            data[:HEADER_SIZE], file_size, expected_role=ROLE_MANIFEST
        )
        if hdr["entry_count"] < 1:
            raise ValueError("Manifest has no entries")

        idx_end = HEADER_SIZE + hdr["entry_count"] * INDEX_ENTRY_SIZE
        st = data[hdr["string_table_offset"] : hdr["data_section_offset"]]
        named = _parse_and_validate_entries(data[HEADER_SIZE:idx_end], st, hdr, file_size)

        name, entry = named[0]
        block_offset = int(entry["data_offset"])
        disk_size = int(entry["disk_size"])
        manifest_json = _decode_block_payload(
            data[block_offset : block_offset + disk_size],
            entry,
            name,
            hdr["compression_default"],
            hdr["flags"],
        )
        self.manifest = ChunkManifest.from_json(manifest_json)
        return self.manifest

    def _resolve_chunk_path(self, uri: str) -> Path:
        return _resolve_safe_chunk_path(self.base_dir, uri)

    def _load_chunk_entry(self, chunk_info: Dict[str, Any], verify: bool) -> Episode:
        """Load one chunk entry, reading and verifying from disk in a single pass."""
        chunk_path = self._resolve_chunk_path(chunk_info["uri"])
        if not verify:
            return load_wshard(chunk_path)

        raw = chunk_path.read_bytes()
        expected_identity = chunk_info.get("identity")
        expected_sha = chunk_info.get("sha256")

        if expected_identity:
            blocks = _read_blocks(raw)
            actual_identity = _verify_identity_from_blocks(blocks)
            if actual_identity != expected_identity:
                raise ValueError(
                    f"identity mismatch for chunk {chunk_info['chunk_index']}: "
                    f"expected {expected_identity}, got {actual_identity}"
                )
            return _episode_from_blocks(blocks)

        if expected_sha:
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for chunk {chunk_info['chunk_index']}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        blocks = _read_blocks(raw)
        if IDENTITY_BLOCK in blocks:
            _verify_identity_from_blocks(blocks)
        return _episode_from_blocks(blocks)

    def iter_chunks(self, verify: bool = True) -> Iterator[Episode]:
        """Iterate over chunks, loading (and verifying) each in a single read."""
        if self.manifest is None:
            self.load_manifest()

        for chunk_info in sorted(self.manifest.chunks, key=lambda c: c["chunk_index"]):
            yield self._load_chunk_entry(chunk_info, verify=verify)

    def load_chunk(self, chunk_index: int, verify: bool = True) -> Episode:
        """Load a specific chunk by index (verifying identity by default)."""
        if self.manifest is None:
            self.load_manifest()

        for chunk_info in self.manifest.chunks:
            if chunk_info["chunk_index"] == chunk_index:
                return self._load_chunk_entry(chunk_info, verify=verify)

        raise ValueError(f"Chunk {chunk_index} not found in manifest")

    @property
    def total_timesteps(self) -> int:
        if self.manifest is None:
            self.load_manifest()
        return self.manifest.total_timesteps

    @property
    def num_chunks(self) -> int:
        if self.manifest is None:
            self.load_manifest()
        return len(self.manifest.chunks)


def validate_chunk_continuity(manifest: ChunkManifest) -> None:
    """
    Validate continuity of chunks in a manifest.

    Checks:
    - No gaps or duplicates in chunk_index sequence
    - Contiguous timestep_range between adjacent chunks
    - Sum of length_T matches total_timesteps

    Raises:
        ValueError: If any continuity check fails
    """
    if not manifest.chunks:
        return

    sorted_chunks = sorted(manifest.chunks, key=lambda c: c["chunk_index"])

    # Check for gaps/duplicates in chunk_index
    indices = [c["chunk_index"] for c in sorted_chunks]
    expected = list(range(len(sorted_chunks)))
    if indices != expected:
        raise ValueError(
            f"Chunk index sequence has gaps or duplicates: {indices}, expected {expected}"
        )

    # Check contiguous timestep_range
    for i in range(1, len(sorted_chunks)):
        prev = sorted_chunks[i - 1]
        curr = sorted_chunks[i]
        prev_range = prev.get("timestep_range")
        curr_range = curr.get("timestep_range")
        if prev_range and curr_range:
            if curr_range[0] != prev_range[1] + 1:
                raise ValueError(
                    f"Timestep gap between chunk {prev['chunk_index']} "
                    f"(ends {prev_range[1]}) and chunk {curr['chunk_index']} "
                    f"(starts {curr_range[0]})"
                )

    # Check total length
    total_len = sum(c.get("length_T", 0) for c in sorted_chunks)
    if total_len != manifest.total_timesteps:
        raise ValueError(
            f"Sum of chunk lengths ({total_len}) != total_timesteps ({manifest.total_timesteps})"
        )


def _slice_residual(
    res: Residual, episode: Episode, start_t: int, end_t: int
) -> Residual:
    """Slice a Residual across [start_t, end_t) while preserving its packing layout."""
    T = episode.length
    raw = res.data
    bytes_per_dim = (T + 7) // 8

    # Infer channel dimensionality D if available
    dim: Optional[int] = None
    ch = episode.observations.get(res.channel_id)
    if ch is not None:
        dim = int(np.prod(ch.shape)) if ch.shape else 1

    def _is_bitmask_layout(buf: bytes, d_count: int) -> bool:
        if d_count <= 0 or len(buf) != d_count * (4 + bytes_per_dim):
            return False
        for idx in range(d_count):
            seg_len = struct.unpack_from("<I", buf, idx * (4 + bytes_per_dim))[0]
            if seg_len != bytes_per_dim:
                return False
        return True

    sliced_data: bytes
    if len(raw) == 0:
        sliced_data = b""
    elif len(raw) == bytes_per_dim and (dim is None or dim == 1):
        arr = unpack_residual_bits(raw, T)
        sliced_data = pack_residual_bits(arr[start_t:end_t])
    elif dim is not None and _is_bitmask_layout(raw, dim):
        arr2d = unpack_multidim_residual_bitmask(raw, T, dim)
        sliced_data = pack_multidim_residual_bitmask(arr2d[start_t:end_t, :])
    elif dim is not None and dim > 1 and len(raw) == dim * bytes_per_dim:
        arr2d = unpack_multidim_residual_bits(raw, T, dim)
        sliced_data = pack_multidim_residual_bits(arr2d[start_t:end_t, :])
    elif (4 + bytes_per_dim) > 0 and len(raw) % (4 + bytes_per_dim) == 0 and _is_bitmask_layout(
        raw, len(raw) // (4 + bytes_per_dim)
    ):
        inferred_d = len(raw) // (4 + bytes_per_dim)
        arr2d = unpack_multidim_residual_bitmask(raw, T, inferred_d)
        sliced_data = pack_multidim_residual_bitmask(arr2d[start_t:end_t, :])
    elif bytes_per_dim > 0 and len(raw) % bytes_per_dim == 0:
        inferred_d = len(raw) // bytes_per_dim
        if inferred_d == 1:
            arr = unpack_residual_bits(raw, T)
            sliced_data = pack_residual_bits(arr[start_t:end_t])
        else:
            arr2d = unpack_multidim_residual_bits(raw, T, inferred_d)
            sliced_data = pack_multidim_residual_bits(arr2d[start_t:end_t, :])
    else:
        sliced_data = raw

    sliced_mask = res.mask[start_t:end_t] if (res.mask is not None and len(res.mask) == T) else res.mask
    return Residual(
        channel_id=res.channel_id,
        type=res.type,
        data=sliced_data,
        scales=list(res.scales) if res.scales is not None else None,
        mask=sliced_mask,
    )


def validate_chunk_chain(manifest: ChunkManifest, base_dir: str) -> None:
    """
    Cryptographically validate that every chunk is intact on disk and links
    back to the exact verified identity of the chunk before it.

    ALWAYS computes ``verify_identity(chunk_path)`` on disk (never trusting
    ``entry.get("identity")`` from the manifest) and FAILS CLOSED if:
      - any chunk fails on-disk ``verify_identity`` (tampered payload/bit rot)
      - the manifest's recorded ``identity`` disagrees with the verified on-disk identity
      - any non-first chunk has ``meta/provenance`` missing (``None``)
      - any non-first chunk's ``prev_identity`` does not equal the verified
        identity of the preceding chunk.

    Raises:
        ValueError: naming the first chunk that breaks verification or chain linkage.
    """
    prev_identity = ""
    base = Path(base_dir).expanduser()
    for i, entry in enumerate(
        sorted(manifest.chunks, key=lambda c: c["chunk_index"])
    ):
        uri = entry["uri"]
        chunk_path = _resolve_safe_chunk_path(base, uri)

        # Always verify full cryptographic identity on disk — never trust manifest.
        actual_identity = verify_identity(chunk_path)

        prov = episode_provenance(chunk_path)
        if i > 0:
            if prov is None:
                raise ValueError(
                    f"chunk {entry['chunk_index']} has no meta/provenance; "
                    f"cannot verify chain link to {prev_identity}"
                )
            if prov.prev_identity != prev_identity:
                raise ValueError(
                    f"chunk {entry['chunk_index']} links to "
                    f"{prov.prev_identity or '<nothing>'}, but the chunk before it "
                    f"is {prev_identity}"
                )

        manifest_identity = entry.get("identity")
        if manifest_identity and manifest_identity != actual_identity:
            raise ValueError(
                f"chunk {entry['chunk_index']} identity mismatch: "
                f"manifest claims {manifest_identity}, disk verified {actual_identity}"
            )

        prev_identity = actual_identity


def _write_manifest_shard(path: Path, manifest_json: bytes) -> None:
    """Write a minimal shard v2 file with role=0x04 containing manifest JSON."""
    import crc32c
    import xxhash

    block_name = b"meta/manifest"
    name_len = len(block_name)

    # Layout: header + 1 index entry + string table + padding + data
    index_size = INDEX_ENTRY_SIZE
    string_table_offset = HEADER_SIZE + index_size
    data_section_offset = string_table_offset + name_len
    # Align data section
    padding = (
        DEFAULT_ALIGNMENT - (data_section_offset % DEFAULT_ALIGNMENT)
    ) % DEFAULT_ALIGNMENT
    data_section_offset += padding
    total_size = data_section_offset + len(manifest_json)

    # Header
    header = bytearray(HEADER_SIZE)
    header[0:4] = MAGIC
    header[4] = VERSION
    header[5] = ROLE_MANIFEST
    struct.pack_into("<H", header, 6, SHARD_FLAG_HAS_CHECKSUMS)  # flags
    header[8] = DEFAULT_ALIGNMENT
    header[9] = 0  # no compression
    struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", header, 12, 1)  # entry count
    struct.pack_into("<Q", header, 16, string_table_offset)
    struct.pack_into("<Q", header, 24, data_section_offset)
    struct.pack_into("<Q", header, 32, 0)  # schema offset
    struct.pack_into("<Q", header, 40, total_size)

    # Index entry — xxHash64 + CRC32C (matching Go)
    h = xxhash.xxh64(b"meta/manifest").intdigest()
    checksum = crc32c.crc32c(manifest_json)

    entry = bytearray(INDEX_ENTRY_SIZE)
    struct.pack_into("<Q", entry, 0, h)
    struct.pack_into("<I", entry, 8, 0)  # name offset
    struct.pack_into("<H", entry, 12, name_len)
    struct.pack_into("<H", entry, 14, 0)  # flags
    struct.pack_into("<Q", entry, 16, data_section_offset)
    struct.pack_into("<Q", entry, 24, len(manifest_json))
    struct.pack_into("<Q", entry, 32, len(manifest_json))
    struct.pack_into("<I", entry, 40, checksum)

    # Assemble
    result = bytearray()
    result.extend(header)
    result.extend(entry)
    result.extend(block_name)
    result.extend(b"\x00" * padding)
    result.extend(manifest_json)

    path.write_bytes(bytes(result))
