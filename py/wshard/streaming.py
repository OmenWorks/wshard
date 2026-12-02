"""
Streaming append-only episode writer for W-SHARD (Gap 4).

Enables incremental episode building for online learning. Episodes
build incrementally as the agent acts. Uses a reserve-write-finalize
pattern: header space is reserved upfront, data is written forward,
and the header is finalized with a seek-back at the end. end_episode seals
the file with meta/identity, and meta/provenance when given one, so a
streamed episode carries the same guarantees a batch-written one does.

There is no periodic flush. A block's index entry is a single (offset, size)
extent, so writing a block more than once interleaves it with its neighbours on
disk while its extent grows over their bytes -- the byte count still comes out
right, so T infers correctly, the reshape succeeds and CRC passes while the
values are a neighbouring channel's. flush_interval is therefore rejected
rather than accepted-and-ignored; Go and TypeScript match.
"""

import hashlib
import io
import json
import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np
import xxhash

from .types import (
    Episode,
    Channel,
    DType,
    TimebaseSpec,
    TimebaseType,
    Modality,
    Provenance,
)
from .wshard import (
    MAGIC,
    VERSION,
    ROLE_WSHARD,
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    DEFAULT_ALIGNMENT,
    SHARD_FLAG_HAS_CHECKSUMS,
    IDENTITY_BLOCK,
    PROVENANCE_BLOCK,
    WSHARD_VERSION,
    compute_crc32,
    _identity_block_from_leaves,
    _meta_block,
    _provenance_block,
    _timebase_meta,
)
from .compress import (
    CompressionType,
    CompressionLevel,
    Compressor,
    compression_byte,
    should_compress,
    BLOCK_FLAG_COMPRESSED,
    BLOCK_FLAG_ZSTD,
    BLOCK_FLAG_LZ4,
)

# Header flag indicating streaming/incomplete file
FLAG_STREAMING = 0x0040

# Default buffer size before flush


class ChannelDef:
    """Channel definition for validation during streaming."""

    def __init__(
        self,
        name: str,
        dtype: DType,
        shape: List[int],
        modality: Optional[Modality] = None,
    ):
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.modality = modality

    @property
    def element_size(self) -> int:
        """Bytes per timestep for this channel."""
        dim = 1
        for s in self.shape:
            dim *= s
        return dim * self.dtype.size if dim > 0 else self.dtype.size


class WShardStreamWriter:
    """
    Append-only episode writer for online learning.

    Usage:
        writer = WShardStreamWriter("episode.wshard", "ep_001", channel_defs)
        writer.begin_episode(env_id="CartPole-v1")

        for t, obs in enumerate(agent_loop):
            writer.write_timestep(
                t=t,
                observations={"state": obs},
                actions={"ctrl": action},
                reward=reward,
                done=(t == last_t),
            )

        writer.end_episode()
    """

    def __init__(
        self,
        path: Union[str, Path],
        episode_id: str,
        channel_defs: List[ChannelDef],
        max_timesteps: int = 100000,
        compression: CompressionType = CompressionType.NONE,
        compression_level: CompressionLevel = CompressionLevel.DEFAULT,
        flush_interval: Optional[int] = None,
    ):
        self.path = Path(path)
        self.episode_id = episode_id
        self.channel_defs = {cd.name: cd for cd in channel_defs}
        self.max_timesteps = max_timesteps
        self.compression = compression
        self.compression_level = compression_level
        if flush_interval is not None:
            raise ValueError(
                "flush_interval is not supported: a block index entry is a "
                "single (offset, size) extent, so each block is written "
                "exactly once, at end_episode(). For crash-durable collection "
                "write chunk files instead (ChunkedEpisodeWriter)."
            )

        # State
        self._file = None
        self._started = False
        self._finalized = False
        self._timestep_count = 0
        self._env_id = ""
        self._timebase = TimebaseSpec()

        # Buffered data per block
        self._buffers: Dict[str, bytearray] = {}
        self._buffered_count = 0

        # Track written block positions for finalization
        self._block_positions: Dict[str, Dict[str, Any]] = {}

        # Compressor and explicit per-block codec flag bit
        self._compressor = None
        self._comp_type_flag = 0
        if compression != CompressionType.NONE:
            self._compressor = Compressor(compression, compression_level)
            if compression == CompressionType.ZSTD:
                self._comp_type_flag = BLOCK_FLAG_ZSTD
            elif compression == CompressionType.LZ4:
                self._comp_type_flag = BLOCK_FLAG_LZ4

    def begin_episode(
        self,
        env_id: str = "",
        timebase: Optional[TimebaseSpec] = None,
    ) -> None:
        """
        Begin a new streaming episode.

        Reserves space for header and index, then starts writing data.
        """
        if self._started:
            raise RuntimeError("Episode already started")

        self._env_id = env_id
        if timebase:
            self._timebase = timebase
        self._started = True

        # Estimate max blocks: 5 meta (wshard, episode, channels, provenance,
        # identity) + time + reward + done + channels + actions
        max_blocks = 5 + 1 + 1 + 1 + len(self.channel_defs) + len(self.channel_defs)
        reserved_index_size = max_blocks * INDEX_ENTRY_SIZE

        # String table estimate
        string_table_estimate = (
            sum(
                len(f"signal/{name}".encode("utf-8"))
                + len(f"action/{name}".encode("utf-8"))
                for name in self.channel_defs
            )
            + 200
        )  # meta blocks + reward + done + time

        # Calculate reserved header space
        self._reserved_size = HEADER_SIZE + reserved_index_size + string_table_estimate
        self._reserved_size = _align(self._reserved_size, DEFAULT_ALIGNMENT)

        # Validate reserved space can fit expected index
        # Each channel produces signal + action blocks, plus meta/reward/done/time
        min_blocks = 5 + 1 + 1 + 1 + len(self.channel_defs) * 2
        min_header_space = HEADER_SIZE + min_blocks * INDEX_ENTRY_SIZE
        if self._reserved_size < min_header_space:
            raise RuntimeError(
                f"Reserved space {self._reserved_size} too small for {min_blocks} blocks "
                f"(need at least {min_header_space})"
            )

        # Write to .partial file, atomic rename on finalize
        self._partial_path = Path(str(self.path) + ".partial")
        self._file = open(self._partial_path, "w+b")
        self._file.write(b"\x00" * self._reserved_size)
        self._data_start = self._reserved_size

        # Initialize buffers
        for name in self.channel_defs:
            self._buffers[f"signal/{name}"] = bytearray()
            self._buffers[f"action/{name}"] = bytearray()
        self._buffers["reward"] = bytearray()
        self._buffers["done"] = bytearray()
        self._buffers["time/ticks"] = bytearray()

    def write_timestep(
        self,
        t: int,
        observations: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        reward: float,
        done: bool,
    ) -> None:
        """
        Write a single timestep.

        Args:
            t: Timestep index
            observations: Dict of channel_name -> observation array
            actions: Dict of channel_name -> action array
            reward: Scalar reward
            done: Episode termination flag

        Raises:
            ValueError: If shapes don't match channel_defs
        """
        if not self._started:
            raise RuntimeError("Call begin_episode() first")
        if self._finalized:
            raise RuntimeError("Episode already finalized")
        if self._timestep_count >= self.max_timesteps:
            raise RuntimeError(f"Max timesteps ({self.max_timesteps}) exceeded")

        # Validate and buffer observations
        for name, data in observations.items():
            if name not in self.channel_defs:
                raise ValueError(f"Unknown channel: {name}")
            ch_def = self.channel_defs[name]
            expected_shape = ch_def.shape
            arr = np.asarray(data)
            if expected_shape and list(arr.shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {expected_shape}, got {list(arr.shape)}"
                )
            self._buffers[f"signal/{name}"].extend(
                arr.astype(ch_def.dtype.numpy_dtype).tobytes()
            )

        # Validate and buffer actions
        for name, data in actions.items():
            if name not in self.channel_defs:
                raise ValueError(f"Unknown action channel: {name}")
            ch_def = self.channel_defs[name]
            expected_shape = ch_def.shape
            arr = np.asarray(data)
            if expected_shape and list(arr.shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for action {name}: expected {expected_shape}, got {list(arr.shape)}"
                )
            self._buffers[f"action/{name}"].extend(
                arr.astype(ch_def.dtype.numpy_dtype).tobytes()
            )

        # Buffer reward and done
        self._buffers["reward"].extend(np.float32(reward).tobytes())
        self._buffers["done"].extend(np.uint8(1 if done else 0).tobytes())

        # Buffer time tick
        self._buffers["time/ticks"].extend(np.int32(t).tobytes())

        self._timestep_count += 1
        self._buffered_count += 1

    def _flush_buffers(self) -> None:
        """Write every buffered block out, once, at end_episode.

        Called from end_episode only. It must stay that way: the index
        describes each block as a single (start_offset, disk_size) extent, but
        a flush appends every non-empty block in turn, so flushing twice
        interleaves the channels on disk while each block's extent keeps
        growing over its neighbours' bytes. The byte count still comes out
        right, so T infers, the reshape succeeds and CRC passes -- the values
        are simply another channel's. Go's writer has the same shape and never
        reads its flush interval either.

        ponytail: the episode buffers whole in RAM, bounded by max_timesteps.
        Episodes too long for that want chunked.py's chunk files + manifest,
        which is the real incremental-durability path.
        """
        if not self._file or self._buffered_count == 0:
            return

        for block_name, buf in self._buffers.items():
            if len(buf) == 0:
                continue

            payload = bytes(buf)
            disk_data = payload
            flags = 0
            if self._compressor and should_compress(block_name, payload):
                compressed = self._compressor.compress(payload)
                if len(compressed) < len(payload):
                    disk_data = compressed
                    flags = BLOCK_FLAG_COMPRESSED | self._comp_type_flag

            # 32-byte align EVERY data block
            pos = self._file.tell()
            padding = (
                DEFAULT_ALIGNMENT - (pos % DEFAULT_ALIGNMENT)
            ) % DEFAULT_ALIGNMENT
            if padding > 0:
                self._file.write(b"\x00" * padding)
                pos += padding

            self._block_positions[block_name] = {
                "start_offset": pos,
                "total_written": len(disk_data),
                "orig_size": len(payload),
                "flags": flags,
                # Checksum the logical payload, matching the batch encoder and
                # what the loader verifies after decompression.
                "checksum": compute_crc32(payload),
                # Identity leaf, hashed here because the payload is dropped on
                # the next line and end_episode needs it to seal the file.
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            self._file.write(disk_data)
            buf.clear()

        self._file.flush()
        self._buffered_count = 0

    def _write_meta_block(self, block_name: str, block_data: bytes) -> None:
        """Compress if it helps, align, append, and record the block's extent."""
        pos = self._file.tell()

        disk_data = block_data
        flags = 0
        if self._compressor and should_compress(block_name, block_data):
            compressed = self._compressor.compress(block_data)
            if len(compressed) < len(block_data):
                disk_data = compressed
                flags = BLOCK_FLAG_COMPRESSED | self._comp_type_flag

        # Align
        padding = (DEFAULT_ALIGNMENT - (pos % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
        if padding > 0:
            self._file.write(b"\x00" * padding)
            pos += padding

        self._file.write(disk_data)
        self._block_positions[block_name] = {
            "start_offset": pos,
            "total_written": len(disk_data),
            "orig_size": len(block_data),
            "flags": flags,
            # Logical bytes, not disk bytes: the loader checksums after
            # decompressing, so hashing disk_data fails every compressed block.
            "checksum": compute_crc32(block_data),
            # Identity leaf, also over logical bytes, so compression and
            # alignment cannot change a file's identity.
            "sha256": hashlib.sha256(block_data).hexdigest(),
        }

    def end_episode(self, provenance: Optional[Provenance] = None) -> int:
        """
        Finalize the episode.

        Flushes remaining data, writes metadata blocks, seals the file with
        ``meta/identity``, then seeks back to write the real header and index.

        Args:
            provenance: optional run provenance for this episode. Taken here
                rather than at construction because ``end_state`` and
                ``last_seq`` are only knowable once the episode has ended.
                Written before ``meta/identity``, so the identity commits to it.

        Returns:
            Total bytes written
        """
        if not self._started:
            raise RuntimeError("Call begin_episode() first")
        if self._finalized:
            raise RuntimeError("Already finalized")

        # Flush remaining buffer
        self._flush_buffers()

        # Build metadata blocks and write them at current position
        for block_name, block_data in self._build_metadata().items():
            self._write_meta_block(block_name, block_data)

        if provenance is not None:
            self._write_meta_block(PROVENANCE_BLOCK, _provenance_block(provenance))

        # Written last, over every block that now exists, so a streamed file
        # gets the same identity a batch-written one of the same content would.
        self._write_meta_block(
            IDENTITY_BLOCK,
            _identity_block_from_leaves(
                {n: bp["sha256"] for n, bp in self._block_positions.items()}
            ),
        )

        total_size = self._file.tell()

        # Now build the real header + index + string table.
        # Ordered by offset, not by name: blocks are written in buffer order
        # and the meta blocks land last, so name order puts the index entries
        # out of ascending-offset order and Go rejects the file outright
        # ("index corrupt: ... not monotonic"). Lookup is by name hash, so the
        # entry order is free to follow the disk.
        all_blocks = sorted(
            self._block_positions,
            key=lambda name: self._block_positions[name]["start_offset"],
        )

        # String table
        string_table = bytearray()
        string_offsets = {}
        for name in all_blocks:
            string_offsets[name] = len(string_table)
            string_table.extend(name.encode("utf-8"))

        entry_count = len(all_blocks)
        index_size = entry_count * INDEX_ENTRY_SIZE
        string_table_offset = HEADER_SIZE + index_size
        data_section_offset = string_table_offset + len(string_table)
        padding = (
            DEFAULT_ALIGNMENT - (data_section_offset % DEFAULT_ALIGNMENT)
        ) % DEFAULT_ALIGNMENT
        data_section_offset += padding

        # Check that our header + index + string table fits in reserved space
        if data_section_offset > self._reserved_size:
            raise RuntimeError(
                f"Reserved space too small: need {data_section_offset}, have {self._reserved_size}"
            )

        # Build header
        header = bytearray(HEADER_SIZE)
        header[0:4] = MAGIC
        header[4] = VERSION
        header[5] = ROLE_WSHARD
        struct.pack_into("<H", header, 6, SHARD_FLAG_HAS_CHECKSUMS)  # clear streaming flag, mark checksums present
        header[8] = DEFAULT_ALIGNMENT
        header[9] = compression_byte(self.compression)
        struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
        struct.pack_into("<I", header, 12, entry_count)
        struct.pack_into("<Q", header, 16, string_table_offset)
        struct.pack_into("<Q", header, 24, data_section_offset)
        struct.pack_into("<Q", header, 32, 0)  # schema offset
        struct.pack_into("<Q", header, 40, total_size)

        # Build index entries
        index = bytearray()
        for name in all_blocks:
            bp = self._block_positions[name]
            disk_size = bp["total_written"]
            orig_size = bp.get("orig_size", disk_size)
            flags = bp.get("flags", 0)

            checksum = bp["checksum"]

            # xxHash64, matching Go's xxhash.Sum64String()
            h = xxhash.xxh64(name.encode("utf-8")).intdigest()

            entry = bytearray(INDEX_ENTRY_SIZE)
            struct.pack_into("<Q", entry, 0, h)
            struct.pack_into("<I", entry, 8, string_offsets[name])
            struct.pack_into("<H", entry, 12, len(name.encode("utf-8")))
            struct.pack_into("<H", entry, 14, flags)
            struct.pack_into("<Q", entry, 16, bp["start_offset"])
            struct.pack_into("<Q", entry, 24, disk_size)
            struct.pack_into("<Q", entry, 32, orig_size)
            struct.pack_into("<I", entry, 40, checksum)
            index.extend(entry)

        # Seek to start and write the real header + index + string table
        self._file.seek(0)
        self._file.write(bytes(header))
        self._file.write(bytes(index))
        self._file.write(bytes(string_table))

        # Pad between string table and data section
        written_so_far = HEADER_SIZE + index_size + len(string_table)
        remaining_padding = data_section_offset - written_so_far
        if remaining_padding > 0:
            self._file.write(b"\x00" * remaining_padding)

        # Truncate file to total size
        self._file.seek(total_size)
        self._file.truncate()

        # Synced before the close, so the rename below only publishes bytes the
        # disk has actually taken. Otherwise a crash between the two leaves a
        # file at the final path whose header and index describe data that never
        # landed, and nothing in the file says so.
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        self._file = None

        # Atomic rename from .partial to final path
        os.replace(str(self._partial_path), str(self.path))
        # Sync the directory so the rename itself survives a crash. Best effort:
        # losing it only leaves the .partial behind, which is the safe outcome,
        # and not every platform lets you open a directory.
        try:
            dir_fd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
        self._finalized = True

        return total_size

    def _build_metadata(self) -> Dict[str, bytes]:
        """Build metadata blocks for finalization."""
        blocks = {}

        # meta/wshard -- byte-for-byte what save_wshard writes. This block is in
        # the leaf map, so a "streaming": True here means a streamed episode and
        # a batch-written one of identical content get different identities,
        # which is exactly what this writer's end_episode claims not to do.
        meta_wshard = {
            "format": "W-SHARD",
            "version": WSHARD_VERSION,
            "endianness": "little",
            "residual_edges": "pad",
        }
        blocks["meta/wshard"] = _meta_block(meta_wshard)

        # meta/episode
        meta_episode = {
            "episode_id": self.episode_id,
            "env_id": self._env_id,
            "length_T": self._timestep_count,
            "timebase": _timebase_meta(self._timebase),
        }
        blocks["meta/episode"] = _meta_block(meta_episode)

        # meta/channels. One entry per channel block actually on disk, in the
        # order save_wshard emits them: every signal then every action, each
        # sorted by channel id -- see FORMAT.md §9 on why that order is not the
        # caller's insertion order. The
        # action entries used to be left out, and since the entry is what
        # carries a channel's shape, the action came back flat and load ->
        # save on a streamed file raised "length mismatch". _block_positions
        # was filled by the flush that ran just before this and skips empty
        # buffers, so it is the record of which blocks exist.
        def _entry(name: str, prefix: str) -> Dict[str, Any]:
            ch_def = self.channel_defs[name]
            entry: Dict[str, Any] = {
                "id": name,
                "dtype": ch_def.dtype.value,
                "shape": ch_def.shape,
                "signal_block": f"{prefix}/{name}",
            }
            if ch_def.modality is not None:
                entry["modality"] = ch_def.modality.value
            return entry

        channels_list = [
            _entry(name, prefix)
            for prefix in ("signal", "action")
            for name in sorted(self.channel_defs)
            if f"{prefix}/{name}" in self._block_positions
        ]
        blocks["meta/channels"] = _meta_block({"channels": channels_list})

        return blocks

    @property
    def timestep_count(self) -> int:
        """Number of timesteps written so far."""
        return self._timestep_count

    @property
    def is_finalized(self) -> bool:
        """Whether the episode has been finalized."""
        return self._finalized

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._started and not self._finalized:
            if exc_type is None:
                self.end_episode()
            else:
                # On error, close file and delete .partial
                if self._file:
                    self._file.close()
                    self._file = None
                if hasattr(self, "_partial_path") and self._partial_path.exists():
                    self._partial_path.unlink()
        return False


def _align(n: int, alignment: int) -> int:
    if alignment == 0:
        return n
    return ((n + alignment - 1) // alignment) * alignment
