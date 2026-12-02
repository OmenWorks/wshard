"""
Compression support for W-SHARD blocks.

Supports:
- None: No compression
- Zstd: Zstandard compression (default)
- LZ4: LZ4 compression (fast)
"""

from enum import Enum
import io
from typing import Optional, Tuple


class CompressionType(str, Enum):
    """Compression algorithm types."""

    NONE = "none"
    ZSTD = "zstd"
    LZ4 = "lz4"


class CompressionLevel(int, Enum):
    """Compression quality levels."""

    FASTEST = 1
    DEFAULT = 3
    BEST = 9


# Lazy imports for compression libraries
_zstd = None
_lz4 = None


def _get_zstd():
    """Lazy load zstandard library."""
    global _zstd
    if _zstd is None:
        try:
            import zstandard as zstd

            _zstd = zstd
        except ImportError:
            raise ImportError(
                "zstandard library required for zstd compression. "
                "Install with: pip install zstandard"
            )
    return _zstd


def _get_lz4():
    """Lazy load lz4 library."""
    global _lz4
    if _lz4 is None:
        try:
            import lz4.block

            _lz4 = lz4.block
        except ImportError:
            raise ImportError(
                "lz4 library required for lz4 compression. "
                "Install with: pip install lz4"
            )
    return _lz4


def compression_byte(ct: CompressionType) -> int:
    """Get the byte value for header compression field."""
    if ct == CompressionType.ZSTD:
        return 1
    elif ct == CompressionType.LZ4:
        return 2
    return 0


def compression_from_byte(b: int) -> CompressionType:
    """Get compression type from header byte."""
    if b == 0:
        return CompressionType.NONE
    elif b == 1:
        return CompressionType.ZSTD
    elif b == 2:
        return CompressionType.LZ4
    raise ValueError(f"Unknown header compression_default byte: {b}")


# Block flag bits (matching Go's EntryFlag* constants in shard_format.go)
BLOCK_FLAG_COMPRESSED = 0x0001
BLOCK_FLAG_ZSTD = 0x0002
BLOCK_FLAG_LZ4 = 0x0004
BLOCK_FLAG_CHUNKED = 0x0008
KNOWN_BLOCK_FLAGS = (
    BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD | BLOCK_FLAG_LZ4 | BLOCK_FLAG_CHUNKED
)

# Safety limits for decompression output (matching SECURITY.md & Go MaxDecompressSize)
MAX_DECOMPRESS_SIZE = 1 << 30  # 1 GiB
LZ4_MAX_DECOMPRESS_SIZE = 256 * 1024 * 1024  # 256 MB
ZSTD_MAX_WINDOW_SIZE = 128 << 20  # 128 MiB
_ZSTD_STREAM_CHUNK_SIZE = 64 * 1024  # 64 KiB


def _zstd_single_frame_end(data: bytes, zstd, fp) -> int:
    """Return the exact byte offset where ZSTD frame 0 ends (RFC 8878 §3.1.1).

    Walks 3-byte block headers without decompressing or allocating so
    concatenated multi-frame inputs and trailing garbage are rejected up front.
    """
    pos = zstd.frame_header_size(data)
    n = len(data)
    while True:
        if pos + 3 > n:
            raise ValueError("ZSTD decompress: truncated block header")
        bh = data[pos] | (data[pos + 1] << 8) | (data[pos + 2] << 16)
        pos += 3
        last_block = bh & 1
        block_type = (bh >> 1) & 3
        block_size = bh >> 3
        if block_type == 3:
            raise ValueError("ZSTD decompress: reserved block type")
        elif block_type == 1:  # RLE block carries 1 payload byte
            pos += 1
        else:  # 0 = Raw, 2 = Compressed
            pos += block_size
        if pos > n:
            raise ValueError("ZSTD decompress: truncated block payload")
        if last_block:
            break
    if fp.has_checksum:
        pos += 4
        if pos > n:
            raise ValueError("ZSTD decompress: truncated frame checksum")
    return pos


def _decompress_zstd(dctx, zstd, data: bytes, orig_size: int) -> bytes:
    """Decompress a single ZSTD frame with strict pre-allocation and exact-size guards."""
    if orig_size < 0 or orig_size > MAX_DECOMPRESS_SIZE:
        raise ValueError(
            f"ZSTD decompress: orig_size {orig_size} out of bounds "
            f"[0, {MAX_DECOMPRESS_SIZE}]"
        )
    # Inspect frame header BEFORE allocating: python-zstandard ignores
    # max_output_size when the frame header carries a content size, and
    # pre-allocates max_output_size up front when content_size is unknown.
    fp = zstd.get_frame_parameters(data)
    frame_end = _zstd_single_frame_end(data, zstd, fp)
    if frame_end != len(data):
        raise ValueError(
            f"ZSTD decompress: trailing bytes or concatenated frames "
            f"(frame ended at {frame_end}, input length {len(data)})"
        )

    if fp.content_size != zstd.CONTENTSIZE_UNKNOWN:
        if fp.content_size > MAX_DECOMPRESS_SIZE or fp.content_size > orig_size:
            raise ValueError(
                f"ZSTD decompress: frame content_size {fp.content_size} exceeds "
                f"allowed limit ({min(orig_size, MAX_DECOMPRESS_SIZE)})"
            )
        if fp.content_size != orig_size:
            raise ValueError(
                f"ZSTD decompress: frame content_size {fp.content_size} != "
                f"declared orig_size {orig_size}"
            )

    # Always stream in bounded 64 KiB chunks so neither unknown-size frames nor
    # forged frame headers claiming huge orig_size can force eager pre-allocation.
    chunks = []
    total = 0
    bio = io.BytesIO(data)
    with dctx.stream_reader(bio, read_across_frames=False, closefd=False) as reader:
        while True:
            want = min(_ZSTD_STREAM_CHUNK_SIZE, orig_size - total + 1)
            chunk = reader.read(want)
            if not chunk:
                break
            total += len(chunk)
            if total > orig_size:
                raise ValueError(
                    f"ZSTD decompress: output size exceeds declared orig_size {orig_size}"
                )
            chunks.append(chunk)

    if total != orig_size:
        raise ValueError(
            f"ZSTD decompress: output size {total} != declared orig_size {orig_size}"
        )

    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    return b"".join(chunks)


def _decompress_lz4(data: bytes, orig_size: int) -> bytes:
    """Decompress a raw LZ4 block with ratio and exact-size pre-allocation guards."""
    if orig_size <= 0 or orig_size > LZ4_MAX_DECOMPRESS_SIZE:
        raise ValueError(
            f"LZ4 decompress: orig_size {orig_size} out of bounds "
            f"(0, {LZ4_MAX_DECOMPRESS_SIZE}]"
        )
    # Worst-case LZ4 block expansion ratio is ~255x; reject impossible orig_size
    # BEFORE lz4.block.decompress eagerly allocates orig_size bytes.
    max_possible = len(data) * 255 + 16
    if orig_size > max_possible:
        raise ValueError(
            f"LZ4 decompress: orig_size {orig_size} exceeds maximum possible "
            f"expansion ({max_possible}) for {len(data)}-byte input"
        )
    lz4 = _get_lz4()
    # Use uncompressed_size to match Go's raw block format (no size header)
    out = lz4.decompress(data, uncompressed_size=orig_size)
    if len(out) != orig_size:
        raise ValueError(
            f"LZ4 decompress: output size {len(out)} != declared orig_size {orig_size}"
        )
    return out


def compress(
    data: bytes,
    compression_type: CompressionType = CompressionType.NONE,
    level: CompressionLevel = CompressionLevel.DEFAULT,
) -> bytes:
    """
    Compress data with the specified algorithm.

    Args:
        data: Raw bytes to compress
        compression_type: Algorithm to use
        level: Compression level

    Returns:
        Compressed bytes (or original if compression not helpful)
    """
    if compression_type == CompressionType.NONE or len(data) == 0:
        return data

    if compression_type == CompressionType.ZSTD:
        zstd = _get_zstd()
        # Map level to zstd level (1-22)
        zstd_level = {
            CompressionLevel.FASTEST: 1,
            CompressionLevel.DEFAULT: 3,
            CompressionLevel.BEST: 19,
        }.get(level, 3)

        cctx = zstd.ZstdCompressor(level=zstd_level)
        return cctx.compress(data)

    elif compression_type == CompressionType.LZ4:
        lz4 = _get_lz4()
        # Map level to lz4 mode
        mode = {
            CompressionLevel.FASTEST: "default",
            CompressionLevel.DEFAULT: "high_compression",
            CompressionLevel.BEST: "high_compression",
        }.get(level, "high_compression")

        # Use store_size=False to match Go's raw block format
        if mode == "high_compression":
            return lz4.compress(data, mode=mode, compression=9, store_size=False)
        return lz4.compress(data, store_size=False)

    return data


def decompress(data: bytes, orig_size: int, compression_type: CompressionType) -> bytes:
    """
    Decompress data with the specified algorithm.

    Args:
        data: Compressed bytes
        orig_size: Original uncompressed size
        compression_type: Algorithm used

    Returns:
        Decompressed bytes
    """
    if compression_type == CompressionType.NONE:
        return data

    if compression_type == CompressionType.ZSTD:
        zstd = _get_zstd()
        dctx = zstd.ZstdDecompressor(max_window_size=ZSTD_MAX_WINDOW_SIZE)
        return _decompress_zstd(dctx, zstd, data, orig_size)

    elif compression_type == CompressionType.LZ4:
        return _decompress_lz4(data, orig_size)

    return data


def should_compress(block_name: str, data: bytes) -> bool:
    """
    Determine if a block should be compressed.

    Small blocks or already-compressed data may not benefit.

    Args:
        block_name: Name of the block
        data: Block data

    Returns:
        True if compression is recommended
    """
    # Skip very small blocks (overhead not worth it)
    if len(data) < 64:
        return False

    # Metadata blocks are already well-structured
    # but still benefit from compression

    return True


class Compressor:
    """
    Reusable compressor/decompressor.

    Maintains state for efficient repeated compression/decompression.
    """

    def __init__(
        self,
        compression_type: CompressionType = CompressionType.NONE,
        level: CompressionLevel = CompressionLevel.DEFAULT,
    ):
        self.type = compression_type
        self.level = level
        self._cctx = None
        self._dctx = None

    def compress(self, data: bytes) -> bytes:
        """Compress data."""
        if self.type == CompressionType.NONE or len(data) == 0:
            return data

        if self.type == CompressionType.ZSTD:
            zstd = _get_zstd()
            if self._cctx is None:
                zstd_level = {
                    CompressionLevel.FASTEST: 1,
                    CompressionLevel.DEFAULT: 3,
                    CompressionLevel.BEST: 19,
                }.get(self.level, 3)
                self._cctx = zstd.ZstdCompressor(level=zstd_level)
            return self._cctx.compress(data)

        elif self.type == CompressionType.LZ4:
            lz4 = _get_lz4()
            mode = (
                "high_compression"
                if self.level >= CompressionLevel.DEFAULT
                else "default"
            )
            # Use store_size=False to match Go's raw block format
            if mode == "high_compression":
                return lz4.compress(data, mode=mode, compression=9, store_size=False)
            return lz4.compress(data, store_size=False)

        return data

    def decompress(self, data: bytes, orig_size: int) -> bytes:
        """Decompress data."""
        if self.type == CompressionType.NONE:
            return data

        if self.type == CompressionType.ZSTD:
            zstd = _get_zstd()
            if self._dctx is None:
                self._dctx = zstd.ZstdDecompressor(max_window_size=ZSTD_MAX_WINDOW_SIZE)
            return _decompress_zstd(self._dctx, zstd, data, orig_size)

        elif self.type == CompressionType.LZ4:
            return _decompress_lz4(data, orig_size)

        return data
