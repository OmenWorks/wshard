"""
Malformed-input regression suite. Each test feeds a hand-corrupted .wshard
(or .npz) file to the reader and asserts it rejects the input cleanly
(or, for positive tests like bf16 NaN, preserves bits exactly).
"""

import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import xxhash
import zstandard as zstd

from wshard.wshard import (
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    MAGIC,
    VERSION,
    ROLE_WSHARD,
    DEFAULT_ALIGNMENT,
    compute_crc32,
    load_wshard,
    save_wshard,
)
from wshard.types import Channel, DType, Episode
from wshard.compress import (
    BLOCK_FLAG_COMPRESSED,
    BLOCK_FLAG_ZSTD,
    CompressionType,
    MAX_DECOMPRESS_SIZE,
)
from wshard.dreamer import load_dreamer


# ============================================================
# Shared helpers
# ============================================================


def _minimal_episode() -> Episode:
    """Return a small but valid Episode with one float32 observation."""
    T = 4
    return Episode(
        id="test-malformed",
        length=T,
        observations={
            "obs": Channel(
                name="obs",
                dtype=DType.FLOAT32,
                shape=[3],
                data=np.arange(T * 3, dtype=np.float32).reshape(T, 3),
            )
        },
    )


def _valid_bytes(tmp_path: Path) -> bytearray:
    """Write a minimal valid .wshard and return its bytes as a bytearray."""
    path = tmp_path / "baseline.wshard"
    save_wshard(_minimal_episode(), path)
    return bytearray(path.read_bytes())


def _assert_both_paths_reject(
    tmp_path: Path, raw: bytes, match: str | None = None
) -> None:
    """Assert BOTH in-memory (_read_blocks) and streaming (_decode_wshard_streaming)
    paths reject ``raw`` with ValueError."""
    p = tmp_path / "malformed.wshard"
    p.write_bytes(raw)
    if match is not None:
        with pytest.raises(ValueError, match=match):
            load_wshard(io.BytesIO(raw))
        with pytest.raises(ValueError, match=match):
            load_wshard(p, channels=["obs"])
    else:
        with pytest.raises(ValueError):
            load_wshard(io.BytesIO(raw))
        with pytest.raises(ValueError):
            load_wshard(p, channels=["obs"])


# ============================================================
# Case 1 — wrong magic bytes
# ============================================================


def test_wrong_magic_bytes_rejected(tmp_path):
    """Bytes 0-3 overwritten with b'XXXX' must be rejected."""
    data = _valid_bytes(tmp_path)
    data[0:4] = b"XXXX"
    _assert_both_paths_reject(tmp_path, bytes(data), match="magic")


# ============================================================
# Case 2 — wrong version byte
# ============================================================


def test_wrong_version_byte_rejected(tmp_path):
    """Byte 4 set to 0x99 (non-existent version) must be rejected."""
    data = _valid_bytes(tmp_path)
    data[4] = 0x99
    _assert_both_paths_reject(tmp_path, bytes(data), match="[Vv]ersion")


# ============================================================
# Case 3 — inflated entry_count
# ============================================================


def test_inflated_entry_count_rejected(tmp_path):
    """entry_count set to 0xFFFFFFFF must be rejected before allocating."""
    data = _valid_bytes(tmp_path)
    struct.pack_into("<I", data, 12, 0xFFFFFFFF)
    _assert_both_paths_reject(tmp_path, bytes(data), match="[Ee]ntry count")


# ============================================================
# Case 4 — duplicate block names
# ============================================================


def test_duplicate_block_names_rejected_or_documented(tmp_path):
    """Two index entries with the same block name must be rejected."""
    data = _valid_bytes(tmp_path)
    # Point entry 1's (name_offset, name_len) to entry 0's exact name span.
    e0_off = HEADER_SIZE
    e1_off = HEADER_SIZE + INDEX_ENTRY_SIZE
    name_off_0 = struct.unpack_from("<I", data, e0_off + 8)[0]
    name_len_0 = struct.unpack_from("<H", data, e0_off + 12)[0]
    struct.pack_into("<I", data, e1_off + 8, name_off_0)
    struct.pack_into("<H", data, e1_off + 12, name_len_0)
    _assert_both_paths_reject(tmp_path, bytes(data), match="[Dd]uplicate")


# ============================================================
# Case 5 — string_table_offset past EOF
# ============================================================


def test_string_table_offset_out_of_bounds_rejected(tmp_path):
    """string_table_offset set past EOF must be rejected."""
    data = _valid_bytes(tmp_path)
    struct.pack_into("<Q", data, 16, len(data) + 0x10000)
    _assert_both_paths_reject(tmp_path, bytes(data), match="string_table_offset")


# ============================================================
# Case 6 — unknown compression flag in index entry
# ============================================================


def test_unknown_compression_flag_rejected(tmp_path):
    """Unknown / conflicting compression flag 0x00FF in an index entry must be rejected."""
    data = _valid_bytes(tmp_path)
    flags_offset = HEADER_SIZE + 14
    struct.pack_into("<H", data, flags_offset, 0x00FF)
    _assert_both_paths_reject(tmp_path, bytes(data), match="flag")


# ============================================================
# Case 7 — unknown dtype in meta/channels JSON
# ============================================================


def test_unknown_dtype_rejected(tmp_path):
    """A channel with dtype 'BAD' (not a valid DType enum value) must raise."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)

    marker = b'{"channels":'
    pos = bytes(buf).find(marker)
    assert pos != -1

    raw = bytes(buf)
    json_end = None
    for end in range(pos + len(marker), len(raw)):
        if raw[end] == ord(b"}"):
            candidate = raw[pos : end + 1]
            try:
                json.loads(candidate)
                json_end = end + 1
                break
            except json.JSONDecodeError:
                continue
    assert json_end is not None

    original_json = raw[pos:json_end]
    patched_json = original_json.replace(b'"f32"', b'"BAD"')
    assert patched_json != original_json
    assert len(patched_json) == len(original_json)
    buf[pos:json_end] = patched_json

    entry_count = struct.unpack_from("<I", buf, 12)[0]
    string_table_offset = struct.unpack_from("<Q", buf, 16)[0]
    data_section_offset = struct.unpack_from("<Q", buf, 24)[0]
    st = bytes(buf)[string_table_offset:data_section_offset]
    for i in range(entry_count):
        e_off = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        name_offset = struct.unpack_from("<I", buf, e_off + 8)[0]
        name_len = struct.unpack_from("<H", buf, e_off + 12)[0]
        if st[name_offset : name_offset + name_len] == b"meta/channels":
            b_off = struct.unpack_from("<Q", buf, e_off + 16)[0]
            b_sz = struct.unpack_from("<Q", buf, e_off + 24)[0]
            struct.pack_into("<I", buf, e_off + 40, compute_crc32(bytes(buf[b_off : b_off + b_sz])))
            break

    with pytest.raises(ValueError, match="BAD"):
        load_wshard(io.BytesIO(bytes(buf)))


# ============================================================
# Case 8 — shape product overflow in meta/channels JSON
# ============================================================


def test_shape_product_overflow_rejected(tmp_path):
    """A channel claiming a shape that cannot fit the actual data must be rejected."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)

    marker = b'"shape":[3]'
    replacement = b'"shape":[7]'
    pos = bytes(buf).find(marker)
    assert pos != -1
    buf[pos : pos + len(marker)] = replacement

    entry_count = struct.unpack_from("<I", buf, 12)[0]
    string_table_offset = struct.unpack_from("<Q", buf, 16)[0]
    data_section_offset = struct.unpack_from("<Q", buf, 24)[0]
    st = bytes(buf)[string_table_offset:data_section_offset]
    for i in range(entry_count):
        e_off = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        name_offset = struct.unpack_from("<I", buf, e_off + 8)[0]
        name_len = struct.unpack_from("<H", buf, e_off + 12)[0]
        if st[name_offset : name_offset + name_len] == b"meta/channels":
            b_off = struct.unpack_from("<Q", buf, e_off + 16)[0]
            b_sz = struct.unpack_from("<Q", buf, e_off + 24)[0]
            struct.pack_into("<I", buf, e_off + 40, compute_crc32(bytes(buf[b_off : b_off + b_sz])))
            break

    with pytest.raises(ValueError, match="Cannot reshape"):
        load_wshard(io.BytesIO(bytes(buf)))


# ============================================================
# Case 9 — bad CRC (bit-flip in data block)
# ============================================================


def test_bad_crc_rejected(tmp_path):
    """Flipping one bit in a data block with a non-zero CRC must be rejected."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)

    entry_count = struct.unpack_from("<I", buf, 12)[0]
    target = None
    for i in range(entry_count):
        e_off = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        checksum = struct.unpack_from("<I", buf, e_off + 40)[0]
        disk_size = struct.unpack_from("<Q", buf, e_off + 24)[0]
        data_offset = struct.unpack_from("<Q", buf, e_off + 16)[0]
        if checksum != 0 and disk_size > 0 and data_offset + disk_size <= len(buf):
            target = (int(data_offset), int(disk_size))
            break
    assert target is not None

    mid = target[0] + target[1] // 2
    buf[mid] ^= 0x01

    with pytest.raises(ValueError, match="[Cc]hecksum"):
        load_wshard(io.BytesIO(bytes(buf)))


# ============================================================
# Case 10 — bf16 NaN/Inf round-trip (positive test)
# ============================================================


def test_bf16_nan_roundtrip(tmp_path):
    """bf16 NaN and Inf bit patterns must survive a save/load round-trip unchanged."""
    raw_bits = np.array([0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0x0000, 0x3F80], dtype=np.uint16)
    T = len(raw_bits)

    ep = Episode(
        id="bf16-nan-test",
        length=T,
        observations={
            "signal": Channel(
                name="signal",
                dtype=DType.UINT16,
                shape=[],
                data=raw_bits,
            )
        },
    )

    path = tmp_path / "bf16_nan.wshard"
    save_wshard(ep, path)
    ep2 = load_wshard(path)

    recovered = ep2.observations["signal"].data
    recovered_bits = recovered.view(np.uint16)
    assert list(recovered_bits) == list(raw_bits)


# ============================================================
# Case 11 — oversized orig_size (allocation guard)
# ============================================================


def test_oversized_decompressed_size_rejected(tmp_path):
    """orig_size = 1 TiB on a compressed block must be rejected before allocating."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)

    e_off = HEADER_SIZE
    struct.pack_into("<H", buf, e_off + 14, BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD)
    struct.pack_into("<Q", buf, e_off + 32, 1 << 40)  # orig_size = 1 TiB
    struct.pack_into("<I", buf, e_off + 40, 0)

    _assert_both_paths_reject(tmp_path, bytes(buf), match="MAX_DECOMPRESS_SIZE")


# ============================================================
# Case 12 — string table name_len overflow
# ============================================================


def test_string_table_length_overflow_rejected(tmp_path):
    """name_len extending past the string table must raise ValueError, not skip."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)

    e_off = HEADER_SIZE
    struct.pack_into("<H", buf, e_off + 12, 0xFFFF)

    _assert_both_paths_reject(tmp_path, bytes(buf), match="string table")


# ============================================================
# Case 13 — negative (data_section_offset - string_table_offset)
# ============================================================


def test_negative_string_table_size_rejected(tmp_path):
    """data_section_offset < string_table_offset must fail closed (never negative read)."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)

    st_off = struct.unpack_from("<Q", buf, 16)[0]
    # Set data_section_offset strictly less than string_table_offset
    struct.pack_into("<Q", buf, 24, st_off - 4)

    _assert_both_paths_reject(tmp_path, bytes(buf), match="data_section_offset")


# ============================================================
# Case 14 — invalid index_entry_size (!= 48)
# ============================================================


def test_invalid_index_entry_size_rejected(tmp_path):
    """index_entry_size != 48 must be rejected."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)
    struct.pack_into("<H", buf, 10, 32)
    _assert_both_paths_reject(tmp_path, bytes(buf), match="index_entry_size")


# ============================================================
# Case 15 — block data_offset overlapping header/index/string table
# ============================================================


def test_block_offset_before_data_section_rejected(tmp_path):
    """An index entry whose data_offset < data_section_offset must be rejected."""
    data = _valid_bytes(tmp_path)
    buf = bytearray(data)
    struct.pack_into("<Q", buf, HEADER_SIZE + 16, 0)
    _assert_both_paths_reject(tmp_path, bytes(buf), match="data_section_offset")


# ============================================================
# Case 16 — ZSTD decompression bomb (content_size > declared orig_size)
# ============================================================


def test_zstd_decompression_bomb_rejected(tmp_path):
    """A ZSTD frame whose real output exceeds declared orig_size must fail closed
    BEFORE allocating the bomb payload."""
    # 2 MiB of zeros compresses to ~100 bytes with ZSTD; frame header carries content_size=2MiB.
    bomb_payload = b"\x00" * (2 * 1024 * 1024)
    bomb_compressed = zstd.ZstdCompressor(level=3).compress(bomb_payload)
    assert len(bomb_compressed) < 1024

    # Build a minimal valid Shard v2 file whose signal/obs block holds the bomb
    # but lies about orig_size=48 (small enough to look innocent).
    meta_blocks = {
        "meta/wshard": b'{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.1"}',
        "meta/episode": b'{"env_id":"","episode_id":"bomb","length_T":4,"timebase":{"dt_ns":33333333,"tick_hz":30,"type":"ticks"}}',
        "meta/channels": b'{"channels":[{"dtype":"f32","id":"obs","shape":[3],"signal_block":"signal/obs"}]}',
    }
    names = sorted(list(meta_blocks.keys()) + ["signal/obs"])
    st = bytearray()
    offsets = {}
    for n in names:
        offsets[n] = len(st)
        st.extend(n.encode("utf-8"))

    st_off = HEADER_SIZE + len(names) * INDEX_ENTRY_SIZE
    ds_off = st_off + len(st)
    pad = (DEFAULT_ALIGNMENT - (ds_off % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_off += pad

    cur = ds_off
    disk_map = {}
    orig_map = {}
    flag_map = {}
    off_map = {}
    crc_map = {}
    for n in names:
        off_map[n] = cur
        if n == "signal/obs":
            disk_map[n] = bomb_compressed
            orig_map[n] = 48  # Lie: real ZSTD frame is 2 MiB!
            flag_map[n] = BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD
            crc_map[n] = 0
        else:
            disk_map[n] = meta_blocks[n]
            orig_map[n] = len(meta_blocks[n])
            flag_map[n] = 0
            crc_map[n] = compute_crc32(meta_blocks[n])
        blen = len(disk_map[n])
        cur += blen + (DEFAULT_ALIGNMENT - (blen % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT

    header = bytearray(HEADER_SIZE)
    header[0:4] = MAGIC
    header[4] = VERSION
    header[5] = ROLE_WSHARD
    header[8] = DEFAULT_ALIGNMENT
    header[9] = 1  # zstd
    struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", header, 12, len(names))
    struct.pack_into("<Q", header, 16, st_off)
    struct.pack_into("<Q", header, 24, ds_off)
    struct.pack_into("<Q", header, 40, cur)

    index = bytearray()
    for n in names:
        e = bytearray(INDEX_ENTRY_SIZE)
        struct.pack_into("<Q", e, 0, xxhash.xxh64(n.encode("utf-8")).intdigest())
        struct.pack_into("<I", e, 8, offsets[n])
        struct.pack_into("<H", e, 12, len(n))
        struct.pack_into("<H", e, 14, flag_map[n])
        struct.pack_into("<Q", e, 16, off_map[n])
        struct.pack_into("<Q", e, 24, len(disk_map[n]))
        struct.pack_into("<Q", e, 32, orig_map[n])
        struct.pack_into("<I", e, 40, crc_map[n])
        index.extend(e)

    out = bytearray(header)
    out.extend(index)
    out.extend(st)
    out.extend(b"\x00" * pad)
    for n in names:
        d = disk_map[n]
        out.extend(d)
        out.extend(b"\x00" * ((DEFAULT_ALIGNMENT - (len(d) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT))

    _assert_both_paths_reject(tmp_path, bytes(out), match="exceeds")


# ============================================================
# Case 17 — DreamerV3 NPZ pickle RCE rejection
# ============================================================


def test_dreamer_pickle_rejected(tmp_path):
    """load_dreamer must use allow_pickle=False and refuse pickled object arrays."""
    executed = []

    class Exploit:
        def __reduce__(self):
            executed.append(True)
            return (int, ("1",))

    # Craft an NPZ containing a pickled object array (simulates untrusted NPZ).
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = Exploit()
    npz_path = tmp_path / "malicious.npz"
    np.savez(npz_path, reward=obj_arr)
    executed.clear()

    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_dreamer(npz_path)

    # Also test file-like path
    with open(npz_path, "rb") as fh:
        with pytest.raises(ValueError, match="allow_pickle=False"):
            load_dreamer(fh)

    assert executed == [], "Pickle payload must never execute!"


# ============================================================
# Case 18 & 19 — Compression edge cases (disk_size == orig_size & header fallback)
# ============================================================


def test_compressed_block_equal_disk_and_orig_size_still_decompresses(tmp_path):
    """When BLOCK_FLAG_COMPRESSED is set, reader MUST decompress even if disk_size == orig_size."""
    # Find a small payload whose ZSTD compressed length happens to equal orig_size
    # by constructing a payload and padding/adjusting until len(comp) == len(raw),
    # or verifying a block where raw and comp sizes match.
    cctx = zstd.ZstdCompressor(level=3)
    raw = None
    comp = None
    # Deterministic search over simple compressible-with-overhead payloads (few bytes)
    for n in range(1, 200):
        cand = bytes([i % 17 for i in range(n)])
        c = cctx.compress(cand)
        if len(c) == len(cand):
            raw, comp = cand, c
            break
    # Fallback: mix random + repeated bytes until len(c) == len(cand)
    if raw is None:
        rng = np.random.default_rng(42)
        for rep in range(1, 64):
            cand = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes() + b"\x00" * rep
            c = cctx.compress(cand)
            if len(c) == len(cand):
                raw, comp = cand, c
                break
    assert raw is not None and len(comp) == len(raw)

    meta_blocks = {
        "meta/wshard": b'{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.1"}',
        "meta/episode": f'{{"env_id":"","episode_id":"eqsize","length_T":{len(raw)},"timebase":{{"dt_ns":33333333,"tick_hz":30,"type":"ticks"}}}}'.encode(),
        "meta/channels": b'{"channels":[{"dtype":"u8","id":"obs","shape":[],"signal_block":"signal/obs"}]}',
    }
    names = sorted(list(meta_blocks.keys()) + ["signal/obs"])
    st = bytearray()
    offsets = {}
    for n in names:
        offsets[n] = len(st)
        st.extend(n.encode("utf-8"))
    st_off = HEADER_SIZE + len(names) * INDEX_ENTRY_SIZE
    ds_off = st_off + len(st)
    pad = (DEFAULT_ALIGNMENT - (ds_off % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_off += pad

    cur = ds_off
    disk_map, orig_map, flag_map, off_map, crc_map = {}, {}, {}, {}, {}
    for n in names:
        off_map[n] = cur
        if n == "signal/obs":
            disk_map[n] = comp
            orig_map[n] = len(raw)
            flag_map[n] = BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD
            crc_map[n] = compute_crc32(raw)
        else:
            disk_map[n] = meta_blocks[n]
            orig_map[n] = len(meta_blocks[n])
            flag_map[n] = 0
            crc_map[n] = compute_crc32(meta_blocks[n])
        blen = len(disk_map[n])
        cur += blen + (DEFAULT_ALIGNMENT - (blen % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT

    header = bytearray(HEADER_SIZE)
    header[0:4] = MAGIC
    header[4] = VERSION
    header[5] = ROLE_WSHARD
    header[8] = DEFAULT_ALIGNMENT
    header[9] = 1
    struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", header, 12, len(names))
    struct.pack_into("<Q", header, 16, st_off)
    struct.pack_into("<Q", header, 24, ds_off)
    struct.pack_into("<Q", header, 40, cur)

    index = bytearray()
    for n in names:
        e = bytearray(INDEX_ENTRY_SIZE)
        struct.pack_into("<Q", e, 0, xxhash.xxh64(n.encode("utf-8")).intdigest())
        struct.pack_into("<I", e, 8, offsets[n])
        struct.pack_into("<H", e, 12, len(n))
        struct.pack_into("<H", e, 14, flag_map[n])
        struct.pack_into("<Q", e, 16, off_map[n])
        struct.pack_into("<Q", e, 24, len(disk_map[n]))
        struct.pack_into("<Q", e, 32, orig_map[n])
        struct.pack_into("<I", e, 40, crc_map[n])
        index.extend(e)

    out = bytearray(header)
    out.extend(index)
    out.extend(st)
    out.extend(b"\x00" * pad)
    for n in names:
        d = disk_map[n]
        out.extend(d)
        out.extend(b"\x00" * ((DEFAULT_ALIGNMENT - (len(d) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT))

    p = tmp_path / "eqsize.wshard"
    p.write_bytes(bytes(out))

    # Both in-memory and streaming paths must decompress and recover exact raw bytes
    ep_mem = load_wshard(io.BytesIO(bytes(out)))
    ep_stream = load_wshard(p, channels=["obs"])
    assert ep_mem.observations["obs"].data.tobytes() == raw
    assert ep_stream.observations["obs"].data.tobytes() == raw


def test_compression_default_header_fallback(tmp_path):
    """A block with BLOCK_FLAG_COMPRESSED (no codec bit) must use header compression_default."""
    ep = Episode(
        id="fallback",
        length=100,
        observations={
            "obs": Channel(
                name="obs",
                dtype=DType.FLOAT32,
                shape=[4],
                data=np.zeros((100, 4), dtype=np.float32),
            )
        },
    )
    path = tmp_path / "zstd.wshard"
    save_wshard(ep, path, compression=CompressionType.ZSTD)
    buf = bytearray(path.read_bytes())

    # Strip BLOCK_FLAG_ZSTD from every compressed entry, leaving only BLOCK_FLAG_COMPRESSED
    # so reader must rely on header[9] == 1 (ZSTD).
    entry_count = struct.unpack_from("<I", buf, 12)[0]
    stripped = 0
    for i in range(entry_count):
        off = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        fl = struct.unpack_from("<H", buf, off + 14)[0]
        if fl & BLOCK_FLAG_COMPRESSED:
            struct.pack_into("<H", buf, off + 14, BLOCK_FLAG_COMPRESSED)
            stripped += 1
    assert stripped > 0

    fb_path = tmp_path / "fallback.wshard"
    fb_path.write_bytes(bytes(buf))

    ep_mem = load_wshard(io.BytesIO(bytes(buf)))
    ep_stream = load_wshard(fb_path, lanes=["signal"])
    np.testing.assert_array_equal(ep_mem.observations["obs"].data, ep.observations["obs"].data)
    np.testing.assert_array_equal(ep_stream.observations["obs"].data, ep.observations["obs"].data)
