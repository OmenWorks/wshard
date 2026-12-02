"""
Hour 1 Adversarial Critique Remediation Regression Suite (`fix-h1-py`).

Covers every Python finding from `critic-h1`:
  1. P0-3: ZSTD pre-alloc DoS, truncated output, concatenated frames, LZ4 ratio bomb
  2. P0-4: CRC=0 tamper bypass when SHARD_FLAG_HAS_CHECKSUMS is set; writer flags
  3. P1-1: Structural header & index parity (alignment, overlaps, trailing data,
           codec flag without COMPRESSED, uncompressed disk_size != orig_size)
  4. P1-2: Chunked manifest symlink escape & empty/dot URIs
  5. P1-4: Legacy meta/wshard omen_channels / uncert_channels (incl. real pusht-derived)
  6. P1-5: lanes=["residual"], channels=["obs/rgb"] hierarchical residual filtering
  7. P1-8: Chunked parity (chunk 0 prev_identity preserved; unprov chunk 0..K provenance)
  8. P2-1: _canonjson deep nesting -> CanonError, non-scalar ndarray -> CanonError, docstring
  9. P2-4: wshard verify seek/read streaming without full-file slurp
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import xxhash
import zstandard as zstd

from wshard import (
    Channel,
    ChunkedEpisodeReader,
    ChunkedEpisodeWriter,
    CompressionType,
    DType,
    Episode,
    Provenance,
    Residual,
    StreamChannelDef,
    WShardStreamWriter,
    episode_identity,
    episode_provenance,
    load_wshard,
    pack_residual_bits,
    save_wshard,
    verify_identity,
)
from wshard import _canonjson
from wshard._canonjson import CanonError, canon_json, from_json_loose
from wshard.chunked import validate_chunk_chain
from wshard.cli import cmd_verify
from wshard.compress import (
    BLOCK_FLAG_COMPRESSED,
    BLOCK_FLAG_LZ4,
    BLOCK_FLAG_ZSTD,
    Compressor,
    decompress,
)
from wshard.wshard import (
    DEFAULT_ALIGNMENT,
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    MAGIC,
    ROLE_WSHARD,
    SHARD_FLAG_HAS_CHECKSUMS,
    VERSION,
    _encode_wshard,
    _parse_index_entry,
    compute_crc32,
)


def _make_unknown_size_zstd(payload: bytes) -> bytes:
    """Create a ZSTD frame with CONTENTSIZE_UNKNOWN in its frame header."""
    cctx = zstd.ZstdCompressor(level=3, write_content_size=False)
    bio = io.BytesIO()
    with cctx.stream_writer(bio, closefd=False) as writer:
        writer.write(payload)
    return bio.getvalue()


def _minimal_episode(T: int = 4) -> Episode:
    return Episode(
        id="h1-rem",
        env_id="TestEnv-v0",
        length=T,
        observations={
            "s": Channel(
                name="s",
                dtype=DType.FLOAT32,
                shape=[2],
                data=np.arange(T * 2, dtype=np.float32).reshape(T, 2),
            )
        },
    )


def _run_verify(path: Path, *, identity: bool = False, expected: str | None = None, strict: bool = False) -> int:
    ns = argparse.Namespace(
        path=str(path),
        strict=strict,
        identity=identity,
        expected=expected,
    )
    return cmd_verify(ns)


# ============================================================
# 1. P0-3: ZSTD pre-alloc DoS, truncated output, concat frames, LZ4 ratio bomb
# ============================================================


def test_p03_zstd_unknown_size_512mib_orig_size_does_not_preallocate():
    """20 B unknown-size ZSTD frame claiming orig_size=512 MiB must reject AND allocate < 1 MiB."""
    small_unk = _make_unknown_size_zstd(b"hello world")
    assert len(small_unk) <= 32
    orig_size = 512 * 1024 * 1024

    for fn in (
        lambda: decompress(small_unk, orig_size, CompressionType.ZSTD),
        lambda: Compressor(CompressionType.ZSTD).decompress(small_unk, orig_size),
    ):
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="output size"):
                fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 1024 * 1024, f"ZSTD pre-allocated {peak:,} bytes (>= 1 MiB)!"


def test_p03_zstd_unknown_size_16mib_bomb_stops_early():
    """Unknown-size 16 MiB ZSTD bomb with orig_size=16 must abort immediately (< 1 MiB)."""
    bomb_unk = _make_unknown_size_zstd(b"\x00" * (16 * 1024 * 1024))
    assert len(bomb_unk) < 1024

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="exceeds"):
            decompress(bomb_unk, 16, CompressionType.ZSTD)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024, f"ZSTD bomb allocated {peak:,} bytes (>= 1 MiB)!"


def test_p03_zstd_truncated_output_rejected_known_and_unknown_size():
    """8-byte ZSTD frame claiming orig_size=16 must fail closed on BOTH known and unknown content_size."""
    known_8 = zstd.ZstdCompressor(level=3).compress(b"12345678")
    unk_8 = _make_unknown_size_zstd(b"12345678")

    with pytest.raises(ValueError, match="orig_size"):
        decompress(known_8, 16, CompressionType.ZSTD)
    with pytest.raises(ValueError, match="orig_size"):
        decompress(unk_8, 16, CompressionType.ZSTD)


def test_p03_zstd_concatenated_frames_rejected():
    """Concatenated multi-frame ZSTD inputs (8B+16MiB, 8B+8B, 8B+0B, trailing bytes) must fail closed."""
    cctx = zstd.ZstdCompressor(level=3)
    f8 = cctx.compress(b"12345678")
    f0 = cctx.compress(b"")
    f16m = cctx.compress(b"\x00" * (16 * 1024 * 1024))
    unk_8 = _make_unknown_size_zstd(b"12345678")

    for payload in (f8 + f16m, f8 + f8, f8 + f0, unk_8 + f8, f8 + b"garbage"):
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="trailing|concatenated"):
                decompress(payload, 8, CompressionType.ZSTD)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 1024 * 1024


def test_p03_lz4_impossible_expansion_rejected_before_allocating():
    """20 B LZ4 payload claiming orig_size=256 MiB must reject before allocating."""
    import lz4.block

    payload = lz4.block.compress(b"hello world!" * 2, store_size=False)
    assert len(payload) <= 32
    orig_size = 256 * 1024 * 1024

    for fn in (
        lambda: decompress(payload, orig_size, CompressionType.LZ4),
        lambda: Compressor(CompressionType.LZ4).decompress(payload, orig_size),
    ):
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="maximum possible expansion"):
                fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 1024 * 1024, f"LZ4 pre-allocated {peak:,} bytes!"


# ============================================================
# 2. P0-4: CRC = 0 tamper bypass & SHARD_FLAG_HAS_CHECKSUMS
# ============================================================


def test_p04_writers_set_shard_flag_has_checksums(tmp_path):
    """_encode_wshard, WShardStreamWriter, and _write_manifest_shard all set SHARD_FLAG_HAS_CHECKSUMS."""
    ep = _minimal_episode()
    raw = _encode_wshard(ep)
    assert struct.unpack_from("<H", raw, 6)[0] & SHARD_FLAG_HAS_CHECKSUMS

    stream_path = tmp_path / "stream.wshard"
    defs = [StreamChannelDef("s", DType.FLOAT32, [2])]
    with WShardStreamWriter(stream_path, "stream-ep", defs) as w:
        w.begin_episode("Env")
        w.write_timestep(0, {"s": np.zeros(2, dtype=np.float32)}, {}, 0.0, True)
    stream_raw = stream_path.read_bytes()
    assert struct.unpack_from("<H", stream_raw, 6)[0] & SHARD_FLAG_HAS_CHECKSUMS

    chunk_dir = tmp_path / "chunked"
    cw = ChunkedEpisodeWriter(str(chunk_dir), "ch-ep", chunk_size_t=4)
    cw.write_episode_chunked(ep)
    mpath = cw.finalize_manifest()
    mraw = mpath.read_bytes()
    assert struct.unpack_from("<H", mraw, 6)[0] & SHARD_FLAG_HAS_CHECKSUMS


def test_p04_crc_zero_tamper_rejected_when_has_checksums_set(tmp_path):
    """Tampering signal/s and zeroing entry.checksum=0 when SHARD_FLAG_HAS_CHECKSUMS is set
    must be rejected by load_wshard (memory + streaming) AND wshard verify CLI."""
    p = tmp_path / "tamper_crc0.wshard"
    save_wshard(_minimal_episode(), p)
    buf = bytearray(p.read_bytes())

    # Confirm writer set SHARD_FLAG_HAS_CHECKSUMS
    assert struct.unpack_from("<H", buf, 6)[0] & SHARD_FLAG_HAS_CHECKSUMS

    ec = struct.unpack_from("<I", buf, 12)[0]
    st_off = struct.unpack_from("<Q", buf, 16)[0]
    patched = False
    for i in range(ec):
        e_off = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        e = _parse_index_entry(bytes(buf[e_off : e_off + INDEX_ENTRY_SIZE]))
        name = buf[st_off + e["name_offset"] : st_off + e["name_offset"] + e["name_len"]].decode()
        if name == "signal/s":
            buf[e["data_offset"]] ^= 0xFF
            struct.pack_into("<I", buf, e_off + 40, 0)  # zero checksum!
            patched = True
            break
    assert patched
    p.write_bytes(bytes(buf))

    with pytest.raises(ValueError, match="[Cc]hecksum"):
        load_wshard(io.BytesIO(bytes(buf)))
    with pytest.raises(ValueError, match="[Cc]hecksum"):
        load_wshard(p, channels=["s"])
    assert _run_verify(p) == 1


# ============================================================
# 3. P1-1: Structural header & index parity
# ============================================================


def _assert_all_readers_reject(tmp_path: Path, raw: bytes, match: str) -> None:
    p = tmp_path / "bad_struct.wshard"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match=match):
        load_wshard(io.BytesIO(raw))
    with pytest.raises(ValueError, match=match):
        load_wshard(p, channels=["s"])
    assert _run_verify(p) == 1


def test_p11_invalid_alignment_rejected(tmp_path):
    raw = bytearray(_encode_wshard(_minimal_episode()))
    raw[8] = 7
    _assert_all_readers_reject(tmp_path, bytes(raw), match="alignment")


def test_p11_trailing_garbage_rejected(tmp_path):
    raw = bytearray(_encode_wshard(_minimal_episode()))
    raw.extend(b"TRAILING_GARBAGE")
    _assert_all_readers_reject(tmp_path, bytes(raw), match="[Tt]railing")


def test_p11_overlapping_block_spans_rejected(tmp_path):
    """Overlapping non-empty block spans must be rejected even when CRCs are valid."""
    raw = bytearray(_encode_wshard(_minimal_episode()))
    # Point entry 1's (data_offset, disk_size, orig_size, checksum) to overlap entry 0's span.
    e0 = _parse_index_entry(bytes(raw[HEADER_SIZE : HEADER_SIZE + INDEX_ENTRY_SIZE]))
    e1_off = HEADER_SIZE + INDEX_ENTRY_SIZE
    struct.pack_into("<Q", raw, e1_off + 16, e0["data_offset"])
    struct.pack_into("<Q", raw, e1_off + 24, e0["disk_size"])
    struct.pack_into("<Q", raw, e1_off + 32, e0["orig_size"])
    struct.pack_into("<I", raw, e1_off + 40, e0["checksum"])
    _assert_all_readers_reject(tmp_path, bytes(raw), match="[Oo]verlapping")


@pytest.mark.parametrize("bad_flag", [BLOCK_FLAG_ZSTD, BLOCK_FLAG_LZ4])
def test_p11_codec_flag_without_compressed_rejected(tmp_path, bad_flag):
    raw = bytearray(_encode_wshard(_minimal_episode()))
    struct.pack_into("<H", raw, HEADER_SIZE + 14, bad_flag)
    _assert_all_readers_reject(tmp_path, bytes(raw), match="BLOCK_FLAG_COMPRESSED")


def test_p11_uncompressed_disk_size_ne_orig_size_rejected(tmp_path):
    raw = bytearray(_encode_wshard(_minimal_episode()))
    e0_orig = struct.unpack_from("<Q", raw, HEADER_SIZE + 32)[0]
    struct.pack_into("<Q", raw, HEADER_SIZE + 32, e0_orig + 8)
    _assert_all_readers_reject(tmp_path, bytes(raw), match="disk_size.*orig_size")


# ============================================================
# 4. P1-2: Chunked manifest symlink escape & empty/dot URIs
# ============================================================


def test_p12_chunked_manifest_symlink_escape_and_dot_uris_rejected(tmp_path):
    inside = tmp_path / "inside"
    outside = tmp_path / "outside"
    inside.mkdir()
    outside.mkdir()

    # Create a real valid .wshard outside the manifest directory.
    secret_ep = Episode(id="secret_ep", env_id="outside", length=2)
    secret_ep.observations["s"] = Channel("s", DType.FLOAT32, [], np.zeros(2, dtype=np.float32))
    outside_target = outside / "target.wshard"
    save_wshard(secret_ep, outside_target)

    # Create a normal chunked episode inside/ so we have a valid manifest structure.
    cw = ChunkedEpisodeWriter(str(inside), "ep", chunk_size_t=2)
    cw.write_episode_chunked(_minimal_episode(T=2))
    manifest_path = cw.finalize_manifest()

    # Plant a symlink inside/link.wshard -> ../outside/target.wshard
    symlink_path = inside / "link.wshard"
    os.symlink(os.path.relpath(outside_target, inside), symlink_path)

    reader = ChunkedEpisodeReader(str(manifest_path))
    reader.load_manifest()

    for bad_uri in ("link.wshard", "", ".", "./", "../outside/target.wshard"):
        reader.manifest.chunks[0]["uri"] = bad_uri
        with pytest.raises(ValueError, match="Unsafe chunk URI"):
            reader.load_chunk(0, verify=False)
        with pytest.raises(ValueError, match="Unsafe chunk URI"):
            reader.load_chunk(0, verify=True)
        with pytest.raises(ValueError, match="Unsafe chunk URI"):
            validate_chunk_chain(reader.manifest, str(inside))


# ============================================================
# 5. P1-4: Legacy meta/wshard omen_channels / uncert_channels
# ============================================================


def test_p14_legacy_omen_and_uncert_channels_synthetic(tmp_path):
    """Legacy meta/wshard omen_channels/uncert_channels decode typed tensors (not u8)."""
    T, D = 5, 4
    omen_arr = np.arange(T * D, dtype=np.float32).reshape(T, D)
    uncert_arr = np.linspace(0.1, 1.0, T * D, dtype=np.float32).reshape(T, D)
    sig_arr = np.zeros((T, 2), dtype=np.float32)

    blocks = {
        "meta/wshard": json.dumps(
            {
                "format": "W-SHARD",
                "version": "0.1",
                "endianness": "little",
                "omen_channels": [
                    {"block": "omen/latent/dyn_v1", "dtype": "f32", "shape": [D]}
                ],
                "uncert_channels": [
                    {
                        "block": "uncert/latent/dyn_v1/variance",
                        "dtype": "f32",
                        "shape": [D],
                    }
                ],
            }
        ).encode(),
        "meta/episode": json.dumps(
            {
                "episode_id": "legacy-omen",
                "env_id": "pusht",
                "length_T": T,
                "timebase": {"type": "ticks", "tick_hz": 10},
            }
        ).encode(),
        "meta/channels": json.dumps(
            {
                "channels": [
                    {"id": "s", "dtype": "f32", "shape": [2], "signal_block": "signal/s"}
                ]
            }
        ).encode(),
        "signal/s": sig_arr.tobytes(),
        "omen/latent/dyn_v1": omen_arr.tobytes(),
        "uncert/latent/dyn_v1/variance": uncert_arr.tobytes(),
    }

    names = sorted(blocks)
    st = bytearray()
    name_offs = {}
    for n in names:
        name_offs[n] = len(st)
        st.extend(n.encode("utf-8"))
    st_off = HEADER_SIZE + len(names) * INDEX_ENTRY_SIZE
    ds_off = st_off + len(st)
    pad = (DEFAULT_ALIGNMENT - (ds_off % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_off += pad

    cur = ds_off
    blk_offs = {}
    for n in names:
        blk_offs[n] = cur
        blen = len(blocks[n])
        cur += blen + (DEFAULT_ALIGNMENT - (blen % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT

    header = bytearray(HEADER_SIZE)
    header[0:4] = MAGIC
    header[4] = VERSION
    header[5] = ROLE_WSHARD
    struct.pack_into("<H", header, 6, SHARD_FLAG_HAS_CHECKSUMS)
    header[8] = DEFAULT_ALIGNMENT
    struct.pack_into("<H", header, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", header, 12, len(names))
    struct.pack_into("<Q", header, 16, st_off)
    struct.pack_into("<Q", header, 24, ds_off)
    struct.pack_into("<Q", header, 40, cur)

    index = bytearray()
    for n in names:
        e = bytearray(INDEX_ENTRY_SIZE)
        struct.pack_into("<Q", e, 0, xxhash.xxh64(n.encode("utf-8")).intdigest())
        struct.pack_into("<I", e, 8, name_offs[n])
        struct.pack_into("<H", e, 12, len(n))
        struct.pack_into("<Q", e, 16, blk_offs[n])
        struct.pack_into("<Q", e, 24, len(blocks[n]))
        struct.pack_into("<Q", e, 32, len(blocks[n]))
        struct.pack_into("<I", e, 40, compute_crc32(blocks[n]))
        index.extend(e)

    out = bytearray(header)
    out.extend(index)
    out.extend(st)
    out.extend(b"\x00" * pad)
    for n in names:
        d = blocks[n]
        out.extend(d)
        out.extend(b"\x00" * ((DEFAULT_ALIGNMENT - (len(d) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT))

    ep = load_wshard(io.BytesIO(bytes(out)))
    omen_ch = ep.omens["latent"]["dyn_v1"]
    uncert_ch = ep.uncerts["latent"]["dyn_v1"]["variance"]
    assert omen_ch.dtype == DType.FLOAT32
    assert omen_ch.shape == [D]
    np.testing.assert_array_equal(omen_ch.data, omen_arr)
    assert uncert_ch.dtype == DType.FLOAT32
    assert uncert_ch.shape == [D]
    np.testing.assert_array_equal(uncert_ch.data, uncert_arr)


def test_p14_real_pusht_derived_omen_and_uncert_decoded_as_float32_32():
    """Real /home/omen/wsrl-lab/pusht-derived/episode_000000.wshard decodes
    omen/latent/dyn_v1 and uncert/latent/dyn_v1/variance as float32[32], not u8."""
    path = Path("/home/omen/wsrl-lab/pusht-derived/episode_000000.wshard")
    if not path.exists():
        pytest.skip(f"Real dataset file not present: {path}")

    ep = load_wshard(path)
    omen_ch = ep.omens["latent"]["dyn_v1"]
    uncert_ch = ep.uncerts["latent"]["dyn_v1"]["variance"]
    assert omen_ch.dtype == DType.FLOAT32
    assert omen_ch.shape == [32]
    assert omen_ch.data.ndim == 2 and omen_ch.data.shape[1] == 32
    assert uncert_ch.dtype == DType.FLOAT32
    assert uncert_ch.shape == [32]
    assert uncert_ch.data.ndim == 2 and uncert_ch.data.shape[1] == 32


# ============================================================
# 6. P1-5: lanes=["residual"], channels=["obs/rgb"] parity
# ============================================================


def test_p15_hierarchical_residual_channel_filter_parity(tmp_path):
    """lanes=['residual'], channels=['obs/rgb'] must match residual/obs/rgb/sign2nddiff."""
    T = 8
    ep = Episode(id="hier-res", length=T)
    ep.observations["obs/rgb"] = Channel(
        "obs/rgb", DType.UINT8, [1], np.arange(T, dtype=np.uint8).reshape(T, 1)
    )
    ep.observations["obs/depth"] = Channel(
        "obs/depth", DType.UINT8, [1], np.arange(T, dtype=np.uint8).reshape(T, 1)
    )
    signs = np.array([1, -1, 1, 1, -1, -1, 1, -1], dtype=np.int8)
    ep.residuals["obs/rgb"] = Residual("obs/rgb", "sign2nddiff", pack_residual_bits(signs))
    ep.residuals["obs/depth"] = Residual("obs/depth", "sign2nddiff", pack_residual_bits(signs))

    path = tmp_path / "hier_res.wshard"
    save_wshard(ep, path)
    raw = path.read_bytes()

    for loaded in (
        load_wshard(path, lanes=["residual"], channels=["obs/rgb"]),
        load_wshard(io.BytesIO(raw), lanes=["residual"], channels=["obs/rgb"]),
    ):
        assert list(loaded.residuals.keys()) == ["obs/rgb"]
        assert loaded.observations == {}


# ============================================================
# 7. P1-8: Chunked parity (prev_identity on chunk 0 + unprov chunk 0..K provenance)
# ============================================================


def test_p18_chunk0_preserves_prev_identity_from_episode_provenance(tmp_path):
    """write_episode_chunked must preserve base.prev_identity on chunk 0 and chain chunks 1..K."""
    T = 6
    ep = _minimal_episode(T=T)
    prev_ep_id = "a" * 64
    ep.provenance = Provenance(
        run_id="cross-ep",
        epoch=1,
        first_seq=10,
        last_seq=15,
        start_state="b" * 64,
        end_state="c" * 64,
        prev_identity=prev_ep_id,
    )
    writer = ChunkedEpisodeWriter(str(tmp_path), "chain-prev", chunk_size_t=2)
    paths = writer.write_episode_chunked(ep)
    writer.finalize_manifest()

    assert len(paths) == 3
    p0 = episode_provenance(paths[0])
    p1 = episode_provenance(paths[1])
    p2 = episode_provenance(paths[2])
    assert p0 is not None and p0.prev_identity == prev_ep_id
    assert p1 is not None and p1.prev_identity == episode_identity(paths[0])
    assert p2 is not None and p2.prev_identity == episode_identity(paths[1])
    validate_chunk_chain(writer.manifest, str(tmp_path))


def test_p18_unprov_chunks_attach_seq_provenance_on_every_chunk_including_chunk0(tmp_path):
    """When episode.provenance is None, EVERY chunk (including chunk 0) attaches
    {first_seq, last_seq, prev_identity} matching Go wshard_chunked.go."""
    ep = _minimal_episode(T=5)
    assert ep.provenance is None

    writer = ChunkedEpisodeWriter(str(tmp_path), "unprov", chunk_size_t=2)
    paths = writer.write_episode_chunked(ep)
    writer.finalize_manifest()

    assert len(paths) == 3
    provs = [episode_provenance(p) for p in paths]
    assert all(p is not None for p in provs)
    assert [(p.first_seq, p.last_seq) for p in provs] == [(0, 1), (2, 3), (4, 4)]
    assert provs[0].prev_identity == ""
    assert provs[1].prev_identity == episode_identity(paths[0])
    assert provs[2].prev_identity == episode_identity(paths[1])
    validate_chunk_chain(writer.manifest, str(tmp_path))


def test_p18_chunk_size_one_chunk0_timestep_range_roundtrip(tmp_path):
    """chunk_size_t=1 produces timestep_range=[0, 0] and first_seq=0, last_seq=0 on chunk 0."""
    ep = _minimal_episode(T=2)
    writer = ChunkedEpisodeWriter(str(tmp_path), "cs1", chunk_size_t=1)
    paths = writer.write_episode_chunked(ep)
    writer.finalize_manifest()

    c0 = load_wshard(paths[0])
    assert c0.chunk_index == 0
    assert c0.timestep_range == [0, 0]
    assert c0.provenance is not None
    assert (c0.provenance.first_seq, c0.provenance.last_seq) == (0, 0)
    validate_chunk_chain(writer.manifest, str(tmp_path))


# ============================================================
# 8. P2-1: _canonjson deep nesting, non-scalar ndarray, docstring
# ============================================================


def test_p21_canonjson_deep_nesting_raises_canon_error_not_recursion_error():
    """Deeply nested structures must raise CanonError cleanly, never raw RecursionError."""
    nested: list = []
    cur = nested
    for _ in range(600):
        nxt: list = []
        cur.append(nxt)
        cur = nxt

    with pytest.raises(CanonError, match="depth"):
        canon_json(nested)
    with pytest.raises(CanonError, match="depth"):
        from_json_loose(nested)


def test_p21_canonjson_non_scalar_ndarray_raises_canon_error_not_value_error():
    """Non-scalar np.ndarray must raise CanonError (not raw ValueError from .item())."""
    for arr in (np.array([1, 2, 3]), np.array([42]), np.zeros((2, 2))):
        with pytest.raises(CanonError, match="unsupported type"):
            canon_json(arr)
        with pytest.raises(CanonError, match="unsupported type"):
            from_json_loose(arr)

    # True numpy scalars still work
    assert canon_json(np.int64(7)) == "7"
    assert canon_json(np.float64(1.5)) == "1.5"
    assert canon_json(np.bool_(True)) == "true"


def test_p21_canonjson_docstring_specifies_glyph_spec_canon():
    assert "glyph SPEC-CANON" in (_canonjson.__doc__ or "")


# ============================================================
# 9. P2-4: wshard verify streams per-entry without full-file slurp
# ============================================================


def test_p24_cli_verify_streams_without_full_file_slurp(tmp_path):
    """cmd_verify (plain and --identity) must seek & stream uncompressed blocks without slurping."""
    # Create an episode with an 8 MiB uncompressed block
    n_bytes = 8 * 1024 * 1024
    ep = Episode(
        id="big-verify",
        length=n_bytes,
        observations={
            "blob": Channel(
                name="blob",
                dtype=DType.UINT8,
                shape=[],
                data=np.zeros(n_bytes, dtype=np.uint8),
            )
        },
    )
    path = tmp_path / "big.wshard"
    save_wshard(ep, path, compression=CompressionType.NONE)
    expected_id = episode_identity(path)
    del ep

    tracemalloc.start()
    try:
        rc1 = _run_verify(path)
        rc2 = _run_verify(path, identity=True, expected=expected_id)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert rc1 == 0
    assert rc2 == 0
    # 8 MiB file verified (including --identity) with peak Python memory well below file size
    assert peak < 4 * 1024 * 1024, f"cmd_verify slurped file: peak={peak:,} bytes!"
