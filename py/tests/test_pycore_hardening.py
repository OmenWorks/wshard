"""
Core hardening tests for Chain 1 (py-core):
  - Chunked writer full-lane slicing, fail-closed chain verification, single-read iter_chunks,
    verified load_chunk, and manifest CRC/bounds validation
  - Streaming writer compression, 32-byte alignment on every data block, action shape validation,
    and identity parity with save_wshard across NONE / ZSTD / LZ4
  - Episode.truncations roundtrip, Episode.clone() deep copy, _encode_tensor dtype validation
  - Direct-seek episode_identity & episode_provenance (no whole-file slurp)
  - Atomic save_wshard
  - content_type preservation (entry[44:46]) & ShardFlagHasContentTypes (0x0080)
  - lanes= pre-seek selective filter (closed 9-lane set + real pusht-derived test)
  - Canonical parity edge cases (<, >, &, empty env_id, total_chunks=None, timestamps_ns, missing reward/done)
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest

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
    TimebaseSpec,
    TimebaseType,
    WShardStreamWriter,
    episode_identity,
    episode_provenance,
    load_wshard,
    pack_multidim_residual_bitmask,
    pack_residual_bits,
    save_wshard,
    unpack_multidim_residual_bitmask,
    unpack_residual_bits,
    verify_identity,
)
from wshard.chunked import validate_chunk_chain
from wshard.compress import BLOCK_FLAG_COMPRESSED, BLOCK_FLAG_LZ4, BLOCK_FLAG_ZSTD
from wshard.wshard import (
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_VIDEO,
    DEFAULT_ALIGNMENT,
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
    SHARD_FLAG_HAS_CHECKSUMS,
    SHARD_FLAG_HAS_CONTENT_TYPES,
    _encode_wshard,
    _parse_index_entry,
    _read_blocks,
    compute_crc32,
)


# ============================================================
# 1. Chunked writer & fail-closed chain verification
# ============================================================


def test_chunked_writer_slices_all_lanes(tmp_path):
    """write_episode_chunked must slice observations, actions, rewards, terminations,
    truncations, omens, uncerts, and residuals (both 1D and multidim bitmask)."""
    T, D = 20, 4
    rng = np.random.default_rng(123)
    ep = Episode(id="all-lanes", length=T, env_id="LaneEnv-v1")
    obs = rng.standard_normal((T, D)).astype(np.float32)
    act = rng.standard_normal((T, 2)).astype(np.float32)
    rew = rng.standard_normal(T).astype(np.float32)
    done = np.zeros(T, dtype=np.bool_)
    done[-1] = True
    trunc = np.zeros(T, dtype=np.bool_)
    trunc[9] = True
    omen = rng.standard_normal((T, D)).astype(np.float32)
    uncert = np.abs(rng.standard_normal((T, D)).astype(np.float32))
    sgn_2d = np.where(rng.standard_normal((T, D)) > 0, 1, -1).astype(np.int8)

    ep.observations["state"] = Channel("state", DType.FLOAT32, [D], obs)
    ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [2], act)
    ep.rewards = Channel("reward", DType.FLOAT32, [], rew)
    ep.terminations = Channel("done", DType.BOOL, [], done)
    ep.truncations = Channel("truncation", DType.BOOL, [], trunc)
    ep.omens["state"] = {"wm": Channel("omen/state/wm", DType.FLOAT32, [D], omen)}
    ep.uncerts["state"] = {
        "wm": {"var": Channel("uncert/state/wm/var", DType.FLOAT32, [D], uncert)}
    }
    ep.residuals["state"] = Residual(
        "state", "sign2nddiff", pack_multidim_residual_bitmask(sgn_2d)
    )
    ep.provenance = Provenance(run_id="chunk-all-lanes", epoch=1, first_seq=0, last_seq=T - 1)

    writer = ChunkedEpisodeWriter(str(tmp_path), "all-lanes", chunk_size_t=7)
    writer.write_episode_chunked(ep)
    manifest_path = writer.finalize_manifest()
    validate_chunk_chain(writer.manifest, str(tmp_path))

    reader = ChunkedEpisodeReader(str(manifest_path))
    chunks = list(reader.iter_chunks())
    assert len(chunks) == 3

    np.testing.assert_array_equal(np.concatenate([c.observations["state"].data for c in chunks]), obs)
    np.testing.assert_array_equal(np.concatenate([c.actions["ctrl"].data for c in chunks]), act)
    np.testing.assert_array_equal(np.concatenate([c.rewards.data for c in chunks]), rew)
    np.testing.assert_array_equal(np.concatenate([c.terminations.data for c in chunks]), done)
    np.testing.assert_array_equal(np.concatenate([c.truncations.data for c in chunks]), trunc)
    np.testing.assert_array_equal(np.concatenate([c.omens["state"]["wm"].data for c in chunks]), omen)
    np.testing.assert_array_equal(
        np.concatenate([c.uncerts["state"]["wm"]["var"].data for c in chunks]), uncert
    )
    res_unpacked = [
        unpack_multidim_residual_bitmask(c.residuals["state"].data, c.length, D)
        for c in chunks
    ]
    np.testing.assert_array_equal(np.concatenate(res_unpacked), sgn_2d)


def test_validate_chunk_chain_fails_closed_on_tamper_forged_manifest_and_stripped_prov(tmp_path):
    """validate_chunk_chain MUST verify on disk and fail closed on:
    1) forged payload with recomputed CRC,
    2) forged manifest identity,
    3) non-first chunk missing meta/provenance."""
    T = 10
    ep = Episode(id="chain-sec", length=T)
    ep.observations["s"] = Channel("s", DType.FLOAT32, [], np.arange(T, dtype=np.float32))
    ep.provenance = Provenance(run_id="r1", epoch=1, first_seq=0, last_seq=T - 1)

    writer = ChunkedEpisodeWriter(str(tmp_path), "chain-sec", chunk_size_t=5)
    paths = writer.write_episode_chunked(ep)
    writer.finalize_manifest()
    validate_chunk_chain(writer.manifest, str(tmp_path))  # baseline passes

    # (a) Stripping meta/provenance from chunk 1 must FAIL CLOSED (not silently skip!)
    chunk1_no_prov = load_wshard(paths[1])
    chunk1_no_prov.provenance = None
    c1_backup = paths[1].read_bytes()
    save_wshard(chunk1_no_prov, paths[1])
    with pytest.raises(ValueError, match="no meta/provenance"):
        validate_chunk_chain(writer.manifest, str(tmp_path))
    paths[1].write_bytes(c1_backup)

    # (b) Tampering chunk 0 payload (with recomputed CRC) must FAIL via verify_identity
    c0_backup = paths[0].read_bytes()
    buf = bytearray(c0_backup)
    ec = struct.unpack_from("<I", buf, 12)[0]
    st_off = struct.unpack_from("<Q", buf, 16)[0]
    for i in range(ec):
        off = HEADER_SIZE + i * INDEX_ENTRY_SIZE
        e = _parse_index_entry(bytes(buf[off : off + INDEX_ENTRY_SIZE]))
        name = buf[st_off + e["name_offset"] : st_off + e["name_offset"] + e["name_len"]].decode()
        if name == "signal/s":
            buf[e["data_offset"]] ^= 0xFF
            blk = bytes(buf[e["data_offset"] : e["data_offset"] + e["disk_size"]])
            struct.pack_into("<I", buf, off + 40, compute_crc32(blk))
            break
    paths[0].write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_chunk_chain(writer.manifest, str(tmp_path))
    paths[0].write_bytes(c0_backup)

    # (c) Forging manifest entry["identity"] must FAIL
    orig_id = writer.manifest.chunks[0]["identity"]
    writer.manifest.chunks[0]["identity"] = "0" * 64
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_chunk_chain(writer.manifest, str(tmp_path))
    writer.manifest.chunks[0]["identity"] = orig_id


def test_chunked_reader_load_chunk_verifies_and_iter_reads_once(tmp_path, monkeypatch):
    """load_chunk verifies identity by default, and iter_chunks reads each file only once."""
    T = 12
    ep = Episode(id="read-once", length=T)
    ep.observations["s"] = Channel("s", DType.FLOAT32, [], np.arange(T, dtype=np.float32))
    writer = ChunkedEpisodeWriter(str(tmp_path), "read-once", chunk_size_t=4)
    paths = writer.write_episode_chunked(ep)
    manifest_path = writer.finalize_manifest()

    reader = ChunkedEpisodeReader(str(manifest_path))
    reader.load_manifest()

    # Count read_bytes calls on chunk files during iter_chunks
    read_counts: dict[str, int] = {}
    orig_read_bytes = Path.read_bytes

    def counting_read_bytes(self: Path) -> bytes:
        read_counts[self.name] = read_counts.get(self.name, 0) + 1
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    loaded = list(reader.iter_chunks())
    assert len(loaded) == 3
    for p in paths:
        assert read_counts.get(p.name, 0) == 1, f"{p.name} was read {read_counts.get(p.name)} times!"
    monkeypatch.undo()

    # Tamper chunk 1 (reseal with different data) -> load_chunk(1, verify=True) must reject!
    c1 = load_wshard(paths[1])
    c1.observations["s"].data = np.full(c1.length, -999.0, dtype=np.float32)
    save_wshard(c1, paths[1])
    with pytest.raises(ValueError, match="identity mismatch"):
        reader.load_chunk(1, verify=True)
    # verify=False skips identity check
    assert reader.load_chunk(1, verify=False).observations["s"].data[0] == -999.0


def test_chunked_manifest_crc_checked(tmp_path):
    """load_manifest must reject a corrupted manifest CRC32C."""
    T = 4
    ep = Episode(id="m-crc", length=T)
    ep.observations["s"] = Channel("s", DType.FLOAT32, [], np.arange(T, dtype=np.float32))
    writer = ChunkedEpisodeWriter(str(tmp_path), "m-crc", chunk_size_t=4)
    writer.write_episode_chunked(ep)
    manifest_path = writer.finalize_manifest()

    buf = bytearray(manifest_path.read_bytes())
    buf[-1] ^= 0xFF
    manifest_path.write_bytes(bytes(buf))

    with pytest.raises(ValueError, match="[Cc]hecksum"):
        ChunkedEpisodeReader(str(manifest_path)).load_manifest()


# ============================================================
# 2. Streaming writer compression, alignment, validation & parity
# ============================================================


@pytest.mark.parametrize("comp", [CompressionType.NONE, CompressionType.ZSTD, CompressionType.LZ4])
def test_streaming_writer_compresses_aligns_and_matches_batch_identity(tmp_path, comp):
    """WShardStreamWriter must:
    1) match save_wshard's episode_identity across NONE, ZSTD, and LZ4,
    2) compress data blocks and set explicit ZSTD/LZ4 flag bits on data & meta blocks,
    3) 32-byte align EVERY block on disk."""
    T = 128
    obs = np.zeros((T, 8), dtype=np.float32)  # highly compressible
    act = np.ones((T, 4), dtype=np.float32)
    rew = np.arange(T, dtype=np.float32)
    done = np.array([False] * (T - 1) + [True], dtype=np.bool_)

    batch_ep = Episode(id="stream-parity", length=T, env_id="StreamEnv-v0")
    batch_ep.observations["state"] = Channel("state", DType.FLOAT32, [8], obs)
    batch_ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [4], act)
    batch_ep.rewards = Channel("reward", DType.FLOAT32, [], rew)
    batch_ep.terminations = Channel("done", DType.BOOL, [], done)
    batch_path = tmp_path / f"batch_{comp.value}.wshard"
    save_wshard(batch_ep, batch_path, compression=comp)

    stream_path = tmp_path / f"stream_{comp.value}.wshard"
    defs = [
        StreamChannelDef("state", DType.FLOAT32, [8]),
        StreamChannelDef("ctrl", DType.FLOAT32, [4]),
    ]
    with WShardStreamWriter(stream_path, "stream-parity", defs, compression=comp) as w:
        w.begin_episode(env_id="StreamEnv-v0")
        for t in range(T):
            w.write_timestep(
                t=t,
                observations={"state": obs[t]},
                actions={"ctrl": act[t]},
                reward=float(rew[t]),
                done=bool(done[t]),
            )

    assert verify_identity(stream_path) == verify_identity(batch_path)

    # Check alignment on EVERY block & explicit compression flags
    raw = stream_path.read_bytes()
    ec = struct.unpack_from("<I", raw, 12)[0]
    st_off = struct.unpack_from("<Q", raw, 16)[0]
    expected_codec_bit = (
        BLOCK_FLAG_ZSTD if comp == CompressionType.ZSTD else BLOCK_FLAG_LZ4 if comp == CompressionType.LZ4 else 0
    )
    compressed_data_blocks = 0
    for i in range(ec):
        e = _parse_index_entry(raw[HEADER_SIZE + i * INDEX_ENTRY_SIZE : HEADER_SIZE + (i + 1) * INDEX_ENTRY_SIZE])
        name = raw[st_off + e["name_offset"] : st_off + e["name_offset"] + e["name_len"]].decode()
        assert e["data_offset"] % DEFAULT_ALIGNMENT == 0, f"Block {name!r} offset {e['data_offset']} not 32B aligned"
        if e["flags"] & BLOCK_FLAG_COMPRESSED:
            assert (e["flags"] & expected_codec_bit) == expected_codec_bit, (
                f"Block {name!r} missing explicit codec bit (flags=0x{e['flags']:04x})"
            )
            if name.startswith(("signal/", "action/")):
                compressed_data_blocks += 1

    if comp != CompressionType.NONE:
        assert compressed_data_blocks >= 2, "Streaming data blocks were not compressed!"


def test_streaming_validates_action_shape(tmp_path):
    """WShardStreamWriter.write_timestep must reject action shape mismatches."""
    path = tmp_path / "bad_act.wshard"
    defs = [
        StreamChannelDef("state", DType.FLOAT32, [3]),
        StreamChannelDef("ctrl", DType.FLOAT32, [2]),
    ]
    w = WShardStreamWriter(path, "bad-act", defs)
    w.begin_episode()
    try:
        with pytest.raises(ValueError, match="Shape mismatch for action"):
            w.write_timestep(
                t=0,
                observations={"state": np.zeros(3, dtype=np.float32)},
                actions={"ctrl": np.zeros(5, dtype=np.float32)},
                reward=0.0,
                done=False,
            )
    finally:
        if w._file:
            w._file.close()
        if w._partial_path.exists():
            w._partial_path.unlink()


# ============================================================
# 3. Core fixes: truncations, clone, _encode_tensor, direct seek, atomic save, content_type
# ============================================================


def test_truncations_roundtrip_and_v01_omission(tmp_path):
    """Episode.truncations roundtrips as 'truncation' block and is omitted when None."""
    T = 6
    ep = Episode(id="trunc-ep", length=T)
    ep.observations["x"] = Channel("x", DType.FLOAT32, [], np.arange(T, dtype=np.float32))
    ep.terminations = Channel("done", DType.BOOL, [], np.array([False] * T, dtype=np.bool_))
    p_no = tmp_path / "no_trunc.wshard"
    save_wshard(ep, p_no)
    assert "truncation" not in _read_blocks(p_no.read_bytes())
    assert load_wshard(p_no).truncations is None

    trunc = np.array([False, False, False, False, False, True], dtype=np.bool_)
    ep.truncations = Channel("truncation", DType.BOOL, [], trunc)
    p_yes = tmp_path / "with_trunc.wshard"
    save_wshard(ep, p_yes)
    assert "truncation" in _read_blocks(p_yes.read_bytes())
    loaded = load_wshard(p_yes)
    assert loaded.truncations is not None
    assert loaded.truncations.dtype == DType.BOOL
    np.testing.assert_array_equal(loaded.truncations.data, trunc)


def test_episode_clone_deep_copies_provenance_metadata_and_truncations():
    """Episode.clone() must deep-copy provenance, metadata, and truncations."""
    ep = Episode(id="clone-ep", length=4)
    ep.observations["x"] = Channel("x", DType.FLOAT32, [], np.arange(4, dtype=np.float32))
    ep.truncations = Channel("trunc", DType.BOOL, [], np.array([False, False, False, True]))
    ep.provenance = Provenance(run_id="r0", epoch=2, source={"k": "v"})
    ep.metadata = {"nested": {"a": [1, 2]}}

    c = ep.clone()
    assert c.provenance == ep.provenance
    assert c.provenance is not ep.provenance
    c.provenance.run_id = "mutated"
    c.provenance.source["k"] = "mutated"
    assert ep.provenance.run_id == "r0"
    assert ep.provenance.source["k"] == "v"

    c.metadata["nested"]["a"].append(3)
    assert ep.metadata["nested"]["a"] == [1, 2]

    c.truncations.data[0] = True
    assert not ep.truncations.data[0]


def test_encode_tensor_rejects_dtype_mismatch(tmp_path):
    """_encode_tensor must raise ValueError when ch.data.dtype != ch.dtype."""
    ep = Episode(id="bad-dtype", length=4)
    ep.observations["x"] = Channel(
        name="x",
        dtype=DType.FLOAT32,
        shape=[],
        data=np.arange(4, dtype=np.float64),  # mismatch: float64 vs declared f32!
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        save_wshard(ep, tmp_path / "bad.wshard")


def test_direct_seek_episode_identity_and_provenance(tmp_path, monkeypatch):
    """episode_identity(path) and episode_provenance(path) must seek directly
    without slurping a multi-MB signal block."""
    T = 100
    big_obs = np.zeros((T, 64, 64, 3), dtype=np.uint8)  # ~1.2 MB
    ep = Episode(id="big-seek", length=T)
    ep.observations["rgb"] = Channel("rgb", DType.UINT8, [64, 64, 3], big_obs)
    ep.provenance = Provenance(run_id="seek-test", epoch=5)
    path = tmp_path / "big.wshard"
    save_wshard(ep, path)
    file_size = path.stat().st_size
    assert file_size > 1_000_000

    # Wrap open() to count total bytes read
    bytes_read = 0
    real_open = open

    class CountingFile:
        def __init__(self, f):
            self._f = f

        def read(self, n=-1):
            nonlocal bytes_read
            b = self._f.read(n)
            bytes_read += len(b)
            return b

        def seek(self, *a, **kw):
            return self._f.seek(*a, **kw)

        def fileno(self):
            return self._f.fileno()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return self._f.__exit__(*a)

    monkeypatch.setattr("builtins.open", lambda *a, **kw: CountingFile(real_open(*a, **kw)))
    ident = episode_identity(path)
    assert len(ident) == 64
    assert bytes_read < 10_000, f"episode_identity read {bytes_read} bytes of {file_size}!"

    bytes_read = 0
    prov = episode_provenance(path)
    assert prov == ep.provenance
    assert bytes_read < 10_000, f"episode_provenance read {bytes_read} bytes of {file_size}!"


def test_save_wshard_is_atomic(tmp_path):
    """Atomic save_wshard leaves no stray temp files and preserves original on error."""
    ep1 = Episode(id="v1", length=4)
    ep1.observations["x"] = Channel("x", DType.FLOAT32, [], np.ones(4, dtype=np.float32))
    target = tmp_path / "atomic.wshard"
    save_wshard(ep1, target)
    orig_bytes = target.read_bytes()

    # Attempt to overwrite with invalid episode (dtype mismatch fails during _encode_wshard)
    bad = Episode(id="v2", length=4)
    bad.observations["x"] = Channel("x", DType.FLOAT32, [], np.ones(4, dtype=np.int32))
    with pytest.raises(ValueError):
        save_wshard(bad, target)

    assert target.read_bytes() == orig_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["atomic.wshard"]


def test_content_type_preserved_and_v01_zeroed():
    """_encode_wshard leaves content_type=0 (with SHARD_FLAG_HAS_CHECKSUMS only) on v0.1,
    and writes entry[44:46] + ShardFlagHasContentTypes (0x0080) when non-zero content_types are supplied."""
    ep = Episode(id="ct-ep", length=4)
    ep.observations["cam"] = Channel("cam", DType.UINT8, [], np.arange(4, dtype=np.uint8))

    # v0.1 default: only SHARD_FLAG_HAS_CHECKSUMS set, SHARD_FLAG_HAS_CONTENT_TYPES clear, all content_type == 0
    raw_v01 = _encode_wshard(ep)
    assert struct.unpack_from("<H", raw_v01, 6)[0] == SHARD_FLAG_HAS_CHECKSUMS
    ec = struct.unpack_from("<I", raw_v01, 12)[0]
    for i in range(ec):
        e = _parse_index_entry(raw_v01[HEADER_SIZE + i * INDEX_ENTRY_SIZE : HEADER_SIZE + (i + 1) * INDEX_ENTRY_SIZE])
        assert e["content_type"] == 0

    # With explicit content types: header flag 0x0080 set and entry[44:46] matches
    raw_ct = _encode_wshard(
        ep,
        content_types={"signal/cam": CONTENT_TYPE_VIDEO, "meta/episode": CONTENT_TYPE_JSON},
    )
    assert (struct.unpack_from("<H", raw_ct, 6)[0] & SHARD_FLAG_HAS_CONTENT_TYPES) != 0
    st_off = struct.unpack_from("<Q", raw_ct, 16)[0]
    found = {}
    for i in range(ec):
        e = _parse_index_entry(raw_ct[HEADER_SIZE + i * INDEX_ENTRY_SIZE : HEADER_SIZE + (i + 1) * INDEX_ENTRY_SIZE])
        name = raw_ct[st_off + e["name_offset"] : st_off + e["name_offset"] + e["name_len"]].decode()
        found[name] = e["content_type"]
    assert found["signal/cam"] == CONTENT_TYPE_VIDEO
    assert found["meta/episode"] == CONTENT_TYPE_JSON
    assert found["time/ticks"] == 0


# ============================================================
# 4. lanes= pre-seek selective filter (ROBOTICS_V02_SPEC.md §3.2)
# ============================================================


def test_lanes_filter_validation_and_intersection(tmp_path):
    """lanes= rejects unknown lanes fail-closed and intersects cleanly with channels=."""
    T = 10
    ep = Episode(id="lanes-ep", length=T)
    ep.observations["a"] = Channel("a", DType.FLOAT32, [2], np.ones((T, 2), dtype=np.float32))
    ep.observations["b"] = Channel("b", DType.FLOAT32, [2], np.zeros((T, 2), dtype=np.float32))
    ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [1], np.ones((T, 1), dtype=np.float32))
    ep.rewards = Channel("reward", DType.FLOAT32, [], np.arange(T, dtype=np.float32))
    ep.terminations = Channel("done", DType.BOOL, [], np.zeros(T, dtype=np.bool_))
    ep.omens["a"] = {"m1": Channel("omen/a/m1", DType.FLOAT32, [2], np.full((T, 2), 2.0, dtype=np.float32))}
    ep.uncerts["a"] = {"m1": {"var": Channel("uncert/a/m1/var", DType.FLOAT32, [2], np.full((T, 2), 0.1, dtype=np.float32))}}
    ep.residuals["a"] = Residual("a", "sign2nddiff", pack_residual_bits(np.ones(T, dtype=np.int8)))

    path = tmp_path / "lanes.wshard"
    save_wshard(ep, path)

    # Unknown lane raises ValueError immediately
    with pytest.raises(ValueError, match="Unknown lane"):
        load_wshard(path, lanes=["bogus_lane"])

    # Residual-only lane load
    r_only = load_wshard(path, lanes=["residual"])
    assert r_only.observations == {}
    assert r_only.actions == {}
    assert r_only.rewards is None
    assert r_only.terminations is None
    assert r_only.omens == {}
    assert r_only.uncerts == {}
    assert "a" in r_only.residuals

    # Intersection: lanes=["signal", "omen"] + channels=["a"]
    inter = load_wshard(path, lanes=["signal", "omen"], channels=["a"])
    assert set(inter.observations.keys()) == {"a"}
    assert "a" in inter.omens and "m1" in inter.omens["a"]
    assert inter.actions == {}
    assert inter.rewards is None
    assert inter.uncerts == {}
    assert inter.residuals == {}

    # In-memory BytesIO path also enforces lanes
    mem_r = load_wshard(io.BytesIO(path.read_bytes()), lanes=["reward"])
    assert mem_r.rewards is not None
    assert mem_r.observations == {}
    assert mem_r.terminations is None


def test_lanes_filter_on_real_pusht_derived():
    """Verify lanes=['residual'] on real pusht-derived episode_000000.wshard."""
    derived = Path("/home/omen/wsrl-lab/pusht-derived/episode_000000.wshard")
    if not derived.exists():
        pytest.skip("real pusht-derived file not present on host")
    ep = load_wshard(derived, lanes=["residual"])
    assert ep.length == 161
    assert ep.observations == {}
    assert ep.omens == {}
    assert ep.uncerts == {}
    assert ep.rewards is None
    assert ep.terminations is None
    assert "latent" in ep.residuals
    assert len(ep.residuals["latent"].data) == 800


# ============================================================
# 5. Canonical parity edge cases
# ============================================================


def test_canonical_parity_edge_cases(tmp_path):
    """Test <, >, &, empty env_id, total_chunks=None, timestamps_ns, missing reward/done."""
    T = 5
    ep = Episode(
        id="ep<1>&2>3",
        env_id="",
        length=T,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS),
        chunk_index=0,
        total_chunks=None,
    )
    ep.observations["ch<a>&b"] = Channel(
        "ch<a>&b", DType.FLOAT32, [2], np.arange(T * 2, dtype=np.float32).reshape(T, 2)
    )
    ep.provenance = Provenance(run_id="r<>&", source={"note": "x<y&z>0"})

    path = tmp_path / "edge.wshard"
    save_wshard(ep, path)

    blocks = _read_blocks(path.read_bytes())
    # No HTML escaping of <, >, & in canonical meta blocks
    assert b"\\u003c" not in blocks["meta/episode"]
    assert b"\\u003e" not in blocks["meta/episode"]
    assert b"\\u0026" not in blocks["meta/episode"]
    assert b"ep<1>&2>3" in blocks["meta/episode"]

    meta_ep = json.loads(blocks["meta/episode"].decode("utf-8"))
    # Empty env_id always emitted (matches Go)
    assert "env_id" in meta_ep and meta_ep["env_id"] == ""
    # total_chunks=None omitted when chunk_index is set (matches Go omitempty)
    assert meta_ep["chunk_index"] == 0
    assert "total_chunks" not in meta_ep
    # timestamps_ns omits dt_ns and tick_hz (matches Go episodeTimebaseMeta)
    assert meta_ep["timebase"] == {"type": "timestamps_ns"}
    # Missing reward/done omitted cleanly
    assert "reward" not in blocks
    assert "done" not in blocks

    # Roundtrip + identity verification
    assert verify_identity(path) == episode_identity(path)
    loaded = load_wshard(path)
    assert loaded.id == "ep<1>&2>3"
    assert loaded.env_id == ""
    assert loaded.chunk_index == 0
    assert loaded.total_chunks is None
    assert loaded.timebase.type == TimebaseType.TIMESTAMPS_NS
    assert loaded.rewards is None
    assert loaded.terminations is None
    assert "ch<a>&b" in loaded.observations
    assert loaded.provenance == ep.provenance
