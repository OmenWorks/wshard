"""Comprehensive tests for W-SHARD Robotics v0.2 Pillar 3: First-Class Derived Overlays."""

from __future__ import annotations

import io
import json
from pathlib import Path
import numpy as np
import pytest

from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    OverlayConflictError,
    OverlayLinkError,
    OverlayMeta,
    Provenance,
    Residual,
    compute_error_residual,
    episode_identity,
    load_wshard,
    pack_multidim_residual_bitmask,
    save_overlay,
    save_wshard,
    verify_identity,
)
from wshard.wshard import _read_blocks

PUSHT_EP0 = Path("/home/omen/wsrl-lab/pusht-wshard/wshard/episode_000000.wshard")


def _make_base_episode(path: Path, ep_id: str = "base_ep", T: int = 32) -> tuple[Episode, str]:
    ep = Episode(id=ep_id, env_id="sim_v1", length=T)
    ep.observations["state"] = Channel(
        name="state",
        dtype=DType.FLOAT32,
        shape=[4],
        data=np.linspace(0, 1, T * 4, dtype=np.float32).reshape(T, 4),
    )
    ep.actions["ctrl"] = Channel(
        name="ctrl",
        dtype=DType.FLOAT32,
        shape=[2],
        data=np.zeros((T, 2), dtype=np.float32),
    )
    ep.rewards = Channel("reward", DType.FLOAT32, [], np.ones(T, dtype=np.float32))
    ep.terminations = Channel("done", DType.BOOL, [], np.zeros(T, dtype=np.bool_))
    ep.provenance = Provenance(run_id="base_run", epoch=1, source={"env": "sim_v1"})
    save_wshard(ep, path, compression=CompressionType.ZSTD)
    return ep, verify_identity(path)


def test_save_overlay_and_multi_overlay_merge(tmp_path):
    T = 32
    src_path = tmp_path / "base.wshard"
    base_ep, src_id = _make_base_episode(src_path, T=T)

    # Overlay 1: world model predictions + uncertainty + residual + truncation
    state = base_ep.observations["state"].data
    pred = state + 0.05
    var = np.full((T, 4), 0.01, dtype=np.float32)
    sgn = compute_error_residual(state, pred)
    trunc = np.zeros(T, dtype=np.bool_)
    trunc[-1] = True

    ov1 = Episode(id="base_ep:wm", length=T)
    ov1.omens["state"] = {"dyn_v1": Channel("omen/state/dyn_v1", DType.FLOAT32, [4], pred)}
    ov1.uncerts["state"] = {
        "dyn_v1": {"variance": Channel("uncert/state/dyn_v1/variance", DType.FLOAT32, [4], var)}
    }
    ov1.residuals["state"] = Residual(
        channel_id="state", type="sign2nddiff", data=pack_multidim_residual_bitmask(sgn)
    )
    ov1.truncations = Channel("truncation", DType.BOOL, [], trunc)

    ov1_path = tmp_path / "ov_wm.wshard"
    ov1_id = save_overlay(ov1, ov1_path, parent_path=src_path, overlay_kind="world_model")
    assert ov1_id == verify_identity(ov1_path)

    # Check overlay on-disk layout (§3.1): version 0.2, meta/overlay sealed, absent reward/done/time/ticks omitted
    ov1_blocks = _read_blocks(ov1_path.read_bytes())
    assert json.loads(ov1_blocks["meta/wshard"])["version"] == "0.2"
    assert "meta/overlay" in ov1_blocks
    assert "reward" not in ov1_blocks
    assert "done" not in ov1_blocks
    assert "time/ticks" not in ov1_blocks
    assert "truncation" in ov1_blocks
    meta_ov1 = json.loads(ov1_blocks["meta/overlay"])
    assert meta_ov1 == {
        "allow_override": False,
        "overlay_kind": "world_model",
        "parent_episode_id": "base_ep",
        "parent_identity": src_id,
        "schema": "wshard.overlay.v1",
    }

    # Overlay 2: event annotations (no tensor channels, length=0 allowed on overlay)
    ov2 = Episode(id="base_ep:ann", length=0)
    ov2.events["subtasks"] = EventTrack(
        name="subtasks",
        segments=[EventSegment(0, 500_000_000, "approach", {"annotator": "human"})],
    )
    ov2_path = tmp_path / "ov_ann.wshard"
    ov2_id = save_overlay(
        ov2, ov2_path, parent_identity=src_id, overlay_kind="annotations"
    )
    assert ov2_id == verify_identity(ov2_path)

    # Load base + both overlays with verify_links=True (default)
    merged = load_wshard(src_path, overlays=[ov1_path, ov2_path])
    assert merged.overlay is None
    assert merged.overlay_identities == [ov1_id, ov2_id]
    assert merged.provenance is not None and merged.provenance.run_id == "base_run"
    np.testing.assert_array_equal(merged.observations["state"].data, state)
    np.testing.assert_array_equal(merged.omens["state"]["dyn_v1"].data, pred)
    np.testing.assert_array_equal(merged.uncerts["state"]["dyn_v1"]["variance"].data, var)
    assert "state" in merged.residuals
    np.testing.assert_array_equal(merged.truncations.data, trunc)
    assert [s.label for s in merged.events["subtasks"].segments] == ["approach"]

    # Selective lane load: lanes=["residual"] reads ONLY residual lane
    res_only = load_wshard(src_path, overlays=[ov1_path], lanes=["residual"])
    assert "state" in res_only.residuals
    assert res_only.observations == {}
    assert res_only.actions == {}
    assert res_only.omens == {}
    assert res_only.rewards is None

    # verify_links=False hot path
    fast = load_wshard(
        src_path, overlays=[ov1_path], lanes=["residual"], verify_links=False
    )
    assert "state" in fast.residuals


@pytest.mark.skipif(not PUSHT_EP0.is_file(), reason="Real PushT episode not present")
def test_real_pusht_overlay_roundtrip(tmp_path):
    """Attach a derived world-model overlay directly onto real PushT episode 0."""
    src_ep = load_wshard(PUSHT_EP0)
    T = src_ep.length
    state = src_ep.observations["state"].data
    pred = state * 0.99

    ov = Episode(id=f"{src_ep.id}:wm", length=T)
    ov.omens["state"] = {"pusht_wm": Channel("omen/state/pusht_wm", DType.FLOAT32, [2], pred)}
    ov.events["phase"] = EventTrack(
        name="phase", segments=[EventSegment(0, 1_000_000_000, "push", {})]
    )

    ov_path = tmp_path / "pusht_ov.wshard"
    ov_id = save_overlay(ov, ov_path, parent_path=PUSHT_EP0, overlay_kind="world_model")
    assert ov_path.stat().st_size < 0.05 * PUSHT_EP0.stat().st_size

    merged = load_wshard(PUSHT_EP0, overlays=[ov_path])
    assert merged.overlay_identities == [ov_id]
    np.testing.assert_array_equal(merged.observations["image"].data, src_ep.observations["image"].data)
    np.testing.assert_array_equal(merged.omens["state"]["pusht_wm"].data, pred)
    assert "phase" in merged.events


def test_overlay_fail_closed_security(tmp_path):
    """Fail-closed checks: tampered source, tampered overlay, wrong parent, missing meta/overlay, length mismatch."""
    src_a = tmp_path / "a.wshard"
    src_b = tmp_path / "b.wshard"
    _, id_a = _make_base_episode(src_a, ep_id="ep_a", T=16)
    _, id_b = _make_base_episode(src_b, ep_id="ep_b", T=16)

    ov_a = Episode(id="ov_a", length=16)
    ov_a.omens["state"] = {
        "m": Channel("omen/state/m", DType.FLOAT32, [4], np.zeros((16, 4), dtype=np.float32))
    }
    ov_a_path = tmp_path / "ov_a.wshard"
    save_overlay(ov_a, ov_a_path, parent_path=src_a, overlay_kind="world_model")

    # 1. Wrong parent_identity (ov_a loaded onto src_b) -> names both hashes
    with pytest.raises(OverlayLinkError) as exc_info:
        load_wshard(src_b, overlays=[ov_a_path], verify_links=True)
    assert id_a in str(exc_info.value) and id_b in str(exc_info.value)

    # 2. Tampered source (1-byte flip inside payload) -> OverlayLinkError
    from wshard.wshard import (
        HEADER_SIZE,
        INDEX_ENTRY_SIZE,
        _parse_and_validate_entries,
        _parse_and_validate_header,
    )

    def _flip_block_byte(src_bytes: bytes, block_name: str) -> bytes:
        hdr = _parse_and_validate_header(src_bytes[:HEADER_SIZE], len(src_bytes))
        idx_end = HEADER_SIZE + hdr["entry_count"] * INDEX_ENTRY_SIZE
        entries = dict(
            _parse_and_validate_entries(
                src_bytes[HEADER_SIZE:idx_end],
                src_bytes[hdr["string_table_offset"] : hdr["data_section_offset"]],
                hdr,
                len(src_bytes),
            )
        )
        off = int(entries[block_name]["data_offset"])
        buf = bytearray(src_bytes)
        buf[off] ^= 0xFF
        return bytes(buf)

    tampered_src = tmp_path / "tampered_a.wshard"
    tampered_src.write_bytes(_flip_block_byte(src_a.read_bytes(), "signal/state"))
    with pytest.raises(OverlayLinkError):
        load_wshard(tampered_src, overlays=[ov_a_path], verify_links=True)

    # 3. Tampered overlay (1-byte flip inside payload) -> OverlayLinkError
    tampered_ov = tmp_path / "tampered_ov.wshard"
    tampered_ov.write_bytes(_flip_block_byte(ov_a_path.read_bytes(), "omen/state/m"))
    with pytest.raises(OverlayLinkError):
        load_wshard(src_a, overlays=[tampered_ov], verify_links=True)

    # 4. Missing meta/overlay (regular wshard passed as overlay) -> fails under BOTH verify_links modes
    with pytest.raises(OverlayLinkError, match="meta/overlay"):
        load_wshard(src_a, overlays=[src_b], verify_links=True)
    with pytest.raises(OverlayLinkError, match="meta/overlay"):
        load_wshard(src_a, overlays=[src_b], verify_links=False)

    # 5. Uniform length mismatch -> OverlayLinkError
    ov_wrong_len = Episode(id="ov_len", length=10)
    ov_wrong_len.omens["state"] = {
        "m": Channel("omen/state/m", DType.FLOAT32, [4], np.zeros((10, 4), dtype=np.float32))
    }
    ov_wl_path = tmp_path / "ov_wl.wshard"
    save_overlay(ov_wrong_len, ov_wl_path, parent_path=src_a, overlay_kind="world_model")
    with pytest.raises(OverlayLinkError, match="length mismatch"):
        load_wshard(src_a, overlays=[ov_wl_path])


def test_overlay_conflict_guard_and_allow_override(tmp_path):
    """Collisions raise OverlayConflictError unless caller passes allow_override=True
    (even when meta/overlay.allow_override=True!)."""
    src_path = tmp_path / "src.wshard"
    _, src_id = _make_base_episode(src_path, T=12)

    ov_conflict = Episode(id="ov_conflict", length=12)
    ov_conflict.overlay = OverlayMeta(
        parent_identity=src_id,
        parent_episode_id="base_ep",
        overlay_kind="recomputed",
        allow_override=True,  # Advisory only — reader default False MUST win!
    )
    new_state = np.full((12, 4), 42.0, dtype=np.float32)
    ov_conflict.observations["state"] = Channel("state", DType.FLOAT32, [4], new_state)
    ov_path = tmp_path / "ov_conflict.wshard"
    save_overlay(ov_conflict, ov_path)

    with pytest.raises(OverlayConflictError, match="signal/state"):
        load_wshard(src_path, overlays=[ov_path])

    merged = load_wshard(src_path, overlays=[ov_path], allow_override=True)
    np.testing.assert_array_equal(merged.observations["state"].data, new_state)

    # Test truncation collision as well
    ov_t1 = Episode(id="t1", length=12)
    ov_t1.truncations = Channel("truncation", DType.BOOL, [], np.zeros(12, dtype=np.bool_))
    p_t1 = tmp_path / "t1.wshard"
    save_overlay(ov_t1, p_t1, parent_path=src_path, overlay_kind="trunc1")

    ov_t2 = Episode(id="t2", length=12)
    t2_arr = np.ones(12, dtype=np.bool_)
    ov_t2.truncations = Channel("truncation", DType.BOOL, [], t2_arr)
    p_t2 = tmp_path / "t2.wshard"
    save_overlay(ov_t2, p_t2, parent_path=src_path, overlay_kind="trunc2")

    with pytest.raises(OverlayConflictError, match="truncation"):
        load_wshard(src_path, overlays=[p_t1, p_t2])
    m_trunc = load_wshard(src_path, overlays=[p_t1, p_t2], allow_override=True)
    np.testing.assert_array_equal(m_trunc.truncations.data, t2_arr)


def test_overlay_binaryio_seekable_vs_nonseekable(tmp_path):
    """Seekable BinaryIO rewinds after verify_identity; non-seekable fails closed."""
    src_path = tmp_path / "src.wshard"
    _make_base_episode(src_path, T=8)

    ov = Episode(id="ov_bio", length=8)
    ov.omens["state"] = {
        "m": Channel("omen/state/m", DType.FLOAT32, [4], np.ones((8, 4), dtype=np.float32))
    }
    ov_path = tmp_path / "ov_bio.wshard"
    save_overlay(ov, ov_path, parent_path=src_path, overlay_kind="world_model")

    # Seekable BytesIO works cleanly under verify_links=True
    bio = io.BytesIO(src_path.read_bytes())
    merged = load_wshard(bio, overlays=[ov_path], verify_links=True)
    assert "state" in merged.omens and "m" in merged.omens["state"]

    # Non-seekable stream raises OverlayLinkError under verify_links=True
    class NonSeekableStream:
        def __init__(self, data: bytes) -> None:
            self._inner = io.BytesIO(data)

        def seekable(self) -> bool:
            return False

        def read(self, n: int = -1) -> bytes:
            return self._inner.read(n)

    ns = NonSeekableStream(src_path.read_bytes())
    with pytest.raises(OverlayLinkError, match="seekable"):
        load_wshard(ns, overlays=[ov_path], verify_links=True)
