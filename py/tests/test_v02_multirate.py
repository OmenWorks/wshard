"""Comprehensive tests for W-SHARD Robotics v0.2 Pillar 2: Multi-Rate Timelines, Events & align()."""

from __future__ import annotations

import json
import numpy as np
import pytest

from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    TimebaseSpec,
    TimebaseType,
    decode_video_frames,
    encode_video_channel,
    episode_identity,
    load_wshard,
    save_wshard,
    verify_identity,
)
from wshard.align import _bf16_to_f32, _f32_to_bf16
from wshard.wshard import _read_blocks


def _build_4rate_episode() -> Episode:
    """Build a 1-second 4-rate async episode: IMU 200Hz, proprio 100Hz, ctrl 50Hz, cam 30Hz."""
    ts_imu = np.arange(0, 1_000_000_000, 5_000_000, dtype=np.int64)  # 200 samples
    ts_prop = np.arange(0, 1_000_000_000, 10_000_000, dtype=np.int64)  # 100 samples
    ts_ctrl = np.arange(0, 1_000_000_000, 20_000_000, dtype=np.int64)  # 50 samples
    ts_cam = np.round(np.arange(30, dtype=np.float64) * (1e9 / 30.0)).astype(np.int64)

    imu_data = np.stack(
        [np.sin(2.0 * np.pi * ts_imu / 1e9), np.cos(2.0 * np.pi * ts_imu / 1e9)],
        axis=1,
    ).astype(np.float32)
    prop_data = (ts_prop / 1e9).astype(np.float64)[:, None]
    ctrl_data = np.arange(len(ts_ctrl), dtype=np.float32)[:, None]

    frames = np.zeros((30, 32, 32, 3), dtype=np.uint8)
    for i in range(30):
        frames[i, :, :, 0] = (i * 8) % 256
        frames[i, 4:28, 4:28, 1] = 200
    cam_ch = encode_video_channel(
        "cam_front", frames, codec="h264", fps=30.0, gop_size=15, timestamps_ns=ts_cam
    )
    cam_ch.sampling_rate_hz = 30.0

    ep = Episode(
        id="multirate_4rate",
        env_id="aloha_sim",
        length=0,  # Pure multi-rate episode (no master tick grid -> time/ticks omitted)
        timebase=TimebaseSpec(
            type=TimebaseType.TIMESTAMPS_NS,
            epoch_ns_str="1735689600000000000",
        ),
    )
    ep.observations["imu"] = Channel(
        name="imu",
        dtype=DType.FLOAT32,
        shape=[2],
        data=imu_data,
        sampling_rate_hz=200.0,
        timestamps_ns=ts_imu,
    )
    ep.observations["proprio"] = Channel(
        name="proprio",
        dtype=DType.FLOAT64,
        shape=[1],
        data=prop_data,
        sampling_rate_hz=100.0,
        timestamps_ns=ts_prop,
    )
    ep.observations["cam_front"] = cam_ch
    ep.actions["ctrl"] = Channel(
        name="ctrl",
        dtype=DType.FLOAT32,
        shape=[1],
        data=ctrl_data,
        sampling_rate_hz=50.0,
        timestamps_ns=ts_ctrl,
    )
    ep.events["subtasks"] = EventTrack(
        name="subtasks",
        segments=[
            EventSegment(start_ns=500_000_000, end_ns=1_000_000_000, label="grasp", meta={}),
            EventSegment(
                start_ns=0,
                end_ns=500_000_000,
                label="reach",
                meta={"arm": "right", "confidence": 0.95},
            ),
        ],
    )
    return ep


def test_four_rate_roundtrip_and_wire_schema(tmp_path):
    ep = _build_4rate_episode()
    path = tmp_path / "four_rate.wshard"
    save_wshard(ep, path, compression=CompressionType.ZSTD)

    assert verify_identity(path) == episode_identity(path)

    blocks = _read_blocks(path.read_bytes())
    assert json.loads(blocks["meta/wshard"])["version"] == "0.2"
    assert "time/ticks" not in blocks  # length == 0 pure multi-rate omits time/ticks
    assert "time/signal/imu" in blocks
    assert "time/signal/proprio" in blocks
    assert "time/signal/cam_front" in blocks
    assert "time/action/ctrl" in blocks
    assert "event/subtasks" in blocks

    meta_ep = json.loads(blocks["meta/episode"])
    assert meta_ep["timebase"]["epoch_ns_str"] == "1735689600000000000"

    loaded = load_wshard(path)
    assert loaded.length == 0
    assert loaded.timebase.epoch_ns_str == "1735689600000000000"
    np.testing.assert_array_equal(
        loaded.observations["imu"].timestamps_ns, ep.observations["imu"].timestamps_ns
    )
    np.testing.assert_array_equal(
        loaded.observations["proprio"].data, ep.observations["proprio"].data
    )
    np.testing.assert_array_equal(
        loaded.actions["ctrl"].timestamps_ns, ep.actions["ctrl"].timestamps_ns
    )
    assert loaded.observations["cam_front"].is_video
    assert loaded.observations["cam_front"].length == 30

    # Segments were sorted canonically by (start_ns, end_ns, label)
    segs = loaded.events["subtasks"].segments
    assert [s.label for s in segs] == ["reach", "grasp"]

    # Align to 50hz grid with mixed per-channel policies (video stays undecoded!)
    aligned, masks = loaded.align(
        to="50hz",
        policy={
            "signal/imu": "linear",
            "signal/proprio": "linear",
            "default": "causal_nearest",
        },
        return_masks=True,
    )
    assert aligned.length > 0
    assert aligned.timestamps_ns is not None
    assert aligned.observations["cam_front"].is_video
    assert aligned.observations["cam_front"].aligned_frame_indices is not None
    assert len(aligned.observations["cam_front"].aligned_frame_indices) == aligned.length
    assert masks["signal/imu"].all()

    # Lazy decode of aligned video channel works without eagerly decoding during align()
    dec_aligned_sample = decode_video_frames(
        aligned.observations["cam_front"], [0, aligned.length - 1]
    )
    assert dec_aligned_sample.shape == (2, 32, 32, 3)

    # Align directly to channel reference "action/ctrl" and bare "cam_front"
    al_ctrl = loaded.align(to="action/ctrl", policy="causal_nearest")
    assert al_ctrl.length == 50
    np.testing.assert_array_equal(al_ctrl.timestamps_ns, loaded.actions["ctrl"].timestamps_ns)
    al_cam = loaded.align(to="cam_front", policy="causal_nearest")
    assert al_cam.length == 30
    assert loaded.clone().events["subtasks"].segments[0].label == "reach"


def test_causal_zero_future_leakage_10000_query_fuzz():
    """10,000-query fuzz proving zero future leakage on 'causal_nearest' and 'hold'."""
    rng = np.random.default_rng(2026)
    N = 400
    # Irregular timestamps WITH duplicates
    dts = rng.choice([0, 1, 5, 100, 10_000, 1_000_000], size=N)
    src_ts = np.cumsum(dts).astype(np.int64) + 10_000
    # Distinct payload value per index so any leak is immediately caught
    src_val = np.arange(N, dtype=np.int64)

    ep = Episode(id="causal_fuzz", length=0)
    ep.observations["x"] = Channel(
        name="x",
        dtype=DType.INT64,
        shape=[],
        data=src_val,
        timestamps_ns=src_ts,
    )

    # 10,000 queries spanning before S[0], exact hits, S[k]-1, interior, after S[N-1]
    q_before = rng.integers(0, int(src_ts[0]), size=1000, dtype=np.int64)
    q_minus1 = src_ts - 1
    q_exact = src_ts.copy()
    q_mid = rng.integers(int(src_ts[0]), int(src_ts[-1]) + 5_000_000, size=8200, dtype=np.int64)
    queries = np.sort(np.concatenate([q_before, q_minus1, q_exact, q_mid]))
    assert len(queries) == 10_000

    for policy in ("causal_nearest", "hold"):
        for max_gap in (None, 50_000):
            aligned, masks = ep.align(
                to=queries, policy=policy, max_gap_ns=max_gap, fill_value=-999, return_masks=True
            )
            got = aligned.observations["x"].data
            mask = masks["signal/x"]

            # Reference scalar check on all 10,000 queries
            ref_idx = np.searchsorted(src_ts, queries, side="right") - 1
            for m in range(len(queries)):
                t = int(queries[m])
                k = int(ref_idx[m])
                if k < 0:
                    assert not mask[m], f"Leaked future sample at t={t} < S[0]={src_ts[0]}"
                    assert got[m] == -999
                else:
                    assert src_ts[k] <= t
                    if k + 1 < N:
                        assert src_ts[k + 1] > t
                    if max_gap is not None and (t - int(src_ts[k])) > max_gap:
                        assert not mask[m]
                        assert got[m] == -999
                    else:
                        assert mask[m]
                        assert got[m] == k


def test_nearest_causal_tie_break_and_edges():
    src_ts = np.array([100, 200, 400], dtype=np.int64)
    src_val = np.array([10, 20, 40], dtype=np.int32)
    ep = Episode(id="nearest_test", length=0)
    ep.observations["v"] = Channel("v", DType.INT32, [], src_val, timestamps_ns=src_ts)

    # Queries: before S[0], exact tie at 150 (dL=50 == dR=50 -> MUST pick L=0 -> 10!),
    # closer to R at 151 (-> 20), exact tie at 300 (-> 20), after S[N-1] at 500
    q = np.array([50, 150, 151, 300, 500], dtype=np.int64)
    al, masks = ep.align(to=q, policy="nearest", max_gap_ns=60, fill_value=-1, return_masks=True)
    assert list(al.observations["v"].data) == [10, 10, 20, -1, -1]
    assert list(masks["signal/v"]) == [True, True, True, False, False]

    # Without max_gap_ns, 300 picks L (20) and 500 picks N-1 (40)
    al2 = ep.align(to=q, policy="nearest")
    assert list(al2.observations["v"].data) == [10, 10, 20, 20, 40]


def test_linear_analytical_sine_and_edge_short_circuit():
    """Analytical sine wave interpolation accuracy (max_abs_err <= 1e-5) + S[L]==t short-circuit."""
    # Fine 2000 Hz samples of sin(2*pi*0.5*t) over 1 second -> max linear interp error ~ (pi*f*dt)^2 / 8 < 5e-7
    src_ts = np.arange(0, 1_000_000_001, 500_000, dtype=np.int64)
    t_sec = src_ts / 1e9
    y = np.sin(2.0 * np.pi * 0.5 * t_sec).astype(np.float64)[:, None]

    ep = Episode(id="sine", length=0)
    ep.observations["sig"] = Channel("sig", DType.FLOAT64, [1], y, timestamps_ns=src_ts)

    q_ts = np.arange(250_000, 999_750_001, 3_333_333, dtype=np.int64)
    al, masks = ep.align(to=q_ts, policy="linear", return_masks=True)
    assert masks["signal/sig"].all()
    truth = np.sin(2.0 * np.pi * 0.5 * (q_ts / 1e9))[:, None]
    max_err = float(np.max(np.abs(al.observations["sig"].data - truth)))
    assert max_err <= 1e-5, f"max_abs_err={max_err}"

    # Short-circuit S[L] == t at exact endpoints (including t == S[N-1]) even with max_gap_ns=1!
    ep2 = Episode(id="short_circuit", length=0)
    s2 = np.array([100, 1000, 1000, 5000], dtype=np.int64)
    x2 = np.array([1.0, 2.0, 3.0, 9.0], dtype=np.float32)
    ep2.observations["s"] = Channel("s", DType.FLOAT32, [], x2, timestamps_ns=s2)

    q2 = np.array([50, 100, 550, 1000, 5000, 6000], dtype=np.int64)
    al2, m2 = ep2.align(to=q2, policy="linear", max_gap_ns=1, return_masks=True)
    got2 = al2.observations["s"].data
    assert list(m2["signal/s"]) == [False, True, False, True, True, False]
    assert np.isnan(got2[0])
    assert got2[1] == 1.0
    assert np.isnan(got2[2])  # interior gap 900 > max_gap_ns=1 -> invalid
    assert got2[3] == 3.0  # duplicate timestamp picks latest L with S[L]==t
    assert got2[4] == 9.0  # exact t == S[N-1] short-circuit!
    assert np.isnan(got2[5])  # no extrapolation after S[N-1]


def test_linear_bf16_true_float_unpack_and_non_float_rejection():
    """bf16 linear interpolation MUST unpack to float32 (never interpolate raw uint16 bits)."""
    src_f32 = np.array([0.0, 2.0, 6.0], dtype=np.float32)
    raw_u16 = _f32_to_bf16(src_f32, np.dtype(np.uint16))
    src_ts = np.array([0, 100, 300], dtype=np.int64)

    ep = Episode(id="bf16_ep", length=0)
    ep.observations["bf"] = Channel(
        name="bf", dtype=DType.BFLOAT16, shape=[], data=raw_u16, timestamps_ns=src_ts
    )
    q = np.array([-10, 50, 200, 300], dtype=np.int64)
    al, masks = ep.align(to=q, policy="linear", return_masks=True)
    assert list(masks["signal/bf"]) == [False, True, True, True]
    decoded = _bf16_to_f32(al.observations["bf"].data)
    assert np.isnan(decoded[0])
    assert decoded[1] == pytest.approx(1.0, abs=1e-2)
    assert decoded[2] == pytest.approx(4.0, abs=1e-2)
    assert decoded[3] == pytest.approx(6.0, abs=1e-2)

    # Non-float and video channels must fail closed under linear policy
    ep_int = Episode(id="int_ep", length=3)
    ep_int.observations["i"] = Channel(
        "i", DType.INT32, [], np.array([1, 2, 3], dtype=np.int32)
    )
    with pytest.raises(ValueError, match="floating-point"):
        ep_int.align(to="episode", policy="linear")

    vid = encode_video_channel("cam", np.zeros((4, 16, 16, 3), dtype=np.uint8), codec="mjpeg")
    ep_vid = Episode(id="vid_ep", length=4)
    ep_vid.observations["cam"] = vid
    with pytest.raises(ValueError, match="video"):
        ep_vid.align(to="episode", policy="linear")


def test_empty_channel_n0_and_rate_hz_dt_guard():
    """N == 0 channels produce all-invalid masks; '<rate>hz' uses round-half-to-even & dt >= 1."""
    ep = Episode(id="empty_ch", length=0)
    ep.observations["empty_f"] = Channel(
        name="empty_f",
        dtype=DType.FLOAT32,
        shape=[2],
        data=np.empty((0, 2), dtype=np.float32),
        timestamps_ns=np.empty((0,), dtype=np.int64),
    )
    ep.observations["empty_v"] = encode_video_channel(
        "empty_v",
        np.empty((0, 16, 16, 3), dtype=np.uint8),
        codec="mjpeg",
        timestamps_ns=np.empty((0,), dtype=np.int64),
    )
    ep.observations["ref"] = Channel(
        name="ref",
        dtype=DType.FLOAT32,
        shape=[],
        data=np.array([1.0, 2.0], dtype=np.float32),
        timestamps_ns=np.array([0, 1_953_124], dtype=np.int64),
    )

    # 1024 Hz -> round(1e9 / 1024) == 976562 (round-half-to-even!)
    al, masks = ep.align(
        to="1024hz",
        policy={"signal/empty_f": "linear", "default": "causal_nearest"},
        return_masks=True,
    )
    assert list(al.timestamps_ns) == [0, 976_562, 1_953_124]
    assert not masks["signal/empty_f"].any()
    assert np.isnan(al.observations["empty_f"].data).all()
    assert not masks["signal/empty_v"].any()
    assert list(al.observations["empty_v"].aligned_frame_indices) == [-1, -1, -1]

    # Extreme 1e9 Hz -> dt == 1 (clamped >= 1, no ZeroDivisionError)
    ep_fast = Episode(id="fast", length=0)
    ep_fast.observations["a"] = Channel(
        "a", DType.FLOAT32, [], np.array([1.0, 2.0], dtype=np.float32),
        timestamps_ns=np.array([10, 13], dtype=np.int64),
    )
    al_fast = ep_fast.align(to="1e9hz")
    assert list(al_fast.timestamps_ns) == [10, 11, 12, 13]


def test_events_canonical_sorting_validation_and_active_events_epoch_ns_str(tmp_path):
    """Event segments sort deterministically (same identity), validate bounds/paths,
    and active_events() normalizes absolute Unix timestamps via epoch_ns_str."""
    epoch = 1_735_689_600_000_000_000  # 2025-01-01T00:00:00Z in ns (> 2^53)

    seg_a = EventSegment(0, 2_000_000_000, "reach", {"arm": "left"})
    seg_b = EventSegment(2_000_000_000, 2_000_000_000, "contact", {})  # point event
    seg_c = EventSegment(2_000_000_000, 5_000_000_000, "grasp", {})

    def _make_ep(segs):
        ep = Episode(
            id="ev_ep",
            length=5,
            timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, epoch_ns_str=str(epoch)),
            timestamps_ns=np.array(
                [epoch + i * 1_000_000_000 for i in range(5)], dtype=np.int64
            ),
        )
        ep.observations["s"] = Channel(
            "s", DType.FLOAT32, [], np.zeros(5, dtype=np.float32)
        )
        ep.events["subtasks"] = EventTrack(name="subtasks", segments=segs)
        return ep

    p1 = tmp_path / "ev1.wshard"
    p2 = tmp_path / "ev2.wshard"
    save_wshard(_make_ep([seg_c, seg_a, seg_b]), p1)
    save_wshard(_make_ep([seg_a, seg_b, seg_c]), p2)

    # Insertion order MUST NOT change episode_identity
    assert verify_identity(p1) == verify_identity(p2)

    loaded = load_wshard(p1)
    # Query with absolute Unix timestamps (automatic epoch_ns_str subtraction!)
    abs_q = [
        epoch + 0,
        epoch + 1_999_999_999,
        epoch + 2_000_000_000,  # point event "contact" + start of "grasp", NOT "reach" (half-open!)
        epoch + 5_000_000_000,  # end of "grasp" (half-open -> empty)
    ]
    res_abs = loaded.active_events("subtasks", abs_q)
    assert [[s.label for s in act] for act in res_abs] == [
        ["reach"],
        ["reach"],
        ["contact", "grasp"],
        [],
    ]

    # Query with relative timestamps also works identically
    rel_q = [0, 1_999_999_999, 2_000_000_000, 5_000_000_000]
    res_rel = loaded.active_events("subtasks", rel_q)
    assert [[s.label for s in act] for act in res_rel] == [
        ["reach"],
        ["reach"],
        ["contact", "grasp"],
        [],
    ]

    # Negative validation tests: path traversal, start > end, safe-int overflow
    for bad_name in ("../escape", "/leading", "trailing/", "a//b", ""):
        ep_bad = _make_ep([seg_a])
        ep_bad.events = {bad_name: EventTrack(name=bad_name, segments=[seg_a])}
        with pytest.raises(ValueError):
            ep_bad.validate()

    ep_inv = _make_ep([EventSegment(500, 100, "backwards", {})])
    with pytest.raises(ValueError):
        ep_inv.validate()

    ep_big = _make_ep([EventSegment(epoch, epoch + 10, "too_large", {})])
    with pytest.raises(ValueError):
        ep_big.validate()


def test_multirate_validation_rejects_bad_timelines():
    # Uniform channel with wrong length (no timestamps_ns) -> rejected
    ep = Episode(id="bad1", length=10)
    ep.observations["a"] = Channel("a", DType.FLOAT32, [], np.zeros(5, dtype=np.float32))
    with pytest.raises(ValueError, match="length mismatch"):
        ep.validate()

    # Non-monotonic per-channel timestamps -> rejected
    ep2 = Episode(id="bad2", length=0)
    ep2.observations["a"] = Channel(
        "a",
        DType.FLOAT32,
        [],
        np.zeros(3, dtype=np.float32),
        timestamps_ns=np.array([10, 30, 20], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="monotonic"):
        ep2.validate()

    # Non-int64 timestamps -> rejected
    ep3 = Episode(id="bad3", length=0)
    ep3.observations["a"] = Channel(
        "a",
        DType.FLOAT32,
        [],
        np.zeros(3, dtype=np.float32),
        timestamps_ns=np.array([10.0, 20.0, 30.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="int64"):
        ep3.validate()

    # Video timestamps_ns != pts_ns -> rejected
    vid = encode_video_channel("cam", np.zeros((3, 16, 16, 3), dtype=np.uint8), codec="mjpeg")
    vid.timestamps_ns = np.array([1, 2, 3], dtype=np.int64)
    ep4 = Episode(id="bad4", length=0)
    ep4.observations["cam"] = vid
    with pytest.raises(ValueError, match="pts_ns"):
        ep4.validate()
