"""Suite B7 — Comprehensive Robotics v0.2 Bridges Tests:
1. ALOHA / ACT & robomimic HDF5 converter (``wshard.aloha.aloha_hdf5_to_wshard``)
2. ROS2 / MCAP multi-rate converter (``wshard.mcap_bridge.mcap_to_wshard``)
3. Hardened LeRobot converter & bounded-MB LRU reader (``wshard.lerobot``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List
import h5py
from mcap.writer import Writer as McapWriter
import ml_dtypes
import numpy as np
from PIL import Image
import pytest

from wshard import (
    CompressionType,
    DType,
    Modality,
    decode_video_frames,
    episode_identity,
    load_wshard,
    read_video_frames,
    verify_identity,
)
from wshard.aloha import aloha_hdf5_to_wshard
from wshard.lerobot import (
    LocalLeRobotMeta,
    WShardDatasetReader,
    _NP_TO_DTYPE,
    _TORCH_DTYPE,
    convert_dataset,
    load_local_lerobot_meta,
)
from wshard.mcap_bridge import CdrWriter, mcap_to_wshard


# ============================================================
# Helpers for deterministic synthetic visual & JPEG payloads
# ============================================================


def _make_rgb_frames(T: int, H: int, W: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 200, H, dtype=np.float32)[:, None]
    xx = np.linspace(0, 200, W, dtype=np.float32)[None, :]
    frames = np.empty((T, H, W, 3), dtype=np.uint8)
    for t in range(T):
        shift = (t * 7) % 55
        r = np.broadcast_to(np.clip(yy + shift, 0, 255), (H, W))
        g = np.broadcast_to(np.clip(xx + shift, 0, 255), (H, W))
        b = np.full((H, W), 80 + (t * 5) % 150, dtype=np.float32)
        base = np.stack([r, g, b], axis=-1)
        noise = rng.integers(-2, 3, size=(H, W, 3))
        frames[t] = np.clip(base + noise, 0, 255).astype(np.uint8)
    return frames


def _encode_jpegs(frames: np.ndarray, quality: int = 92) -> List[bytes]:
    out: List[bytes] = []
    for i in range(frames.shape[0]):
        buf = io.BytesIO()
        Image.fromarray(frames[i], mode="RGB").save(buf, format="JPEG", quality=quality)
        out.append(buf.getvalue())
    return out


# ============================================================
# 1. ALOHA / ACT & robomimic HDF5 Converter Tests
# ============================================================


def test_aloha_raw_rgb_timestamps_and_video_modes(tmp_path: Path):
    """ALOHA single-episode HDF5 (raw RGB + proprio + action + timestamps + task)
    roundtrips bit-exact in raw mode and seals cleanly in H.264 & MJPEG modes."""
    T, H, W = 24, 64, 64
    rng = np.random.default_rng(101)
    qpos = rng.standard_normal((T, 14)).astype(np.float32)
    qvel = rng.standard_normal((T, 14)).astype(np.float32)
    effort = rng.standard_normal((T, 14)).astype(np.float32)
    action = rng.standard_normal((T, 14)).astype(np.float32)
    cam_high = _make_rgb_frames(T, H, W, seed=11)
    cam_wrist = _make_rgb_frames(T, H, W, seed=12)
    ts_sec = np.arange(T, dtype=np.float64) / 50.0

    h5_file = tmp_path / "episode_0.hdf5"
    with h5py.File(h5_file, "w") as f:
        f.attrs["task"] = "Insert peg into socket"
        f.attrs["sim"] = True
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=qpos)
        obs.create_dataset("qvel", data=qvel)
        obs.create_dataset("effort", data=effort)
        imgs = obs.create_group("images")
        imgs.create_dataset("cam_high", data=cam_high)
        imgs.create_dataset("cam_wrist", data=cam_wrist)
        f.create_dataset("action", data=action)
        f.create_dataset("timestamps", data=ts_sec)

    expected_sha256 = hashlib.sha256(h5_file.read_bytes()).hexdigest()

    # Mode A: Raw lossless RGB tensors
    raw_out = tmp_path / "aloha_raw.wshard"
    written = aloha_hdf5_to_wshard(
        h5_file, raw_out, layout="auto", fps=50.0, video_codec=None, env_id="aloha_sim"
    )
    assert written == [raw_out]
    ident_raw = verify_identity(raw_out)
    assert len(ident_raw) == 64

    ep = load_wshard(raw_out)
    assert ep.env_id == "aloha_sim"
    assert ep.length == T
    assert ep.timebase.tick_hz == 50.0
    assert np.array_equal(ep.observations["qpos"].data, qpos)
    assert ep.observations["qpos"].modality == Modality.PROPRIOCEPTION
    assert np.array_equal(ep.observations["qvel"].data, qvel)
    assert np.array_equal(ep.observations["effort"].data, effort)
    assert np.array_equal(ep.observations["cam_high"].data, cam_high)
    assert np.array_equal(ep.observations["cam_wrist"].data, cam_wrist)
    assert np.array_equal(ep.actions["ctrl"].data, action)
    assert ep.timestamps_ns is not None
    assert np.array_equal(
        ep.timestamps_ns, np.array([round(float(t) * 1e9) for t in ts_sec], dtype=np.int64)
    )
    assert "language" in ep.events
    seg = ep.events["language"].segments[0]
    assert seg.label == "Insert peg into socket"
    assert seg.start_ns == 0
    assert seg.end_ns == round(T * 1e9 / 50.0)
    assert all(len(a) == 1 and a[0].label == "Insert peg into socket" for a in ep.active_events("language"))

    assert ep.provenance is not None
    assert ep.provenance.run_id == "aloha_hdf5_to_wshard"
    assert ep.provenance.source["layout"] == "aloha"
    assert ep.provenance.source["source_file"] == "episode_0.hdf5"
    assert ep.provenance.source["source_sha256"] == expected_sha256

    # Mode B: Short-GOP H.264 video blocks
    h264_out = tmp_path / "aloha_h264.wshard"
    aloha_hdf5_to_wshard(
        h5_file, h264_out, fps=50.0, video_codec="h264", gop_size=8, crf=18
    )
    assert len(verify_identity(h264_out)) == 64
    ep_h264 = load_wshard(h264_out)
    assert ep_h264.observations["cam_high"].is_video
    assert ep_h264.observations["cam_high"].video.codec == "h264"
    sought = read_video_frames(h264_out, "cam_high", [0, 9, 23])
    assert sought.shape == (3, H, W, 3)
    mae = float(np.mean(np.abs(sought.astype(np.float32) - cam_high[[0, 9, 23]].astype(np.float32))))
    assert mae < 4.0

    # Mode C: MJPEG video blocks from raw RGB
    mjpeg_out = tmp_path / "aloha_mjpeg.wshard"
    aloha_hdf5_to_wshard(h5_file, mjpeg_out, fps=50.0, video_codec="mjpeg", crf=15)
    assert len(verify_identity(mjpeg_out)) == 64
    ep_mjpeg = load_wshard(mjpeg_out)
    assert ep_mjpeg.observations["cam_wrist"].is_video
    assert ep_mjpeg.observations["cam_wrist"].video.codec == "mjpeg"


def test_aloha_compressed_jpeg_zero_recompression_and_unix_timestamps(tmp_path: Path):
    """ALOHA compress=True HDF5 (both padded uint8[T, max_len] and vlen uint8)
    preserves exact JPEG bytes with zero recompression under video_codec='mjpeg',
    decodes cleanly under video_codec=None and 'h264', and handles Unix epoch floats."""
    T, H, W = 16, 48, 64
    frames_top = _make_rgb_frames(T, H, W, seed=21)
    frames_wrist = _make_rgb_frames(T, H, W, seed=22)
    jpegs_top = _encode_jpegs(frames_top, quality=90)
    jpegs_wrist = _encode_jpegs(frames_wrist, quality=88)

    # Mobile ALOHA style zero-padded 2-D uint8[T, max_len] for cam_top
    max_len = max(len(b) for b in jpegs_top) + 32
    padded_top = np.zeros((T, max_len), dtype=np.uint8)
    for t, jb in enumerate(jpegs_top):
        padded_top[t, : len(jb)] = np.frombuffer(jb, dtype=np.uint8)

    # HDF5 vlen uint8 array for cam_wrist
    vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))

    unix_base = 1_735_689_600.0
    ts_unix_sec = unix_base + np.arange(T, dtype=np.float64) * 0.02

    h5_comp = tmp_path / "aloha_compressed.hdf5"
    with h5py.File(h5_comp, "w") as f:
        f.attrs["compress"] = True
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=np.zeros((T, 7), dtype=np.float32))
        obs.create_dataset("timestamps", data=ts_unix_sec)
        imgs = obs.create_group("images")
        ds_top = imgs.create_dataset("cam_top", data=padded_top)
        ds_top.attrs["compress"] = True
        ds_wrist = imgs.create_dataset("cam_wrist", shape=(T,), dtype=vlen_u8)
        ds_wrist.attrs["compress"] = True
        for t, jb in enumerate(jpegs_wrist):
            ds_wrist[t] = np.frombuffer(jb, dtype=np.uint8)
        f.create_dataset("action", data=np.ones((T, 7), dtype=np.float32))
        f.create_dataset("language_raw", data=np.bytes_(b"Transfer red cube"))

    # 1. Zero-recompression MJPEG passthrough
    out_mjpeg = tmp_path / "comp_mjpeg.wshard"
    aloha_hdf5_to_wshard(h5_comp, out_mjpeg, video_codec="mjpeg", fps=50.0)
    assert len(verify_identity(out_mjpeg)) == 64
    ep_mj = load_wshard(out_mjpeg)
    assert ep_mj.observations["cam_top"].data.tobytes() == b"".join(jpegs_top)
    assert ep_mj.observations["cam_wrist"].data.tobytes() == b"".join(jpegs_wrist)
    assert len(ep_mj.active_events("language")) == T
    assert all(ev[0].label == "Transfer red cube" for ev in ep_mj.active_events("language"))

    # 2. Decoded raw RGB tensor mode (exact match to Pillow JPEG decode)
    out_raw = tmp_path / "comp_raw.wshard"
    aloha_hdf5_to_wshard(h5_comp, out_raw, video_codec=None, fps=50.0)
    assert len(verify_identity(out_raw)) == 64
    ep_raw = load_wshard(out_raw)
    expected_top_rgb = np.stack(
        [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in jpegs_top]
    )
    assert np.array_equal(ep_raw.observations["cam_top"].data, expected_top_rgb)
    assert np.array_equal(
        decode_video_frames(ep_mj.observations["cam_top"]), expected_top_rgb
    )

    # 3. H.264 re-encode from compressed JPEG HDF5 + ep.align() with Unix timestamps
    out_h264 = tmp_path / "comp_h264.wshard"
    aloha_hdf5_to_wshard(h5_comp, out_h264, video_codec="h264", gop_size=8, crf=20)
    assert len(verify_identity(out_h264)) == 64
    ep_h264 = load_wshard(out_h264)
    aligned_aloha = ep_h264.align("25hz")
    assert aligned_aloha.length == 8
    assert np.all(aligned_aloha.observations["cam_top"].valid_mask)
    assert np.all(aligned_aloha.observations["qpos"].valid_mask)


def test_robomimic_multi_demo_roundtrip_and_provenance(tmp_path: Path):
    """Multi-demo robomimic HDF5 (demo_0, demo_1, demo_10) converts in sorted
    demo order with exact tensor equality, verify_identity, and chained provenance."""
    rng = np.random.default_rng(77)
    h5_rm = tmp_path / "lift_ph.hdf5"
    demo_specs = [("demo_10", 12), ("demo_0", 15), ("demo_1", 18)]
    ground_truth: Dict[str, Dict[str, np.ndarray]] = {}

    with h5py.File(h5_rm, "w") as f:
        data_grp = f.create_group("data")
        data_grp.attrs["env_args"] = json.dumps({"env_name": "Lift"})
        for dname, T in demo_specs:
            dgrp = data_grp.create_group(dname)
            obs_grp = dgrp.create_group("obs")
            rgb = _make_rgb_frames(T, 32, 32, seed=T)
            eef = rng.standard_normal((T, 3)).astype(np.float64)
            depth = rng.integers(300, 2000, size=(T, 32, 32), dtype=np.uint16)
            acts = rng.standard_normal((T, 7)).astype(np.float32)
            rews = np.linspace(0.0, 1.0, T, dtype=np.float32)
            dones = np.zeros(T, dtype=np.bool_)
            dones[-1] = True

            obs_grp.create_dataset("agentview_image", data=rgb)
            obs_grp.create_dataset("robot0_eef_pos", data=eef)
            obs_grp.create_dataset("robot0_depth", data=depth)
            dgrp.create_dataset("actions", data=acts)
            dgrp.create_dataset("rewards", data=rews)
            dgrp.create_dataset("dones", data=dones.astype(np.int64))

            ground_truth[dname] = {
                "rgb": rgb,
                "eef": eef,
                "depth": depth,
                "acts": acts,
                "rews": rews,
                "dones": dones,
            }

    out_dir = tmp_path / "rm_wshard"
    written = aloha_hdf5_to_wshard(h5_rm, out_dir, layout="auto", fps=20.0)
    assert [p.name for p in written] == [
        "demo_0.wshard",
        "demo_1.wshard",
        "demo_10.wshard",
    ]

    prev_id = ""
    for p, dname in zip(written, ["demo_0", "demo_1", "demo_10"]):
        ident = verify_identity(p)
        assert len(ident) == 64
        ep = load_wshard(p)
        gt = ground_truth[dname]
        assert ep.env_id == "Lift"
        assert ep.timebase.tick_hz == 20.0
        assert np.array_equal(ep.observations["agentview_image"].data, gt["rgb"])
        assert np.array_equal(ep.observations["robot0_eef_pos"].data, gt["eef"])
        assert np.array_equal(ep.observations["robot0_depth"].data, gt["depth"])
        assert ep.observations["robot0_depth"].dtype == DType.UINT16
        assert np.array_equal(ep.actions["ctrl"].data, gt["acts"])
        assert np.array_equal(ep.rewards.data, gt["rews"])
        assert np.array_equal(ep.terminations.data, gt["dones"])
        assert ep.provenance is not None
        assert ep.provenance.run_id == "aloha_hdf5_to_wshard"
        assert ep.provenance.prev_identity == prev_id
        assert ep.provenance.source["layout"] == "robomimic"
        assert ep.provenance.source["demo"] == dname
        prev_id = ident

    # Video-encoded robomimic conversion
    out_vid_dir = tmp_path / "rm_video"
    written_vid = aloha_hdf5_to_wshard(
        h5_rm, out_vid_dir, layout="robomimic", fps=20.0, video_codec="h264", gop_size=6
    )
    for p in written_vid:
        assert len(verify_identity(p)) == 64
        ep_v = load_wshard(p)
        assert ep_v.observations["agentview_image"].is_video


# ============================================================
# 2. ROS2 / MCAP Multi-Rate Converter Tests
# ============================================================


def _cdr_imu(t_sec: int, t_nsec: int, quat: np.ndarray, gyro: np.ndarray, acc: np.ndarray) -> bytes:
    w = CdrWriter()
    w.write_ros_header(t_sec, t_nsec, "imu_link")
    w.write_f64_array(quat)
    w.write_f64_array(np.zeros(9, dtype=np.float64))
    w.write_f64_array(gyro)
    w.write_f64_array(np.zeros(9, dtype=np.float64))
    w.write_f64_array(acc)
    w.write_f64_array(np.zeros(9, dtype=np.float64))
    return w.to_bytes()


def _cdr_joint_state(names: List[str], pos: np.ndarray, vel: np.ndarray) -> bytes:
    w = CdrWriter()
    w.write_ros_header(0, 0, "base_link")
    w.write_u32(len(names))
    for n in names:
        w.write_string(n)
    w.write_u32(len(pos))
    w.write_f64_array(pos)
    w.write_u32(len(vel))
    w.write_f64_array(vel)
    w.write_u32(0)  # empty effort
    return w.to_bytes()


def _cdr_compressed_image(fmt: str, jpeg_bytes: bytes) -> bytes:
    w = CdrWriter()
    w.write_ros_header(0, 0, "cam_front_optical")
    w.write_string(fmt)
    w.write_u32(len(jpeg_bytes))
    w.write_bytes(jpeg_bytes)
    return w.to_bytes()


def _cdr_twist(lin: np.ndarray, ang: np.ndarray) -> bytes:
    w = CdrWriter()
    w.write_f64_array(np.concatenate([lin, ang]))
    return w.to_bytes()


def _cdr_string(s: str) -> bytes:
    w = CdrWriter()
    w.write_string(s)
    return w.to_bytes()


def _cdr_f32_multiarray(vals: np.ndarray) -> bytes:
    w = CdrWriter()
    w.write_u32(1)  # 1 dim
    w.write_string("x")
    w.write_u32(len(vals))
    w.write_u32(len(vals))
    w.write_u32(0)  # data_offset
    w.write_u32(len(vals))
    w.write_f32_array(vals)
    return w.to_bytes()


def _cdr_raw_depth_image(depth_u16: np.ndarray) -> bytes:
    H, W = depth_u16.shape
    w = CdrWriter()
    w.write_ros_header(0, 0, "depth_cam")
    w.write_u32(H)
    w.write_u32(W)
    w.write_string("16UC1")
    w.write_u8(0)
    w.write_u32(W * 2)
    raw = depth_u16.astype("<u2").tobytes()
    w.write_u32(len(raw))
    w.write_bytes(raw)
    return w.to_bytes()


def _write_synthetic_multirate_mcap(mcap_path: Path, t0_ns: int) -> Dict[str, Any]:
    """Build a 1.0s multi-rate MCAP with realistic Unix epoch ns (> 2^53):
    - 200 Hz IMU CDR (/imu/cdr) AND 200 Hz IMU JSON (/imu/json)
    - 50 Hz JointState CDR (/joint_states)
    - 50 Hz Twist CDR (/cmd_vel -> action/ctrl)
    - 10 Hz JPEG CompressedImage CDR (/cam_front/compressed)
    - 10 Hz Float32MultiArray CDR (/ft_sensor) & 16UC1 Image CDR (/depth)
    - String language/subtask events CDR (/language: 'reach' @ 0.0s, 'grasp' @ 0.5s)
    """
    ts_200 = t0_ns + np.arange(200, dtype=np.int64) * 5_000_000  # 0 .. 995 ms
    ts_50 = t0_ns + np.arange(50, dtype=np.int64) * 20_000_000  # 0 .. 980 ms
    ts_10 = t0_ns + np.arange(10, dtype=np.int64) * 100_000_000  # 0 .. 900 ms

    rng = np.random.default_rng(303)
    imu_cdr_gt = np.zeros((200, 10), dtype=np.float64)
    imu_json_gt = np.zeros((200, 6), dtype=np.float64)
    joints_gt = rng.standard_normal((50, 12)).astype(np.float64)  # 6 pos + 6 vel
    twist_gt = rng.standard_normal((50, 6)).astype(np.float64)
    ft_gt = rng.standard_normal((10, 6)).astype(np.float32)
    depth_gt = rng.integers(400, 1500, size=(10, 24, 32), dtype=np.uint16)
    cam_frames = _make_rgb_frames(10, 48, 64, seed=55)
    cam_jpegs = _encode_jpegs(cam_frames, quality=91)

    with open(mcap_path, "wb") as fh:
        writer = McapWriter(fh)
        writer.start(profile="ros2")

        s_imu = writer.register_schema("sensor_msgs/msg/Imu", "ros2msg", b"")
        s_js = writer.register_schema("sensor_msgs/msg/JointState", "ros2msg", b"")
        s_tw = writer.register_schema("geometry_msgs/msg/Twist", "ros2msg", b"")
        s_ci = writer.register_schema("sensor_msgs/msg/CompressedImage", "ros2msg", b"")
        s_f32 = writer.register_schema("std_msgs/msg/Float32MultiArray", "ros2msg", b"")
        s_img = writer.register_schema("sensor_msgs/msg/Image", "ros2msg", b"")
        s_str = writer.register_schema("std_msgs/msg/String", "ros2msg", b"")
        s_imu_json = writer.register_schema("sensor_msgs/msg/Imu", "jsonschema", b"{}")

        ch_imu_cdr = writer.register_channel("/imu/cdr", "cdr", s_imu)
        ch_imu_json = writer.register_channel("/imu/json", "json", s_imu_json)
        ch_js = writer.register_channel("/joint_states", "cdr", s_js)
        ch_tw = writer.register_channel("/cmd_vel", "cdr", s_tw)
        ch_ci = writer.register_channel("/cam_front/compressed", "cdr", s_ci)
        ch_f32 = writer.register_channel("/ft_sensor", "cdr", s_f32)
        ch_img = writer.register_channel("/depth", "cdr", s_img)
        ch_str = writer.register_channel("/language", "cdr", s_str)

        # Language events at 0.0 s and 0.5 s
        writer.add_message(
            ch_str, log_time=int(t0_ns), publish_time=int(t0_ns), data=_cdr_string("reach")
        )
        writer.add_message(
            ch_str,
            log_time=int(t0_ns + 500_000_000),
            publish_time=int(t0_ns + 500_000_000),
            data=_cdr_string("grasp"),
        )

        for i, t in enumerate(ts_200):
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            gyro = np.array([0.1 * i, -0.05 * i, 0.02 * i], dtype=np.float64)
            acc = np.array([0.0, 0.0, 9.81 + 0.001 * i], dtype=np.float64)
            imu_cdr_gt[i] = np.concatenate([quat, gyro, acc])
            imu_json_gt[i] = np.concatenate([gyro, acc])

            writer.add_message(
                ch_imu_cdr,
                log_time=int(t),
                publish_time=int(t),
                data=_cdr_imu(int(t // 1_000_000_000), int(t % 1_000_000_000), quat, gyro, acc),
            )
            writer.add_message(
                ch_imu_json,
                log_time=int(t),
                publish_time=int(t),
                data=json.dumps(
                    {
                        "angular_velocity": {"x": float(gyro[0]), "y": float(gyro[1]), "z": float(gyro[2])},
                        "linear_acceleration": [float(acc[0]), float(acc[1]), float(acc[2])],
                    }
                ).encode("utf-8"),
            )

        for i, t in enumerate(ts_50):
            pos = joints_gt[i, :6]
            vel = joints_gt[i, 6:]
            writer.add_message(
                ch_js,
                log_time=int(t),
                publish_time=int(t),
                data=_cdr_joint_state([f"j{k}" for k in range(6)], pos, vel),
            )
            writer.add_message(
                ch_tw,
                log_time=int(t),
                publish_time=int(t),
                data=_cdr_twist(twist_gt[i, :3], twist_gt[i, 3:]),
            )

        for i, t in enumerate(ts_10):
            writer.add_message(
                ch_ci,
                log_time=int(t),
                publish_time=int(t),
                data=_cdr_compressed_image("jpeg", cam_jpegs[i]),
            )
            writer.add_message(
                ch_f32,
                log_time=int(t),
                publish_time=int(t),
                data=_cdr_f32_multiarray(ft_gt[i]),
            )
            writer.add_message(
                ch_img,
                log_time=int(t),
                publish_time=int(t),
                data=_cdr_raw_depth_image(depth_gt[i]),
            )

        writer.finish()

    return {
        "ts_200": ts_200,
        "ts_50": ts_50,
        "ts_10": ts_10,
        "imu_cdr_gt": imu_cdr_gt,
        "imu_json_gt": imu_json_gt,
        "joints_gt": joints_gt,
        "twist_gt": twist_gt,
        "ft_gt": ft_gt,
        "depth_gt": depth_gt,
        "cam_jpegs": cam_jpegs,
    }


@pytest.mark.parametrize("relative_ts", [True, False])
def test_mcap_multirate_cdr_json_align_and_active_events(
    tmp_path: Path, relative_ts: bool
):
    """Multi-rate MCAP -> WShard under BOTH relative_timestamps=True and False
    with realistic Unix 1.735e18 ns timestamps (> 2^53):
    verifies verify_identity, zero-recompression MJPEG, ep.align('50hz'), and active_events()."""
    t0_ns = 1_735_689_600_123_456_789  # > 2^53 (9.007e15)
    mcap_file = tmp_path / "ros2_bag.mcap"
    gt = _write_synthetic_multirate_mcap(mcap_file, t0_ns)

    topic_map = {
        "/imu/cdr": "signal/imu_cdr",
        "/imu/json": "signal/imu_json",
        "/joint_states": "signal/joints",
        "/cmd_vel": "action/ctrl",
        "/cam_front/compressed": "signal/cam_front",
        "/ft_sensor": "signal/ft",
        "/depth": "signal/depth",
        "/language": "event/language",
    }

    out_wshard = tmp_path / f"bag_rel_{relative_ts}.wshard"
    res_path = mcap_to_wshard(
        mcap_file,
        out_wshard,
        topic_map=topic_map,
        video_codec="mjpeg",
        relative_timestamps=relative_ts,
        episode_id="ros2_multirate_ep0",
        env_id="ros2_aloha",
    )
    assert res_path == out_wshard
    ident = verify_identity(out_wshard)
    assert len(ident) == 64

    ep = load_wshard(out_wshard)
    assert ep.id == "ros2_multirate_ep0"
    assert ep.env_id == "ros2_aloha"
    assert ep.length == 0
    assert ep.timebase.epoch_ns_str == str(t0_ns)

    # Provenance check
    assert ep.provenance is not None
    assert ep.provenance.run_id == "mcap_to_wshard"
    assert ep.provenance.source["source_file"] == "ros2_bag.mcap"
    assert (
        ep.provenance.source["source_sha256"]
        == hashlib.sha256(mcap_file.read_bytes()).hexdigest()
    )

    # Exact payload & native rate checks
    assert np.array_equal(ep.observations["imu_cdr"].data, gt["imu_cdr_gt"])
    assert ep.observations["imu_cdr"].sampling_rate_hz == pytest.approx(200.0)
    assert np.array_equal(ep.observations["imu_json"].data, gt["imu_json_gt"])
    assert ep.observations["imu_json"].sampling_rate_hz == pytest.approx(200.0)
    assert np.array_equal(ep.observations["joints"].data, gt["joints_gt"])
    assert ep.observations["joints"].sampling_rate_hz == pytest.approx(50.0)
    assert np.array_equal(ep.actions["ctrl"].data, gt["twist_gt"])
    assert ep.actions["ctrl"].sampling_rate_hz == pytest.approx(50.0)
    assert np.array_equal(ep.observations["ft"].data, gt["ft_gt"])
    assert np.array_equal(ep.observations["depth"].data, gt["depth_gt"])
    assert ep.observations["depth"].dtype == DType.UINT16

    # Zero-recompression MJPEG check
    cam_ch = ep.observations["cam_front"]
    assert cam_ch.is_video
    assert cam_ch.video.codec == "mjpeg"
    assert cam_ch.sampling_rate_hz == pytest.approx(10.0)
    assert cam_ch.data.tobytes() == b"".join(gt["cam_jpegs"])

    # Timestamp coordinate-frame check (§2.3)
    expected_200 = gt["ts_200"] - t0_ns if relative_ts else gt["ts_200"]
    expected_50 = gt["ts_50"] - t0_ns if relative_ts else gt["ts_50"]
    expected_10 = gt["ts_10"] - t0_ns if relative_ts else gt["ts_10"]
    assert np.array_equal(ep.observations["imu_cdr"].timestamps_ns, expected_200)
    assert np.array_equal(ep.actions["ctrl"].timestamps_ns, expected_50)
    assert np.array_equal(cam_ch.timestamps_ns, expected_10)

    # Event track MUST ALWAYS be episode-relative (safe <= 2^53 - 1) even when relative_ts=False!
    segs = ep.events["language"].segments
    assert len(segs) == 2
    assert segs[0].start_ns == 0
    assert segs[0].end_ns == 500_000_000
    assert segs[0].label == "reach"
    assert segs[1].start_ns == 500_000_000
    assert segs[1].end_ns < (1 << 53)
    assert segs[1].label == "grasp"

    # Align to 50 Hz and verify active_events() works identically in BOTH modes!
    aligned = ep.align("50hz")
    assert aligned.length == 50
    active = aligned.active_events("language")
    assert len(active) == 50
    # First 25 steps (0 .. 480 ms) -> "reach"; steps 25..49 (500 .. 980 ms) -> "grasp"
    assert all([s.label for s in active[k]] == ["reach"] for k in range(25))
    assert all([s.label for s in active[k]] == ["grasp"] for k in range(25, 50))
    # Aligned 50 Hz joints match exact 50 Hz source samples
    assert np.array_equal(aligned.observations["joints"].data, gt["joints_gt"])


def test_mcap_custom_decoder_and_h264_mode(tmp_path: Path):
    """Custom decoders override built-ins and H.264 video encoding works on CompressedImage."""
    t0 = 1_700_000_000_000_000_000
    mcap_path = tmp_path / "custom.mcap"
    frames = _make_rgb_frames(8, 32, 32, seed=9)
    jpegs = _encode_jpegs(frames, quality=90)

    with open(mcap_path, "wb") as fh:
        writer = McapWriter(fh)
        writer.start()
        s_cust = writer.register_schema("custom/ProprioBin", "raw", b"")
        s_ci = writer.register_schema("sensor_msgs/msg/CompressedImage", "ros2msg", b"")
        c_cust = writer.register_channel("/custom_state", "custom_bin", s_cust)
        c_ci = writer.register_channel("/cam", "cdr", s_ci)
        for i in range(8):
            ts = t0 + i * 50_000_000
            payload = np.array([i * 1.5, -i * 0.5], dtype="<f4").tobytes()
            writer.add_message(c_cust, log_time=ts, publish_time=ts, data=payload)
            writer.add_message(
                c_ci,
                log_time=ts,
                publish_time=ts,
                data=_cdr_compressed_image("jpeg", jpegs[i]),
            )
        writer.finish()

    out_path = tmp_path / "custom.wshard"
    mcap_to_wshard(
        mcap_path,
        out_path,
        decoders={"/custom_state": lambda raw, _schema: np.frombuffer(raw, dtype="<f4")},
        video_codec="h264",
        gop_size=4,
        crf=18,
    )
    assert len(verify_identity(out_path)) == 64
    ep = load_wshard(out_path)
    assert ep.observations["custom_state"].dtype == DType.FLOAT32
    assert ep.observations["custom_state"].data.shape == (8, 2)
    assert ep.observations["cam"].is_video
    assert ep.observations["cam"].video.codec == "h264"
    decoded = decode_video_frames(ep.observations["cam"], [0, 5, 7])
    assert decoded.shape == (3, 32, 32, 3)


# ============================================================
# 3. Hardened wshard.lerobot Tests (No external lerobot/torch needed!)
# ============================================================


@dataclass
class _MockLeRobotDataset:
    root: Path
    meta: LocalLeRobotMeta
    frames: List[Dict[str, Any]]

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.frames[idx]


def test_lerobot_all_13_dtypes_fps_and_video_mode(tmp_path: Path):
    """Verify:
    1. _NP_TO_DTYPE and _TORCH_DTYPE cover all 13 W-SHARD dtypes (incl. uint16 depth & bfloat16).
    2. convert_dataset preserves meta.fps == 10.0 in ep.timebase.tick_hz.
    3. Video-block mode (video_codec='h264') encodes camera streams as ContentTypeVideo
       and WShardDatasetReader decodes frames via minimal enclosing GOPs.
    """
    all_wshard_dtypes = set(DType)
    assert set(_NP_TO_DTYPE.values()) == all_wshard_dtypes
    for dt_name in (
        "float64",
        "float32",
        "float16",
        "bfloat16",
        "int64",
        "int32",
        "int16",
        "int8",
        "uint64",
        "uint32",
        "uint16",
        "uint8",
        "bool",
    ):
        assert dt_name in _TORCH_DTYPE

    # Build a 2-episode synthetic dataset exercising all 13 dtypes + RGB camera + uint16 depth
    src_root = tmp_path / "src_ds"
    (src_root / "meta").mkdir(parents=True)
    ep_lengths = [12, 10]
    total_T = sum(ep_lengths)

    features: Dict[str, Dict[str, Any]] = {
        "observation.image": {"dtype": "video", "shape": [32, 32, 3]},
        "observation.depth": {"dtype": "uint16", "shape": [16, 16]},
        "observation.f64": {"dtype": "float64", "shape": [2]},
        "observation.f32": {"dtype": "float32", "shape": [2]},
        "observation.f16": {"dtype": "float16", "shape": [2]},
        "observation.bf16": {"dtype": "bfloat16", "shape": [2]},
        "observation.i64": {"dtype": "int64", "shape": [2]},
        "observation.i32": {"dtype": "int32", "shape": [2]},
        "observation.i16": {"dtype": "int16", "shape": [2]},
        "observation.i8": {"dtype": "int8", "shape": [2]},
        "observation.u64": {"dtype": "uint64", "shape": [2]},
        "observation.u32": {"dtype": "uint32", "shape": [2]},
        "observation.u8": {"dtype": "uint8", "shape": [2]},
        "observation.flag": {"dtype": "bool", "shape": [1]},
        "action": {"dtype": "float32", "shape": [4]},
        "next.reward": {"dtype": "float32", "shape": [1]},
        "next.done": {"dtype": "bool", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
    }
    (src_root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "fps": 10,
                "total_episodes": 2,
                "total_frames": total_T,
                "features": features,
            }
        ),
        encoding="utf-8",
    )

    meta = LocalLeRobotMeta(
        fps=10.0,
        total_episodes=2,
        total_frames=total_T,
        features=features,
        episodes=[
            {"episode_index": 0, "dataset_from_index": 0, "dataset_to_index": 12},
            {"episode_index": 1, "dataset_from_index": 12, "dataset_to_index": 22},
        ],
        tasks={0: "Pick depth object"},
        camera_keys=["observation.image"],
        depth_keys=[],
    )

    rgb_all = _make_rgb_frames(total_T, 32, 32, seed=88)
    frames: List[Dict[str, Any]] = []
    for i in range(total_T):
        # LeRobot datasets yield CHW for camera_keys
        chw_img = np.transpose(rgb_all[i], (2, 0, 1))
        frames.append(
            {
                "observation.image": chw_img,
                "observation.depth": np.full((16, 16), 500 + i * 17, dtype=np.uint16),
                "observation.f64": np.array([i * 0.125, -i * 0.5], dtype=np.float64),
                "observation.f32": np.array([i * 1.25, -i * 2.5], dtype=np.float32),
                "observation.f16": np.array([i * 0.5, 1.5], dtype=np.float16),
                "observation.bf16": np.array(
                    [i * 0.5, -2.0], dtype=ml_dtypes.bfloat16
                ),
                "observation.i64": np.array([i, -i * 100], dtype=np.int64),
                "observation.i32": np.array([i * 10, -i], dtype=np.int32),
                "observation.i16": np.array([i * 3, -i * 3], dtype=np.int16),
                "observation.i8": np.array([i % 64, -(i % 64)], dtype=np.int8),
                "observation.u64": np.array([i * 1000, 42], dtype=np.uint64),
                "observation.u32": np.array([i * 50, 99], dtype=np.uint32),
                "observation.u8": np.array([i % 255, 200], dtype=np.uint8),
                "observation.flag": np.array([i % 2 == 0], dtype=np.bool_),
                "action": np.array([0.1 * i, 0.2 * i, -0.1 * i, 1.0], dtype=np.float32),
                "next.reward": np.array([float(i) * 0.05], dtype=np.float32),
                "next.done": np.array([i in (11, 21)], dtype=np.bool_),
                "task_index": np.array([0], dtype=np.int64),
            }
        )

    mock_ds = _MockLeRobotDataset(root=src_root, meta=meta, frames=frames)

    # A. Lossless raw conversion: check all 13 dtypes + meta.fps == 10.0
    out_raw = tmp_path / "out_raw"
    written_raw = convert_dataset("mock/depth13", out_raw, dataset=mock_ds)
    assert len(written_raw) == 2
    for p in written_raw:
        assert len(verify_identity(p)) == 64

    ep0 = load_wshard(written_raw[0])
    assert ep0.timebase.tick_hz == 10.0  # Fix 2: NOT hardcoded 30.0!
    assert ep0.observations["depth"].dtype == DType.UINT16
    assert ep0.observations["bf16"].dtype == DType.BFLOAT16

    reader_raw = WShardDatasetReader(
        meta=meta,
        root=out_raw,
        episodes=None,
        tolerance_s=1e-4,
        delta_timestamps={"action": [-0.1, 0.0, 0.1]},
        image_transforms=None,
        return_uint8=True,
        cache_max_mb=16.0,
    )
    assert len(reader_raw) == total_T
    def _as_np(val: Any) -> np.ndarray:
        # Handle torch.bfloat16 cleanly when PyTorch is installed (NumPy cannot
        # convert torch.bfloat16 directly without viewing the 16-bit payload).
        if hasattr(val, "dtype") and str(val.dtype) == "torch.bfloat16":
            import torch as _torch

            u16 = val.detach().cpu().contiguous().view(_torch.uint16).numpy()
            if ml_dtypes is not None:
                return u16.view(ml_dtypes.bfloat16)
            return u16
        return np.asarray(val)

    for idx in (0, 5, 11, 12, 21):
        item = reader_raw.get_item(idx)
        src = frames[idx]
        assert np.array_equal(_as_np(item["observation.image"]), src["observation.image"])
        assert np.array_equal(_as_np(item["observation.depth"]), src["observation.depth"])
        assert _as_np(item["observation.depth"]).dtype == np.uint16
        for k in (
            "observation.f64",
            "observation.f32",
            "observation.f16",
            "observation.bf16",
            "observation.i64",
            "observation.i32",
            "observation.i16",
            "observation.i8",
            "observation.u64",
            "observation.u32",
            "observation.u8",
            "observation.flag",
        ):
            assert np.array_equal(_as_np(item[k]), src[k]), (idx, k)
        assert item["task"] == "Pick depth object"
        assert "action_is_pad" in item

    # At episode boundary idx=12 (start of ep 1), delta -0.1s (-1 step) is padded
    item_ep1_start = reader_raw.get_item(12)
    assert list(np.asarray(item_ep1_start["action_is_pad"])) == [True, False, False]

    # B. Video-block mode (video_codec="h264")
    out_vid = tmp_path / "out_vid"
    written_vid = convert_dataset(
        "mock/depth13",
        out_vid,
        video_codec="h264",
        gop_size=5,
        crf=18,
        dataset=mock_ds,
    )
    for p in written_vid:
        assert len(verify_identity(p)) == 64

    ep0_vid = load_wshard(written_vid[0])
    assert ep0_vid.observations["image"].is_video
    assert ep0_vid.observations["image"].video.codec == "h264"
    assert ep0_vid.observations["depth"].dtype == DType.UINT16  # Depth stays lossless!
    assert ep0_vid.timebase.tick_hz == 10.0

    reader_vid = WShardDatasetReader(
        meta=meta,
        root=out_vid,
        delta_timestamps={"observation.image": [-0.1, 0.0]},
        return_uint8=True,
        cache_max_mb=4.0,
    )
    for idx in (0, 7, 11, 12, 19):
        v_item = reader_vid.get_item(idx)
        assert np.asarray(v_item["observation.image"]).shape == (2, 3, 32, 32)
        assert np.array_equal(
            np.asarray(v_item["observation.depth"]), frames[idx]["observation.depth"]
        )
        assert reader_vid.cache_bytes <= 4 * 1024 * 1024


def test_lerobot_bounded_mb_lru_cache_1000_random_reads_pusht(tmp_path: Path):
    """Suite B7 gate: bounded-MB LRU cache (cache_max_mb=8) under 1,000 random reads
    across real /home/omen/wsrl-lab/pusht-wshard/ (206 episodes, ~32 MB compressed /
    ~900 MB uncompressed RGB) — or synthetic multi-MB fallback if absent:
    - Peak tracked cache_bytes strictly <= 8 MiB on EVERY read
    - Zero cross-instance cache leaks
    - 0 value mismatches vs uncached reader (cache_max_mb=0)
    - Oversized single-episode budget gracefully serves uncached (cache_bytes == 0)
    """
    real_pusht_root = Path("/home/omen/wsrl-lab/pusht-wshard")
    if (real_pusht_root / "wshard" / "episode_000000.wshard").is_file():
        ds_root = real_pusht_root
        meta = load_local_lerobot_meta(ds_root)
        assert meta.total_episodes == 206
        assert meta.fps == 10.0
    else:
        # Fallback: generate 12 synthetic ~1.5 MB episodes (~18 MB > 8 MiB cap)
        ds_root = tmp_path / "syn_pusht"
        (ds_root / "meta").mkdir(parents=True)
        n_eps, ep_len = 12, 45
        feats = {
            "observation.image": {"dtype": "video", "shape": [96, 96, 3]},
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
            "next.reward": {"dtype": "float32", "shape": [1]},
            "next.done": {"dtype": "bool", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        }
        (ds_root / "meta" / "info.json").write_text(
            json.dumps(
                {
                    "fps": 10,
                    "total_episodes": n_eps,
                    "total_frames": n_eps * ep_len,
                    "features": feats,
                }
            ),
            encoding="utf-8",
        )
        meta = LocalLeRobotMeta(
            fps=10.0,
            total_episodes=n_eps,
            total_frames=n_eps * ep_len,
            features=feats,
            episodes=[
                {
                    "episode_index": e,
                    "dataset_from_index": e * ep_len,
                    "dataset_to_index": (e + 1) * ep_len,
                }
                for e in range(n_eps)
            ],
            tasks={0: "Push T"},
            camera_keys=["observation.image"],
        )
        rgb = _make_rgb_frames(ep_len, 96, 96, seed=1)
        all_frames = [
            {
                "observation.image": np.transpose(rgb[i % ep_len], (2, 0, 1)),
                "observation.state": np.array([float(i), -float(i)], dtype=np.float32),
                "action": np.array([0.5 * i, 1.0], dtype=np.float32),
                "next.reward": np.array([0.1], dtype=np.float32),
                "next.done": np.array([(i + 1) % ep_len == 0], dtype=np.bool_),
                "task_index": np.array([0], dtype=np.int64),
            }
            for i in range(n_eps * ep_len)
        ]
        convert_dataset(
            "lerobot/pusht",
            ds_root,
            dataset=_MockLeRobotDataset(root=ds_root, meta=meta, frames=all_frames),
        )

    budget_bytes = 8 * 1024 * 1024  # 8 MiB
    reader_cached = WShardDatasetReader(meta=meta, root=ds_root, cache_max_mb=8.0)
    reader_peer = WShardDatasetReader(meta=meta, root=ds_root, cache_max_mb=8.0)
    reader_uncached = WShardDatasetReader(meta=meta, root=ds_root, cache_max_mb=0.0)

    assert reader_cached.cache_max_bytes == budget_bytes
    assert reader_cached.cache_bytes == 0
    assert reader_peer.cache_bytes == 0

    rng = np.random.default_rng(42)
    random_indices = rng.integers(0, len(reader_cached), size=1000).tolist()
    peak_cache_bytes = 0

    for step_i, frame_idx in enumerate(random_indices):
        got = reader_cached.get_item(frame_idx)
        cur_bytes = reader_cached.cache_bytes
        if cur_bytes > peak_cache_bytes:
            peak_cache_bytes = cur_bytes

        # Strict 8 MiB bound at every single read
        assert 0 <= cur_bytes <= budget_bytes, (
            f"Read {step_i} (idx={frame_idx}): cache_bytes={cur_bytes} > {budget_bytes}"
        )
        # Zero cross-instance leakage onto peer reader
        assert reader_peer.cache_bytes == 0

        # Spot-check exact item equality against uncached reader across 40 samples
        if step_i % 25 == 0:
            ref = reader_uncached.get_item(frame_idx)
            assert reader_uncached.cache_bytes == 0
            assert got.keys() == ref.keys()
            for k in got:
                if k == "task":
                    assert got[k] == ref[k]
                else:
                    assert np.array_equal(np.asarray(got[k]), np.asarray(ref[k])), (
                        frame_idx,
                        k,
                    )

    assert peak_cache_bytes > 0
    assert peak_cache_bytes <= budget_bytes

    # Independent peer instance cache lifecycle check
    _ = reader_peer.get_item(0)
    assert reader_peer.cache_bytes > 0
    reader_cached.clear_cache()
    assert reader_cached.cache_bytes == 0
    assert reader_peer.cache_bytes > 0  # Peer untouched!

    # Single episode larger than tiny budget (0.01 MiB = 10 KiB) -> served uncached cleanly
    reader_tiny = WShardDatasetReader(meta=meta, root=ds_root, cache_max_mb=0.01)
    tiny_item = reader_tiny.get_item(random_indices[0])
    ref_item = reader_uncached.get_item(random_indices[0])
    assert reader_tiny.cache_bytes == 0
    assert np.array_equal(
        np.asarray(tiny_item["observation.image"]),
        np.asarray(ref_item["observation.image"]),
    )


def test_bridges_additional_schemas_env_override_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Cover Float64MultiArray, sensor_msgs/msg/Image bgr8->RGB, WSHARD_LEROBOT_CACHE_MB
    environment variable, and fail-closed validation across all three bridges."""
    # 1. Float64MultiArray + bgr8 Image CDR in MCAP
    mcap_p = tmp_path / "extra.mcap"
    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr[:, :, 0] = 250  # Blue channel in BGR
    bgr[:, :, 2] = 10   # Red channel in BGR

    with open(mcap_p, "wb") as fh:
        writer = McapWriter(fh)
        writer.start()
        s_f64 = writer.register_schema("std_msgs/msg/Float64MultiArray", "ros2msg", b"")
        s_img = writer.register_schema("sensor_msgs/msg/Image", "ros2msg", b"")
        c_f64 = writer.register_channel("/f64_arr", "cdr", s_f64)
        c_img = writer.register_channel("/bgr_cam", "cdr", s_img)

        for i in range(4):
            t = 1_000_000_000 + i * 25_000_000
            wf = CdrWriter()
            wf.write_u32(2)  # 2 dims (2x3)
            wf.write_string("r")
            wf.write_u32(2)
            wf.write_u32(6)
            wf.write_string("c")
            wf.write_u32(3)
            wf.write_u32(3)
            wf.write_u32(0)
            wf.write_u32(6)
            wf.write_f64_array([float(i + k) for k in range(6)])
            writer.add_message(c_f64, log_time=t, publish_time=t, data=wf.to_bytes())

            wi = CdrWriter()
            wi.write_ros_header(0, 0, "cam")
            wi.write_u32(16)
            wi.write_u32(16)
            wi.write_string("bgr8")
            wi.write_u8(0)
            wi.write_u32(16 * 3)
            raw_bgr = bgr.tobytes()
            wi.write_u32(len(raw_bgr))
            wi.write_bytes(raw_bgr)
            writer.add_message(c_img, log_time=t, publish_time=t, data=wi.to_bytes())

        writer.finish()

    out_ws = tmp_path / "extra.wshard"
    mcap_to_wshard(mcap_p, out_ws)
    assert len(verify_identity(out_ws)) == 64
    ep = load_wshard(out_ws)
    assert ep.observations["f64_arr"].data.shape == (4, 2, 3)
    assert ep.observations["f64_arr"].dtype == DType.FLOAT64
    # bgr8 decoded to RGB: R == 10, B == 250
    assert int(ep.observations["bgr_cam"].data[0, 0, 0, 0]) == 10
    assert int(ep.observations["bgr_cam"].data[0, 0, 0, 2]) == 250

    # 2. Fail-closed HDF5 checks: unknown layout & non-monotonic timestamps
    bad_layout_h5 = tmp_path / "bad_layout.hdf5"
    with h5py.File(bad_layout_h5, "w") as f:
        f.create_dataset("unrelated", data=np.arange(5))
    with pytest.raises(ValueError, match="auto-detect"):
        aloha_hdf5_to_wshard(bad_layout_h5, tmp_path / "nope.wshard")

    bad_ts_h5 = tmp_path / "bad_ts.hdf5"
    with h5py.File(bad_ts_h5, "w") as f:
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=np.zeros((4, 2), dtype=np.float32))
        f.create_dataset("timestamps", data=np.array([0.0, 0.2, 0.1, 0.3]))
    with pytest.raises(ValueError, match="monotonic"):
        aloha_hdf5_to_wshard(bad_ts_h5, tmp_path / "nope2.wshard")

    # 3. Fail-closed empty MCAP
    empty_mcap = tmp_path / "empty.mcap"
    with open(empty_mcap, "wb") as fh:
        w = McapWriter(fh)
        w.start()
        w.finish()
    with pytest.raises(ValueError, match="no messages"):
        mcap_to_wshard(empty_mcap, tmp_path / "nope3.wshard")

    # 4. WSHARD_LEROBOT_CACHE_MB env override & negative cache_max_mb guard
    meta = LocalLeRobotMeta(
        fps=10.0,
        total_episodes=1,
        total_frames=2,
        features={"action": {"dtype": "float32", "shape": [2]}},
        episodes=[{"episode_index": 0, "dataset_from_index": 0, "dataset_to_index": 2}],
    )
    monkeypatch.setenv("WSHARD_LEROBOT_CACHE_MB", "12.5")
    r_env = WShardDatasetReader(meta=meta, root=tmp_path)
    assert r_env.cache_max_bytes == int(12.5 * 1024 * 1024)

    with pytest.raises(ValueError, match="cache_max_mb"):
        WShardDatasetReader(meta=meta, root=tmp_path, cache_max_mb=-1.0)

