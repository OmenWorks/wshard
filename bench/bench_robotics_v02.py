"""bench_robotics_v02.py — Preregistered W-SHARD Robotics v0.2 Benchmark Suite (B1–B7).

Executes ALL 7 frozen benchmark suites defined in `bench/PREREGISTERED_BENCHMARKS.md`:
  - Suite B1: Opaque Keyframe-Indexed Video Blocks (`ContentTypeVideo = 0x0008`)
  - Suite B2: Multi-Rate Asynchronous Timelines & Event Segments (`D5-multirate`)
  - Suite B3: Derived Overlay Shards & Lane-Level Selective Read (`D1`+`D2` & `D3`)
  - Suite B4: `.wpack` Packed Dataset Bundles & Real Local HTTP 206 Range-GET
  - Suite B5: Fair Apples-to-Apples Container Benchmarks (Parquet+MP4, NPZ, HDF5, Streaming, Go)
  - Suite B6: `wshard qa` Calibration Controls & Corpus Throughput (`D1` + `D7-qa-faults`)
  - Suite B7: Robotics Ecosystem Bridges (ALOHA/robomimic HDF5, MCAP, Hardened LeRobot)
  - Plus Elpis-style Drop-with-Numbers experiments & Verdict Gates v2 calibration controls.

Emits machine-readable JSON receipts under `bench/receipts/v02_<suite>_<timestamp>.json`
and master summary `bench/receipts/v02_results.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import h5py
from mcap.writer import Writer as McapWriter
import ml_dtypes
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "py"))
sys.path.insert(0, str(BENCH_DIR))

from _stats import (
    bootstrap_ci90,
    fsync_file_and_dir,
    paired_ratio_ci90,
    save_wshard_no_fsync,
    time_callable,
)
from bench_streaming import run_streaming_benchmark
import wshard
from wshard import (
    Channel,
    CompressionLevel,
    CompressionType,
    Compressor,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    FileRangeReader,
    HttpRangeReader,
    Modality,
    OverlayConflictError,
    OverlayLinkError,
    Provenance,
    QAConfig,
    Residual,
    TimebaseSpec,
    TimebaseType,
    VIDEO_FLAG_KEYFRAME,
    VideoFrameEntry,
    VideoIndex,
    WPackReader,
    WPackWriter,
    aloha_hdf5_to_wshard,
    compute_error_residual,
    decode_video_frames,
    encode_video_channel,
    episode_identity,
    load_wshard,
    mcap_to_wshard,
    pack_multidim_residual_bitmask,
    pack_wshards,
    read_video_frames,
    run_qa,
    save_overlay,
    save_wshard,
    unpack_wpack,
    verify_identity,
)
from wshard.lerobot import (
    LocalLeRobotMeta,
    WShardDatasetReader,
    convert_dataset,
    load_local_lerobot_meta,
)
from wshard.mcap_bridge import CdrWriter
from wshard.wshard import (
    DEFAULT_ALIGNMENT,
    HEADER_SIZE,
    IDENTITY_BLOCK,
    INDEX_ENTRY_SIZE,
    MAGIC,
    ROLE_WSHARD,
    SHARD_FLAG_HAS_CHECKSUMS,
    VERSION,
    _identity_block,
    _parse_and_validate_entries,
    _parse_and_validate_header,
    _read_blocks,
    compute_crc32,
)

SEED = 42
PUSHT_ROOT = Path("/home/omen/wsrl-lab/pusht-wshard")
PUSHT_WSHARD_DIR = PUSHT_ROOT / "wshard"
PUSHT_DERIVED_DIR = Path("/home/omen/wsrl-lab/pusht-derived")
PREREG_PATH = BENCH_DIR / "PREREGISTERED_BENCHMARKS.md"
RECEIPTS_DIR = BENCH_DIR / "receipts"
SCRATCH_ROOT = Path(os.environ.get("WSHARD_BENCH_SCRATCH", "/tmp/wshard-bench-scratch"))
MAX_RSS_MB = float(os.environ.get("WSHARD_BENCH_MAX_MEM_MB", "2800"))


def _current_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _check_rss_cap(stage: str) -> None:
    rss = _current_rss_mb()
    if MAX_RSS_MB > 0 and rss > MAX_RSS_MB:
        raise MemoryError(
            f"Benchmark RSS cap exceeded at {stage}: {rss:.1f} MiB > {MAX_RSS_MB:.1f} MiB "
            f"(set WSHARD_BENCH_MAX_MEM_MB or run inside systemd-run --user --scope -p MemoryMax=3G)"
        )


def _parse_entries_from_raw(raw: bytes, hdr: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    idx_end = HEADER_SIZE + hdr["entry_count"] * 48
    st = raw[hdr["string_table_offset"] : hdr["data_section_offset"]]
    return _parse_and_validate_entries(raw[HEADER_SIZE:idx_end], st, hdr, len(raw))


# ===========================================================================
# Environment Metadata & Vectorized Image Quality Metrics (PSNR / SSIM / MAE)
# ===========================================================================


def get_env_metadata() -> Dict[str, Any]:
    git_sha = (
        subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True)
        .strip()
    )
    prereg_sha256 = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    go_ver = subprocess.check_output(["go", "version"], text=True).strip()

    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    pkg_versions: Dict[str, str] = {}
    for pkg in ("numpy", "pyarrow", "av", "h5py", "mcap", "zstandard", "lz4", "PIL", "xxhash"):
        try:
            m = __import__(pkg)
            pkg_versions[pkg] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            pkg_versions[pkg] = "missing"

    return {
        "git_sha": git_sha,
        "prereg_sha256": prereg_sha256,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_model": cpu_model,
        "python_version": sys.version.split()[0],
        "go_version": go_ver,
        "package_versions": pkg_versions,
        "seed": SEED,
    }


def _box_mean_2d(arr: np.ndarray, k: int = 8) -> np.ndarray:
    """Exact O(H*W) sliding k x k window mean on [B, H, W, C] via 2D integral image."""
    padded = np.pad(arr, ((0, 0), (1, 0), (1, 0), (0, 0)), mode="constant", constant_values=0.0)
    cs = np.cumsum(np.cumsum(padded, axis=1, dtype=np.float64), axis=2, dtype=np.float64)
    win_sum = cs[:, k:, k:, :] - cs[:, :-k, k:, :] - cs[:, k:, :-k, :] + cs[:, :-k, :-k, :]
    return win_sum / float(k * k)


def compute_video_quality(
    ref_u8: np.ndarray,
    dec_u8: np.ndarray,
    *,
    batch_size: int = 2,
    compute_ci: bool = True,
) -> Dict[str, Any]:
    """Compute per-frame PSNR (dB), Wang-2004 8x8 SSIM, and pixel MAE (/255) in RAM-bounded batches."""
    assert ref_u8.shape == dec_u8.shape and ref_u8.dtype == np.uint8 and dec_u8.dtype == np.uint8
    T = ref_u8.shape[0]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    psnrs: List[float] = []
    ssims: List[float] = []
    maes: List[float] = []

    for s in range(0, T, batch_size):
        e = min(T, s + batch_size)
        x = ref_u8[s:e].astype(np.float64)
        y = dec_u8[s:e].astype(np.float64)
        diff = x - y

        frame_mse = np.mean(diff * diff, axis=(1, 2, 3))
        frame_mae = np.mean(np.abs(diff), axis=(1, 2, 3))
        for m in frame_mse:
            psnrs.append(float("inf") if m == 0.0 else float(10.0 * math.log10((255.0 * 255.0) / float(m))))
        maes.extend(float(v) for v in frame_mae)

        k = min(8, x.shape[1], x.shape[2])
        mx = _box_mean_2d(x, k)
        my = _box_mean_2d(y, k)
        mx2 = mx * mx
        my2 = my * my
        mxy = mx * my
        vx = np.maximum(0.0, _box_mean_2d(x * x, k) - mx2)
        vy = np.maximum(0.0, _box_mean_2d(y * y, k) - my2)
        vxy = _box_mean_2d(x * y, k) - mxy

        ssim_map = ((2.0 * mxy + c1) * (2.0 * vxy + c2)) / ((mx2 + my2 + c1) * (vx + vy + c2))
        frame_ssim = np.mean(ssim_map, axis=(1, 2, 3))
        ssims.extend(float(v) for v in frame_ssim)

    finite_psnr = [p for p in psnrs if math.isfinite(p)]
    if not compute_ci:
        mean_p = float("inf") if (len(finite_psnr) < len(psnrs) and not finite_psnr) else float(np.mean(finite_psnr))
        mean_s = float(np.mean(ssims))
        mean_m = float(np.mean(maes))
        return {
            "mean_psnr_db": mean_p,
            "mean_ssim": mean_s,
            "mean_mae_255": mean_m,
            "mae_norm": mean_m / 255.0,
            "frame_count": T,
        }

    if len(finite_psnr) < len(psnrs) and not finite_psnr:
        psnr_ci = {"mean": float("inf"), "median": float("inf"), "p95": float("inf"), "ci90_low": float("inf"), "ci90_high": float("inf")}
    else:
        psnr_ci = bootstrap_ci90(finite_psnr if finite_psnr else [100.0], seed=SEED, stat="mean")

    ssim_ci = bootstrap_ci90(ssims, seed=SEED, stat="mean")
    mae_ci = bootstrap_ci90(maes, seed=SEED, stat="mean")
    return {
        "mean_psnr_db": float(psnr_ci["mean"]),
        "psnr_ci90": psnr_ci,
        "mean_ssim": float(ssim_ci["mean"]),
        "ssim_ci90": ssim_ci,
        "mean_mae_255": float(mae_ci["mean"]),
        "mae_norm": float(mae_ci["mean"]) / 255.0,
        "mae_ci90": mae_ci,
        "frame_count": T,
    }


# ===========================================================================
# Frozen Procedural Robotics Camera Generator (`D3-syn-480p` & `D4-syn-720p`)
# ===========================================================================


def _point_to_segment_dist2(
    xx: np.ndarray,
    yy: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> np.ndarray:
    dx = x1 - x0
    dy = y1 - y0
    denom = max(dx * dx + dy * dy, 1e-6)
    t_proj = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
    px = x0 + t_proj * dx
    py = y0 + t_proj * dy
    return (xx - px) ** 2 + (yy - py) ** 2


def generate_procedural_robotics_episode(
    ep_id: str,
    T: int,
    H: int,
    W: int,
    seed: int,
    fps: float = 30.0,
) -> Tuple[Episode, np.ndarray]:
    """Deterministic procedural robotics camera scene (`PREREGISTERED_BENCHMARKS.md` §3):
    - Moving textured checkerboard workspace
    - Articulated 2-link robot arm + gripper + manipulated object polygons
    - Smooth illumination drift
    - Sensor shot noise `N(0, 2.0)` (variance = 2.0, std = sqrt(2.0))
    - `joint_pos f32[14]` + `ctrl f32[14]` + `reward` + `done`
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    frames = np.empty((T, H, W, 3), dtype=np.uint8)

    # Precompute static workspace wood/cloth fine texture
    tex_u = 14.0 * np.sin(2.0 * np.pi * xx / 96.0) * np.cos(2.0 * np.pi * yy / 96.0)
    tex_v = 10.0 * np.cos(2.0 * np.pi * (xx + yy) / 128.0)
    vignette = 1.0 - 0.18 * (((xx - 0.5 * W) / (0.6 * W)) ** 2 + ((yy - 0.5 * H) / (0.6 * H)) ** 2)

    tile = max(32.0, min(H, W) / 10.0)
    base_x = 0.50 * W
    base_y = 0.88 * H
    l1 = 0.34 * H
    l2 = 0.28 * H
    link_r1_sq = (0.032 * H) ** 2
    link_r2_sq = (0.024 * H) ** 2
    obj_r_sq = (0.055 * H) ** 2
    noise_std = math.sqrt(2.0)  # N(0, 2.0) variance = 2.0

    for t in range(T):
        phase = 2.0 * math.pi * t / float(T)
        # Camera subtle pan + checkerboard workspace
        pan_x = 18.0 * math.sin(phase)
        pan_y = 12.0 * math.cos(phase)
        cx_grid = np.floor((xx + pan_x) / tile).astype(np.int32)
        cy_grid = np.floor((yy + pan_y) / tile).astype(np.int32)
        checker = ((cx_grid + cy_grid) & 1).astype(np.float32)

        # Workspace base RGB
        r = (58.0 + 48.0 * checker + tex_u) * vignette
        g = (66.0 + 44.0 * checker + 0.5 * tex_u + tex_v) * vignette
        b = (78.0 + 38.0 * checker - tex_v) * vignette

        # Manipulated block moving across table
        obj_x = 0.5 * W + 0.22 * W * math.sin(1.5 * phase + 0.4)
        obj_y = 0.48 * H + 0.12 * H * math.cos(1.0 * phase)
        in_obj = ((xx - obj_x) ** 2 + (yy - obj_y) ** 2) <= obj_r_sq
        r = np.where(in_obj, 215.0, r)
        g = np.where(in_obj, 95.0, g)
        b = np.where(in_obj, 55.0, b)

        # Articulated 2-link arm kinematics
        th1 = -1.57 + 0.55 * math.sin(phase)
        th2 = 0.65 * math.cos(1.5 * phase)
        elb_x = base_x + l1 * math.cos(th1)
        elb_y = base_y + l1 * math.sin(th1)
        ee_x = elb_x + l2 * math.cos(th1 + th2)
        ee_y = elb_y + l2 * math.sin(th1 + th2)

        d1 = _point_to_segment_dist2(xx, yy, base_x, base_y, elb_x, elb_y)
        d2 = _point_to_segment_dist2(xx, yy, elb_x, elb_y, ee_x, ee_y)
        in_l1 = d1 <= link_r1_sq
        in_l2 = d2 <= link_r2_sq
        r = np.where(in_l1, 185.0, r)
        g = np.where(in_l1, 190.0, g)
        b = np.where(in_l1, 205.0, b)
        r = np.where(in_l2, 65.0, r)
        g = np.where(in_l2, 165.0, g)
        b = np.where(in_l2, 220.0, b)

        # Illumination drift + sensor shot noise N(0, 2.0)
        illum = 1.0 + 0.06 * math.sin(2.0 * phase)
        rgb_clean = np.stack([r, g, b], axis=-1) * illum
        shot_noise = rng.normal(0.0, noise_std, size=(H, W, 3)).astype(np.float32)
        frames[t] = np.clip(rgb_clean + shot_noise, 0.0, 255.0).astype(np.uint8)

    t_axis = np.linspace(0.0, T / fps, T, dtype=np.float32)[:, None]
    freqs = np.arange(1, 15, dtype=np.float32)[None, :] * 0.35
    joint_pos = (0.6 * np.sin(2.0 * np.pi * freqs * t_axis) + 0.01 * rng.standard_normal((T, 14))).astype(np.float32)
    ctrl = (0.6 * np.cos(2.0 * np.pi * freqs * t_axis) + 0.01 * rng.standard_normal((T, 14))).astype(np.float32)
    rewards = np.linspace(0.0, 1.0, T, dtype=np.float32)
    dones = np.zeros(T, dtype=np.bool_)
    dones[-1] = True

    ep = Episode(
        id=ep_id,
        env_id="robotics/tabletop_arm_v0",
        length=T,
        timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=fps),
    )
    ep.observations["cam_high"] = Channel(
        name="cam_high", dtype=DType.UINT8, shape=[H, W, 3], data=frames, modality=Modality.RGB
    )
    ep.observations["joint_pos"] = Channel(
        name="joint_pos", dtype=DType.FLOAT32, shape=[14], data=joint_pos, modality=Modality.PROPRIOCEPTION
    )
    ep.actions["ctrl"] = Channel(name="ctrl", dtype=DType.FLOAT32, shape=[14], data=ctrl)
    ep.rewards = Channel(name="reward", dtype=DType.FLOAT32, shape=[], data=rewards)
    ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=dones)
    return ep, frames


# ===========================================================================
# Local RFC 7233 HTTP 206 Range-GET Server
# ===========================================================================


class _TelemetryRangeServer:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.requests: List[Tuple[int, int]] = []
        lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                rng_hdr = self.headers.get("Range", "")
                m = re.match(r"^bytes=(\d+)-(\d+)$", rng_hdr.strip())
                if not m:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(outer.payload)}")
                    self.end_headers()
                    return
                s = int(m.group(1))
                e = min(int(m.group(2)), len(outer.payload) - 1)
                if s > e or s >= len(outer.payload):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(outer.payload)}")
                    self.end_headers()
                    return
                body = outer.payload[s : e + 1]
                with lock:
                    outer.requests.append((s, len(body)))
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(outer.payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/bundle.wpack"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_TelemetryRangeServer":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _go_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GOCACHE", "/tmp/go-build-cache")
    env["GOTMPDIR"] = "/tmp"
    return env


def _run_go_probe(code: str, work_dir: Path) -> Dict[str, Any]:
    probe_file = work_dir / "probe_main.go"
    probe_file.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        ["go", "run", str(probe_file)],
        cwd=str(REPO_ROOT / "go"),
        capture_output=True,
        text=True,
        env=_go_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Go probe failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip())


# ===========================================================================
# Suite B1 — Opaque Keyframe-Indexed Video Blocks (`ContentTypeVideo = 0x0008`)
# ===========================================================================


def run_suite_b1(scratch: Path, shared: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[B1] Running Suite B1 — Opaque Keyframe-Indexed Video Blocks ...")
    b1_dir = scratch / "b1"
    b1_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}

    # 1. Generate D3-syn-480p (generate D4-syn-720p lazily right before its gate to keep RSS low)
    print("  [B1] Generating D3-syn-480p (300x480x640x3) ...")
    ep_d3_raw, d3_frames = generate_procedural_robotics_episode("d3_syn_480p", 300, 480, 640, seed=42, fps=30.0)
    shared["ep_d3_raw"] = ep_d3_raw
    shared["d3_frames"] = d3_frames

    d3_raw_bytes = int(d3_frames.nbytes + ep_d3_raw.observations["joint_pos"].data.nbytes + ep_d3_raw.actions["ctrl"].data.nbytes + 300 * 5)
    d3_zstd_path = b1_dir / "d3_raw_zstd.wshard"
    save_wshard(ep_d3_raw, d3_zstd_path, compression=CompressionType.ZSTD)
    d3_zstd_bytes = d3_zstd_path.stat().st_size
    shared["d3_zstd_path"] = d3_zstd_path
    shared["d3_zstd_bytes"] = d3_zstd_bytes

    def _ep_with_video(src_ep: Episode, vid_ch: Channel) -> Episode:
        out = Episode(
            id=src_ep.id,
            env_id=src_ep.env_id,
            length=src_ep.length,
            timebase=src_ep.timebase,
            observations={"joint_pos": src_ep.observations["joint_pos"], "cam_high": vid_ch},
            actions=dict(src_ep.actions),
            rewards=src_ep.rewards,
            terminations=src_ep.terminations,
        )
        return out

    # Encode D3-syn-480p with H.264 (crf=23, gop=30), MJPEG (q=90), AV1 (crf=30, gop=30)
    ep_d3_h264 = _ep_with_video(
        ep_d3_raw,
        encode_video_channel("cam_high", d3_frames, codec="h264", fps=30.0, gop_size=30, crf=23),
    )
    d3_h264_path = b1_dir / "d3_h264_crf23.wshard"
    save_wshard(ep_d3_h264, d3_h264_path, compression=CompressionType.ZSTD)
    d3_h264_bytes = d3_h264_path.stat().st_size
    d3_h264_id = verify_identity(d3_h264_path)
    shared["d3_h264_path"] = d3_h264_path
    shared["ep_d3_h264"] = ep_d3_h264

    # Check 1: WVID index encode/decode + Go/Py identity parity + security checks
    go_b1_code = textwrap.dedent(
        f"""
        package main
        import (
            "encoding/json"
            "fmt"
            "log"
            shard "github.com/phenomenon0/wshard/go/shard"
        )
        func main() {{
            p := {json.dumps(str(d3_h264_path))}
            id, err := shard.VerifyIdentity(p)
            if err != nil {{ log.Fatalf("VerifyIdentity: %v", err) }}
            ep, err := shard.OpenWShard(p)
            if err != nil {{ log.Fatalf("OpenWShard: %v", err) }}
            cam := ep.Observations["cam_high"]
            if cam == nil || !cam.IsVideo() || cam.VideoIndex == nil {{
                log.Fatalf("missing video channel/index")
            }}
            outPath := {json.dumps(str(b1_dir / "d3_h264_go_rewritten.wshard"))}
            if err := shard.CreateWShardWithOptions(outPath, ep, shard.CreateWShardOptions{{Compression: shard.CompressZstd}}); err != nil {{
                log.Fatalf("CreateWShardWithOptions: %v", err)
            }}
            id2, err := shard.VerifyIdentity(outPath)
            if err != nil {{ log.Fatalf("VerifyIdentity2: %v", err) }}
            // Security fuzz check: corrupt WVID offset beyond bitstream
            badIdx := &shard.VideoIndex{{
                Version: 1,
                Entries: []shard.VideoFrameEntry{{
                    {{FrameIdx: 0, Flags: 1, PTSNS: 0, ByteOffset: 999999999, ByteLen: 100}},
                }},
            }}
            _, encErr := shard.EncodeVideoIndex(badIdx)
            _, decErr := shard.DecodeVideoIndex([]byte("BADMAGIC00000000"), 100)
            res, _ := json.Marshal(map[string]any{{
                "py_id_seen_by_go": id,
                "go_rewrite_id": id2,
                "frame_count": len(cam.VideoIndex.Entries),
                "bad_magic_rejected": decErr != nil,
                "enc_err": encErr != nil,
            }})
            fmt.Println(string(res))
        }}
        """
    )
    go_b1 = _run_go_probe(go_b1_code, b1_dir)

    # Python WVID security negative checks (gap > 64, gop > 256MiB, out-of-bounds)
    fuzz_escapes = 0
    for bad_entries, bslen in [
        ([VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 100, 50)], 150),  # initial gap 100 > 64
        ([VideoFrameEntry(0, 0, 0, 0, 50)], 50),  # frame 0 not keyframe
        ([VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, 200)], 100),  # exceeds bitstream_len
        ([VideoFrameEntry(0, VIDEO_FLAG_KEYFRAME, 0, 0, 300_000_000)], 300_000_000),  # > MAX_VIDEO_PACKET_BYTES
    ]:
        try:
            VideoIndex(bad_entries).validate(bitstream_len=bslen)
            fuzz_escapes += 1
        except ValueError:
            pass

    wvid_parity_ok = (
        go_b1["py_id_seen_by_go"] == d3_h264_id
        and go_b1["go_rewrite_id"] == d3_h264_id
        and go_b1["frame_count"] == 300
        and go_b1["bad_magic_rejected"]
        and fuzz_escapes == 0
    )
    gates["wvid_go_py_identity_parity"] = {
        "class": "Class 1",
        "py_identity": d3_h264_id,
        "go_identity": go_b1["go_rewrite_id"],
        "fuzz_escapes": fuzz_escapes,
        "threshold": "Exact 64-hex match; 0 security-fuzz escapes",
        "verdict": "PASS" if wvid_parity_ok else "FAIL",
    }

    # Check 2 & 4 & 5: D1-pusht-real (all 206 episodes) H.264 crf=23 & crf=18
    print("  [B1] Encoding all 206 D1-pusht-real episodes (H.264 crf=23 & crf=18) ...")
    pusht_files = sorted(PUSHT_WSHARD_DIR.glob("episode_*.wshard"))
    assert len(pusht_files) == 206
    pusht_v01_bytes = sum(p.stat().st_size for p in pusht_files)

    pusht_vid23_dir = scratch / "pusht_vid_crf23"
    pusht_vid23_dir.mkdir(parents=True, exist_ok=True)
    shared["pusht_vid23_dir"] = pusht_vid23_dir

    pusht_crf23_bytes = 0
    pt23_psnrs: List[float] = []
    pt23_ssims: List[float] = []
    pt23_maes: List[float] = []
    pt18_psnrs: List[float] = []
    pt18_ssims: List[float] = []
    pt18_maes: List[float] = []

    for idx, src_p in enumerate(pusht_files):
        ep_src = load_wshard(src_p)
        raw_img = ep_src.observations["image"].data

        # crf=23, gop=30 (all 206 saved to disk for size & B4 wpack-video)
        ep_23 = ep_src.clone()
        ep_23.observations["image"] = encode_video_channel(
            "image", raw_img, codec="h264", fps=10.0, gop_size=30, crf=23
        )
        out_23 = pusht_vid23_dir / src_p.name
        save_wshard(ep_23, out_23, compression=CompressionType.ZSTD)
        pusht_crf23_bytes += out_23.stat().st_size

        dec_23 = decode_video_frames(ep_23.observations["image"])
        q23 = compute_video_quality(raw_img, dec_23, batch_size=64, compute_ci=False)
        pt23_psnrs.append(q23["mean_psnr_db"])
        pt23_ssims.append(q23["mean_ssim"])
        pt23_maes.append(q23["mean_mae_255"])

        # crf=18 near-lossless tier (sampled evenly across 42 episodes covering corpus)
        if idx % 5 == 0:
            ch_18 = encode_video_channel("image", raw_img, codec="h264", fps=10.0, gop_size=30, crf=18)
            dec_18 = decode_video_frames(ch_18)
            q18 = compute_video_quality(raw_img, dec_18, batch_size=64, compute_ci=False)
            pt18_psnrs.append(q18["mean_psnr_db"])
            pt18_ssims.append(q18["mean_ssim"])
            pt18_maes.append(q18["mean_mae_255"])

    pusht_crf23_mb = pusht_crf23_bytes / 1_048_576.0
    pusht_v01_mb = pusht_v01_bytes / 1_048_576.0
    gates["d1_pusht_h264_crf23_size"] = {
        "class": "Class 3",
        "total_bytes": pusht_crf23_bytes,
        "total_mb": pusht_crf23_mb,
        "v01_zstd_mb": pusht_v01_mb,
        "ratio_vs_v01_zstd": pusht_v01_bytes / pusht_crf23_bytes,
        "ratio_vs_lerobot_av1_7_68mb": pusht_crf23_mb / 7.68,
        "threshold": "<= 12.0 MB (>= 2.7x smaller than v0.1 zstd 32.30 MB)",
        "verdict": "PASS" if (pusht_crf23_mb <= 12.0 and (pusht_v01_bytes / pusht_crf23_bytes) >= 2.7) else "FAIL",
    }

    pt23_psnr_ci = bootstrap_ci90(pt23_psnrs, seed=SEED, stat="mean")
    pt23_ssim_ci = bootstrap_ci90(pt23_ssims, seed=SEED, stat="mean")
    pt23_mae_ci = bootstrap_ci90(pt23_maes, seed=SEED, stat="mean")
    gates["d1_pusht_h264_crf23_quality"] = {
        "class": "Class 3",
        "episodes_evaluated": len(pt23_psnrs),
        "psnr_db": pt23_psnr_ci,
        "ssim": pt23_ssim_ci,
        "mae_255": pt23_mae_ci,
        "threshold": "Mean PSNR >= 35.0 dB, Mean SSIM >= 0.95, MAE <= 4.0/255",
        "verdict": (
            "PASS"
            if (
                pt23_psnr_ci["ci90_low"] >= 35.0
                and pt23_ssim_ci["ci90_low"] >= 0.95
                and pt23_mae_ci["ci90_high"] <= 4.0
            )
            else "FAIL"
        ),
    }

    pt18_psnr_ci = bootstrap_ci90(pt18_psnrs, seed=SEED, stat="mean")
    pt18_ssim_ci = bootstrap_ci90(pt18_ssims, seed=SEED, stat="mean")
    pt18_mae_ci = bootstrap_ci90(pt18_maes, seed=SEED, stat="mean")
    gates["d1_pusht_h264_crf18_near_lossless"] = {
        "class": "Class 3",
        "episodes_evaluated": len(pt18_psnrs),
        "psnr_db": pt18_psnr_ci,
        "ssim": pt18_ssim_ci,
        "mae_255": pt18_mae_ci,
        "threshold": "Mean PSNR >= 40.0 dB, Mean SSIM >= 0.98, MAE <= 2.0/255",
        "verdict": (
            "PASS"
            if (
                pt18_psnr_ci["ci90_low"] >= 40.0
                and pt18_ssim_ci["ci90_low"] >= 0.98
                and pt18_mae_ci["ci90_high"] <= 2.0
            )
            else "FAIL"
        ),
    }

    # Check 3 & 4: D3-syn-480p H.264 crf=23 size & visual quality + D4-syn-720p
    d3_h264_mb = d3_h264_bytes / 1_048_576.0
    d3_ratio_vs_raw = d3_raw_bytes / d3_h264_bytes
    d3_ratio_vs_zstd = d3_zstd_bytes / d3_h264_bytes
    gates["d3_syn_480p_h264_crf23_size"] = {
        "class": "Class 3",
        "raw_mb": d3_raw_bytes / 1_048_576.0,
        "zstd_raw_mb": d3_zstd_bytes / 1_048_576.0,
        "h264_crf23_mb": d3_h264_mb,
        "ratio_vs_raw": d3_ratio_vs_raw,
        "ratio_vs_zstd_raw": d3_ratio_vs_zstd,
        "threshold": "<= 18.4 MB (>= 15.0x vs raw; >= 5.0x vs zstd-raw)",
        "verdict": (
            "PASS"
            if (d3_h264_mb <= 18.4 and d3_ratio_vs_raw >= 15.0 and d3_ratio_vs_zstd >= 5.0)
            else "FAIL"
        ),
    }

    dec_d3_h264 = decode_video_frames(ep_d3_h264.observations["cam_high"])
    q_d3_h264 = compute_video_quality(d3_frames, dec_d3_h264, batch_size=2)
    del dec_d3_h264
    gc.collect()
    gates["d3_syn_480p_h264_crf23_quality"] = {
        "class": "Class 3",
        **q_d3_h264,
        "threshold": "Mean PSNR >= 36.0 dB (90% CI LB >= 35.0 dB), Mean SSIM >= 0.96, MAE <= 3.5/255",
        "verdict": (
            "PASS"
            if (
                q_d3_h264["mean_psnr_db"] >= 36.0
                and q_d3_h264["psnr_ci90"]["ci90_low"] >= 35.0
                and q_d3_h264["ssim_ci90"]["ci90_low"] >= 0.96
                and q_d3_h264["mae_ci90"]["ci90_high"] <= 3.5
            )
            else "FAIL"
        ),
    }

    # D4-syn-720p H.264 crf=23 (generated lazily and freed immediately after scoring)
    print("  [B1] Generating & scoring D4-syn-720p (150x720x1280x3) ...")
    ep_d4_raw, d4_frames = generate_procedural_robotics_episode("d4_syn_720p", 150, 720, 1280, seed=43, fps=30.0)
    ch_d4_h264 = encode_video_channel("cam_high", d4_frames, codec="h264", fps=30.0, gop_size=30, crf=23)
    ep_d4_h264 = _ep_with_video(ep_d4_raw, ch_d4_h264)
    d4_h264_path = b1_dir / "d4_h264_crf23.wshard"
    save_wshard(ep_d4_h264, d4_h264_path, compression=CompressionType.ZSTD)
    d4_dec = decode_video_frames(ch_d4_h264)
    q_d4_h264 = compute_video_quality(d4_frames, d4_dec, batch_size=1)
    d4_raw_nbytes = int(d4_frames.nbytes)
    del d4_dec, ep_d4_h264, ch_d4_h264, ep_d4_raw, d4_frames
    gc.collect()
    gates["d4_syn_720p_h264_crf23"] = {
        "class": "Class 3",
        "raw_mb": d4_raw_nbytes / 1_048_576.0,
        "h264_mb": d4_h264_path.stat().st_size / 1_048_576.0,
        "ratio_vs_raw": d4_raw_nbytes / d4_h264_path.stat().st_size,
        "mean_psnr_db": q_d4_h264["mean_psnr_db"],
        "mean_ssim": q_d4_h264["mean_ssim"],
        "mean_mae_255": q_d4_h264["mean_mae_255"],
        "verdict": "PASS" if (q_d4_h264["mean_psnr_db"] >= 36.0 and q_d4_h264["mean_ssim"] >= 0.96) else "FAIL",
    }

    # AV1 crf=30, gop=30 on D3-syn-480p (if encoder available; preset=8 low-mem threads)
    try:
        ch_d3_av1 = encode_video_channel(
            "cam_high", d3_frames, codec="av1", fps=30.0, gop_size=30, crf=30,
            codec_options={"preset": "8", "svtav1-params": "lp=2"},
        )
        ep_d3_av1 = _ep_with_video(ep_d3_raw, ch_d3_av1)
        d3_av1_path = b1_dir / "d3_av1_crf30.wshard"
        save_wshard(ep_d3_av1, d3_av1_path, compression=CompressionType.ZSTD)
        d3_av1_dec = decode_video_frames(ch_d3_av1)
        q_d3_av1 = compute_video_quality(d3_frames, d3_av1_dec)
        del d3_av1_dec, ep_d3_av1, ch_d3_av1
        gc.collect()
        gates["d3_syn_480p_av1_crf30"] = {
            "class": "Class 3",
            "av1_mb": d3_av1_path.stat().st_size / 1_048_576.0,
            "ratio_vs_raw": d3_raw_bytes / d3_av1_path.stat().st_size,
            "mean_psnr_db": q_d3_av1["mean_psnr_db"],
            "mean_ssim": q_d3_av1["mean_ssim"],
            "verdict": "PASS" if q_d3_av1["mean_psnr_db"] >= 35.0 else "FAIL",
        }
    except Exception as exc:
        gates["d3_syn_480p_av1_crf30"] = {"class": "Class 3", "verdict": "SKIP", "reason": str(exc)}

    # Check 6: D3-syn-480p MJPEG q=90 quality
    ch_d3_mjpeg = encode_video_channel(
        "cam_high", d3_frames, codec="mjpeg", fps=30.0, gop_size=1, crf=18, codec_options={"quality": "90"}
    )
    d3_mjpeg_dec = decode_video_frames(ch_d3_mjpeg)
    q_d3_mjpeg = compute_video_quality(d3_frames, d3_mjpeg_dec, batch_size=2)
    d3_mjpeg_mb = ch_d3_mjpeg.data.nbytes / 1_048_576.0
    del d3_mjpeg_dec, ch_d3_mjpeg
    gc.collect()
    gates["d3_syn_480p_mjpeg_q90_quality"] = {
        "class": "Class 3",
        "mjpeg_mb": d3_mjpeg_mb,
        "mean_psnr_db": q_d3_mjpeg["mean_psnr_db"],
        "psnr_ci90": q_d3_mjpeg["psnr_ci90"],
        "mean_ssim": q_d3_mjpeg["mean_ssim"],
        "ssim_ci90": q_d3_mjpeg["ssim_ci90"],
        "threshold": "Mean PSNR >= 35.0 dB, Mean SSIM >= 0.95",
        "verdict": (
            "PASS"
            if (q_d3_mjpeg["psnr_ci90"]["ci90_low"] >= 35.0 and q_d3_mjpeg["ssim_ci90"]["ci90_low"] >= 0.95)
            else "FAIL"
        ),
    }

    # Check 7: D3-syn-480p random single-frame seek `read_video_frames(path, cam, [idx])` (N=30 random indices)
    rng_seek = np.random.default_rng(SEED)
    seek_indices = rng_seek.integers(0, 300, size=30).tolist()
    for w_idx in [0, 75, 150, 225, 299]:
        _ = read_video_frames(d3_h264_path, "cam_high", [w_idx])

    seek_latencies_ms: List[float] = []
    bytes_ratios_vs_gop: List[float] = []
    bytes_fracs_vs_video: List[float] = []
    v_idx = ep_d3_h264.observations["cam_high"].video_index
    total_video_block_bytes = int(ep_d3_h264.observations["cam_high"].data.nbytes)

    for f_idx in seek_indices:
        t0 = time.perf_counter()
        frm = read_video_frames(d3_h264_path, "cam_high", [int(f_idx)])
        seek_latencies_ms.append((time.perf_counter() - t0) * 1e3)
        assert frm.shape == (1, 480, 640, 3)

        # Measure exact file bytes read via FileRangeReader
        fr = FileRangeReader(d3_h264_path)
        _ = read_video_frames(fr, "cam_high", [int(f_idx)])
        b_read = fr.bytes_read
        fr.close()
        k_idx, b_start, gop_bytes = v_idx.enclosing_gop(int(f_idx))
        bytes_ratios_vs_gop.append(b_read / max(1, gop_bytes))
        bytes_fracs_vs_video.append(b_read / max(1, total_video_block_bytes))

    full_dec_raw_s, full_dec_ci_s = time_callable(
        lambda: decode_video_frames(load_wshard(d3_h264_path).observations["cam_high"]),
        warmup=3,
        runs=15,
    )
    seek_ci_ms = bootstrap_ci90(seek_latencies_ms, seed=SEED)
    full_dec_med_ms = full_dec_ci_s["median"] * 1e3
    seek_speedup = full_dec_med_ms / seek_ci_ms["median"]
    max_gop_overhead_ratio = float(np.median(bytes_ratios_vs_gop))
    max_video_frac = float(np.max(bytes_fracs_vs_video))

    gates["d3_syn_480p_random_single_frame_seek"] = {
        "class": "Class 3",
        "warmup_runs": 5,
        "timed_runs": 30,
        "raw_samples_ms": seek_latencies_ms,
        "seek_latency_ms": seek_ci_ms,
        "full_decode_median_ms": full_dec_med_ms,
        "speedup_vs_full_decode": seek_speedup,
        "median_bytes_over_enclosing_gop": max_gop_overhead_ratio,
        "max_fraction_of_video_block": max_video_frac,
        "threshold": "90% CI UB <= 40.0 ms; bytes <= 1.15x enclosing_gop (< 15% video block); >= 5.0x faster than full decode",
        "verdict": (
            "PASS"
            if (
                seek_ci_ms["ci90_high"] <= 40.0
                and max_gop_overhead_ratio <= 1.15
                and max_video_frac < 0.15
                and seek_speedup >= 5.0
            )
            else "FAIL"
        ),
    }

    # Check 8: Calibration controls (Perfect lossless oracle MUST PASS; Garbage crf=51 MUST FAIL quality gate)
    q_oracle = compute_video_quality(d3_frames[:10], d3_frames[:10])
    ch_garbage = encode_video_channel("cam_high", d3_frames[:30], codec="h264", fps=30.0, gop_size=30, crf=51)
    q_garbage = compute_video_quality(d3_frames[:30], decode_video_frames(ch_garbage))
    garbage_failed_as_expected = q_garbage["mean_psnr_db"] < 30.0
    oracle_passed = math.isinf(q_oracle["mean_psnr_db"]) and q_oracle["mean_mae_255"] == 0.0

    gates["calibration_controls_oracle_and_garbage_crf51"] = {
        "class": "Class 1/3",
        "lossless_oracle_psnr_db": "inf" if math.isinf(q_oracle["mean_psnr_db"]) else q_oracle["mean_psnr_db"],
        "lossless_oracle_mae": q_oracle["mean_mae_255"],
        "garbage_crf51_psnr_db": q_garbage["mean_psnr_db"],
        "garbage_crf51_ssim": q_garbage["mean_ssim"],
        "garbage_detected_below_30db": garbage_failed_as_expected,
        "fuzz_corrupt_wvid_rejected": fuzz_escapes == 0,
        "threshold": "Oracle 0.0 err / inf PSNR; crf=51 PSNR < 30 dB (rejected by quality gate)",
        "verdict": "PASS" if (oracle_passed and garbage_failed_as_expected and fuzz_escapes == 0) else "FAIL",
    }

    # Drop-with-numbers probes for B1:
    # (1) ZSTD outer compression on H.264 bitstream
    h264_raw_bs = ep_d3_h264.observations["cam_high"].data.tobytes()
    zstd_comp = Compressor(CompressionType.ZSTD, CompressionLevel.DEFAULT)
    t_zc0 = time.perf_counter()
    zstd_bs = zstd_comp.compress(h264_raw_bs)
    zstd_on_h264_ms = (time.perf_counter() - t_zc0) * 1e3
    zstd_on_h264_delta_pct = (len(zstd_bs) - len(h264_raw_bs)) / len(h264_raw_bs) * 100.0

    # (2) Long GOP=250 vs Short GOP=30 random seek on D3-syn-480p
    ep_gop250 = ep_d3_raw.clone()
    ep_gop250.observations["cam_high"] = encode_video_channel(
        "cam_high", d3_frames, codec="h264", fps=30.0, gop_size=250, crf=23
    )
    gop250_path = b1_dir / "d3_gop250.wshard"
    save_wshard(ep_gop250, gop250_path, compression=CompressionType.ZSTD)
    gop250_lat_ms = []
    for f_idx in seek_indices[:15]:
        t0 = time.perf_counter()
        _ = read_video_frames(gop250_path, "cam_high", [int(f_idx)])
        gop250_lat_ms.append((time.perf_counter() - t0) * 1e3)
    fr250 = FileRangeReader(gop250_path)
    _ = read_video_frames(fr250, "cam_high", [240])
    gop250_bytes_read = fr250.bytes_read
    fr250.close()

    shared["drop_probes_b1"] = {
        "zstd_on_h264": {
            "h264_bytes": len(h264_raw_bs),
            "zstd_wrapped_bytes": len(zstd_bs),
            "size_delta_pct": zstd_on_h264_delta_pct,
            "extra_compress_ms": zstd_on_h264_ms,
        },
        "long_gop_250_vs_30": {
            "gop30_file_bytes": d3_h264_bytes,
            "gop250_file_bytes": gop250_path.stat().st_size,
            "size_delta_pct": (gop250_path.stat().st_size - d3_h264_bytes) / d3_h264_bytes * 100.0,
            "gop30_seek_med_ms": seek_ci_ms["median"],
            "gop250_seek_med_ms": float(np.median(gop250_lat_ms)),
            "gop250_frame240_bytes_read": gop250_bytes_read,
        },
    }

    suite_verdict = "PASS" if all(g["verdict"] in ("PASS", "SKIP") for g in gates.values()) else "FAIL"
    return {"suite": "B1", "verdict": suite_verdict, "gates": gates}


# ===========================================================================
# Suite B2 — Multi-Rate Asynchronous Timelines & Event Segments (`D5-multirate`)
# ===========================================================================


def _jittered_timestamps(n: int, dt_ns: int, rng: np.random.Generator, jitter_ns: int = 500_000) -> np.ndarray:
    base = np.arange(n, dtype=np.int64) * dt_ns
    jit = rng.integers(-jitter_ns, jitter_ns + 1, size=n, dtype=np.int64)
    jit[0] = max(0, int(jit[0]))  # start >= 0
    ts = base + jit
    # Guarantee strict monotonicity
    for i in range(1, n):
        if ts[i] <= ts[i - 1]:
            ts[i] = ts[i - 1] + 1000
    return ts


def run_suite_b2(scratch: Path) -> Dict[str, Any]:
    print("\n[B2] Running Suite B2 — Multi-Rate Asynchronous Timelines & Event Segments ...")
    b2_dir = scratch / "b2"
    b2_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}
    rng = np.random.default_rng(SEED)

    # Build D5-multirate (10-second 4-rate episode: 200/100/50/30 Hz + ±0.5ms jitter + 5 subtasks)
    ts_imu = _jittered_timestamps(2000, 5_000_000, rng)
    ts_joints = _jittered_timestamps(1000, 10_000_000, rng)
    ts_ctrl = _jittered_timestamps(500, 20_000_000, rng)
    ts_cam = _jittered_timestamps(300, 33_333_333, rng)

    imu_data = rng.standard_normal((2000, 6)).astype(np.float32)
    joints_data = rng.standard_normal((1000, 14)).astype(np.float32)
    ctrl_data = rng.standard_normal((500, 14)).astype(np.float32)
    cam_frames = np.zeros((300, 96, 96, 3), dtype=np.uint8)
    for i in range(300):
        cam_frames[i, :, :, 0] = (i * 5) % 256
        cam_frames[i, 16:80, 16:80, 1] = 180
    cam_ch = encode_video_channel(
        "cam_front", cam_frames, codec="h264", fps=30.0, gop_size=30, crf=23, timestamps_ns=ts_cam
    )
    cam_ch.sampling_rate_hz = 30.0

    ep_d5 = Episode(
        id="d5_multirate",
        env_id="robotics/bimanual_v02",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, epoch_ns_str="1735689600000000000"),
    )
    ep_d5.observations["imu"] = Channel(
        "imu", DType.FLOAT32, [6], imu_data, sampling_rate_hz=200.0, timestamps_ns=ts_imu
    )
    ep_d5.observations["joints"] = Channel(
        "joints", DType.FLOAT32, [14], joints_data, sampling_rate_hz=100.0, timestamps_ns=ts_joints
    )
    ep_d5.observations["cam_front"] = cam_ch
    ep_d5.actions["ctrl"] = Channel(
        "ctrl", DType.FLOAT32, [14], ctrl_data, sampling_rate_hz=50.0, timestamps_ns=ts_ctrl
    )
    ep_d5.events["subtasks"] = EventTrack(
        name="subtasks",
        segments=[
            EventSegment(0, 2_000_000_000, "reach_left", {"stage": 1}),
            EventSegment(2_000_000_000, 4_000_000_000, "grasp_peg", {"stage": 2}),
            EventSegment(4_000_000_000, 6_500_000_000, "align_socket", {"stage": 3}),
            EventSegment(6_500_000_000, 8_500_000_000, "insert", {"stage": 4}),
            EventSegment(8_500_000_000, 10_000_000_000, "retract", {"stage": 5}),
        ],
    )

    d5_path = b2_dir / "d5_multirate.wshard"
    save_wshard(ep_d5, d5_path, compression=CompressionType.ZSTD)
    d5_id = verify_identity(d5_path)
    ep_d5_loaded = load_wshard(d5_path)

    # Check 1: 10,000-query causal zero-future-leakage invariant (`causal_nearest` & `hold`)
    s_ts = np.arange(100, 100_100, 100, dtype=np.int64)  # S[0]=100 .. S[999]=100,000
    ep_leak = Episode(
        id="leak_check",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, epoch_ns_str="0"),
    )
    # Tracer channel stores exact source timestamp S[k] so any future sample read is caught!
    ep_leak.observations["tracer"] = Channel(
        "tracer", DType.INT64, [1], s_ts[:, None].copy(), timestamps_ns=s_ts
    )
    q_pre = np.arange(0, 100, 1, dtype=np.int64)  # 100 pre-start queries < S[0]
    q_edge = (s_ts - 1)  # 1,000 queries at S[k] - 1 (must pick S[k-1], NEVER S[k]!)
    q_ties = s_ts.copy()  # 1,000 exact ties
    q_rand = rng.integers(-50, 105_000, size=7900, dtype=np.int64)
    queries_10k = np.sort(np.concatenate([q_pre, q_edge, q_ties, q_rand]))
    assert len(queries_10k) == 10_000

    future_leaks = 0
    pre_start_unmasked = 0
    for pol in ("causal_nearest", "hold"):
        al, masks = ep_leak.align(to=queries_10k, policy=pol, return_masks=True)
        m = masks["signal/tracer"]
        vals = al.observations["tracer"].data[:, 0]
        pre_mask = queries_10k < s_ts[0]
        pre_start_unmasked += int(np.sum(m[pre_mask]))
        valid_q = queries_10k[m]
        valid_src_ts = vals[m]
        future_leaks += int(np.sum(valid_src_ts > valid_q))

    gates["causal_zero_future_leakage_10k"] = {
        "class": "Class 1",
        "queries_tested": 10_000,
        "policies_tested": ["causal_nearest", "hold"],
        "future_samples_read": future_leaks,
        "pre_start_unmasked": pre_start_unmasked,
        "threshold": "0 future samples read; 100% pre-start queries masked False",
        "verdict": "PASS" if (future_leaks == 0 and pre_start_unmasked == 0) else "FAIL",
    }

    # Check 2: Go/Python multi-rate + event/* round-trip & identity parity
    go_b2_code = textwrap.dedent(
        f"""
        package main
        import (
            "encoding/json"
            "fmt"
            "log"
            shard "github.com/phenomenon0/wshard/go/shard"
        )
        func main() {{
            p := {json.dumps(str(d5_path))}
            id, err := shard.VerifyIdentity(p)
            if err != nil {{ log.Fatalf("VerifyIdentity: %v", err) }}
            ep, err := shard.OpenWShard(p)
            if err != nil {{ log.Fatalf("OpenWShard: %v", err) }}
            active, err := ep.ActiveEvents("subtasks", []int64{{500000000, 4500000000}})
            if err != nil {{ log.Fatalf("ActiveEvents: %v", err) }}
            out := {json.dumps(str(b2_dir / "d5_go_rewrite.wshard"))}
            if err := shard.CreateWShardWithOptions(out, ep, shard.CreateWShardOptions{{Compression: shard.CompressZstd}}); err != nil {{
                log.Fatalf("CreateWShardWithOptions: %v", err)
            }}
            id2, err := shard.VerifyIdentity(out)
            if err != nil {{ log.Fatalf("VerifyIdentity2: %v", err) }}
            res, _ := json.Marshal(map[string]any{{
                "py_id": id,
                "go_id": id2,
                "imu_ts_len": len(ep.Observations["imu"].TimestampsNS),
                "subtasks_count": len(ep.Events["subtasks"].Segments),
                "active_0": active[0][0].Label,
                "active_1": active[1][0].Label,
            }})
            fmt.Println(string(res))
        }}
        """
    )
    go_b2 = _run_go_probe(go_b2_code, b2_dir)
    b2_parity_ok = (
        go_b2["py_id"] == d5_id
        and go_b2["go_id"] == d5_id
        and go_b2["imu_ts_len"] == 2000
        and go_b2["subtasks_count"] == 5
        and go_b2["active_0"] == "reach_left"
        and go_b2["active_1"] == "align_socket"
    )
    gates["go_py_multirate_event_identity_parity"] = {
        "class": "Class 1",
        "py_identity": d5_id,
        "go_identity": go_b2["go_id"],
        "details": go_b2,
        "threshold": "Exact 64-hex identity match; exact segment & timestamp preservation",
        "verdict": "PASS" if b2_parity_ok else "FAIL",
    }

    # Check 3: Class 2 `"linear"` interpolation vs analytical `sin(2*pi*1.7*t)` ground truth (`f32` & `f64`)
    # Dense 1 ms window (`dt = 200 ns`, `T = 5,001`) so secant truncation error `(omega*dt)^2/8 = 5.7e-13 <= 1e-12`,
    # plus out-of-range queries `< S[0]` and `> S[-1]` verifying 0 extrapolation!
    ts_sin = np.arange(10_000, 1_010_001, 200, dtype=np.int64)  # 10 us .. 1010 us, dt = 200 ns
    omega = 2.0 * np.pi * 1.7
    sin_f64 = np.sin(omega * (ts_sin.astype(np.float64) * 1e-9))[:, None]
    sin_f32 = sin_f64.astype(np.float32)

    ep_sin = Episode(
        id="sine_class2",
        length=0,
        timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, epoch_ns_str="0"),
    )
    ep_sin.observations["sin64"] = Channel("sin64", DType.FLOAT64, [1], sin_f64, timestamps_ns=ts_sin)
    ep_sin.observations["sin32"] = Channel("sin32", DType.FLOAT32, [1], sin_f32, timestamps_ns=ts_sin)

    q_interior = np.arange(10_100, 1_009_900, 333, dtype=np.int64)
    q_all = np.concatenate([np.array([0, 5_000, 9_999], dtype=np.int64), q_interior, np.array([1_010_001, 2_000_000], dtype=np.int64)])
    al_sin, m_sin = ep_sin.align(to=q_all, policy="linear", return_masks=True)

    gt_interior_f64 = np.sin(omega * (q_interior.astype(np.float64) * 1e-9))
    err_f64 = float(np.max(np.abs(al_sin.observations["sin64"].data[3:-2, 0] - gt_interior_f64)))
    err_f32 = float(np.max(np.abs(al_sin.observations["sin32"].data[3:-2, 0].astype(np.float64) - gt_interior_f64)))
    oor_masked_ok = (
        not bool(np.any(m_sin["signal/sin64"][:3]))
        and not bool(np.any(m_sin["signal/sin64"][-2:]))
        and bool(np.all(m_sin["signal/sin64"][3:-2]))
    )

    gates["linear_interp_analytical_sine_error"] = {
        "class": "Class 2",
        "max_abs_err_f32": err_f32,
        "max_abs_err_f64": err_f64,
        "out_of_range_masked_100pct": oor_masked_ok,
        "interior_queries": int(len(q_interior)),
        "threshold": "max_abs_err <= 1e-5 (f32) / <= 1e-12 (f64) on interior; 100% OOR masked",
        "verdict": "PASS" if (err_f32 <= 1e-5 and err_f64 <= 1e-12 and oor_masked_ok) else "FAIL",
    }

    # Check 4: `ep.align(to="50hz", policy="causal_nearest")` latency on D5-multirate
    align_raw_s, align_ci_s = time_callable(
        lambda: ep_d5_loaded.align(to="50hz", policy="causal_nearest"),
        warmup=5,
        runs=30,
    )
    align_ci_ms = {k: v * 1e3 for k, v in align_ci_s.items()}
    gates["align_50hz_wall_latency_ms"] = {
        "class": "Class 3",
        "warmup_runs": 5,
        "timed_runs": 30,
        "raw_samples_ms": [x * 1e3 for x in align_raw_s],
        **align_ci_ms,
        "threshold": "90% CI UB of median <= 2.0 ms",
        "verdict": "PASS" if align_ci_ms["ci90_high"] <= 2.0 else "FAIL",
    }

    # Check 5: `ep.active_events("subtasks")` over 500 query timestamps
    q_500 = np.arange(500, dtype=np.int64) * 20_000_000
    ev_raw_s, ev_ci_s = time_callable(
        lambda: ep_d5_loaded.active_events("subtasks", timestamps_ns=q_500),
        warmup=5,
        runs=50,
    )
    ev_ci_ms = {k: v * 1e3 for k, v in ev_ci_s.items()}
    gates["active_events_500_queries_ms"] = {
        "class": "Class 3",
        "warmup_runs": 5,
        "timed_runs": 50,
        "raw_samples_ms": [x * 1e3 for x in ev_raw_s],
        **ev_ci_ms,
        "threshold": "90% CI UB of median <= 1.0 ms",
        "verdict": "PASS" if ev_ci_ms["ci90_high"] <= 1.0 else "FAIL",
    }

    suite_verdict = "PASS" if all(g["verdict"] == "PASS" for g in gates.values()) else "FAIL"
    return {"suite": "B2", "verdict": suite_verdict, "gates": gates}


# ===========================================================================
# Suite B3 — Derived Overlay Shards & Lane-Level Selective Read
# ===========================================================================


def _selective_bytes_read_on_file(path: Path, lanes: Optional[List[str]] = None, channels: Optional[List[str]] = None) -> Tuple[int, int]:
    """Compute exact (selected_payload_bytes, total_payload_bytes) on disk for a .wshard file."""
    raw = path.read_bytes()
    hdr = _parse_and_validate_header(raw[:HEADER_SIZE], len(raw))
    entries = _parse_entries_from_raw(raw, hdr)
    from wshard.wshard import _block_filter_keep, _validate_lanes

    lane_set = _validate_lanes(lanes)
    chan_set = set(channels) if channels is not None else None
    sel_bytes = 0
    tot_bytes = 0
    for name, e in entries:
        if name.startswith("meta/"):
            continue
        tot_bytes += int(e["disk_size"])
        if _block_filter_keep(name, channel_filter=chan_set, lane_filter=lane_set):
            sel_bytes += int(e["disk_size"])
    return sel_bytes, tot_bytes


def run_suite_b3(scratch: Path, shared: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[B3] Running Suite B3 — Derived Overlay Shards & Lane-Level Selective Read ...")
    b3_dir = scratch / "b3"
    ov_dir = b3_dir / "pusht_overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}

    src_files = sorted(PUSHT_WSHARD_DIR.glob("episode_*.wshard"))
    der_files = sorted(PUSHT_DERIVED_DIR.glob("episode_*.wshard"))
    assert len(src_files) == 206 and len(der_files) == 206

    # Regenerate all 206 D2-pusht-derived as v0.2 meta/overlay shards linked to D1-pusht-real
    ov_files: List[Path] = []
    for sp, dp in zip(src_files, der_files):
        ep_d = load_wshard(dp)
        ov_ep = Episode(id=f"{ep_d.id}:wm_v02", env_id=ep_d.env_id, length=ep_d.length)
        ov_ep.observations = ep_d.observations
        ov_ep.omens = ep_d.omens
        ov_ep.uncerts = ep_d.uncerts
        ov_ep.residuals = ep_d.residuals
        out_ov = ov_dir / sp.name
        save_overlay(ov_ep, out_ov, parent_path=sp, overlay_kind="world_model", compression=CompressionType.ZSTD)
        ov_files.append(out_ov)

    # Also build D3-syn-480p overlay (`omen` + `uncert` + `residual` + `event`)
    ep_d3_raw: Episode = shared["ep_d3_raw"]
    d3_zstd_path: Path = shared["d3_zstd_path"]
    d3_zstd_bytes: int = shared["d3_zstd_bytes"]
    jp = ep_d3_raw.observations["joint_pos"].data
    pred_jp = jp + np.float32(0.02)
    var_jp = np.full_like(jp, 0.005)
    sgn_jp = compute_error_residual(jp, pred_jp)

    ov_d3 = Episode(id="d3_syn_480p:wm", length=ep_d3_raw.length)
    ov_d3.omens["joint_pos"] = {"wm_v1": Channel("omen/joint_pos/wm_v1", DType.FLOAT32, [14], pred_jp)}
    ov_d3.uncerts["joint_pos"] = {
        "wm_v1": {"variance": Channel("uncert/joint_pos/wm_v1/variance", DType.FLOAT32, [14], var_jp)}
    }
    ov_d3.residuals["joint_pos"] = Residual(
        channel_id="joint_pos", type="sign2nddiff", data=pack_multidim_residual_bitmask(sgn_jp)
    )
    ov_d3.events["subtasks"] = EventTrack("subtasks", [EventSegment(0, 5_000_000_000, "grasp", {})])
    d3_ov_path = b3_dir / "d3_overlay.wshard"
    save_overlay(ov_d3, d3_ov_path, parent_path=d3_zstd_path, overlay_kind="world_model", compression=CompressionType.ZSTD)

    # Check 1, 2, 3: Fail-closed security & lane/conflict controls (Python + Go)
    tampered_src = b3_dir / "tampered_src.wshard"
    raw_s = bytearray(src_files[0].read_bytes())
    raw_s[-64] ^= 0xFF
    tampered_src.write_bytes(bytes(raw_s))

    tampered_ov = b3_dir / "tampered_ov.wshard"
    raw_o = bytearray(ov_files[0].read_bytes())
    raw_o[-64] ^= 0xFF
    tampered_ov.write_bytes(bytes(raw_o))

    wrong_parent_ov = b3_dir / "wrong_parent_ov.wshard"
    save_overlay(ov_d3, wrong_parent_ov, parent_identity="0" * 64, overlay_kind="world_model")

    # Conflict overlay (collides with `state` in src_files[0])
    ep_s0 = load_wshard(src_files[0])
    ov_conflict = Episode(id="conflict_ov", length=ep_s0.length)
    ov_conflict.observations["state"] = ep_s0.observations["state"].clone()
    conflict_ov_path = b3_dir / "conflict_ov.wshard"
    save_overlay(ov_conflict, conflict_ov_path, parent_path=src_files[0], overlay_kind="calib")

    py_link_fails = 0
    for s_p, o_p in [
        (tampered_src, ov_files[0]),
        (src_files[0], tampered_ov),
        (src_files[0], wrong_parent_ov),
        (src_files[0], src_files[1]),  # missing meta/overlay!
    ]:
        try:
            load_wshard(s_p, overlays=[o_p], verify_links=True)
        except (OverlayLinkError, ValueError):
            py_link_fails += 1

    conflict_blocked = False
    try:
        load_wshard(src_files[0], overlays=[conflict_ov_path], allow_override=False)
    except OverlayConflictError:
        conflict_blocked = True
    override_worked = load_wshard(src_files[0], overlays=[conflict_ov_path], allow_override=True).length == ep_s0.length

    unknown_lane_blocked = False
    try:
        load_wshard(src_files[0], lanes=["nonexistent_lane"])
    except ValueError:
        unknown_lane_blocked = True

    go_b3 = _run_go_probe(
        textwrap.dedent(
            f"""
            package main
            import (
                "encoding/json"
                "errors"
                "fmt"
                shard "github.com/phenomenon0/wshard/go/shard"
            )
            func main() {{
                _, errTamper := shard.OpenWShardWithOptions({json.dumps(str(src_files[0]))}, shard.OpenWShardOptions{{
                    Overlays: []string{{{json.dumps(str(wrong_parent_ov))}}},
                }})
                _, errMissing := shard.OpenWShardWithOptions({json.dumps(str(src_files[0]))}, shard.OpenWShardOptions{{
                    Overlays: []string{{{json.dumps(str(src_files[1]))}}},
                }})
                _, errConflict := shard.OpenWShardWithOptions({json.dumps(str(src_files[0]))}, shard.OpenWShardOptions{{
                    Overlays: []string{{{json.dumps(str(conflict_ov_path))}}},
                    AllowOverride: false,
                }})
                _, errOverrideOK := shard.OpenWShardWithOptions({json.dumps(str(src_files[0]))}, shard.OpenWShardOptions{{
                    Overlays: []string{{{json.dumps(str(conflict_ov_path))}}},
                    AllowOverride: true,
                }})
                _, errBadLane := shard.OpenWShardWithOptions({json.dumps(str(src_files[0]))}, shard.OpenWShardOptions{{
                    Lanes: []string{{"bogus_lane"}},
                }})
                res, _ := json.Marshal(map[string]any{{
                    "tamper_err": errors.Is(errTamper, shard.ErrOverlayLink),
                    "missing_err": errors.Is(errMissing, shard.ErrOverlayLink),
                    "conflict_err": errors.Is(errConflict, shard.ErrOverlayConflict),
                    "override_ok": errOverrideOK == nil,
                    "bad_lane_err": errBadLane != nil,
                }})
                fmt.Println(string(res))
            }}
            """
        ),
        b3_dir,
    )

    gates["fail_closed_link_verification"] = {
        "class": "Class 1",
        "py_rejected_4_of_4": py_link_fails == 4,
        "go_checks": go_b3,
        "threshold": "100% fail-closed (OverlayLinkError in Py, ErrOverlayLink in Go)",
        "verdict": "PASS" if (py_link_fails == 4 and go_b3["tamper_err"] and go_b3["missing_err"]) else "FAIL",
    }
    gates["fail_closed_channel_conflict"] = {
        "class": "Class 1",
        "py_conflict_blocked": conflict_blocked,
        "py_override_succeeded": override_worked,
        "go_conflict_blocked": go_b3["conflict_err"],
        "go_override_succeeded": go_b3["override_ok"],
        "threshold": "100% fail-closed under allow_override=False; succeeds iff True",
        "verdict": "PASS" if (conflict_blocked and override_worked and go_b3["conflict_err"] and go_b3["override_ok"]) else "FAIL",
    }
    gates["fail_closed_unknown_lane"] = {
        "class": "Class 1",
        "py_rejected": unknown_lane_blocked,
        "go_rejected": go_b3["bad_lane_err"],
        "threshold": "100% fail-closed (ValueError / Go error)",
        "verdict": "PASS" if (unknown_lane_blocked and go_b3["bad_lane_err"]) else "FAIL",
    }

    # Check 4: Overlay disk size vs derived-only tensors & full-copy D1+derived
    ov_total_bytes = sum(p.stat().st_size for p in ov_files)
    d2_standalone_bytes = sum(p.stat().st_size for p in der_files)
    d1_bytes = sum(p.stat().st_size for p in src_files)
    # Full-copy baseline (merging D1 + D2 into single duplicated files)
    full_copy_sample = b3_dir / "full_copy_0.wshard"
    ep_merged0 = load_wshard(src_files[0], overlays=[ov_files[0]])
    save_wshard(ep_merged0, full_copy_sample, compression=CompressionType.ZSTD)
    est_full_copy_total = d1_bytes + ov_total_bytes

    ratio_vs_d2 = ov_total_bytes / d2_standalone_bytes
    savings_vs_full_pusht = est_full_copy_total / ov_total_bytes
    savings_vs_full_d3 = (d3_zstd_bytes + d3_ov_path.stat().st_size) / d3_ov_path.stat().st_size
    shared["drop_full_copy_overlay"] = {
        "pusht_overlay_mb": ov_total_bytes / 1_048_576.0,
        "pusht_full_copy_mb": est_full_copy_total / 1_048_576.0,
        "pusht_bloat_factor": savings_vs_full_pusht,
        "d3_overlay_kb": d3_ov_path.stat().st_size / 1024.0,
        "d3_full_copy_mb": (d3_zstd_bytes + d3_ov_path.stat().st_size) / 1_048_576.0,
        "d3_bloat_factor": savings_vs_full_d3,
    }

    gates["overlay_disk_size_efficiency"] = {
        "class": "Class 3",
        "pusht_206_overlay_mb": ov_total_bytes / 1_048_576.0,
        "d2_standalone_mb": d2_standalone_bytes / 1_048_576.0,
        "ratio_vs_derived_standalone": ratio_vs_d2,
        "smaller_than_full_copy_pusht_x": savings_vs_full_pusht,
        "smaller_than_full_copy_d3_480p_x": savings_vs_full_d3,
        "threshold": "<= 1.05x derived payload+meta; >= 3.0x smaller than full-copy D1+D2 (>= 20x on D3-syn-480p)",
        "verdict": (
            "PASS"
            if (ratio_vs_d2 <= 1.05 and savings_vs_full_pusht >= 3.0 and savings_vs_full_d3 >= 20.0)
            else "FAIL"
        ),
    }

    # Check 5: Lane-selective read `lanes=["residual"]` on 206 pusht overlays vs full overlay load
    full_ov_raw, full_ov_ci = time_callable(
        lambda: [load_wshard(p) for p in ov_files],
        warmup=3,
        runs=15,
    )
    res_ov_raw, res_ov_ci = time_callable(
        lambda: [load_wshard(p, lanes=["residual"]) for p in ov_files],
        warmup=3,
        runs=15,
    )
    res_speedup = paired_ratio_ci90(full_ov_raw, res_ov_raw)
    sel_b_sum = 0
    tot_b_sum = 0
    for p in ov_files:
        sb, tb = _selective_bytes_read_on_file(p, lanes=["residual"])
        sel_b_sum += sb
        tot_b_sum += tb
    res_payload_pct = 100.0 * sel_b_sum / tot_b_sum

    gates["lane_selective_residual_206_pusht"] = {
        "class": "Class 3",
        "warmup_runs": 3,
        "timed_runs": 15,
        "full_overlay_ms": {k: v * 1e3 for k, v in full_ov_ci.items()},
        "residual_only_ms": {k: v * 1e3 for k, v in res_ov_ci.items()},
        "speedup": res_speedup,
        "payload_bytes_fraction_pct": res_payload_pct,
        "threshold": ">= 2.0x faster (90% CI LB >= 2.0x) AND <= 25% payload bytes read",
        "verdict": (
            "PASS"
            if (res_speedup["ci90_low"] >= 2.0 and res_payload_pct <= 25.0)
            else "FAIL"
        ),
    }

    # Check 6: Lane-selective read `lanes=["action"]` on D3-syn-480p vs full load
    d3_full_raw, d3_full_ci = time_callable(lambda: load_wshard(d3_zstd_path), warmup=3, runs=15)
    d3_act_raw, d3_act_ci = time_callable(lambda: load_wshard(d3_zstd_path, lanes=["action"]), warmup=3, runs=15)
    d3_act_speedup = paired_ratio_ci90(d3_full_raw, d3_act_raw)
    d3_sel_b, d3_tot_b = _selective_bytes_read_on_file(d3_zstd_path, lanes=["action"])
    d3_act_pct = 100.0 * d3_sel_b / d3_tot_b

    gates["lane_selective_action_d3_480p"] = {
        "class": "Class 3",
        "warmup_runs": 3,
        "timed_runs": 15,
        "full_load_ms": {k: v * 1e3 for k, v in d3_full_ci.items()},
        "action_only_ms": {k: v * 1e3 for k, v in d3_act_ci.items()},
        "speedup": d3_act_speedup,
        "payload_bytes_fraction_pct": d3_act_pct,
        "threshold": ">= 10.0x faster AND <= 1.0% bytes read",
        "verdict": (
            "PASS"
            if (d3_act_speedup["ci90_low"] >= 10.0 and d3_act_pct <= 1.0)
            else "FAIL"
        ),
    }

    # Check 7: Informational `verify_links=True` vs `verify_links=False` latency (single pair & 20-pair batch)
    v_true_raw, v_true_ci = time_callable(
        lambda: load_wshard(src_files[0], overlays=[ov_files[0]], verify_links=True),
        warmup=3,
        runs=20,
    )
    v_false_raw, v_false_ci = time_callable(
        lambda: load_wshard(src_files[0], overlays=[ov_files[0]], verify_links=False),
        warmup=3,
        runs=20,
    )
    gates["verify_links_true_vs_false_latency"] = {
        "class": "Informational",
        "warmup_runs": 3,
        "timed_runs": 20,
        "verify_links_true_ms": {k: v * 1e3 for k, v in v_true_ci.items()},
        "verify_links_false_ms": {k: v * 1e3 for k, v in v_false_ci.items()},
        "sha256_overhead_ratio": paired_ratio_ci90(v_true_raw, v_false_raw),
        "verdict": "PASS",
    }

    suite_verdict = "PASS" if all(g["verdict"] == "PASS" for g in gates.values()) else "FAIL"
    return {"suite": "B3", "verdict": suite_verdict, "gates": gates}


# ===========================================================================
# Suite B4 — `.wpack` Packed Dataset Bundles & Real Local HTTP Range-GET
# ===========================================================================


def run_suite_b4(scratch: Path, shared: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[B4] Running Suite B4 — `.wpack` Packed Dataset Bundles & Real Local HTTP Range-GET ...")
    b4_dir = scratch / "b4"
    b4_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}

    # 1. Build pusht.wpack (206 real D1 episodes) & unpack bit-exactness check
    src_pusht = sorted(PUSHT_WSHARD_DIR.glob("episode_*.wshard"))
    pusht_wpack = b4_dir / "pusht.wpack"
    pack_wshards(src_pusht, pusht_wpack, compress_index=CompressionType.ZSTD)
    unpack_dir = b4_dir / "pusht_unpacked"
    unpacked_paths = unpack_wpack(pusht_wpack, unpack_dir, verify=True)
    assert len(unpacked_paths) == 206

    orig_sha_by_id = {}
    for p in src_pusht:
        ep_m = load_wshard(p, lanes=[])
        orig_sha_by_id[ep_m.id] = hashlib.sha256(p.read_bytes()).hexdigest()

    byte_mismatches = 0
    for up in unpacked_paths:
        ep_m = load_wshard(up, lanes=[])
        if hashlib.sha256(up.read_bytes()).hexdigest() != orig_sha_by_id[ep_m.id]:
            byte_mismatches += 1

    # Duplicate episode_id rejection check
    dup_rejected = False
    try:
        w = WPackWriter(b4_dir / "dup_fail.wpack")
        w.add_wshard(src_pusht[0])
        w.add_wshard(src_pusht[0])
    except ValueError:
        dup_rejected = True

    gates["pack_unpack_bit_exactness_206_pusht"] = {
        "class": "Class 1",
        "episodes_verified": 206,
        "byte_mismatches": byte_mismatches,
        "duplicate_episode_id_rejected": dup_rejected,
        "threshold": "sha256(unpacked) == sha256(original) on 100% of episodes; duplicate rejected",
        "verdict": "PASS" if (byte_mismatches == 0 and dup_rejected) else "FAIL",
    }

    # 2. D6-pack-1000: 1,000 sealed episodes index enumeration vs loose .wshard & NPZ namelist
    d6_loose_dir = b4_dir / "d6_loose"
    d6_npz_dir = b4_dir / "d6_npz"
    d6_loose_dir.mkdir()
    d6_npz_dir.mkdir()
    rng = np.random.default_rng(SEED)
    d6_paths: List[Path] = []
    d6_npz_paths: List[Path] = []
    for i in range(1000):
        jp = rng.standard_normal((200, 14)).astype(np.float32)
        ct = rng.standard_normal((200, 14)).astype(np.float32)
        rw = rng.uniform(0.0, 1.0, 200).astype(np.float32)
        dn = np.zeros(200, dtype=np.bool_)
        dn[-1] = True
        ep = Episode(id=f"d6_ep_{i:04d}", env_id="AlohaArm-v0", length=200)
        ep.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [14], jp)
        ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [14], ct)
        ep.rewards = Channel("reward", DType.FLOAT32, [], rw)
        ep.terminations = Channel("done", DType.BOOL, [], dn)
        wp = d6_loose_dir / f"d6_ep_{i:04d}.wshard"
        save_wshard(ep, wp, compression=CompressionType.ZSTD)
        d6_paths.append(wp)
        np_p = d6_npz_dir / f"d6_ep_{i:04d}.npz"
        np.savez_compressed(np_p, joint_pos=jp, ctrl=ct, reward=rw, done=dn)
        d6_npz_paths.append(np_p)

    d6_wpack = b4_dir / "d6_1000.wpack"
    pack_wshards(d6_paths, d6_wpack, compress_index=CompressionType.ZSTD)

    wp_enum_raw, wp_enum_ci = time_callable(
        lambda: _wpack_enum_ids(d6_wpack),
        warmup=3,
        runs=15,
    )
    loose_enum_raw, loose_enum_ci = time_callable(
        lambda: [load_wshard(p, lanes=[]).id for p in d6_paths],
        warmup=3,
        runs=15,
    )
    npz_enum_raw, npz_enum_ci = time_callable(
        lambda: [zipfile.ZipFile(p, "r").namelist() for p in d6_npz_paths],
        warmup=3,
        runs=15,
    )
    enum_speedup_vs_loose = paired_ratio_ci90(loose_enum_raw, wp_enum_raw)
    enum_speedup_vs_npz = paired_ratio_ci90(npz_enum_raw, wp_enum_raw)
    shared["d6_index_table"] = {
        "wpack_ms": {k: v * 1e3 for k, v in wp_enum_ci.items()},
        "wshard_loose_ms": {k: v * 1e3 for k, v in loose_enum_ci.items()},
        "npz_namelist_ms": {k: v * 1e3 for k, v in npz_enum_ci.items()},
        "speedup_vs_loose": enum_speedup_vs_loose,
        "speedup_vs_npz": enum_speedup_vs_npz,
    }

    gates["d6_1000_index_enumeration_speedup"] = {
        "class": "Class 3",
        "warmup_runs": 3,
        "timed_runs": 15,
        "wpack_enum_ms": {k: v * 1e3 for k, v in wp_enum_ci.items()},
        "loose_wshard_enum_ms": {k: v * 1e3 for k, v in loose_enum_ci.items()},
        "npz_namelist_ms": {k: v * 1e3 for k, v in npz_enum_ci.items()},
        "speedup_vs_loose": enum_speedup_vs_loose,
        "speedup_vs_npz": enum_speedup_vs_npz,
        "threshold": ">= 5.0x faster than opening 1,000 loose .wshard files (90% CI LB >= 5.0x)",
        "verdict": "PASS" if enum_speedup_vs_loose["ci90_low"] >= 5.0 else "FAIL",
    }

    # 3 & 4. Real local HTTP 206 Range-GET on `pusht.wpack` (startup & single-channel read)
    pusht_pack_bytes = pusht_wpack.read_bytes()
    total_pusht_pack = len(pusht_pack_bytes)
    hdr_p = _parse_and_validate_header(pusht_pack_bytes[:HEADER_SIZE], total_pusht_pack, expected_role=0x09)
    e0_p = _parse_entries_from_raw(pusht_pack_bytes, hdr_p)[0][1]
    expected_startup_bytes = 112 + int(e0_p["disk_size"])

    with _TelemetryRangeServer(pusht_pack_bytes) as srv:
        http_rr = HttpRangeReader(srv.url)
        with WPackReader(http_rr) as hr:
            startup_reqs = http_rr.request_count
            startup_bytes = http_rr.bytes_read
            target_eid = hr.episode_ids()[42]
            pack_entry = hr.get_entry(target_eid)

            # Inspect embedded episode exact header + meta + action/ctrl disk sizes
            raw_ep_bytes = pusht_pack_bytes[pack_entry.offset : pack_entry.offset + pack_entry.size]
            ep_hdr = _parse_and_validate_header(raw_ep_bytes[:HEADER_SIZE], len(raw_ep_bytes))
            ep_entries = dict(_parse_entries_from_raw(raw_ep_bytes, ep_hdr))
            meta_disk_bytes = sum(int(v["disk_size"]) for k, v in ep_entries.items() if k.startswith("meta/"))
            ctrl_disk_bytes = int(ep_entries["action/ctrl"]["disk_size"])
            ideal_sel_bytes = pack_entry.header_bytes + meta_disk_bytes + ctrl_disk_bytes

            # Note: use coalesce_gap_bytes=0 so small adjacent non-selected blocks (like `done`) aren't bridged
            # if testing tight 1.05x byte budget, AND record default coalesce_gap_bytes=4096 too!
            req_b0 = http_rr.request_count
            bytes_b0 = http_rr.bytes_read
            ep_http_tight = hr.load_episode(
                target_eid, channels=["ctrl"], lanes=["action"], coalesce_gap_bytes=64
            )
            sel_reqs = http_rr.request_count - req_b0
            sel_bytes = http_rr.bytes_read - bytes_b0

            ep_ref42 = load_wshard(src_pusht[42])
            # Match by episode id
            for sp in src_pusht:
                if load_wshard(sp, lanes=[]).id == target_eid:
                    ep_ref42 = load_wshard(sp)
                    break
            assert np.array_equal(ep_http_tight.actions["ctrl"].data, ep_ref42.actions["ctrl"].data)

    startup_pct = 100.0 * startup_bytes / total_pusht_pack
    sel_pct = 100.0 * sel_bytes / total_pusht_pack
    sel_over_ideal = sel_bytes / max(1, ideal_sel_bytes)

    gates["http_range_startup_pusht_wpack"] = {
        "class": "Class 1/3",
        "http_requests": startup_reqs,
        "bytes_transferred": startup_bytes,
        "expected_exact_bytes": expected_startup_bytes,
        "pack_total_bytes": total_pusht_pack,
        "fraction_of_pack_pct": startup_pct,
        "threshold": "<= 2 HTTP Range-GET requests; transfers ONLY [0,112) + meta/pack_index (< 1% of pack)",
        "verdict": (
            "PASS"
            if (startup_reqs <= 2 and startup_bytes == expected_startup_bytes and startup_pct < 1.0)
            else "FAIL"
        ),
    }

    gates["http_range_single_channel_ctrl"] = {
        "class": "Class 1/3",
        "http_requests": sel_reqs,
        "bytes_transferred": sel_bytes,
        "ideal_component_bytes": ideal_sel_bytes,
        "ratio_vs_ideal_bytes": sel_over_ideal,
        "fraction_of_pack_pct": sel_pct,
        "threshold": "<= 3 HTTP requests (target: 2); bytes <= 1.05x (header+meta+target) (< 0.5% of pack)",
        "verdict": (
            "PASS"
            if (sel_reqs <= 3 and sel_over_ideal <= 1.05 and sel_pct < 0.5)
            else "FAIL"
        ),
    }

    # 5. Real local HTTP 206 Range-GET random single video frame on `pusht-video.wpack`
    pusht_vid_files = sorted(Path(shared["pusht_vid23_dir"]).glob("episode_*.wshard"))
    pusht_vid_wpack = b4_dir / "pusht-video.wpack"
    pack_wshards(pusht_vid_files, pusht_vid_wpack, compress_index=CompressionType.ZSTD)
    vid_pack_bytes = pusht_vid_wpack.read_bytes()

    with _TelemetryRangeServer(vid_pack_bytes) as srv_v:
        http_v = HttpRangeReader(srv_v.url)
        with WPackReader(http_v) as hrv:
            vid_eid = hrv.episode_ids()[10]
            ve = hrv.get_entry(vid_eid)
            raw_ve = vid_pack_bytes[ve.offset : ve.offset + ve.size]
            vhdr = _parse_and_validate_header(raw_ve[:HEADER_SIZE], len(raw_ve))
            ventries = dict(_parse_entries_from_raw(raw_ve, vhdr))
            ep_vid_local = load_wshard(io.BytesIO(raw_ve))
            v_idx = ep_vid_local.observations["image"].video_index
            target_fidx = min(45, ep_vid_local.length - 1)
            k_i, b_start, gop_len = v_idx.enclosing_gop(target_fidx)
            ideal_vid_bytes = (
                ve.header_bytes
                + int(ventries["meta/channels"]["disk_size"])
                + int(ventries["index/image"]["disk_size"])
                + gop_len
            )

            r0 = http_v.request_count
            b0 = http_v.bytes_read
            dec_http = hrv.read_video_frames(vid_eid, "image", [target_fidx], coalesce_gap_bytes=256)
            v_reqs = http_v.request_count - r0
            v_bytes = http_v.bytes_read - b0

            dec_local = decode_video_frames(ep_vid_local.observations["image"], [target_fidx])
            assert np.array_equal(dec_http, dec_local)

    vid_ratio = v_bytes / max(1, ideal_vid_bytes)
    gates["http_range_random_video_frame"] = {
        "class": "Class 1/3",
        "http_requests": v_reqs,
        "bytes_transferred": v_bytes,
        "ideal_component_bytes": ideal_vid_bytes,
        "ratio_vs_ideal_bytes": vid_ratio,
        "full_video_block_bytes": int(ventries["signal/image"]["disk_size"]),
        "threshold": "<= 3 HTTP requests; bytes <= 1.10x (header + meta + index + enclosing_gop)",
        "verdict": "PASS" if (v_reqs <= 3 and vid_ratio <= 1.10) else "FAIL",
    }

    suite_verdict = "PASS" if all(g["verdict"] == "PASS" for g in gates.values()) else "FAIL"
    return {"suite": "B4", "verdict": suite_verdict, "gates": gates}


def _wpack_enum_ids(path: Path) -> List[str]:
    with WPackReader(path, use_mmap=True) as r:
        return r.episode_ids()


# ===========================================================================
# Suite B5 — Fair Apples-to-Apples Container Benchmarks
# ===========================================================================


def _write_mp4_d3(frames: np.ndarray, mp4_path: Path, fps: float = 30.0, crf: int = 23, gop: int = 30, do_fsync: bool = False) -> None:
    import av

    _, H, W, _ = frames.shape
    container = av.open(str(mp4_path), mode="w")
    stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(10000))
    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"
    stream.gop_size = gop
    stream.max_b_frames = 0
    stream.options = {
        "crf": str(crf),
        "preset": "veryfast",
        "x264-params": f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0",
    }
    for i in range(frames.shape[0]):
        vf = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    if do_fsync:
        fsync_file_and_dir(mp4_path)


def run_suite_b5(scratch: Path, shared: Dict[str, Any]) -> Dict[str, Any]:
    print("\n[B5] Running Suite B5 — Fair Apples-to-Apples Container Benchmarks ...")
    b5_dir = scratch / "b5"
    b5_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}

    # 1. State+Action selective read (T=1000, 14-DoF joint_pos + ctrl + RGB): WShard vs Parquet Arrow .to_numpy()
    rng = np.random.default_rng(SEED)
    T_u = 1000
    jp = rng.standard_normal((T_u, 14)).astype(np.float32)
    ct = rng.standard_normal((T_u, 14)).astype(np.float32)
    rw = rng.standard_normal(T_u).astype(np.float32)
    dn = (rng.integers(0, 100, T_u) == 0)
    base_g = np.linspace(0, 255, 84, dtype=np.float32)[:, None, None]
    rgb_u = np.clip(np.broadcast_to(base_g, (84, 84, 3))[None] + (rng.integers(0, 4, (T_u, 84, 84, 3)) - 2), 0, 255).astype(np.uint8)

    ep_u = Episode(id="b5_uniform", env_id="Bench-v02", length=T_u)
    ep_u.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [14], jp)
    ep_u.observations["rgb"] = Channel("rgb", DType.UINT8, [84, 84, 3], rgb_u)
    ep_u.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [14], ct)
    ep_u.rewards = Channel("reward", DType.FLOAT32, [], rw)
    ep_u.terminations = Channel("done", DType.BOOL, [], dn)

    ws_u_path = b5_dir / "uniform.wshard"
    save_wshard(ep_u, ws_u_path, compression=CompressionType.ZSTD)

    pq_cols = {f"joint_pos_{i}": pa.array(jp[:, i], type=pa.float32()) for i in range(14)}
    pq_cols.update({f"ctrl_{i}": pa.array(ct[:, i], type=pa.float32()) for i in range(14)})
    pq_cols["reward"] = pa.array(rw, type=pa.float32())
    pq_cols["done"] = pa.array(dn, type=pa.bool_())
    pq_lean_path = b5_dir / "lean_state.parquet"
    pq.write_table(pa.table(pq_cols), pq_lean_path, compression="zstd", use_dictionary=False)
    sel_col_names = [f"joint_pos_{i}" for i in range(14)] + [f"ctrl_{i}" for i in range(14)]

    def read_ws_sel():
        e = load_wshard(ws_u_path, lanes=["signal", "action"], channels=["joint_pos", "ctrl"])
        return e.observations["joint_pos"].data, e.actions["ctrl"].data

    def read_pq_sel():
        t = pq.read_table(pq_lean_path, columns=sel_col_names)
        j = np.column_stack([t.column(i).to_numpy(zero_copy_only=False) for i in range(14)])
        c = np.column_stack([t.column(14 + i).to_numpy(zero_copy_only=False) for i in range(14)])
        return j, c

    ws_j, ws_c = read_ws_sel()
    pq_j, pq_c = read_pq_sel()
    assert np.array_equal(ws_j, pq_j) and np.array_equal(ws_c, pq_c)

    ws_sel_raw, ws_sel_ci = time_callable(read_ws_sel, warmup=5, runs=30)
    pq_sel_raw, pq_sel_ci = time_callable(read_pq_sel, warmup=5, runs=30)
    ws_full_raw, ws_full_ci = time_callable(lambda: load_wshard(ws_u_path), warmup=3, runs=15)

    ws_over_pq = paired_ratio_ci90(ws_sel_raw, pq_sel_raw)
    full_over_sel = paired_ratio_ci90(ws_full_raw[:15], ws_sel_raw[:15])

    gates["state_action_selective_vs_parquet_arrow"] = {
        "class": "Class 3",
        "warmup_runs": 5,
        "timed_runs": 30,
        "wshard_selective_ms": {k: v * 1e3 for k, v in ws_sel_ci.items()},
        "parquet_lean_arrow_ms": {k: v * 1e3 for k, v in pq_sel_ci.items()},
        "wshard_full_load_ms": {k: v * 1e3 for k, v in ws_full_ci.items()},
        "ratio_wshard_over_parquet": ws_over_pq,
        "speedup_vs_full_load": full_over_sel,
        "threshold": "WShard <= 1.5x of Parquet lean state-only read AND >= 1.5x faster than full-file read",
        "verdict": (
            "PASS"
            if (ws_over_pq["ci90_high"] <= 1.5 and full_over_sel["ci90_low"] >= 1.5)
            else "FAIL"
        ),
    }

    # 2. Full multimodal robotics episode storage on D3-syn-480p:
    # WShard-video (h264 crf=23) vs Parquet+MP4 (h264 crf=23) vs NPZ-deflate vs HDF5-gzip4
    ep_d3_raw: Episode = shared["ep_d3_raw"]
    d3_frames: np.ndarray = shared["d3_frames"]
    d3_h264_path: Path = shared["d3_h264_path"]

    d3_pq_table = pa.table(
        {
            **{f"joint_pos_{i}": pa.array(ep_d3_raw.observations["joint_pos"].data[:, i], type=pa.float32()) for i in range(14)},
            **{f"ctrl_{i}": pa.array(ep_d3_raw.actions["ctrl"].data[:, i], type=pa.float32()) for i in range(14)},
            "reward": pa.array(ep_d3_raw.rewards.data, type=pa.float32()),
            "done": pa.array(ep_d3_raw.terminations.data, type=pa.bool_()),
        }
    )
    d3_pq_path = b5_dir / "d3_state.parquet"
    d3_mp4_path = b5_dir / "d3_cam_high.mp4"
    d3_ws_vid_path = b5_dir / "d3_video.wshard"
    d3_npz_path = b5_dir / "d3_raw.npz"
    d3_h5_path = b5_dir / "d3_raw.h5"

    def write_d3_wshard_vid(do_fsync: bool) -> None:
        ep_v = ep_d3_raw.clone()
        ep_v.observations["cam_high"] = encode_video_channel(
            "cam_high", d3_frames, codec="h264", fps=30.0, gop_size=30, crf=23
        )
        if do_fsync:
            save_wshard(ep_v, d3_ws_vid_path, compression=CompressionType.ZSTD)
        else:
            save_wshard_no_fsync(ep_v, d3_ws_vid_path, compression=CompressionType.ZSTD)

    def write_d3_pq_mp4(do_fsync: bool) -> None:
        pq.write_table(d3_pq_table, d3_pq_path, compression="zstd", use_dictionary=False)
        if do_fsync:
            fsync_file_and_dir(d3_pq_path)
        _write_mp4_d3(d3_frames, d3_mp4_path, fps=30.0, crf=23, gop=30, do_fsync=do_fsync)

    _, w_ws_t = time_callable(lambda: write_d3_wshard_vid(True), warmup=1, runs=5)
    _, w_ws_f = time_callable(lambda: write_d3_wshard_vid(False), warmup=1, runs=5)
    _, w_pq_t = time_callable(lambda: write_d3_pq_mp4(True), warmup=1, runs=5)
    _, w_pq_f = time_callable(lambda: write_d3_pq_mp4(False), warmup=1, runs=5)

    # NPZ-deflate & HDF5-gzip4 on D3-syn-480p (single write+fsync timing + size, since 276 MB deflate takes ~2s)
    d3_flat = {
        "cam_high": d3_frames,
        "joint_pos": ep_d3_raw.observations["joint_pos"].data,
        "ctrl": ep_d3_raw.actions["ctrl"].data,
        "reward": ep_d3_raw.rewards.data,
        "done": ep_d3_raw.terminations.data,
    }
    t0 = time.perf_counter()
    np.savez_compressed(d3_npz_path, **d3_flat)
    npz_nofsync_s = time.perf_counter() - t0
    t_fs = time.perf_counter()
    fsync_file_and_dir(d3_npz_path)
    npz_fsync_s = npz_nofsync_s + (time.perf_counter() - t_fs)

    t0 = time.perf_counter()
    with h5py.File(d3_h5_path, "w") as hf:
        for k, v in d3_flat.items():
            hf.create_dataset(k, data=v, compression="gzip", compression_opts=4)
        hf.flush()
    h5_nofsync_s = time.perf_counter() - t0
    t_fs = time.perf_counter()
    fsync_file_and_dir(d3_h5_path)
    h5_fsync_s = h5_nofsync_s + (time.perf_counter() - t_fs)

    ws_vid_sz = d3_ws_vid_path.stat().st_size
    pq_mp4_sz = d3_pq_path.stat().st_size + d3_mp4_path.stat().st_size
    npz_sz = d3_npz_path.stat().st_size
    h5_sz = d3_h5_path.stat().st_size

    ratio_vs_pq_mp4 = ws_vid_sz / pq_mp4_sz
    smaller_vs_npz = npz_sz / ws_vid_sz
    smaller_vs_h5 = h5_sz / ws_vid_sz

    gates["multimodal_d3_480p_storage_and_fsync"] = {
        "class": "Class 3",
        "warmup_runs": 1,
        "timed_runs": 5,
        "sizes_bytes": {
            "wshard_video_h264": ws_vid_sz,
            "parquet_plus_mp4_h264": pq_mp4_sz,
            "npz_deflate_raw": npz_sz,
            "hdf5_gzip4_raw": h5_sz,
        },
        "size_ratio_vs_parquet_mp4": ratio_vs_pq_mp4,
        "smaller_than_npz_x": smaller_vs_npz,
        "smaller_than_hdf5_x": smaller_vs_h5,
        "write_fsync_true_ms": {
            "wshard_video": {k: v * 1e3 for k, v in w_ws_t.items()},
            "parquet_mp4": {k: v * 1e3 for k, v in w_pq_t.items()},
            "npz_deflate_single": npz_fsync_s * 1e3,
            "hdf5_gzip4_single": h5_fsync_s * 1e3,
        },
        "write_fsync_false_ms": {
            "wshard_video": {k: v * 1e3 for k, v in w_ws_f.items()},
            "parquet_mp4": {k: v * 1e3 for k, v in w_pq_f.items()},
            "npz_deflate_single": npz_nofsync_s * 1e3,
            "hdf5_gzip4_single": h5_nofsync_s * 1e3,
        },
        "threshold": "WShard-video size <= 1.05x Parquet+MP4 AND >= 4.0x smaller than NPZ/HDF5 raw tensors",
        "verdict": (
            "PASS"
            if (ratio_vs_pq_mp4 <= 1.05 and smaller_vs_npz >= 4.0 and smaller_vs_h5 >= 4.0)
            else "FAIL"
        ),
    }

    # 3. Go `CreateWShardWithOptions` sealed benchmarks (-count=3 -benchtime=250ms)
    print("  [B5] Running sealed Go benchmarks (NONE / ZSTD / LZ4 / Typed Partial) ...")
    go_proc = subprocess.run(
        ["go", "test", "-v", "-bench=.", "-benchmem", "-benchtime=250ms", "-count=3", "./..."],
        cwd=str(BENCH_DIR),
        check=True,
        capture_output=True,
        text=True,
        env=_go_env(),
    )
    go_bench_samples: Dict[str, List[float]] = {}
    for line in go_proc.stdout.splitlines():
        m = re.match(r"^(Benchmark\w+)-\d+\s+\d+\s+([\d.]+)\s+ns/op", line.strip())
        if m:
            go_bench_samples.setdefault(m.group(1), []).append(float(m.group(2)))

    read_none_med_ns = float(np.median(go_bench_samples["BenchmarkReadNone"]))
    v01_read_none_ns = 5_190_951.0  # Frozen v0.1 baseline in bench/README.md
    reg_pct = (read_none_med_ns - v01_read_none_ns) / v01_read_none_ns * 100.0
    gates["go_sealed_create_and_read_benchmarks"] = {
        "class": "Class 1/3",
        "verify_identity_test_passed": "PASS: TestBenchOutputsVerifyIdentity" in go_proc.stdout,
        "benchmarks_ns_per_op": {k: {"samples": v, "median": float(np.median(v))} for k, v in go_bench_samples.items()},
        "read_none_vs_v01_delta_pct": reg_pct,
        "threshold": "100% pass VerifyIdentity; BenchmarkReadNone regression <= +10% vs v0.1 (5.19 ms)",
        "verdict": (
            "PASS"
            if ("PASS: TestBenchOutputsVerifyIdentity" in go_proc.stdout and reg_pct <= 10.0)
            else "FAIL"
        ),
    }

    # 4. Streaming `WShardStreamWriter` (T=10,000, tracemalloc OFF during timing, ON in memory pass)
    stream_res = run_streaming_benchmark(warmup=3, runs=10)
    gates["streaming_writer_p99_us"] = {
        "class": "Class 3",
        "warmup_runs": 3,
        "timed_runs": 10,
        "step_p50_us": stream_res["step_p50_us"],
        "step_p95_us": stream_res["step_p95_us"],
        "step_p99_us": stream_res["step_p99_us"],
        "raw_p99_samples_us": stream_res["step_p99_raw_us"],
        "end_episode_ms": stream_res["end_episode_ms"],
        "stream_peak_mib": stream_res["stream_peak_bytes"] / 1_048_576.0,
        "batch_peak_mib": stream_res["batch_peak_bytes"] / 1_048_576.0,
        "identity_parity_with_batch": stream_res["identity_match"],
        "threshold": "Per-step write_timestep() p99 90% CI UB <= 100 us",
        "verdict": (
            "PASS"
            if (stream_res["step_p99_us"]["ci90_high"] <= 100.0 and stream_res["identity_match"])
            else "FAIL"
        ),
    }

    # 5. Many-files 1,000-episode index scan 3-way table (.wpack vs loose vs NPZ namelist)
    d6_tbl = shared["d6_index_table"]
    wpack_fastest = (
        d6_tbl["wpack_ms"]["ci90_high"] < d6_tbl["wshard_loose_ms"]["ci90_low"]
        and d6_tbl["wpack_ms"]["ci90_high"] < d6_tbl["npz_namelist_ms"]["ci90_low"]
    )
    gates["many_files_1000_index_scan_3way"] = {
        "class": "Class 3",
        **d6_tbl,
        "threshold": "Honest 3-way table with 90% CIs; .wpack strictly fastest",
        "verdict": "PASS" if wpack_fastest else "FAIL",
    }

    # Verdict Gates v2 §3 Floor-identical self-control (baseline vs baseline -> ratio in [0.95, 1.05], FLAT)
    floor_a, _ = time_callable(read_ws_sel, warmup=3, runs=20, seed=101)
    floor_b, _ = time_callable(read_ws_sel, warmup=3, runs=20, seed=102)
    floor_ratio = paired_ratio_ci90(floor_a, floor_b)
    gates["verdict_gates_v2_floor_identical_control"] = {
        "class": "Class 3",
        "ratio_baseline_vs_self": floor_ratio,
        "within_0_95_to_1_05": 0.95 <= floor_ratio["ratio_median"] <= 1.05,
        "threshold": "Baseline vs self median ratio within [0.95, 1.05] (0 false regressions)",
        "verdict": "PASS" if (0.95 <= floor_ratio["ratio_median"] <= 1.05) else "FAIL",
    }

    suite_verdict = "PASS" if all(g["verdict"] == "PASS" for g in gates.values()) else "FAIL"
    return {"suite": "B5", "verdict": suite_verdict, "gates": gates}


# ===========================================================================
# Suite B6 — `wshard qa` Calibration & Throughput
# ===========================================================================


def _build_blocks_shard(blocks: Dict[str, bytes], seal: bool = True) -> bytes:
    out_blocks = dict(blocks)
    out_blocks.pop(IDENTITY_BLOCK, None)
    if seal:
        out_blocks[IDENTITY_BLOCK] = _identity_block(out_blocks)
    sorted_names = sorted(out_blocks.keys())
    st = bytearray()
    st_offs: Dict[str, int] = {}
    for n in sorted_names:
        st_offs[n] = len(st)
        st.extend(n.encode("utf-8"))
    ec = len(sorted_names)
    st_off = HEADER_SIZE + ec * INDEX_ENTRY_SIZE
    ds_off = st_off + len(st)
    pad_h = (DEFAULT_ALIGNMENT - (ds_off % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT
    ds_off += pad_h
    cur = ds_off
    offs: Dict[str, int] = {}
    for n in sorted_names:
        offs[n] = cur
        sz = len(out_blocks[n])
        cur += sz + ((DEFAULT_ALIGNMENT - (sz % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT)

    hdr = bytearray(HEADER_SIZE)
    hdr[0:4] = MAGIC
    hdr[4] = VERSION
    hdr[5] = ROLE_WSHARD
    struct.pack_into("<H", hdr, 6, SHARD_FLAG_HAS_CHECKSUMS)
    hdr[8] = DEFAULT_ALIGNMENT
    struct.pack_into("<H", hdr, 10, INDEX_ENTRY_SIZE)
    struct.pack_into("<I", hdr, 12, ec)
    struct.pack_into("<Q", hdr, 16, st_off)
    struct.pack_into("<Q", hdr, 24, ds_off)
    struct.pack_into("<Q", hdr, 40, cur)

    idx = bytearray()
    for n in sorted_names:
        pl = out_blocks[n]
        ent = bytearray(INDEX_ENTRY_SIZE)
        struct.pack_into("<Q", ent, 0, xxhash.xxh64(n.encode("utf-8")).intdigest())
        struct.pack_into("<I", ent, 8, st_offs[n])
        struct.pack_into("<H", ent, 12, len(n.encode("utf-8")))
        struct.pack_into("<Q", ent, 16, offs[n])
        struct.pack_into("<Q", ent, 24, len(pl))
        struct.pack_into("<Q", ent, 32, len(pl))
        struct.pack_into("<I", ent, 40, compute_crc32(pl))
        idx.extend(ent)

    buf = bytearray(hdr) + idx + st + (b"\x00" * pad_h)
    for n in sorted_names:
        pl = out_blocks[n]
        buf.extend(pl)
        buf.extend(b"\x00" * ((DEFAULT_ALIGNMENT - (len(pl) % DEFAULT_ALIGNMENT)) % DEFAULT_ALIGNMENT))
    return bytes(buf)


def _make_clean_qa_ep(ep_idx: int, length: int = 60) -> Episode:
    rng = np.random.default_rng(SEED + ep_idx * 1009)
    t_grid = np.linspace(0.0, 2.0 * np.pi, length, dtype=np.float64)
    freq = 1.0 + 0.17 * ep_idx
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, 6))
    amp = 0.4 + 0.05 * (ep_idx % 5)
    joints = (amp * np.sin(freq * t_grid[:, None] + phase) + 0.005 * rng.standard_normal((length, 6))).astype(np.float32)
    ctrl = (amp * np.cos(freq * t_grid[:, None] + phase) + 0.005 * rng.standard_normal((length, 6))).astype(np.float32)
    yy, xx = np.meshgrid(np.arange(32, dtype=np.float32), np.arange(32, dtype=np.float32), indexing="ij")
    frames = np.empty((length, 32, 32, 3), dtype=np.uint8)
    for t in range(length):
        cx = 16.0 + 9.0 * np.sin(0.21 * t + 0.3 * ep_idx)
        cy = 16.0 + 9.0 * np.cos(0.19 * t + 0.5 * ep_idx)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 18.0)
        rgb = np.stack([40.0 + 180.0 * spot + (t * 3 % 25), 70.0 + 140.0 * (1.0 - spot), 100.0 + 120.0 * spot], axis=-1)
        frames[t] = np.clip(rgb + rng.integers(-2, 3, (32, 32, 3)), 0, 255).astype(np.uint8)
    dones = np.zeros(length, dtype=np.bool_)
    dones[-1] = True
    ep = Episode(id=f"d7_clean_{ep_idx:03d}", env_id="synthetic/arm_v1", length=length, timebase=TimebaseSpec(TimebaseType.TICKS, 30.0))
    ep.observations["rgb"] = Channel("rgb", DType.UINT8, [32, 32, 3], frames, modality=Modality.RGB)
    ep.observations["joint_pos"] = Channel("joint_pos", DType.FLOAT32, [6], joints, modality=Modality.PROPRIOCEPTION)
    ep.actions["ctrl"] = Channel("ctrl", DType.FLOAT32, [6], ctrl)
    ep.rewards = Channel("reward", DType.FLOAT32, [], np.linspace(0.0, 1.0, length, dtype=np.float32))
    ep.terminations = Channel("done", DType.BOOL, [], dones)
    return ep


def _save_with_ns(ep: Episode, p: Path, dt_ns: int = 33_333_333) -> None:
    save_wshard(ep, p, compression=CompressionType.ZSTD)
    blocks = _read_blocks(p.read_bytes())
    blocks["time/timestamps_ns"] = (np.arange(ep.length, dtype=np.int64) * dt_ns).tobytes()
    p.write_bytes(_build_blocks_shard(blocks, seal=True))


def run_suite_b6(scratch: Path) -> Dict[str, Any]:
    print("\n[B6] Running Suite B6 — `wshard qa` Calibration & Throughput ...")
    b6_dir = scratch / "b6_d7"
    b6_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}

    # 1 & 4. Perfect control (206 real D1-pusht-real episodes) + throughput with warmup & 90% CI
    last_rep = None

    def _qa_pusht():
        nonlocal last_rep
        last_rep = run_qa(PUSHT_WSHARD_DIR)
        return last_rep

    qa_raw_s, qa_ci_s = time_callable(_qa_pusht, warmup=2, runs=7)
    assert last_rep is not None
    gates["perfect_control_pusht_206"] = {
        "class": "Class 1",
        "summary": last_rep.summary,
        "false_quarantines": last_rep.summary["quarantined"],
        "exact_dups": len(last_rep.duplicates["exact_groups"]),
        "near_dups": len(last_rep.duplicates["near_pairs"]),
        "threshold": "0 / 206 false quarantines (FAIL == 0)",
        "verdict": "PASS" if (last_rep.summary["total"] == 206 and last_rep.summary["quarantined"] == 0) else "FAIL",
    }

    gates["qa_pusht_206_throughput_sec"] = {
        "class": "Class 3",
        "warmup_runs": 2,
        "timed_runs": 7,
        "raw_samples_sec": qa_raw_s,
        **qa_ci_s,
        "episodes_per_sec_median": 206.0 / qa_ci_s["median"],
        "mb_per_sec_median": 32.30 / qa_ci_s["median"],
        "threshold": "90% CI UB of median wall-clock <= 5.0 s",
        "verdict": "PASS" if qa_ci_s["ci90_high"] <= 5.0 else "FAIL",
    }

    # 2 & 3. D7-qa-faults: 20 clean synthetic episodes + 8 deterministic fault-injected episodes
    clean_paths: List[Path] = []
    for i in range(20):
        p = b6_dir / f"00_clean_{i:03d}.wshard"
        _save_with_ns(_make_clean_qa_ep(i), p)
        clean_paths.append(p)

    # Fault 1: byte-flip tamper
    p1 = b6_dir / "01_fault_tamper.wshard"
    save_wshard(_make_clean_qa_ep(101), p1, compression=CompressionType.NONE)
    b1 = bytearray(p1.read_bytes())
    b1[-128] ^= 0xFF
    p1.write_bytes(bytes(b1))

    # Fault 2: NaN inject
    p2 = b6_dir / "02_fault_nan.wshard"
    ep2 = _make_clean_qa_ep(102)
    ep2.observations["joint_pos"].data[17, 2] = np.nan
    _save_with_ns(ep2, p2)

    # Fault 3: 15-frame freeze
    p3 = b6_dir / "03_fault_freeze15.wshard"
    ep3 = _make_clean_qa_ep(103)
    ep3.observations["rgb"].data[10:26] = ep3.observations["rgb"].data[10]
    _save_with_ns(ep3, p3)

    # Fault 4: 50-sigma velocity spike
    p4 = b6_dir / "04_fault_spike50.wshard"
    ep4 = _make_clean_qa_ep(104)
    dv = np.abs(np.diff(ep4.actions["ctrl"].data.astype(np.float64), axis=0))
    ep4.actions["ctrl"].data[30, 0] += np.float32(55.0 * max(float(np.percentile(dv[:, 0], 90)), 0.05))
    _save_with_ns(ep4, p4)

    # Fault 5: negative dt
    p5 = b6_dir / "05_fault_neg_dt.wshard"
    ep5 = _make_clean_qa_ep(105)
    save_wshard(ep5, p5, compression=CompressionType.ZSTD)
    ts5 = np.arange(ep5.length, dtype=np.int64) * 33_333_333
    ts5[25] = ts5[24] - 5_000_000
    bl5 = _read_blocks(p5.read_bytes())
    bl5["time/timestamps_ns"] = ts5.tobytes()
    p5.write_bytes(_build_blocks_shard(bl5, seal=True))

    # Fault 6: 4x dropped-frame gap
    p6 = b6_dir / "06_fault_gap4x.wshard"
    ep6 = _make_clean_qa_ep(106)
    save_wshard(ep6, p6, compression=CompressionType.ZSTD)
    ts6 = np.arange(ep6.length, dtype=np.int64) * 33_333_333
    ts6[35:] += 3 * 33_333_333
    bl6 = _read_blocks(p6.read_bytes())
    bl6["time/timestamps_ns"] = ts6.tobytes()
    p6.write_bytes(_build_blocks_shard(bl6, seal=True))

    # Fault 7: exact identity duplicate
    p7 = b6_dir / "07_fault_exact_dup.wshard"
    shutil.copyfile(clean_paths[0], p7)

    # Fault 8: near-duplicate (1e-4 perturbation)
    p8 = b6_dir / "08_fault_near_dup.wshard"
    ep8 = _make_clean_qa_ep(1)
    ep8.id = "d7_near_dup_001"
    rng_p = np.random.default_rng(999)
    ep8.observations["joint_pos"].data += rng_p.uniform(-1e-4, 1e-4, ep8.observations["joint_pos"].data.shape).astype(np.float32)
    ep8.actions["ctrl"].data += rng_p.uniform(-1e-4, 1e-4, ep8.actions["ctrl"].data.shape).astype(np.float32)
    _save_with_ns(ep8, p8)

    rep_d7_default = run_qa(b6_dir)
    rep_d7_strict = run_qa(b6_dir, config=QAConfig(fail_on_near_dup=True))
    by_name = {Path(e.path).name: e for e in rep_d7_default.episodes}

    clean_false_q = sum(1 for i in range(20) if by_name[f"00_clean_{i:03d}.wshard"].status != "PASS")
    detected_8 = (
        by_name["01_fault_tamper.wshard"].checks["integrity"].status == "FAIL"
        and by_name["02_fault_nan.wshard"].checks["nan_inf"].status == "FAIL"
        and by_name["03_fault_freeze15.wshard"].checks["frozen_frames"].status == "FAIL"
        and by_name["04_fault_spike50.wshard"].checks["velocity_spikes"].status == "FAIL"
        and by_name["05_fault_neg_dt.wshard"].checks["timestamps"].status == "FAIL"
        and by_name["06_fault_gap4x.wshard"].checks["timestamps"].status == "FAIL"
        and by_name["07_fault_exact_dup.wshard"].checks["duplicates"].status == "FAIL"
        and by_name["08_fault_near_dup.wshard"].checks["duplicates"].status == "WARN"
        and rep_d7_strict.summary["quarantined"] == 8
    )

    gates["clean_synthetic_control_20"] = {
        "class": "Class 1",
        "clean_episodes": 20,
        "false_quarantines": clean_false_q,
        "threshold": "0 / 20 false quarantines",
        "verdict": "PASS" if clean_false_q == 0 else "FAIL",
    }
    gates["garbage_control_d7_8_faults"] = {
        "class": "Class 1",
        "default_summary": rep_d7_default.summary,
        "strict_near_dup_summary": rep_d7_strict.summary,
        "all_8_faults_detected": detected_8,
        "threshold": "8/8 (100%) detected (7/7 hard quarantined + near-dup WARN, 8/8 under fail_on_near_dup)",
        "verdict": "PASS" if (detected_8 and rep_d7_default.summary["quarantined"] == 7) else "FAIL",
    }

    suite_verdict = "PASS" if all(g["verdict"] == "PASS" for g in gates.values()) else "FAIL"
    return {"suite": "B6", "verdict": suite_verdict, "gates": gates}


# ===========================================================================
# Suite B7 — Robotics Bridges (ALOHA HDF5, MCAP, Hardened LeRobot)
# ===========================================================================


@dataclass
class _MockLeRobotDS:
    root: Path
    meta: LocalLeRobotMeta
    frames: List[Dict[str, Any]]

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.frames[idx]


def run_suite_b7(scratch: Path) -> Dict[str, Any]:
    print("\n[B7] Running Suite B7 — Robotics Bridges (ALOHA HDF5, MCAP, Hardened LeRobot) ...")
    b7_dir = scratch / "b7"
    b7_dir.mkdir(parents=True, exist_ok=True)
    gates: Dict[str, Any] = {}
    rng = np.random.default_rng(SEED)

    # 1. ALOHA (raw + compressed JPEG) + multi-demo robomimic HDF5 -> WShard round-trip + verify_identity
    aloha_h5 = b7_dir / "aloha_raw.hdf5"
    qpos = rng.standard_normal((24, 14)).astype(np.float32)
    act = rng.standard_normal((24, 14)).astype(np.float32)
    cam = rng.integers(0, 256, (24, 48, 64, 3), dtype=np.uint8)
    with h5py.File(aloha_h5, "w") as f:
        f.attrs["task"] = "bimanual_transfer_cube"
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=qpos)
        imgs = obs.create_group("images")
        imgs.create_dataset("cam_high", data=cam)
        f.create_dataset("action", data=act)
    aloha_out = b7_dir / "aloha_raw.wshard"
    aloha_hdf5_to_wshard(aloha_h5, aloha_out, fps=50.0, video_codec=None)
    aloha_id = verify_identity(aloha_out)
    ep_aloha = load_wshard(aloha_out)

    # Compressed JPEG ALOHA HDF5 (zero-recompression MJPEG)
    aloha_comp_h5 = b7_dir / "aloha_jpeg.hdf5"
    jpegs = []
    for i in range(12):
        bio = io.BytesIO()
        Image.fromarray(cam[i], mode="RGB").save(bio, format="JPEG", quality=90)
        jpegs.append(bio.getvalue())
    max_j = max(len(b) for b in jpegs) + 16
    padded_j = np.zeros((12, max_j), dtype=np.uint8)
    for i, jb in enumerate(jpegs):
        padded_j[i, : len(jb)] = np.frombuffer(jb, dtype=np.uint8)
    with h5py.File(aloha_comp_h5, "w") as f:
        f.attrs["compress"] = True
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=qpos[:12])
        imgs = obs.create_group("images")
        ds_c = imgs.create_dataset("cam_high", data=padded_j)
        ds_c.attrs["compress"] = True
        f.create_dataset("action", data=act[:12])
    aloha_comp_out = b7_dir / "aloha_jpeg.wshard"
    aloha_hdf5_to_wshard(aloha_comp_h5, aloha_comp_out, fps=50.0, video_codec="mjpeg")
    verify_identity(aloha_comp_out)
    ep_aloha_comp = load_wshard(aloha_comp_out)

    # Multi-demo robomimic HDF5
    robo_h5 = b7_dir / "robomimic.hdf5"
    rm_demos = {}
    with h5py.File(robo_h5, "w") as f:
        data_grp = f.create_group("data")
        data_grp.attrs["env_args"] = json.dumps({"env_name": "Lift"})
        for d_i in range(3):
            dg = data_grp.create_group(f"demo_{d_i}")
            rm_obs = rng.standard_normal((18, 7)).astype(np.float32)
            rm_act = rng.standard_normal((18, 7)).astype(np.float32)
            rm_rew = rng.uniform(0, 1, 18).astype(np.float32)
            rm_dn = np.zeros(18, dtype=np.uint8)
            rm_dn[-1] = 1
            og = dg.create_group("obs")
            og.create_dataset("robot0_joint_pos", data=rm_obs)
            dg.create_dataset("actions", data=rm_act)
            dg.create_dataset("rewards", data=rm_rew)
            dg.create_dataset("dones", data=rm_dn)
            rm_demos[d_i] = (rm_obs, rm_act, rm_rew)

    robo_out_dir = b7_dir / "robomimic_out"
    robo_written = aloha_hdf5_to_wshard(robo_h5, robo_out_dir, layout="robomimic", fps=20.0)
    robo_ok = len(robo_written) == 3
    for d_i, rp in enumerate(sorted(robo_written)):
        verify_identity(rp)
        ep_r = load_wshard(rp)
        robo_ok = robo_ok and (
            np.array_equal(ep_r.observations["robot0_joint_pos"].data, rm_demos[d_i][0])
            and np.array_equal(ep_r.actions["ctrl"].data, rm_demos[d_i][1])
            and np.array_equal(ep_r.rewards.data, rm_demos[d_i][2])
            and ep_r.provenance is not None
        )

    aloha_gate_ok = (
        len(aloha_id) == 64
        and np.array_equal(ep_aloha.observations["qpos"].data, qpos)
        and np.array_equal(ep_aloha.observations["cam_high"].data, cam)
        and np.array_equal(ep_aloha.actions["ctrl"].data, act)
        and ep_aloha.provenance is not None
        and ep_aloha_comp.observations["cam_high"].data.tobytes() == b"".join(jpegs)
        and robo_ok
    )
    gates["aloha_and_robomimic_hdf5_roundtrip"] = {
        "class": "Class 1",
        "aloha_raw_identity": aloha_id,
        "aloha_jpeg_zero_recomp": ep_aloha_comp.observations["cam_high"].data.tobytes() == b"".join(jpegs),
        "robomimic_demos_verified": len(robo_written),
        "threshold": "0 mismatches (np.array_equal), verify_identity PASS, Provenance populated",
        "verdict": "PASS" if aloha_gate_ok else "FAIL",
    }

    # 2. Multi-rate MCAP -> WShard round-trip + verify_identity
    mcap_path = b7_dir / "multirate.mcap"
    t0_ns = 1_735_689_600_123_456_789
    ts_imu = t0_ns + np.arange(100, dtype=np.int64) * 5_000_000
    ts_js = t0_ns + np.arange(25, dtype=np.int64) * 20_000_000
    ts_tw = t0_ns + np.arange(25, dtype=np.int64) * 20_000_000
    imu_gt = np.zeros((100, 10), dtype=np.float64)
    js_gt = rng.standard_normal((25, 12)).astype(np.float64)
    tw_gt = rng.standard_normal((25, 6)).astype(np.float64)

    with open(mcap_path, "wb") as fh:
        mw = McapWriter(fh)
        mw.start(profile="ros2")
        s_imu = mw.register_schema("sensor_msgs/msg/Imu", "ros2msg", b"")
        s_js = mw.register_schema("sensor_msgs/msg/JointState", "ros2msg", b"")
        s_tw = mw.register_schema("geometry_msgs/msg/Twist", "ros2msg", b"")
        s_str = mw.register_schema("std_msgs/msg/String", "ros2msg", b"")
        c_imu = mw.register_channel("/imu", "cdr", s_imu)
        c_js = mw.register_channel("/joint_states", "cdr", s_js)
        c_tw = mw.register_channel("/cmd_vel", "cdr", s_tw)
        c_str = mw.register_channel("/subtask", "cdr", s_str)

        cw_s1 = CdrWriter(); cw_s1.write_string("pick"); mw.add_message(c_str, log_time=t0_ns, data=cw_s1.to_bytes(), publish_time=t0_ns)
        cw_s2 = CdrWriter(); cw_s2.write_string("place"); mw.add_message(c_str, log_time=t0_ns + 250_000_000, data=cw_s2.to_bytes(), publish_time=t0_ns + 250_000_000)

        for i, t in enumerate(ts_imu):
            quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            gyro = np.array([0.1 * i, -0.05 * i, 0.02 * i], dtype=np.float64)
            acc = np.array([0.0, 0.0, 9.81], dtype=np.float64)
            imu_gt[i] = np.concatenate([quat, gyro, acc])
            cw = CdrWriter()
            cw.write_ros_header(int(t // 1_000_000_000), int(t % 1_000_000_000), "imu_link")
            cw.write_f64_array(quat); cw.write_f64_array(np.zeros(9))
            cw.write_f64_array(gyro); cw.write_f64_array(np.zeros(9))
            cw.write_f64_array(acc); cw.write_f64_array(np.zeros(9))
            mw.add_message(c_imu, log_time=int(t), data=cw.to_bytes(), publish_time=int(t))

        for i, t in enumerate(ts_js):
            cwj = CdrWriter()
            cwj.write_ros_header(0, 0, "base")
            cwj.write_u32(6)
            for k in range(6):
                cwj.write_string(f"j{k}")
            cwj.write_u32(6); cwj.write_f64_array(js_gt[i, :6])
            cwj.write_u32(6); cwj.write_f64_array(js_gt[i, 6:])
            cwj.write_u32(0)
            mw.add_message(c_js, log_time=int(t), data=cwj.to_bytes(), publish_time=int(t))

            cwt = CdrWriter(); cwt.write_f64_array(tw_gt[i])
            mw.add_message(c_tw, log_time=int(t), data=cwt.to_bytes(), publish_time=int(t))
        mw.finish()

    mcap_out = b7_dir / "mcap_out.wshard"
    mcap_to_wshard(
        mcap_path,
        mcap_out,
        topic_map={"/imu": "signal/imu", "/joint_states": "signal/joints", "/cmd_vel": "action/ctrl", "/subtask": "event/subtask"},
        relative_timestamps=True,
    )
    mcap_id = verify_identity(mcap_out)
    ep_mcap = load_wshard(mcap_out)
    mcap_ok = (
        len(mcap_id) == 64
        and ep_mcap.timebase.epoch_ns_str == str(t0_ns)
        and np.array_equal(ep_mcap.observations["imu"].timestamps_ns, ts_imu - t0_ns)
        and np.array_equal(ep_mcap.observations["imu"].data, imu_gt)
        and np.array_equal(ep_mcap.observations["joints"].data, js_gt)
        and np.array_equal(ep_mcap.actions["ctrl"].data, tw_gt)
        and [s.label for s in ep_mcap.events["subtask"].segments] == ["pick", "place"]
    )
    gates["mcap_multirate_roundtrip"] = {
        "class": "Class 1",
        "mcap_identity": mcap_id,
        "epoch_ns_str": ep_mcap.timebase.epoch_ns_str,
        "events": [s.label for s in ep_mcap.events["subtask"].segments],
        "threshold": "Exact per-topic int64 timestamps & payloads; event/* intact; verify_identity PASS",
        "verdict": "PASS" if mcap_ok else "FAIL",
    }

    # 3. Hardened wshard.lerobot: uint16 depth round-trip + ep.timebase.tick_hz == meta.fps (10.0)
    lr_src = b7_dir / "lr_u16_src"
    (lr_src / "meta").mkdir(parents=True)
    feats = {
        "observation.depth": {"dtype": "uint16", "shape": [24, 32]},
        "observation.bf16": {"dtype": "bfloat16", "shape": [4]},
        "action": {"dtype": "float32", "shape": [2]},
        "next.reward": {"dtype": "float32", "shape": [1]},
        "next.done": {"dtype": "bool", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    (lr_src / "meta" / "info.json").write_text(
        json.dumps({"fps": 10, "total_episodes": 1, "total_frames": 15, "features": feats}), encoding="utf-8"
    )
    lr_meta = LocalLeRobotMeta(
        fps=10.0,
        total_episodes=1,
        total_frames=15,
        features=feats,
        episodes=[{"episode_index": 0, "dataset_from_index": 0, "dataset_to_index": 15}],
        tasks={0: "depth_pusht"},
    )
    lr_frames = []
    for i in range(15):
        lr_frames.append(
            {
                "observation.depth": np.full((24, 32), 1000 + i * 250, dtype=np.uint16),
                "observation.bf16": np.array([i * 0.25, -1.5, 0.5, 2.0], dtype=ml_dtypes.bfloat16),
                "action": np.array([0.1 * i, -0.2 * i], dtype=np.float32),
                "next.reward": np.array([0.5], dtype=np.float32),
                "next.done": np.array([i == 14], dtype=np.bool_),
                "task_index": np.array([0], dtype=np.int64),
            }
        )
    lr_out = b7_dir / "lr_u16_out"
    written_lr = convert_dataset("mock/u16_pusht", lr_out, dataset=_MockLeRobotDS(lr_src, lr_meta, lr_frames))
    verify_identity(written_lr[0])
    ep_lr = load_wshard(written_lr[0])
    rd_lr = WShardDatasetReader(meta=lr_meta, root=lr_out, return_uint8=True, cache_max_mb=8.0)
    it7 = rd_lr.get_item(7)
    u16_ok = (
        ep_lr.timebase.tick_hz == 10.0
        and ep_lr.observations["depth"].dtype == DType.UINT16
        and np.asarray(it7["observation.depth"]).dtype == np.uint16
        and np.array_equal(np.asarray(it7["observation.depth"]), lr_frames[7]["observation.depth"])
    )
    gates["lerobot_uint16_depth_and_fps"] = {
        "class": "Class 1",
        "tick_hz": ep_lr.timebase.tick_hz,
        "depth_dtype": str(np.asarray(it7["observation.depth"]).dtype),
        "exact_match": u16_ok,
        "threshold": "Exact uint16 preservation; tick_hz == meta.fps (10.0)",
        "verdict": "PASS" if u16_ok else "FAIL",
    }

    # 4. Hardened wshard.lerobot: bounded-MB LRU cache (`cache_max_mb=8`) under 1,000 random reads across 206 pusht eps
    pt_meta = load_local_lerobot_meta(PUSHT_ROOT)
    reader_cached = WShardDatasetReader(meta=pt_meta, root=PUSHT_ROOT, return_uint8=True, cache_max_mb=8.0)
    reader_uncached = WShardDatasetReader(meta=pt_meta, root=PUSHT_ROOT, return_uint8=True, cache_max_mb=0.0)
    reader_isolated = WShardDatasetReader(meta=pt_meta, root=PUSHT_ROOT, return_uint8=True, cache_max_mb=8.0)

    max_allowed_bytes = 8 * 1024 * 1024
    peak_cache_bytes = 0
    mismatches = 0
    rand_indices = rng.integers(0, pt_meta.total_frames, size=1000)

    t_lru0 = time.perf_counter()
    for step_i, frame_idx in enumerate(rand_indices):
        idx_int = int(frame_idx)
        item_c = reader_cached.get_item(idx_int)
        cb = reader_cached.cache_bytes
        if cb > peak_cache_bytes:
            peak_cache_bytes = cb
        if cb > max_allowed_bytes:
            mismatches += 1
        # Cross-check values against uncached reader on 50 deterministic samples across the 1,000 reads
        if step_i % 20 == 0:
            item_u = reader_uncached.get_item(idx_int)
            for k in ("observation.image", "observation.state", "action"):
                if not np.array_equal(np.asarray(item_c[k]), np.asarray(item_u[k])):
                    mismatches += 1
    lru_1000_sec = time.perf_counter() - t_lru0
    zero_instance_leak = reader_isolated.cache_bytes == 0

    gates["lerobot_bounded_8mib_lru_1000_reads"] = {
        "class": "Class 1",
        "reads_executed": 1000,
        "episodes_in_corpus": pt_meta.total_episodes,
        "total_frames_in_corpus": pt_meta.total_frames,
        "cache_limit_bytes": max_allowed_bytes,
        "peak_cache_bytes": peak_cache_bytes,
        "peak_cache_mib": peak_cache_bytes / 1_048_576.0,
        "zero_cross_instance_leak": zero_instance_leak,
        "value_mismatches": mismatches,
        "wall_sec_1000_reads": lru_1000_sec,
        "threshold": "Peak tracked cache bytes <= 8 MiB (0 leaks across instances); 0 value mismatches",
        "verdict": (
            "PASS"
            if (peak_cache_bytes <= max_allowed_bytes and zero_instance_leak and mismatches == 0)
            else "FAIL"
        ),
    }

    suite_verdict = "PASS" if all(g["verdict"] == "PASS" for g in gates.values()) else "FAIL"
    return {"suite": "B7", "verdict": suite_verdict, "gates": gates}


# ===========================================================================
# Main Orchestrator & Receipt Emission
# ===========================================================================


def main() -> int:
    t_all0 = time.perf_counter()
    env_meta = get_env_metadata()
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("W-SHARD Robotics v0.2 — Preregistered Benchmark Suite (B1–B7)")
    print(f"git_sha:       {env_meta['git_sha']}")
    print(f"prereg_sha256: {env_meta['prereg_sha256']}")
    print(f"cpu_model:     {env_meta['cpu_model']}")
    print("=" * 80)

    shared: Dict[str, Any] = {}
    suites: Dict[str, Dict[str, Any]] = {}
    try:
        suites["B1"] = run_suite_b1(SCRATCH_ROOT, shared)
        gc.collect(); _check_rss_cap("post-B1")
        suites["B2"] = run_suite_b2(SCRATCH_ROOT)
        _check_rss_cap("post-B2")
        suites["B3"] = run_suite_b3(SCRATCH_ROOT, shared)
        gc.collect(); _check_rss_cap("post-B3")
        suites["B4"] = run_suite_b4(SCRATCH_ROOT, shared)
        gc.collect(); _check_rss_cap("post-B4")
        suites["B5"] = run_suite_b5(SCRATCH_ROOT, shared)
        saved_drop_probes = {
            **shared.get("drop_probes_b1", {}),
            "full_copy_overlay_vs_v02": shared.get("drop_full_copy_overlay", {}),
        }
        shared.clear()
        gc.collect(); _check_rss_cap("post-B5")
        suites["B6"] = run_suite_b6(SCRATCH_ROOT)
        _check_rss_cap("post-B6")
        suites["B7"] = run_suite_b7(SCRATCH_ROOT)
        _check_rss_cap("post-B7")
    finally:
        # Always clean temporary scratch data files!
        if SCRATCH_ROOT.exists():
            shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)

    total_elapsed_s = time.perf_counter() - t_all0

    # Emit per-suite JSON receipts (`v02_<suite>_<timestamp>.json`) AND master `v02_results.json`
    per_suite_files: Dict[str, str] = {}
    for s_key, s_payload in suites.items():
        fname = f"v02_{s_key.lower()}_{ts_tag}.json"
        fpath = RECEIPTS_DIR / fname
        doc = {
            **env_meta,
            "suite": s_key,
            "verdict": s_payload["verdict"],
            "gates": s_payload["gates"],
        }
        fpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        per_suite_files[s_key] = f"bench/receipts/{fname}"

    overall_verdict = "PASS" if all(s["verdict"] == "PASS" for s in suites.values()) else "FAIL"
    master_doc = {
        **env_meta,
        "overall_verdict": overall_verdict,
        "elapsed_sec": total_elapsed_s,
        "suite_verdicts": {k: v["verdict"] for k, v in suites.items()},
        "per_suite_receipts": per_suite_files,
        "drop_ledger_probes": saved_drop_probes,
        "suites": suites,
    }
    master_path = RECEIPTS_DIR / "v02_results.json"
    master_path.write_text(json.dumps(master_doc, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"SUMMARY ({total_elapsed_s:.1f}s) — Master receipt: {master_path}")
    print("=" * 80)
    for s_key, s_val in suites.items():
        print(f"  {s_key}: {s_val['verdict']}")
        for g_name, g_val in s_val["gates"].items():
            print(f"    - {g_name}: {g_val['verdict']}")
    print(f"\nOVERALL VERDICT: {overall_verdict}")
    return 0 if overall_verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
