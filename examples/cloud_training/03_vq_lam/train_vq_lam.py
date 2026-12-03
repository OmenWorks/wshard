#!/usr/bin/env python3
"""
Example 3: VQ Latent Action World Model + DataComp-VLM (arXiv:2606.28551)
Controlled 3-Arm Curation & Mixing Benchmark on `Shofo/shofo-tiktok-general-small`
+ Zero-Shot Franka Action Transfer Probe on `lerobot/droid_1.0.1`
(W-SHARD v0.2 + Cowrie v1.3.1).

Demonstrates:
- Hard Lane-Isolation Proof (`E3.G1`): every unsupervised VQ-LAM DataLoader
  passes `lanes=["signal", "time"]` (physically NEVER loading `action/*` or
  `event/*`), commits loader config CID into `.cwwal`, and tags scraped TikTok
  provenance with Cowrie `taint=True` (`0x84 = AUTH_UNTRUSTED_EXT | BIT_TAINTED`),
  verifying `cowrie.is_tainted(0x84) == True`.
- Frozen DINOv2-ViT-S/14 (tiny CNN in `--smoke`) feature extraction cached in
  16 KB fail-closed Cowrie `CWSP` StatePages pinned to
  `(model_sha64, episode_identity_64)` for BOTH TikTok and DROID + tamper probe.
- Genie / LAPA-style EMA VQ-VAE IDM + FDM (`K=64` codes, `D=128`, EMA decay
  `0.99`, dead-code revival) predicting future visual latents `z_{t+k}` (`k=5`).
- DataComp-VLM (`arXiv:2606.28551`) Controlled 3-Arm Experiment (STRICTLY matched
  steps, architecture, and seed across all 3 arms):
  - Arm A: Raw Unfiltered TikTok (all train clips incl. QA-quarantined & AI-gen)
  - Arm B: `wshard qa`-Curated TikTok (excludes quarantined + `is_ai_generated`)
  - Arm C: Curated TikTok + DROID Domain Mix (70% Curated TikTok / 30% Real-Robot
    DROID video-only `lanes=["signal", "time"]`)
- Controlled Evaluations with 90% paired bootstrap CIs:
  (1) Codebook health: active codes (%/64) & perplexity (`E3.G2`),
  (2) Held-out TikTok FDM prediction vs No-Action (z=0) & Random-Codebook (`E3.G3`),
  (3) Zero-shot transfer linear probe on real Franka DROID (`lanes=["action"]`
      loaded ONLY at eval time!) predicting 8D Franka actions vs Visual-Only and
      Random-Codebook controls (`E3.G4`),
  (4) Unsupervised shot/event boundary discovery (`event/shots`) evaluated with
      ±1.0s Boundary F1 against deterministic HSV/SSIM shot-cut ground truth vs
      uniform & random baselines (`E3.G5`).
- Sealed v0.2 Derived Overlays (`save_overlay(..., overlay_kind="vq_latent_actions")`)
  for 10 held-out TikTok + 5 held-out DROID episodes with `set_latent_actions`,
  `action/latent`, `event/shots`, `uncert/latent_action/vq_lam_v1/entropy`,
  verified via `verify_links=True` + `ep.active_events("shots")` + parent tamper
  rejection (`E3.G6`), synthetic labels logged with `AUTH_MODEL_SYNTH | EPI_ESTIMATED`,
  and offline-verifiable `lam_evidence.cwrf` + `receipt_vq_lam.json` (`G0.4`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_CLOUD_ROOT = _THIS_DIR.parent
if str(_CLOUD_ROOT) not in sys.path:
    sys.path.insert(0, str(_CLOUD_ROOT))

import cowrie
import wshard
from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    Modality,
    OverlayLinkError,
    Provenance,
    TimebaseSpec,
    TimebaseType,
    WPackReader,
    get_latent_actions,
    get_latent_codebook,
    load_wshard,
    pack_wshards,
    save_overlay,
    save_wshard,
    set_latent_actions,
    verify_identity,
)
from wshard.qa import run_qa
from wshard.video import decode_video_frames, encode_video_channel

from common.lerobot_v3_ingest import deterministic_episode_split
from common.wpack_dataset import ForkSafeWPackHandle
from common.wshard_cowrie_bridge import (
    CowrieRunLedger,
    get_instrument_metadata,
    load_episode_statepage,
    paired_bootstrap_ci,
    probe_statepage_tamper_rejection,
    save_episode_statepage,
)


PREREG_DEFAULT_PATH = _CLOUD_ROOT / "PREREGISTERED_TRAINING.md"
UNSUPERVISED_LANES = ["signal", "time"]
RUNTIME_ID_CWSP = "ws-vq-lam-v02"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_ci_bounds(ci: Dict[str, Any]) -> Tuple[float, float, float]:
    """Strictly extract (point, low, high) from paired_bootstrap_ci; fail closed if bounds missing."""
    point = float(
        ci.get("mean", ci.get("point", ci.get("estimate", ci.get("median", 0.0))))
    )
    for lo_k, hi_k in (
        ("ci_lo", "ci_hi"),
        ("ci_low", "ci_high"),
        ("low", "high"),
        ("lo", "hi"),
        ("lower", "upper"),
        ("p05", "p95"),
    ):
        if lo_k in ci and hi_k in ci:
            return point, float(ci[lo_k]), float(ci[hi_k])
    if "ci90" in ci and isinstance(ci["ci90"], (list, tuple)) and len(ci["ci90"]) == 2:
        return point, float(ci["ci90"][0]), float(ci["ci90"][1])
    raise KeyError(f"Missing CI bounds in {list(ci.keys())}")


def _model_param_sha64(model: nn.Module) -> str:
    """Deterministic 64-hex SHA-256 fingerprint of a frozen visual backbone's weights."""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ============================================================
# Synthetic Smoke Corpora Builders (TikTok + DROID, CPU <15s)
# ============================================================


def build_smoke_tiktok_and_droid(
    smoke_dir: Path,
    *,
    n_tiktok: int = 16,
    n_droid: int = 12,
    T_tiktok: int = 50,
    T_droid: int = 36,
) -> Tuple[Path, Path, Path]:
    """Create synthetic sealed v0.2 TikTok (with shot cuts, frozen/corrupt quarantine
    clips, and is_ai_generated flags) and DROID (with motion correlated to 8D actions)
    .wpack files for fast CPU smoke execution."""
    smoke_dir.mkdir(parents=True, exist_ok=True)
    tt_dir = smoke_dir / "tiktok_wshards"
    dr_dir = smoke_dir / "droid_wshards"
    tt_dir.mkdir(exist_ok=True)
    dr_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(2026)
    H_img, W_img = 96, 96

    # 1. Synthetic TikTok videos (10 FPS, 5.0 seconds = 50 frames, 2-3 clear shot cuts per video)
    tt_paths: List[Path] = []
    fps_tt = 10.0
    dt_tt = int(round(1e9 / fps_tt))
    palettes = [
        np.array([220, 60, 60], dtype=np.uint8),
        np.array([50, 200, 80], dtype=np.uint8),
        np.array([60, 90, 225], dtype=np.uint8),
        np.array([225, 200, 40], dtype=np.uint8),
        np.array([190, 60, 210], dtype=np.uint8),
    ]
    for i in range(n_tiktok):
        ep_id = f"tiktok_smoke_{i:04d}"
        ts = np.arange(T_tiktok, dtype=np.int64) * dt_tt
        is_frozen_bad = i in (0, 1)  # QA will flag frozen frames for Arm A vs Arm B test
        is_ai_gen = i in (2, 3)

        frames = np.zeros((T_tiktok, H_img, W_img, 3), dtype=np.uint8)
        if is_frozen_bad:
            # Constant frozen frame (triggers wshard qa frozen_frames!)
            frames[:, :, :, :] = np.array([120, 120, 120], dtype=np.uint8)
        else:
            # 3 shots separated at ~1.6s and ~3.3s with distinct moving object velocities (latent actions!)
            cut1 = int(rng.integers(14, 19))
            cut2 = int(rng.integers(32, 38))
            shot_bounds = [(0, cut1), (cut1, cut2), (cut2, T_tiktok)]
            p_order = rng.permutation(len(palettes))
            for s_idx, (s0, s1) in enumerate(shot_bounds):
                bg = palettes[p_order[s_idx]].astype(np.int16)
                shot_tex = rng.integers(-22, 23, size=(H_img, W_img, 3), dtype=np.int16)
                vx = float(rng.choice([-3.0, -1.5, 1.5, 3.0]))
                vy = float(rng.choice([-2.5, 0.0, 2.5]))
                x0, y0 = 48.0, 48.0
                for t in range(s0, s1):
                    grain = rng.integers(-10, 11, size=(H_img, W_img, 3), dtype=np.int16)
                    frames[t] = np.clip(bg[None, None, :] + shot_tex + grain, 0, 255).astype(np.uint8)
                    cx = int(np.clip(x0 + vx * (t - s0), 8, W_img - 9))
                    cy = int(np.clip(y0 + vy * (t - s0), 8, H_img - 9))
                    frames[t, cy - 6 : cy + 6, cx - 6 : cx + 6] = 255 - palettes[p_order[s_idx]]
                    # Subtle background motion gradient
                    frames[t, :6, :, :] = np.uint8((t * 17 + s_idx * 50) % 255)

        ch_vid = encode_video_channel(
            "video", frames, codec="h264", fps=fps_tt, gop_size=15, crf=23, timestamps_ns=ts
        )
        ep = Episode(
            id=ep_id,
            env_id="shofo-tiktok-smoke",
            length=T_tiktok,
            timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=fps_tt),
            timestamps_ns=ts,
            observations={"video": ch_vid},
            provenance=Provenance(
                run_id="smoke-tiktok-gen",
                source={
                    "video_id": ep_id,
                    "is_ai_generated": "true" if is_ai_gen else "false",
                    "is_ad": "false",
                    "orig_fps": str(fps_tt),
                    "orig_resolution": f"{W_img}x{H_img}",
                    "cowrie_authority": "0x84",
                },
            ),
        )
        out_p = tt_dir / f"{ep_id}.wshard"
        save_wshard(ep, out_p, compression=CompressionType.ZSTD)
        tt_paths.append(out_p)

    tt_pack = smoke_dir / "tiktok_smoke.wpack"
    pack_wshards(tt_paths, tt_pack, verify=True)

    # Run real wshard qa on tiktok_smoke.wpack to generate quarantine.json
    qa_report = run_qa(tt_pack)
    quarantine_path = smoke_dir / "tiktok_quarantine.json"
    quarantine_path.write_text(json.dumps(qa_report.to_quarantine_dict(), indent=2) + "\n")

    # 2. Synthetic DROID Franka episodes (15 FPS, visual arm position directly reflects 8D Franka actions)
    dr_paths: List[Path] = []
    fps_dr = 15.0
    dt_dr = int(round(1e9 / fps_dr))
    for i in range(n_droid):
        ep_id = f"droid_smoke_{i:04d}"
        ts = np.arange(T_droid, dtype=np.int64) * dt_dr
        pos = np.zeros((T_droid, 8), dtype=np.float32)
        act = np.zeros((T_droid, 8), dtype=np.float32)
        cur = rng.uniform(-0.5, 0.5, size=(8,)).astype(np.float32)
        for t in range(T_droid):
            # Piecewise smooth robot velocity actions
            if t % 8 == 0:
                vel = rng.uniform(-0.18, 0.18, size=(8,)).astype(np.float32)
            act[t] = vel
            pos[t] = cur
            cur = np.clip(cur + vel, -1.0, 1.0)

        frames = np.zeros((T_droid, H_img, W_img, 3), dtype=np.uint8)
        scene_tex = rng.integers(-20, 21, size=(H_img, W_img, 3), dtype=np.int16)
        base_dr = np.array([35, 45, 60], dtype=np.int16)
        for t in range(T_droid):
            grain = rng.integers(-10, 11, size=(H_img, W_img, 3), dtype=np.int16)
            frames[t] = np.clip(base_dr[None, None, :] + scene_tex + grain, 0, 255).astype(np.uint8)
            # End-effector blob driven by joints 0..3 & gripper color by joint 7
            cx = int(np.clip(48 + 32 * pos[t, 0], 8, W_img - 9))
            cy = int(np.clip(48 + 32 * pos[t, 1], 8, H_img - 9))
            c2x = int(np.clip(48 + 28 * pos[t, 2], 6, W_img - 7))
            c2y = int(np.clip(48 + 28 * pos[t, 3], 6, H_img - 7))
            grip_c = int(np.clip(128 + 110 * pos[t, 7], 20, 240))
            frames[t, cy - 6 : cy + 6, cx - 6 : cx + 6] = np.array([230, grip_c, 50], dtype=np.uint8)
            frames[t, c2y - 4 : c2y + 4, c2x - 4 : c2x + 4] = np.array([60, 210, 220], dtype=np.uint8)

        ch_vid = encode_video_channel(
            "exterior_1_left", frames, codec="h264", fps=fps_dr, gop_size=15, crf=23, timestamps_ns=ts
        )
        ep = Episode(
            id=ep_id,
            env_id="droid-smoke",
            length=T_droid,
            timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=fps_dr),
            timestamps_ns=ts,
            observations={
                "exterior_1_left": ch_vid,
                "joint_pos": Channel(
                    name="joint_pos", dtype=DType.FLOAT32, shape=[8], data=pos
                ),
            },
            actions={
                "ctrl": Channel(name="ctrl", dtype=DType.FLOAT32, shape=[8], data=act)
            },
            provenance=Provenance(run_id="smoke-droid-gen", source={"dataset": "droid-smoke"}),
        )
        out_p = dr_dir / f"{ep_id}.wshard"
        save_wshard(ep, out_p, compression=CompressionType.ZSTD)
        dr_paths.append(out_p)

    dr_pack = smoke_dir / "droid_smoke.wpack"
    pack_wshards(dr_paths, dr_pack, verify=True)
    return tt_pack, quarantine_path, dr_pack


# ============================================================
# Frozen Vision Backbone (DINOv2-ViT-S/14 or Smoke CNN) + CWSP Cache
# ============================================================


class SmokeFeatureEncoder(nn.Module):
    """Deterministic frozen lightweight CNN for CPU --smoke feature extraction."""

    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _HFDinoV2Wrapper(nn.Module):
    """Thin wrapper around HuggingFace transformers facebook/dinov2-small returning CLS features."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=x)
        return out.last_hidden_state[:, 0, :]


def load_frozen_vision_encoder(
    backbone_name: str, smoke: bool, device: torch.device
) -> Tuple[nn.Module, int, int, str, str]:
    """Returns (frozen_model, feat_dim, img_size, tag, model_sha64).

    In non-smoke mode, loads pretrained DINOv2-ViT-S/14 ONCE with `dynamic_img_size=True`
    (`timm` -> `torch.hub` -> `transformers` `facebook/dinov2-small`), failing closed with
    `RuntimeError` if pretrained weights cannot be loaded (never silent ResNet/random CNN fallback).
    """
    if smoke:
        _seed_everything(999)
        m = SmokeFeatureEncoder(out_dim=64).to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m, 64, 64, "smoke_cnn_64", _model_param_sha64(m)

    errors: List[str] = []
    candidates = list(
        dict.fromkeys(
            [
                backbone_name,
                "vit_small_patch14_dinov2.lvd142m",
                "vit_small_patch14_dinov2",
            ]
        )
    )
    # 1. timm (single instantiation with dynamic_img_size=True)
    try:
        import timm

        for cand in candidates:
            try:
                m = timm.create_model(
                    cand, pretrained=True, num_classes=0, dynamic_img_size=True
                )
                m = m.to(device).eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                feat_dim = int(m.num_features)
                return m, feat_dim, 224, f"timm:{cand}", _model_param_sha64(m)
            except Exception as exc:
                errors.append(f"timm({cand}): {exc}")
    except Exception as exc:
        errors.append(f"timm import: {exc}")

    # 2. torch.hub facebookresearch/dinov2
    try:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
        m = m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        feat_dim = int(getattr(m, "embed_dim", getattr(m, "num_features", 384)))
        return m, feat_dim, 224, "torch.hub:dinov2_vits14", _model_param_sha64(m)
    except Exception as exc:
        errors.append(f"torch.hub(dinov2_vits14): {exc}")

    # 3. HuggingFace transformers facebook/dinov2-small
    try:
        from transformers import AutoModel

        hf_model = AutoModel.from_pretrained("facebook/dinov2-small")
        m = _HFDinoV2Wrapper(hf_model).to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        feat_dim = int(getattr(hf_model.config, "hidden_size", 384))
        return m, feat_dim, 224, "transformers:facebook/dinov2-small", _model_param_sha64(m)
    except Exception as exc:
        errors.append(f"transformers(facebook/dinov2-small): {exc}")

    raise RuntimeError(
        f"Failed to load pretrained DINOv2 backbone {backbone_name!r} (fail-closed, no random fallback): "
        + "; ".join(errors)
    )


def _compute_hsv_ssim_shot_cuts(frames_u8: np.ndarray, fps: float) -> List[float]:
    """Deterministic visual shot-cut ground truth via RGB/HSV color histogram L1 jump
    + structural luminance correlation drop (no learned parameters)."""
    T = int(frames_u8.shape[0])
    if T < 6:
        return []
    # 16-bin per-channel normalized color histograms (48 bins total)
    hists = np.zeros((T, 48), dtype=np.float32)
    luma = np.mean(frames_u8.astype(np.float32), axis=-1)  # [T, H, W]
    for t in range(T):
        f = frames_u8[t]
        for c in range(3):
            h, _ = np.histogram(f[:, :, c], bins=16, range=(0, 256))
            hists[t, c * 16 : (c + 1) * 16] = h.astype(np.float32) / max(float(h.sum()), 1.0)

    hist_diff = np.sum(np.abs(hists[1:] - hists[:-1]), axis=-1)  # [T-1]
    # Structural similarity proxy (1 - Pearson corr / luminance SSIM)
    ssim_drop = np.zeros((T - 1,), dtype=np.float32)
    for t in range(T - 1):
        a = luma[t].ravel()
        b = luma[t + 1].ravel()
        mu_a, mu_b = float(a.mean()), float(b.mean())
        va, vb = float(np.var(a)), float(np.var(b))
        cov = float(np.mean((a - mu_a) * (b - mu_b)))
        c1, c2 = 6.5025, 58.5225
        ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
            (mu_a**2 + mu_b**2 + c1) * (va + vb + c2) + 1e-8
        )
        ssim_drop[t] = max(0.0, 1.0 - ssim)

    score = hist_diff + 1.5 * ssim_drop
    mu, sd = float(np.mean(score)), float(np.std(score))
    if sd < 1e-6:
        return []
    thr = max(mu + 2.0 * sd, 0.35)
    min_gap = max(int(round(1.0 * fps)), 2)
    cuts: List[int] = []
    for idx in range(len(score)):
        if score[idx] >= thr:
            # Local maximum in ±2 window
            lo = max(0, idx - 2)
            hi = min(len(score), idx + 3)
            if score[idx] >= float(np.max(score[lo:hi])) - 1e-7:
                if not cuts or (idx + 1 - cuts[-1]) >= min_gap:
                    cuts.append(idx + 1)
    return [float(c) / max(fps, 1.0) for c in cuts]


@torch.no_grad()
def extract_and_cache_cwsp_features(
    *,
    pack_path: Path,
    ep_ids: Sequence[str],
    preferred_cam: str,
    encoder: nn.Module,
    feat_dim: int,
    img_size: int,
    model_sha64: str,
    cache_dir: Path,
    device: torch.device,
    use_bf16: bool,
    compute_gt_shots_for: Optional[set[str]] = None,
    verify_lane_isolation: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Load ONLY `lanes=["signal", "time"]` from `.wpack`, extract frozen visual features,
    and persist each episode to a fail-closed 16 KB Cowrie CWSP StatePage pinned to
    `(model_sha64, episode_identity_64)`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    handle = ForkSafeWPackHandle(pack_path)
    # Obtain WPackReader cleanly
    reader = None
    for attr in ("get", "get_reader", "open"):
        fn = getattr(handle, attr, None)
        if callable(fn):
            reader = fn()
            break
    if reader is None:
        reader = WPackReader(pack_path, use_mmap=True)

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    records: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    cache_hits = 0
    cache_writes = 0
    action_lane_violations = 0
    event_lane_violations = 0
    first_cwsp_info: Optional[Tuple[Path, str]] = None

    for idx_ep, ep_id in enumerate(ep_ids):
        entry = reader.get_entry(ep_id)
        ep_ident64 = entry.identity
        # Strict lane-selective load: NEVER load action/* or event/* during VQ-LAM!
        ep = reader.load_episode(ep_id, lanes=UNSUPERVISED_LANES)
        if verify_lane_isolation:
            if len(ep.actions) > 0:
                action_lane_violations += 1
            if len(ep.events) > 0:
                event_lane_violations += 1

        # Pick video channel
        cam_name = preferred_cam if preferred_cam in ep.observations else None
        if cam_name is None:
            for k, ch in ep.observations.items():
                if ch.is_video:
                    cam_name = k
                    break
        if cam_name is None:
            continue
        vid_ch = ep.observations[cam_name]
        T = int(vid_ch.length)
        if T < 6:
            continue
        fps = float(vid_ch.video.fps) if vid_ch.video is not None else float(ep.timebase.tick_hz or 10.0)
        is_ai_gen = False
        prov_src: Dict[str, str] = {}
        if ep.provenance is not None and ep.provenance.source:
            prov_src = dict(ep.provenance.source)
            is_ai_gen = str(prov_src.get("is_ai_generated", "")).lower() in ("true", "1", "yes")

        expected_cwsp = cache_dir / f"{ep_ident64}.state.cowrie"
        need_shots = compute_gt_shots_for is not None and ep_id in compute_gt_shots_for
        gt_shot_times: List[float] = []

        if expected_cwsp.exists() and not need_shots:
            feats = load_episode_statepage(
                expected_cwsp,
                expected_model_sha64=model_sha64,
                expected_episode_identity_64=ep_ident64,
                expected_runtime_id=RUNTIME_ID_CWSP,
                dtype=np.dtype(np.float32),
                shape=(T, feat_dim),
            )
            cwsp_path = expected_cwsp
            cache_hits += 1
        else:
            frames_u8 = decode_video_frames(vid_ch)  # [T, H, W, 3]
            if need_shots:
                gt_shot_times = _compute_hsv_ssim_shot_cuts(frames_u8, fps)

            if expected_cwsp.exists():
                feats = load_episode_statepage(
                    expected_cwsp,
                    expected_model_sha64=model_sha64,
                    expected_episode_identity_64=ep_ident64,
                    expected_runtime_id=RUNTIME_ID_CWSP,
                    dtype=np.dtype(np.float32),
                    shape=(T, feat_dim),
                )
                cwsp_path = expected_cwsp
                cache_hits += 1
            else:
                # Batch forward through frozen vision backbone
                feat_chunks: List[np.ndarray] = []
                bs = 64
                for s0 in range(0, T, bs):
                    fr = frames_u8[s0 : s0 + bs]
                    x = torch.from_numpy(np.ascontiguousarray(fr)).permute(0, 3, 1, 2).to(device).float() / 255.0
                    if x.shape[2] != img_size or x.shape[3] != img_size:
                        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
                    x = (x - mean_t) / std_t
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if (use_bf16 and device.type == "cuda")
                        else torch.autocast(device_type="cpu", enabled=False)
                    )
                    with amp_ctx:
                        z = encoder(x)
                    feat_chunks.append(z.float().cpu().numpy())
                feats = np.ascontiguousarray(np.concatenate(feat_chunks, axis=0), dtype=np.float32)
                cwsp_path = save_episode_statepage(
                    cache_dir,
                    model_sha64=model_sha64,
                    episode_identity_64=ep_ident64,
                    ctx_tokens=T,
                    array=feats,
                    runtime_id=RUNTIME_ID_CWSP,
                )
                # Read back via verified MappedStatePageView to prove zero-copy bit-exact roundtrip
                feats_rt = load_episode_statepage(
                    cwsp_path,
                    expected_model_sha64=model_sha64,
                    expected_episode_identity_64=ep_ident64,
                    expected_runtime_id=RUNTIME_ID_CWSP,
                    dtype=np.dtype(np.float32),
                    shape=(T, feat_dim),
                )
                if not np.array_equal(feats, feats_rt):
                    raise RuntimeError(f"CWSP roundtrip drift on {ep_id}")
                feats = feats_rt
                cache_writes += 1

        if first_cwsp_info is None:
            first_cwsp_info = (cwsp_path, ep_ident64)

        rel_ts_ns: Optional[np.ndarray] = None
        if ep.timestamps_ns is not None and len(ep.timestamps_ns) >= T:
            raw_ts = np.asarray(ep.timestamps_ns[:T], dtype=np.int64)
            rel_ts_ns = raw_ts - raw_ts[0]

        records[ep_id] = {
            "feats": feats,
            "T": T,
            "fps": fps,
            "cam": cam_name,
            "identity": ep_ident64,
            "cwsp_path": str(cwsp_path),
            "is_ai_generated": is_ai_gen,
            "provenance_source": prov_src,
            "gt_shot_times_s": gt_shot_times,
            "rel_timestamps_ns": rel_ts_ns,
        }

        if (idx_ep + 1) % 200 == 0 or (idx_ep + 1) == len(ep_ids):
            print(
                f"[vq-lam:cwsp] {pack_path.name}: {idx_ep + 1}/{len(ep_ids)} eps "
                f"(writes={cache_writes}, hits={cache_hits}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    tamper_probe = {"payload_tamper_rejected": False, "identity_mismatch_rejected": False}
    if first_cwsp_info is not None:
        tamper_probe = probe_statepage_tamper_rejection(
            first_cwsp_info[0],
            expected_model_sha64=model_sha64,
            expected_episode_identity_64=first_cwsp_info[1],
            expected_runtime_id=RUNTIME_ID_CWSP,
        )

    reader.close()
    stats = {
        "episodes_extracted": len(records),
        "cache_writes": cache_writes,
        "cache_hits": cache_hits,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "action_lane_violations": action_lane_violations,
        "event_lane_violations": event_lane_violations,
        "cwsp_tamper_probe": tamper_probe,
    }
    return records, stats


# ============================================================
# Genie / LAPA-Style EMA VQ-VAE IDM + FDM Architecture
# ============================================================


class EMAVectorQuantizer(nn.Module):
    """EMA Vector Quantizer with dead-code revival and soft entropy reporting."""

    def __init__(
        self,
        num_codes: int = 64,
        code_dim: int = 128,
        ema_decay: float = 0.99,
        beta: float = 0.25,
        revive_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_codes = int(num_codes)
        self.code_dim = int(code_dim)
        self.ema_decay = float(ema_decay)
        self.beta = float(beta)
        self.revive_threshold = float(revive_threshold)

        self.register_buffer("embedding", torch.randn(num_codes, code_dim) * 0.1)
        self.register_buffer("ema_cluster_size", torch.ones(num_codes))
        self.register_buffer("ema_w", self.embedding.clone())
        self.register_buffer("initialized", torch.tensor(False))
        self._step_count = 0

    def _init_from_batch(self, z_e: torch.Tensor) -> None:
        with torch.no_grad():
            n = z_e.shape[0]
            if n >= self.num_codes:
                idx = torch.randperm(n, device=z_e.device)[: self.num_codes]
                init_vecs = z_e[idx].clone()
            else:
                reps = (self.num_codes + n - 1) // n
                init_vecs = z_e.repeat(reps, 1)[: self.num_codes].clone()
                init_vecs = init_vecs + torch.randn_like(init_vecs) * 0.05
            self.embedding.copy_(init_vecs)
            self.ema_w.copy_(init_vecs)
            self.ema_cluster_size.fill_(1.0)
            self.initialized.fill_(True)

    def forward(
        self, z_e: torch.Tensor, *, update_ema: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z_q_st, indices, commit_loss, soft_entropy)."""
        z_f = z_e.float()
        if self.training and update_ema and not bool(self.initialized.item()):
            self._init_from_batch(z_f.detach())

        # Squared Euclidean distances [B, K]
        d2 = (
            torch.sum(z_f ** 2, dim=-1, keepdim=True)
            + torch.sum(self.embedding ** 2, dim=-1).unsqueeze(0)
            - 2.0 * torch.matmul(z_f, self.embedding.t())
        )
        d2 = torch.clamp(d2, min=0.0)
        indices = torch.argmin(d2, dim=-1)  # [B]
        z_q = F.embedding(indices, self.embedding)

        # Soft assignment entropy per sample (uncertainty metric)
        temp = max(float(torch.median(d2).detach().item()), 1e-2)
        logits = -d2 / temp
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)  # [B]

        if self.training and update_ema:
            self._step_count += 1
            with torch.no_grad():
                onehot = F.one_hot(indices, self.num_codes).float()
                batch_counts = onehot.sum(dim=0)
                batch_sum = torch.matmul(onehot.t(), z_f.detach())

                self.ema_cluster_size.mul_(self.ema_decay).add_(
                    batch_counts, alpha=1.0 - self.ema_decay
                )
                self.ema_w.mul_(self.ema_decay).add_(
                    batch_sum, alpha=1.0 - self.ema_decay
                )
                # Laplace smoothing to prevent division by zero
                n_total = self.ema_cluster_size.sum()
                smoothed = (
                    (self.ema_cluster_size + 1e-5)
                    / (n_total + self.num_codes * 1e-5)
                    * n_total
                )
                self.embedding.copy_(self.ema_w / smoothed.unsqueeze(-1))

                # Dead-code revival every 20 steps
                if self._step_count % 20 == 0 and z_f.shape[0] > 0:
                    dead = self.ema_cluster_size < self.revive_threshold
                    n_dead = int(dead.sum().item())
                    if n_dead > 0:
                        r_idx = torch.randint(0, z_f.shape[0], (n_dead,), device=z_f.device)
                        revived = z_f.detach()[r_idx] + torch.randn(
                            n_dead, self.code_dim, device=z_f.device
                        ) * 1e-2
                        self.embedding[dead] = revived
                        self.ema_w[dead] = revived
                        self.ema_cluster_size[dead] = 1.0

        commit_loss = self.beta * F.mse_loss(z_f, z_q.detach())
        z_q_st = z_f + (z_q - z_f).detach()
        return z_q_st.to(z_e.dtype), indices, commit_loss, entropy


class VQLatentActionWorldModel(nn.Module):
    """Genie / LAPA-style VQ Latent Action World Model (IDM + EMA-VQ + FDM)."""

    def __init__(
        self,
        *,
        feat_dim: int,
        num_codes: int = 64,
        code_dim: int = 128,
        hidden_dim: int = 384,
        ema_decay: float = 0.99,
        mode: str = "vq_lam",  # "vq_lam", "no_action", "random_codebook"
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_codes = int(num_codes)
        self.code_dim = int(code_dim)
        self.mode = mode

        self.idm = nn.Sequential(
            nn.Linear(feat_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, code_dim),
        )
        self.vq = EMAVectorQuantizer(
            num_codes=num_codes, code_dim=code_dim, ema_decay=ema_decay
        )
        self.fdm = nn.Sequential(
            nn.Linear(feat_dim + code_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
        )

        if self.mode == "random_codebook":
            for p in self.idm.parameters():
                p.requires_grad_(False)

    def encode_latent_action(
        self, z_t: torch.Tensor, z_next: torch.Tensor, *, update_ema: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode == "no_action":
            B = z_t.shape[0]
            zero_e = torch.zeros((B, self.code_dim), device=z_t.device, dtype=z_t.dtype)
            zero_q = torch.zeros((B,), device=z_t.device, dtype=torch.long)
            zero_l = torch.zeros((), device=z_t.device, dtype=torch.float32)
            zero_h = torch.zeros((B,), device=z_t.device, dtype=torch.float32)
            return zero_e, zero_q, zero_l, zero_h

        inp = torch.cat([z_t, z_next, z_next - z_t], dim=-1)
        if self.mode == "random_codebook":
            with torch.no_grad():
                u = self.idm(inp)
                e_q, q_idx, _, ent = self.vq(u, update_ema=False)
            return e_q.detach(), q_idx, torch.zeros((), device=z_t.device), ent

        u = self.idm(inp)
        return self.vq(u, update_ema=update_ema)

    def predict_next(self, z_t: torch.Tensor, e_q: torch.Tensor) -> torch.Tensor:
        delta = self.fdm(torch.cat([z_t, e_q], dim=-1))
        return z_t + delta

    def forward_loss(
        self, z_t: torch.Tensor, z_next: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        e_q, q_idx, commit_loss, ent = self.encode_latent_action(
            z_t, z_next, update_ema=(self.mode == "vq_lam")
        )
        z_hat = self.predict_next(z_t, e_q)
        l_smooth = F.smooth_l1_loss(z_hat, z_next)
        l_cos = 1.0 - F.cosine_similarity(z_hat, z_next, dim=-1).mean()
        loss = l_smooth + 0.5 * l_cos + commit_loss
        return loss, {
            "loss": float(loss.detach().item()),
            "smooth_l1": float(l_smooth.detach().item()),
            "cos_sim": float((1.0 - l_cos).detach().item()),
            "entropy": float(ent.mean().detach().item()),
            "unique_codes_batch": int(torch.unique(q_idx).numel()),
        }


# ============================================================
# Training & Evaluation Routines (3 Arms + Negative Controls)
# ============================================================


def _build_pair_arrays(
    records: Dict[str, Dict[str, Any]],
    ep_ids: Sequence[str],
    stride_k: int,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack normalized (z_t, z_{t+k}) feature pairs across episodes."""
    zt_list: List[np.ndarray] = []
    zn_list: List[np.ndarray] = []
    for eid in ep_ids:
        rec = records.get(eid)
        if rec is None:
            continue
        f = (rec["feats"] - feat_mean) / feat_std
        T = f.shape[0]
        if T <= stride_k:
            continue
        zt_list.append(f[:-stride_k])
        zn_list.append(f[stride_k:])
    if not zt_list:
        raise ValueError("No valid (z_t, z_{t+k}) training pairs available")
    return np.concatenate(zt_list, axis=0), np.concatenate(zn_list, axis=0)


def train_vq_lam_arm(
    *,
    arm_name: str,
    model: VQLatentActionWorldModel,
    primary_pairs: Tuple[np.ndarray, np.ndarray],
    secondary_pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    secondary_frac: float = 0.0,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> Dict[str, Any]:
    """Train a VQ-LAM arm (or control) for exact `steps` gradient updates."""
    _seed_everything(seed)
    model = model.to(device)
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    p_zt, p_zn = primary_pairs
    n_p = p_zt.shape[0]
    has_sec = secondary_pairs is not None and secondary_frac > 0.0 and secondary_pairs[0].shape[0] > 0
    if has_sec:
        s_zt, s_zn = secondary_pairs  # type: ignore[misc]
        n_s = s_zt.shape[0]
        bs_sec = max(1, int(round(batch_size * secondary_frac)))
        bs_pri = max(1, batch_size - bs_sec)
    else:
        bs_pri = batch_size
        bs_sec = 0

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    losses: List[float] = []

    for step in range(1, steps + 1):
        idx_p = rng.integers(0, n_p, size=bs_pri)
        zt_np = p_zt[idx_p]
        zn_np = p_zn[idx_p]
        if has_sec:
            idx_s = rng.integers(0, n_s, size=bs_sec)
            zt_np = np.concatenate([zt_np, s_zt[idx_s]], axis=0)
            zn_np = np.concatenate([zn_np, s_zn[idx_s]], axis=0)

        zt = torch.from_numpy(zt_np).to(device, non_blocking=True)
        zn = torch.from_numpy(zn_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            loss, info = model.forward_loss(zt, zn)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()
        sched.step()
        losses.append(info["loss"])

        if step == 1 or step % max(steps // 5, 1) == 0 or step == steps:
            print(
                f"[vq-lam:{arm_name}] step {step}/{steps} | loss={info['loss']:.5f} "
                f"| cos={info['cos_sim']:.4f} | codes/batch={info['unique_codes_batch']}",
                flush=True,
            )

    return {
        "arm": arm_name,
        "steps": steps,
        "batch_size": batch_size,
        "primary_pairs": int(n_p),
        "secondary_pairs": int(secondary_pairs[0].shape[0]) if has_sec else 0,
        "secondary_frac": float(secondary_frac),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "initial_loss": round(float(losses[0]), 6),
        "final_loss": round(float(np.mean(losses[-min(20, len(losses)) :])), 6),
    }


@torch.no_grad()
def eval_fdm_and_codebook(
    *,
    model: VQLatentActionWorldModel,
    records: Dict[str, Dict[str, Any]],
    val_ep_ids: Sequence[str],
    stride_k: int,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate per-episode FDM MSE/cosine and codebook health on held-out TikTok episodes."""
    model.eval()
    ep_order: List[str] = []
    ep_mse: List[float] = []
    ep_cos: List[float] = []
    code_counts = np.zeros((model.num_codes,), dtype=np.int64)

    for eid in sorted(val_ep_ids):
        rec = records.get(eid)
        if rec is None or rec["T"] <= stride_k:
            continue
        f = (rec["feats"] - feat_mean) / feat_std
        zt = torch.from_numpy(f[:-stride_k]).to(device)
        zn = torch.from_numpy(f[stride_k:]).to(device)
        e_q, q_idx, _, _ = model.encode_latent_action(zt, zn, update_ema=False)
        z_hat = model.predict_next(zt, e_q)

        mse = float(F.mse_loss(z_hat, zn).item())
        cos = float(F.cosine_similarity(z_hat, zn, dim=-1).mean().item())
        ep_order.append(eid)
        ep_mse.append(mse)
        ep_cos.append(cos)

        q_np = q_idx.cpu().numpy()
        for c in q_np:
            code_counts[int(c)] += 1

    total_tokens = int(np.sum(code_counts))
    active_codes = int(np.sum(code_counts > 0))
    if total_tokens > 0:
        probs = code_counts[code_counts > 0].astype(np.float64) / float(total_tokens)
        perplexity = float(np.exp(-np.sum(probs * np.log(probs))))
    else:
        perplexity = 0.0

    return {
        "ep_order": ep_order,
        "ep_mse": np.array(ep_mse, dtype=np.float64),
        "ep_cos": np.array(ep_cos, dtype=np.float64),
        "mse_mean": float(np.mean(ep_mse)) if ep_mse else float("nan"),
        "cos_mean": float(np.mean(ep_cos)) if ep_cos else float("nan"),
        "active_codes": active_codes,
        "num_codes": model.num_codes,
        "active_code_pct": round(100.0 * active_codes / max(model.num_codes, 1), 2),
        "perplexity": round(perplexity, 3),
    }


def _fit_ridge_and_eval(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val_by_ep: Dict[str, np.ndarray],
    Y_val_by_ep: Dict[str, np.ndarray],
    alpha: float = 10.0,
) -> Dict[str, Any]:
    """Closed-form Ridge Regression linear probe -> global + per-episode R^2 and MSE."""
    # Standardize X using train stats only + bias term
    xm = np.mean(X_train, axis=0, keepdims=True)
    xs = np.maximum(np.std(X_train, axis=0, keepdims=True), 1e-4)
    Xtr = np.concatenate([(X_train - xm) / xs, np.ones((X_train.shape[0], 1), dtype=np.float64)], axis=1)
    Ytr = Y_train.astype(np.float64)

    D = Xtr.shape[1]
    reg = alpha * np.eye(D, dtype=np.float64)
    reg[-1, -1] = 0.0  # don't regularize intercept
    W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)

    all_preds: List[np.ndarray] = []
    all_trues: List[np.ndarray] = []
    ep_order = sorted(X_val_by_ep.keys())
    ep_mse: List[float] = []
    ep_r2: List[float] = []

    y_global_mean = np.mean(Ytr, axis=0, keepdims=True)
    for eid in ep_order:
        Xv = np.concatenate(
            [(X_val_by_ep[eid] - xm) / xs, np.ones((X_val_by_ep[eid].shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        Yv = Y_val_by_ep[eid].astype(np.float64)
        Pv = Xv @ W
        all_preds.append(Pv)
        all_trues.append(Yv)

        mse_e = float(np.mean((Pv - Yv) ** 2))
        ss_res = float(np.sum((Pv - Yv) ** 2))
        ss_tot = float(np.sum((Yv - y_global_mean) ** 2))
        r2_e = 1.0 - ss_res / max(ss_tot, 1e-8)
        ep_mse.append(mse_e)
        ep_r2.append(r2_e)

    P_all = np.concatenate(all_preds, axis=0)
    Y_all = np.concatenate(all_trues, axis=0)
    ss_res_all = float(np.sum((P_all - Y_all) ** 2))
    ss_tot_all = float(np.sum((Y_all - np.mean(Y_all, axis=0, keepdims=True)) ** 2))
    r2_global = 1.0 - ss_res_all / max(ss_tot_all, 1e-8)
    mse_global = float(np.mean((P_all - Y_all) ** 2))

    return {
        "ep_order": ep_order,
        "ep_mse": np.array(ep_mse, dtype=np.float64),
        "ep_r2": np.array(ep_r2, dtype=np.float64),
        "r2_global": round(r2_global, 5),
        "mse_global": round(mse_global, 6),
    }


@torch.no_grad()
def evaluate_droid_action_linear_probe(
    *,
    models: Dict[str, VQLatentActionWorldModel],
    droid_pack_path: Path,
    droid_records: Dict[str, Dict[str, Any]],
    droid_train_ids: Sequence[str],
    droid_val_ids: Sequence[str],
    stride_k: int,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-shot transfer linear probe on real Franka DROID actions.
    Loads `lanes=["action"]` ONLY here at eval time!"""
    reader = WPackReader(droid_pack_path, use_mmap=True)
    droid_actions: Dict[str, np.ndarray] = {}
    for eid in list(droid_train_ids) + list(droid_val_ids):
        if eid not in droid_records:
            continue
        ep_act = reader.load_episode(eid, lanes=["action"])
        if "ctrl" in ep_act.actions:
            a = np.asarray(ep_act.actions["ctrl"].data, dtype=np.float32)
        elif ep_act.actions:
            a = np.asarray(next(iter(ep_act.actions.values())).data, dtype=np.float32)
        else:
            continue
        if a.ndim == 1:
            a = a[:, None]
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        droid_actions[eid] = a
    reader.close()

    # Build target mean action over [t, t+k)
    def _target_y(eid: str) -> np.ndarray:
        a = droid_actions[eid]
        T = min(droid_records[eid]["T"], a.shape[0])
        ys = [np.mean(a[t : t + stride_k], axis=0) for t in range(T - stride_k)]
        return np.stack(ys, axis=0)

    valid_tr = [e for e in droid_train_ids if e in droid_actions and min(droid_records[e]["T"], droid_actions[e].shape[0]) > stride_k]
    valid_va = [e for e in droid_val_ids if e in droid_actions and min(droid_records[e]["T"], droid_actions[e].shape[0]) > stride_k]
    if not valid_tr or not valid_va:
        return {"error": "insufficient_droid_episodes"}

    Y_tr = np.concatenate([_target_y(e) for e in valid_tr], axis=0)
    Y_va_by_ep = {e: _target_y(e) for e in valid_va}

    results: Dict[str, Any] = {}

    # 1. Visual-Only baseline (z_t only, no future frame / no latent action)
    Xtr_vis = np.concatenate(
        [((droid_records[e]["feats"][: min(droid_records[e]["T"], droid_actions[e].shape[0]) - stride_k] - feat_mean) / feat_std) for e in valid_tr],
        axis=0,
    )
    Xva_vis = {
        e: ((droid_records[e]["feats"][: min(droid_records[e]["T"], droid_actions[e].shape[0]) - stride_k] - feat_mean) / feat_std)
        for e in valid_va
    }
    results["visual_only"] = _fit_ridge_and_eval(Xtr_vis, Y_tr, Xva_vis, Y_va_by_ep)

    # 2. Each trained VQ-LAM arm + Random-Codebook control
    for name, mdl in models.items():
        mdl.eval()
        Xtr_list: List[np.ndarray] = []
        for e in valid_tr:
            T = min(droid_records[e]["T"], droid_actions[e].shape[0])
            f = (droid_records[e]["feats"][:T] - feat_mean) / feat_std
            zt = torch.from_numpy(f[:-stride_k]).to(device)
            zn = torch.from_numpy(f[stride_k:]).to(device)
            eq, _, _, _ = mdl.encode_latent_action(zt, zn, update_ema=False)
            Xtr_list.append(eq.float().cpu().numpy())
        Xtr = np.concatenate(Xtr_list, axis=0)

        Xva_by_ep: Dict[str, np.ndarray] = {}
        for e in valid_va:
            T = min(droid_records[e]["T"], droid_actions[e].shape[0])
            f = (droid_records[e]["feats"][:T] - feat_mean) / feat_std
            zt = torch.from_numpy(f[:-stride_k]).to(device)
            zn = torch.from_numpy(f[stride_k:]).to(device)
            eq, _, _, _ = mdl.encode_latent_action(zt, zn, update_ema=False)
            Xva_by_ep[e] = eq.float().cpu().numpy()

        results[name] = _fit_ridge_and_eval(Xtr, Y_tr, Xva_by_ep, Y_va_by_ep)

    return results


# ============================================================
# Unsupervised Shot / Event Boundary Discovery (E3.G5)
# ============================================================


def _boundary_f1(pred_times: Sequence[float], gt_times: Sequence[float], tol_s: float = 1.0) -> float:
    """One-to-one greedy ±tol_s tolerance Boundary F1."""
    if len(gt_times) == 0 and len(pred_times) == 0:
        return 1.0
    if len(gt_times) == 0 or len(pred_times) == 0:
        return 0.0
    used_gt: set[int] = set()
    tp = 0
    for pt in sorted(pred_times):
        best_j = -1
        best_d = tol_s + 1.0
        for j, gt in enumerate(gt_times):
            if j in used_gt:
                continue
            d = abs(pt - gt)
            if d <= tol_s and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_gt.add(best_j)
            tp += 1
    prec = tp / float(len(pred_times))
    rec = tp / float(len(gt_times))
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def detect_shot_boundaries_from_latents(
    e_q: np.ndarray,
    entropy: np.ndarray,
    fps: float,
    min_gap_s: float = 1.0,
) -> Tuple[List[float], List[int]]:
    """Detect unsupervised shot boundaries from latent-action transition novelty
    (||e_{q_t} - e_{q_{t-1}}||_2 + codebook entropy peaks)."""
    T_eff = e_q.shape[0]
    if T_eff < 4:
        return [], []
    trans = np.linalg.norm(e_q[1:] - e_q[:-1], axis=-1)  # [T_eff - 1]
    ent_mid = entropy[1:]
    t_z = (trans - float(np.mean(trans))) / max(float(np.std(trans)), 1e-6)
    e_z = (ent_mid - float(np.mean(ent_mid))) / max(float(np.std(ent_mid)), 1e-6)
    novelty = t_z + 0.35 * e_z

    thr = float(np.mean(novelty)) + 1.15 * float(np.std(novelty))
    min_gap = max(int(round(min_gap_s * fps)), 2)
    idxs: List[int] = []
    for i in range(len(novelty)):
        if novelty[i] >= thr:
            lo = max(0, i - 2)
            hi = min(len(novelty), i + 3)
            if novelty[i] >= float(np.max(novelty[lo:hi])) - 1e-7:
                if not idxs or (i + 1 - idxs[-1]) >= min_gap:
                    idxs.append(i + 1)
    return [float(idx) / max(fps, 1.0) for idx in idxs], idxs


@torch.no_grad()
def evaluate_shot_boundary_discovery(
    *,
    model: VQLatentActionWorldModel,
    tiktok_records: Dict[str, Dict[str, Any]],
    val_ep_ids: Sequence[str],
    stride_k: int,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate ±1.0s tolerance Boundary F1 vs Uniform and Random boundary baselines."""
    model.eval()
    rng = np.random.default_rng(seed)
    ep_order: List[str] = []
    f1_model: List[float] = []
    f1_uniform: List[float] = []
    f1_random: List[float] = []

    for eid in sorted(val_ep_ids):
        rec = tiktok_records.get(eid)
        if rec is None or rec["T"] <= stride_k + 4:
            continue
        gt_times = rec.get("gt_shot_times_s", [])
        if len(gt_times) == 0:
            # Skip single-shot clips with 0 ground-truth cuts so F1 measures true boundary recall/precision
            continue
        T = int(rec["T"])
        fps = float(rec["fps"])
        dur_s = float(T) / max(fps, 1.0)
        f = (rec["feats"] - feat_mean) / feat_std
        zt = torch.from_numpy(f[:-stride_k]).to(device)
        zn = torch.from_numpy(f[stride_k:]).to(device)
        eq, _, _, ent = model.encode_latent_action(zt, zn, update_ema=False)

        pred_times, _ = detect_shot_boundaries_from_latents(
            eq.float().cpu().numpy(), ent.float().cpu().numpy(), fps=fps
        )
        n_pred = max(len(pred_times), 1)
        # Uniform baseline: n_pred evenly spaced interior timestamps
        unif_times = [dur_s * (k + 1) / float(n_pred + 1) for k in range(n_pred)]
        # Random baseline: average over 20 random placements
        rand_f1s = [
            _boundary_f1(sorted(rng.uniform(0.2, max(dur_s - 0.2, 0.3), size=n_pred).tolist()), gt_times, tol_s=1.0)
            for _ in range(20)
        ]

        ep_order.append(eid)
        f1_model.append(_boundary_f1(pred_times, gt_times, tol_s=1.0))
        f1_uniform.append(_boundary_f1(unif_times, gt_times, tol_s=1.0))
        f1_random.append(float(np.mean(rand_f1s)))

    return {
        "ep_order": ep_order,
        "episodes_with_gt_cuts": len(ep_order),
        "ep_f1_model": np.array(f1_model, dtype=np.float64),
        "ep_f1_uniform": np.array(f1_uniform, dtype=np.float64),
        "ep_f1_random": np.array(f1_random, dtype=np.float64),
        "f1_model_mean": float(np.mean(f1_model)) if f1_model else 0.0,
        "f1_uniform_mean": float(np.mean(f1_uniform)) if f1_uniform else 0.0,
        "f1_random_mean": float(np.mean(f1_random)) if f1_random else 0.0,
    }


# ============================================================
# Derived Overlay Emission & Verification (E3.G6 / G0.3)
# ============================================================


@torch.no_grad()
def emit_and_verify_lam_overlays(
    *,
    model: VQLatentActionWorldModel,
    pack_path: Path,
    records: Dict[str, Dict[str, Any]],
    ep_ids: Sequence[str],
    domain_tag: str,
    stride_k: int,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Emit sealed v0.2 Derived Overlays (`vq_latent_actions`) with:
    - `wshard.set_latent_actions(...)` (`omen/latent_action/vq_lam_v1`,
      `omen/latent_action_codebook/vq_lam_v1`)
    - `action/latent` (`i32[T]`)
    - `event/shots` (`EventTrack` with relative int64 ns segments)
    - `uncert/latent_action/vq_lam_v1/entropy` (`f32[T]`)
    Verifies `verify_links=True`, `ep.active_events("shots")`, and 1-byte parent tamper rejection."""
    model.eval()
    ov_dir = out_dir / "overlays" / domain_tag
    ov_dir.mkdir(parents=True, exist_ok=True)
    tmp_base_dir = Path(tempfile.mkdtemp(prefix=f"lam_base_{domain_tag}_"))
    reader = WPackReader(pack_path, use_mmap=True)

    total_ov_bytes = 0
    total_base_bytes = 0
    verified_count = 0
    active_events_ok = 0
    tamper_rejected = False
    ov_records: List[Dict[str, Any]] = []

    try:
        for idx_ep, ep_id in enumerate(ep_ids):
            rec = records.get(ep_id)
            if rec is None:
                continue
            T = int(rec["T"])
            fps = float(rec["fps"])
            dt_ns = int(round(1e9 / max(fps, 1.0)))

            raw_base = reader.read_raw_wshard(ep_id)
            base_path = tmp_base_dir / f"{ep_id}.wshard"
            base_path.write_bytes(raw_base)
            base_id_hex = verify_identity(base_path)
            base_size = len(raw_base)
            total_base_bytes += base_size

            f = (rec["feats"] - feat_mean) / feat_std
            # Pad tail by repeating final valid transition so length matches T exactly
            zt = torch.from_numpy(f[:-stride_k]).to(device)
            zn = torch.from_numpy(f[stride_k:]).to(device)
            eq_t, q_t, _, ent_t = model.encode_latent_action(zt, zn, update_ema=False)

            eq_np = eq_t.float().cpu().numpy()
            q_np = q_t.cpu().numpy().astype(np.int32)
            ent_np = ent_t.float().cpu().numpy().astype(np.float32)

            eq_full = np.zeros((T, model.code_dim), dtype=np.float32)
            q_full = np.zeros((T,), dtype=np.int32)
            ent_full = np.zeros((T,), dtype=np.float32)
            n_eff = eq_np.shape[0]
            eq_full[:n_eff] = eq_np
            eq_full[n_eff:] = eq_np[-1]
            q_full[:n_eff] = q_np
            q_full[n_eff:] = q_np[-1]
            ent_full[:n_eff] = ent_np
            ent_full[n_eff:] = ent_np[-1]

            _, cut_frames = detect_shot_boundaries_from_latents(eq_np, ent_np, fps=fps)
            bounds = [0] + [c for c in cut_frames if 0 < c < T] + [T]
            # Anchor segment timestamps to actual rebased ep.timestamps_ns for VFR clips
            # (strictly relative ns within [-2^53+1, 2^53-1] per W-SHARD spec)
            rel_ts_ns = rec.get("rel_timestamps_ns")
            use_rel_ts = rel_ts_ns is not None and len(rel_ts_ns) >= T
            segments: List[EventSegment] = []
            for s_i in range(len(bounds) - 1):
                a_f, b_f = bounds[s_i], bounds[s_i + 1]
                if use_rel_ts:
                    start_ns = int(rel_ts_ns[min(a_f, T - 1)])
                    if b_f < T:
                        end_ns = int(max(int(rel_ts_ns[b_f]), start_ns + 1))
                    else:
                        end_ns = int(max(int(rel_ts_ns[T - 1]) + dt_ns, start_ns + 1))
                else:
                    start_ns = int(a_f * dt_ns)
                    end_ns = int(max(b_f * dt_ns, start_ns + 1))
                top_code = int(np.bincount(q_full[a_f:b_f]).argmax()) if b_f > a_f else 0
                segments.append(
                    EventSegment(
                        start_ns=start_ns,
                        end_ns=end_ns,
                        label=f"shot_{s_i}",
                        meta={"dominant_code": top_code, "provenance": "AUTH_MODEL_SYNTH|EPI_ESTIMATED"},
                    )
                )

            ov_ep = Episode(id=ep_id, env_id=f"vq-lam-{domain_tag}", length=T)
            # Compact FLOAT16 projection (ov_dim<=32) keeps overlay <= 0.06x base TikTok .wshard
            # while codebook_indices + vq_lam_arm_c.pt preserve full 128D embeddings losslessly.
            ov_dim = min(32, model.code_dim)
            set_latent_actions(
                ov_ep,
                "vq_lam_v1",
                embeddings=Channel(
                    name="omen/latent_action/vq_lam_v1",
                    dtype=DType.FLOAT16,
                    shape=[ov_dim],
                    data=eq_full[:, :ov_dim].astype(np.float16),
                ),
                codebook_indices=Channel(
                    name="omen/latent_action_codebook/vq_lam_v1",
                    dtype=DType.INT32,
                    shape=[],
                    data=q_full,
                ),
            )
            ov_ep.actions["latent"] = Channel(
                name="action/latent",
                dtype=DType.INT32,
                shape=[],
                data=q_full,
            )
            ov_ep.events["shots"] = EventTrack(name="shots", segments=segments)
            ov_ep.uncerts["latent_action"] = {
                "vq_lam_v1": {
                    "entropy": Channel(
                        name="uncert/latent_action/vq_lam_v1/entropy",
                        dtype=DType.FLOAT16,
                        shape=[],
                        data=ent_full.astype(np.float16),
                    )
                }
            }

            ov_path = ov_dir / f"{ep_id}.vq_lam.overlay.wshard"
            ov_identity = save_overlay(
                ov_ep,
                ov_path,
                parent_path=base_path,
                overlay_kind="vq_latent_actions",
                compression=CompressionType.ZSTD,
            )
            ov_size = ov_path.stat().st_size
            total_ov_bytes += ov_size

            # Round-trip verify with verify_links=True + active_events("shots")
            merged = load_wshard(base_path, overlays=[ov_path], verify_links=True)
            assert get_latent_actions(merged, "vq_lam_v1") is not None
            assert get_latent_codebook(merged, "vq_lam_v1") is not None
            assert "latent" in merged.actions
            assert "shots" in merged.events
            # Query active_events via canonical ep.active_events("shots")
            if (
                merged.timestamps_ns is not None
                and len(merged.timestamps_ns) == T
                and not merged.timebase.epoch_ns_str
                and int(merged.timestamps_ns[0]) > 0
            ):
                query_ts = merged.timestamps_ns - merged.timestamps_ns[0]
                active = merged.active_events("shots", timestamps_ns=query_ts)
            else:
                active = merged.active_events("shots")
            if len(active) == T and any(len(a) > 0 for a in active):
                active_events_ok += 1
            verified_count += 1

            # Negative control: 1-byte parent tamper MUST fail closed
            if idx_ep == 0:
                tampered_base = tmp_base_dir / f"{ep_id}.tampered.wshard"
                ba = bytearray(raw_base)
                ba[max(len(ba) - 64, len(ba) // 2)] ^= 0x01
                tampered_base.write_bytes(bytes(ba))
                try:
                    load_wshard(tampered_base, overlays=[ov_path], verify_links=True)
                    tamper_rejected = False
                except OverlayLinkError:
                    tamper_rejected = True

            ov_records.append(
                {
                    "episode_id": ep_id,
                    "domain": domain_tag,
                    "parent_identity": base_id_hex,
                    "overlay_identity": ov_identity,
                    "overlay_path": str(ov_path),
                    "overlay_bytes": ov_size,
                    "base_bytes": base_size,
                    "shot_segments": len(segments),
                }
            )
    finally:
        reader.close()
        shutil.rmtree(tmp_base_dir, ignore_errors=True)

    ratio = total_ov_bytes / max(total_base_bytes, 1)
    return {
        "domain": domain_tag,
        "overlay_count": len(ov_records),
        "verified_count": verified_count,
        "active_events_ok": active_events_ok,
        "parent_tamper_rejected": tamper_rejected,
        "overlay_bytes": total_ov_bytes,
        "full_copy_bytes": total_base_bytes,
        "size_ratio": round(ratio, 6),
        "dedup_factor": round(total_base_bytes / max(total_ov_bytes, 1), 2),
        "records": ov_records,
    }


# ============================================================
# Main CLI Pipeline
# ============================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Example 3: VQ Latent Action World Model + DataComp-VLM 3-Arm Benchmark"
    )
    p.add_argument("--smoke", action="store_true", help="Fast CPU-only synthetic smoke test (<15s)")
    p.add_argument("--tiktok-pack", type=Path, default=None)
    p.add_argument("--tiktok-qa-json", type=Path, default=None)
    p.add_argument("--tiktok-quarantine-json", type=Path, default=None)
    p.add_argument("--droid-pack", type=Path, default=None)
    p.add_argument("--droid-quarantine-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("out_vq_lam"))
    p.add_argument("--statepage-dir", type=Path, default=None)
    p.add_argument("--steps", type=int, default=2500, help="Matched steps across all 3 DCVLM arms + controls")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-codes", type=int, default=64)
    p.add_argument("--code-dim", type=int, default=128)
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    p.add_argument("--max-tiktok-eps", type=int, default=0, help="0 = all episodes")
    p.add_argument("--max-droid-eps", type=int, default=500, help="Subset of DROID for Arm C mix + probe")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prereg-path", type=Path, default=PREREG_DEFAULT_PATH)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t_wall0 = time.perf_counter()
    _seed_everything(args.seed)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    statepage_dir = (args.statepage_dir or (out_dir / "cwsp_cache")).resolve()
    statepage_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        device = torch.device("cpu")
        use_bf16 = False
        steps = min(args.steps, 60)
        batch_size = min(args.batch_size, 32)
        num_codes = int(args.num_codes)
        code_dim = 64
        hidden_dim = 128
        stride_k = 3
        overlay_tt_n = 2
        overlay_dr_n = 2
        n_boot = 1000
        if args.tiktok_pack is None or args.droid_pack is None:
            tiktok_pack, tiktok_quar_path, droid_pack = build_smoke_tiktok_and_droid(
                out_dir / "smoke_corpora"
            )
        else:
            tiktok_pack = args.tiktok_pack.resolve()
            tiktok_quar_path = args.tiktok_quarantine_json
            droid_pack = args.droid_pack.resolve()
    else:
        device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        steps = int(args.steps)
        batch_size = int(args.batch_size)
        num_codes = int(args.num_codes)
        code_dim = int(args.code_dim)
        hidden_dim = 384
        stride_k = int(args.frame_stride)
        overlay_tt_n = 10
        overlay_dr_n = 5
        n_boot = 10000
        if args.tiktok_pack is None or args.droid_pack is None:
            raise ValueError("--tiktok-pack and --droid-pack are required when not using --smoke")
        tiktok_pack = args.tiktok_pack.resolve()
        tiktok_quar_path = args.tiktok_quarantine_json
        droid_pack = args.droid_pack.resolve()

    # Verify .wpack integrity (G0.1)
    tt_reader = WPackReader(tiktok_pack, use_mmap=True)
    tt_verify_errs = tt_reader.verify()
    tt_pack_identity = tt_reader.pack_identity
    tt_all_ids = tt_reader.episode_ids()
    tt_reader.close()

    dr_reader = WPackReader(droid_pack, use_mmap=True)
    dr_verify_errs = dr_reader.verify()
    dr_pack_identity = dr_reader.pack_identity
    dr_all_ids = dr_reader.episode_ids()
    dr_reader.close()

    if not args.smoke and args.max_tiktok_eps > 0:
        tt_all_ids = tt_all_ids[: args.max_tiktok_eps]
    if not args.smoke and args.max_droid_eps > 0:
        dr_all_ids = dr_all_ids[: args.max_droid_eps]

    # Parse TikTok & DROID quarantine JSONs (G0.2)
    def _parse_quarantine(qpath: Optional[Path]) -> Tuple[set[str], str, bool]:
        q_ids: set[str] = set()
        q_cid = ""
        if qpath is None or not Path(qpath).exists():
            return q_ids, q_cid, False
        qdoc = json.loads(Path(qpath).read_text())
        for item in qdoc.get("entries", qdoc.get("quarantined", qdoc.get("episodes", []))):
            if isinstance(item, str):
                q_ids.add(item)
            elif isinstance(item, dict) and "episode_id" in item:
                q_ids.add(str(item["episode_id"]))
        qframe = cowrie.encode_json(
            qdoc, authority=cowrie.AUTH_VERIFIED_TOOL, epistemic=cowrie.EPI_OBSERVED
        )
        q_cid = cowrie.verify_frame(qframe)["cid"].hex()
        return q_ids, q_cid, True

    tt_quarantined, qa_cid_hex, tt_qa_loaded = _parse_quarantine(tiktok_quar_path)
    dr_quarantined, dr_qa_cid_hex, dr_qa_loaded = _parse_quarantine(args.droid_quarantine_json)

    # Exclude quarantined DROID episodes from Arm C training & linear probe (G0.2)
    dr_usable_ids = [e for e in dr_all_ids if e not in dr_quarantined]
    if len(dr_usable_ids) < 2:
        raise RuntimeError(
            f"G0.2 DROID quarantine left too few usable episodes ({len(dr_usable_ids)}/{len(dr_all_ids)})"
        )

    # Deterministic episode-level splits (zero leakage)
    tt_train_raw, tt_val_all = deterministic_episode_split(tt_all_ids, val_frac=0.10)
    dr_train_ids, dr_val_ids = deterministic_episode_split(dr_usable_ids, val_frac=0.20)

    # Load frozen visual backbone (DINOv2-ViT-S/14 on H100, tiny CNN in --smoke)
    encoder, feat_dim, img_size, backbone_tag, backbone_sha64 = load_frozen_vision_encoder(
        args.backbone, args.smoke, device
    )

    prereg_path = args.prereg_path if args.prereg_path.exists() else None
    instrument = get_instrument_metadata(prereg_path=prereg_path)

    run_config = {
        "pipeline": "vq-lam",
        "smoke": bool(args.smoke),
        "tiktok_pack_identity": tt_pack_identity,
        "droid_pack_identity": dr_pack_identity,
        "unsupervised_lanes": UNSUPERVISED_LANES,
        "backbone_tag": backbone_tag,
        "backbone_sha64": backbone_sha64,
        "feat_dim": feat_dim,
        "num_codes": num_codes,
        "code_dim": code_dim,
        "hidden_dim": hidden_dim,
        "frame_stride": stride_k,
        "steps": steps,
        "batch_size": batch_size,
        "lr": float(args.lr),
        "arm_c_droid_mix_frac": 0.30,
        "seed": int(args.seed),
    }
    ledger = CowrieRunLedger(out_dir, "vq-lam", run_config)

    # 1. Hard Lane-Isolation Proof + Cowrie 0x84 Taint Membrane (E3.G1)
    loader_isolation_doc = {
        "schema": "wshard.vq_lam.lane_isolation.v1",
        "unsupervised_lanes": UNSUPERVISED_LANES,
        "action_lane_excluded": True,
        "event_lane_excluded": True,
        "tiktok_pack_identity": tt_pack_identity,
        "droid_pack_identity": dr_pack_identity,
    }
    loader_cfg_cid = ledger.log_event(
        "unsupervised_loader_lane_isolation",
        loader_isolation_doc,
        authority=cowrie.AUTH_SYS_POLICY,
        epistemic=cowrie.EPI_OBSERVED,
    )

    # Tag scraped TikTok provenance with Cowrie 0x84 (AUTH_UNTRUSTED_EXT | BIT_TAINTED)
    tainted_auth = cowrie.AUTH_UNTRUSTED_EXT | cowrie.BIT_TAINTED
    tiktok_prov_frame = cowrie.encode_json(
        {
            "source": "Shofo/shofo-tiktok-general-small",
            "pack_identity": tt_pack_identity,
            "episodes_total": len(tt_all_ids),
            "trust_class": "untrusted_external_web_video",
        },
        authority=tainted_auth,
        epistemic=cowrie.EPI_OBSERVED,
    )
    tiktok_prov_info = cowrie.verify_frame(tiktok_prov_frame)
    tiktok_meta_auth = int(tiktok_prov_info["authority"])
    tiktok_taint_verified = bool(
        tiktok_meta_auth == 0x84 and cowrie.is_tainted(tiktok_meta_auth)
    )
    ledger.log_event(
        "tiktok_provenance_tainted",
        {
            "source": "Shofo/shofo-tiktok-general-small",
            "authority_hex": hex(tiktok_meta_auth),
            "is_tainted": tiktok_taint_verified,
            "frame_cid": tiktok_prov_info["cid"].hex(),
        },
        authority=cowrie.AUTH_UNTRUSTED_EXT,
        epistemic=cowrie.EPI_OBSERVED,
        taint=True,
    )

    # 2. Extract Frozen Visual Features into 16 KB Cowrie CWSP StatePages (lanes=["signal","time"] ONLY!)
    print(f"[vq-lam] Extracting frozen {backbone_tag} features -> 16 KB CWSP StatePages...", flush=True)
    tt_records, tt_cwsp_stats = extract_and_cache_cwsp_features(
        pack_path=tiktok_pack,
        ep_ids=tt_all_ids,
        preferred_cam="video",
        encoder=encoder,
        feat_dim=feat_dim,
        img_size=img_size,
        model_sha64=backbone_sha64,
        cache_dir=statepage_dir / "tiktok",
        device=device,
        use_bf16=use_bf16,
        compute_gt_shots_for=set(tt_val_all),
        verify_lane_isolation=True,
    )
    dr_records, dr_cwsp_stats = extract_and_cache_cwsp_features(
        pack_path=droid_pack,
        ep_ids=dr_all_ids,
        preferred_cam="exterior_1_left",
        encoder=encoder,
        feat_dim=feat_dim,
        img_size=img_size,
        model_sha64=backbone_sha64,
        cache_dir=statepage_dir / "droid",
        device=device,
        use_bf16=use_bf16,
        compute_gt_shots_for=None,
        verify_lane_isolation=True,
    )
    # Free vision encoder VRAM before training VQ-LAM arms
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lane_isolation_clean = bool(
        tt_cwsp_stats["action_lane_violations"] == 0
        and tt_cwsp_stats["event_lane_violations"] == 0
        and dr_cwsp_stats["action_lane_violations"] == 0
        and dr_cwsp_stats["event_lane_violations"] == 0
    )
    ledger.log_event(
        "cwsp_feature_extraction",
        {
            "tiktok": tt_cwsp_stats,
            "droid": dr_cwsp_stats,
            "lane_isolation_clean": lane_isolation_clean,
        },
    )

    # Curate TikTok splits: exclude wshard qa quarantined + is_ai_generated
    tt_ai_gen_ids = {eid for eid, rec in tt_records.items() if rec["is_ai_generated"]}
    tt_excluded = tt_quarantined | tt_ai_gen_ids

    tt_train_arm_a = [e for e in tt_train_raw if e in tt_records]
    tt_train_arm_b = [e for e in tt_train_raw if e in tt_records and e not in tt_excluded]
    if len(tt_train_arm_b) < 2:
        raise RuntimeError(
            f"G0.2 TikTok quarantine left too few clean Arm B episodes ({len(tt_train_arm_b)}/{len(tt_train_arm_a)}); "
            "refusing to silently re-admit quarantined episodes."
        )
    tt_val_clean = [e for e in tt_val_all if e in tt_records and e not in tt_excluded]
    if len(tt_val_clean) < 1:
        raise RuntimeError(
            f"G0.2 TikTok quarantine left 0 clean val episodes ({len(tt_val_clean)}/{len(tt_val_all)})"
        )

    dr_train_avail = [e for e in dr_train_ids if e in dr_records and e not in dr_quarantined]
    dr_val_avail = [e for e in dr_val_ids if e in dr_records and e not in dr_quarantined]

    gate_G0_2_pass = bool(
        tt_qa_loaded
        and all(e not in tt_quarantined for e in tt_train_arm_b)
        and all(e not in tt_quarantined for e in tt_val_clean)
        and all(e not in dr_quarantined for e in dr_train_avail)
        and all(e not in dr_quarantined for e in dr_val_avail)
        and (args.droid_quarantine_json is None or dr_qa_loaded)
    )

    # Train-only feature normalization (computed from Arm B curated TikTok train set)
    tr_stack = np.concatenate([tt_records[e]["feats"] for e in tt_train_arm_b], axis=0)
    feat_mean = np.mean(tr_stack, axis=0, keepdims=True).astype(np.float32)
    feat_std = np.maximum(np.std(tr_stack, axis=0, keepdims=True), 1e-4).astype(np.float32)

    pairs_arm_a = _build_pair_arrays(tt_records, tt_train_arm_a, stride_k, feat_mean, feat_std)
    pairs_arm_b = _build_pair_arrays(tt_records, tt_train_arm_b, stride_k, feat_mean, feat_std)
    pairs_droid_tr = _build_pair_arrays(dr_records, dr_train_avail, stride_k, feat_mean, feat_std)

    # 3. Train DataComp-VLM 3 Arms + 2 Negative Controls (ALL strictly matched steps & seed!)
    arm_models: Dict[str, VQLatentActionWorldModel] = {}
    train_logs: Dict[str, Any] = {}

    # Arm A: Raw Unfiltered TikTok
    _seed_everything(args.seed)
    m_arm_a = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="vq_lam"
    )
    train_logs["arm_a_raw_tiktok"] = train_vq_lam_arm(
        arm_name="arm_a_raw_tiktok",
        model=m_arm_a,
        primary_pairs=pairs_arm_a,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )
    arm_models["arm_a_raw_tiktok"] = m_arm_a

    # Arm B: wshard qa-Curated TikTok
    _seed_everything(args.seed)
    m_arm_b = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="vq_lam"
    )
    train_logs["arm_b_curated_tiktok"] = train_vq_lam_arm(
        arm_name="arm_b_curated_tiktok",
        model=m_arm_b,
        primary_pairs=pairs_arm_b,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )
    arm_models["arm_b_curated_tiktok"] = m_arm_b

    # Arm C: 70% Curated TikTok + 30% Real-Robot DROID (video-only lanes=["signal","time"])
    _seed_everything(args.seed)
    m_arm_c = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="vq_lam"
    )
    train_logs["arm_c_curated_plus_droid"] = train_vq_lam_arm(
        arm_name="arm_c_curated_plus_droid",
        model=m_arm_c,
        primary_pairs=pairs_arm_b,
        secondary_pairs=pairs_droid_tr,
        secondary_frac=0.30,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )
    arm_models["arm_c_curated_plus_droid"] = m_arm_c

    # Control 1: No-Action (z=0) FDM baseline
    _seed_everything(args.seed)
    m_no_act = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="no_action"
    )
    train_logs["ctrl_no_action"] = train_vq_lam_arm(
        arm_name="ctrl_no_action",
        model=m_no_act,
        primary_pairs=pairs_arm_b,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )
    arm_models["ctrl_no_action"] = m_no_act

    # Control 2: Random-Codebook negative control (frozen random IDM+VQ, trained FDM)
    _seed_everything(args.seed)
    m_rand_cb = VQLatentActionWorldModel(
        feat_dim=feat_dim, num_codes=num_codes, code_dim=code_dim, hidden_dim=hidden_dim, mode="random_codebook"
    )
    train_logs["ctrl_random_codebook"] = train_vq_lam_arm(
        arm_name="ctrl_random_codebook",
        model=m_rand_cb,
        primary_pairs=pairs_arm_b,
        steps=steps,
        batch_size=batch_size,
        lr=args.lr,
        device=device,
        use_bf16=use_bf16,
        seed=args.seed,
    )
    arm_models["ctrl_random_codebook"] = m_rand_cb

    ckpt_path = out_dir / "vq_lam_arm_c.pt"
    torch.save(
        {
            "arm_a": m_arm_a.state_dict(),
            "arm_b": m_arm_b.state_dict(),
            "arm_c": m_arm_c.state_dict(),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "config": run_config,
        },
        ckpt_path,
    )
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ledger.log_event("train_complete_all_arms", {**train_logs, "checkpoint_sha256": ckpt_sha256})

    # 4. Held-Out Evaluation across ALL Arms & Negative Controls
    print(f"[vq-lam] Evaluating FDM, codebook health, DROID probe, and shot boundaries...", flush=True)
    fdm_eval: Dict[str, Dict[str, Any]] = {}
    for name, mdl in arm_models.items():
        fdm_eval[name] = eval_fdm_and_codebook(
            model=mdl,
            records=tt_records,
            val_ep_ids=tt_val_clean,
            stride_k=stride_k,
            feat_mean=feat_mean,
            feat_std=feat_std,
            device=device,
        )

    # Paired 90% Bootstrap CIs on Held-Out TikTok FDM
    ci_b_vs_noact = paired_bootstrap_ci(
        fdm_eval["arm_b_curated_tiktok"]["ep_mse"],
        fdm_eval["ctrl_no_action"]["ep_mse"],
        n_resamples=n_boot,
        alpha=0.10,
        seed=args.seed,
        mode="diff",
    )
    ci_b_vs_rand = paired_bootstrap_ci(
        fdm_eval["arm_b_curated_tiktok"]["ep_mse"],
        fdm_eval["ctrl_random_codebook"]["ep_mse"],
        n_resamples=n_boot,
        alpha=0.10,
        seed=args.seed,
        mode="diff",
    )
    ci_c_vs_noact = paired_bootstrap_ci(
        fdm_eval["arm_c_curated_plus_droid"]["ep_mse"],
        fdm_eval["ctrl_no_action"]["ep_mse"],
        n_resamples=n_boot,
        alpha=0.10,
        seed=args.seed,
        mode="diff",
    )
    ci_c_vs_rand = paired_bootstrap_ci(
        fdm_eval["arm_c_curated_plus_droid"]["ep_mse"],
        fdm_eval["ctrl_random_codebook"]["ep_mse"],
        n_resamples=n_boot,
        alpha=0.10,
        seed=args.seed,
        mode="diff",
    )
    ci_b_vs_a_fdm = paired_bootstrap_ci(
        fdm_eval["arm_b_curated_tiktok"]["ep_mse"],
        fdm_eval["arm_a_raw_tiktok"]["ep_mse"],
        n_resamples=n_boot,
        alpha=0.10,
        seed=args.seed,
        mode="diff",
    )
    ci_c_vs_b_fdm = paired_bootstrap_ci(
        fdm_eval["arm_c_curated_plus_droid"]["ep_mse"],
        fdm_eval["arm_b_curated_tiktok"]["ep_mse"],
        n_resamples=n_boot,
        alpha=0.10,
        seed=args.seed,
        mode="diff",
    )

    # Zero-shot DROID Franka 8D action linear probe (loads lanes=["action"] ONLY here!)
    ledger.log_event(
        "eval_only_action_probe_load",
        {"droid_pack": str(droid_pack), "lanes": ["action"], "phase": "eval_only_linear_probe"},
    )
    probe_models = {
        "arm_a_raw_tiktok": m_arm_a,
        "arm_b_curated_tiktok": m_arm_b,
        "arm_c_curated_plus_droid": m_arm_c,
        "ctrl_random_codebook": m_rand_cb,
    }
    droid_probe = evaluate_droid_action_linear_probe(
        models=probe_models,
        droid_pack_path=droid_pack,
        droid_records=dr_records,
        droid_train_ids=dr_train_avail,
        droid_val_ids=dr_val_avail,
        stride_k=stride_k,
        feat_mean=feat_mean,
        feat_std=feat_std,
        device=device,
    )
    probe_ci: Dict[str, Any] = {}
    if "arm_c_curated_plus_droid" in droid_probe and "arm_b_curated_tiktok" in droid_probe:
        probe_ci["arm_c_vs_arm_b_r2_diff"] = paired_bootstrap_ci(
            droid_probe["arm_c_curated_plus_droid"]["ep_r2"],
            droid_probe["arm_b_curated_tiktok"]["ep_r2"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
        probe_ci["arm_c_vs_arm_a_r2_diff"] = paired_bootstrap_ci(
            droid_probe["arm_c_curated_plus_droid"]["ep_r2"],
            droid_probe["arm_a_raw_tiktok"]["ep_r2"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
        probe_ci["arm_c_vs_random_r2_diff"] = paired_bootstrap_ci(
            droid_probe["arm_c_curated_plus_droid"]["ep_r2"],
            droid_probe["ctrl_random_codebook"]["ep_r2"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
        probe_ci["arm_c_vs_visual_only_r2_diff"] = paired_bootstrap_ci(
            droid_probe["arm_c_curated_plus_droid"]["ep_r2"],
            droid_probe["visual_only"]["ep_r2"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )

    # Unsupervised Shot/Event Boundary Discovery (E3.G5) using Arm C (primary curated+mixed model)
    shot_eval = evaluate_shot_boundary_discovery(
        model=m_arm_c,
        tiktok_records=tt_records,
        val_ep_ids=tt_val_clean,
        stride_k=stride_k,
        feat_mean=feat_mean,
        feat_std=feat_std,
        device=device,
        seed=args.seed,
    )
    if shot_eval["episodes_with_gt_cuts"] >= 2:
        ci_shot_vs_unif = paired_bootstrap_ci(
            shot_eval["ep_f1_model"],
            shot_eval["ep_f1_uniform"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
        ci_shot_vs_rand = paired_bootstrap_ci(
            shot_eval["ep_f1_model"],
            shot_eval["ep_f1_random"],
            n_resamples=n_boot,
            alpha=0.10,
            seed=args.seed,
            mode="diff",
        )
    else:
        ci_shot_vs_unif = {"mean": shot_eval["f1_model_mean"] - shot_eval["f1_uniform_mean"], "ci_lo": 0.0, "ci_hi": 0.0}
        ci_shot_vs_rand = {"mean": shot_eval["f1_model_mean"] - shot_eval["f1_random_mean"], "ci_lo": 0.0, "ci_hi": 0.0}

    # 5. Derived Overlays (10 held-out TikTok + 5 held-out DROID) & Synthetic Provenance (E3.G6)
    tt_ov_ids = tt_val_clean[: min(overlay_tt_n, len(tt_val_clean))]
    dr_ov_ids = dr_val_avail[: min(overlay_dr_n, len(dr_val_avail))]
    print(
        f"[vq-lam] Emitting & verifying overlays ({len(tt_ov_ids)} TikTok + {len(dr_ov_ids)} DROID)...",
        flush=True,
    )
    ov_tiktok = emit_and_verify_lam_overlays(
        model=m_arm_c,
        pack_path=tiktok_pack,
        records=tt_records,
        ep_ids=tt_ov_ids,
        domain_tag="tiktok",
        stride_k=stride_k,
        feat_mean=feat_mean,
        feat_std=feat_std,
        device=device,
        out_dir=out_dir,
    )
    ov_droid = emit_and_verify_lam_overlays(
        model=m_arm_c,
        pack_path=droid_pack,
        records=dr_records,
        ep_ids=dr_ov_ids,
        domain_tag="droid",
        stride_k=stride_k,
        feat_mean=feat_mean,
        feat_std=feat_std,
        device=device,
        out_dir=out_dir,
    )

    # Log synthetic pseudo-action + shot-boundary labels with AUTH_MODEL_SYNTH | EPI_ESTIMATED
    synth_frame = cowrie.encode_json(
        {
            "schema": "wshard.vq_lam.synthetic_overlays.v1",
            "model_id": "vq_lam_v1",
            "tiktok_overlays": ov_tiktok["overlay_count"],
            "droid_overlays": ov_droid["overlay_count"],
            "channels_emitted": [
                "omen/latent_action/vq_lam_v1",
                "omen/latent_action_codebook/vq_lam_v1",
                "action/latent",
                "event/shots",
                "uncert/latent_action/vq_lam_v1/entropy",
            ],
        },
        authority=cowrie.AUTH_MODEL_SYNTH,
        epistemic=cowrie.EPI_ESTIMATED,
    )
    synth_info = cowrie.verify_frame(synth_frame)
    synth_epistemic_verified = bool(
        int(synth_info["authority"]) == cowrie.AUTH_MODEL_SYNTH
        and int(synth_info["epistemic"]) == cowrie.EPI_ESTIMATED
    )
    ledger.log_event(
        "synthetic_labels_emitted",
        {
            "authority": int(synth_info["authority"]),
            "epistemic": int(synth_info["epistemic"]),
            "frame_cid": synth_info["cid"].hex(),
            "tiktok_overlay_count": ov_tiktok["overlay_count"],
            "droid_overlay_count": ov_droid["overlay_count"],
        },
        authority=cowrie.AUTH_MODEL_SYNTH,
        epistemic=cowrie.EPI_ESTIMATED,
    )

    # Gate checks (E3.G1 .. E3.G6)
    _, _, b_noact_ub = _extract_ci_bounds(ci_b_vs_noact)
    _, _, b_rand_ub = _extract_ci_bounds(ci_b_vs_rand)
    _, _, c_noact_ub = _extract_ci_bounds(ci_c_vs_noact)
    _, _, c_rand_ub = _extract_ci_bounds(ci_c_vs_rand)
    _, shot_unif_lb, _ = _extract_ci_bounds(ci_shot_vs_unif)
    _, shot_rand_lb, _ = _extract_ci_bounds(ci_shot_vs_rand)

    gate_E3_G2 = bool(
        fdm_eval["arm_b_curated_tiktok"]["active_codes"] >= (num_codes // 2)
        and fdm_eval["arm_b_curated_tiktok"]["perplexity"] >= 16.0
        and fdm_eval["arm_c_curated_plus_droid"]["active_codes"] >= (num_codes // 2)
        and fdm_eval["arm_c_curated_plus_droid"]["perplexity"] >= 16.0
    )
    arm_b_beats_controls = bool(
        math.isfinite(b_noact_ub) and math.isfinite(b_rand_ub) and b_noact_ub < 0.0 and b_rand_ub < 0.0
    )
    arm_c_beats_controls = bool(
        math.isfinite(c_noact_ub) and math.isfinite(c_rand_ub) and c_noact_ub < 0.0 and c_rand_ub < 0.0
    )
    gate_E3_G3 = bool(arm_b_beats_controls and arm_c_beats_controls)
    gate_E3_G5 = bool(
        math.isfinite(shot_unif_lb) and math.isfinite(shot_rand_lb) and shot_unif_lb > 0.0 and shot_rand_lb > 0.0
    )

    # Explicit E3.G4 check across all 3 DCVLM arms + DROID linear probe + paired 90% CIs
    def _ci_finite(ci: Dict[str, Any]) -> bool:
        try:
            pt, lo, hi = _extract_ci_bounds(ci)
            return math.isfinite(pt) and math.isfinite(lo) and math.isfinite(hi)
        except Exception:
            return False

    dcvlm_arms = ("arm_a_raw_tiktok", "arm_b_curated_tiktok", "arm_c_curated_plus_droid")
    dcvlm_arms_ok = all(
        arm in train_logs
        and int(train_logs[arm].get("steps", 0)) == steps
        and arm in fdm_eval
        and math.isfinite(float(fdm_eval[arm].get("mse_mean", float("nan"))))
        and math.isfinite(float(fdm_eval[arm].get("cos_mean", float("nan"))))
        and len(fdm_eval[arm].get("ep_mse", [])) > 0
        for arm in dcvlm_arms
    )
    probe_required_keys = (*dcvlm_arms, "visual_only", "ctrl_random_codebook")
    droid_probe_ok = (
        "error" not in droid_probe
        and all(
            k in droid_probe
            and isinstance(droid_probe[k], dict)
            and math.isfinite(float(droid_probe[k].get("r2_global", float("nan"))))
            and math.isfinite(float(droid_probe[k].get("mse_global", float("nan"))))
            for k in probe_required_keys
        )
    )
    probe_ci_required = (
        "arm_c_vs_arm_b_r2_diff",
        "arm_c_vs_arm_a_r2_diff",
        "arm_c_vs_random_r2_diff",
        "arm_c_vs_visual_only_r2_diff",
    )
    dcvlm_cis_ok = (
        _ci_finite(ci_b_vs_a_fdm)
        and _ci_finite(ci_c_vs_b_fdm)
        and all(k in probe_ci and _ci_finite(probe_ci[k]) for k in probe_ci_required)
    )
    gate_E3_G4 = bool(dcvlm_arms_ok and droid_probe_ok and dcvlm_cis_ok)

    total_ov_bytes = ov_tiktok["overlay_bytes"] + ov_droid["overlay_bytes"]
    total_base_bytes = ov_tiktok["full_copy_bytes"] + ov_droid["full_copy_bytes"]
    ov_ratio = total_ov_bytes / max(total_base_bytes, 1)
    all_ov_verified = bool(
        ov_tiktok["verified_count"] == len(tt_ov_ids)
        and ov_droid["verified_count"] == len(dr_ov_ids)
        and ov_tiktok["active_events_ok"] == len(tt_ov_ids)
        and ov_droid["active_events_ok"] == len(dr_ov_ids)
        and ov_tiktok["parent_tamper_rejected"]
        and ov_droid["parent_tamper_rejected"]
    )
    gate_E3_G6 = bool(all_ov_verified and ov_ratio <= 0.10)

    # Seal offline-verifiable CWRF EvidenceBundle (G0.4)
    bundle_path = out_dir / "lam_evidence.cwrf"
    cwrf_report = ledger.seal_evidence_bundle(bundle_path)

    gate_E3_G1 = bool(
        lane_isolation_clean
        and tiktok_taint_verified
        and synth_epistemic_verified
        and bool(cwrf_report.get("verify_cli_ok", False))
    )

    wall_sec = time.perf_counter() - t_wall0

    # Strip numpy arrays from JSON payload cleanly
    def _clean_fdm(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray) and k != "ep_order"}

    def _clean_probe(d: Dict[str, Any]) -> Dict[str, Any]:
        out_p: Dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out_p[k] = {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray) and kk != "ep_order"}
            else:
                out_p[k] = v
        return out_p

    receipt = {
        "schema": "omen.wshard_exp_receipt.v1",
        "pipeline": "vq-lam",
        "smoke": bool(args.smoke),
        "git_sha": instrument.get("git_sha", "unknown"),
        "prereg_sha256": instrument.get("prereg_sha256", ""),
        "wshard_version": getattr(wshard, "__version__", "0.2.0"),
        "cowrie_version": getattr(cowrie, "__version__", "1.3.1"),
        "cowrie_config_cid": ledger.config_cid_hex,
        "cowrie_config_alpha": ledger.config_alpha,
        "loader_isolation_cid": loader_cfg_cid,
        "instrument": instrument,
        "dataset": {
            "tiktok_repo_id": "Shofo/shofo-tiktok-general-small" if not args.smoke else "shofo-tiktok-smoke",
            "tiktok_hf_sha": "93625fe8042be012276b2d88fd27860c4ee68200" if not args.smoke else "synthetic-smoke",
            "tiktok_pack_path": str(tiktok_pack),
            "tiktok_pack_identity": tt_pack_identity,
            "tiktok_episodes_total": len(tt_all_ids),
            "tiktok_quarantined": len(tt_quarantined),
            "tiktok_ai_generated": len(tt_ai_gen_ids),
            "tiktok_train_arm_a": len(tt_train_arm_a),
            "tiktok_train_arm_b": len(tt_train_arm_b),
            "tiktok_val_clean": len(tt_val_clean),
            "qa_cid": qa_cid_hex,
            "droid_repo_id": "lerobot/droid_1.0.1" if not args.smoke else "droid-smoke",
            "droid_hf_sha": "71da9dcba338f53889907ac5762a2ebc6c2e55ff" if not args.smoke else "synthetic-smoke",
            "droid_pack_path": str(droid_pack),
            "droid_pack_identity": dr_pack_identity,
            "droid_quarantined": len(dr_quarantined),
            "droid_qa_cid": dr_qa_cid_hex,
            "droid_train": len(dr_train_avail),
            "droid_val": len(dr_val_avail),
        },
        "controls": {
            "lane_isolation_clean": lane_isolation_clean,
            "unsupervised_lanes": UNSUPERVISED_LANES,
            "tiktok_authority_hex": hex(tiktok_meta_auth),
            "tiktok_taint_verified": tiktok_taint_verified,
            "synth_epistemic_verified": synth_epistemic_verified,
            "arm_b_beats_controls": arm_b_beats_controls,
            "arm_c_beats_controls": arm_c_beats_controls,
            "cwsp_tiktok": tt_cwsp_stats,
            "cwsp_droid": dr_cwsp_stats,
            "tamper_fail_closed": {
                "cwsp_payload_rejected": bool(tt_cwsp_stats["cwsp_tamper_probe"].get("payload_tamper_rejected", False)),
                "cwsp_identity_rejected": bool(tt_cwsp_stats["cwsp_tamper_probe"].get("identity_mismatch_rejected", False)),
                "overlay_tiktok_parent_tamper_rejected": ov_tiktok["parent_tamper_rejected"],
                "overlay_droid_parent_tamper_rejected": ov_droid["parent_tamper_rejected"],
                "cwrf_bundle_tamper_rejected": bool(cwrf_report.get("tamper_rejected", False)),
            },
        },
        "training": train_logs,
        "metrics": {
            "primary": {
                "tiktok_fdm": {k: _clean_fdm(v) for k, v in fdm_eval.items()},
                "droid_linear_probe": _clean_probe(droid_probe),
                "shot_boundary_f1": {
                    "episodes_with_gt_cuts": shot_eval["episodes_with_gt_cuts"],
                    "vq_lam_f1": round(shot_eval["f1_model_mean"], 4),
                    "uniform_f1": round(shot_eval["f1_uniform_mean"], 4),
                    "random_f1": round(shot_eval["f1_random_mean"], 4),
                },
            },
            "ci90": {
                "arm_b_vs_no_action_mse_diff": ci_b_vs_noact,
                "arm_b_vs_random_codebook_mse_diff": ci_b_vs_rand,
                "arm_c_vs_no_action_mse_diff": ci_c_vs_noact,
                "arm_c_vs_random_codebook_mse_diff": ci_c_vs_rand,
                "arm_b_vs_arm_a_fdm_mse_diff": ci_b_vs_a_fdm,
                "arm_c_vs_arm_b_fdm_mse_diff": ci_c_vs_b_fdm,
                "droid_probe": probe_ci,
                "shot_f1_vs_uniform_diff": ci_shot_vs_unif,
                "shot_f1_vs_random_diff": ci_shot_vs_rand,
            },
        },
        "gates": {
            "G0.1_wpack_integrity": bool(len(tt_verify_errs) == 0 and len(dr_verify_errs) == 0),
            "G0.2_qa_gate": gate_G0_2_pass,
            "G0.3_overlay_link_integrity": all_ov_verified,
            "G0.4_cowrie_evidence_verify": bool(cwrf_report.get("verify_cli_ok", False) and cwrf_report.get("tamper_rejected", False)),
            "E3.G1_lane_isolation_and_taint": gate_E3_G1,
            "E3.G2_codebook_health": gate_E3_G2,
            "E3.G3_beats_noact_and_random": gate_E3_G3,
            "E3.G4_dcvlm_3arm_complete": gate_E3_G4,
            "E3.G5_shot_boundary_beats_baselines": gate_E3_G5,
            "E3.G6_overlay_roundtrip_and_dedup": gate_E3_G6,
        },
        "artifacts": {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
            "overlay_count": ov_tiktok["overlay_count"] + ov_droid["overlay_count"],
            "overlay_bytes": total_ov_bytes,
            "full_copy_bytes": total_base_bytes,
            "overlay_size_ratio": round(ov_ratio, 6),
            "overlay_dedup_factor": round(total_base_bytes / max(total_ov_bytes, 1), 2),
            "overlays_tiktok": ov_tiktok["records"],
            "overlays_droid": ov_droid["records"],
            "cwrf_bundle": str(bundle_path),
            "cwrf_merkle_root": cwrf_report.get("merkle_root_hex", ""),
            "root_pubkey_hex": cwrf_report.get("root_pubkey_hex", ""),
            "verify_bundle_ok": bool(cwrf_report.get("verify_cli_ok", False)),
            "wal_records_verified": int(cwrf_report.get("wal_records_verified", 0)),
        },
        "cost": {
            "wall_sec": round(wall_sec, 3),
            "derived_usd": "computed_by_orchestrator",
            "billed_usd": "unknown",
        },
    }

    receipt_path = out_dir / "receipt_vq_lam.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[vq-lam] DONE in {wall_sec:.2f}s | "
        f"ArmA MSE={fdm_eval['arm_a_raw_tiktok']['mse_mean']:.4f} | "
        f"ArmB MSE={fdm_eval['arm_b_curated_tiktok']['mse_mean']:.4f} (codes={fdm_eval['arm_b_curated_tiktok']['active_codes']}/{num_codes}, ppl={fdm_eval['arm_b_curated_tiktok']['perplexity']:.1f}) | "
        f"ArmC MSE={fdm_eval['arm_c_curated_plus_droid']['mse_mean']:.4f} (codes={fdm_eval['arm_c_curated_plus_droid']['active_codes']}/{num_codes}, ppl={fdm_eval['arm_c_curated_plus_droid']['perplexity']:.1f}) | "
        f"NoAct={fdm_eval['ctrl_no_action']['mse_mean']:.4f} | "
        f"ShotF1={shot_eval['f1_model_mean']:.3f} vs Unif={shot_eval['f1_uniform_mean']:.3f} | "
        f"receipt={receipt_path}",
        flush=True,
    )
    class1_gates = (
        "G0.1_wpack_integrity",
        "G0.2_qa_gate",
        "G0.3_overlay_link_integrity",
        "G0.4_cowrie_evidence_verify",
        "E3.G1_lane_isolation_and_taint",
        "E3.G6_overlay_roundtrip_and_dedup",
    )
    gates_dict = receipt["gates"]
    failed_class1 = [g for g in class1_gates if not gates_dict.get(g, False)]
    if failed_class1:
        print(f"[vq-lam] FAIL-CLOSED: Class 1 gates failed: {failed_class1}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
