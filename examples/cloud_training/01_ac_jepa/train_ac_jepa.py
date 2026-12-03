#!/usr/bin/env python3
"""Example 1: Action-Conditioned Visual JEPA World Model on W-SHARD v0.2 + Cowrie v1.3.1.

Target corpus: `lerobot/droid_1.0.1` (`71da9dcba338f53889907ac5762a2ebc6c2e55ff`, real Franka Panda).
Supports both:
  - `--smoke`: deterministic synthetic `.wpack` + tiny frozen Conv encoder (runs on CPU in <15s).
  - Full H100 mode: frozen DINOv2-ViT-S/14 visual latents cached in 16 KB fail-closed Cowrie `CWSP`
    StatePages, 6-layer BF16 Action-Conditioned Transformer JEPA predictor (`L=4, H=8`),
    paired evaluation against Persistence, Linear Dynamics, and Shuffled-Action negative controls,
    Linear Proprioception Probe (R^2), Top-1/Top-5 Future Retrieval, sealed v0.2 Derived Overlays,
    and offline-verified 16 KB Cowrie `CWRF` EvidenceBundle (`jepa_evidence.cwrf`).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow direct script execution from repo root or script directory
_THIS_DIR = Path(__file__).resolve().parent
_CLOUD_DIR = _THIS_DIR.parent
if str(_CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(_CLOUD_DIR))

from common.lerobot_v3_ingest import deterministic_episode_split
from common.wshard_cowrie_bridge import (
    CowrieRunLedger,
    get_instrument_metadata,
    json_sanitize,
    load_episode_statepage,
    paired_bootstrap_ci,
    probe_statepage_tamper_rejection,
    save_episode_statepage,
)

import wshard
from wshard import (
    Channel,
    CompressionType,
    DType,
    Episode,
    Modality,
    OverlayLinkError,
    Provenance,
    QAConfig,
    Residual,
    TimebaseSpec,
    TimebaseType,
    WPackReader,
    encode_video_channel,
    load_wshard,
    pack_wshards,
    run_qa,
    save_overlay,
    save_wshard,
)
from wshard.residual import compute_error_residual, pack_residual_bits

RUNTIME_ID = "ws-jepa-v02"


# ---------------------------------------------------------------------------
# Synthetic Smoke Corpus Builder (CPU <15s end-to-end verification)
# ---------------------------------------------------------------------------


def build_synthetic_droid_wpack(out_dir: Path, num_episodes: int = 12, T: int = 36) -> Path:
    """Create a realistic synthetic DROID-like `.wpack` where visual motion depends causally on actions."""
    shards_dir = out_dir / "smoke_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    H, W = 128, 128
    fps = 15.0
    rng = np.random.default_rng(12345)

    shard_paths: List[Path] = []
    for ep_i in range(num_episodes):
        ep_id = f"droid_smoke_ep_{ep_i:04d}"
        ts_ns = np.round(np.arange(T, dtype=np.float64) * (1e9 / fps)).astype(np.int64)

        # Smooth action-driven 2D effector trajectory + 8D joint / 7D cart proprio
        pos = rng.uniform(0.25, 0.75, size=(2,)).astype(np.float32)
        vel = rng.uniform(-0.04, 0.04, size=(2,)).astype(np.float32)
        bg_hue = rng.integers(30, 80, size=(3,), dtype=np.int32)
        obj_color = rng.integers(170, 250, size=(3,), dtype=np.int32)

        joint_pos = np.zeros((T, 8), dtype=np.float32)
        cart_pos = np.zeros((T, 7), dtype=np.float32)
        actions = np.zeros((T, 8), dtype=np.float32)
        frames_ext = np.zeros((T, H, W, 3), dtype=np.uint8)
        frames_wrist = np.zeros((T, H, W, 3), dtype=np.uint8)

        # Realistic textured background so H.264 bitrate reflects natural scene complexity
        yy, xx = np.meshgrid(
            np.linspace(0, 1, H, dtype=np.float32),
            np.linspace(0, 1, W, dtype=np.float32),
            indexing="ij",
        )
        tex = rng.normal(0.0, 18.0, size=(H, W, 3)).astype(np.float32)
        base_bg = np.clip(
            np.stack(
                [
                    bg_hue[0] + 45.0 * xx,
                    bg_hue[1] + 45.0 * yy,
                    bg_hue[2] + 30.0 * (1.0 - xx),
                ],
                axis=-1,
            )
            + tex,
            0,
            255,
        ).astype(np.uint8)

        for t in range(T):
            # Action drives next velocity/position causally
            accel = rng.normal(0.0, 0.015, size=(2,)).astype(np.float32)
            # Soft boundary spring so effector stays visible
            accel += -0.08 * (pos - 0.5)
            vel = np.clip(0.85 * vel + accel, -0.08, 0.08)
            next_pos = np.clip(pos + vel, 0.12, 0.88)

            gripper = float(0.5 * (1.0 + math.tanh((t - T * 0.5) / 4.0)))
            next_gripper = float(0.5 * (1.0 + math.tanh((t + 1 - T * 0.5) / 4.0)))

            joint_pos[t, :2] = pos
            joint_pos[t, 2:4] = vel * 5.0
            joint_pos[t, 4:7] = np.sin(pos[0] * 3.14 + np.arange(3) * 0.5)
            joint_pos[t, 7] = gripper

            cart_pos[t, :2] = pos
            cart_pos[t, 2] = 0.3 + 0.2 * np.sin(t * 0.15)
            cart_pos[t, 3:6] = vel[0] * 2.0
            cart_pos[t, 6] = gripper

            actions[t, :2] = next_pos
            actions[t, 2:4] = vel * 5.0
            actions[t, 4:7] = np.sin(next_pos[0] * 3.14 + np.arange(3) * 0.5)
            actions[t, 7] = next_gripper

            # Render exterior cam (moving colored block at `pos` + realistic camera grain)
            img1 = np.clip(
                base_bg.astype(np.int16) + rng.integers(-6, 7, size=(H, W, 3), dtype=np.int16),
                0,
                255,
            ).astype(np.uint8)
            cy, cx = int(round(pos[0] * (H - 28))) + 14, int(round(pos[1] * (W - 28))) + 14
            img1[max(0, cy - 12) : min(H, cy + 12), max(0, cx - 12) : min(W, cx + 12)] = obj_color.astype(np.uint8)
            frames_ext[t] = img1

            # Render wrist cam (shifted view + gripper bar)
            img2 = np.roll(base_bg, shift=(int(pos[0] * 32), int(pos[1] * 32)), axis=(0, 1))
            wy, wx = int(round((1.0 - pos[1]) * (H - 24))) + 12, int(round(pos[0] * (W - 24))) + 12
            img2[max(0, wy - 10) : min(H, wy + 10), max(0, wx - 10) : min(W, wx + 10)] = (255 - obj_color).astype(np.uint8)
            frames_wrist[t] = img2

            pos = next_pos

        ep = Episode(
            id=ep_id,
            env_id="droid_smoke_synthetic",
            length=T,
            timebase=TimebaseSpec(type=TimebaseType.TICKS, tick_hz=fps),
            timestamps_ns=ts_ns,
        )
        ep.observations["exterior_1_left"] = encode_video_channel(
            "exterior_1_left",
            frames_ext,
            codec="h264",
            fps=fps,
            gop_size=15,
            crf=23,
            timestamps_ns=ts_ns,
            codec_options={"preset": "veryfast"},
        )
        ep.observations["wrist_left"] = encode_video_channel(
            "wrist_left",
            frames_wrist,
            codec="h264",
            fps=fps,
            gop_size=15,
            crf=23,
            timestamps_ns=ts_ns,
            codec_options={"preset": "veryfast"},
        )
        ep.observations["joint_pos"] = Channel(
            name="joint_pos", dtype=DType.FLOAT32, shape=[8], data=joint_pos, modality=Modality.PROPRIOCEPTION
        )
        ep.observations["cart_pos"] = Channel(
            name="cart_pos", dtype=DType.FLOAT32, shape=[7], data=cart_pos, modality=Modality.PROPRIOCEPTION
        )
        ep.actions["ctrl"] = Channel(name="ctrl", dtype=DType.FLOAT32, shape=[8], data=actions)
        ep.rewards = Channel(name="reward", dtype=DType.FLOAT32, shape=[], data=np.zeros(T, dtype=np.float32))
        term = np.zeros(T, dtype=np.bool_)
        term[-1] = True
        ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=term)
        ep.provenance = Provenance(
            run_id="smoke-synthetic",
            source={"dataset": "synthetic_droid_smoke", "task": "move block", "is_episode_successful": "true"},
        )

        p = shards_dir / f"{ep_id}.wshard"
        save_wshard(ep, p, compression=CompressionType.ZSTD)
        shard_paths.append(p)

    pack_path = out_dir / "droid_smoke.wpack"
    pack_wshards(shard_paths, pack_path, verify=True, compress_index=CompressionType.ZSTD)
    return pack_path


# ---------------------------------------------------------------------------
# Frozen Vision Backbones (DINOv2-ViT-S/14 for H100, TinyConv for --smoke)
# ---------------------------------------------------------------------------


class TinyFrozenConvEncoder(nn.Module):
    """Deterministic lightweight frozen spatial encoder for CPU --smoke tests."""

    def __init__(self, out_dim: int = 32) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(2026)
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(32 * 4, out_dim),
        )
        for p in self.parameters():
            nn.init.normal_(p, mean=0.0, std=0.25, generator=g)
            p.requires_grad_(False)
        self.out_dim = out_dim
        self.input_hw = (64, 64)

    @torch.no_grad()
    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        if x_bchw.shape[-2:] != self.input_hw:
            x_bchw = F.interpolate(x_bchw, size=self.input_hw, mode="bilinear", align_corners=False)
        return self.net(x_bchw)


class FrozenDINOv2Encoder(nn.Module):
    """Frozen DINOv2-ViT-S/14 visual feature extractor (timm -> torch.hub -> transformers fallback)."""

    def __init__(self, backbone_name: str = "dinov2_vits14") -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.input_hw = (224, 224)
        self.backend = ""
        self.model: nn.Module
        self.out_dim = 384

        # 1. Try timm (fastest & cleanest in PyTorch DLVM)
        try:
            import timm

            timm_map = {
                "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
                "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
            }
            m_name = timm_map.get(backbone_name, backbone_name)
            m = timm.create_model(m_name, pretrained=True, num_classes=0, dynamic_img_size=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.model = m
            self.out_dim = int(getattr(m, "num_features", 384))
            self.backend = f"timm:{m_name}"
        except Exception as exc_timm:
            # 2. Try torch.hub facebookresearch/dinov2
            try:
                m = torch.hub.load("facebookresearch/dinov2", backbone_name, trust_repo=True)
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                self.model = m
                self.out_dim = int(getattr(m, "embed_dim", 384))
                self.backend = f"torch.hub:{backbone_name}"
            except Exception as exc_hub:
                # 3. Try HuggingFace transformers
                try:
                    from transformers import AutoModel

                    hf_id = (
                        "facebook/dinov2-small"
                        if "vits" in backbone_name
                        else "facebook/dinov2-base"
                    )
                    m = AutoModel.from_pretrained(hf_id)
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad_(False)
                    self.model = m
                    self.out_dim = int(m.config.hidden_size)
                    self.backend = f"transformers:{hf_id}"
                except Exception as exc_hf:
                    raise RuntimeError(
                        f"Failed to load {backbone_name} via timm ({exc_timm}), "
                        f"torch.hub ({exc_hub}), and transformers ({exc_hf})"
                    ) from exc_hf

        self.register_buffer(
            "img_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    @torch.no_grad()
    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        if x_bchw.shape[-2:] != self.input_hw:
            x_bchw = F.interpolate(x_bchw, size=self.input_hw, mode="bilinear", align_corners=False)
        x = (x_bchw - self.img_mean) / self.img_std
        if self.backend.startswith("transformers:"):
            out = self.model(pixel_values=x)
            return out.last_hidden_state[:, 0]
        feat = self.model(x)
        if isinstance(feat, dict):
            feat = feat.get("x_norm_clstoken", next(iter(feat.values())))
        return feat


def compute_module_sha64(module: nn.Module) -> str:
    """Deterministic 64-hex SHA-256 fingerprint over all frozen backbone parameters."""
    h = hashlib.sha256()
    for name in sorted(module.state_dict().keys()):
        t = module.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        # Convert bf16/f16/f32 consistently to raw bytes via numpy uint8 view
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def encode_decoded_frames_to_latents(
    cam_frames_list: Sequence[np.ndarray],
    encoder: nn.Module,
    device: torch.device,
    *,
    use_bf16: bool = False,
    frame_batch_size: int = 256,
) -> np.ndarray:
    """Run frozen vision encoder over pre-decoded per-camera uint8[T, H, W, 3] arrays -> float16[T, D_z]."""
    cam_feats: List[np.ndarray] = []
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    for frames_u8 in cam_frames_list:
        T = int(frames_u8.shape[0])
        chunks: List[np.ndarray] = []
        for s in range(0, T, frame_batch_size):
            batch_u8 = frames_u8[s : s + frame_batch_size]
            x = (
                torch.from_numpy(np.ascontiguousarray(batch_u8))
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32, non_blocking=True)
                .div_(255.0)
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                z = encoder(x)
            chunks.append(z.float().cpu().numpy())
        cam_feats.append(np.concatenate(chunks, axis=0))

    z_full = np.concatenate(cam_feats, axis=1).astype(np.float16)
    return np.ascontiguousarray(z_full)


@torch.no_grad()
def encode_episode_frames_to_latents(
    reader: WPackReader,
    ep_id: str,
    cams: Sequence[str],
    encoder: nn.Module,
    device: torch.device,
    *,
    use_bf16: bool = False,
    frame_batch_size: int = 256,
) -> np.ndarray:
    """Decode all frames for `cams` from `.wpack` and run frozen vision encoder -> float16[T, D_z]."""
    entry = reader.get_entry(ep_id)
    T = int(entry.length_T)
    all_idx = list(range(T))
    cam_frames = [reader.read_video_frames(ep_id, cam, all_idx) for cam in cams]
    return encode_decoded_frames_to_latents(
        cam_frames,
        encoder,
        device,
        use_bf16=use_bf16,
        frame_batch_size=frame_batch_size,
    )


def _slice_past_ctx_actions(a_arr: np.ndarray, c0: int, c1: int) -> np.ndarray:
    """Slice past transition actions `[a_{tau-1} for tau in range(c0, c1)]` with left-pad at t=0.

    Ensures `a_ctx[:, -1]` is `a_{t-1}` (strictly past) and NEVER leaks `a_t = a_fut[:, 0]`.
    """
    idx = np.maximum(0, np.arange(c0 - 1, c1 - 1, dtype=np.int64))
    return a_arr[idx]


# ---------------------------------------------------------------------------
# Action-Conditioned Visual JEPA Transformer Predictor
# ---------------------------------------------------------------------------


class ACJEPAPredictor(nn.Module):
    """Action-Conditioned Transformer JEPA Predictor (context L=4 -> future H=8 + heteroscedastic log-var)."""

    def __init__(
        self,
        latent_dim: int,
        state_dim: int,
        action_dim: int,
        *,
        ctx_len: int = 4,
        horizon: int = 8,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ctx_len = int(ctx_len)
        self.horizon = int(horizon)
        self.d_model = int(d_model)

        # Context token encoder: [z_tau, s_tau, a_tau]
        self.ctx_proj = nn.Sequential(
            nn.Linear(latent_dim + state_dim + action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Future query encoder: [a_{t+k-1}, a_{t+k-1} - a_t, s_t, z_t_summary]
        self.fut_proj = nn.Sequential(
            nn.Linear(action_dim * 2 + state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, ctx_len + horizon, d_model) * 0.02)
        self.token_type_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, latent_dim)
        self.logvar_head = nn.Linear(d_model, latent_dim)

        # Near-zero init on delta head so predictor starts cleanly near persistence
        nn.init.normal_(self.delta_head.weight, std=1e-3)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -1.0)

        # Prefix-causal attention mask: context tokens see all context; future k sees context + future <= k
        total_len = ctx_len + horizon
        mask = torch.zeros((total_len, total_len), dtype=torch.bool)
        # Context cannot see future
        mask[:ctx_len, ctx_len:] = True
        # Future token i can only see context and future <= i
        for i in range(horizon):
            if i + 1 < horizon:
                mask[ctx_len + i, ctx_len + i + 1 :] = True
        self.register_buffer("attn_mask", mask, persistent=False)

    def forward(
        self,
        z_ctx: torch.Tensor,      # [B, L, D_z]
        s_ctx: torch.Tensor,      # [B, L, D_s]
        a_ctx: torch.Tensor,      # [B, L, D_a]
        a_fut: torch.Tensor,      # [B, H, D_a]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = z_ctx.shape
        H = a_fut.shape[1]
        z_last = z_ctx[:, -1, :]                  # [B, D_z]
        s_last = s_ctx[:, -1, :]                  # [B, D_s]
        a_last = a_ctx[:, -1, :]                  # [B, D_a]

        ctx_in = torch.cat([z_ctx, s_ctx, a_ctx], dim=-1)
        ctx_tok = self.ctx_proj(ctx_in) + self.token_type_emb[0]

        a_delta = a_fut - a_last.unsqueeze(1)
        s_rep = s_last.unsqueeze(1).expand(B, H, -1)
        fut_in = torch.cat([a_fut, a_delta, s_rep], dim=-1)
        fut_tok = self.fut_proj(fut_in) + self.token_type_emb[1]

        x = torch.cat([ctx_tok, fut_tok], dim=1) + self.pos_emb[:, : L + H, :]
        h = self.transformer(x, mask=self.attn_mask[: L + H, : L + H])
        h_fut = self.out_norm(h[:, L:, :])

        delta_z = self.delta_head(h_fut)
        z_hat = z_last.unsqueeze(1) + delta_z
        log_var = torch.clamp(self.logvar_head(h_fut), min=-4.0, max=2.0)
        return z_hat, log_var


def vicreg_loss(z_pred: torch.Tensor, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Variance + Covariance VICReg regularizer over flattened [N, D] predicted latents."""
    x = z_pred.reshape(-1, z_pred.shape[-1]).float()
    N, D = x.shape
    if N < 4:
        zero = x.new_tensor(0.0)
        return zero, zero
    std = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    x_c = x - x.mean(dim=0, keepdim=True)
    cov = (x_c.T @ x_c) / max(1, N - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / float(D)
    return var_loss, cov_loss


@torch.no_grad()
def update_ema(ema_model: nn.Module, online_model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p_on in zip(ema_model.parameters(), online_model.parameters()):
        p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)


# ---------------------------------------------------------------------------
# In-Memory Verified CWSP Episode Dataset for Fast H100 Training
# ---------------------------------------------------------------------------


class VerifiedCWSPWindowDataset(Dataset):
    """Window dataset backed by fail-closed Cowrie CWSP StatePages + W-SHARD proprio/action."""

    def __init__(
        self,
        episodes: Dict[str, Dict[str, np.ndarray]],
        episode_ids: Sequence[str],
        *,
        ctx_len: int = 4,
        horizon: int = 8,
        stride: int = 1,
        z_mean: np.ndarray,
        z_std: np.ndarray,
        s_mean: np.ndarray,
        s_std: np.ndarray,
        a_mean: np.ndarray,
        a_std: np.ndarray,
    ) -> None:
        self.episodes = episodes
        self.ctx_len = int(ctx_len)
        self.horizon = int(horizon)
        self.z_mean = z_mean.astype(np.float32)
        self.z_std = z_std.astype(np.float32)
        self.s_mean = s_mean.astype(np.float32)
        self.s_std = s_std.astype(np.float32)
        self.a_mean = a_mean.astype(np.float32)
        self.a_std = a_std.astype(np.float32)

        self.windows: List[Tuple[str, int]] = []
        for eid in episode_ids:
            T = int(episodes[eid]["z"].shape[0])
            if T < self.ctx_len + self.horizon:
                continue
            for t in range(self.ctx_len - 1, T - self.horizon, max(1, int(stride))):
                self.windows.append((eid, t))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        eid, t = self.windows[idx]
        ep = self.episodes[eid]
        c0 = t - self.ctx_len + 1
        c1 = t + 1
        f0 = t + 1
        f1 = t + 1 + self.horizon

        z_ctx = (ep["z"][c0:c1].astype(np.float32) - self.z_mean) / self.z_std
        z_fut = (ep["z"][f0:f1].astype(np.float32) - self.z_mean) / self.z_std
        s_ctx = (ep["s"][c0:c1].astype(np.float32) - self.s_mean) / self.s_std
        s_fut = (ep["s"][f0:f1].astype(np.float32) - self.s_mean) / self.s_std
        # Context actions are strictly past transitions [a_{tau-1} for tau in c0..c1-1] (left-pad at t=0)
        a_ctx = (_slice_past_ctx_actions(ep["a"], c0, c1).astype(np.float32) - self.a_mean) / self.a_std
        # Action a_t causes transition t -> t+1, so future actions are [t .. t+H-1]
        a_fut = (ep["a"][t : t + self.horizon].astype(np.float32) - self.a_mean) / self.a_std

        return {
            "z_ctx": torch.from_numpy(np.ascontiguousarray(z_ctx)),
            "z_fut": torch.from_numpy(np.ascontiguousarray(z_fut)),
            "s_ctx": torch.from_numpy(np.ascontiguousarray(s_ctx)),
            "s_fut": torch.from_numpy(np.ascontiguousarray(s_fut)),
            "a_ctx": torch.from_numpy(np.ascontiguousarray(a_ctx)),
            "a_fut": torch.from_numpy(np.ascontiguousarray(a_fut)),
        }


# ---------------------------------------------------------------------------
# Baselines & Probes (Ridge Linear Dynamics + Linear Proprioception Probe)
# ---------------------------------------------------------------------------


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge Regression Y ~ X @ W + b (in float64 for numerical stability)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    xm = X64.mean(axis=0, keepdims=True)
    ym = Y64.mean(axis=0, keepdims=True)
    Xc = X64 - xm
    Yc = Y64 - ym
    D = Xc.shape[1]
    A = Xc.T @ Xc + float(lam) * np.eye(D, dtype=np.float64)
    B = Xc.T @ Yc
    W = np.linalg.solve(A, B)
    b = (ym - xm @ W).reshape(-1)
    return W.astype(np.float32), b.astype(np.float32)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def spearman_corr_np(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) < 3:
        return 0.0
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / den) if den > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Example 1: Action-Conditioned Visual JEPA World Model")
    p.add_argument("--smoke", action="store_true", help="Run fast synthetic CPU smoke test (<15s)")
    p.add_argument("--pack-path", type=Path, default=None, help="Path to droid.wpack")
    p.add_argument("--quarantine-json", type=Path, default=None, help="Optional quarantine.json from wshard qa")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/ac_jepa_out"))
    p.add_argument("--cwsp-dir", type=Path, default=None, help="Directory for 16 KB Cowrie CWSP StatePages (NVMe)")
    p.add_argument("--cams", type=str, default="exterior_1_left,wrist_left")
    p.add_argument("--backbone", type=str, default="dinov2_vits14")
    p.add_argument("--ctx-len", type=int, default=4)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--vicreg-var-weight", type=float, default=0.0, help="VICReg variance term weight (0.0 for frozen target encoders)")
    p.add_argument("--vicreg-cov-weight", type=float, default=0.0, help="VICReg off-diagonal covariance weight (0.0 avoids decorrelating frozen DINOv2 targets)")
    p.add_argument("--train-stride", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--eval-overlay-count", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    t_run_start = time.monotonic()
    args = parse_args()

    # Deterministic seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cwsp_dir = Path(args.cwsp_dir) if args.cwsp_dir is not None else (out_dir / "cwsp_cache")
    cwsp_dir.mkdir(parents=True, exist_ok=True)

    cams = tuple(c.strip() for c in args.cams.split(",") if c.strip())

    # Smoke-mode overrides for fast CPU execution (<15s)
    if args.smoke:
        device = torch.device("cpu")
        use_bf16 = False
        backbone_name = "tiny_conv_smoke"
        d_model = 64
        num_layers = 2
        nhead = 4
        epochs = min(args.epochs, 6)
        batch_size = min(args.batch_size, 32)
        train_stride = 1
        eval_overlay_count = 3
        pack_path = (
            args.pack_path
            if args.pack_path is not None and args.pack_path.is_file()
            else build_synthetic_droid_wpack(out_dir, num_episodes=14, T=36)
        )
    else:
        device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        backbone_name = args.backbone
        d_model = args.d_model
        num_layers = args.num_layers
        nhead = args.nhead
        epochs = args.epochs
        batch_size = args.batch_size
        train_stride = args.train_stride
        eval_overlay_count = args.eval_overlay_count
        if args.pack_path is None or not args.pack_path.is_file():
            raise FileNotFoundError(f"--pack-path is required in full mode; got {args.pack_path}")
        pack_path = args.pack_path

    instrument = get_instrument_metadata()
    config = {
        "pipeline": "ac-jepa",
        "smoke": bool(args.smoke),
        "pack_path": str(pack_path),
        "cams": list(cams),
        "backbone": backbone_name,
        "ctx_len": args.ctx_len,
        "horizon": args.horizon,
        "d_model": d_model,
        "num_layers": num_layers,
        "nhead": nhead,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": args.lr,
        "vicreg_var_weight": float(args.vicreg_var_weight),
        "vicreg_cov_weight": float(args.vicreg_cov_weight),
        "train_stride": train_stride,
        "device": str(device),
        "bf16": use_bf16,
        "seed": args.seed,
    }

    ledger = CowrieRunLedger(out_dir, "ac-jepa", config)
    print(f"[ac-jepa] COWR config CID={ledger.config_cid_hex[:16]}... alpha={ledger.config_alpha}")

    # -----------------------------------------------------------------------
    # Gate G0.1 & G0.2: Verify .wpack integrity + QA quarantine filtering
    # -----------------------------------------------------------------------
    with WPackReader(pack_path, use_mmap=True) as reader:
        verify_errs = reader.verify()
        g0_1_ok = len(verify_errs) == 0
        if not g0_1_ok:
            raise RuntimeError(f"G0.1 failed: .wpack verify errors: {verify_errs[:5]}")
        pack_identity = reader.pack_identity
        all_ep_ids = reader.episode_ids()

    quarantined_ids: set[str] = set()
    qa_summary: Dict[str, Any] = {}
    qa_gate_ok = False
    if args.quarantine_json is not None:
        if not args.quarantine_json.is_file():
            raise FileNotFoundError(f"--quarantine-json not found: {args.quarantine_json}")
        q_doc = json.loads(args.quarantine_json.read_text(encoding="utf-8"))
        for ent in q_doc.get("entries", q_doc.get("quarantined", q_doc.get("episodes", []))):
            if isinstance(ent, dict) and ent.get("episode_id"):
                quarantined_ids.add(str(ent["episode_id"]))
            elif isinstance(ent, str) and ent:
                quarantined_ids.add(ent)
        qa_summary = {
            "schema": str(q_doc.get("schema", "")),
            "quarantined_from_file": len(quarantined_ids),
            "quarantine_json": str(args.quarantine_json),
        }
        qa_gate_ok = True
    elif args.smoke:
        qa_rep = run_qa(pack_path, config=QAConfig(video_stride=2))
        qa_summary = dict(qa_rep.summary)
        for ent in qa_rep.to_quarantine_dict().get("entries", []):
            quarantined_ids.add(str(ent["episode_id"]))
        qa_gate_ok = True
    else:
        sibling_q = pack_path.parent / "quarantine.json"
        if sibling_q.is_file():
            q_doc = json.loads(sibling_q.read_text(encoding="utf-8"))
            for ent in q_doc.get("entries", q_doc.get("quarantined", q_doc.get("episodes", []))):
                if isinstance(ent, dict) and ent.get("episode_id"):
                    quarantined_ids.add(str(ent["episode_id"]))
                elif isinstance(ent, str) and ent:
                    quarantined_ids.add(ent)
            qa_summary = {
                "schema": str(q_doc.get("schema", "")),
                "quarantined_from_file": len(quarantined_ids),
                "quarantine_json": str(sibling_q),
            }
            qa_gate_ok = True

    clean_ep_ids = [eid for eid in all_ep_ids if eid not in quarantined_ids]
    if args.max_episodes is not None:
        clean_ep_ids = clean_ep_ids[: int(args.max_episodes)]

    # Filter out episodes too short for ctx_len + horizon
    valid_ep_ids: List[str] = []
    ep_identities: Dict[str, str] = {}
    ep_lengths: Dict[str, int] = {}
    with WPackReader(pack_path, use_mmap=True) as reader:
        for eid in clean_ep_ids:
            ent = reader.get_entry(eid)
            if int(ent.length_T) >= args.ctx_len + args.horizon + 1:
                valid_ep_ids.append(eid)
                ep_identities[eid] = ent.identity
                ep_lengths[eid] = int(ent.length_T)

    qa_gate_ok = bool(qa_gate_ok and all(eid not in quarantined_ids for eid in valid_ep_ids))

    if len(valid_ep_ids) < 2:
        raise RuntimeError(f"Need >= 2 valid episodes, found {len(valid_ep_ids)}")

    train_ids, val_ids = deterministic_episode_split(valid_ep_ids, val_frac=0.10)
    # In smoke mode ensure >= 3 val episodes for bootstrap & overlays
    if args.smoke and len(val_ids) < 3 and len(valid_ep_ids) >= 6:
        train_ids, val_ids = deterministic_episode_split(valid_ep_ids, val_frac=0.25)

    ledger.log_event(
        "dataset_ready",
        {
            "pack_identity": pack_identity,
            "episodes_total": len(all_ep_ids),
            "episodes_quarantined": len(quarantined_ids),
            "episodes_valid": len(valid_ep_ids),
            "train_episodes": len(train_ids),
            "val_episodes": len(val_ids),
        },
    )
    print(
        f"[ac-jepa] pack_identity={pack_identity[:16]}... "
        f"valid={len(valid_ep_ids)} (train={len(train_ids)}, val={len(val_ids)}, quarantined={len(quarantined_ids)})"
    )

    # -----------------------------------------------------------------------
    # Stage 1: Frozen Vision Backbone -> Cowrie CWSP StatePages + E1.G1 + E1.G6
    # -----------------------------------------------------------------------
    t_stage1 = time.monotonic()
    if args.smoke:
        encoder: nn.Module = TinyFrozenConvEncoder(out_dim=32).to(device)
        encoder_backend = "tiny_conv_smoke"
    else:
        encoder = FrozenDINOv2Encoder(backbone_name=backbone_name).to(device)
        encoder_backend = encoder.backend
    encoder.eval()
    model_sha64 = compute_module_sha64(encoder)
    z_dim = int(encoder.out_dim) * len(cams)
    print(f"[ac-jepa] Stage 1: encoder={encoder_backend} z_dim={z_dim} model_sha64={model_sha64[:16]}...")

    cwsp_paths: Dict[str, Path] = {}
    episodes_data: Dict[str, Dict[str, np.ndarray]] = {}
    cwsp_roundtrip_max_abs_diff = 0.0
    cwsp_cache_hits = 0
    cwsp_cache_writes = 0

    with WPackReader(pack_path, use_mmap=True) as reader:
        to_encode: List[Tuple[int, str]] = []
        for i, eid in enumerate(valid_ep_ids):
            ep_sha = ep_identities[eid]
            T = ep_lengths[eid]
            expected_path = cwsp_dir / f"{ep_sha}.state.cowrie"

            # Load proprio & actions (never loading raw video blocks via load_episode!)
            ep = reader.load_episode(
                eid,
                channels=["joint_pos", "cart_pos", "ctrl"],
                lanes=["signal", "action", "time"],
                verify_identity=False,
            )
            jp = (
                np.asarray(ep.observations["joint_pos"].data, dtype=np.float32)
                if "joint_pos" in ep.observations
                else np.zeros((T, 8), dtype=np.float32)
            )
            cp = (
                np.asarray(ep.observations["cart_pos"].data, dtype=np.float32)
                if "cart_pos" in ep.observations
                else np.zeros((T, 7), dtype=np.float32)
            )
            state_arr = np.concatenate([jp, cp], axis=1).astype(np.float32)
            act_arr = (
                np.asarray(ep.actions["ctrl"].data, dtype=np.float32)
                if "ctrl" in ep.actions
                else np.zeros((T, 8), dtype=np.float32)
            )

            # Reuse verified CWSP StatePage if already cached for exact (model_sha64, ep_sha)
            z_f16: Optional[np.ndarray] = None
            if expected_path.is_file():
                try:
                    z_f16 = load_episode_statepage(
                        expected_path,
                        expected_model_sha64=model_sha64,
                        expected_episode_identity_64=ep_sha,
                        expected_runtime_id=RUNTIME_ID,
                        dtype=np.dtype(np.float16),
                        shape=(T, z_dim),
                    )
                    cwsp_cache_hits += 1
                except Exception:
                    z_f16 = None

            if z_f16 is not None:
                cwsp_paths[eid] = expected_path
                episodes_data[eid] = {"z": z_f16, "s": state_arr, "a": act_arr}
            else:
                episodes_data[eid] = {"s": state_arr, "a": act_arr}
                to_encode.append((i, eid))

        # Prefetch H.264 video decode across 8 threads (PyAV releases GIL) overlapped with GPU DINOv2 encode
        if to_encode:
            prefetch_workers = 2 if args.smoke else 8
            prefetch_depth = max(prefetch_workers + 2, 12 if not args.smoke else 4)
            tls = threading.local()
            tl_readers: List[WPackReader] = []
            tl_lock = threading.Lock()

            def _decode_episode_cams(ep_id_arg: str) -> List[np.ndarray]:
                rdr = getattr(tls, "reader", None)
                if rdr is None:
                    rdr = WPackReader(pack_path, use_mmap=True)
                    tls.reader = rdr
                    with tl_lock:
                        tl_readers.append(rdr)
                t_len = ep_lengths[ep_id_arg]
                all_idx = list(range(t_len))
                return [rdr.read_video_frames(ep_id_arg, cam, all_idx) for cam in cams]

            frame_bs = 256 if device.type == "cuda" else 64
            try:
                with ThreadPoolExecutor(max_workers=prefetch_workers) as decode_pool:
                    pending: deque[Tuple[int, str, Any]] = deque()
                    next_pos = 0
                    while next_pos < len(to_encode) and len(pending) < prefetch_depth:
                        idx_i, ep_id_cur = to_encode[next_pos]
                        pending.append((idx_i, ep_id_cur, decode_pool.submit(_decode_episode_cams, ep_id_cur)))
                        next_pos += 1

                    while pending:
                        idx_i, ep_id_cur, fut = pending.popleft()
                        if next_pos < len(to_encode):
                            n_i, n_eid = to_encode[next_pos]
                            pending.append((n_i, n_eid, decode_pool.submit(_decode_episode_cams, n_eid)))
                            next_pos += 1

                        cam_frames = fut.result()
                        z_f16 = encode_decoded_frames_to_latents(
                            cam_frames,
                            encoder,
                            device,
                            use_bf16=use_bf16,
                            frame_batch_size=frame_bs,
                        )
                        del cam_frames
                        ep_sha = ep_identities[ep_id_cur]
                        T = ep_lengths[ep_id_cur]
                        saved_path = save_episode_statepage(
                            cwsp_dir,
                            model_sha64=model_sha64,
                            episode_identity_64=ep_sha,
                            ctx_tokens=T,
                            array=z_f16,
                            runtime_id=RUNTIME_ID,
                        )
                        cwsp_cache_writes += 1
                        if idx_i == 0:
                            z_check = load_episode_statepage(
                                saved_path,
                                expected_model_sha64=model_sha64,
                                expected_episode_identity_64=ep_sha,
                                expected_runtime_id=RUNTIME_ID,
                                dtype=np.dtype(np.float16),
                                shape=(T, z_dim),
                            )
                            cwsp_roundtrip_max_abs_diff = float(
                                np.max(np.abs(z_check.astype(np.float32) - z_f16.astype(np.float32)))
                            )
                        cwsp_paths[ep_id_cur] = saved_path
                        episodes_data[ep_id_cur]["z"] = z_f16
            finally:
                for rdr in tl_readers:
                    try:
                        rdr.close()
                    except Exception:
                        pass

        # Gate E1.G1: Fail-closed CWSP tamper & identity-mismatch negative probe
        first_eid = valid_ep_ids[0]
        tamper_probe = probe_statepage_tamper_rejection(
            cwsp_paths[first_eid],
            expected_model_sha64=model_sha64,
            expected_episode_identity_64=ep_identities[first_eid],
            expected_runtime_id=RUNTIME_ID,
        )
        e1_g1_ok = bool(
            tamper_probe["payload_tamper_rejected"]
            and tamper_probe["identity_mismatch_rejected"]
            and tamper_probe["model_mismatch_rejected"]
        )

        # Gate E1.G6: Paired CWSP verified zero-copy read vs Live H.264 decode + backbone forward
        bench_ids = valid_ep_ids[: min(20, len(valid_ep_ids))]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_live0 = time.monotonic()
        live_frames_bench = 0
        for eid in bench_ids:
            _ = encode_episode_frames_to_latents(
                reader,
                eid,
                cams,
                encoder,
                device,
                use_bf16=use_bf16,
                frame_batch_size=256 if device.type == "cuda" else 64,
            )
            live_frames_bench += ep_lengths[eid]
        if device.type == "cuda":
            torch.cuda.synchronize()
        live_sec = max(1e-6, time.monotonic() - t_live0)

        t_cwsp0 = time.monotonic()
        for eid in bench_ids:
            _ = load_episode_statepage(
                cwsp_paths[eid],
                expected_model_sha64=model_sha64,
                expected_episode_identity_64=ep_identities[eid],
                expected_runtime_id=RUNTIME_ID,
                dtype=np.dtype(np.float16),
                shape=(ep_lengths[eid], z_dim),
            )
        cwsp_sec = max(1e-6, time.monotonic() - t_cwsp0)
        cwsp_speedup = live_sec / cwsp_sec

    stage1_sec = time.monotonic() - t_stage1
    cwsp_total_bytes = sum(p.stat().st_size for p in cwsp_paths.values())
    ledger.log_event(
        "stage1_cwsp_complete",
        {
            "model_sha64": model_sha64,
            "encoder_backend": encoder_backend,
            "cwsp_writes": cwsp_cache_writes,
            "cwsp_hits": cwsp_cache_hits,
            "cwsp_total_bytes": cwsp_total_bytes,
            "cwsp_roundtrip_max_abs_diff": cwsp_roundtrip_max_abs_diff,
            "tamper_probe": tamper_probe,
            "bench_episodes": len(bench_ids),
            "live_decode_encode_sec": round(live_sec, 4),
            "cwsp_verified_read_sec": round(cwsp_sec, 4),
            "cwsp_speedup_x": round(cwsp_speedup, 2),
            "stage1_wall_sec": round(stage1_sec, 2),
        },
    )
    print(
        f"[ac-jepa] Stage 1 done ({stage1_sec:.1f}s): CWSP speedup={cwsp_speedup:.1f}x "
        f"(live={live_sec:.3f}s vs cwsp={cwsp_sec:.4f}s), E1.G1 tamper={e1_g1_ok}"
    )

    # Free frozen vision encoder from GPU VRAM before Stage 2
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Train-Only Normalization Stats (ZERO val leakage!)
    # -----------------------------------------------------------------------
    z_train_cat = np.concatenate([episodes_data[e]["z"].astype(np.float32) for e in train_ids], axis=0)
    s_train_cat = np.concatenate([episodes_data[e]["s"] for e in train_ids], axis=0)
    a_train_cat = np.concatenate([episodes_data[e]["a"] for e in train_ids], axis=0)

    z_mean = z_train_cat.mean(axis=0)
    z_std = np.maximum(z_train_cat.std(axis=0), 1e-3)
    s_mean = s_train_cat.mean(axis=0)
    s_std = np.maximum(s_train_cat.std(axis=0), 1e-3)
    a_mean = a_train_cat.mean(axis=0)
    a_std = np.maximum(a_train_cat.std(axis=0), 1e-3)
    state_dim = int(s_train_cat.shape[1])
    action_dim = int(a_train_cat.shape[1])

    # -----------------------------------------------------------------------
    # Stage 2: Train Action-Conditioned Visual JEPA Predictor
    # -----------------------------------------------------------------------
    t_stage2 = time.monotonic()
    train_ds = VerifiedCWSPWindowDataset(
        episodes_data,
        train_ids,
        ctx_len=args.ctx_len,
        horizon=args.horizon,
        stride=train_stride,
        z_mean=z_mean,
        z_std=z_std,
        s_mean=s_mean,
        s_std=s_std,
        a_mean=a_mean,
        a_std=a_std,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0 if args.smoke else 4,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = ACJEPAPredictor(
        latent_dim=z_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        ctx_len=args.ctx_len,
        horizon=args.horizon,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=0.1,
    ).to(device)
    ema_model = ACJEPAPredictor(
        latent_dim=z_dim,
        state_dim=state_dim,
        action_dim=action_dim,
        ctx_len=args.ctx_len,
        horizon=args.horizon,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=0.1,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    epoch_history: List[Dict[str, Any]] = []
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ac-jepa] Stage 2: training {n_params:,} params on {len(train_ds):,} windows for {epochs} epochs...")

    for ep_num in range(1, epochs + 1):
        t_ep = time.monotonic()
        model.train()
        sum_loss = 0.0
        sum_sl1 = 0.0
        sum_cos = 0.0
        sum_nll = 0.0
        n_batches = 0

        for batch in train_loader:
            z_ctx = batch["z_ctx"].to(device, non_blocking=True)
            z_fut = batch["z_fut"].to(device, non_blocking=True)
            s_ctx = batch["s_ctx"].to(device, non_blocking=True)
            a_ctx = batch["a_ctx"].to(device, non_blocking=True)
            a_fut = batch["a_fut"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                z_hat, log_var = model(z_ctx, s_ctx, a_ctx, a_fut)
                loss_sl1 = F.smooth_l1_loss(z_hat, z_fut, beta=0.5)
                cos_sim = F.cosine_similarity(z_hat.float(), z_fut.float(), dim=-1).mean()
                loss_cos = 1.0 - cos_sim
                # Calibrated heteroscedastic NLL (detached z_hat prevents variance gaming)
                sq_err = (z_hat.detach().float() - z_fut.float()).pow(2)
                loss_nll = 0.5 * (torch.exp(-log_var.float()) * sq_err + log_var.float()).mean()
                v_loss, c_loss = vicreg_loss(z_hat) if (args.vicreg_var_weight > 0.0 or args.vicreg_cov_weight > 0.0) else (loss_sl1.new_tensor(0.0), loss_sl1.new_tensor(0.0))
                loss = (
                    loss_sl1
                    + 0.5 * loss_cos
                    + 0.05 * loss_nll
                    + float(args.vicreg_var_weight) * v_loss
                    + float(args.vicreg_cov_weight) * c_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, decay=0.98 if args.smoke else 0.995)

            sum_loss += float(loss.item())
            sum_sl1 += float(loss_sl1.item())
            sum_cos += float(cos_sim.item())
            sum_nll += float(loss_nll.item())
            n_batches += 1

        ep_sec = time.monotonic() - t_ep
        rec = {
            "epoch": ep_num,
            "loss": round(sum_loss / max(1, n_batches), 5),
            "smooth_l1": round(sum_sl1 / max(1, n_batches), 5),
            "train_cos": round(sum_cos / max(1, n_batches), 5),
            "nll": round(sum_nll / max(1, n_batches), 5),
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "wall_sec": round(ep_sec, 3),
        }
        epoch_history.append(rec)
        ledger.log_event("train_epoch", rec)
        print(
            f"  epoch {ep_num:02d}/{epochs} | loss={rec['loss']:.4f} "
            f"sl1={rec['smooth_l1']:.4f} cos={rec['train_cos']:.4f} ({ep_sec:.2f}s)"
        )

    stage2_sec = time.monotonic() - t_stage2
    ckpt_path = out_dir / "ac_jepa_ema.pt"
    torch.save(
        {
            "model_state_dict": ema_model.state_dict(),
            "online_state_dict": model.state_dict(),
            "config": config,
            "z_mean": z_mean,
            "z_std": z_std,
            "s_mean": s_mean,
            "s_std": s_std,
            "a_mean": a_mean,
            "a_std": a_std,
            "model_sha64": model_sha64,
        },
        ckpt_path,
    )
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # -----------------------------------------------------------------------
    # Stage 3: Held-Out Evaluation + Baselines + Shuffled-Action + Linear Probe + Retrieval
    # -----------------------------------------------------------------------
    print(f"[ac-jepa] Stage 3: evaluating on {len(val_ids)} unseen held-out episodes...")
    ema_model.eval()

    # 3a. Fit Linear Dynamics Ridge baseline strictly on train windows (subsample up to 25k for fast solve)
    rng_eval = np.random.default_rng(args.seed + 7)
    n_lin_train = min(len(train_ds), 15000 if not args.smoke else len(train_ds))
    lin_indices = rng_eval.choice(len(train_ds), size=n_lin_train, replace=False)
    lin_X_list: List[np.ndarray] = []
    lin_Y_list: List[np.ndarray] = []
    for wi in lin_indices:
        eid, t = train_ds.windows[int(wi)]
        ep = episodes_data[eid]
        zt = (ep["z"][t].astype(np.float32) - z_mean) / z_std
        st = (ep["s"][t].astype(np.float32) - s_mean) / s_std
        af = (ep["a"][t : t + args.horizon].astype(np.float32) - a_mean) / a_std  # [H, D_a]
        zf = (ep["z"][t + 1 : t + 1 + args.horizon].astype(np.float32) - z_mean) / z_std  # [H, D_z]
        lin_X_list.append(np.concatenate([zt, st, af.reshape(-1)], axis=0))
        lin_Y_list.append((zf - zt[None, :]).reshape(-1))
    lin_X = np.stack(lin_X_list, axis=0)
    lin_Y = np.stack(lin_Y_list, axis=0)
    lin_W, lin_b = fit_ridge(lin_X, lin_Y, lam=max(10.0, float(lin_X.shape[1]) * 0.5))

    # 3b. Fit Linear Proprioception Probe strictly on train (z_norm -> s_raw)
    n_probe_pts = min(len(z_train_cat), 50000 if not args.smoke else len(z_train_cat))
    p_idx = rng_eval.choice(len(z_train_cat), size=n_probe_pts, replace=False)
    z_probe_tr = (z_train_cat[p_idx] - z_mean[None, :]) / z_std[None, :]
    s_probe_tr = s_train_cat[p_idx]
    probe_W, probe_b = fit_ridge(z_probe_tr, s_probe_tr, lam=10.0)

    # 3c. Evaluate per held-out episode (paired across True-Action, Persistence, Linear, Shuffled-Action)
    ep_cos_jepa: List[float] = []
    ep_cos_pers: List[float] = []
    ep_cos_lin: List[float] = []
    ep_cos_shuf: List[float] = []

    ep_l2_jepa: List[float] = []
    ep_l2_pers: List[float] = []
    ep_l2_lin: List[float] = []
    ep_l2_shuf: List[float] = []

    ep_k8_l2_jepa: List[float] = []
    ep_k8_l2_shuf: List[float] = []
    ep_k8_cos_jepa: List[float] = []
    ep_k8_cos_shuf: List[float] = []

    horizon_cos_jepa = np.zeros(args.horizon, dtype=np.float64)
    horizon_cos_pers = np.zeros(args.horizon, dtype=np.float64)
    horizon_cos_shuf = np.zeros(args.horizon, dtype=np.float64)
    horizon_count = 0

    all_pred_z_for_std: List[np.ndarray] = []
    all_delta_z_for_std: List[np.ndarray] = []
    all_pred_std_err_pairs_std: List[np.ndarray] = []
    all_pred_std_err_pairs_err: List[np.ndarray] = []

    # Collect k=4 & k=8 predictions for proprio probe & retrieval
    probe_s_true_k4: List[np.ndarray] = []
    probe_s_jepa_k4: List[np.ndarray] = []
    probe_s_pers_k4: List[np.ndarray] = []
    probe_s_oracle_k4: List[np.ndarray] = []
    probe_s_shuf_k4: List[np.ndarray] = []

    ep_r2_jepa_list: List[float] = []
    ep_r2_pers_list: List[float] = []

    retr_z_true_k4: List[np.ndarray] = []
    retr_z_jepa_k4: List[np.ndarray] = []
    retr_z_pers_k4: List[np.ndarray] = []
    retr_z_shuf_k4: List[np.ndarray] = []

    k4_idx = min(3, args.horizon - 1)  # 0-based index 3 == step k=4
    k8_idx = args.horizon - 1          # 0-based index 7 == step k=8

    with torch.no_grad():
        for idx_ep, eid in enumerate(val_ids):
            ep = episodes_data[eid]
            shuf_eid = val_ids[(idx_ep + 1) % len(val_ids)]
            shuf_ep = episodes_data[shuf_eid]
            T = int(ep["z"].shape[0])
            T_shuf = int(shuf_ep["a"].shape[0])

            t_start = args.ctx_len - 1
            t_end = T - args.horizon
            if t_end <= t_start:
                continue
            # Sample up to 8 evenly spaced windows per held-out episode
            n_win = min(8, t_end - t_start)
            win_ts = np.linspace(t_start, t_end - 1, num=n_win, dtype=int)
            win_ts = np.unique(win_ts)

            zc_b, zf_b, sc_b, sf_b, ac_b, af_b, ac_shuf_b, af_shuf_b = [], [], [], [], [], [], [], []
            for t in win_ts:
                c0, c1 = t - args.ctx_len + 1, t + 1
                f0, f1 = t + 1, t + 1 + args.horizon
                zc_b.append((ep["z"][c0:c1].astype(np.float32) - z_mean) / z_std)
                zf_b.append((ep["z"][f0:f1].astype(np.float32) - z_mean) / z_std)
                sc_b.append((ep["s"][c0:c1].astype(np.float32) - s_mean) / s_std)
                sf_b.append(ep["s"][f0:f1].astype(np.float32))
                ac_b.append((_slice_past_ctx_actions(ep["a"], c0, c1).astype(np.float32) - a_mean) / a_std)
                af_b.append((ep["a"][t : t + args.horizon].astype(np.float32) - a_mean) / a_std)

                # Shuffled actions from a different held-out episode (coherent shuf_ep context + future, zero true a_t leak)
                if T_shuf >= args.ctx_len + args.horizon:
                    shuf_span = max(1, T_shuf - args.horizon - (args.ctx_len - 1))
                    ts_shuf = (args.ctx_len - 1) + int((t + 7) % shuf_span)
                else:
                    ts_shuf = int((t + 7) % max(1, T_shuf - args.horizon))
                sc0_shuf, sc1_shuf = ts_shuf - args.ctx_len + 1, ts_shuf + 1
                ac_s = (_slice_past_ctx_actions(shuf_ep["a"], sc0_shuf, sc1_shuf).astype(np.float32) - a_mean) / a_std
                af_s = (shuf_ep["a"][ts_shuf : ts_shuf + args.horizon].astype(np.float32) - a_mean) / a_std
                ac_shuf_b.append(ac_s)
                af_shuf_b.append(af_s)

            z_ctx_t = torch.from_numpy(np.stack(zc_b)).to(device)
            z_fut_t = torch.from_numpy(np.stack(zf_b)).to(device)
            s_ctx_t = torch.from_numpy(np.stack(sc_b)).to(device)
            a_ctx_t = torch.from_numpy(np.stack(ac_b)).to(device)
            a_fut_t = torch.from_numpy(np.stack(af_b)).to(device)
            a_ctx_shuf_t = torch.from_numpy(np.stack(ac_shuf_b)).to(device)
            a_shuf_t = torch.from_numpy(np.stack(af_shuf_b)).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                z_hat_t, logvar_t = ema_model(z_ctx_t, s_ctx_t, a_ctx_t, a_fut_t)
                z_shuf_t, _ = ema_model(z_ctx_t, s_ctx_t, a_ctx_shuf_t, a_shuf_t)

            z_hat = z_hat_t.float().cpu().numpy()      # [W, H, D_z]
            z_shuf = z_shuf_t.float().cpu().numpy()    # [W, H, D_z]
            z_true = z_fut_t.float().cpu().numpy()     # [W, H, D_z]
            z_pers = np.repeat(np.stack(zc_b)[:, -1:, :], args.horizon, axis=1)
            pred_std = np.sqrt(np.exp(logvar_t.float().cpu().numpy()))

            # Linear Dynamics baseline predictions
            x_lin_ev = np.concatenate(
                [
                    np.stack(zc_b)[:, -1, :],
                    np.stack(sc_b)[:, -1, :],
                    np.stack(af_b).reshape(len(win_ts), -1),
                ],
                axis=1,
            )
            z_lin_delta = (x_lin_ev @ lin_W + lin_b[None, :]).reshape(len(win_ts), args.horizon, z_dim)
            z_lin = z_pers + z_lin_delta

            def _cos(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
                num = np.sum(a_arr * b_arr, axis=-1)
                den = np.linalg.norm(a_arr, axis=-1) * np.linalg.norm(b_arr, axis=-1) + 1e-8
                return num / den

            def _l2(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
                return np.sqrt(np.mean((a_arr - b_arr) ** 2, axis=-1))

            c_j = _cos(z_hat, z_true)
            c_p = _cos(z_pers, z_true)
            c_l = _cos(z_lin, z_true)
            c_s = _cos(z_shuf, z_true)

            l_j = _l2(z_hat, z_true)
            l_p = _l2(z_pers, z_true)
            l_l = _l2(z_lin, z_true)
            l_s = _l2(z_shuf, z_true)

            ep_cos_jepa.append(float(c_j.mean()))
            ep_cos_pers.append(float(c_p.mean()))
            ep_cos_lin.append(float(c_l.mean()))
            ep_cos_shuf.append(float(c_s.mean()))

            ep_l2_jepa.append(float(l_j.mean()))
            ep_l2_pers.append(float(l_p.mean()))
            ep_l2_lin.append(float(l_l.mean()))
            ep_l2_shuf.append(float(l_s.mean()))

            ep_k8_l2_jepa.append(float(l_j[:, k8_idx].mean()))
            ep_k8_l2_shuf.append(float(l_s[:, k8_idx].mean()))
            ep_k8_cos_jepa.append(float(c_j[:, k8_idx].mean()))
            ep_k8_cos_shuf.append(float(c_s[:, k8_idx].mean()))

            horizon_cos_jepa += c_j.mean(axis=0)
            horizon_cos_pers += c_p.mean(axis=0)
            horizon_cos_shuf += c_s.mean(axis=0)
            horizon_count += 1

            all_pred_z_for_std.append(z_hat.reshape(-1, z_dim))
            all_delta_z_for_std.append((z_hat - z_pers).reshape(-1, z_dim))
            all_pred_std_err_pairs_std.append(pred_std.mean(axis=-1).reshape(-1))
            all_pred_std_err_pairs_err.append(l_j.reshape(-1))

            # Proprioception linear probe at k=4
            s_t4 = np.stack(sf_b)[:, k4_idx, :]
            s_j4 = z_hat[:, k4_idx, :] @ probe_W + probe_b[None, :]
            s_p4 = z_pers[:, k4_idx, :] @ probe_W + probe_b[None, :]
            s_o4 = z_true[:, k4_idx, :] @ probe_W + probe_b[None, :]
            s_s4 = z_shuf[:, k4_idx, :] @ probe_W + probe_b[None, :]

            probe_s_true_k4.append(s_t4)
            probe_s_jepa_k4.append(s_j4)
            probe_s_pers_k4.append(s_p4)
            probe_s_oracle_k4.append(s_o4)
            probe_s_shuf_k4.append(s_s4)

            if len(win_ts) >= 2:
                ep_r2_jepa_list.append(r2_score_np(s_t4, s_j4))
                ep_r2_pers_list.append(r2_score_np(s_t4, s_p4))

            # Take 1 representative window per episode for retrieval gallery
            mid_w = len(win_ts) // 2
            retr_z_true_k4.append(z_true[mid_w, k4_idx])
            retr_z_jepa_k4.append(z_hat[mid_w, k4_idx])
            retr_z_pers_k4.append(z_pers[mid_w, k4_idx])
            retr_z_shuf_k4.append(z_shuf[mid_w, k4_idx])

    # Aggregate CIs
    ci_cos_vs_pers = paired_bootstrap_ci(
        np.array(ep_cos_jepa), np.array(ep_cos_pers), alpha=0.10, seed=args.seed, mode="diff"
    )
    ci_cos_vs_lin = paired_bootstrap_ci(
        np.array(ep_cos_jepa), np.array(ep_cos_lin), alpha=0.10, seed=args.seed, mode="diff"
    )
    ci_k8_l2_vs_shuf = paired_bootstrap_ci(
        np.array(ep_k8_l2_jepa), np.array(ep_k8_l2_shuf), alpha=0.10, seed=args.seed, mode="diff"
    )
    ci_k8_cos_vs_shuf = paired_bootstrap_ci(
        np.array(ep_k8_cos_jepa), np.array(ep_k8_cos_shuf), alpha=0.10, seed=args.seed, mode="diff"
    )
    ci_mean_l2_vs_shuf = paired_bootstrap_ci(
        np.array(ep_l2_jepa), np.array(ep_l2_shuf), alpha=0.10, seed=args.seed, mode="diff"
    )

    # Collapse check: per-dim std of predicted latents AND predicted deltas (delta_z = z_hat - z_last)
    pred_z_all = np.concatenate(all_pred_z_for_std, axis=0)
    per_dim_std = pred_z_all.std(axis=0)
    latent_std_mean = float(per_dim_std.mean())
    latent_std_median = float(np.median(per_dim_std))
    latent_std_min = float(per_dim_std.min())

    delta_z_all = np.concatenate(all_delta_z_for_std, axis=0)
    delta_z_std_mean = float(delta_z_all.std(axis=0).mean())

    # Global linear proprioception probe R^2 at k=4
    s_t4_all = np.concatenate(probe_s_true_k4, axis=0)
    r2_jepa_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_jepa_k4, axis=0))
    r2_pers_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_pers_k4, axis=0))
    r2_oracle_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_oracle_k4, axis=0))
    r2_shuf_k4 = r2_score_np(s_t4_all, np.concatenate(probe_s_shuf_k4, axis=0))

    # Retrieval Top-1 / Top-5 accuracy across held-out episode gallery
    def _retrieval_acc(queries: np.ndarray, gallery: np.ndarray) -> Dict[str, float]:
        q = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8)
        g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-8)
        sims = q @ g.T  # [N, N]
        N = sims.shape[0]
        top1 = float(np.mean(np.argmax(sims, axis=1) == np.arange(N)))
        k5 = min(5, N)
        top5_idx = np.argsort(-sims, axis=1)[:, :k5]
        top5 = float(np.mean([i in top5_idx[i] for i in range(N)]))
        return {"gallery_n": int(N), "top1": round(top1, 4), "top5": round(top5, 4)}

    gal = np.stack(retr_z_true_k4, axis=0)
    retr_jepa = _retrieval_acc(np.stack(retr_z_jepa_k4, axis=0), gal)
    retr_pers = _retrieval_acc(np.stack(retr_z_pers_k4, axis=0), gal)
    retr_shuf = _retrieval_acc(np.stack(retr_z_shuf_k4, axis=0), gal)

    uncert_spearman = spearman_corr_np(
        np.concatenate(all_pred_std_err_pairs_std),
        np.concatenate(all_pred_std_err_pairs_err),
    )

    per_horizon = {
        "k": list(range(1, args.horizon + 1)),
        "cos_ac_jepa": [round(float(x), 5) for x in (horizon_cos_jepa / max(1, horizon_count))],
        "cos_persistence": [round(float(x), 5) for x in (horizon_cos_pers / max(1, horizon_count))],
        "cos_shuffled_action": [round(float(x), 5) for x in (horizon_cos_shuf / max(1, horizon_count))],
    }

    ledger.log_event(
        "eval_complete",
        {
            "eval_episodes": len(ep_cos_jepa),
            "cos_ac_jepa": round(float(np.mean(ep_cos_jepa)), 5),
            "cos_persistence": round(float(np.mean(ep_cos_pers)), 5),
            "cos_linear": round(float(np.mean(ep_cos_lin)), 5),
            "cos_shuffled_action": round(float(np.mean(ep_cos_shuf)), 5),
            "ci90_cos_vs_persistence": ci_cos_vs_pers,
            "ci90_k8_l2_vs_shuffled": ci_k8_l2_vs_shuf,
            "r2_probe_k4_ac_jepa": round(r2_jepa_k4, 5),
            "r2_probe_k4_persistence": round(r2_pers_k4, 5),
            "r2_probe_k4_oracle": round(r2_oracle_k4, 5),
            "latent_std_mean": round(latent_std_mean, 5),
            "delta_z_std_mean": round(delta_z_std_mean, 5),
            "retrieval_k4_jepa": retr_jepa,
            "uncert_spearman": round(uncert_spearman, 5),
        },
    )
    print(
        f"[ac-jepa] Eval ({len(ep_cos_jepa)} eps): cos JEPA={np.mean(ep_cos_jepa):.4f} "
        f"vs Pers={np.mean(ep_cos_pers):.4f} (gain={ci_cos_vs_pers['mean']:+.4f}, 90%CI=[{ci_cos_vs_pers['ci_lo']:+.4f},{ci_cos_vs_pers['ci_hi']:+.4f}]) | "
        f"k8 L2 vs Shuf={ci_k8_l2_vs_shuf['mean']:+.4f} | Probe R2={r2_jepa_k4:.4f} (Pers={r2_pers_k4:.4f})"
    )

    # -----------------------------------------------------------------------
    # Stage 4: Sealed v0.2 Derived Overlays (E1.G2 + G0.3) & CWRF EvidenceBundle (G0.4)
    # -----------------------------------------------------------------------
    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    ov_ep_ids = val_ids[: min(eval_overlay_count, len(val_ids))]
    ov_records: List[Dict[str, Any]] = []
    ov_bytes_total = 0
    base_bytes_total = 0
    ov_verify_pass = 0
    parent_tamper_rejected = False
    parent_tamper_overlay_link_err = False

    # Compact latent summary dim for overlay storage so overlay <= 0.15x base video .wshard (E1.G2)
    ov_latent_dim = min(32, z_dim)

    with WPackReader(pack_path, use_mmap=True) as reader, torch.no_grad():
        for ov_i, eid in enumerate(ov_ep_ids):
            ep_data = episodes_data[eid]
            T = int(ep_data["z"].shape[0])
            z_norm = (ep_data["z"].astype(np.float32) - z_mean[None, :]) / z_std[None, :]
            s_norm = (ep_data["s"] - s_mean[None, :]) / s_std[None, :]
            a_norm = (ep_data["a"] - a_mean[None, :]) / a_std[None, :]

            # 1-step rollout predictions across entire episode [0..T-1]
            pred_z_full = z_norm.copy()
            pred_std_full = np.zeros((T, 1), dtype=np.float32)

            win_indices = list(range(args.ctx_len - 1, T - args.horizon))
            if win_indices:
                zc = np.stack([z_norm[t - args.ctx_len + 1 : t + 1] for t in win_indices])
                sc = np.stack([s_norm[t - args.ctx_len + 1 : t + 1] for t in win_indices])
                ac = np.stack(
                    [_slice_past_ctx_actions(a_norm, t - args.ctx_len + 1, t + 1) for t in win_indices]
                )
                af = np.stack([a_norm[t : t + args.horizon] for t in win_indices])
                z_hat_all, lv_all = ema_model(
                    torch.from_numpy(zc).to(device),
                    torch.from_numpy(sc).to(device),
                    torch.from_numpy(ac).to(device),
                    torch.from_numpy(af).to(device),
                )
                zh_np = z_hat_all.float().cpu().numpy()
                st_np = np.sqrt(np.exp(lv_all.float().cpu().numpy()))
                for j, t in enumerate(win_indices):
                    pred_z_full[t + 1] = zh_np[j, 0]
                    pred_std_full[t + 1, 0] = float(st_np[j, 0].mean())
                # Fill tail steps from final window's multi-step horizon
                last_t = win_indices[-1]
                for h_i in range(1, args.horizon):
                    if last_t + 1 + h_i < T:
                        pred_z_full[last_t + 1 + h_i] = zh_np[-1, h_i]
                        pred_std_full[last_t + 1 + h_i, 0] = float(st_np[-1, h_i].mean())

            pred_state_full = (pred_z_full @ probe_W + probe_b[None, :]).astype(np.float32)
            # 1-bit sign2nddiff error residual on state vs omen/state
            err_res = compute_error_residual(ep_data["s"], pred_state_full)
            packed_res_bytes = pack_residual_bits(err_res)

            # Extract raw base .wshard for link verification & Viewer drop-in
            base_path = overlays_dir / f"{eid}.base.wshard"
            base_path.write_bytes(reader.read_raw_wshard(eid))
            base_sz = base_path.stat().st_size

            ov_ep = Episode(
                id=eid,
                env_id="droid_franka_v1.0.1",
                length=T,
            )
            ov_ep.omens["jepa_latent"] = {
                "ac_jepa_v1": Channel(
                    name="jepa_latent",
                    dtype=DType.FLOAT16,
                    shape=[ov_latent_dim],
                    data=np.ascontiguousarray(pred_z_full[:, :ov_latent_dim], dtype=np.float16),
                )
            }
            ov_ep.omens["state"] = {
                "ac_jepa_v1": Channel(
                    name="state",
                    dtype=DType.FLOAT16,
                    shape=[state_dim],
                    data=np.ascontiguousarray(pred_state_full, dtype=np.float16),
                )
            }
            ov_ep.uncerts["jepa_latent"] = {
                "ac_jepa_v1": {
                    "std": Channel(
                        name="jepa_latent",
                        dtype=DType.FLOAT16,
                        shape=[1],
                        data=np.ascontiguousarray(pred_std_full, dtype=np.float16),
                    )
                }
            }
            ov_ep.residuals["state"] = Residual(
                channel_id="state",
                type="sign2nddiff",
                data=packed_res_bytes,
            )
            ov_ep.provenance = Provenance(
                run_id=f"ac-jepa-{ledger.config_alpha}",
                source={
                    "model_ckpt_sha256": ckpt_sha256,
                    "backbone_sha64": model_sha64,
                    "cowrie_config_cid": ledger.config_cid_hex,
                    "latent_dims_stored": f"0:{ov_latent_dim}/{z_dim}",
                },
            )

            ov_path = overlays_dir / f"{eid}.ac_jepa.overlay.wshard"
            ov_identity = save_overlay(
                ov_ep,
                ov_path,
                parent_path=base_path,
                overlay_kind="ac_jepa_world_model",
                compression=CompressionType.ZSTD,
            )
            ov_sz = ov_path.stat().st_size
            ov_bytes_total += ov_sz
            base_bytes_total += base_sz

            # Verify load_wshard(base, overlays=[ov], verify_links=True)
            merged = load_wshard(base_path, overlays=[ov_path], verify_links=True)
            if "jepa_latent" in merged.omens and "state" in merged.omens and "state" in merged.residuals:
                ov_verify_pass += 1

            ov_records.append(
                {
                    "episode_id": eid,
                    "parent_identity": ep_identities[eid],
                    "overlay_identity": ov_identity,
                    "overlay_path": str(ov_path),
                    "base_bytes": base_sz,
                    "overlay_bytes": ov_sz,
                    "dedup_ratio_x": round(base_sz / max(1, ov_sz), 2),
                }
            )

            # Negative control on first eval episode: parent tamper -> OverlayLinkError
            if ov_i == 0:
                # Probe A: raw 1-byte flip in base .wshard
                raw_b = bytearray(base_path.read_bytes())
                raw_b[len(raw_b) // 2] ^= 0x01
                with tempfile.NamedTemporaryFile(
                    dir=str(overlays_dir), prefix=".tamper_base_", suffix=".wshard", delete=False
                ) as tf:
                    tf.write(raw_b)
                    tmp_base = Path(tf.name)
                try:
                    try:
                        load_wshard(tmp_base, overlays=[ov_path], verify_links=True)
                    except OverlayLinkError:
                        parent_tamper_rejected = True
                finally:
                    tmp_base.unlink(missing_ok=True)

                # Probe B: re-sealed mutated parent (changes parent_identity -> explicit OverlayLinkError!)
                mut_ep = load_wshard(base_path)
                mut_ep.env_id = mut_ep.env_id + "_tampered"
                with tempfile.NamedTemporaryFile(
                    dir=str(overlays_dir), prefix=".mut_parent_", suffix=".wshard", delete=False
                ) as tf2:
                    tmp_mut = Path(tf2.name)
                try:
                    save_wshard(mut_ep, tmp_mut, compression=CompressionType.ZSTD)
                    try:
                        load_wshard(tmp_mut, overlays=[ov_path], verify_links=True)
                    except OverlayLinkError:
                        parent_tamper_overlay_link_err = True
                finally:
                    tmp_mut.unlink(missing_ok=True)

    overlay_ratio = float(ov_bytes_total) / float(max(1, base_bytes_total))
    dedup_x = float(base_bytes_total) / float(max(1, ov_bytes_total))

    # -----------------------------------------------------------------------
    # Evaluate Frozen Verdict Gates v2 (PREREGISTERED_TRAINING.md)
    # -----------------------------------------------------------------------
    gates = {
        "G0.1_wpack_integrity": bool(g0_1_ok),
        "G0.2_qa_gate": bool(qa_gate_ok),
        "G0.3_overlay_link_integrity": bool(
            ov_verify_pass == len(ov_ep_ids)
            and parent_tamper_rejected
            and parent_tamper_overlay_link_err
        ),
        "E1.G1_cwsp_fail_closed": bool(e1_g1_ok),
        "E1.G2_overlay_dedup_and_verify": bool(
            ov_verify_pass == len(ov_ep_ids) and overlay_ratio <= 0.15
        ),
        "E1.G3_jepa_vs_persistence_and_no_collapse": bool(
            (args.smoke or len(ep_cos_jepa) >= 250)
            and ci_cos_vs_pers["ci_lo"] > 0.015
            and latent_std_mean >= 0.15
        ),
        "E1.G4_shuffled_action_control": bool(
            ci_k8_l2_vs_shuf["ci_hi"] < 0.0 and ci_k8_cos_vs_shuf["ci_lo"] > 0.0
        ),
        "E1.G5_linear_proprio_probe_r2": bool(r2_jepa_k4 > 0.30 and r2_jepa_k4 > r2_pers_k4),
        "E1.G6_cwsp_speedup_ge_5x": bool(cwsp_speedup >= 5.0),
    }

    ledger.log_event(
        "overlays_and_gates",
        {
            "overlay_count": len(ov_records),
            "overlay_verify_pass": ov_verify_pass,
            "overlay_bytes_total": ov_bytes_total,
            "base_bytes_total": base_bytes_total,
            "overlay_ratio": round(overlay_ratio, 5),
            "dedup_ratio_x": round(dedup_x, 2),
            "parent_tamper_rejected": parent_tamper_rejected,
            "parent_tamper_overlay_link_err": parent_tamper_overlay_link_err,
            "checkpoint_sha256": ckpt_sha256,
            "gates": gates,
        },
    )

    approvals = []
    if gates["G0.1_wpack_integrity"] and gates["G0.3_overlay_link_integrity"] and gates["E1.G1_cwsp_fail_closed"]:
        approvals.append(
            ledger.make_cap_v2_approval(
                action="publish_jepa_overlays",
                target_cid_hex=ledger.config_cid_hex,
                summary={
                    "pack_identity": pack_identity,
                    "checkpoint_sha256": ckpt_sha256,
                    "eval_episodes": len(ep_cos_jepa),
                    "cos_gain_vs_persistence": round(ci_cos_vs_pers["mean"], 5),
                    "cwsp_speedup_x": round(cwsp_speedup, 2),
                    "gates_passed": sum(1 for v in gates.values() if v),
                    "gates_total": len(gates),
                },
            )
        )

    evidence_res = ledger.seal_evidence_bundle(
        out_dir / "jepa_evidence.cwrf",
        approvals=approvals,
    )
    gates["G0.4_cowrie_evidence_verify"] = bool(
        evidence_res["verify_python"].get("ok")
        and evidence_res["tamper_rejected"]
        and bool(evidence_res["verify_cli_ok"])
    )

    total_wall_sec = time.monotonic() - t_run_start
    receipt = json_sanitize(
        {
            "schema": "omen.wshard_exp_receipt.v1",
            "pipeline": "ac-jepa",
            "smoke": bool(args.smoke),
            "git_sha": instrument.get("git_sha", "unknown"),
            "wshard_version": instrument.get("wshard_version", "0.2.0"),
            "cowrie_version": instrument.get("cowrie_version", "1.3.1"),
            "cowrie_config_cid": ledger.config_cid_hex,
            "cowrie_config_alpha": ledger.config_alpha,
            "prereg_sha256": instrument.get("prereg_sha256", ""),
            "instrument": instrument,
            "dataset": {
                "repo_id": "synthetic_droid_smoke" if args.smoke else "lerobot/droid_1.0.1",
                "hf_sha": "smoke" if args.smoke else "71da9dcba338f53889907ac5762a2ebc6c2e55ff",
                "wpack_path": str(pack_path),
                "pack_identity": pack_identity,
                "cams": list(cams),
                "episodes_total": len(all_ep_ids),
                "episodes_quarantined": len(quarantined_ids),
                "episodes_train": len(train_ids),
                "episodes_val": len(val_ids),
                "qa_summary": qa_summary,
            },
            "controls": {
                "cwsp_tamper_probe": tamper_probe,
                "cwsp_roundtrip_max_abs_diff": cwsp_roundtrip_max_abs_diff,
                "parent_tamper_rejected": parent_tamper_rejected,
                "parent_tamper_overlay_link_err": parent_tamper_overlay_link_err,
                "cwrf_tamper_rejected": evidence_res["tamper_rejected"],
                "shuffled_action_k8_l2_ci90": ci_k8_l2_vs_shuf,
                "shuffled_action_k8_cos_ci90": ci_k8_cos_vs_shuf,
                "shuffled_action_mean_l2_ci90": ci_mean_l2_vs_shuf,
            },
            "metrics": {
                "primary": {
                    "cos_ac_jepa_mean": float(np.mean(ep_cos_jepa)),
                    "cos_persistence_mean": float(np.mean(ep_cos_pers)),
                    "cos_linear_dynamics_mean": float(np.mean(ep_cos_lin)),
                    "cos_shuffled_action_mean": float(np.mean(ep_cos_shuf)),
                    "l2_ac_jepa_mean": float(np.mean(ep_l2_jepa)),
                    "l2_persistence_mean": float(np.mean(ep_l2_pers)),
                    "l2_linear_dynamics_mean": float(np.mean(ep_l2_lin)),
                    "l2_shuffled_action_mean": float(np.mean(ep_l2_shuf)),
                    "latent_std_mean": latent_std_mean,
                    "latent_std_median": latent_std_median,
                    "latent_std_min": latent_std_min,
                    "delta_z_std_mean": delta_z_std_mean,
                    "r2_proprio_probe_k4_ac_jepa": r2_jepa_k4,
                    "r2_proprio_probe_k4_persistence": r2_pers_k4,
                    "r2_proprio_probe_k4_oracle": r2_oracle_k4,
                    "r2_proprio_probe_k4_shuffled": r2_shuf_k4,
                    "uncert_spearman_rho": uncert_spearman,
                },
                "per_horizon": per_horizon,
                "retrieval_k4": {
                    "ac_jepa": retr_jepa,
                    "persistence": retr_pers,
                    "shuffled_action": retr_shuf,
                },
                "ci90": {
                    "cos_ac_jepa_minus_persistence": ci_cos_vs_pers,
                    "cos_ac_jepa_minus_linear": ci_cos_vs_lin,
                    "k8_l2_true_minus_shuffled": ci_k8_l2_vs_shuf,
                    "k8_cos_true_minus_shuffled": ci_k8_cos_vs_shuf,
                },
                "cwsp_benchmark": {
                    "bench_episodes": len(bench_ids),
                    "live_decode_encode_sec": live_sec,
                    "cwsp_verified_read_sec": cwsp_sec,
                    "speedup_x": cwsp_speedup,
                    "cwsp_total_bytes": cwsp_total_bytes,
                },
                "training_history": epoch_history,
            },
            "gates": gates,
            "artifacts": {
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha256,
                "backbone_backend": encoder_backend,
                "backbone_model_sha64": model_sha64,
                "overlay_count": len(ov_records),
                "overlay_verify_pass": ov_verify_pass,
                "overlay_bytes": ov_bytes_total,
                "full_copy_bytes": base_bytes_total,
                "overlay_ratio": overlay_ratio,
                "dedup_ratio_x": dedup_x,
                "overlays": ov_records,
                "cwrf_bundle": evidence_res["bundle_path"],
                "root_pubkey_hex": evidence_res["root_pubkey_hex"],
                "cwrf_root_pubkey_hex": evidence_res["root_pubkey_hex"],
                "cwrf_merkle_root": evidence_res["merkle_root_hex"],
                "verify_bundle_python_ok": bool(evidence_res["verify_python"].get("ok")),
                "verify_bundle_cli_ok": bool(evidence_res["verify_cli_ok"]),
                "wal_records_verified": evidence_res["wal_records_verified"],
                "cap_v2_signatures_verified": evidence_res["cap_v2_signatures_verified"],
            },
            "cost": {
                "stage1_sec": stage1_sec,
                "stage2_sec": stage2_sec,
                "wall_sec": total_wall_sec,
                "derived_usd": None,
                "billed_usd": "unknown",
            },
        }
    )

    receipt_path = out_dir / "receipt_ac_jepa.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[ac-jepa] DONE in {total_wall_sec:.2f}s | receipt={receipt_path}")
    print(f"[ac-jepa] Gates: {json.dumps(gates)}")
    if not (
        gates["G0.1_wpack_integrity"]
        and gates["G0.2_qa_gate"]
        and gates["G0.3_overlay_link_integrity"]
        and gates["G0.4_cowrie_evidence_verify"]
        and gates["E1.G1_cwsp_fail_closed"]
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
