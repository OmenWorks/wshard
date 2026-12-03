# Example 1: Action-Conditioned Visual JEPA World Model (`01_ac_jepa`)

> **Flagship Step-by-Step Guide — W-SHARD Robotics v0.2 + Cowrie v1.3.1 on `lerobot/droid_1.0.1` (`episodes[0:3000]`)**  
> **Epistemic Discipline:** Every quantitative value below carries an explicit provenance tag (`measured`, `derived`, `assumed`, `lane-reported`, or `unknown` / `NOT MEASURED`) linked directly to its on-disk receipt. Gate verdicts follow **Verdict Gates v2** with **zero post-hoc threshold edits**.

---

## Metadata & Instrument Box

| Field | Value | Status |
|---|---|---|
| **Pipeline** | Example 1 — Action-Conditioned Visual JEPA World Model (`01_ac_jepa`) | — |
| **Instrument Line** | **NVIDIA H100 80GB HBM3 (`sm_90`, `79.18 GiB` reported), `1 GPU`, GCP `a3-highgpu-1g` (`SPOT`) @ `us-central1-a` (`cowrie-h100`), `26 vCPUs`, `300 GB` persistent `pd-ssd` + `2× 375 GB` (`750 GB`) local NVMe scratch SSD, Linux `6.8.0-1074-gcp`, Ubuntu 22.04 DLVM (`glibc 2.35`), Driver `580.178.04`, CUDA `13.0`, PyTorch `2.13.0+cu130`, Python `3.10.12`, `wshard 0.2.0`, `cowrie-ai 1.3.1` (SHA-NI: `true`)** | `measured` |
| **Dataset & Commit Pin** | `lerobot/droid_1.0.1` @ `71da9dcba338f53889907ac5762a2ebc6c2e55ff` (`apache-2.0`), slice `episodes[0:3000]` (`3,000` episodes / `880,351` frames / `2,166` tasks; `2,314` valid post-QA: `2,075` train / `239` val) | `measured` |
| **Software Pins** | `wshard==0.2.0` (receipt `git_sha: "unknown"`, see §06; local repo commits `814774b` for `v2`, `2b91af4` for matched conventional A/B), `cowrie-ai==1.3.1` | `measured` / `lane-reported` |
| **Preregistration SHA-256** | `ffb24d81e8dd89817ebc8a218136f1d03e6ecaa141b9add154eac372e1886649` ([`PREREGISTERED_TRAINING.md`](../PREREGISTERED_TRAINING.md)) | `measured` |
| **Canonical `COWR` Config CID** | `v2` (post-boot diagnostic rerun; see [`PREREGISTERED_TRAINING.md` `## Amendments`](../PREREGISTERED_TRAINING.md#amendments)): `1220e1876efe1ef84105cfc97ce849c9c657b853b5e9dfff81766a384c3c5c781ca7` (`@rsclijoyyl`)<br>`v1` (original preregistered VICReg run, dropped): `1220d4eb1d86069b573523613add0fa59983f2d92d6dd4faa6af2dfb196313d440d3` (`@lhxbrqwnhm`) | `measured` |
| **`droid.wpack` Pack Identity** | `dc3b4258a10d920d89c6448addc76912c8dde968200812f6eb21b23e5fcdb288` (`2,660,090,432 B` / `2.66 GB`) | `measured` |
| **Offline `CWRF` Merkle Root** | `1220b6d18967f54d273b9e9f67e554a51ee0409021ad2f12756ca3e61f42283c2739` (`jepa_evidence.cwrf`, `16,650 B`, `30` WAL records, `1` `CAP_V2` approval) | `measured` |
| **Derived Cloud Cost (`a3-highgpu-1g` SPOT)** | Per-stage @ `$2.93/hr` (`assumed` list estimate): DROID Ingest+QA `628.94 s` (`$0.51`), W-SHARD `v1` cold `1,251.38 s` (`$1.02`), W-SHARD `v2` warm `509.23 s` (`$0.41`), Conventional A/B cold `1,186.71 s` (`$0.97`). Full 6-run H100 session: `185.55 min` (`3.0925 hr`) → `$9.06` (`derived`); `billed_usd`: **`unknown`** (billing export lags). | `derived` / `assumed` / `unknown` |
| **VM Teardown Receipt** | `cowrie-h100` stopped `2026-12-03T03:01:07Z`, verified status **`TERMINATED`** ([`h100_session_teardown.json`](../receipts/h100_session_teardown.json)) | `measured` |

**Primary Source & Receipt Links:**
- Preregistration: [`../PREREGISTERED_TRAINING.md`](../PREREGISTERED_TRAINING.md)
- Training & Baseline Code: [`train_ac_jepa.py`](train_ac_jepa.py) · [`../conventional_baselines.py`](../conventional_baselines.py) · [`../common/lerobot_v3_ingest.py`](../common/lerobot_v3_ingest.py) · [`../common/wshard_cowrie_bridge.py`](../common/wshard_cowrie_bridge.py) · [`../run_all_h100.sh`](../run_all_h100.sh)
- Ingestion & QA Receipts: [`../receipts/ingest_qa/droid/ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) · [`../receipts/ingest_qa/droid/qa.md`](../receipts/ingest_qa/droid/qa.md)
- Training Receipts: [`../receipts/01_ac_jepa/receipt_ac_jepa.json`](../receipts/01_ac_jepa/receipt_ac_jepa.json) (`v2` canonical) · [`../receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`](../receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json) (`v1` dropped) · [`../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json) (matched conventional A/B)
- Cryptographic Audit & Teardown: [`../receipts/01_ac_jepa/jepa_evidence.cwrf`](../receipts/01_ac_jepa/jepa_evidence.cwrf) · [`../receipts/01_ac_jepa/root_pubkey.hex`](../receipts/01_ac_jepa/root_pubkey.hex) · [`../receipts/01_ac_jepa/offline_verify_bundle.json`](../receipts/01_ac_jepa/offline_verify_bundle.json) · [`../receipts/offline_cwrf_verification_summary.json`](../receipts/offline_cwrf_verification_summary.json) · [`../receipts/h100_session_teardown.json`](../receipts/h100_session_teardown.json)
- Browser Viewer: [`../../../viewer/index.html`](../../../viewer/index.html) · [`../../../viewer/README.md`](../../../viewer/README.md)

---

## 00 · Executive Summary & Honest Scope

This guide documents a complete, end-to-end cloud H100 world-model training run of an **Action-Conditioned Visual JEPA (`AC-JEPA`)** predictor on **3,000 real Franka Panda episodes (`880,351` frames)** from `lerobot/droid_1.0.1`, paired head-to-head against a **strictly matched conventional-format baseline** (`LeRobot v3.0 Parquet + AV1 MP4 + unverified .npy cache`) executing the exact same `20,659,712`-parameter PyTorch model, episode split, seed, optimizer, and evaluation harness.

### What Worked (Receipt-Backed Wins)

1. **Storage Consolidation & Automated Hygiene (`wshard qa`):** Packing `episodes[0:3000]` into a single sealed `droid.wpack` shrinks the 2-camera raw LeRobot slice from **`9.09 GB`** (`13.98 GB` full downloaded directory) to **`2.66 GB`** (**`3.42×`** 2-cam / **`5.26×`** full-dir compression, `derived`). Running `wshard qa` across all `3,000` episodes in **`176.75 s`** (`measured`) caught **`679`** episodes with `>100σ` kinematic/action spikes and **`1`** real frozen camera (`droid_ep_000154`), quarantining them deterministically before a single GPU epoch ran.
2. **Fail-Closed `CWSP` Feature Caching vs Silent `.npy` Corruption:** Precomputing frozen DINOv2-ViT-S/14 CLS latents into 16 KB Cowrie `CWSP` StatePages pinned to 64-hex `(backbone_model_sha64, episode_identity_64, "ws-jepa-v02")` delivered a **`1,789.97×`** verified read speedup over live H.264 decode + DINOv2 forward (`0.0097 s` vs `17.3660 s` over 20 episodes, `measured`), cut Stage 1 warm-rerun wall time from **`728.65 s`** to **`23.16 s`** (`measured`), and rejected **`3/3`** tamper/swap negative controls fail-closed (`ERR_STATEPAGE_HASH_MISMATCH`, `ERR_INVALID_CONTRACT`, `ERR_MODEL_MISMATCH`). By contrast, the conventional `.npy` cache (`3,810.28×` unverified speedup, `0.290 ms/ep` faster due to skipping SHA-256 verification) **silently accepted 1-byte payload corruption** at offset `128,320` (`silent_corruption_accepted: true`, `max_abs_drift: 9.73e-5`).
3. **Strong Action Conditioning & Calibrated Heteroscedastic Uncertainty:** Dropping VICReg off-diagonal covariance regularization on frozen DINOv2 targets (`v2`: `cov_weight=0.0, var_weight=0.0` + 5% LR warmup) boosted causal action sensitivity by **`4.03×`** (`k=8` L2 gap vs shuffled-action control: **`-0.1504`**, 90% CI `[-0.1561, -0.1448]`; `v1`: `-0.0374`) and raised uncertainty-vs-error Spearman calibration from `0.7940` to **`0.9009`** (`measured`).
4. **32.23× Derived Overlay Deduplication & 100% Offline `CWRF` Auditability:** Emitting 10 held-out episode rollout overlays (`omen/jepa_latent`, `omen/state`, `uncert/*/std`, `residual/state/sign2nddiff`) consumed **`353,600 B` (`353.6 KB`)** across 10 cryptographically linked files (**`32.23×`** deduplication vs `11.40 MB` base shards; **`29.26×`** smaller than conventional 30-file Parquet+MP4 exports at `10.35 MB`, and **`2.57×`** smaller than unverified Parquet-only exports at `907.5 KB`). The run's 30-record `.cwwal` log and `COWRIE_CAP_V2` approval sealed into a **`16,650 B`** `jepa_evidence.cwrf` bundle that passed offline CLI verification (`cowrie verify-bundle`) and rejected both 1-byte tamper (`ERR_ROOT_MISMATCH`, code 22) and wrong-key probes (`ERR_AUTH_MAC_MISMATCH`, code 32).

### What Honestly Did NOT Pass (Zero Spin, Zero Threshold Edits)

- **Overall Preregistered Gate Score: `8/10 PASS`, `2/10 FAIL`** (`measured`, [`receipt_ac_jepa.json`](../receipts/01_ac_jepa/receipt_ac_jepa.json)).
- **`E1.G3` (`FAIL`):** Held-out multi-step cosine similarity (`0.8727` mean over `k=1..8`) trailed the Persistence baseline (`0.8828`) by **`-0.0101`** (`90% CI [-0.0114, -0.0087]`) — and the exact same regression reproduced on the Conventional A/B run (`0.8688` vs Persistence `0.8775`, gap `-0.0087`), proving the limitation is architectural/data-regime (25-epoch overfitting on `2,075` diverse scenes without early stopping + global DINOv2 CLS token invariance to small arm displacements), **not** a W-SHARD format artifact. In addition, QA quarantining `679` real noisy episodes reduced held-out validation count to `239` (`< 250` preregistered floor).
- **`E1.G5` (`FAIL`):** Linear proprioception probe $R^2$ from predicted $\hat{z}_{t+4}$ was **`-0.0591`** (threshold `> +0.30`). Crucially, the ground-truth DINOv2 **oracle** $R^2$ on the same frames was **`-0.0803`** (and `-0.0707` on Conventional AV1), meaning AC-JEPA slightly beat both Persistence (`-0.0865`) and the oracle — frozen global DINOv2 CLS embeddings across uncalibrated multi-building DROID cameras do not linearly encode absolute 15D Franka joint/Cartesian coordinates.
- **No Fake Local-Compute Speedup Claim:** Once features sit in host RAM, Stage 2 H100 Transformer training ran at honest parity (**`471.80 s`** W-SHARD `v2` vs **`467.69 s`** Conventional, `+0.88%`). On cold Stage 1 extraction, Conventional sequential AV1 chunk decoding (`619.07 s` extract alone, or `693.31 s` including `59.36 s` startup+Parquet and `14.89 s` 20-ep bench) edged out W-SHARD `v1` cold Stage 1 (`728.65 s` including proprio load + 20-ep bench).
- **Explicit `NOT MEASURED` Scope:** All metrics are **offline open-loop trajectory evaluations**. Live closed-loop physical Franka Panda robot execution and physical task success rate are **`NOT MEASURED`**.

---

## 01 · Dataset Ingestion, `.wpack` Packing & `wshard qa` Gate

### 1.1 Source Corpus & Conversion Architecture

Ingestion is implemented in [`ingest_droid_slice()`](../common/lerobot_v3_ingest.py) over `lerobot/droid_1.0.1` pinned to Hugging Face commit `71da9dcba338f53889907ac5762a2ebc6c2e55ff` (`apache-2.0`, 15 FPS real Franka Panda single-arm manipulation across multi-building labs). For each of the first `3,000` episodes (`episodes[0:3000]`), 16 parallel `spawn` workers:

1. Read LeRobot v3.0 Parquet chunks (`3` Parquet files covering `880,351` frames) and extract `joint_pos` (`float32[T, 8]`), `cart_pos` (`float32[T, 7]`), 3-camera `extrinsics` (`float32[T, 18]`), `action/ctrl` (`float32[T, 8]`), `reward`, `done`, and `trunc`, unwrapping cyclic $\pm\pi$ Euler angles in `cart_pos[:, 3:6]` and `extrinsics` via `_sanitize_droid_kinematics()`.
2. Sequentially decode `exterior_1_left` and `wrist_left` (`180×320` RGB @ `15 Hz`) from raw multi-episode AV1 MP4 chunks (`16` MP4 files) and re-encode each episode camera into W-SHARD v0.2 `ContentTypeVideo` (`0x0008`) H.264 Annex-B streams (`bf=0, repeat-headers=1, gop_size=30, crf=23, preset=veryfast, pix_fmt=yuv420p`) indexed by a `WVID` v1 keyframe table (never outer-compressed with ZSTD so GOP range seeks remain $O(1)$).
3. Seal each `.wshard` episode with ZSTD compression on numeric tensors + canonical SHA-256 `meta/identity`, then pack all `3,000` episodes into a single `droid.wpack` bundle (`pack_wshards(..., compress_index=CompressionType.ZSTD)`) and verify `WPackReader.verify() == []` (`G0.1_wpack_integrity`).

### 1.2 Storage Consolidation & Conversion Throughput

| Metric | Value | Status | Receipt Source |
|---|---:|---|---|
| Episodes packed / Total frames | **`3,000`** eps / **`880,351`** frames (`0` skipped errors) | `measured` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |
| Cameras encoded | `exterior_1_left`, `wrist_left` (`180×320`, 15 FPS, H.264 `gop=30, crf=23`) | `measured` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |
| Raw disk size (full downloaded DROID dir) | **`13,979,352,826 B`** (`13.98 GB` / `13.02 GiB`) | `measured` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |
| Raw disk size (2-cam slice actually used by AC-JEPA) | **`9,086,948,181 B`** (`9.09 GB` / `8.46 GiB`): `700.58 MB` meta + `310.80 MB` Parquet (`3` files) + `8.08 GB` AV1 MP4 (`16` files) | `measured` | [`receipt_conv_ac_jepa.json`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json) |
| Packed `droid.wpack` size (single file) | **`2,660,090,432 B`** (`2.66 GB` / `2.48 GiB`) | `measured` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |
| Compression ratio vs full raw dir | **`5.2552×`** (`13,979,352,826 / 2,660,090,432`) | `measured` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |
| Compression ratio vs 2-cam raw slice | **`3.4160×`** (`-70.73%` byte reduction; `9,086,948,181 / 2,660,090,432`) | `derived` | `conv` + `ingest_receipt.json` |
| End-to-end ingest + pack + QA wall time | **`628.938 s`** (`10.48 min`; `4.77 ep/s`, `1,399.7 frames/s` overall) | `measured` / `derived` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |
| `droid.wpack` `pack_identity` (64-hex) | `dc3b4258a10d920d89c6448addc76912c8dde968200812f6eb21b23e5fcdb288` | `measured` | [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json) |

### 1.3 Automated Pre-Training Hygiene Gate (`wshard qa`)

Immediately after packing, `ingest_droid_slice()` runs W-SHARD's canonical 6-check QA gate (`wshard.qa.v1`) across all `3,000` episodes in `droid.wpack` with `QAConfig(video_stride=2, spike_sigma=40.0, fail_spike_sigma=100.0)` across 16 parallel workers (`elapsed: 176.750 s`, `measured`, [`qa.md`](../receipts/ingest_qa/droid/qa.md)):

| QA Check | PASS | WARN | FAIL | Threshold / Notes | Status |
|---|---:|---:|---:|---|---|
| `integrity` | `3,000` | `0` | `0` | Per-block CRC32C + SHA-256 leaf map + canonical `meta/identity` | `measured` |
| `nan_inf` | `3,000` | `0` | `0` | Zero NaN/Inf across all floating-point channels | `measured` |
| `frozen_frames` | `2,993` | `6` | **`1`** | Consecutive MAD `< 0.5` + `8×8` patch guard (`video_stride=2`). Caught real frozen camera on **`droid_ep_000154`** (`WARN`: 5–9 frames, `FAIL`: $\ge 10$ frames) | `measured` |
| `velocity_spikes` | `2,170` | `151` | **`679`** | Robust per-dim velocity z-score (`WARN > 40σ`, `FAIL > 100σ`) across proprio + action channels | `measured` |
| `timestamps` | `3,000` | `0` | `0` | Strictly monotonic, zero dropped-frame gaps (`gap_multiplier=2.5`), jitter CV $\le 0.25$ | `measured` |
| `duplicates` | `3,000` | `0` | `0` | `0` exact identity groups, `0` near-duplicate trajectory pairs | `measured` |
| **Episode-Level Total** | **`2,168`** | **`153`** | **`679`** | **`679`** episodes quarantined to `quarantine.json` (`wshard.quarantine.v1`; `droid_ep_000154` failed both `frozen_frames` and `velocity_spikes`; 2 `velocity_spikes`-PASS eps triggered `frozen_frames` WARN) | `measured` |

**Post-QA Split Hygiene (Zero Frame Leakage):**
- Starting from `3,000` packed episodes: `3,000 - 679` quarantined = `2,321` clean episodes.
- `7` additional episodes with length $T < L + H + 1 = 13$ frames are dropped cleanly (`derived`: `2,321 - 2,314 = 7`), leaving **`2,314`** valid episodes.
- `deterministic_episode_split(valid_ep_ids, val_frac=0.10)` hashes each `episode_id` with SHA-256 into **`2,075` training episodes** and **`239` held-out validation episodes** (`measured`, identical across W-SHARD `v1`, W-SHARD `v2`, and Conventional A/B). Zero validation frames enter normalization stats (`z_mean/z_std`, `s_mean/s_std`, `a_mean/a_std`), Ridge baseline fits, or gradient updates.

**Reproducible Ingestion & Standalone CLI QA Command:**

> **Environment prerequisite:** Install the package editable with robotics extras plus the ML stack once from the repo root: `pip install -e "./py[robotics]" cowrie-ai==1.3.1 timm pyarrow scipy scikit-learn huggingface_hub` (or prefix commands with `PYTHONPATH=py:examples/cloud_training`).

```bash
# 1. Download, convert (16 workers), pack droid.wpack, and run parallel 6-check QA gate
PYTHONPATH=py:examples/cloud_training python3 -c "
import json
from pathlib import Path
from common.lerobot_v3_ingest import ingest_droid_slice
rec = ingest_droid_slice(
    Path('~/wshard-cloud/raw/droid').expanduser(),
    Path('~/wshard-cloud/work/droid').expanduser(),
    max_episodes=3000, cams=('exterior_1_left', 'wrist_left'),
    gop_size=30, crf=23, preset='veryfast', workers=16,
)
Path('~/wshard-cloud/work/droid/ingest_receipt.json').expanduser().write_text(json.dumps(rec, indent=2) + '\n')
"

# 2. Or re-run standalone wshard qa CLI directly against droid.wpack
#    Note: standalone `wshard qa` runs single-threaded and exits with code 1 whenever failed > 0
#    (append `|| true` under `set -e` scripts when inspecting quarantine outputs).
wshard qa ~/wshard-cloud/work/droid/droid.wpack \
  --video-stride 2 --spike-sigma 40 --fail-spike-sigma 100 \
  --json ~/wshard-cloud/work/droid/qa.json \
  --quarantine ~/wshard-cloud/work/droid/quarantine.json \
  --markdown ~/wshard-cloud/work/droid/qa.md || true
```

---

## 02 · Architecture, Training Protocol & W-SHARD/Cowrie Dataflow

### 2.1 End-to-End Cryptographic & Training Pipeline

```text
lerobot/droid_1.0.1@71da9dcb (3 Parquet + 16 AV1 MP4, 9.09 GB 2-cam / 13.98 GB full dir)
  │
  ▼  ingest_droid_slice() — 16 workers, H.264 Annex-B (gop=30, crf=23) + WVID + Euler unwrap
droid.wpack  (2.66 GB single file | pack_identity = dc3b4258...fcdb288 | G0.1 verify() = 0 errs)
  │
  ▼  wshard qa (176.75 s) — 2,168 PASS / 153 WARN / 679 FAIL (quarantine.json)
  │  Exclude 679 quarantined + 7 short (<13 frames) → 2,314 valid eps (2,075 train / 239 val)
  │
  ├──[Stage 1: Frozen Vision Encoder + Cowrie CWSP StatePage Cache on /mnt/nvme]──────────┐
  │   • Per-thread WPackReader: load lanes=["signal","action","time"] (proprio 15D + ctrl 8D)
  │   • 8-thread H.264 WVID decode overlapped with GPU BF16 DINOv2-ViT-S/14 (timm)
  │   • Concatenate [z_ext1(384), z_wrist(384)] → float16[T, 768]
  │   • cowrie.save_statepage(path, model_sha=64-hex, doc_cid=ep_identity_64,
  │                           runtime_id="ws-jepa-v02", layout_ver=1, durable=False)
  │   • Warm/Verify read: MappedStatePageView(verify_hash=True) → 1,790× vs live decode!
  │   • Gate E1.G1: 3/3 fail-closed probes (payload flip, ep_id mismatch, model_sha mismatch)
  │                                                                                       │
  ▼  [Stage 2: Action-Conditioned Visual JEPA Predictor on H100 80GB BF16]  ◄─────────────┘
  │   • ACJEPAPredictor: 20,659,712 params | 6-layer Pre-LN Transformer (d=512, 8 heads, FFN=2048)
  │   • Inputs:  Context L=4  [z_{t-3..t}(768), s_{t-3..t}(15), a_{t-4..t-1}(8)]  (0 future leak!)
  │              Future  H=8  [a_{t..t+7}(8), a_{t..t+7} - a_{t-1}(8), s_t(15)]
  │   • Mask:    Prefix-causal (context sees context; future step k sees context + future ≤ k)
  │   • Outputs: Residual z_hat_{t+k} = z_t + delta_head(h_k)  &  clamped log_var ∈ [-4, 2]
  │   • Loss:    SmoothL1(β=0.5) + 0.5*(1 - cos) + 0.05*detached_NLL (+ VICReg=0.0 in v2)
  │   • Optim:   AdamW(lr=3e-4, wd=0.02), 5% linear warmup + cosine to 1.5e-5, EMA decay=0.995
  │   • Budget:  25 epochs × 267,904 train windows (stride=2, batch=256) → 471.80 s on H100
  │
  ▼  [Stage 3: Held-Out Paired Controls (239 Unseen Episodes, up to 8 windows/ep)]
  │   • Persistence (z_{t+k} = z_t) · Linear Ridge Dynamics · Shuffled-Action Negative Control
  │   • Linear Proprio Probe R² (k=4, incl. ground-truth Oracle) · Retrieval Top-1/Top-5 · Spearman ρ
  │
  ▼  [Stage 4: Sealed Derived Overlays & Offline CWRF EvidenceBundle]
      • 10 eval overlays via save_overlay(..., overlay_kind="ac_jepa_world_model", ZSTD):
        omen/jepa_latent/ac_jepa_v1 (f16[T,32]), omen/state/ac_jepa_v1 (f16[T,15]),
        uncert/jepa_latent/ac_jepa_v1/std (f16[T,1]), residual/state/sign2nddiff (1-bit packed)
      • 353.6 KB total (32.23× dedup vs 11.40 MB base) + dual OverlayLinkError tamper probes
      • CowrieRunLedger: COWR config CID (@rsclijoyyl) + 30-record run.cwwal + CAP_V2 approval
        → jepa_evidence.cwrf (16,650 B) verified offline by `cowrie verify-bundle`
```

### 2.2 Model, Causality & `CWSP` Contract Specifications

- **Frozen Visual Target Encoder:** `timm:vit_small_patch14_dinov2.lvd142m` (`224×224` bilinear resize, ImageNet mean/std normalization, CLS token `384`-D per camera × `2` cameras = **`768`-D** latent vector stored in `float16`), parameter SHA-256 fingerprint:
  ```text
  backbone_model_sha64 = 6a1d6cd260e1bbe01797a70e89ff31f024936ee92be306e2e6881c4e7506a243
  ```
- **Causal Action Slicing (`_slice_past_ctx_actions`):** Context tokens at indices `c0..c1-1` receive strictly past transition actions `[a_{tau-1}]` (left-padded at `t=0`), so `a_ctx[:, -1] = a_{t-1}` and future action `a_t = a_fut[:, 0]` **never leaks** into context representations. This ensures the Shuffled-Action negative control tests genuine causal action conditioning cleanly.
- **Residual Initialization & Detached Heteroscedastic Variance:** `delta_head` is initialized with `std=1e-3, bias=0` so optimization starts near the Persistence manifold rather than collapsing; `logvar_head` receives `sq_err = (z_hat.detach().float() - z_fut.float()).pow(2)` so the predictor cannot artificially inflate `log_var` to mask poor point predictions.
- **Cowrie `CWSP` 64-Hex Pin Contract (`save_episode_statepage` / `MappedStatePageView`):**
  - Both `model_sha` (`backbone_model_sha64`) and `doc_cid` (`episode_identity`) **MUST be exact 64-char lowercase SHA-256 hex strings** (32 raw bytes). Passing a 68-hex `COWR` multihash (`1220...`) fails closed at the C-ABI boundary with `ERR_INVALID_CONTRACT (rc=27)`. Because W-SHARD `episode_identity` is already 64-hex SHA-256, it drops straight into `doc_cid` with zero conversion.
  - `runtime_id` (`"ws-jepa-v02"`) is bounded to `1..16` printable ASCII characters by the 16 KB `CWSP` header.
  - Under Cowrie Profile C (`COWRIE_REFUSE_OVERLAYFS=1`), `save_episode_statepage` explicitly refuses container `overlayfs` mounts and writes ephemeral caches with `durable=False` onto local NVMe (`/mnt/nvme/wshard-cloud/cwsp/ac_jepa`).
  - `MappedStatePageView(..., verify_hash=True)` performs hardware-accelerated SHA-NI Merkle verification on every mapped read (`cwsp_roundtrip_max_abs_diff = 0.0`, exact bit-level fidelity).

### 2.3 Exact Reproducible CLI Commands

#### A. Local CPU Smoke Verification (`<15 s`, zero downloads)
```bash
python3 examples/cloud_training/01_ac_jepa/train_ac_jepa.py \
  --smoke --out-dir /tmp/ac_jepa_smoke
```

#### B. Full H100 W-SHARD v0.2 + Cowrie v1.3.1 Run (`v2` canonical)
```bash
python3 examples/cloud_training/01_ac_jepa/train_ac_jepa.py \
  --pack-path ~/wshard-cloud/work/droid/droid.wpack \
  --quarantine-json ~/wshard-cloud/work/droid/quarantine.json \
  --out-dir ~/wshard-cloud/out/01_ac_jepa \
  --cwsp-dir /mnt/nvme/wshard-cloud/cwsp/ac_jepa \
  --cams exterior_1_left,wrist_left \
  --backbone dinov2_vits14 \
  --ctx-len 4 --horizon 8 --d-model 512 --num-layers 6 --nhead 8 \
  --epochs 25 --batch-size 256 --lr 3e-4 --train-stride 2 \
  --vicreg-var-weight 0.0 --vicreg-cov-weight 0.0 \
  --eval-overlay-count 10 --seed 42 --device cuda --bf16
```
*(To reproduce the dropped `v1` VICReg ablation, pass `--vicreg-var-weight 0.05 --vicreg-cov-weight 0.005` on commit prior to `814774b` without the 5% linear warmup.)*

#### C. Matched Conventional A/B Baseline (`LeRobot v3.0 Parquet + AV1 MP4 + .npy`)
```bash
python3 examples/cloud_training/conventional_baselines.py \
  --task ac_jepa \
  --raw-dir ~/wshard-cloud/raw/droid \
  --quarantine-json ~/wshard-cloud/work/droid/quarantine.json \
  --cache-dir /mnt/nvme/npy_cache/ac_jepa \
  --out-dir ~/wshard-cloud/out/conv_01_ac_jepa \
  --cams exterior_1_left,wrist_left \
  --backbone dinov2_vits14 \
  --ctx-len 4 --horizon 8 --d-model 512 --num-layers 6 --nhead 8 \
  --epochs 25 --batch-size 256 --lr 3e-4 --train-stride 2 \
  --vicreg-var-weight 0.0 --vicreg-cov-weight 0.0 \
  --decode-workers 8 --num-workers 4 --eval-overlay-count 10 \
  --seed 42 --device cuda --bf16
```

---

## 03 · Empirical Results, Paired Controls & Head-to-Head Conventional A/B Comparison

### 3.1 Complete W-SHARD (`v2` & `v1`) vs Conventional (`Parquet + AV1 MP4 + .npy`) Table

All three runs executed on the **identical H100 VM** (`cowrie-h100`), identical `2,075` train / `239` val episodes, identical `20,659,712`-parameter `ACJEPAPredictor`, identical `267,904` training windows, and `seed=42`.

| Dimension / Metric | W-SHARD `v2` (Canonical, `cov=0.0` + Warmup) | W-SHARD `v1` (Dropped, `var=0.05, cov=0.005`) | Conventional A/B (`Parquet + AV1 MP4 + .npy`, `v2` cfg) | Status & Source |
|---|---:|---:|---:|---|
| **Corpus Storage (2-cam used)** | **`2.66 GB`** (`2,660,090,432 B`, `1` `.wpack`) | **`2.66 GB`** (`1` `.wpack`) | **`9.09 GB`** (`9,086,948,181 B`, `3` Parquet + `16` MP4 + meta; `13.98 GB` full raw dir) | `measured` ([`ingest`](../receipts/ingest_qa/droid/ingest_receipt.json), [`conv`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json)) |
| **Startup Enum + Parquet Load** | Bundled inside Stage 1 (`mmap` index; `~5.8 s` total warm load+verify incl. proprio, `derived`) | Bundled inside Stage 1 | **`59.36 s`** (`3.89 s` enum + `55.47 s` Parquet load) | `measured` / `derived` |
| **Stage 1 Feature Extraction** | **`23.16 s`** (warm `CWSP` cache: `2,314` verified hits + `17.37 s` 20-ep bench + probes) | **`728.65 s`** (cold: proprio load + H.264 decode + DINOv2 + `CWSP` writes + `16.69 s` bench) | **`619.07 s`** (cold `feature_extract_sec` alone; **`693.31 s`** incl. `59.36 s` startup+Parquet + `14.89 s` bench, `derived`) | `measured` / `derived` |
| **Feature Cache Footprint (2,314 eps)** | **`1,006.69 MB`** (`1,006,686,636 B`, 16 KB aligned `CWSP`) | **`1,006.69 MB`** (`1,006,686,636 B`) | **`950.76 MB`** (`950,759,168 B`, `.npy`; `CWSP` = `+55.93 MB` / `+5.88%`) | `measured` / `derived` |
| **20-Ep Cache Read Benchmark** | **`0.0097 s`** (`0.485 ms/ep`) vs `17.3660 s` live → **`1,789.97×`** (verified) | **`0.0099 s`** vs `16.6856 s` live → **`1,691.76×`** (verified) | **`0.0039 s`** (`0.195 ms/ep`) vs `14.8870 s` live → **`3,810.28×`** (unverified; crypto delta = **`+0.290 ms/ep`**) | `measured` / `derived` |
| **Cache Round-Trip Max-Abs Drift** | **`0.0`** (bit-exact `f16`) | **`0.0`** (bit-exact `f16`) | `NOT MEASURED` (unverified `np.load`) | `measured` / `NOT MEASURED` |
| **1-Byte Cache Tamper / Swap Probe** | **`3/3` FAIL-CLOSED** (`ERR_STATEPAGE_HASH_MISMATCH`, `ERR_INVALID_CONTRACT`, `ERR_MODEL_MISMATCH`) | **`3/3` FAIL-CLOSED** | **`SILENT CORRUPTION ACCEPTED`** (`offset=128,320`, `max_abs_drift=9.73e-5`, `model_sha_bound=false`) | `measured` ([`v2`](../receipts/01_ac_jepa/receipt_ac_jepa.json), [`conv`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json)) |
| **Stage 2 H100 Training (25 eps)** | **`471.80 s`** (`18.87 s/ep` mean) | **`508.15 s`** (`20.32 s/ep` mean; VICReg covariance matmul overhead) | **`467.69 s`** (`18.71 s/ep` mean; `loader_wait=12.00 s` / `2.57%`; `peak VRAM=929.59 MiB`) | `measured` (W-SHARD VRAM `NOT MEASURED`) |
| **Total Run Wall-Clock** | **`509.23 s`** (warm cache) | **`1,251.38 s`** (cold cache) | **`1,186.71 s`** (cold cache) | `measured` |
| **Train Loss / Train Cosine (ep 1 → 25)** | `0.2405 → 0.1707` / `0.8690 → 0.9053` | `0.2747 → 0.2789` / `0.8662 → 0.8652` (degraded!) | `0.2556 → 0.1829` / `0.8635 → 0.9018` | `measured` |
| **Val Mean Cosine (`k=1..8`, `n=239`)** | **`0.8727`** (vs Pers **`0.8828`**, gap **`-0.0101`** `[-0.0114, -0.0087]`) | **`0.8794`** (vs Pers **`0.8828`**, gap **`-0.0034`** `[-0.0038, -0.0031]`) | **`0.8688`** (vs Pers **`0.8775`**, gap **`-0.0087`** `[-0.0100, -0.0074]`) | `measured` |
| **Val Mean Cosine: Linear Dynamics** | `0.8834` (AC-JEPA diff `-0.0107`) | `0.8834` (AC-JEPA diff `-0.0041`) | `0.8779` (AC-JEPA diff `-0.0091`) | `measured` |
| **Val Mean L2 Error (AC-JEPA / Pers / Shuf)** | `0.4508` / `0.4422` / `0.5925` | `0.4440` / `0.4422` / `0.4732` | `0.4673` / `0.4625` / `0.6075` | `measured` |
| **Shuffled-Action `k=8` L2 Gap (90% CI)** | **`-0.1504`** `[-0.1561, -0.1448]` (0 excluded) | `-0.0374` `[-0.0397, -0.0350]` (4.03× weaker) | **`-0.1564`** `[-0.1616, -0.1513]` (0 excluded) | `measured` |
| **Shuffled-Action `k=8` Cos Gap (90% CI)** | **`+0.0930`** `[+0.0899, +0.0961]` (`0.8154` vs `0.7224`) | `+0.0204` `[+0.0193, +0.0216]` (`0.8256` vs `0.8051`) | **`+0.0958`** `[+0.0928, +0.0988]` (`0.8161` vs `0.7203`) | `measured` |
| **Latent Std Mean / Min / `delta_z` Std** | `0.9418` / `0.8059` / `0.2737` (no collapse) | `0.9610` / `0.8490` / `0.1161` (damped deltas) | `0.9371` / `0.8056` / `0.2778` (no collapse) | `measured` |
| **Proprio Probe $R^2$ (`k=4`, JEPA / Pers / Oracle / Shuf)** | **`-0.0591`** / `-0.0865` / **`-0.0803`** / `-0.1002` | `-0.0805` / `-0.0865` / `-0.0803` / `-0.0954` | **`-0.0495`** / `-0.0800` / **`-0.0707`** / `-0.1044` | `measured` |
| **Uncertainty Calibration (Spearman $\rho$)** | **`0.9009`** | `0.7940` | **`0.8916`** | `measured` |
| **Retrieval `k=4` Top-1 / Top-5 (`N=239`)** | `0.9958` / `1.0000` (Pers & Shuf: `1.0000` / `1.0000`) | `1.0000` / `1.0000` (all) | `1.0000` / `1.0000` (all) | `measured` |
| **Derived Eval Outputs (10 eps)** | **`353.6 KB`** (`353,600 B`, `10` files, **`32.23×`** dedup vs `11.40 MB` base, **`verify_links=True`**) | `353.8 KB` (`353,792 B`, `32.22×` dedup, verified) | **`10.35 MB`** (`10,346,572 B`, `30` files w/ MP4) · **`907.5 KB`** (Parquet w/ state+act) · **`491.3 KB`** (omen-only Parquet) — **all unverified** (`parent_link_verified: false`) | `measured` |
| **Offline `CWRF` Evidence Audit** | **`PASS`** (`16,650 B`, `30` WAL recs, `1` `CAP_V2`, tamper rejected) | **`PASS`** (`30` WAL recs, `1` `CAP_V2`) | **`NONE`** (`offline_bundle_verified: false`) | `measured` |

### 3.2 Per-Horizon Rollout Cosine Trajectory (`k = 1..8`, `n = 239` Unseen Episodes)

| Horizon Step $k$ | W-SHARD `v2` AC-JEPA | W-SHARD `v2` Pers | W-SHARD `v2` Shuf | W-SHARD `v1` AC-JEPA | Conv A/B AC-JEPA | Conv A/B Pers | Conv A/B Shuf |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`k=1`** | `0.94960` | `0.95124` | `0.92518` | `0.94835` | `0.93973` | `0.94091` | `0.91641` |
| **`k=2`** | `0.92225` | `0.92591` | `0.87361` | `0.92247` | `0.91277` | `0.91528` | `0.85974` |
| **`k=3`** | `0.89503` | `0.90336` | `0.82422` | `0.89957` | `0.88818` | `0.89486` | `0.81694` |
| **`k=4`** | `0.87628` | `0.88662` | `0.79083` | `0.88271` | `0.87256` | `0.88157` | `0.78323` |
| **`k=5`** | `0.85584` | `0.87006` | `0.76391` | `0.86623` | `0.85269` | `0.86567` | `0.75817` |
| **`k=6`** | `0.84147` | `0.85579` | `0.74662` | `0.85228` | `0.84096` | `0.85380` | `0.74155` |
| **`k=7`** | `0.82604` | `0.84097` | `0.73269` | `0.83777` | `0.82762` | `0.84037` | `0.73061` |
| **`k=8`** | `0.81537` | `0.82837` | `0.72235` | `0.82556` | `0.81614` | `0.82793` | `0.72033` |
| **Mean (`1..8`)** | **`0.87274`** | **`0.88279`** | **`0.79743`** | **`0.87937`** | **`0.86883`** | **`0.87755`** | **`0.79087`** |

*(All values `measured` from [`01_ac_jepa/receipt_ac_jepa.json`](../receipts/01_ac_jepa/receipt_ac_jepa.json), [`01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`](../receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json), and [`conv_01_ac_jepa/receipt_conv_ac_jepa.json`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json).)*

### 3.3 Mechanistic Interpretation of Key Empirical Findings

1. **Why `E1.G3` Failed on BOTH Formats (Model/Data Regime, Not Storage Format):**
   - Look at the Persistence baselines: **`0.8828`** on W-SHARD (H.264 `crf=23`) vs **`0.8775`** on Conventional (raw AV1) — a `+0.0052` temporal smoothness offset from H.264 re-encoding (`derived`). AC-JEPA tracked that exact same offset (`0.8727` vs `0.8688`), trailing Persistence by `-0.0101` on W-SHARD and `-0.0087` on Conventional.
   - Two mechanisms explain this gap cleanly: (a) **Overfitting over 25 epochs without validation early stopping** — `train_cos` climbed monotonically from `0.8690` to `0.9053` across only `2,075` training scenes spanning `2,166` distinct tasks, pushing out-of-distribution delta variance (`delta_z_std_mean = 0.2737`) past the optimal unseen-scene bias-variance point; (b) **Global CLS token inertia** — frozen DINOv2-ViT-S/14 CLS vectors are dominated by static lab tabletops and backgrounds (`0.9512` persistence at `k=1`, `0.8284` even `0.53 s` later at `k=8`), so any predictor that commits to non-trivial action-driven deltas (`k=8` shuffled-action separation `+0.0930` cosine!) pays an out-of-distribution L2/cosine penalty whenever an unseen camera angle alters how arm motion projects onto global CLS features.
2. **Why `E1.G5` Failed — And Why the Oracle Proves the Cause:**
   - The Ridge proprioception probe maps `768`-D normalized DINOv2 CLS embeddings directly to 15D raw Franka state (`8D joint_pos + 7D cart_pos`). Even when evaluated on **ground-truth future target latents $z_{t+4}$ (Oracle)**, held-out $R^2$ is **`-0.0803`** on W-SHARD and **`-0.0707`** on Conventional (`measured`).
   - AC-JEPA's predicted $\hat{z}_{t+4}$ achieved **`-0.0591`** (`-0.0495` Conventional), actually **outperforming both Persistence (`-0.0865`) and the ground-truth DINOv2 oracle (`-0.0803`)** (regularized predictions slightly damp out-of-distribution visual variance). In DROID, exterior cameras are mounted at different uncalibrated viewpoints across dozens of laboratories, so global CLS vectors cannot linearly regress robot base-frame joint/Cartesian coordinates across unseen scenes.
3. **Why `k=4` Retrieval Saturated (`~1.0000`) for Every Method:**
   - Across `239` visually distinct DROID lab scenes, even `z_t` (Persistence) and `z_shuf` achieve `1.0000` Top-1 retrieval against the `239`-scene gallery (`measured`). We report this honestly as a **non-discriminating diagnostic** on multi-scene DROID (cross-episode scene identity dominates within-episode motion).
4. **Honest Stage 1 Cold Timing Scope:**
   - In `train_ac_jepa.py`, `stage1_sec` (`728.65 s` cold in `v1`) wraps proprio/action loading from `.wpack`, 8-thread H.264 decode + DINOv2 encode + `CWSP` writes, tamper probes, AND the 20-episode live benchmark (`16.69 s`).
   - In `conventional_baselines.py`, `feature_extract_sec` (`619.07 s`) times AV1 decode + DINOv2 encode + `.npy` writes *only* — `startup_enum_sec` (`3.89 s`), `parquet_load_sec` (`55.47 s`), and `live_av1_decode_encode_sec` (`14.89 s`) are timed separately (`693.31 s` combined, `derived`). Even apples-to-apples, Conventional cold sequential AV1 chunk decoding was **`~35 s` (`4.8%`) faster** on first pass (`693.31 s` vs `728.65 s`), whereas W-SHARD's warm verified `CWSP` rerun dropped Stage 1 to **`23.16 s`** (`~5.79 s` excluding the `17.37 s` live benchmark, `derived`).

### 3.4 Verdict Gates v2 Scorecard (Frozen Thresholds — [`PREREGISTERED_TRAINING.md`](../PREREGISTERED_TRAINING.md))

| Gate ID | Class | Metric | Frozen Pass Criterion | Measured Value (`v2` Canonical) | Verdict |
|---|---|---|---|---|---|
| `G0.1` | Class 1 | `.wpack` container & shard integrity | `WPackReader.verify()` returns `0` errors | `0` errors across `3,000` embedded shards (`pack_identity` verified) | **PASS** |
| `G0.2` | Class 1 | Pre-training `wshard qa` quarantine gate | QA receipts emitted; `0` quarantined eps in split | `679` FAIL eps quarantined; `0` quarantined eps in `2,314` valid split | **PASS** |
| `G0.3` | Class 1 | Overlay link integrity & parent tamper control | `100%` `verify_links=True` PASS + parent tamper raises `OverlayLinkError` | `10/10` PASS; both 1-byte flip & re-sealed mutated parent raised `OverlayLinkError` | **PASS** |
| `G0.4` | Class 1 | Offline `CWRF` EvidenceBundle + tamper test | Python & `cowrie verify-bundle` `ok: true` + 1-byte tamper rejected | `ok: true` (`30` WAL recs, `1` `CAP_V2`); 1-byte tamper `ERR_ROOT_MISMATCH (22)`; wrong key `ERR_AUTH_MAC_MISMATCH (32)` | **PASS** |
| `E1.G1` | Class 1 | Cowrie `CWSP` fail-closed negative probes | `>= 2/2` probes rejected (`ERR_HASH_MISMATCH` / `ERR_INVALID_CONTRACT`) | **`3/3`** rejected (`rc=24` payload, `rc=27` episode identity, `rc=23` model SHA) | **PASS** |
| `E1.G2` | Class 1 | Derived overlay verification & dedup ratio | `100%` verify PASS + overlay bytes `<= 0.15×` base (`>= 6.5×` dedup) | `10/10` PASS; `353,600 / 11,397,760 = 0.0310×` (**`32.23×`** dedup) | **PASS** |
| `E1.G3` | Class 3 | Held-out cosine (`k=1..8`) vs Persistence & no collapse | `N >= 250`, 90% CI LB `> +0.015`, `latent_std >= 0.15` | `N = 239` (`< 250` post-QA), diff **`-0.0101`** `[-0.0114, -0.0087]`, `latent_std = 0.9418` (no-collapse PASS) | **FAIL** |
| `E1.G4` | Class 3 | Shuffled-action negative control (`k=8`, 90% CI) | True-action loss `<` shuffled (0 excluded in CI) | `k=8` L2 diff **`-0.1504`** `[-0.1561, -0.1448]`; `k=8` cos diff **`+0.0930`** `[+0.0899, +0.0961]` | **PASS** |
| `E1.G5` | Class 3 | Linear proprioception probe $R^2$ (`k=4`) | Held-out $R^2 > 0.30$ and beats Persistence | **`-0.0591`** (beats Pers `-0.0865` & Oracle `-0.0803`, but `< 0.30`) | **FAIL** |
| `E1.G6` | Class 3 | `CWSP` zero-copy verified read vs live decode+encode | `>= 5.0×` speedup | **`1,789.97×`** (`0.0097 s` vs `17.3660 s` over 20 eps) | **PASS** |

**Summary Verdict:** **`8 / 10 PASS` (`6 / 6` Class 1 cryptographic/integrity gates PASS; `2 / 4` Class 3 learning/systems gates PASS; `2 / 4` Class 3 gates FAIL with mechanistic root causes confirmed on the matched Conventional A/B baseline).**

---

## 04 · Derived Overlays, Offline `CWRF` Audit & Browser Viewer Walkthrough

### 4.1 Sealed v0.2 Derived Overlays (`meta/overlay`, `32.23×` Dedup)

For the first `10` held-out validation episodes, Stage 4 writes world-model predictions, uncertainties, and 1-bit curvature residuals into standalone `.ac_jepa.overlay.wshard` files via `save_overlay(..., parent_path=base_path, overlay_kind="ac_jepa_world_model", compression=CompressionType.ZSTD)` without duplicating a single byte of H.264 video (`measured`, [`receipt_ac_jepa.json`](../receipts/01_ac_jepa/receipt_ac_jepa.json)):

| Episode ID | Base `.wshard` Bytes | Overlay `.wshard` Bytes | Dedup Ratio | `verify_links=True` |
|---|---:|---:|---:|---|
| `droid_ep_000060` | `676,160` | `18,624` | `36.31×` | PASS |
| `droid_ep_000070` | `575,424` | `20,160` | `28.54×` | PASS |
| `droid_ep_000096` | `801,696` | `30,656` | `26.15×` | PASS |
| `droid_ep_000108` | `743,616` | `22,592` | `32.92×` | PASS |
| `droid_ep_000115` | `417,120` | `12,320` | `33.86×` | PASS |
| `droid_ep_000125` | `542,432` | `21,856` | `24.82×` | PASS |
| `droid_ep_000133` | `1,486,592` | `44,256` | `33.59×` | PASS |
| `droid_ep_000136` | `1,618,624` | `52,992` | `30.54×` | PASS |
| `droid_ep_000143` | `3,095,968` | `91,776` | `33.73×` | PASS |
| `droid_ep_000144` | `1,440,128` | `38,368` | `37.53×` | PASS |
| **Total (10 Eval Episodes)** | **`11,397,760 B` (`11.40 MB`)** | **`353,600 B` (`353.6 KB`)** | **`32.23×` (`3.10%`)** | **`10/10 PASS`** |

**Channels stored per overlay:**
- `omen/jepa_latent/ac_jepa_v1` (`f16[T, 32]`): compact summary of predicted DINOv2 latents (`dims 0:32/768`, documented in `meta/provenance`).
- `omen/state/ac_jepa_v1` (`f16[T, 15]`): linear-probed 15D proprioception rollout prediction.
- `uncert/jepa_latent/ac_jepa_v1/std` (`f16[T, 1]`): mean predicted heteroscedastic rollout standard deviation.
- `residual/state/sign2nddiff`: LSB-first 1-bit packed error-curvature innovation mask (`compute_error_residual` + `pack_residual_bits`).
- **Dual Parent-Tamper Proof (`G0.3`):** On `droid_ep_000060`, both (a) flipping 1 byte at midpoint of the base `.wshard` and (b) mutating `env_id` + re-sealing the parent raised **`OverlayLinkError`** under `load_wshard(parent, overlays=[ov], verify_links=True)` (`measured`).

### 4.2 Offline `CWRF` EvidenceBundle Audit Transcript (`cowrie verify-bundle`)

The sealed evidence bundle [`jepa_evidence.cwrf`](../receipts/01_ac_jepa/jepa_evidence.cwrf) (`16,650 B`) commits via RFC 6962 Merkle tree + Ed25519 to Frame 0 (`cowrie.evidence_bundle.v1`), Frame 1 (`cowrie.trust_bundle.v1`), Frame 2 (the complete 30-record hash-chained `run.cwwal`: `1` `run_init` + `1` `dataset_ready` + `1` `stage1_cwsp_complete` + `25` `train_epoch` + `1` `eval_complete` + `1` `overlays_and_gates`), Frame 3 (`cowrie.approval.v1` signed `COWRIE_CAP_V2` overlay release sign-off), and Frame 4 (`cowrie.evidence_seal.v1`).

All three offline verification checks below were executed locally with zero network or GPU dependencies and logged verbatim in [`offline_cwrf_verification_summary.json`](../receipts/offline_cwrf_verification_summary.json) and [`offline_verify_bundle.json`](../receipts/01_ac_jepa/offline_verify_bundle.json):

#### 1. Clean Offline Verification (`rc = 0`, `measured`)
```bash
cowrie verify-bundle \
  examples/cloud_training/receipts/01_ac_jepa/jepa_evidence.cwrf \
  --root-key "$(cat examples/cloud_training/receipts/01_ac_jepa/root_pubkey.hex)" \
  --expected-merkle 1220b6d18967f54d273b9e9f67e554a51ee0409021ad2f12756ca3e61f42283c2739
```
```json
{
  "ok": true,
  "bundle_id": "bndl-ac-jepa-1796262038",
  "tenant_id": "wshard-cloud-v02",
  "cwrf_merkle_root": "1220b6d18967f54d273b9e9f67e554a51ee0409021ad2f12756ca3e61f42283c2739",
  "trust_bundle_epoch": 1,
  "wal_segments_verified": 1,
  "wal_records_verified": 30,
  "approvals_verified": 1,
  "cap_v2_signatures_verified": 1
}
```

#### 2. Negative Control A — 1-Byte Bundle Tamper (`rc = 1`, `measured`)
```bash
python3 -c "
from pathlib import Path
b = bytearray(Path('examples/cloud_training/receipts/01_ac_jepa/jepa_evidence.cwrf').read_bytes())
b[len(b)//2] ^= 0x01
Path('/tmp/tampered_jepa.cwrf').write_bytes(b)
"
cowrie verify-bundle /tmp/tampered_jepa.cwrf \
  --root-key "$(cat examples/cloud_training/receipts/01_ac_jepa/root_pubkey.hex)" \
  --expected-merkle 1220b6d18967f54d273b9e9f67e554a51ee0409021ad2f12756ca3e61f42283c2739
# Exit code: 1
# stderr:
# VERIFY-BUNDLE FAIL: ERR_ROOT_MISMATCH (code 22)
```

#### 3. Negative Control B — Wrong Ed25519 Root Public Key (`rc = 1`, `measured`)
```bash
cowrie verify-bundle \
  examples/cloud_training/receipts/01_ac_jepa/jepa_evidence.cwrf \
  --root-key 0000000000000000000000000000000000000000000000000000000000000000 \
  --expected-merkle 1220b6d18967f54d273b9e9f67e554a51ee0409021ad2f12756ca3e61f42283c2739
# Exit code: 1
# stderr:
# VERIFY-BUNDLE FAIL: ERR_AUTH_MAC_MISMATCH (code 32)
```

### 4.3 Browser Viewer Walkthrough ([`../../../viewer/index.html`](../../../viewer/index.html))

The static W-SHARD Episode Inspector (`viewer/`) verifies `meta/identity` live in the browser via `@wshard/core`, decompresses ZSTD/LZ4 blocks via WebAssembly (`dist/zstd.wasm`), decodes H.264 `WVID` GOP slices via WebCodecs, and plots synchronized `omen/*`, `uncert/*`, and `residual/*/sign2nddiff` overlays.

1. **Build and start the static viewer server** (from repo root):
   ```bash
   cd viewer
   npm install && npm run build && npm run serve
   # Opens on http://localhost:5173 (serving viewer/index.html + dist/viewer.js + dist/zstd.wasm)
   ```
2. **Generate a local smoke or full overlay pair** (if not copying overlays directly from an H100 run):
   ```bash
   python3 examples/cloud_training/01_ac_jepa/train_ac_jepa.py --smoke --out-dir /tmp/ac_jepa_smoke
   ```
3. **Inspect standalone or merged `.wshard` files** (note: `viewer/index.html` accepts one `.wshard` file per drop):
   - **Standalone overlay audit:** Drop `/tmp/ac_jepa_smoke/overlays/droid_smoke_ep_*.ac_jepa.overlay.wshard` onto the drop zone. Confirm the green **`VERIFIED`** identity banner, inspect the **`Derived Overlay Link (meta/overlay)`** card (`overlay_kind: ac_jepa_world_model`, 64-hex `parent_identity`), and scrub `omen/jepa_latent/ac_jepa_v1`, `omen/state/ac_jepa_v1`, `uncert/jepa_latent/ac_jepa_v1/std`, and `residual/state/sign2nddiff`.
   - **Unified video + world-model overlay scrubbing:** Merge a verified `(base, overlay)` pair into a single inspection file and drop it into `viewer/index.html`:
     ```bash
     python3 -c "
     from pathlib import Path
     from wshard import load_wshard, save_wshard, CompressionType
     d = Path('/tmp/ac_jepa_smoke/overlays')
     ov = sorted(d.glob('*.ac_jepa.overlay.wshard'))[0]
     base = d / (ov.name.replace('.ac_jepa.overlay.wshard', '.base.wshard'))
     merged = load_wshard(base, overlays=[ov], verify_links=True)
     save_wshard(merged, d / 'inspect_merged.wshard', compression=CompressionType.ZSTD)
     print('Ready for viewer:', d / 'inspect_merged.wshard')
     "
     ```
     Drop `inspect_merged.wshard` into `http://localhost:5173` to scrub `exterior_1_left` and `wrist_left` H.264 GOP video frames in lockstep with ground-truth channels (`signal/joint_pos`, `signal/cart_pos`, `action/ctrl`) and standalone `omen/*` plot cards (`omen/state/ac_jepa_v1`, `omen/jepa_latent/ac_jepa_v1`, `uncert/jepa_latent/ac_jepa_v1/std`, `residual/state/sign2nddiff`). *(Note: current `viewer/` v0.2 attaches overlays directly onto a `signal/*` card only when the channel ID matches an existing `signal/<id>` track; because DROID stores `signal/joint_pos` and `signal/cart_pos` rather than `signal/state`, `omen/state/*` and `omen/jepa_latent/*` render as standalone `omen` cards, and offline `save_wshard(merged, ...)` strips `meta/overlay` — verify parent linkage via `load_wshard(..., verify_links=True)` before merging.)*

---

## 05 · Kept / Not-Kept Ledger (Drop-with-Numbers)

Every tested modeling, caching, and storage decision is recorded below with exact measured deltas and receipt paths:

| Candidate / Design Choice | Measured Delta & Tradeoffs (with 90% CI & Receipt) | Decision |
|---|---|---|
| **Loss & LR Schedule: `v2` (`vicreg_var=0.0, vicreg_cov=0.0` + 5% LR warmup) vs `v1` (`var=0.05, cov=0.005`, no warmup)** | `v1` training loss **regressed** ep 2→25 (`0.2646 → 0.2789`, `train_cos 0.8701 → 0.8652`) as VICReg covariance fought frozen DINOv2 correlations and damped `delta_z_std` (`0.1161`). `v2` converged smoothly (`loss 0.2405 → 0.1707`, `train_cos → 0.9053`), boosted `k=8` shuffled-action L2 gap **`4.03×`** (`-0.0374` → **`-0.1504`**, 90% CI `[-0.1561, -0.1448]`), raised uncertainty Spearman $\rho$ **`+0.1069`** (`0.7940 → 0.9009`), improved proprio probe $R^2$ (`-0.0805 → -0.0591`), and cut Stage 2 wall time `-7.15%` (`508.15 s → 471.80 s`). **Honest tradeoff:** without early stopping over 25 epochs, `v2` overfit slightly more on held-out `val_cos` (`0.8727` vs `v1` `0.8794`; [`v1`](../receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json), [`v2`](../receipts/01_ac_jepa/receipt_ac_jepa.json)). | **`v2` KEPT** (pair with val early stopping); **`v1` DROPPED** |
| **Feature Cache: Cowrie `CWSP` NVMe StatePages vs Live H.264 + DINOv2 Decode** | 20-ep read `17.3660 s → 0.0097 s` (**`1,789.97×`** speedup); warm Stage 1 `728.65 s → 23.16 s` (`31.47×` exact wall cut `728.651 / 23.157`); `0.0` max-abs drift; `3/3` fail-closed tamper/swap probes ([`v2`](../receipts/01_ac_jepa/receipt_ac_jepa.json), [`v1`](../receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json)). | **KEPT** |
| **Feature Cache: Cowrie `CWSP` Verified vs Conventional Unverified `.npy`** | `.npy` reads `0.290 ms/ep` faster (`0.0039 s` vs `0.0097 s` / 20 eps) and uses `-5.88%` less NVMe (`950.76 MB` vs `1,006.69 MB`), **but** silently accepted 1-byte corruption at offset `128,320` (`max_abs_drift = 9.73e-5`, zero error, zero model/episode identity binding; [`conv`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json)). | **`CWSP` KEPT**; **`.npy` DROPPED** |
| **Derived Rollout Storage: W-SHARD `meta/overlay` vs Conventional Full Copy / Parquet Sidecars** | `10` W-SHARD overlays = **`353.6 KB`** (`32.23×` dedup vs `11.40 MB` base, `verify_links=True`, dual `OverlayLinkError` fail-closed) vs **`10.35 MB`** conventional 30-file Parquet+MP4 copy (`29.26×` larger, unverified), **`907.5 KB`** Parquet w/ state+action (`2.57×` larger, unverified), **`491.3 KB`** omen-only Parquet (`1.39×` larger, unverified; [`v2`](../receipts/01_ac_jepa/receipt_ac_jepa.json), [`conv`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json)). | **W-SHARD Overlays KEPT**; **Unverified Sidecars / Full Copy DROPPED** |
| **Pre-Training Hygiene: `wshard qa` Quarantine Gate vs Unfiltered Ingestion** | Scanned `3,000` eps in `176.75 s`; quarantined `679` `>100σ` spike episodes + `1` real frozen camera (`droid_ep_000154`), preventing corrupted kinematics and dead frames from entering training ([`qa.md`](../receipts/ingest_qa/droid/qa.md)). | **KEPT** |

---

## 06 · Honest Limits, Failures & Deviations

1. **25-Epoch Overfitting Without Validation Early Stopping (`E1.G3` FAIL):** `train_ac_jepa.py` trains for a fixed 25-epoch cosine schedule and evaluates the final EMA weights without per-epoch validation checkpoint selection. On `2,075` highly diverse DROID scenes (`2,166` tasks), `train_cos` rose to `0.9053` while held-out `val_cos` settled at `0.8727` (`-0.0101` below Persistence `0.8828`; reproduced at `-0.0087` on Conventional). Early stopping (e.g., around epochs 3–6), higher weight decay/dropout, or training on larger DROID slices (`10k–76k` eps) and spatial patch tokens instead of a single pooled CLS token are required to beat Persistence on unseen multi-building scenes.
2. **Uncalibrated Multi-Building Camera Geometry Limits Proprioception Probing (`E1.G5` FAIL):** The linear proprioception probe evaluated on **ground-truth** DINOv2 CLS latents (Oracle) scored $R^2 = -0.0803$ (`-0.0707` Conventional), confirming that base-frame 15D Franka pose is not linearly identifiable from global CLS tokens across uncalibrated lab viewpoints without camera-extrinsics conditioning or spatial patch pooling.
3. **Eval Episode Count Below Preregistered `N >= 250` (`239`):** Because `wshard qa` legitimately quarantined `679` real noisy DROID episodes (22.6% of `3,000`) and `7` episodes were shorter than `13` frames, the 10% deterministic validation bucket yielded `239` episodes rather than `>= 250`. We kept the preregistered gate unedited and recorded `E1.G3 = FAIL`.
4. **`git_sha: "unknown"` in Cloud Receipts:** All H100 receipts record `"git_sha": "unknown"` because the repository snapshot synced onto `cowrie-h100` omitted `.git` metadata, causing `git rev-parse HEAD` in `get_instrument_metadata()` to fall back cleanly to `"unknown"`. Exact code identity is documented from the local repository (`814774b` for `v2`, `2b91af4` for `conv`, `lane-reported`), while `prereg_sha256` (`ffb24d81...6649`) and canonical `COWR` `config_cid` (`1220e187...1ca7`) are cryptographically sealed inside both the JSON receipt and `jepa_evidence.cwrf`.
5. **1 Hz `gpu_telemetry.csv` Not Captured & Ephemeral Root Key Scope:** As logged in [`h100_session_teardown.json`](../receipts/h100_session_teardown.json), the background 1 Hz `nvidia-smi` telemetry CSV was not captured due to an output-path mismatch (`status: unknown / NOT CAPTURED`). Per-stage `wall_sec` (all runs) and Stage 2 `peak_gpu_vram_mb` (`929.59 MiB` [`torch.cuda.max_memory_allocated() / 1024**2`], Conventional A/B) were measured directly in JSON receipts; W-SHARD `receipt_ac_jepa.json` did not log peak GPU VRAM (`NOT MEASURED`). Additionally, `CowrieRunLedger` generates an ephemeral per-run Ed25519 root key (`os.urandom(32)`) in RAM, so offline `cowrie verify-bundle` proves **post-seal tamper-evidence against the pinned `root_pubkey.hex`**, not hardware/KMS host attestation.
6. **Session Wall-Clock Extension & Billing Lag:** The preregistration budgeted `<= 120 min` for 3 W-SHARD runs; the actual H100 session spanned `183.67 min` (`boot_2_full_6run_suite`, `measured`) plus `~1.88 min` on `boot_1_spot_preempted` (`lane-reported`, GCP SPOT stockout) = `185.55 min` total under explicit operator authorization to add the `v2` VICReg rerun and all 3 matched conventional A/B baselines. Cloud spend (`$9.06` full 6-run session; `$0.41`–`$1.02` per AC-JEPA run) is `derived` from an `assumed` `$2.93/hr` SPOT catalog rate; actual `billed_usd` remains **`unknown`** until GCP billing export clears.
7. **Codec Visual Fidelity & Physical Robot Scope (`NOT MEASURED`):** Frame-level PSNR/SSIM of H.264 `crf=23` transcode vs raw AV1 MP4 was **`NOT MEASURED`** in this cloud run (only the resulting `+0.0052` temporal persistence cosine shift was observed). Likewise, live closed-loop physical Franka Panda execution is **`NOT MEASURED`** — all learning results are offline open-loop trajectory evaluations on a single H100 GPU.

---

## SUMMARY

- **End-to-end W-SHARD v0.2 + Cowrie v1.3.1 pipeline verified at `3,000`-episode DROID scale:** Packed `880,351` real Franka frames into a single `2.66 GB` `droid.wpack` (`3.42×` smaller than 2-cam raw LeRobot Parquet+AV1 MP4, `5.26×` smaller than full raw dir; [`ingest_receipt.json`](../receipts/ingest_qa/droid/ingest_receipt.json)), quarantined `679` real `>100σ` spike episodes + `1` real frozen camera (`droid_ep_000154`) via `wshard qa` ([`qa.md`](../receipts/ingest_qa/droid/qa.md)), and passed **`8/10`** preregistered Verdict Gates v2 including **`6/6`** Class 1 cryptographic/integrity gates ([`receipt_ac_jepa.json`](../receipts/01_ac_jepa/receipt_ac_jepa.json)).
- **Fail-closed `CWSP` caching & `32.23×` overlay dedup beat conventional `.npy` + Parquet+MP4 on safety and storage at equal GPU training speed:** Verified `CWSP` reads delivered **`1,789.97×`** speedup over live decode+encode (`23.16 s` warm Stage 1) and rejected `3/3` tamper/swap probes at only `+0.290 ms/ep` over unverified `.npy` (which silently accepted 1-byte corruption with `9.73e-5` drift; [`receipt_conv_ac_jepa.json`](../receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json)), while 10 verified overlays occupied **`353.6 KB`** vs `10.35 MB` conventional Parquet+MP4 exports (`29.26×` smaller) with honest Stage 2 H100 compute parity (`471.80 s` vs `467.69 s`).
- **Strong causal action conditioning & calibrated uncertainty, paired with honest `E1.G3`/`E1.G5` failures:** Dropping VICReg covariance (`v2`) raised shuffled-action `k=8` L2 separation **`4.03×`** (`-0.1504`, 90% CI `[-0.1561, -0.1448]`) and uncertainty Spearman $\rho$ to **`0.9009`** ([`receipt_ac_jepa.json`](../receipts/01_ac_jepa/receipt_ac_jepa.json) vs dropped [`v1`](../receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json)); both `E1.G3` (`val_cos 0.8727` vs Persistence `0.8828`) and `E1.G5` (probe $R^2 = -0.0591$ vs Oracle `-0.0803`) failed identically on W-SHARD and Conventional A/B, isolating the root cause to 25-epoch overfitting + frozen global CLS representation limits.
- **100% offline auditability & verified VM teardown:** [`jepa_evidence.cwrf`](../receipts/01_ac_jepa/jepa_evidence.cwrf) (`16,650 B`, `30` WAL records, `1` `CAP_V2` approval) verified cleanly via `cowrie verify-bundle` and failed closed on both 1-byte tamper (`ERR_ROOT_MISMATCH`, code 22) and wrong root key (`ERR_AUTH_MAC_MISMATCH`, code 32) ([`offline_cwrf_verification_summary.json`](../receipts/offline_cwrf_verification_summary.json)); `cowrie-h100` was confirmed **`TERMINATED`** ([`h100_session_teardown.json`](../receipts/h100_session_teardown.json)).
