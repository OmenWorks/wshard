# Preregistered Cloud H100 Training Suite — W-SHARD v0.2 & Friends

> **Frozen BEFORE provisioning or booting `cowrie-h100` (GCP `a3-highgpu-1g`, NVIDIA H100 80GB HBM3).**  
> **Doctrine:** Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`), Tolerance Doctrine (`~/agent-lib/TOLERANCE-DOCTRINE.md`), Elpis Margins (`ELPIS-MARGINS.md`), and In-House Epistemic Labeling Law (`measured` / `derived` / `assumed` / `lane-reported` / `unknown`).  
> **Rule:** Zero post-hoc threshold tuning. Any amendment after H100 boot MUST be dated, logged in `## Amendments`, and re-hashed.

---

## 0. Instrument, Budget & Teardown Contract

- **Target Cloud Instrument:** `cowrie-h100` — GCP `a3-highgpu-1g`, `us-central1-a`, **1× NVIDIA H100 80GB HBM3 (`sm_90`)**, SPOT (`provisioningModel: SPOT`), 26 vCPUs, 300 GB persistent NVMe `pd-ssd` + 2× 375 GB (`750 GB`) local NVMe scratch SSDs, Ubuntu 22.04 DLVM (PyTorch 2.9).
- **Software Pin:**
  - `wshard`: repo `HEAD` (Robotics v0.2.0)
  - `cowrie-ai==1.3.1` (PyPI exact pin; built from offline Rust sdist on Ubuntu 22.04 `glibc 2.35` with `rustc >= 1.70`)
- **Cloud Cost & Teardown Law:**
  - Record exact `start_utc` and `stop_utc` from `gcloud compute instances start/stop` responses.
  - Stop `cowrie-h100` immediately after syncing all receipts, QA reports, Cowrie `.cwrf` bundles, and sample overlays back to `/home/omen/wshard/examples/cloud_training/receipts/`.
  - Verify teardown with `gcloud compute instances describe cowrie-h100 --zone=us-central1-a --format="value(status)"` returning `TERMINATED`.
  - Cap total H100 session wall-clock at **<= 120 minutes** (target ~50–75 min total for download + parallel conversion + all 3 H100 training & eval runs).

---

## 1. Frozen Modern Datasets (47.81 GB Combined, Live-Verified 2026-12-02)

Every dataset below is **ungated (`gated: false`)**, **modern (2025–2026)**, and pinned to an exact Hugging Face commit SHA:

| Pipeline | HF Repo ID | Pinned Commit SHA | License | Exact Slice & Verified Byte Size | Modality & Embodiment |
|---|---|---|---|---|---|
| **Example 1 (`ac-jepa`)** | `lerobot/droid_1.0.1` | `71da9dcba338f53889907ac5762a2ebc6c2e55ff` | `apache-2.0` | `episodes[0:3000]` (**13.28 GB**, 29 files: 3 Parquet + 26 AV1 MP4; **3,000 eps / 880,351 frames / 2,166 tasks**) | Real **Franka Panda** (single-arm), 3× `180×320` cams @ 15 FPS, 8D joint + 7D cart + 6D extrinsics + 8D action |
| **Example 2 (`flow-act`)** | `lerobot/xvla-soft-fold` | `d4d219929b2d417c5dcbc723148fd6b7aaca7261` | `apache-2.0` | `episodes[0:500]` (**21.85 GB**, 47 files: 4 Parquet + 43 AV1 MP4; **500 eps / 1,142,547 frames**) | Real **Bimanual Franka** deformable cloth folding (`arXiv:2510.10274`), 3× `480×640` cams @ 20 FPS, **96D proprio (incl. 14D torques + 4 real per-arm hardware timestamps)**, 14D bimanual action |
| **Example 3 (`vq-lam`)** | `Shofo/shofo-tiktok-general-small` (+ held-out `lerobot/droid_1.0.1` transfer probe!) | `93625fe8042be012276b2d88fd27860c4ee68200` | `other` (research) | `videos/00..04` + `metadata.parquet` (**12.68 GB**: `12.39 GB` across **2,213 real TikTok MP4s** + `291.96 MB` metadata) | Real **in-the-wild short-form internet video (TikTok)** + ASR transcripts, captions, hashtags, FPS, `is_ai_generated` — zero action labels! |

**Train / Validation Episode Split Rule (Strict Zero-Leakage):**
- Every split is **strictly by episode ID** (never frame-level random split!), deterministic via `sha256(episode_id)` hash bucketing (`90%` train / `10%` held-out validation). Zero frames from any validation episode ever enter training, normalization stats, or codebook updates.

---

## 2. Frozen Verdict Gates v2 (Class 1 / Class 2 / Class 3)

### Shared Class 1 Infrastructure Gates (ALL 3 Pipelines — 0 Tolerance)
- **`G0.1_wpack_integrity`**: `WPackReader.verify()` returns 0 errors on every built `.wpack`; 100% of embedded `.wshard` episodes pass `verify_identity()`.
- **`G0.2_qa_gate`**: `wshard qa <dataset.wpack>` completes with JSON + quarantine + Markdown receipts; every `FAIL`-quarantined episode is excluded from curated training splits (except the deliberate *unfiltered* Arm A in Example 3).
- **`G0.3_overlay_link_integrity`**: Every emitted derived overlay (`.overlay.wshard`) loads cleanly via `load_wshard(base, overlays=[ov], verify_links=True)` AND fails closed (`OverlayLinkError`) under a 1-byte parent tamper probe.
- **`G0.4_cowrie_evidence_verify`**: Every run emits a 16 KB `CWRF` EvidenceBundle verified **100% offline** by both `cowrie.evidence.verify_evidence_bundle` and native CLI `cowrie verify-bundle --root-key ... --expected-merkle ...` (`ok: true`, `0` errors), AND fails closed under a 1-byte bundle tamper test.

---

### Example 1: Action-Conditioned Visual JEPA World Model (`01_ac_jepa`, `lerobot/droid_1.0.1`)
- **Hypothesis H1.1 (World-Model Predictive Skill):** An Action-Conditioned Transformer JEPA predictor trained on frozen DINOv2-ViT-S/14 patch/CLS latents + Franka actions (`H=8` future steps, context `L=4`, VICReg + Smooth-L1 + Cosine) significantly outperforms Persistence ($\hat{z}_{t+k} = z_t$) and Linear Dynamics baselines on held-out unseen Franka episodes (`N >= 250` eval episodes).
- **Hypothesis H1.2 (Causal Action Conditioning):** Replacing true actions with shuffled actions from another episode degrades held-out multi-step prediction (`k=4, 8`), proving genuine action conditioning rather than visual momentum extrapolation.
- **Hypothesis H1.3 (Cowrie `CWSP` StatePage Acceleration & Integrity):** Caching per-episode DINOv2 latents in fail-closed 16 KB Cowrie `CWSP` StatePages pinned to `(dinov2_sha64, episode_identity_64)` delivers **`>= 5×`** epoch throughput speedup vs live video decode + DINOv2 forward AND rejects mutated StatePages / mismatched `episode_identity` with `ERR_HASH_MISMATCH` / `ERR_INVALID_CONTRACT` (`100%` fail-closed).

| Gate ID | Class | Metric | Frozen Pass Criterion |
|---|---|---|---|
| `E1.G1` | Class 1 | Cowrie `CWSP` fail-closed tamper & identity-mismatch rejection | `2/2` negative probes rejected (`ERR_HASH_MISMATCH` / `ERR_INVALID_CONTRACT`) |
| `E1.G2` | Class 1 | Derived overlay (`omen/jepa_latent`, `omen/state`, `uncert/*`, `residual/state/sign2nddiff`) dedup & verification | `verify_links=True` PASS on `100%` eval overlays; overlay bytes `<= 0.15×` base video `.wshard` (`>= 6.5×` dedup) |
| `E1.G3` | Class 3 | Held-out multi-step cosine similarity (`k=1..8` mean) vs Persistence baseline (paired 90% bootstrap CI across eval episodes) | AC-JEPA `>` Persistence with 90% CI lower bound `> +0.015` cosine gain AND no representation collapse (latent std `>= 0.15` across dims) |
| `E1.G4` | Class 3 | Shuffled-action negative control (`k=8` L2 / cosine gap, paired 90% CI) | True-action loss `<` shuffled-action loss with 90% CI strictly separated (`0` not in CI) |
| `E1.G5` | Class 3 | Linear proprioception probe $R^2$ from predicted $\hat{z}_{t+4}$ vs Persistence probe | Positive held-out $R^2 > 0.30$ and beats Persistence |
| `E1.G6` | Class 3 | `CWSP` zero-copy verified StatePage epoch latency vs live decode+encode | `>= 5.0×` speedup |

---

### Example 2: Conditional Flow-Matching Action-Chunking Policy (`02_flow_policy`, `lerobot/xvla-soft-fold`)
- **Hypothesis H2.1 (Live `.wpack` + `WVID` + Causal `align()`):** Training directly from `.wpack` via fork-safe per-PID `WPackReader` + seek-only `read_video_frames()` reads only the enclosing GOP per camera (`<= 1.05×` ideal GOP payload) and aligns real per-arm hardware timestamps (`eef_left_time`, `eef_right_time`, `qpos_left_time`, `qpos_right_time`) with **`0` future leaks**.
- **Hypothesis H2.2 (Flow-Matching vs Baselines & Ablations):** A Conditional Optimal-Transport Flow-Matching Transformer (`H=16` action chunk, 14D bimanual action, 3× `480×640` cameras + 96D torque/EEF proprioception) beats Mean-Action, Persistence, and matches/beats deterministic `BC-MSE` on multimodal cloth-folding held-out trajectories while providing calibrated multi-draw dispersion (`uncert/action/*/std`).

| Gate ID | Class | Metric | Frozen Pass Criterion |
|---|---|---|---|
| `E2.G1` | Class 1 | Causal alignment zero-future-leakage audit on real `xvla-soft-fold` per-arm timestamps | `0` future samples leaked across `100%` of audited eval episodes |
| `E2.G2` | Class 1 | `COWR` norm-stats CID determinism + `COWRIE_CAP_V2` signed gate approval inside `flow_policy_evidence.cwrf` | Exact CID match + `cowrie verify-bundle` verifies `cap_v2_signatures_verified >= 1` |
| `E2.G3` | Class 3 | Held-out 16-step action-chunk MSE vs Persistence & Mean-Action baselines (paired 90% CI across 50 unseen episodes) | Flow-Matching MSE `<= 0.50×` Persistence MSE (90% CI UB) |
| `E2.G4` | Class 3 | Controlled ablations logged (Drop-with-Numbers): (a) Flow-Matching vs `BC-MSE`, (b) ODE Euler steps `1` vs `4` vs `10`, (c) `3-cam` vs `1-cam (cam_high)` | All 3 ablations executed cleanly with paired 90% CIs and honest winner selection |
| `E2.G5` | Class 3 | Multi-draw dispersion (`N=8` ODE draws) uncertainty correlation with actual trajectory error | Positive Spearman correlation (`rho > 0.05`) between predicted `uncert/action/std` and held-out error |
| `E2.G6` | Class 3 | Derived overlay dedup ratio (`omen/action`, `uncert/action/*/std`, `residual/action/sign2nddiff`) | Overlay bytes `<= 0.05×` base 3-cam `.wshard` (`>= 20×` dedup) |

---

### Example 3: VQ Latent Action World Model + DataComp-VLM (`arXiv:2606.28551`) Curation & Mixing (`03_vq_lam`, `Shofo/shofo-tiktok-general-small` + `lerobot/droid_1.0.1`)
- **Hypothesis H3.1 (Strict Lane-Selective Action Isolation + Cowrie Trust Membrane):** Unsupervised VQ-LAM pretraining loads ONLY `lanes=["signal", "time"]` (never loading ground-truth actions) and tags external web-scraped TikTok provenance with Cowrie `0x84` (`AUTH_UNTRUSTED_EXT | BIT_TAINTED`) while marking discovered `action/latent` and `event/shots` as `AUTH_MODEL_SYNTH | EPI_ESTIMATED`.
- **Hypothesis H3.2 (Unsupervised Latent Action World Model on Wild TikTok Video):** An EMA Vector-Quantized IDM+FDM (`K=64` discrete latent actions) trained on real TikTok videos avoids codebook collapse (`>= 50%` active codes, perplexity `>= 16`) and beats both **No-Action ($z=0$)** and **Random-Codebook** controls on held-out future visual latent prediction.
- **Hypothesis H3.3 (DataComp-VLM `arXiv:2606.28551` Controlled Curation & Mixing Test):** Keeping total training steps & model size strictly matched across 3 controlled arms:
  - **Arm A (Raw Unfiltered TikTok):** All ingested TikTok clips including `wshard qa`-flagged frozen/corrupt/dup/AI-gen clips.
  - **Arm B (`wshard qa`-Curated TikTok):** Excluding `wshard qa` quarantined + `is_ai_generated` clips.
  - **Arm C (Curated TikTok + DROID Domain Mix — 70% Curated TikTok / 30% Real-Robot DROID video-only `lanes=["signal","time"]`):** Testing DCVLM's core thesis (*principled domain mixing beats pure filtering/volume*) on BOTH held-out TikTok FDM prediction AND **zero-shot transfer linear-probe $R^2$** predicting real 8D Franka robot actions on held-out DROID episodes!
- **Hypothesis H3.4 (Unsupervised Shot/Event Boundary Discovery):** Change-point detection on latent-action transition novelty emits W-SHARD `event/shots` beating uniform/random boundary baselines against deterministic color-histogram/SSIM shot-cut ground truth (`±1.0 s` tolerance F1).

| Gate ID | Class | Metric | Frozen Pass Criterion |
|---|---|---|---|
| `E3.G1` | Class 1 | Action-lane isolation (`lanes=["signal", "time"]`) + Cowrie `0x84` taint & `EPI_ESTIMATED` verification | Loader config CID proves `action` excluded; `cowrie.is_tainted(tiktok_meta_auth) == True`; `verify-bundle` PASS |
| `E3.G2` | Class 3 | Codebook health (Arm B & Arm C): active codes & perplexity | Active codes `>= 32 / 64` (`>= 50%`) AND perplexity `>= 16.0` |
| `E3.G3` | Class 3 | Held-out TikTok FDM prediction MSE/cosine vs No-Action ($z=0$) & Random-Codebook controls (paired 90% CI) | VQ-LAM strictly beats BOTH No-Action and Random-Codebook (90% CI separated) |
| `E3.G4` | Class 3 | DataComp-VLM 3-Arm comparison (Arm A Raw vs Arm B QA-Curated vs Arm C Curated+DROID Mix) on held-out TikTok FDM + zero-shot DROID Franka action linear-probe $R^2$ | All 3 arms run with matched step budget & reported honestly with paired 90% CIs (hypothesis tested, NOT forced!) |
| `E3.G5` | Class 3 | Unsupervised `event/shots` shot-cut boundary F1 (`±1.0 s`) vs uniform & random baselines | Discovered `event/shots` F1 `>` both uniform & random baselines (90% CI LB) |
| `E3.G6` | Class 1 | Derived overlay (`action/latent`, `omen/latent_action/*`, `omen/latent_action_codebook/*`, `event/shots`, `uncert/*/entropy`) round-trip & Viewer loadability | `verify_links=True` PASS + `ep.active_events("shots")` queryable + overlay bytes `<= 0.10×` base `.wshard` |

---

## 3. Honest Scope & Explicit Non-Claims

- All 3 pipelines evaluate **held-out offline validation trajectories** (latent rollout accuracy, action-chunk MSE/smoothness, linear-probe $R^2$, shot-cut boundary F1, storage/throughput/integrity gates). None of these runs execute live physical robot closed-loop rollouts — we explicitly label closed-loop physical success rate `NOT MEASURED`.
- GCP billed invoice lags wall-clock execution; cost is reported as `derived` (`wall_min × SPOT list rate`) with `billed_usd: unknown` until billing export confirms.

---

## Amendments

> **Original Pre-Boot Frozen SHA-256 (`git commit caaa620`, embedded in all 7 H100 JSON receipts):**  
> `ffb24d81e8dd89817ebc8a218136f1d03e6ecaa141b9add154eac372e1886649`  
> **Zero frozen Verdict Gate thresholds (`G0.1`–`G0.4`, `E1.G1`–`E1.G6`, `E2.G1`–`E2.G6`, `E3.G1`–`E3.G6`) were modified.**

### Amendment 2026-12-03 — Post-Boot Execution Deviations & Matched Conventional A/B Expansion
1. **Wall-clock cap & matched conventional A/B expansion (`§0`):** Under explicit owner authorization to hold the `cowrie-h100` lease and retrain all 3 models identically from conventional formats (`conventional_baselines.py`), total Boot 2 wall-clock extended from the original `<= 120 min` 3-run target to **`183.67 min`** (`185.55 min` incl. Boot 1 SPOT preemption), covering `47.95 min` (`2,877.2 s`) of added runs (`Ex 1 v2` `8.49 min` + `conv_01/02/03` `39.47 min`).
2. **Example 1 (`01_ac_jepa`) post-boot diagnostic rerun (`v1 → v2`):** Original preregistered `v1` (`vicreg_var=0.01, vicreg_cov=0.005`) is preserved verbatim in `receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`. Diagnostic rerun `v2` (`commit 814774b`, `vicreg_var=0.0, vicreg_cov=0.0` + 5% LR warmup, `receipts/01_ac_jepa/receipt_ac_jepa.json`) tested removing VICReg off-diagonal covariance penalty on frozen correlated DINOv2 targets; both `v1` and `v2` are graded honestly against unchanged `E1.G1`–`E1.G6` (`8/10 PASS`; `E1.G3` & `E1.G5` FAIL in both). After excluding `679` QA-quarantined + `7` short (`<13`-frame) episodes, held-out eval size was `N=239` (vs `>=250` initial target).
3. **Example 2 (`02_flow_policy`) state dimensionality & QA-filtered eval count (`§2`):** Excluding the 4 raw hardware clock scalars (to prevent timestamp leakage into policy inputs) and redundant concatenated views yielded a **`62D`** causally aligned proprio vector (`eef_left`, `eef_right`, `qpos_left`, `qpos_right`, `qvel`, `effort`). Honoring the frozen `G0.2` quarantine gate strictly under default `wshard qa` thresholds quarantined `405 / 500` episodes (`0 PASS / 95 WARN / 405 FAIL`), leaving `83` train / **`N=12`** held-out eval episodes (`96` windows; vs `50` initial target).
4. **Example 3 (`03_vq_lam`) step budget & TikTok clip count (`§1`, `§2`):** Ingested all `2,337` raw MP4 files across `videos/00..04` (`86` corrupt `"No video stream"` skipped → `2,251` valid clips; vs `2,213` initial directory estimate), ran matched `steps=2000` across all 5 W-SHARD arms/controls + 3 conventional arms/controls (`--max-droid-eps 600`), and aligned `run_all_h100.sh` defaults accordingly (`TIKTOK_MAX_VIDS=2500`, `LAM_STEPS=2000`, `LAM_MAX_DROID_EPS=600`).

---

## SUMMARY

- Preregistered **3 modern real-world multi-GB training suites** (**47.81 GB** combined: `lerobot/droid_1.0.1` 13.28 GB, `lerobot/xvla-soft-fold` 21.85 GB, `Shofo/shofo-tiktok-general-small` 12.68 GB) executing on `cowrie-h100` (GCP H100 80GB SXM5) with hard Verdict Gates v2 Class 1/2/3 criteria, paired negative controls, DataComp-VLM (`arXiv:2606.28551`) controlled curation/mixing arms, full W-SHARD v0.2 + Cowrie `v1.3.1` cryptographic receipts, and mandatory H100 teardown verification.
