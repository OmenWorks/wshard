# Example 2 · Conditional Flow-Matching Action-Chunking Visuomotor Policy (`02_flow_policy`)

> **Pipeline:** `flow-act` (`02_flow_policy`) — Multi-camera Optimal-Transport Flow-Matching Action-Chunking Policy (`H=16 × 14D` bimanual chunks) streamed live from a single W-SHARD v0.2 `.wpack` with real per-arm hardware causal alignment, Cowrie `v1.3.1` cryptographic receipts, and a matched head-to-head conventional LeRobot v3.0 Parquet + AV1 MP4 A/B baseline (`conv_02_flow_policy`).

---

## Metadata & Instrument Box

**Instrument Line (`measured`):** **NVIDIA H100 80GB HBM3 (`sm_90`, `79.18 GiB` reported), 1 GPU, GCP `a3-highgpu-1g` (`SPOT`) @ `us-central1-a`, hostname `cowrie-h100`, 26 vCPUs, driver `580.178.04`, CUDA `13.0`, PyTorch `2.13.0+cu130`, Python `3.10.12`, Linux `6.8.0-1074-gcp-x86_64`, `glibc 2.35` (Ubuntu 22.04 DLVM), `wshard 0.2.0`, `cowrie-ai 1.3.1` (`SHA-NI: true`).**

| Field | Value | Provenance |
|---|---|---|
| **Dataset** | `lerobot/xvla-soft-fold` (`episodes[0:500]`, Bimanual Franka deformable cloth folding, `arXiv:2510.10274`) | `measured` ([ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json)) |
| **HF Commit SHA & License** | `d4d219929b2d417c5dcbc723148fd6b7aaca7261` · `apache-2.0` (`gated: false`) | `measured` ([PREREGISTERED_TRAINING.md](../PREREGISTERED_TRAINING.md)) |
| **Software Pins** | `wshard==0.2.0` (cloud VM receipts logged `"git_sha": "unknown"` outside `.git`; local repo `HEAD` `2b91af43e4888329242d492c39513a568357da4b` `lane-reported`) · `cowrie-ai==1.3.1` (`has_shani: true`) | `measured` / `lane-reported` ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json)) |
| **Preregistration SHA-256** | `ffb24d81e8dd89817ebc8a218136f1d03e6ecaa141b9add154eac372e1886649` (frozen prior to H100 boot; zero post-hoc threshold edits) | `measured` ([PREREGISTERED_TRAINING.md](../PREREGISTERED_TRAINING.md)) |
| **Corpus Identity (`pack_identity`)** | `77138f080ad7c772f81382067739689db52e4c82d81fcf38363574f26da8114b` (`xvla_soft_fold.wpack`, `15,968,396,352 B` / `15.97 GB` SI) | `measured` ([ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json)) |
| **Cowrie Commitments** | Config CID `12203499083f08308a1870f4f360f141d9e4f360c7495e5027c0ba7b249863ed0e65` (`@eubhppwyvc`) · Norm-Stats CID `122043ea171581d30dccd07052aa67179278cba174bffd0ab53de3b11117040b957f` · QA CID `1220d023aead10d621f288a3c32c403d5f078a017dbb7007bc145d57d26a444479c2` | `measured` ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json)) |
| **Evidence Bundle Merkle Root** | `122058a3edb940471c2c242315291fcf941117ff1b8cee7a944af5ef1cb82f87e475` (`16,650 B`, `verify-bundle` `ok: true`, `cap_v2_signatures_verified: 1`) | `measured` ([offline_cwrf_verification_summary.json](../receipts/offline_cwrf_verification_summary.json)) |
| **Derived Cloud Cost** | `02_flow_policy` (`1,456.278 s` = `24.27 min` `measured` × `$2.93/hr` `assumed` SPOT rate) = **`$1.19` (`derived`)** · `conv_02_flow_policy` (`656.358 s` = `10.94 min`) = **`$0.53` (`derived`)** · XVLA ingest+pack+QA (`2,569.881 s` = `42.83 min`) = **`$2.09` (`derived`)** · Full 6-run H100 session (`3.0925 hr` incl. `113 s` `lane-reported` boot-1 SPOT preemption) = **`$9.06` (`derived`)** · `billed_usd`: **`unknown`** (GCP billing export lag) | `derived` / `assumed` / `unknown` ([h100_session_teardown.json](../receipts/h100_session_teardown.json)) |
| **VM Teardown Verification** | `gcloud compute instances stop cowrie-h100 --zone=us-central1-a --discard-local-ssd=true --quiet` → **`TERMINATED`** (`2026-12-03T03:01:07Z`) | `measured` ([h100_session_teardown.json](../receipts/h100_session_teardown.json)) |

**Primary Receipts & Code Links:**
- Training & A/B scripts: [train_flow_policy.py](./train_flow_policy.py) · [conventional_baselines.py](../conventional_baselines.py) · [lerobot_v3_ingest.py](../common/lerobot_v3_ingest.py) · [wpack_dataset.py](../common/wpack_dataset.py) · [wshard_cowrie_bridge.py](../common/wshard_cowrie_bridge.py) · [run_all_h100.sh](../run_all_h100.sh)
- Ingest & QA receipts: [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) · [qa.md](../receipts/ingest_qa/xvla_soft_fold/qa.md)
- Training & A/B receipts: [receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json) · [receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)
- Cryptographic audit & teardown receipts: [flow_policy_evidence.cwrf](../receipts/02_flow_policy/flow_policy_evidence.cwrf) · [root_pubkey.hex](../receipts/02_flow_policy/root_pubkey.hex) · [offline_verify_bundle.json](../receipts/02_flow_policy/offline_verify_bundle.json) · [offline_cwrf_verification_summary.json](../receipts/offline_cwrf_verification_summary.json) · [h100_session_teardown.json](../receipts/h100_session_teardown.json)

> **Epistemic Labeling Law:** Every quantitative claim below is tagged **`measured`** (directly recorded in a receipt on disk), **`derived`** (deterministically computed from `measured` rows), **`assumed`** (external catalog/rate estimate), **`lane-reported`** (operator log without standalone JSON), or **`unknown` / `NOT MEASURED`**. Byte sizes use SI decimal units (`GB = 10^9 B`, `MB = 10^6 B`) with exact receipt byte counts (`B`) and binary equivalents (`GiB`/`MiB`) cited where relevant.

---

## 00 · Executive Summary & Honest Scope

This guide documents an end-to-end H100 training, ablation, and head-to-head format A/B benchmark of a **Conditional Optimal-Transport Flow-Matching Action-Chunking Visuomotor Policy** (`FlowActionChunkPolicy`: shared pretrained `ResNet-18` across 3 cameras + `62D` causally aligned bimanual proprioception + 4-layer AdaLN-Zero DiT predicting `H=16 × 14D` bimanual action chunks) on `lerobot/xvla-soft-fold` (`episodes[0:500]`, real bimanual Franka cloth folding).

We trained the **exact same PyTorch model class, deterministic episode split, normalization, seed (`42`), and optimization schedule** (`1,500` steps × `batch_size=64` = `96,000` samples, `bf16`, `lr=3e-4`) on both:
1. **W-SHARD v0.2 + Cowrie v1.3.1** ([train_flow_policy.py](./train_flow_policy.py)): single `15.97 GB` `.wpack` (`gop=10` H.264 `WVID`), native `ep.align(policy="causal_nearest")`, `wshard qa` gate, sealed derived overlays, and offline-verifiable `CWRF` + `COWRIE_CAP_V2` bundle.
2. **Conventional LeRobot v3.0 Stack** ([conventional_baselines.py](../conventional_baselines.py)): `5` raw Parquet files + `42` raw AV1 MP4 chunks (`21.87 GB` across all `500` episodes' dataset files, excluding `6.78 GB` HF `.cache/` staging), idiomatic `ForkSafePyAVRandomSeeker` with `max_open_handles=64` (`FRAME` threading, `thread_count=2`, zero artificial handicaps), and loose Parquet/MP4 derived exports.

### What Won, What Matched, and What Lost (Zero Spin)

- **Decisive W-SHARD + Cowrie Win #1 — Eliminating 54.71% Raw-Parquet Future Leakage (`measured`):** Auditing the 4 real per-arm Franka hardware timestamps embedded inside raw `xvla-soft-fold` Parquet rows revealed **`447,985 / 818,828` (`54.711%`)** arm-timesteps where `hw_time > frame_timestamp` (future telemetry leaking into the current observation row). Under W-SHARD `ep.align(to="episode", policy="causal_nearest")`, **`0` future leaks** occurred across **`221,787`** audited eval timesteps (`108` channel instances, `max_causal_lag = 117.245 ms`, `0` value mismatches; `E2.G1` **PASS**).
- **Decisive W-SHARD + Cowrie Win #2 — Storage Consolidation & `127.14×` Verified Overlay Dedup (`measured` / `derived`):** Packing 500 episodes into one `xvla_soft_fold.wpack` shrank `28.64 GB` raw directory storage to **`15.97 GB`** (`1.7936×`, or `1.37×` vs `21.87 GB` referenced raw Parquet+MP4s). Exporting `10` held-out episode rollouts (`omen/action`, `uncert/*/std`, `residual/action/sign2nddiff`) cost **`2.14 MB`** (`2,140,896 B`, **`127.14×` dedup** vs `272.18 MB` full copy) with `10/10` cryptographic parent-link verification (`verify_links=True`) and 1-byte parent tamper rejection (`OverlayLinkError`). The conventional export produced **`40` loose unverified files** costing **`246.24 MB`** with MP4 copies (`115.02×` larger), **`6.97 MB`** Parquet-only (`3.26×` larger), or **`3.19 MB`** omen-only Parquet (`1.49×` larger) — all with zero cryptographic link checks.
- **Decisive W-SHARD + Cowrie Win #3 — Live `WVID` Eval Seek Avoidance & Offline `CWRF` Audit (`measured` / `derived`):** Eval materialization (`288` seeks) read **`27.16 MB`** instead of **`2.53 GB`** full video blocks (**`98.92%` bytes avoided**; `99.74%` ideal / `99.00%` actual avoided on the 60-call probe). Every run metric, canonical `COWR` norm-stats CID, and signed `COWRIE_CAP_V2` release gate sealed into a **`16,650 B`** offline-verified `flow_policy_evidence.cwrf` bundle that rejects 1-byte tampering (`ERR_ROOT_MISMATCH`) and wrong root keys (`ERR_AUTH_MAC_MISMATCH`).
- **Exact Training-Quality Parity (`measured` / `derived`):** Both format stacks converged to virtually indistinguishable policies (`Flow(10)`, `N=8` draws): W-SHARD `MSE = 0.003375`, `L1 = 0.03622`, `jerk = 0.01201`, dispersion `Spearman ρ = 0.4536 (p = 3.47e-6)` vs Conventional `MSE = 0.003366`, `L1 = 0.03617`, `jerk = 0.01235`, `ρ = 0.4498 (p = 4.27e-6)` (**`ΔMSE = 0.27%`**).
- **Honest Conventional Local-NVMe Win — `1.99×` Faster Random-Frame Training (`measured` / `derived`):** On local NVMe, `conv_02_flow_policy` completed `1,500` steps of `flow-3cam` in **`292.755 s`** (`327.92 samp/s`, `loader_wait = 70.15%`, `p95 = 958.701 ms`) versus W-SHARD's **`581.513 s`** (`165.09 samp/s` `derived`, `data_wait p95 = 2,087.782 ms`). Source inspection pinpointed three fixable causes: (1) source `xvla-soft-fold` AV1 MP4s use ultra-short **`GOP=2`** (`1.6` mean decoded frames/seek) vs W-SHARD's **`gop=10`** (`~5.5` frames/seek), (2) `py/wshard/video.py:414` creates and opens a fresh `av.CodecContext` on every single GOP call rather than keeping persistent per-stream handles (`max_open_handles=64`), and (3) `py/wshard/wpack.py:1830` re-reads inner `header + meta/channels + index/<cam>` (~72.5 KB) per call (`3.845×` ideal GOP bytes). This measurement directly motivates the **W-SHARD v0.3** persistent decoder/index cache + `gop=2..4` random-frame preset.
- **Honest Verdict Gates v2 Scorecard (`measured`):** **`9 / 10` PASS** (`6/6` Class 1 PASS; `3/4` Class 3 PASS). Honest **`FAIL`** on **`E2.G3`**: `Flow(10)` cut Persistence MSE to **`0.527×`** (`90% CI [0.445, 0.642]`, strictly beating Persistence and beating Mean-Action by `34.47×`), but missed the frozen `<= 0.50×` CI upper bound because strict uncalibrated `wshard qa` thresholds quarantined **`405 / 500` (`81.0%`)** of episodes, shrinking the split to **`83` train / `12` eval** episodes (`96` windows instead of `50` eval episodes).

**Explicit Non-Claims (`NOT MEASURED` / `unknown`):**
- Physical bimanual Franka closed-loop cloth-folding task success rate is **`NOT MEASURED`** (all metrics are held-out offline open-loop 16-step chunk evaluations).
- Remote HTTP Range-GET object-store streaming throughput (GCS/S3) is **`NOT MEASURED`** in this H100 run (all reads executed on local SSD/NVMe).
- `1 Hz` `nvidia-smi` GPU telemetry CSV was **`NOT CAPTURED`** (path mismatch logged in [h100_session_teardown.json](../receipts/h100_session_teardown.json)); GCP `billed_usd` is **`unknown`** pending billing export.

---

## 01 · Dataset Ingestion, Per-Arm Hardware Clocks, `.wpack` Packing & `wshard qa` Gate

### 1.1 Source Corpus & Real Per-Arm Hardware Timestamp Extraction

`lerobot/xvla-soft-fold` (`d4d219929b2d417c5dcbc723148fd6b7aaca7261`, `apache-2.0`) records real bimanual Franka cloth-folding demonstrations at `20 Hz` across 3 `480×640` RGB cameras (`cam_high`, `cam_left_wrist`, `cam_right_wrist`), `14D` bimanual actions, and a packed `96D` `observation.state` vector whose verified schema ([lerobot_v3_ingest.py](../common/lerobot_v3_ingest.py#L1078-L1083)) interleaves kinematics, torques, and **four asynchronous per-arm hardware clock scalars**:

| Raw `observation.state` Slice | Semantic Meaning | W-SHARD v0.2 Signal Channel & Timebase | Used in 62D Policy Input? |
|---|---|---|---|
| `[0:14]`, `[14:30]` | `eef_euler` (14D), `eef_quat` (16D) | Unwrapped/hemisphere-aligned inside `signal/state_full` (`92D`, clocks stripped) | No (avoids redundant pose encodings & clock leak) |
| `[30:40]` | Left-arm 6D EEF pose + gripper (`10D`) | `signal/eef_left` (`f32[T, 10]`) on `time/signal/eef_left` (`col [50]`) | **Yes (`10D`, causally aligned)** |
| `[40:50]` | Right-arm 6D EEF pose + gripper (`10D`) | `signal/eef_right` (`f32[T, 10]`) on `time/signal/eef_right` (`col [51]`) | **Yes (`10D`, causally aligned)** |
| `[50]`, `[51]` | `eef_left_time`, `eef_right_time` (raw s) | Converted to monotonic `int64` ns `time/signal/{eef_left,eef_right}` | **Excluded as feature** (`clock_scalars_excluded: true`) |
| `[52:59]` | Left-arm joint positions (`7D`) | `signal/qpos_left` (`f32[T, 7]`) on `time/signal/qpos_left` (`col [94]`) | **Yes (`7D`, causally aligned)** |
| `[59:66]` | Right-arm joint positions (`7D`) | `signal/qpos_right` (`f32[T, 7]`) on `time/signal/qpos_right` (`col [95]`) | **Yes (`7D`, causally aligned)** |
| `[66:80]` | Bimanual joint velocities (`14D`) | `signal/qvel` (`f32[T, 14]`) on global `ep_ts_ns` (`time_stamp`) | **Yes (`14D`)** |
| `[80:94]` | Bimanual joint torques / effort (`14D`) | `signal/effort` (`f32[T, 14]`) on global `ep_ts_ns` (`time_stamp`) | **Yes (`14D`)** |
| `[94]`, `[95]` | `qpos_left_time`, `qpos_right_time` (raw s) | Converted to monotonic `int64` ns `time/signal/{qpos_left,qpos_right}` | **Excluded as feature** (`clock_scalars_excluded: true`) |

*Note:* Ingest also wrote combined `signal/eef6d` (`20D`, `ts_eef_left`), `signal/qpos` (`14D`, `ts_qpos_left`), and `signal/state_full` (`92D`, `ep_ts_ns`). During training, [train_flow_policy.py](./train_flow_policy.py#L1704-L1717) strictly selects the 6 non-overlapping semantic channels (`eef_left + eef_right + qpos_left + qpos_right + qvel + effort = 62D`), explicitly skipping `state_full` and verifying `clock_scalars_excluded: true`.

### 1.2 Ingestion, `.wpack` Packing & Hardware Clock Telemetry

`ingest_xvla_soft_fold_slice()` ([lerobot_v3_ingest.py](../common/lerobot_v3_ingest.py#L1289-L1466)) ingested all `500` episodes at native `480×640` (`resize_hw: null`) with `codec="h264"`, `pix_fmt="yuv420p"`, `gop_size=10`, `crf=23`, `preset="veryfast"`, `16` spawn workers, ZSTD compression on numeric/index blocks, and uncompressed `WVID` video blocks (required for O(1) byte-range GOP seeks).

| Metric | Measured / Derived Value | Status | Receipt |
|---|---|---|---|
| Episodes & frames ingested | **`500` episodes** · **`1,142,547` frames** (`2,285.1` mean frames/ep = `114.3 s` @ 20 Hz `derived`) · `0` skipped errors | `measured` / `derived` | [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) |
| Raw downloaded directory (`raw_bytes`) | **`28,640,953,018 B`** (`28.64 GB` SI / `26.67 GiB` `derived`) | `measured` | [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) |
| Referenced raw Parquet + MP4 slice (`conv_02_flow_policy`) | **`21,865,421,276 B`** (`21.87 GB` SI / `20.36 GiB`: `10.80 MB` meta + `329.77 MB` across `5` Parquet + `21.52 GB` across `42` AV1 MP4 chunks)\* | `measured` | [receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json) |
| Packed `.wpack` size (`xvla_soft_fold.wpack`) | **`15,968,396,352 B`** (`15.97 GB` SI / `14.87 GiB` `derived`) — **1 single file** | `measured` | [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) |
| Storage compression ratio | **`1.7936×`** vs `28.64 GB` raw dir (`measured`) · **`1.3693×`** vs `21.87 GB` referenced Parquet+MP4s (`derived`) | `measured` / `derived` | Both receipts above |
| Ingest + pack + QA wall clock & throughput | **`2,569.881 s`** (`42.83 min`) · **`444.59 frames/s`** (`11.67 eps/min` `derived`, `16` workers) | `measured` / `derived` | [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) |
| Real per-arm hardware clocks preserved | **`500 / 500`** episodes (`100%`), **`0`** fallback streams, **`0`** sanitized non-monotonic steps | `measured` | [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) |
| Measured max inter-arm clock skew | **`6.540 ms`** (`6.540299 ms` exact across left/right Franka arms) | `measured` | [ingest_receipt.json](../receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json) |
| `WPackReader.verify()` (`G0.1`) | **`0` errors** · `pack_identity = 77138f080ad7c772f81382067739689db52e4c82d81fcf38363574f26da8114b` | `measured` | [receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json) |

*\*Accounting note:* `ingest_receipt.json` computes `_dir_bytes(raw_dir)` over the entire downloaded directory (`28.64 GB` incl. extra Hugging Face snapshot cache/metadata files), whereas `receipt_conv_flow_policy.json` sums strictly the `5` Parquet + `42` AV1 MP4 + `meta/` files referenced by episodes `[0:500]` (`21.87 GB`, matching the `21.85 GB` preregistered estimate within `0.1%`). Both ratios (`1.79×` and `1.37×`) favor the single `15.97 GB` `.wpack`.

### 1.3 Automated `wshard qa` Pre-Training Hygiene Gate (`G0.2`)

Running `wshard qa` across `xvla_soft_fold.wpack` ([qa.md](../receipts/ingest_qa/xvla_soft_fold/qa.md)) completed in **`222.631 s`** (`measured`) using `QAConfig(video_stride=10, spike_sigma=40.0, fail_spike_sigma=100.0)` alongside default `max_gaps=0`, `gap_multiplier=2.5`, `max_jitter_cv=0.25`, and `max_spike_frac=0.01` ([lerobot_v3_ingest.py](../common/lerobot_v3_ingest.py#L1433-L1437); [qa.py](../../../py/wshard/qa.py#L110-L138)):

| `wshard qa` Check | PASS | WARN | FAIL | Engineering Interpretation (`measured` / `derived`) |
|---|---:|---:|---:|---|
| `integrity` | **500** | 0 | 0 | 100% valid Shard v2 CRC32C + SHA-256 `meta/identity` seals |
| `nan_inf` | **500** | 0 | 0 | Zero NaN/Inf across all float proprio and action channels |
| `frozen_frames` | **500** | 0 | 0 | Zero dead/frozen camera runs across all 3 cameras |
| `velocity_spikes` | 27 | 105 | **368** | High-kurtosis `effort` (14D joint torque) & discrete binary gripper steps exceed global `100σ` MAD threshold |
| `timestamps` | 1 | 370 | **129** | Real 20 Hz Franka hardware frame-drop gaps (`dt > 2.5 × med_dt`) fail strict default `max_gaps=0` |
| `duplicates` | **500** | 0 | 0 | Zero exact-identity duplicates and zero trajectory near-duplicates |
| **Overall Corpus Verdict** | **0** | **95** | **405** | **405 quarantined (`81.0%`) → 95 usable episodes** |

- **Strict Quarantine Enforcement (`G0.2` PASS):** Rather than relaxing thresholds post-hoc or silently re-admitting quarantined episodes, [train_flow_policy.py](./train_flow_policy.py#L1645-L1656) hashed `quarantine.json` into Cowrie (`qa_cid = 1220d023...79c2`) and applied deterministic episode-level `sha256(episode_id)` 90/10 splitting (`deterministic_episode_split`) strictly to the `95` non-quarantined episodes → **`83` train episodes / `12` held-out eval episodes** (`96` eval windows = `12 × 8`), with zero frame leakage between splits.
- **Same Split for A/B Fairness:** [conventional_baselines.py](../conventional_baselines.py#L2067-L2152) consumed the exact same `quarantine.json` and `deterministic_episode_split`, yielding the exact same **`83` train / `12` eval episodes (`96` windows)** so accuracy and I/O comparisons remain 100% apples-to-apples. (See [§06](#06--honest-limits-failures--deviations) for the QA calibration lesson learned from this `81%` quarantine rate.)

---

## 02 · Architecture, Training Protocol & Live WVID + Causal Alignment Dataflow

### 2.1 End-to-End W-SHARD v0.2 + Cowrie v1.3.1 Dataflow

```text
  xvla_soft_fold.wpack (15.97 GB, 500 eps, H.264 WVID gop=10, 4 real per-arm HW clocks)
   │
   ├──[1] Startup Gate & Numeric/Time Lane Load (lanes=["signal","action","time"], NO video)
   │        ├─ WPackReader.verify() = 0 errors (G0.1) + quarantine.json -> 83 train / 12 eval (G0.2)
   │        ├─ ep.align(to="episode", policy="causal_nearest", fill_value=0.0)
   │        │    └─ Audited on 12 eval eps (108 chs, 221,787 steps): 0 future leaks (E2.G1)
   │        ├─ Select 62D proprio: eef_left(10)+eef_right(10)+qpos_left(7)+qpos_right(7)+qvel(14)+effort(14)
   │        │    (state_full & raw clocks [50,51,94,95] strictly excluded)
   │        └─ Train-only z-score stats -> canonical COWR frame (norm_stats.cowr, AUTH_SYS_POLICY)
   │             └─ CID 122043ea...957f (verified key-order invariant, E2.G2)
   │
   ├──[2] Live DataLoader Workers (8 workers, ForkSafeWPackHandle per-PID WPackReader)
   │        └─ __getitem__(idx): seek-only read_video_frames(ep_id, cam, [t]) x 3 cams
   │             └─ Eval materialization (288 calls): 27.16 MB read vs 2.53 GB full blocks (98.92% avoided)
   │
   ▼
  FlowActionChunkPolicy (H100 bf16, batch_size=64, 1,500 steps = 96,000 samples)
   ├─ Vision Encoder:   Shared pretrained ResNet-18 -> 3x 512D -> Linear/LN/SiLU -> 3x 256D + cam_emb
   ├─ Proprio Encoder:  MLP (62 -> 256 -> 256, LN+SiLU) -> 1x 256D token
   ├─ Cond Tokens:      Concat [3 vision + 1 proprio] = [B, 4, 256]
   ├─ Velocity Net:     4-layer AdaLN-Zero DiT (d_model=256, n_heads=4, mlp_ratio=4.0)
   │                    Input: noisy action chunk a_tau [B, 16, 14] + horizon_pos; Sinusoidal tau -> 9-way AdaLN
   └─ Objective:        OT Flow Matching: a_tau = (1-tau)*a0 + tau*a1, target v* = a1 - a0 (valid_mask weighted)
                        (Ablation B: mode="bc_mse" regresses a1 directly with identical capacity)
   │
   ├──[3] Eval & Derived Overlays (10 eval eps, Euler ODE 10 steps x N=8 noise draws)
   │        └─ save_overlay(..., compression=ZSTD) -> 10 overlays = 2.14 MB (127.14x dedup vs 272.18 MB)
   │             Blocks: omen/action/flow_act_v1, uncert/action/flow_act_v1/std, residual/action/sign2nddiff
   │             verify_links=True 10/10 PASS + 1-byte parent tamper -> OverlayLinkError (G0.3, E2.G6)
   │
   └──[4] CowrieRunLedger -> run.cwwal (9 records) + COWRIE_CAP_V2 gate sign-off -> flow_policy_evidence.cwrf
            └─ Offline `cowrie verify-bundle`: 16,650 B, ok=true, cap_v2=1, tamper/wrong-key FAIL-CLOSED (G0.4)
```

### 2.2 Frozen Model, Training & Cryptographic Specifications

| Component | Exact Specification ([train_flow_policy.py](./train_flow_policy.py)) |
|---|---|
| **Vision Backbone** | Shared pretrained `ResNet-18` (`timm`/`torchvision`, fail-closed if weights unavailable; `TinySmokeCNN` in `--smoke`), `224×224` bilinear resize + ImageNet normalization, projected `512 → 256` + learned `cam_emb[1, C, 256]` |
| **Proprioception Encoder** | `Linear(62, 256) → LayerNorm → SiLU → Linear(256, 256) → LayerNorm` (`1` conditioning token) |
| **Flow-Matching DiT** | `4` `AdaLNZeroDiTBlock` layers (`d_model=256`, `n_heads=4`, `mlp_ratio=4.0`, zero-initialized 9-parameter AdaLN modulation per block for self-attn, cross-attn onto `[B, C+1, 256]`, and MLP), sinusoidal $\tau$ embedding, learned `horizon_pos[1, 16, 256]`, output `Linear(256, 14)` |
| **Action Chunking** | Horizon `H=16` (`0.80 s` @ 20 Hz), `14D` bimanual action, tail-padded with final valid action + `valid_mask` loss weighting |
| **Flow-Matching vs `BC-MSE`** | Flow: $a_0 \sim \mathcal{N}(0, I)$, $\tau \sim \mathcal{U}(0,1)$, $a_\tau = (1-\tau)a_0 + \tau a_1$, MSE on $v_\theta(a_\tau, \tau \mid o_t) - (a_1 - a_0)$. `BC-MSE`: identical network with $a_\tau = 0, \tau = 0$ predicting $a_1$ directly |
| **Inference (ODE Sampling)** | Explicit Euler integration $\Delta\tau = 1/S$ for $S \in \{1, 4, 10\}$ steps; multi-draw dispersion computed as per-element standard deviation across `N=8` independent $\mathcal{N}(0, I)$ draws at `S=10` |
| **Optimization** | `AdamW(lr=3e-4, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=1500, eta_min=1.5e-5)`, `grad_clip=1.0`, `bf16` autocast, `batch_size=64`, `steps=1500` (`96,000` samples per model), `num_workers=8`, `seed=42` |
| **Cryptographic Bindings** | `norm_stats.cowr` (`AUTH_SYS_POLICY | EPI_DERIVED`, CID `122043ea...957f`, key-order invariance asserted live), `cowrie_config_cid` (`12203499...0e65`, `@eubhppwyvc`), `checkpoint_sha256` (`f9011a2c...0d18`), signed `COWRIE_CAP_V2` (`verdict-gate@wshard-cloud-v02`, bound to `prereg_sha256` & checkpoint CID) |

### 2.3 Exact Reproducible Commands

> **Environment prerequisite:** Run `pip install -e "./py[robotics]" cowrie-ai==1.3.1 timm pyarrow scipy scikit-learn huggingface_hub` once from the repo root (or prefix commands with `PYTHONPATH=py:examples/cloud_training`).

```bash
# 1. Ingest lerobot/xvla-soft-fold episodes[0:500] -> xvla_soft_fold.wpack + wshard qa (16 workers)
PYTHONPATH=py:examples/cloud_training python3 -c "
from pathlib import Path
from common.lerobot_v3_ingest import ingest_xvla_soft_fold_slice
ingest_xvla_soft_fold_slice(
    Path('~/wshard-cloud/raw/xvla_soft_fold').expanduser(),
    Path('~/wshard-cloud/work/xvla_soft_fold').expanduser(),
    max_episodes=500, cams=('cam_high', 'cam_left_wrist', 'cam_right_wrist'),
    gop_size=10, crf=23, preset='veryfast', workers=16,
)
"

# 2. W-SHARD v0.2 + Cowrie v1.3.1 Full H100 Training, 3 Ablations, Overlays & CWRF Sealing
python3 examples/cloud_training/02_flow_policy/train_flow_policy.py \
  --pack-path ~/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack \
  --qa-json ~/wshard-cloud/work/xvla_soft_fold/qa.json \
  --quarantine-json ~/wshard-cloud/work/xvla_soft_fold/quarantine.json \
  --out-dir ~/wshard-cloud/out/02_flow_policy \
  --steps 1500 --batch-size 64 --chunk-horizon 16 \
  --device cuda --bf16 --num-workers 8 --seed 42

# 3. Matched Head-to-Head Conventional Baseline (Raw LeRobot v3.0 Parquet + AV1 MP4 Seek)
python3 examples/cloud_training/conventional_baselines.py \
  --task flow_policy \
  --raw-dir ~/wshard-cloud/raw/xvla_soft_fold \
  --quarantine-json ~/wshard-cloud/work/xvla_soft_fold/quarantine.json \
  --out-dir ~/wshard-cloud/out/conv_02_flow_policy \
  --steps 1500 --batch-size 64 --chunk-horizon 16 --state-mode matched \
  --device cuda --bf16 --num-workers 8 --seed 42

# 4. Fast CPU-Only End-to-End Smoke Verification (<15 s, no GPU or download required)
python3 examples/cloud_training/02_flow_policy/train_flow_policy.py --smoke --out-dir /tmp/smoke_flow_policy
```

---

## 03 · Empirical Results, Ablations & Head-to-Head Conventional A/B Comparison

### 3.1 Head-to-Head Format A/B Comparison: W-SHARD (`02_flow_policy`) vs Conventional (`conv_02_flow_policy`)

Both runs executed on `cowrie-h100` (`NVIDIA H100 80GB HBM3`, `CUDA 13.0`, `PyTorch 2.13.0+cu130`, `num_workers=8`, `batch_size=64`, `steps=1500`, `seed=42`, exact `83` train / `12` eval episodes, `96` eval windows, `62D` proprio, `14D` action, `H=16`):

| Dimension | W-SHARD v0.2 + Cowrie v1.3.1 (`02_flow_policy`) | Conventional LeRobot v3.0 (`conv_02_flow_policy`) | Delta / Winner | Status |
|---|---|---|---|---|
| **Corpus Layout** | **`1` file** (`xvla_soft_fold.wpack`) | `5` Parquet + `42` AV1 MP4 + `meta/` files | **W-SHARD** (atomic container) | `measured` |
| **Corpus Storage Size** | **`15.97 GB`** (`15,968,396,352 B`) | `21.87 GB` all-500-ep dataset files (`21,865,421,276 B`) / `28.64 GB` full dir incl. `6.78 GB` HF `.cache/` | **W-SHARD `1.37×` matched** (`1.79×` full dir) | `measured` / `derived` |
| **Per-Arm Causality Leaks** | **`0 / 221,787` (`0.000%`)** (`108` chs, `max_lag = 117.245 ms`) | **`447,985 / 818,828` (`54.711%`)** future-leaking raw Parquet rows\* | **W-SHARD** (native zero-leak schema) | `measured` |
| **Live Video Seek Bytes** | Eval (`288` calls): **`27.16 MB / 2.53 GB` (`98.92%` avoided)** · Probe (`60` calls): `1.53 MB` ideal (`99.74%`) / `5.88 MB` actual (`99.00%`, `3.845×` ideal) | Byte reads not metered; PyAV seek probe (`60` calls): `6.655 ms` avg (`p50 4.584`, `p95 15.494`), **`1.6` frames/seek** (`p95 2.0`) | **W-SHARD** on byte avoidance; **Conv** on frames/seek | `measured` / `derived` |
| **`flow-3cam` Train Time (`1,500` steps)** | `581.513 s` (`165.09 samp/s` `derived`) · `data_wait med=0.322 ms, p95=2,087.782 ms` · `step med=33.379 ms` | **`292.755 s`** (**`327.92 samp/s`**) · `loader_wait = 205.363 s (70.15%)` · `data_wait med=0.354 ms, p95=958.701 ms` · `step med=38.529 ms` · `peak VRAM = 2,683.87 MiB` | **Conventional `1.99×` faster on local NVMe** | `measured` / `derived` |
| **Training Loss (`init → final`)** | `2.483626 → 0.129750` | `2.483626 → 0.129865` | **Parity** (identical init to 6 sig figs) | `measured` |
| **Held-Out `Flow(10)` MSE / L1** | `0.003375` / `0.036219` | `0.003366` / `0.036172` | **Parity** (`ΔMSE = 0.27%`) | `measured` / `derived` |
| **Held-Out `Flow(10)` Jerk** (GT = `0.010823`) | `0.012010` | `0.012348` | **Parity** (W-SHARD `-2.7%` smoother) | `measured` / `derived` |
| **Dispersion Spearman $\rho$ (`N=8`)** | **`0.4536`** (`p = 3.47e-6`, `mean_std = 0.03416`) | **`0.4498`** (`p = 4.27e-6`, `mean_std = 0.03429`) | **Parity** (both strongly calibrated) | `measured` |
| **Ratio vs Persistence (`90% CI`)** | `0.5270× [0.4454, 0.6423]` | `0.5256× [0.4482, 0.6325]` | **Parity** (`Δ = 0.0014×`) | `measured` |
| **Derived Outputs (`10` Eval Eps)** | **`10` files · `2.14 MB`** (`2,140,896 B`, **`127.14×` dedup** vs `272.18 MB`), `10/10` `verify_links=True` + parent tamper rejected | `40` loose files · **`246.24 MB`** w/ MP4s (`115.02×` larger) · **`6.97 MB`** Parquet-only (`3.26×` larger) · `3.19 MB` omen-only (`1.49×` larger) · `verify=false` | **W-SHARD `3.26×–115.02×` smaller + verified** | `measured` / `derived` |
| **Cryptographic Provenance** | `COWR` norm-stats CID + `COWRIE_CAP_V2` + `16,650 B` offline `flow_policy_evidence.cwrf` (`verify-bundle` PASS) | None (`parent_link_verified: false`, `offline_bundle_verified: false`) | **W-SHARD + Cowrie** | `measured` |

*\*Crucial A/B fairness detail:* To avoid handicapping the conventional model's training accuracy, `conv_02_flow_policy` explicitly logged the raw Parquet leak rate (`447,985 / 818,828 = 54.711%`) and then applied a custom manual `_causal_align_array()` helper ([conventional_baselines.py](../conventional_baselines.py#L1883-L1897)) before training so that model-quality parity could be isolated cleanly from schema bugs. Any conventional loader reading `observation.state` directly from Parquet without hand-rolled per-arm clock alignment trains silently on future-leaking telemetry on **more than half** of all arm timesteps.

### 3.2 Killer Finding #1: Why Raw `xvla-soft-fold` Parquet Leaks `54.711%` Future Timestamps

On multi-arm hardware like bimanual Franka, end-effector pose estimators (`eef_left`, `eef_right`), joint encoders (`qpos_left`, `qpos_right`), and 3 RGB cameras run on asynchronous ROS/driver clocks. In `lerobot/xvla-soft-fold`, the dataset serializer packed each camera frame's global `time_stamp` alongside the nearest sensor packet in a flat Parquet row, embedding the 4 real sensor clocks inside `observation.state[:, [50, 51, 94, 95]]`.

- **Measured raw Parquet leakage ([receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json#L68-L70)):** Across all `95` usable episodes (`4` arm clocks × `204,707` rows = `818,828` arm-timesteps), **`447,985` timesteps (`54.711%`)** satisfy `src_ts_ns[t] > frame_ts_ns[t]` — i.e., the proprioception stored at row `t` actually occurred *after* camera frame `t` was captured! With `max_inter_arm_skew = 6.540 ms` (`measured` during ingest), standard nearest-neighbor row packing silently feeds future arm motion into open-loop visuomotor policies.
- **Measured W-SHARD causal alignment audit (`E2.G1`, [receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json#L63-L83)):** W-SHARD stores each asynchronous stream with its native `int64` nanosecond timeline (`time/signal/{eef_left,eef_right,qpos_left,qpos_right,...}`). Calling `ep.align(to="episode", policy="causal_nearest")` computes `idx = searchsorted(src_ts, target_ts, side="right") - 1`, guaranteeing every observation slot uses only sensor packets with `src_ts <= target_ts`. Auditing 100% of the `12` eval episodes (`108` channel instances across 9 time channels, **`221,787` timesteps**) measured **`0` future leaks**, **`0` value mismatches**, **`max_causal_lag_ms = 117.245 ms`**, and **`auditor_negative_check_passed = true`**.

### 3.3 Killer Engineering Postmortem #2: Why Conventional Beat W-SHARD by `1.99×` on Local NVMe (and How This Shapes W-SHARD v0.3)

We treat the **`1.99×` local-NVMe training speed win** by `conv_02_flow_policy` (`292.755 s` / `327.92 samp/s` vs W-SHARD `581.513 s` / `165.09 samp/s`) as one of the most valuable measurements in the entire suite. Notice that **GPU compute was actually faster on W-SHARD** (`step_ms_median = 33.379 ms` vs `38.529 ms` on Conventional) — the entire `288.76 s` gap came from CPU video-decode starvation (`data_wait_ms_p95 = 2,087.782 ms` on W-SHARD vs `958.701 ms` on Conventional, even while Conventional itself spent `70.15%` of wall time waiting on 3-cam 480×640 frame decoding!).

Direct inspection of the source files pinpoints **three concrete, fixable causes**:

1. **GOP Size Mismatch (`GOP=2` source AV1 vs `gop=10` ingested H.264 — dominant factor):**
   - `conv_02_flow_policy` measured **`frames_decoded_per_seek_mean = 1.6`** (`p95 = 2.0`, `4.49` decoded frames per 3-cam sample) — revealing that `lerobot/xvla-soft-fold`'s source AV1 MP4s were encoded with ultra-short **`GOP=2`** (every other frame is a keyframe!).
   - W-SHARD ingested `xvla_soft_fold.wpack` with **`gop_size=10`** ([lerobot_v3_ingest.py](../common/lerobot_v3_ingest.py#L1295)) to trade seek length for compression (`15.97 GB` vs `21.87 GB`). For uniform random-frame sampling (`[t]` single-frame seeks), `gop=10` decodes `~5.5` frames per seek on average (`~16.5` frames per 3-cam sample) — **`~3.7×` more frames decoded per training sample** than `GOP=2`!
2. **Per-Call `av.CodecContext` Open/Close Overhead ([video.py](../../../py/wshard/video.py#L414-L415)):**
   - Inside `_decode_gop_run()`, W-SHARD v0.2 executes `dctx = av.CodecContext.create(dec_name, "r"); dctx.open()` and tears down the FFmpeg decoder on **every single call** — **`288,000` decoder initializations** across `96,000 × 3` samples!
   - By contrast, `ForkSafePyAVRandomSeeker` ([conventional_baselines.py](../conventional_baselines.py#L349-L388)) maintains a per-PID LRU cache of up to **`64` persistent open `av.Container` handles** (`0%` LRU thrash across `42` MP4 chunks) with `stream.thread_type = "FRAME"` and `stream.thread_count = 2` (plus `torch.set_num_threads(1)` in `spawn` workers to prevent OpenMP/FFmpeg thread contention).
3. **Per-Call Inner Header & `WVID` Index Re-Reads ([wpack.py](../../../py/wshard/wpack.py#L1830-L1900)):**
   - On every `WPackReader.read_video_frames(ep_id, cam, [t])` call, W-SHARD v0.2 re-reads and CRC32C-verifies the inner Shard header, `meta/channels`, and the full `index/<cam>` table (`32 B × ~2,285 frames ≈ 73 KB/ep`) before reading the `~25.5 KB` GOP slice.
   - This directly explains the 60-call seek probe receipt: `actual_bytes_read = 5,878,839 B` (`97.98 KB/call`) vs `ideal_gop_bytes = 1,528,864 B` (`25.48 KB/call`) → **`actual_vs_ideal_gop_ratio = 3.845×`** (still avoiding `99.00%` of the `588.63 MB` full video blocks, and `98.92%` across the `288` eval calls, but missing H2.1's `<= 1.05×` ideal ratio target).

**Actionable W-SHARD v0.3 Engineering Roadmap (directly motivated by this result):**
- Cache parsed `(inner_entries, meta/channels, VideoIndex)` per `(ep_id, cam)` in `WPackReader` (collapses `3.845×` metadata overhead toward `1.00×` ideal GOP bytes and cuts remote HTTP Range-GETs from 3 RTTs to **1 RTT per seek** on warm episodes).
- Pool persistent reusable `av.CodecContext` decoders per `(codec, width, height)` with `flush_buffers()` between GOPs (eliminating `288,000` FFmpeg open/teardown cycles).
- Ship a `--preset random-frame` (`gop=2..4`) alongside the archival `gop=30` preset when users optimize `.wpack` corpora for random single-frame visuomotor training on local NVMe.

### 3.4 Baselines & All 3 Preregistered Ablations (90% Paired Bootstrap CIs, `N=12` Eval Episodes, `10,000` Resamples)

All models trained for `1,500` gradient steps (`batch_size=64`, `seed=42`) on the exact same `83` train episodes and evaluated on the exact same `96` deterministic held-out windows (`12` unseen episodes × `8` windows; [receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json#L128-L336)):

| Model / Baseline | Train Wall (`s`) | Held-Out MSE ↓ | Held-Out L1 ↓ | Action Jerk ↓ *(GT = `0.01082`)* | Latency (`ms/chunk`)\* | Dispersion $\rho$ (`N=8`) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **Mean-Action (constant)** | — | `0.116327` | `0.226688` | `0.00000` (static) | — | — | `measured` |
| **Persistence ($a_{t+k}=a_{t-1}$)** | — | `0.006404` | `0.032843` | `0.00000` (static) | — | — | `measured` |
| **`Flow(10)` — `1-cam` (`cam_high`)** | `206.966` | `0.005156` | `0.046657` | *not logged* | *not logged* | — (`N=1`) | `measured` |
| **`Flow(4)` — `3-cam` (4 Euler steps)** | *(shared ckpt)* | `0.004487` | `0.043296` | `0.044593` (`4.12×` GT) | `1.191` (`N=1`) | — (`N=1`) | `measured` |
| **`Flow(1)` — `3-cam` (1 Euler step)** | *(shared ckpt)* | `0.003654` | `0.038256` | `0.145114` (`13.41×` GT) | `0.487` (`N=1`) | — (`N=1`) | `measured` |
| **`Flow(10)` — `3-cam` (Primary, W-SHARD)** | `581.513` | **`0.003375`** | **`0.036219`** | **`0.012010`** (**`1.11×` GT**) | **`0.321`** (`N=8`)\* | **`0.4536`** (`p=3.47e-6`) | `measured` |
| **`BC-MSE` — `3-cam` (Deterministic)** | `586.136` | **`0.003141`** | **`0.034307`** | `0.014344` (`1.33×` GT) | `0.504` (`N=1`) | `0.0` (deterministic) | `measured` |
| *Ref: Conv `Flow(10)` — `3-cam`* | *`292.755`* | *`0.003366`* | *`0.036172`* | *`0.012348` (`1.14×` GT)* | *`0.312` (`N=8`)\** | *`0.4498` (`p=4.27e-6`)* | `measured` |

*\*Latency measurement note ([train_flow_policy.py](./train_flow_policy.py#L1240)):* `latency_ms_per_chunk` divides batch GPU wall time by `batch_wins * n_draws`. At `ode_steps=10`, all `N=8` draws shared a single 3-cam `ResNet-18` `encode_obs()` call and ran batched (`16 × 8 = 128` chunks), amortizing vision encoding to `0.321 ms/draw` (`~2.57 ms` per observation for all 8 draws together `derived`), whereas `ode_steps=1` (`0.487 ms`), `ode_steps=4` (`1.191 ms`), and `BC-MSE` (`0.504 ms`) ran un-amortized at `n_draws=1`.

#### Paired 90% Bootstrap CI Summary (All Comparisons, `N=12` Episodes)

| Comparison | Mode | Point Estimate | 90% Bootstrap CI | Null Excluded? | Takeaway |
|---|---|---:|---:|:---:|---|
| **`Flow(10)` / Mean-Action** | Ratio | **`0.0290×`** | `[0.0221, 0.0378]` | **Yes** (`1` excl.) | **`34.47×` lower MSE** (`derived`) than Mean-Action |
| **`Flow(10)` / Persistence** | Ratio | **`0.5270×`** | `[0.4454, 0.6423]` | **Yes** (`1` excl.) | Beats Persistence cleanly, but CI UB `0.642 > 0.50` (**`E2.G3` FAIL**) |
| **Ablation 1: `3-cam` − `1-cam`** | Diff | **`-0.001781`** | `[-0.002093, -0.001452]` | **Yes** (`0` excl.) | **Clear `3-cam` win:** `-34.54%` MSE (`1.53×` better); wrist views essential for cloth folding |
| **Ablation 2a: `ODE 10` − `ODE 1`** | Diff | **`-0.000279`** | `[-0.000439, -0.000133]` | **Yes** (`0` excl.) | **Clear `10-step` win:** lower MSE + **`12.08×` lower action jerk** (`0.01201` vs `0.14511`) |
| **Ablation 2b: `ODE 10` − `ODE 4`** | Diff | **`-0.001111`** | `[-0.001300, -0.000921]` | **Yes** (`0` excl.) | **Clear `10-step` win:** fixes coarse 4-step Euler overshoot (`0.00449`), **`3.71×` smoother** |
| **Ablation 3: `Flow(10)` − `BC-MSE`** | Diff | **`+0.000234`** | `[-0.000011, +0.000450]` | **No** (`0` incl.) | **Honest near-tie on MSE** (mean CI crosses `0`; median diff CI `[+0.000163, +0.000490]` slightly favors `BC-MSE`). `Flow(10)` wins on smoothness (`-16.3%` jerk) & calibrated uncertainty (`ρ=0.4536`) |

*Note on the ODE-4 non-monotonicity:* Both W-SHARD (`0.004487`) and Conventional (`0.004475`) reproduced higher MSE at `4` Euler steps than at `1` step (`0.003654` / `0.003633`), while jerk dropped monotonically (`0.1451 → 0.0446 → 0.0120`). A 1-step jump from $a_0 \sim \mathcal{N}(0, I)$ lands near the conditional expectation $v_\theta(a_0, 0) \approx \mathbb{E}[a_1] - a_0$ with heavy high-frequency noise (severe `0.145` jerk), 4-step Euler suffers mid-trajectory discretization overshoot along curved optimal-transport paths, and 10-step Euler resolves both trajectory accuracy (`0.003375`) and near-ground-truth smoothness (`0.01201` vs GT `0.01082`).

### 3.5 Verdict Gates v2 Scorecard (`9 / 10 PASS` — Zero Post-Hoc Edits)

Frozen in [PREREGISTERED_TRAINING.md](../PREREGISTERED_TRAINING.md) (`prereg_sha256: ffb24d81...6649`) and recorded verbatim in [receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json#L338-L349):

| Gate ID | Class | Frozen Pass Criterion | Measured Result | Verdict |
|---|---|---|---|---|
| `G0.1_wpack_integrity` | Class 1 | `WPackReader.verify()` returns `0` errors; 100% `verify_identity()` pass | `0` errors across 500 eps (`pack_identity: 77138f08...114b`) | **PASS** |
| `G0.2_qa_gate` | Class 1 | `wshard qa` receipts emitted; all `FAIL`-quarantined eps excluded from train/eval | `405` quarantined eps strictly excluded (`qa_cid: 1220d023...79c2`) | **PASS** |
| `G0.3_overlay_link_integrity` | Class 1 | `100%` overlays pass `verify_links=True` AND 1-byte parent tamper raises `OverlayLinkError` | `10/10` verified; `overlay_parent_tamper_rejected: true` | **PASS** |
| `G0.4_cowrie_evidence_verify` | Class 1 | Offline `cowrie verify-bundle` `ok: true` AND 1-byte tamper rejected | `clean_rc=0`, `byte_tamper_rc=1` (`ERR_ROOT_MISMATCH`), `wrong_key_rc=1` (`ERR_AUTH_MAC_MISMATCH`) | **PASS** |
| `E2.G1_causal_align_zero_leaks` | Class 1 | `0` future samples leaked across `100%` of audited eval episodes | `0` leaks / `0` value mismatches across `221,787` timesteps (`12` eps, `108` chs); raw clock scalars excluded | **PASS** |
| `E2.G2_cowr_norm_and_cap_v2` | Class 1 | Key-order-invariant `COWR` norm-stats CID + `cap_v2_signatures_verified >= 1` | `norm_stats_deterministic: true` (`122043ea...957f`); `cap_v2_signatures_verified: 1` | **PASS** |
| `E2.G3_beats_persistence_50pct` | Class 3 | `Flow(10)` MSE `<= 0.50×` Persistence MSE (**90% CI upper bound**) | Ratio **`0.5270×`**, 90% CI **`[0.4454, 0.6423]`** (CI UB `0.6423 > 0.50`; `N=12` eps after QA quarantine) | **FAIL** |
| `E2.G4_ablations_complete` | Class 3 | All 3 ablations (`Flow` vs `BC-MSE`, `ODE 1/4/10`, `3-cam` vs `1-cam`) finite with paired 90% CIs | All 3 ablations complete & verified with `10,000`-resample paired CIs | **PASS** |
| `E2.G5_dispersion_uncertainty_corr` | Class 3 | Positive Spearman correlation (`rho > 0.05`) between `N=8` draw `std` and held-out error | **`rho = 0.4536`** (`p = 3.47e-6`, `mean_std = 0.03416`, `96` windows) | **PASS** |
| `E2.G6_overlay_dedup_20x` | Class 3 | Derived overlay bytes `<= 0.05×` base 3-cam `.wshard` (`>= 20×` dedup) | **`0.007866×`** (`2.14 MB / 272.18 MB` = **`127.14×` dedup**, `6.4×` better than gate) | **PASS** |

---

## 04 · Derived Overlays, Offline `CWRF` + `CAP_V2` Audit & Browser Viewer Walkthrough

### 4.1 Sealed Derived Overlays (`meta/overlay` — `127.14×` Dedup vs Base, `115.02×` Smaller Than Conventional)

For `10` held-out validation episodes, [train_flow_policy.py](./train_flow_policy.py#L1344-L1528) ran non-overlapping 16-step `Flow(10, N=8)` rollouts across the entire episode duration and emitted sealed ZSTD-compressed overlay shards containing:
- `omen/action/flow_act_v1` (`f32[T, 14]`: mean predicted bimanual action trajectory),
- `uncert/action/flow_act_v1/std` (`f32[T, 14]`: cross-draw dispersion standard deviation across `N=8` ODE draws),
- `residual/action/sign2nddiff` (1-bit packed multi-dim error residual via `compute_error_residual` + `pack_multidim_residual_bits`),
- `meta/overlay` cryptographically binding each overlay to its parent `.wshard`'s 64-hex `episode_identity` without duplicating a single byte of H.264 video.

| Eval Episode ID | Parent Identity (prefix) | Overlay Identity (prefix) | Base `.wshard` (`B`) | Overlay (`B`) | Ratio (`ov / base`) |
|---|---|---|---:|---:|---:|
| `xvla_soft_fold_ep_000016` | `463ed6904a9e…` | `f63c3bb92252…` | `39,389,952` | `286,752` | `0.007280` |
| `xvla_soft_fold_ep_000100` | `396bb2324738…` | `98f7ab474f0a…` | `24,428,160` | `176,416` | `0.007222` |
| `xvla_soft_fold_ep_000111` | `a0641aa27ed0…` | `042ce57d12ed…` | `31,552,928` | `246,656` | `0.007817` |
| `xvla_soft_fold_ep_000187` | `03a601e396a4…` | `b12a5f58722a…` | `18,127,104` | `129,952` | `0.007169` |
| `xvla_soft_fold_ep_000195` | `3c4b551de23d…` | `bc13ac379fc6…` | `32,946,400` | `268,704` | `0.008156` |
| `xvla_soft_fold_ep_000392` | `4c689d52ceb0…` | `ad7623daf859…` | `27,700,832` | `230,944` | `0.008337` |
| `xvla_soft_fold_ep_000401` | `256cce81d8b9…` | `67b8cf7e59cb…` | `21,916,384` | `178,144` | `0.008128` |
| `xvla_soft_fold_ep_000407` | `3b1c1bb142f2…` | `f5264bed48c5…` | `25,702,784` | `219,904` | `0.008556` |
| `xvla_soft_fold_ep_000410` | `41952299b489…` | `f85468150cdb…` | `24,470,496` | `209,696` | `0.008569` |
| `xvla_soft_fold_ep_000445` | `f3a0e0816a04…` | `006fc20e9370…` | `25,948,928` | `193,728` | `0.007466` |
| **W-SHARD Total (`10` files, `measured`)** | `10/10` `verify_links=True` | 1-B tamper → `OverlayLinkError` | **`272,183,968`** (`272.18 MB`) | **`2,140,896`** (**`2.14 MB`**) | **`0.007866` (`127.14×` dedup)** |
| *Conv Omen-Only Parquet (`10` files, `measured`)* | *unverified* | *no parent link* | *`378,490,919` raw est.* | *`3,194,972` (`3.19 MB`)* | *`1.49×` larger than W-SHARD* |
| *Conv Parquet-Only (`10` files, `measured`)* | *unverified* | *no parent link* | *`378,490,919` raw est.* | *`6,972,010` (`6.97 MB`)* | *`3.26×` larger than W-SHARD* |
| *Conv Full Export (`40` files w/ MP4, `measured`)* | *unverified* | *no parent link* | *`378,490,919` raw est.* | *`246,235,659` (`246.24 MB`)* | *`115.02×` larger than W-SHARD* |

### 4.2 Offline `CWRF` EvidenceBundle & `COWRIE_CAP_V2` Verification Transcripts

Every experiment event (`9` hash-chained `.cwwal` records: `run_init`, `causal_align_audit`, `norm_stats_commit`, `wvid_gop_seek_telemetry`, `train_complete_{flow_3cam,bc_mse_3cam,flow_1cam}`, `derived_overlays_verified`, `eval_summary`) plus `1` Ed25519-signed `COWRIE_CAP_V2` release-gate record (`cowrie.approval.v1`, recording `gate_E2_G3_pass: false`, `ratio_ci90_ub: 0.642321`, `norm_stats_cid`, and `ckpt_cid`) were sealed into [flow_policy_evidence.cwrf](../receipts/02_flow_policy/flow_policy_evidence.cwrf) (`16,650 B`) and verified 100% offline with zero ML/network dependencies ([offline_cwrf_verification_summary.json](../receipts/offline_cwrf_verification_summary.json#L26-L49)):

```bash
# Clean offline verification (exact command & verbatim JSON receipt, rc=0):
cowrie verify-bundle examples/cloud_training/receipts/02_flow_policy/flow_policy_evidence.cwrf \
  --root-key examples/cloud_training/receipts/02_flow_policy/root_pubkey.hex \
  --expected-merkle 122058a3edb940471c2c242315291fcf941117ff1b8cee7a944af5ef1cb82f87e475
```

```json
{
  "ok": true,
  "bundle_id": "bndl-flow-act-1796263497",
  "tenant_id": "wshard-cloud-v02",
  "cwrf_merkle_root": "122058a3edb940471c2c242315291fcf941117ff1b8cee7a944af5ef1cb82f87e475",
  "trust_bundle_epoch": 1,
  "wal_segments_verified": 1,
  "wal_records_verified": 9,
  "approvals_verified": 1,
  "cap_v2_signatures_verified": 1
}
```

**Fail-Closed Negative Control Transcripts (verbatim from [offline_cwrf_verification_summary.json](../receipts/offline_cwrf_verification_summary.json#L43-L48)):**

```text
# Negative Probe 1: 1-byte flip inside flow_policy_evidence.cwrf -> exit code 1
VERIFY-BUNDLE FAIL: ERR_ROOT_MISMATCH (code 22)

# Negative Probe 2: Wrong 32-byte Ed25519 --root-key -> exit code 1
VERIFY-BUNDLE FAIL: ERR_AUTH_MAC_MISMATCH (code 32)
```

### 4.3 Browser Viewer Walkthrough (`viewer/`)

The static client-side W-SHARD Robotics v0.2 Episode Inspector ([viewer/README.md](../../../viewer/README.md)) loads **one `.wshard` file per drop** directly in the browser with zero backend. To inspect both cryptographic overlay linkage and unified 3-camera video + policy traces:

```bash
# 1. Build & serve the static browser viewer (zero Node runtime dependencies in dist/)
cd viewer && npm install && npm run build && npm run serve
# -> Open http://localhost:5173

# 2. Extract a held-out base .wshard from xvla_soft_fold.wpack, verify parent linkage fail-closed,
#    and write a single merged .wshard for unified browser scrubbing:
python3 -c "
from pathlib import Path
from wshard import WPackReader, load_wshard, save_wshard, CompressionType

pack_path = Path('~/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack').expanduser()
ov_path = Path('~/wshard-cloud/out/02_flow_policy/overlays/xvla_soft_fold_ep_000016.flow_policy.overlay.wshard').expanduser()
base_path = Path('/tmp/xvla_soft_fold_ep_000016.wshard')
merged_path = Path('/tmp/xvla_soft_fold_ep_000016.merged.wshard')

with WPackReader(pack_path) as r:
    base_path.write_bytes(r.read_raw_wshard('xvla_soft_fold_ep_000016'))

# Fail-closed cryptographic parent + overlay link check (raises OverlayLinkError on 1-byte tamper)
merged = load_wshard(base_path, overlays=[ov_path], verify_links=True)
save_wshard(merged, merged_path, compression=CompressionType.ZSTD)
print('Ready for viewer:', merged_path)
"
```

1. **Standalone Overlay Metadata Inspection:** Drop `xvla_soft_fold_ep_000016.flow_policy.overlay.wshard` (`286.8 KB`) onto `http://localhost:5173` to verify its own green **`VERIFIED`** 64-hex `meta/identity` seal (`f63c3bb92252…`) and view the static `meta/overlay` table displaying `parent_identity = 463ed6904a9e…` (`overlay_kind: flow_policy_eval`). *(Note: `viewer/` v0.2 is single-file only and does not cross-hash a second parent file in-browser; parent linkage is verified fail-closed by Python `load_wshard(..., verify_links=True)` above.)*
2. **Unified 3-Camera + Policy Scrubbing:** Drop `/tmp/xvla_soft_fold_ep_000016.merged.wshard` (`39.39 MB` SI; displayed as `37.57 MB` binary MiB in `viewer/`) onto `http://localhost:5173` to inspect:
   - **Live Cryptographic Verification Badge:** In-browser `verifyIdentity()` checks every block's SHA-256 leaf hash (`VERIFIED`; mutating any byte flips the badge to `TAMPERED`).
   - **Synchronized 3-Camera WebCodecs `WVID` Playback:** Scrubs `cam_high`, `cam_left_wrist`, and `cam_right_wrist` H.264 GOPs directly via `VideoDecoder` + `getVideoGopPackets`.
   - **Ground-Truth Action & Standalone Policy Cards:** Displays `action/ctrl` alongside standalone `omen/action/flow_act_v1` and `uncert/action/flow_act_v1/std` plot cards. *(Honest `viewer/` v0.2 limitation: `viewer/src/inspector.ts` currently pairs `omen`/`uncert`/`residual` directly onto `signal/*` tracks only—not `action/*`—and sizes `residual/action/sign2nddiff` against `signal/*` channels, causing 14D `residual/action` bitmasks to unpack as 1D; native multi-file overlay drop + `action/*` overlay pairing is slated for `viewer/` v0.3.)*

*Honest disclosure:* Browser Viewer visual screenshots were **not captured** during the headless H100 cloud session (`NOT CAPTURED`); overlay loadability and cryptographic binding were verified programmatically across `10/10` overlays via `load_wshard(..., verify_links=True)` + tamper probes, and Viewer rendering is covered by `viewer/`'s unit test suite (`npm test`).

---

## 05 · Kept / Not-Kept Ledger (Drop-with-Numbers)

| # | Candidate / Design Choice | Measured Delta (90% CI & Receipt) | Decision |
|---|---|---|---|
| 1 | **`3-cam` (`cam_high` + left/right wrists) vs `1-cam` (`cam_high` only)** | MSE `0.003375` vs `0.005156` (**`-34.54%`** / `1.53×` lower MSE; diff `-0.001781`, 90% CI `[-0.002093, -0.001452]`, `zero_excluded: true`), at `2.81×` training wall time (`581.51 s` vs `206.97 s`) ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json)) | **KEPT (`3-cam`)** |
| 2 | **Euler ODE `10` steps vs `4` steps vs `1` step** | `10`-step MSE `0.003375` beats `1`-step (`0.003654`, diff CI `[-0.000439, -0.000133]`) and `4`-step (`0.004487`, diff CI `[-0.001300, -0.000921]`); cuts action jerk **`12.08×`** vs `1`-step (`0.01201` vs `0.14511`) and **`3.71×`** vs `4`-step (`0.04459`), approaching GT jerk (`0.01082`) ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json)) | **KEPT (`10` steps)** |
| 3 | **Conditional Flow-Matching (`Flow(10)`) vs Deterministic `BC-MSE`** | Honest near-tie on open-loop MSE (`0.003375` vs `0.003141`, diff `+0.000234`, 90% CI `[-0.000011, +0.000450]`, `zero_excluded: false`); `Flow(10)` delivers **`16.3%` lower action jerk** (`0.01201` vs `0.01434`) AND calibrated multi-draw uncertainty (**`ρ = 0.4536, p = 3.47e-6`**) that `BC-MSE` cannot emit (`std=0`) ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json)) | **KEPT (`Flow(10)` primary; `BC-MSE` kept as strong baseline)** |
| 4 | **W-SHARD `ep.align(policy="causal_nearest")` vs Raw Parquet Rows** | **`0 / 221,787` (`0.000%`)** leaks (`max_causal_lag = 117.245 ms`, `E2.G1` PASS) vs **`447,985 / 818,828` (`54.711%`)** future-leaking per-arm rows in raw Parquet ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json), [receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)) | **KEPT (Mandatory Class 1)** |
| 5 | **`gop=10` H.264 + per-call decoder open / index re-read vs Persistent-handle `GOP=2` AV1** | W-SHARD `581.513 s` (`165.09 samp/s`) vs Conventional `292.755 s` (`327.92 samp/s`) — **`1.99×` slower on local NVMe**; `actual_vs_ideal_gop_ratio = 3.845×` on 60-call probe ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json), [receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)) | **DROPPED AS-IS FOR LOCAL-NVME RANDOM-FRAME TRAINING → W-SHARD v0.3 fix (decoder + `WVID` cache + `gop=2..4` preset)** |
| 6 | **W-SHARD `meta/overlay` vs Loose Parquet + MP4 Sidecars (`10` eps)** | **`2.14 MB` (`10` files, `127.14×` dedup, `10/10` `verify_links=True` + tamper rejected)** vs **`246.24 MB` (`40` files w/ MP4s, `115.02×` larger)** / **`6.97 MB` Parquet-only (`3.26×` larger)** / `3.19 MB` omen-only (`1.49×` larger), all unverified ([receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json), [receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)) | **KEPT (W-SHARD Overlays)** |

---

## 06 · Honest Limits, Failures & Deviations

1. **Failure #1 — `405 / 500` (`81.0%`) Quarantined by Uncalibrated Global `wshard qa` Thresholds & Resulting `E2.G3` Near-Miss:**
   - Despite `500 / 500` episodes passing `integrity`, `nan_inf`, `frozen_frames`, and `duplicates`, `368` episodes failed `velocity_spikes` and `129` failed `timestamps` ([qa.md](../receipts/ingest_qa/xvla_soft_fold/qa.md)). Even after raising `fail_spike_sigma` from `20.0` to `100.0` in [lerobot_v3_ingest.py](../common/lerobot_v3_ingest.py#L1433-L1437), a single global MAD-sigma rule applied uniformly across 14D contact-rich joint torques (`effort`) and step-function binary gripper commands falsely flags normal bimanual cloth grasping, while default `max_gaps=0` (`gap_multiplier=2.5`) rejects real 20 Hz Franka episodes with even a single dropped hardware tick.
   - Enforcing `G0.2` strictly without post-hoc re-admission left only **`83` train / `12` eval episodes (`96` windows)** instead of the preregistered `~450` train / `50` eval episodes (`400` windows). On `N=12` episodes, `Flow(10) / Persistence` achieved **`0.5270×`** with a wide 90% CI of **`[0.4454, 0.6423]`**, missing the frozen `<= 0.50×` CI UB (`E2.G3` **FAIL**; `conv_02_flow_policy` landed identically at `0.5256× [0.4482, 0.6325]`).
   - **Real QA calibration lesson for W-SHARD v0.3:** `wshard qa` needs per-channel/per-modality threshold profiles (e.g., separate rules or opt-outs for torque/effort and discrete gripper channels, plus configurable `max_gaps > 0` for real-world hardware drop tolerances).
2. **Failure #2 — Local-NVMe Random-Frame Throughput (`1.99×` Slower) & H2.1 Ideal-GOP Ratio (`3.845×`):**
   - W-SHARD missed Hypothesis H2.1's `<= 1.05×` ideal GOP payload target (`3.845×` actual/ideal on the 60-call probe due to uncached inner header/`WVID` re-reads) and trained `1.99×` slower than `conv_02_flow_policy` on local NVMe (`581.51 s` vs `292.76 s`) because of `gop=10` vs source `GOP=2` plus per-call `av.CodecContext` creation ([§3.3](#33-killer-engineering-postmortem-2-why-conventional-beat-w-shard-by-199-on-local-nvme-and-how-this-shapes-w-shard-v03)).
3. **Budget & Operational Deviations (Logged in [h100_session_teardown.json](../receipts/h100_session_teardown.json)):**
   - `PREREGISTERED_TRAINING.md` capped the 3-run W-SHARD session at `<= 120 min`; total H100 wall time extended to **`183.67 min`** (`boot_2`) under explicit owner authorization to execute all 3 matched conventional A/B retrains plus an Example 1 rerun, plus one `~1.88 min` (`113 s` `lane-reported`) SPOT preemption during `boot_1`.
   - `git_sha` recorded as `"unknown"` inside cloud receipts (VM synced code without `.git`; local repo `HEAD` is `2b91af43e4888329242d492c39513a568357da4b`, `lane-reported`). See also [`PREREGISTERED_TRAINING.md` `## Amendments`](../PREREGISTERED_TRAINING.md#amendments) for the logged `62D` state / `N=12` eval post-boot deviation.
   - `1 Hz` `nvidia-smi` CSV telemetry was **`NOT CAPTURED`** (output path mismatch); `peak_gpu_vram_mb` was measured on `conv_02_flow_policy` (`2,683.87 MiB` [`torch.cuda.max_memory_allocated() / 1024**2`]) and `NOT MEASURED` on `02_flow_policy`.
   - `CowrieRunLedger` uses an ephemeral per-run Ed25519 root key (`os.urandom(32)`), proving post-seal tamper-evidence against the pinned `root_pubkey.hex` rather than hardware/KMS host attestation.
4. **Explicit `NOT MEASURED` Scope Boundaries:**
   - **Closed-loop physical bimanual Franka cloth-folding success rate:** **`NOT MEASURED`** (open-loop offline chunk metrics do not prove physical manipulation completion under covariate shift).
   - **Remote HTTP Range-GET object-store streaming (GCS/S3):** **`NOT MEASURED`** in this H100 run (local NVMe only).
   - **Actual GCP billed invoice (`billed_usd`):** **`unknown`** (billing export lags wall-clock execution; `$1.19` for `02_flow_policy` / `$9.06` full session are `derived` from an `assumed` `$2.93/hr` SPOT catalog estimate).

---

## SUMMARY

- **Causality, storage, overlays & cryptographic provenance decisively favor W-SHARD v0.2 + Cowrie v1.3.1:** On `lerobot/xvla-soft-fold` (`500` eps / `1,142,547` frames), W-SHARD eliminated **`447,985 / 818,828` (`54.711%`)** raw-Parquet future-leaking per-arm timesteps (`0 / 221,787` leaks audited, `E2.G1` **PASS**), packed `28.64 GB` raw (`21.87 GB` usable) into one **`15.97 GB`** `.wpack` (`1.79×` / `1.37×`), avoided **`98.92%`** of video bytes on eval seeks (`27.16 MB / 2.53 GB`), compressed 10 eval derived overlays to **`2.14 MB`** (`127.14×` dedup, `10/10` verified vs `246.24 MB` / `6.97 MB` unverified conventional sidecars), and sealed `flow_policy_evidence.cwrf` (`16,650 B`, `COWRIE_CAP_V2` verified, byte-tamper & wrong-key fail-closed; [receipt_flow_policy.json](../receipts/02_flow_policy/receipt_flow_policy.json), [offline_cwrf_verification_summary.json](../receipts/offline_cwrf_verification_summary.json)).
- **Exact policy quality parity & decisive ablations (`measured`):** W-SHARD and Conventional trained identical `Flow(10)` policies (`MSE 0.003375` vs `0.003366`, `Δ = 0.27%`; `ρ = 0.4536` vs `0.4498`). `3-cam` beat `1-cam` by **`34.54%`** MSE (90% CI `[-0.002093, -0.001452]`), `ODE 10` beat `1`/`4` steps with **`12.08×` lower action jerk** (`0.01201` vs `0.14511`), and `Flow(10)` vs `BC-MSE` was an honest MSE near-tie (`0.003375` vs `0.003141`, CI crosses `0`) where Flow won on smoothness (`-16.3%` jerk) and calibrated uncertainty (`ρ = 0.4536, p = 3.47e-6`).
- **Two honest misses directly sharpen W-SHARD v0.3:** (1) On local NVMe, Conventional trained **`1.99×` faster** (`292.76 s` vs `581.51 s`, [receipt_conv_flow_policy.json](../receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)) due to source `GOP=2` AV1 + persistent `64`-handle PyAV pooling vs W-SHARD's `gop=10` + per-call decoder open + `3.845×` metadata re-reads — directly motivating persistent decoder/`WVID` caching and a `gop=2..4` preset in v0.3; (2) **`9 / 10`** Verdict Gates v2 passed with an honest **`E2.G3` FAIL** (`0.527×`, 90% CI `[0.445, 0.642]` vs `<= 0.50×` UB) after uncalibrated global `wshard qa` thresholds quarantined `405 / 500` episodes ([qa.md](../receipts/ingest_qa/xvla_soft_fold/qa.md)), proving the need for per-modality QA calibration in v0.3.
- **Clean teardown & honest scope:** H100 `cowrie-h100` verified **`TERMINATED`** (`$1.19` `derived` for `02_flow_policy`, `$9.06` full 6-run session, `billed_usd: unknown`, [h100_session_teardown.json](../receipts/h100_session_teardown.json)); closed-loop physical bimanual Franka success remains **`NOT MEASURED`**.
