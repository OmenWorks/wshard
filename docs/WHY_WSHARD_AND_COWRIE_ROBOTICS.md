# Why Robotics Labs Need W-SHARD and Cowrie — Fixing the Unverified Data Seam in Embodied AI

**Status:** Pre-v0.3 Robotics Engineering Thesis (Receipt-Backed)  
**Companion Guide:** [`ARCHITECTURE_AND_WINS_GUIDE.md`](ARCHITECTURE_AND_WINS_GUIDE.md) (concrete wire architecture, pre-v0.3 upgrades, runnable recipes, and full consolidated wins ledger)  
**Empirical Grounding:** Local AMD Ryzen 7 7700X benchmark receipts ([`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md), [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json)) and 6 matched NVIDIA H100 80GB training runs across 3 public datasets ([`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md)).

> **Epistemic Tagging Law:** Every quantitative figure in this document carries its provenance tag: **`measured`** (emitted directly by an instrumented script/CLI to a committed JSON receipt), **`derived`** (deterministic arithmetic from `measured` values), **`assumed`** (external estimate such as cloud SPOT hourly price, never used as a gate), or **`NOT MEASURED`**.

---

## 01 · Executive Thesis — Where Robotics Training Actually Fails

Modern embodied AI, vision-language-action (VLA) policies, and video world models rarely fail because PyTorch cannot multiply BF16 matrices on an H100. They fail in the **unverified seam** between raw robot collection, preprocessing, intermediate feature caching, multi-rate sensor alignment, derived rollouts, and checkpoint lineage.

A typical robotics lab pipeline stitches together five unrelated file conventions that never talk to one another cryptographically:

1. **Raw datasets arrive as multi-file entropy.** Episodes split across Parquet tables, dozens of multi-hundred-megabyte AV1/H.264 MP4 chunks, HDF5 trees, MCAP bags, or thousands of loose web MP4 files. Every new training job re-walks the directory, re-parses metadata, and trips over the same broken clips—**`86` unreadable/audio-only MP4s** (`"No video stream"`) in raw `Shofo/shofo-tiktok-general-small` (`measured`, [`ingest_receipt.json`](../examples/cloud_training/receipts/ingest_qa/tiktok/ingest_receipt.json)).
2. **Record-time tabular resampling silently leaks future sensor readings.** Bimanual arms, wrist cameras, force/torque transducers, and IMUs do not share one hardware clock. Flattening them into a uniform Parquet table silently snaps future joint/EEF readings onto earlier camera frames—**measured here at `54.711%` (`447,985 / 818,828`) of all arm timesteps in raw `lerobot/xvla-soft-fold` Parquet rows** (`measured`, [`receipt_conv_flow_policy.json`](../examples/cloud_training/receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)).
3. **Intermediate feature caches fail open silently.** Nearly every modern world model or VLA pipeline caches frozen visual embeddings (DINOv2, SigLIP, V-JEPA) onto scratch NVMe as `.npy` or `.pt` files to avoid re-running the vision backbone every epoch. Those files carry zero binding to the encoder weights or the source episode bytes. Flip a single byte, truncate a write, or swap a backbone revision, and PyTorch happily trains on garbage (`silent_corruption_accepted: true` in both matched H100 `.npy` tamper probes; `measured`, [`receipt_conv_ac_jepa.json`](../examples/cloud_training/receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json), [`receipt_conv_vq_lam.json`](../examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json)).
4. **Derived artifacts either explode storage or detach from reality.** Every world-model rollout, uncertainty calibration pass, latent-action extractor, or subtask/shot labeler either copies terabytes of camera video alongside a few kilobytes of predictions, or dumps detached JSON/Parquet sidecars whose linkage to the source episode is never checked again.
5. **Data-hygiene bugs poison policies quietly.** Frozen cameras, NaN joints, broken encoder rails (`0 -> 1000`), non-monotonic timestamps, and duplicate teleoperation demos slip into training batches unless checked systematically—yet naive outlier rules false-quarantine legitimate contact forces, binary grippers, and ±π Euler angle wraps.
6. **Training runs cannot be audited offline.** When a policy regresses on hardware three weeks later, terminal logs and loose JSON files cannot prove—without re-spinning GPU infrastructure—which exact dataset bytes, quarantine mask, normalization statistics, lane-isolation rules, and evaluation gates produced that checkpoint.

**W-SHARD and Cowrie exist to close this exact unverified seam without forcing labs to adopt a monolithic database or give up PyTorch.**

---

## 02 · Why Both W-SHARD and Cowrie? Two Orthogonal Planes, One 64-Hex Boundary

A common first question is: *"Why are there two projects instead of one?"*

Because **trajectory storage** and **cryptographic provenance / fail-closed caching** have completely different lifecycles, read patterns, and blast radii. Merging them into one giant format would bloat the episode container with governance machinery and force every data reader to take a heavy dependency graph.

Instead, **W-SHARD** and **Cowrie (`cowrie-ai==1.3.1`)** operate on **strictly orthogonal planes** with zero overlap, zero core runtime coupling (pre-v0.3 W-SHARD removed the legacy `cowrie.gen2` / `HAS_COWRIE` vestige completely), and **one clean cryptographic bridge**: W-SHARD's 64-hex SHA-256 `episode_identity` drops verbatim into Cowrie's 64-hex `doc_cid`.

| Architectural Question | **Plane 1: W-SHARD** (`wshard`) | **Plane 2: Cowrie** (`cowrie-ai==1.3.1`) |
|---|---|---|
| **Core responsibility** | Multimodal temporal episode storage, video random access, causal alignment, derived overlays, corpus packing, automated QA, browser inspection | Canonical provenance frames, fail-closed NVMe feature caches, taint/epistemic tracking, hash-chained run ledgers, signed approvals, offline audit bundles |
| **Primary unit** | One episode (`.wshard`, Shard v2 `role=0x05`) or packed corpus (`.wpack`, `role=0x09`) | One canonical frame (`COWR`), one 16 KB verified cache page (`CWSP`), or one 16 KB audit bundle (`CWRF`) |
| **What it seals** | Every uncompressed block payload + canonical metadata via SHA-256 leaf map → 64-hex `episode_identity` (+ per-block CRC32C) | Model weights (`model_sha`), source episode pin (`doc_cid`), config/norm/QA CIDs (`1220...`), taint bits (`0x84`), WAL chain, Ed25519 `COWRIE_CAP_V2` |
| **Runtime read hot path** | 1-RTT warm enclosing-GOP video seeks (`WVID`, `measured`), lane-selective pre-seek I/O (`lanes=["signal", "time"]`), `0.104 ms` median 50 Hz causal `ep.align()` (`measured`, [`v02_results.json`](../bench/receipts/v02_results.json)) | Zero-copy `mmap` + hardware SHA-NI Merkle verification (`0.49 ms/ep` derived from `0.0097 s / 20` eps on DROID, `1,790.0×` vs live H.264 decode; `measured`, [`receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json)) |
| **Standalone utility** | Works 100% standalone (zero Cowrie dependency) in Python, Go (zero-CGO), TypeScript, and zero-install Browser Inspector | Works 100% standalone across any AI runtime (robotics, LLM/RAG, generative media) with native Rust `cowrie verify-bundle` CLI |
| **Exact seam between them** | Emits exact 64-char lowercase SHA-256 `episode_identity` and `pack_identity` | Pins `CWSP` `expected_doc_cid = episode_identity` and commits `pack_identity` + `qa_cid` into `CWRF` EvidenceBundle |

```text
  RAW SENSORS / PUBLIC DATASETS (LeRobot Parquet+AV1, ALOHA HDF5, MCAP/ROS2, Loose Web MP4)
                                           │
                                           ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────┐
  │ PLANE 1 — W-SHARD (Multimodal Trajectory & Hygiene Plane · Zero Cowrie Dependency)   │
  │  • Single-file sealed .wshard + 64B-aligned .wpack corpus bundles (role=0x09)        │
  │  • Short-GOP uncompressed WVID video blocks -> 1-RTT warm exact enclosing-GOP seeks  │
  │  • Native per-channel int64 ns clocks -> ep.align(policy="causal_nearest") (0 leaks) │
  │  • Pre-seek lane isolation (lanes=["signal", "time"]) for unsupervised world models  │
  │  • Automated 6-check `wshard qa --profile robotics_teleop --workers N`               │
  │  • Zero-duplication parent-bound meta/overlay shards + live browser viewer/          │
  └────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                 exact 64-hex SHA-256 `episode_identity` ≡ `doc_cid` (zero glue)
                                           │
                                           ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────┐
  │ PLANE 2 — COWRIE v1.3.1 (Provenance, Fail-Closed Cache & Offline Audit Plane)        │
  │  • Canonical COWR frames: config_cid, norm_stats_cid, qa_cid, loader_isolation_cid   │
  │  • Sticky taint (0x84 AUTH_UNTRUSTED_EXT|BIT_TAINTED) vs EPI_ESTIMATED synthetic     │
  │  • Fail-closed 16 KB SHA-NI CWSP StatePages pinned to (model_sha64, doc_cid64)       │
  │  • Hash-chained .cwwal ledger + Ed25519 COWRIE_CAP_V2 release approvals              │
  │  • 16 KB RFC 6962 Merkle CWRF EvidenceBundle verified 100% offline (`cowrie` CLI)    │
  └──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 03 · Five Concrete Robotics Failures — Proved on Real Data & H100 Runs

Every claim below comes directly from committed receipts generated across real public datasets (`lerobot/droid_1.0.1` 3,000 episodes, `lerobot/xvla-soft-fold` 500 bimanual episodes, `Shofo/shofo-tiktok-general-small` 2,337 web clips, and 206 real PushT episodes) rather than hypothetical toy arguments.

### 3.1 Silent Future-Timestamp Leakage in Multi-Rate Hardware (`54.711% → 0%`)

Real robots are asynchronous distributed systems: cameras expose at 20–30 Hz, arm controllers report joint states at 100–250 Hz, and IMUs run at 200–1,000 Hz. When datasets are flattened into a single uniform Parquet table at ingest time, the recorder typically joins each camera frame to the *nearest* proprioception row—including rows recorded **after** the camera shutter.

On `lerobot/xvla-soft-fold` (real bimanual cloth folding with four embedded hardware clocks: `eef_left_time`, `eef_right_time`, `qpos_left_time`, `qpos_right_time`), **`500 / 500` episodes** exhibited real inter-arm hardware clock skew up to **`6.540 ms`** (`measured`, [`xvla_ingest_receipt.json`](../examples/cloud_training/receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json)). Auditing the raw LeRobot v3 Parquet tables directly revealed:

- **Raw Parquet rows:** **`447,985 / 818,828` (`54.711%`)** of arm timesteps had `hw_time > frame_ts` — leaking future robot kinematics onto earlier camera frames (`measured`, [`receipt_conv_flow_policy.json`](../examples/cloud_training/receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)).
- **W-SHARD native clocks + `ep.align(policy="causal_nearest")`:** Stores every sensor's raw `int64` nanosecond timestamps in `time/<lane>/<ch>` without lossy record-time resampling, and aligns strictly causally at load time (`t_sample <= t_query`) with explicit boolean validity masks. Independent auditing confirmed **`0` future leaks across `221,787` evaluated timesteps (`108` channels, `max_causal_lag = 117.245 ms`)** (`measured`, [`receipt_flow_policy.json`](../examples/cloud_training/receipts/02_flow_policy/receipt_flow_policy.json)); separately on Ryzen, Suite B2 verified **`0` future leaks across `10,000` adversarial multi-rate queries** (`causal_zero_future_leakage_10k`) and **`0.104 ms` median** wall latency to align a 10 s, 500-step 4-channel episode to 50 Hz (`align_50hz_wall_latency_ms`; `measured`, [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json)).

**Why it matters to labs:** Training an action-chunking policy on future-leaked kinematics inflates offline validation metrics while causing real-world latency oscillation on hardware—and because Parquet discarded the original per-arm timestamps, you can never reconstruct causal alignment without re-collecting the data.

### 3.2 Fail-Closed Feature Caching vs. Silent `.npy` Bit-Rot (`3/3` Blocked for `+0.29 ms/ep`)

Frozen visual backbones (DINOv2, SigLIP, V-JEPA) dominate GPU wall-clock time during world-model iteration. Caching extracted patch/CLS features onto scratch NVMe delivers massive speedups—on DROID (`lerobot/droid_1.0.1`), reusing cached features accelerated AC-JEPA Stage 1 **`31.47×`** (`728.65 s` cold in [`01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json) → `23.16 s` warm in [`01_ac_jepa/receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json); `measured` / `derived`).

The catch is what happens when scratch NVMe corrupts a byte, a job restarts with a different backbone checkpoint, or an episode ID mapping shifts:

- **Conventional `.npy` cache:** Reading 20 DROID episodes took **`0.0039 s`** (`3,810.3×` vs its `14.887 s` raw AV1 live-decode baseline; `measured`). Flipping 1 byte at offset `128,320` in `droid_ep_000000.npy` was **silently accepted** (`silent_corruption_accepted: true`, numerical drift `9.73e-5` on DROID and `1.01e-5` on TikTok; `measured`, [`receipt_conv_ac_jepa.json`](../examples/cloud_training/receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json), [`receipt_conv_vq_lam.json`](../examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json)).
- **Cowrie 16 KB `CWSP` StatePages pinned to W-SHARD `episode_identity`:** Reading the same 20 episodes took **`0.0097 s`** (`1,790.0×` vs its `17.366 s` H.264 `.wpack` live-decode baseline; `measured`)—a direct cache-read ratio of `2.49×` (`+0.29 ms/episode` or `5.8 ms` across 20 episodes; `derived`). Every single tamper and drift probe was **rejected `3/3` fail-closed**: 1-byte payload flip → `ERR_STATEPAGE_HASH_MISMATCH`, wrong `episode_identity` → `ERR_INVALID_CONTRACT`, wrong DINOv2 `model_sha` → `ERR_MODEL_MISMATCH` (`measured`, [`receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json)).

**Why it matters to labs:** Paying `0.29 ms/episode` (`< 0.01%` of an H100 training step) completely eliminates silent cache poisoning, stale backbone reuse, and episode-ID misalignment across multi-week hyperparameter sweeps.

### 3.3 Automated Corpus Quarantine & Calibrated Teleop Hygiene

Wild datasets and robot fleet logs are noisy. In our H100 campaign (`44.26 GB` exact matched raw bytes [`44,260,363,195 B`] / `55.95 GB` full dirs → `19.33 GB` across 3 single-file `.wpack` bundles; `measured` / `derived`, [`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md)):

- Ingesting `Shofo/shofo-tiktok-general-small` immediately caught and skipped **`86` corrupt/audio-only MP4 files** (`"No video stream"`) that the matched conventional loader had to rediscover on every `26.77 s` directory scan (`measured`, [`tiktok/ingest_receipt.json`](../examples/cloud_training/receipts/ingest_qa/tiktok/ingest_receipt.json), [`receipt_conv_vq_lam.json`](../examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json)).
- Running `wshard qa` (`34.3 s` on 2,251 TikTok clips) isolated **`94` bad clips** (`92` frozen slideshows + `2` VFR corrupt clips) into a deterministic `quarantine.json`. Removing just those 94 QA-quarantined clips (**Arm B vs Arm A**, matched steps/architecture/seed) improved held-out VQ-LAM forward-dynamics MSE by **`-0.000815`** (`0.35653` vs `0.35734`, `90% CI [-0.00127, -0.00037]`, zero excluded; `measured`, [`receipt_vq_lam.json`](../examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json)).
- **The honest v0.2 lesson that drove pre-v0.3 QA profiles:** On high-DOF real teleoperation (`lerobot/xvla-soft-fold`), even after relaxing `QAConfig` to `spike_sigma=40.0, fail_spike_sigma=100.0` (while keeping `max_gaps=0`), v0.2 QA still quarantined **`405 / 500` episodes** due to legitimate contact-force impulses, binary gripper toggles, ±π Euler angle wraps, and single-tick 20 Hz camera jitter (`measured`, [`xvla_soft_fold/ingest_receipt.json`](../examples/cloud_training/receipts/ingest_qa/xvla_soft_fold/ingest_receipt.json)). Pre-v0.3 adds calibrated named profiles (`strict`, `robotics_teleop`, `web_video`), hemisphere-aligned unit quaternion diffs, L2-cache pairwise `uint8` frozen-frame scanning (**`480×` lower analytical temporary buffer footprint**, `144.5 MB → 0.301 MB/ep` `derived`), and GIL-free parallel `--workers N` — cutting false quarantines on our `synthetic_contact_teleop_stress` corpus from **`24/24 (100%)` → `0/24 (0%)`** while preserving **`8/8 (100%)` real-fault recall** at **`105.1 episodes/sec`** (`32 eps / 0.3046 s`; `measured` / `derived`, [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json)).

### 3.4 Zero-Duplication Derived Overlays + Live Browser Verification (`32×–127×` Dedup)

World models, flow-matching policies, and VQ latent-action models produce rich per-timestep predictions (`omen/*`), uncertainty intervals (`uncert/*`), curvature-sign residuals (`residual/*`), and semantic segments (`event/*`). Labs typically either clone full episodes (wasting terabytes of video) or scatter unverified sidecar JSON/Parquet files.

W-SHARD `meta/overlay` stores **only** the newly computed lanes in a sealed `.wshard` whose `parent_identity` commits cryptographically to the base episode's 64-hex SHA-256 hash:

| H100 Pipeline | W-SHARD Verified Overlays (`measured`) | vs. Column-Matched Omen-Only Parquet (`derived`) | vs. Full Sidecars / Full Copy w/ Video (`derived`) | Cryptographic Parent Verification |
|---|---|---|---|---|
| **Ex 1: AC-JEPA (10 DROID eps)** | **`353.6 KB`** (`32.23×` dedup vs W-SHARD copy) | `1.39×` smaller (`491.3 KB`) | `2.57×` vs state+act pq (`907.5 KB`) · **`29.3×`** vs video copy (`10.35 MB`) | `100%` fail-closed (`verify_links=True`) |
| **Ex 2: Flow-ACT (10 XVLA eps)** | **`2.14 MB`** (`127.14×` dedup vs W-SHARD copy) | `1.49×` smaller (`3.19 MB`) | `3.26×` vs full pq (`6.97 MB`) · **`115.0×`** vs video copy (`246.24 MB`) | `100%` fail-closed (`verify_links=True`) |
| **Ex 3: VQ-LAM (15 TT+DROID eps)** | **`70.2 KB`** (`80.87×` dedup vs W-SHARD copy) | — | **`2.28×`** vs loose JSON+pq (`160.4 KB`, 60 files) · **`379×`** vs MP4 copy (`26.62 MB`) | `100%` fail-closed (`verify_links=True`) |

And in pre-v0.3, engineers can drop a base `.wshard` and one or more `.overlay.wshard` files **directly into the zero-install Browser Inspector (`viewer/index.html`)** to see `LINK VERIFIED` / `PARENT MISMATCH` / `OVERLAY TAMPERED` / `CONFLICT` badges live, scrub decoded H.264/AV1 video, and overlay 14D predicted action chunks (`omen/action/*`), uncertainty bands, residuals, and subtask/shot swimlanes without writing a single line of Python.

### 3.5 Physical Action-Lane Isolation & Trust Boundaries for Internet-Scale Pretraining

Pretraining world models on unlabeled internet video mixed with robot video (DataComp-VLM / latent-action pretraining) creates two subtle governance hazards: (1) accidentally leaking ground-truth robot actions into an unsupervised latent-action model, and (2) conflating scraped web clips or model-inferred pseudo-actions with verified real-robot telemetry.

- **W-SHARD enforces physical lane isolation before seeking:** Opening episodes with `lanes=["signal", "time"]` refuses to read `action/*`, `reward`, `done`, or `event/*` blocks at the container index layer (`0` violations, committed into `loader_isolation_cid`).
- **Cowrie enforces sticky taint & epistemic separation:** Scraped TikTok inputs carry Cowrie's sticky taint bit (`0x84 = AUTH_UNTRUSTED_EXT | BIT_TAINTED`), while inferred `action/latent` and `event/shots` overlays are stamped strictly as `AUTH_MODEL_SYNTH | EPI_ESTIMATED`.
- **Empirical DataComp-VLM payoff on H100 (`10/10` gates PASS):** Mixing 70% QA-curated TikTok + 30% video-only DROID (**Arm C**, zero robot actions read during training) produced **`+0.0308` per-episode $R^2$** (`+0.03422` vs `+0.00346`, `90% CI [+0.0192, +0.0429]`, zero excluded) on a zero-shot linear probe predicting real 8D Franka actions—beating Arm B, Arm A, Random Codebook (`+0.0595`), and Visual-Only (`+0.3561`) with every 90% CI excluding zero (`measured`, [`receipt_vq_lam.json`](../examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json)).
- **100% offline auditability:** All three H100 runs emitted **`16.6 KB` RFC 6962 Merkle `CWRF` EvidenceBundles** (`jepa_evidence.cwrf` `16,650 B`, `flow_policy_evidence.cwrf` `16,650 B`, `lam_evidence.cwrf` `16,606 B`) verified offline (`ok: true`, `0` GPU, `0` Python, `0` network, tamper rejected) via the native Rust `cowrie verify-bundle` CLI (`measured`, [`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md)).

---

## 04 · Honest Boundaries — When You Do NOT Need W-SHARD or Cowrie

Credibility in infrastructure comes from stating clearly where your tool does **not** win. Every limitation below was measured directly in our own benchmarks and H100 matched A/B runs:

1. **Local-NVMe small-episode GPU throughput is not storage-bound.** On `96×96` PushT episodes stored on local NVMe, external lab profiling (`wsrl-lab/PHASE2.md`, cited in [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md)) found PyTorch dataloading accounts for **~0.7% of GPU step time** (`0.001 s` data vs `0.139 s` model step). Neither W-SHARD nor Cowrie will magically speed up a small local GPU training loop that is already compute-bound.
2. **Local-NVMe random seeks on pre-existing `GOP=2` AV1 files beat long-GOP transcodes.** In H100 Example 2 (`lerobot/xvla-soft-fold`), conventional raw AV1 MP4s trained `flow-3cam` **`1.99×` faster** (`292.76 s` vs `581.51 s`; `measured`, [`receipt_conv_flow_policy.json`](../examples/cloud_training/receipts/conv_02_flow_policy/receipt_conv_flow_policy.json)) because upstream files were already encoded at `GOP=2` (`1.6` frames/seek) with persistent open handles, whereas our v0.2 W-SHARD ingest used `gop=10` (`~5×` more frames/seek) with uncached per-call index reads and fresh decoders. Pre-v0.3 eliminates the per-call metadata and decoder overhead (`3.0 → 1.0` Range-GETs/seek, `1.0000×` ideal GOP bytes, persistent PID/epoch-safe decoder pool, Go `7.38×` speedup; `measured`, [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json); end-to-end H100 `flow-3cam` rerun `NOT MEASURED`), while `gop_size` remains an explicit speed-vs-storage knob (`gop=2..4` for pure random-frame training, `gop=15..30` for balanced compression).
3. **Unverified `.npy` is `0.29 ms/episode` faster than SHA-NI `CWSP` on local NVMe.** If you are running a 10-minute throwaway notebook on one workstation and do not care about silent cache drift or reproducible provenance, raw `.npy` writes cold caches **`15%–28%` faster** (`derived` from `measured` `619.07 s` vs `728.65 s` on DROID in [`receipt_conv_ac_jepa.json`](../examples/cloud_training/receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json) & [`01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json); `373.42 s` vs `520.27 s` on TikTok in [`receipt_conv_vq_lam.json`](../examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json) & [`receipt_vq_lam.json`](../examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json)) and reads **`0.29 ms/ep` faster** (`derived` from `measured` `0.0039 s` vs `0.0097 s` across 20 episodes).
4. **Lossy `crf=23` transcoding trades slight pixel fidelity for big disk savings.** Transcoding wild HD TikTok clips to `224×224 @ 10 FPS`, `crf=23` shrank storage **`18.88×`** (`13.31 GB → 705.0 MB`; `derived`), but cost **`+0.0106`** in-domain FDM MSE (`0.35734` vs `0.34675` on raw MP4 decode; `measured`, [`receipt_vq_lam.json`](../examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json) vs [`receipt_conv_vq_lam.json`](../examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json)). When pixel fidelity matters more than footprint, use `crf=18` (PSNR `42.79 dB`, SSIM `0.9939` on 42 PushT eps; `measured`, [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json)) or lossless/zero-reencode passthrough (`aloha.py` MJPEG passthrough).
5. **Ephemeral per-run Ed25519 keys prove post-seal tamper-evidence, not hardware/KMS attestation.** `CowrieRunLedger` in our cloud examples generates an ephemeral per-run Ed25519 root key (`os.urandom(32)`). Offline `cowrie verify-bundle` cryptographically proves zero post-seal tampering against that pinned public key; production compliance deployments requiring organizational identity must sign with a persistent KMS/HSM key and pin a clean `git_sha`.
6. **Keep existing ecosystem formats where they excel.** Use **LeRobot** for Hugging Face Hub dataset publishing, **MCAP** for live ROS 2 pub/sub bag capture, and **HDF5** for general archival labs. W-SHARD ships tested bridges (`wshard.lerobot`, `wshard.mcap_bridge`, `wshard.aloha`, `wshard.dreamer`) so you do not have to abandon upstream ecosystems.

---

## 05 · Practical Adoption Ladder for Robotics Teams

You do not need to adopt every component on day one. Adopt incrementally by pain point:

| Lab Stage | Pain Point Today | Start Here (Minimum Effective Footprint) | Measurable Payoff |
|---|---|---|---|
| **Rung 1: Solo Researcher / Academic Lab** | Broken HDF5/MP4 folders, manual notebook scripts to check frozen cameras or bad episodes | `wshard convert` / `aloha.py` + **`wshard qa --profile robotics_teleop --workers 4`** + **`viewer/index.html`** | Automated 6-check hygiene at `~105 eps/s` (`derived`, `v03_upgrades.json`), zero-install browser video+plot inspection, sealed episodes |
| **Rung 2: Multi-Camera Teleop & Policy Team** | Asynchronous dual-arm clocks, terabyte derived rollout copies, slow 100k-file S3/NFS scans | **`.wpack`** bundles + native `time/<lane>/<ch>` + **`ep.align(policy="causal_nearest")`** + **`meta/overlay`** | `0` future-timestamp leaks (`54.7% → 0%`, `measured`), `17.93×` faster 1k-ep enumeration (`measured`, `v02_results.json`), `1`-RTT warm GOP seeks (`measured`, `v03_upgrades.json`), `32×–127×` overlay dedup (`measured`) |
| **Rung 3: Frontier VLA / World-Model Lab** | Multi-week backbone feature caches on scratch NVMe, mixed web+robot pretraining, audit/safety gates | Add **Cowrie v1.3.1** (`CWSP` StatePages pinned to `episode_identity` + `lanes=["signal","time"]` + `0x84` taint + **`CWRF`** bundles) | `1,790×` verified cache reads (`3/3` tamper rejected for `+0.29 ms/ep`, `measured`/`derived`), `31.47×` faster reruns (`derived`), 16.6 KB offline-verifiable audit receipts (`measured`) |

---

## SUMMARY

- **The Core "Why":** Embodied AI training fails in the unverified data seam—multi-file entropy (`86` corrupt TikTok MP4s), silent future-timestamp leakage (**`54.711%` (`447,985 / 818,828`)** in raw `xvla-soft-fold` Parquet → **`0`** in W-SHARD), silent `.npy` cache bit-rot (**`3/3` blocked** by Cowrie `CWSP` for **`+0.29 ms/ep`** `derived`), derived-output duplication (**`32.2×–127.1×` dedup** via parent-verified `meta/overlay`), and non-auditable runs (**`16.6 KB` offline-verified `CWRF` bundles**).
- **Why Two Strictly Orthogonal Tools:** **W-SHARD** owns sealed multimodal temporal trajectories, O(1) GOP video seeks, causal alignment, derived overlays, `.wpack` Range-GET bundles, `wshard qa`, and live browser inspection with **zero runtime dependency on Cowrie**. **Cowrie v1.3.1** owns canonical provenance frames (`COWR`), SHA-NI verified feature caches (`CWSP`), sticky taint (`0x84`) / epistemic tags (`EPI_ESTIMATED`), hash-chained WALs, and offline `CWRF` EvidenceBundles. They meet at one exact seam: W-SHARD's 64-hex SHA-256 `episode_identity` ≡ Cowrie's 64-hex `doc_cid`.
- **Honest Non-Claims Preserved:** Local-NVMe small-episode GPU training is not I/O-bound (`~0.7%` dataloading on PushT); upstream `GOP=2` AV1 beat `gop=10` v0.2 W-SHARD `1.99×` on local NVMe (pre-v0.3 eliminates the per-call metadata/decoder tax via 1-RTT LRU + decoder pool, while end-to-end H100 `flow-3cam` rerun is `NOT MEASURED` and `gop_size` stays an explicit knob); `.npy` is `0.29 ms/ep` faster when tamper safety is omitted; `crf=23` transcoding incurs `+0.0106` FDM MSE generation loss vs raw decode (use `crf=18` when fidelity outweighs storage).
- **Next Read:** See [`ARCHITECTURE_AND_WINS_GUIDE.md`](ARCHITECTURE_AND_WINS_GUIDE.md) for the concrete wire architecture, pre-v0.3 upgrades, CI-tested recipes, and complete consolidated benchmark & Drop-with-Numbers ledgers.
