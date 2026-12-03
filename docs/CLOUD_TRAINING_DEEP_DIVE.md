# W-SHARD v0.2 & Friends on Cloud H100 — Three Real-World Multimodal Training Runs & Matched Conventional-Format A/B Comparisons

**Date:** 2026-12-03  
**Instrument:** `cowrie-h100` — GCP `a3-highgpu-1g` (`us-central1-a`, SPOT), **1× NVIDIA H100 80GB HBM3** (`sm_90`, `79.18 GiB` reported, driver `580.178.04`, CUDA `13.0`), 26 vCPUs, 300 GB persistent `pd-ssd` + 2× 375 GB local NVMe RAID0 (`/mnt/nvme`), Ubuntu 22.04 DLVM (`Linux 6.8.0-1074-gcp`, `glibc 2.35`, Python `3.10.12`, PyTorch `2.13.0+cu130`).  
**Software Stack:** `wshard==0.2.0` + `cowrie-ai==1.3.1` (`cowrie.has_shani() == True`, `measured`), plus `Rust 1.100.1` sdist build, `av 17.1.0`, `pyarrow 25.0.1`, `timm 1.0.31` (`lane-reported`).  
**Frozen Preregistration:** [`examples/cloud_training/PREREGISTERED_TRAINING.md`](../examples/cloud_training/PREREGISTERED_TRAINING.md) (pre-boot frozen `prereg_sha256: ffb24d81e8dd89817ebc8a218136f1d03e6ecaa141b9add154eac372e1886649` embedded in all 7 JSON receipts; post-boot Amendment 2026-12-03 SHA-256: `67d98187a9cbf1e34d84bebae60df4222da8049c39ce0214e6b6c56bed32bd77`, zero frozen gate thresholds modified).  
**Session Cost & Teardown Receipt:** [`examples/cloud_training/receipts/h100_session_teardown.json`](../examples/cloud_training/receipts/h100_session_teardown.json) (`Boot 2: 2026-12-02T23:57:27Z → 2026-12-03T03:01:07Z`, `183.67 min` measured + `Boot 1` SPOT-preempted `~1.88 min` `lane-reported` = `~3.0925 hr`; derived spend **`$9.06 USD`** at `assumed` `$2.93/hr` SPOT rate; `billed_usd: unknown`; verified final VM status: **`TERMINATED`**).  
**Step-by-Step Companion Guides:**
- [Example 1 Guide: Action-Conditioned Visual JEPA (`01_ac_jepa`)](../examples/cloud_training/01_ac_jepa/GUIDE.md)
- [Example 2 Guide: Conditional Flow-Matching Action-Chunking Policy (`02_flow_policy`)](../examples/cloud_training/02_flow_policy/GUIDE.md)
- [Example 3 Guide: VQ Latent Action World Model + DataComp-VLM 3-Arm (`03_vq_lam`)](../examples/cloud_training/03_vq_lam/GUIDE.md)

> **Epistemic Labeling Law:** Every quantitative claim below carries its provenance status: **`measured`** (emitted directly by an instrumented script/CLI to a committed receipt), **`derived`** (deterministic arithmetic from `measured` rows), **`assumed`** (external catalog estimate such as GCP SPOT rate, never used as a gate), **`lane-reported`** (operator log observation without a standalone JSON artifact), or **`unknown` / `NOT MEASURED`**.

---

## 00 · Thesis & Honest Positioning

Modern embodied AI and video world-model training rarely fails because PyTorch cannot multiply BF16 matrices on an H100. It fails in the **unverified seam** between storage, preprocessing, caching, evaluation, and lineage:

1. **Multi-file corpus entropy:** Real datasets arrive as sprawling Parquet shards, dozens of multi-hundred-megabyte AV1 chunks, or thousands of loose web MP4 files where 3–4% of clips have no video stream (`"No video stream"`), frozen slideshow frames, or corrupt VFR timestamps.
2. **Silent future leakage in tabular robotics logs:** Resampling multi-rate arm sensors into flat Parquet tables silently aligns future hardware readings onto earlier camera frames—**measured here at `54.711%` (`447,985 / 818,828`) of all arm timesteps in raw `lerobot/xvla-soft-fold`**.
3. **Unverified intermediate caches:** Every frozen-backbone pipeline (DINOv2, SigLIP, V-JEPA) dumps gigabytes of `.npy` / `.pt` tensors onto scratch NVMe with zero binding to encoder weights or source episode bytes. Flip a byte or swap a backbone and training happily consumes silent numerical drift (`silent_corruption_accepted: true`).
4. **Derived artifact bloat & detached eval outputs:** World-model rollouts, uncertainty estimates, latent actions, and shot/subtask annotations either duplicate terabytes of camera video or scatter detached JSON/Parquet sidecars whose parent linkage is never checked.
5. **Non-auditable training receipts:** Terminal logs and ad-hoc JSON dumps cannot prove offline—without GPU infrastructure or cloud access—which dataset bytes, quarantine mask, hyperparameters, and gate verdicts produced a checkpoint.

### Why Both W-SHARD v0.2 and Cowrie v1.3.1?

They operate on **strictly orthogonal planes** and connect through a single 64-hex SHA-256 identity boundary—zero overlap, zero cosmetic duplication:

- **W-SHARD v0.2** (`wshard`) owns **multimodal temporal episodes**: single-file sealed `.wshard` episodes (`meta/identity`), 64B-aligned `.wpack` corpus bundles (`pack_identity`), keyframe-indexed `WVID` short-GOP video blocks, native per-channel nanosecond timelines (`time/<lane>/<ch>`) with zero-leakage causal `ep.align()`, automated 6-check `wshard qa` hygiene, strict pre-seek lane isolation (`lanes=["signal", "time"]`), zero-duplication parent-bound derived overlays (`meta/overlay`), and the zero-install Browser Inspector (`viewer/`).
- **Cowrie v1.3.1** (`cowrie-ai==1.3.1`) owns **canonical provenance, fail-closed feature caches, and offline-auditable receipts**: bijective `COWR` frames (`config_cid`, `norm_stats_cid`, `qa_cid`, `loader_isolation_cid`), sticky transitive taint (`0x84 = AUTH_UNTRUSTED_EXT | BIT_TAINTED`) vs synthetic epistemic tags (`AUTH_MODEL_SYNTH | EPI_ESTIMATED`), 16 KB zero-copy SHA-NI verified `CWSP` StatePages pinned directly to W-SHARD's 64-hex `episode_identity` + backbone `model_sha`, hash-chained `.cwwal` run logs, signed `COWRIE_CAP_V2` release approvals, and 16 KB RFC 6962 Merkle `CWRF` EvidenceBundles verified 100% offline by the native Rust `cowrie verify-bundle` CLI.

### Explicit Non-Claims (Read First)

To keep this evaluation honest, we retrained **all three models identically** on the exact same H100 (`cowrie-h100`) using conventional formats (native LeRobot v3.0 Parquet + AV1 MP4 + `.npy` caches; loose TikTok MP4 directories + `metadata.parquet` + `.npy` + Parquet/JSON sidecars). Here is where **conventional formats beat W-SHARD+Cowrie** in our measurements—reported up front, never buried:

1. **Local NVMe live video seek on ultra-short-GOP AV1 (`Example 2`):** Conventional raw `lerobot/xvla-soft-fold` AV1 MP4s trained `flow-3cam` in **`292.76 s`** vs W-SHARD's **`581.51 s`** (**`1.99×` faster** on local NVMe) because the upstream AV1 files were already encoded at `GOP=2` (`1.6` frames decoded/seek) and read via persistent open PyAV file handles (`max_open_handles=64`), whereas our W-SHARD ingest used `gop=10` (`~5×` more frames/seek) with per-call decoder open. This directly pinpoints W-SHARD's next runtime optimization (v0.3 persistent `WVID` decoder cache + `gop=2..4` preset).
2. **Unverified `.npy` read latency & cold Stage 1 write speed (`Examples 1 & 3`):** On local NVMe, unverified `.npy` reads across 20 DROID episodes took **`0.0039 s`** (`3,810×` vs live decode) versus Cowrie `CWSP`'s **`0.0097 s`** (`1,790×`)—a **`0.29 ms/episode`** (`5.8 ms` total) cryptographic verification cost—and cold Stage 1 extraction directly from raw MP4s into `.npy` ran **`15%–28%` faster** than decoding `.wpack` + writing SHA-NI-verified 16 KB `CWSP` pages (`619.1 s` vs `728.7 s` on DROID; `373.4 s` vs `520.3 s` on TikTok). The tradeoff is binary: `.npy` accepted 1-byte bit-rot silently (`silent_corruption_accepted: true`), while `CWSP` failed closed `3/3`.
3. **H.264 `crf=23` lossy re-encoding generation loss on wild web video (`Example 3`):** Transcoding TikTok clips once into `224×224 @ 10 FPS`, `max_frames=150` (`<= 15 s`), audio-stripped H.264 `crf=23` `yuv420p` shrank disk usage **`18.88×`** (`13.31 GB` MP4+Parquet → `705.0 MB` `.wpack`; `18.90×` vs `13.33 GB` dir). Because the matched conventional baseline (`conv_03_vq_lam`) ALSO crops/resizes raw MP4s to `224×224 @ 10 FPS, max_frames=150` in RAM before DINOv2, the measured **`+0.0106`** in-domain TikTok FDM MSE delta (`0.3573` W-SHARD Arm A vs `0.3467` conventional Arm A) and `-0.0160` Shot F1 delta (`0.6450` on `N=220` vs `0.6610` on `N=219`, unpaired `N`) come strictly from **H.264 `crf=23` re-encoding generation loss**—not spatial downscaling. On the matched Arm A comparison (0% DROID), conventional raw decode beat W-SHARD Arm A on TikTok FDM, Shot F1, and DROID linear probe (`-0.00535` vs `-0.00715`).
4. **Ephemeral per-run Ed25519 keys & no physical robot closed-loop rollouts:** `CowrieRunLedger` generates a fresh per-run Ed25519 root key (`os.urandom(32)`) in RAM and writes `root_pubkey.hex`; offline `cowrie verify-bundle` proves **post-seal tamper-evidence against that pinned public key**, not hardware/KMS host or git-tree attestation (cloud receipts also logged `git_sha: "unknown"`). All learning metrics are offline held-out episode evaluations (`closed-loop physical success rate: NOT MEASURED`).

---

## 01 · Architecture: W-SHARD v0.2 + Cowrie v1.3.1 Cryptographic Dataflow

```text
  RAW PUBLIC CORPORA (55.95 GB across 3 modern datasets, pinned HF SHAs)
  +-------------------------------------------------------------------------------+
  |  lerobot/droid_1.0.1        |  lerobot/xvla-soft-fold   | Shofo/shofo-tiktok  |
  |  13.98 GB (3,000 eps)       |  28.64 GB (500 eps, 3cam) | 13.33 GB (2,337 MP4)|
  +-------------+---------------+-------------+-------------+----------+----------+
                |                             |                        |
                v   Ingest: H.264 WVID + native time/* + pack_wshards  v
  =================================================================================
  PLANE 1: W-SHARD v0.2 SEALED CORPUS (.wpack, 64B-aligned, role=0x09)
  +-------------------------------------------------------------------------------+
  |  droid.wpack (2.66 GB, 3.42x 2-cam)     pack_identity = dc3b4258a10d... (64-hex)|
  |  xvla_soft_fold.wpack (15.97 GB, 1.37x) pack_identity = 77138f080ad7... (64-hex)|
  |  tiktok.wpack (705.0 MB, 18.88x xfer*)  pack_identity = 9be8eae87d5d... (64-hex)|
  |                                                                               |
  |  Pre-Training Gate: `wshard qa <corpus.wpack>` (6 checks -> qa.md + quarantine|
  |  Runtime Guarantees:                                                          |
  |    * Per-worker fork-safe WPackReader + seek-only read_video_frames() (WVID)  |
  |    * ep.align(policy="causal_nearest") -> 0 future leaks on multi-rate clocks |
  |    * lanes=["signal","time"] -> physical action-lane exclusion for VQ-LAM     |
  +---------------------------------------+---------------------------------------+
                                          |
                 64-hex episode_identity  |  (ZERO conversion into Cowrie doc_cid!)
                                          v
  =================================================================================
  PLANE 2: COWRIE v1.3.1 PROVENANCE, STATEPAGES & OFFLINE AUDIT (cowrie-ai==1.3.1)
  +-------------------------------------------------------------------------------+
  |  1. Canonical COWR Frames (bijective key-sorted, 34B multihash 1220...):      |
  |     * config_cid, norm_stats_cid, qa_cid, loader_isolation_cid                |
  |     * Trust Membrane: 0x84 (AUTH_UNTRUSTED_EXT|BIT_TAINTED) on web TikTok     |
  |     * Epistemic Tag:  AUTH_MODEL_SYNTH | EPI_ESTIMATED on inferred latents    |
  |  2. Fail-Closed 16 KB CWSP StatePages (local NVMe /mnt/nvme/cwsp/):           |
  |     * Pinned to (expected_model_sha=dinov2_sha64, expected_doc_cid=ep_id_64)  |
  |     * Zero-copy mmap + SHA-NI Merkle check (rejects payload/model/id drift!)  |
  |  3. Append-Only .cwwal Audit Chain + Signed COWRIE_CAP_V2 Gate Approvals      |
  +---------------------------------------+---------------------------------------+
                                          |
               +--------------------------+--------------------------+
               v                                                     v
  +------------------------------------+      +-----------------------------------+
  | DERIVED OVERLAYS (.overlay.wshard) |      | SEALED 16 KB CWRF EVIDENCE BUNDLE |
  | * omen/*, uncert/*, residual/*,    |      | * jepa_evidence.cwrf   (16,650 B) |
  |   action/latent, event/shots       |      | * flow_policy_ev..cwrf (16,650 B) |
  | * 0 duplicated video (32x-127x!)   |      | * lam_evidence.cwrf    (16,606 B) |
  | * Bound to parent_identity         |      | * Verified 100% OFFLINE via Rust  |
  |   (verify_links=True fail-closed)  |      |   `cowrie verify-bundle` CLI      |
  | * Merge offline -> viewer/index    |      |   (0 GPU / 0 Python / 0 network;  |
  |   (single-file browser inspector)  |      |    post-seal check vs pinned key) |
  +------------------------------------+      +-----------------------------------+
```

### Key Integration Boundary Caught in Source

- **`wshard/py/wshard/residual.py` vs `cowrie-ai==1.3.1`:** `residual.py` still checks `from cowrie.gen2 import Value, BitmaskData` (from the retired `cowrie-legacy` codec). With `cowrie-ai==1.3.1` installed, `HAS_COWRIE` cleanly evaluates to `False` with zero errors and falls back to vectorized NumPy `pack_residual_bits` / `unpack_residual_bits` (bit-identical LSB-first wire format). Rather than touching core `wshard/residual.py`, all Cowrie v1.3.1 integration lives cleanly in [`examples/cloud_training/common/wshard_cowrie_bridge.py`](../examples/cloud_training/common/wshard_cowrie_bridge.py).
- **64-Hex Pin Synergy:** Cowrie `save_statepage` / `MappedStatePageView` reject 68-hex `COWR` multihashes (`ERR_INVALID_CONTRACT`, `rc=27`) and require exact 64-char lowercase SHA-256 hex for `model_sha` and `doc_cid`. W-SHARD's `episode_identity` and `pack_identity` are natively 64-hex SHA-256 strings, dropping straight into `doc_cid` with zero glue code.

---

## 02 · Experimental Program, Datasets & Instrument Ledger

### 2.1 Corpora Ingested, Packed & QA-Gated (`44.27 GB` Matched Raw Dataset Files / `55.95 GB` Full Download Dirs → `19.33 GB` Sealed `.wpack`)

Every dataset is public, ungated, and pinned to an exact Hugging Face commit SHA (measured receipts in [`examples/cloud_training/receipts/ingest_qa/`](../examples/cloud_training/receipts/ingest_qa/)). To prevent apples-to-oranges size inflation, the table leads with **matched dataset files** (excluding unused cameras and HuggingFace `.cache/` staging directories) alongside full download directory bytes, and separates pure ingest+pack time from `wshard qa` time:

| Corpus & HF Commit SHA | License | Episodes / Frames | Matched Raw Files / Full Dir (`measured`) | Sealed `.wpack` (`measured`) | Size Ratio (`derived`) | Ingest + Pack + QA Time (`measured`; Pure Ingest `derived`) | `wshard qa` (`PASS / WARN / FAIL`, Time) | Real Data Faults Caught by Ingest + `wshard qa` |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`lerobot/droid_1.0.1`**<br>`71da9dcba338...` (`ep[0:3000]`) | `apache-2.0` | `3,000` eps<br>`880,351` fr | **`9.09 GB`** 2-cam (`3` pq + `16` MP4 + meta)<br>`13.98 GB` full dir (3 cams + HF `.cache/`) | **`2.66 GB`**<br>(`dc3b4258...`) | **`3.42×`** 2-cam<br>(`5.26×` full dir) | `628.9 s` total<br>(`452.2 s` ingest+pack) | `2,168 / 153 / 679`<br>(`176.8 s`) | `1` real frozen cam (`droid_ep_000154`), `679` `>100σ` teleop/extrinsics spikes (`3,000/3,000` integrity/nan/ts/dup clean) |
| **`lerobot/xvla-soft-fold`**<br>`d4d219929b2d...` (`ep[0:500]`) | `apache-2.0` | `500` eps<br>`1,142,547` fr | **`21.87 GB`** all 500 eps (`5` pq + `42` MP4 + meta)<br>`28.64 GB` full dir (`+6.78 GB` HF `.cache/`) | **`15.97 GB`**<br>(`77138f08...`) | **`1.37×`** 500-ep files<br>(`1.79×` full dir) | `2,569.9 s` total<br>(`2,347.2 s` ingest+pack, `gop=10` 3×480p) | `0 / 95 / 405`<br>(`222.6 s`) | `500/500` real per-arm HW clocks (`max_skew=6.540 ms`, `0` fallbacks); `368` force/gripper spikes + `129` HW frame-drop gaps (`500/500` integrity/nan/frozen/dup clean) |
| **`Shofo/shofo-tiktok-general-small`**<br>`93625fe8042b...` (`00..04` + meta) | `other` (research) | `2,337` raw →<br>`2,251` valid<br>`299,874` fr | **`13.31 GB`** (`2,337` MP4 + `291.96 MB` pq)<br>`13.33 GB` full dir | **`705.0 MB`**<br>(`9be8eae8...`) | **`18.88×`** MP4+pq<br>(`18.90×` dir; **lossy transcode\***) | `335.9 s` total<br>(`301.6 s` ingest+pack) | `2,089 / 68 / 94`<br>(`34.3 s`) | **`86` corrupt/audio-only MP4s** (`"No video stream"`) skipped at ingest; **`92` frozen slideshows + `2` VFR corrupt clips** quarantined + `7` `is_ai_generated` tagged |
| **Combined Total** | — | **`5,751` sealed eps**<br>**`2,322,772` frames** | **`44.27 GB`** matched<br>(`55.95 GB` full dirs) | **`19.33 GB`** | **`2.29×`** matched<br>(`2.89×` full dirs) | **`3,534.7 s` (`58.9 min`) total**<br>(`3,101.1 s` pure ingest + `433.7 s` QA) | `433.7 s` (`7.2 min`) *(included in total)* | **`86` unreadable files + `1,178` flagged episodes** isolated into deterministic `quarantine.json` manifests |

*\*TikTok `18.88×`/`18.90×` transcode disclosure:* Unlike DROID/XVLA (which preserve native resolution and frame rate), TikTok ingestion intentionally produced a **training-ready lossy transcode**: center-cropping HD clips (`720p/1080p → 224×224`), resampling to `10 FPS`, truncating clips at `max_frames=150` (`<= 15 s`), stripping all audio streams, dropping `86` unreadable files, and omitting `291.96 MB` `metadata.parquet` (storing key fields + captions truncated to 256 chars in `meta/provenance` & `event/captions`). It is a preprocessing + codec footprint reduction, not lossless compression.

### 2.2 Cloud Instrument, Wall-Clock & Teardown Ledger

Recorded in [`h100_session_teardown.json`](../examples/cloud_training/receipts/h100_session_teardown.json):

| Session | Start (UTC) | Stop / End (UTC) | Duration | Status | Notes |
|---|---|---|---:|---|---|
| **Boot 1** | `2026-12-02T23:32:42Z` | `~2026-12-02T23:34:35Z` | `~1.88 min` (`lane-reported`) | SPOT `STOCKOUT` | Preempted mid-`rustup` install; left partial `rustc` binary (see Postmortem #1) |
| **Boot 2** | `2026-12-02T23:57:27Z` | `2026-12-03T03:01:07Z` | **`183.67 min`** (`11,020 s`, `measured`) | **`TERMINATED`** (verified) | Uninterrupted execution of all 3 downloads, 3 ingests, 3 QA gates, 4 W-SHARD runs (`Ex1 v1/v2`, `Ex2`, `Ex3`), and 3 conventional A/B runs (`Conv 1/2/3`) |
| **Total** | — | — | **`~185.55 min` (`3.0925 hr`)** | **`TERMINATED`** | **Derived spend:** `$9.06 USD` (`3.0925 hr × $2.93/hr` `assumed` GCP SPOT list rate); **`billed_usd: unknown`** (billing lag). `1 Hz gpu_telemetry.csv`: `unknown / NOT CAPTURED`. Per-run `wall_sec` is recorded in all 7 training receipts; `peak_gpu_vram_mb` (`MiB`, `torch.cuda.max_memory_allocated() / 1024**2`) is recorded in the 3 `conv_*` receipts only (`NOT MEASURED` in the 4 W-SHARD receipts). |

### 2.3 Logged Post-Boot Deviations (Amendment 2026-12-03, Zero Threshold Edits)

Logged formally in [`PREREGISTERED_TRAINING.md` `## Amendments`](../examples/cloud_training/PREREGISTERED_TRAINING.md#amendments) (`67d98187...`; original pre-boot SHA-256 `ffb24d81...` remains sealed in all 7 JSON receipts):
1. **Wall-clock cap & matched conventional A/B expansion:** Boot 2 extended from `<= 120 min` (initial 3-run budget) to **`183.67 min`** (`185.55 min` incl. Boot 1) under explicit owner authorization to add the **`47.95 min` (`2,877.2 s`)** of extra runs (`39.47 min` for `conv_01/02/03` + `8.49 min` for `Ex 1 v2`).
2. **Example 1 (`01_ac_jepa`) post-boot diagnostic rerun (`v1 → v2`):** Original preregistered `v1` (`vicreg_var=0.05, vicreg_cov=0.005`) is preserved verbatim; `v2` (`commit 814774b`, `vicreg_var=0.0, vicreg_cov=0.0` + 5% warmup) is explicitly labeled a post-boot diagnostic rerun. Held-out eval size was `N=239` (vs `>= 250` initial target) after `679` QA quarantines + `7` short (`<13`-frame) episodes.
3. **Example 2 (`02_flow_policy`) state dimensionality & eval count:** Excluding the 4 raw hardware clock scalars and redundant concat views produced `62D` causally aligned proprio (vs `96D` raw vector); strict `G0.2` quarantine (`0 PASS / 95 WARN / 405 FAIL` under default QA thresholds) left `83` train / `N=12` eval episodes (`96` windows; vs `50` initial target).
4. **Example 3 (`03_vq_lam`) clip count & steps:** Ingested all `2,337` raw MP4s (`2,251` valid; vs `2,213` estimate) and ran matched `steps=2000` (`--max-droid-eps 600`; `run_all_h100.sh` defaults updated to match).

---

## 03 · Head-to-Head Master Ledger: W-SHARD+Cowrie vs Conventional Formats (All 6 H100 Runs)

Every paired run used the **identical PyTorch model architecture, seed (`42`), episode split (`sha256` 90/10), batch size, optimizer, learning rate schedule, BF16 precision, and H100 GPU**. Conventional baselines received fair production optimizations audited pre-flight by Carbon (`max_open_handles=64`, `num_workers=4..8`, `.npy` NVMe caching, matched 62D causally aligned state for Flow-ACT):

| Dimension | Ex 1: AC-JEPA (DROID)<br>**W-SHARD + Cowrie** vs **Parquet + AV1 + `.npy`** | Ex 2: Flow-ACT (XVLA-Soft-Fold)<br>**W-SHARD + Cowrie** vs **Parquet + AV1 Seek** | Ex 3: VQ-LAM + DCVLM (TikTok + DROID)<br>**W-SHARD + Cowrie** vs **Loose MP4 + Parquet + `.npy`** | Winner & Honest Takeaway |
|---|---|---|---|---|
| **Storage Footprint** (`measured` / `derived`) | **`2.66 GB`** (`1` `.wpack`) vs **`9.09 GB`** 2-cam (`19` files) / `13.98 GB` full dir → **`3.42×` matched** (`5.26×` dir) | **`15.97 GB`** (`1` `.wpack`) vs **`21.87 GB`** all-500-ep files (`47` files) / `28.64 GB` incl. HF `.cache/` → **`1.37×` matched** (`1.79×` dir) | **`705.0 MB`** (`1` `.wpack`) vs **`13.31 GB`** (`2,337` MP4s + `292 MB` pq) → **`18.88×`** *(lossy `224p@10fps, ≤150 fr`, audio-stripped transcode)* | **W-SHARD (3/3)** — single sealed file; `1.37×–3.42×` at matched res/fps, `18.88×` w/ training transcode |
| **Startup / Corpus Scan** (`measured`) | Instant `meta/pack_index` mmap vs `3.89 s` enum + `55.47 s` Parquet scan (`59.36 s`) | Instant `meta/pack_index` mmap vs `0.17 s` enum + `4.30 s` Parquet load | Instant `meta/pack_index` mmap vs **`26.77 s`** dir scan hitting **`86` corrupt MP4s** every run | **W-SHARD (3/3)** — eliminates repeated directory scans & corrupt-file hits |
| **Feature Extract / Cache Write (Cold)** (`measured`) | `728.65 s` (H.264+CWSP) vs **`619.07 s`** (AV1+`.npy`) *(W-SHARD warm `v2`: **`23.16 s`**)* | Live streaming (no feature cache) | `520.27 s` TT + `252.56 s` DROID (600 eps) vs **`373.42 s`** TT + **`78.89 s`** DROID (461 eps) | **Conventional (cold write)** — raw MP4 + unverified `.npy` skips SHA-NI 16 KB framing |
| **Cache Read Speedup (20 eps)** (`measured`) | `0.0097 s` (**`1,790.0×`** verified `CWSP`) vs **`0.0039 s`** (**`3,810.3×`** unverified `.npy`) | N/A (live video streaming) | Warm 20-ep `CWSP` read **`NOT MEASURED`** (`cache_hits: 0`) vs `0.0022 s` (`8,271.3×` unverified `.npy`) | **Speed: `.npy`** (`0.29 ms/ep` faster on Ex1) · **Safety: `CWSP`** (see Tamper row) |
| **1-Byte Cache Tamper Probe** (`measured`) | **`CWSP`: `3/3` REJECTED** (`ERR_STATEPAGE_HASH_MISMATCH`, `ERR_INVALID_CONTRACT`, `ERR_MODEL_MISMATCH`) vs **`.npy`: `silent_corruption_accepted: true`** (`drift 9.73e-5`) | N/A (`WVID` CRC32C + `meta/identity`) | **`CWSP`: `3/3` REJECTED** vs **`.npy`: `silent_corruption_accepted: true`** (`drift 1.01e-5`) | **Cowrie `CWSP` (decisive)** — `.npy` silently poisons training on 1-bit rot or weight swap |
| **Multi-Rate Causal Alignment** (`measured`) | Uniform 15 FPS DROID | **W-SHARD: `0` future leaks** (`221,787` steps, `max_lag=117.2 ms`) vs **Raw Parquet: `447,985 / 818,828` (`54.711%`) future leaks!** | Strictly `lanes=["signal","time"]` (`0` action violations) vs `lane_isolation_enforced: false` | **W-SHARD (decisive)** — catches & prevents `54.7%` silent future leakage |
| **GPU Training Time** (`measured`) | `471.80 s` (`v2`) vs `467.69 s` (`conv`, `929.59 MiB` VRAM) — **parity (`0.88%`)** | `flow-3cam`: `581.51 s` (`gop=10` per-call) vs **`292.76 s`** (`GOP=2` persistent AV1, `2,683.87 MiB` VRAM) — **`1.99×` conv win** *(full Ex2 wall `1,456.28 s` ran 3 policies vs `conv_02` `656.36 s` for 1)* | `8.60–9.04 s/arm` vs `8.61 s/arm` (`87.00 MiB` VRAM) — **parity (`<1%`)** | **Cached: Parity · Live Seek: Conv `1.99×`** (real v0.3 W-SHARD optimization target!) |
| **Held-Out Model Quality** (`measured`) | Val cos **`0.8727`** (`v2`) / **`0.8794`** (`v1`) vs `0.8688` (`conv`); Shuffled `k=8` L2 `-0.1504` vs `-0.1564`; `rho 0.9009` vs `0.8916` | `Flow(10)` MSE `0.003375` vs `0.003366` (`Δ0.27%`); Jerk `0.0120` vs `0.0123`; `rho 0.4536` vs `0.4498` | **Matched Arm A (0% DROID):** Conv raw MP4 beat W-SHARD `crf=23` on TikTok MSE (`0.34675` vs `0.35734`), Shot F1 (`0.6610` `N=219` vs `0.6450` `N=220`), & DROID probe (`-0.00535` vs `-0.00715`). **Within-W-SHARD DCVLM:** Arm C (70/30 mix; no conv Arm C run) hit **`+0.00874` global / `+0.03422` per-ep $R^2$**! | **Parity on DROID/XVLA · Conv Arm A wins `crf=23` generation-loss delta · Within-W-SHARD Arm C confirms DCVLM transfer** |
| **Derived Eval Artifacts (Bytes & Files)** (`measured` / `derived`) | **`353.6 KB`** (`10` overlays, **`32.23×` dedup**) vs **`491.3 KB` omen-only pq (`1.39×`)** / `907.5 KB` pq w/ state+act (`2.57×`) / `10.35 MB` w/ video (`29.3×`, `30` files) | **`2.14 MB`** (`10` overlays, **`127.14×` dedup**) vs **`3.19 MB` omen-only pq (`1.49×`)** / `6.97 MB` pq w/ state+act (`3.26×`) / `246.24 MB` w/ video (`115.0×`, `40` files) | **`70.2 KB`** (`15` overlays, **`80.87×` dedup**) vs `160.4 KB` loose JSON+pq sidecars (`2.28×`, `60` files) / `26.62 MB` w/ MP4 (`379×`) | **W-SHARD `meta/overlay` (3/3)** — `1.39×–2.28×` smaller even vs column-matched Parquet/sidecars, `29×–379×` vs copies, AND fail-closed parent-bound |
| **Offline Cryptographic Audit** (`measured`) | **`jepa_evidence.cwrf`** (`16.6 KB`, `30` WAL + `1` `CAP_V2`, offline `ok: true`, tamper rejected) vs **None** | **`flow_policy_evidence.cwrf`** (`16.6 KB`, `9` WAL + `1` `CAP_V2`, offline `ok: true`, tamper rejected) vs **None** | **`lam_evidence.cwrf`** (`16.6 KB`, `7` WAL, `0x84` taint + `EPI_ESTIMATED`, offline `ok: true`) vs **None** | **Cowrie `CWRF` (3/3 decisive)** — zero conventional equivalent *(ephemeral per-run key = post-seal tamper-evidence)* |

---

## 04 · Pipeline 1 Deep Dive: Action-Conditioned Visual JEPA (`01_ac_jepa`)

Full step-by-step walkthrough & CLI commands: [`examples/cloud_training/01_ac_jepa/GUIDE.md`](../examples/cloud_training/01_ac_jepa/GUIDE.md).  
Receipts: [`01_ac_jepa/receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json) (`v2`), [`01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`](../examples/cloud_training/receipts/01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json) (`v1`), [`conv_01_ac_jepa/receipt_conv_ac_jepa.json`](../examples/cloud_training/receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json).

### Model, Data & Results (`lerobot/droid_1.0.1`, `2,075` Train / `239` Held-Out Val Episodes)

We trained a **20,659,712-parameter** Action-Conditioned Causal Transformer JEPA predictor (`L=6, d=512, h=8`, context `L_ctx=4`, rollout horizon `H=8` future steps) predicting dual-camera (`exterior_1_left`, `wrist_left`) frozen `DINOv2-ViT-S/14` latents (`768D`) plus heteroscedastic log-variance from 8D Franka actions and 15D proprioception over `267,904` training windows (`25` epochs, BF16, `B=256`).

- **Gate Score: `8 / 10` PASS** (`100%` of Class 1 cryptographic/integrity gates pass; `2` Class 3 empirical gates fail and are reported honestly below).
- **Strong Causal Action Conditioning (`E1.G4` PASS):** Replacing true Franka actions with shuffled actions degraded `k=8` L2 error by **`-0.1504`** (`0.5568` vs `0.7072`, `90% CI [-0.1561, -0.1448]`, `zero_excluded=True`) and `k=8` cosine by **`+0.0930`** (`0.8154` vs `0.7224`, `90% CI [+0.0899, +0.0961]`). Heteroscedastic uncertainty calibration reached **`uncert_spearman_rho = 0.9009`** (`0.7940` in `v1`, `0.8916` in `conv_01`).
- **Real Drop-with-Numbers Discovery (`v1` vs `v2` VICReg on Frozen Targets):** In `v1`, enabling VICReg `cov_weight=0.005` penalized off-diagonal covariance on *frozen* correlated DINOv2 targets, fighting the Smooth-L1/Cosine objective and stalling training loss at `0.2789` (`train_cos = 0.8652`, `val_cos = 0.8794`). Removing `cov_weight` (`0.0`) + 5% LR warmup in `v2` immediately unblocked optimization (`train_loss: 0.2405 → 0.1707`, `train_cos: 0.8690 → 0.9053`), quadrupled the shuffled-action causal sensitivity (`-0.0374 → -0.1504`), boosted uncertainty calibration (`0.794 → 0.901`), and improved the proprio probe (`-0.0805 → -0.0591`)—**yet** exposed 25-epoch scene overfitting on 2,075 single-view episodes (`v2 val_cos = 0.8727` vs `v1 0.8794` vs Persistence `0.8828`, causing `E1.G3` FAIL in both runs!). Both receipts are preserved verbatim rather than hiding `v1` or relaxing `E1.G3`.
- **Why `E1.G5` (Absolute Proprio Probe) Failed on Both W-SHARD and Conventional:** Held-out linear-probe $R^2$ from predicted $\hat{z}_{t+4}$ was `-0.0591` (W-SHARD `v2`) and `-0.0495` (`conv_01`)—actually *beating* both Persistence (`-0.0865` / `-0.0800`) and the **ground-truth DINOv2 oracle** (`-0.0803` / `-0.0707`)! Because DROID spans hundreds of uncalibrated scenes with varying camera extrinsics, a linear ridge regressor cannot map uncalibrated global DINOv2 CLS tokens to absolute robot base-frame joint angles (`E1.G5` requires calibrated camera extrinsics or delta-action targets).
- **The `CWSP` vs `.npy` Tradeoff:** Reusing 100% cached NVMe `CWSP` pages dropped `v2` Stage 1 from `728.65 s` to **`23.16 s`** (`31.5×` faster rerun!). Reading 20 episodes from `CWSP` took **`0.0097 s`** (`1,790.0×` vs live H.264+DINOv2 `17.366 s`) vs `.npy`'s **`0.0039 s`** (`3,810.3×` vs `14.887 s`). Flipping 1 byte at offset `128,320` in `droid_ep_000000.npy` was **silently accepted** (`max_abs_drift = 9.73e-5`), whereas `CWSP` rejected `3/3` tamper probes (`ERR_STATEPAGE_HASH_MISMATCH`, `ERR_INVALID_CONTRACT`, `ERR_MODEL_MISMATCH`).

---

## 05 · Pipeline 2 Deep Dive: Conditional Flow-Matching Action-Chunking Policy (`02_flow_policy`)

Full step-by-step walkthrough & CLI commands: [`examples/cloud_training/02_flow_policy/GUIDE.md`](../examples/cloud_training/02_flow_policy/GUIDE.md).  
Receipts: [`02_flow_policy/receipt_flow_policy.json`](../examples/cloud_training/receipts/02_flow_policy/receipt_flow_policy.json), [`conv_02_flow_policy/receipt_conv_flow_policy.json`](../examples/cloud_training/receipts/conv_02_flow_policy/receipt_conv_flow_policy.json).

### Model, Hardware Clocks & Results (`lerobot/xvla-soft-fold`, `500` Bimanual Episodes)

We trained a Conditional Optimal-Transport Flow-Matching Policy (3× `ResNet-18` encoders over live `480×640` `cam_high`, `cam_left_wrist`, `cam_right_wrist` + 62D causally aligned bimanual kinematics/torques → 4L Transformer predicting `H=16 × 14D` action chunks, `1,500` steps, `B=64`, BF16).

- **Gate Score: `9 / 10` PASS** (`100%` of Class 1 gates pass; `E2.G3` honest near-miss).
- **Headline Causality Result (`E2.G1` PASS vs Raw Parquet):** `xvla-soft-fold` embeds four real per-arm hardware clocks (`eef_left_time`, `eef_right_time`, `qpos_left_time`, `qpos_right_time`), with **`500 / 500` episodes** exhibiting real inter-arm skew up to **`6.540 ms`** (`0` synthetic fallbacks). Auditing the raw LeRobot v3 Parquet rows directly revealed **`447,985 / 818,828` (`54.711%`) arm timesteps leaking future hardware timestamps** (`hw_time > frame_ts`). Under W-SHARD `ep.align(policy="causal_nearest")` (with clock scalars explicitly excluded from policy inputs), our independent auditor verified **`0` future leaks across `221,787` eval timesteps (`108` channels, `max_causal_lag = 117.245 ms`)**.
- **Action Quality & Controlled Ablations (`E2.G4`, `E2.G5` PASS; `E2.G3` Honest Near-Miss):**
  - `Flow(10)` achieved held-out **`MSE = 0.003375`** vs Persistence `0.006404` (**`0.527×`**, `90% CI [0.445, 0.642]`, `one_excluded=True`) and Mean-Action `0.116327` (**`0.0290×`**, **`34.5×` better**). Because the frozen `E2.G3` criterion required `90% CI UB <= 0.50×`, `E2.G3` is recorded honestly as **`FAIL`**. Conventional `conv_02` matched identically: **`MSE = 0.003366`** (`0.526×`, `CI [0.448, 0.633]`).
  - **3-Cam vs 1-Cam (`cam_high` only):** `0.003375` vs `0.005156` (**`-34.5%` MSE**, `90% CI [-0.00209, -0.00145]`, strictly separated — wrist cameras are essential for deformable cloth grasping).
  - **ODE Solver `10` vs `4` vs `1` Euler Steps:** `10` steps won MSE (`0.003375` vs `0.004487` vs `0.003654`, both CIs exclude `0`) AND cut trajectory **jerk by `12.1×`** (`0.0120` vs `0.1451` at 1-step, closely matching ground-truth jerk `0.0108`).
  - **Flow-Matching vs Deterministic `BC-MSE`:** Honest open-loop MSE near-tie (`0.003375` vs `0.003141`, `90% CI [-0.000011, +0.000450]` includes `0`!), while Flow-Matching produced smoother trajectories (`jerk 0.0120` vs `0.0143`) AND calibrated `N=8` multi-draw dispersion correlating strongly with actual trajectory error (**`Spearman rho = 0.4536, p = 3.47e-6`**, `E2.G5` PASS; conventional `rho = 0.4498, p = 4.27e-6`).
- **Live Streaming & Overlay Consolidation (`E2.G6` PASS; `H2.1` Ratio Honest Miss):**
  - On held-out eval materialization (`288` seek calls), W-SHARD `WVID` read **`27.16 MB`** out of `2.53 GB` full video blocks (**`98.92%` actual bytes avoided**). On the 60-call seek probe, W-SHARD read **`5.88 MB`** (`5,878,839 B`) actual vs **`1.53 MB`** (`1,528,864 B`) ideal GOP bytes — **`99.00%` actual bytes avoided** (`99.74%` ideal) but **`actual_vs_ideal_gop_ratio = 3.845×`**, missing Hypothesis `H2.1`'s `<= 1.05×` target due to uncached inner header + `WVID` table re-reads on every call (`wpack.py:1830`).
  - Derived overlays achieved **`127.14×` deduplication** (`2.14 MB` across 10 cryptographically verified overlays vs `272.18 MB` full copy — **`1.49×` smaller** than column-matched omen-only Parquet `3.19 MB`, **`3.26×` smaller** than full Parquet sidecars `6.97 MB`, and **`115.0×` smaller** than standalone copies with video `246.24 MB`).
  - **Honest Local-NVMe Seek Loss (`581.51 s` vs `292.76 s`):** Conventional raw AV1 MP4s ran `1.99×` faster during `flow-3cam` training because upstream AV1 chunks used `GOP=2` (`1.6` frames/seek) with persistent open PyAV handles (`max_open_handles=64`), whereas W-SHARD decoded `gop=10` GOPs with per-call decoder setup (`p95 data_wait = 2,087.8 ms` vs `958.7 ms`, though median `data_wait` was `0.322 ms` vs `0.354 ms`). *(Note: total `02_flow_policy` wall time was `1,456.28 s` because it trained 3 policies [`flow-3cam`, `bc-mse-3cam`, `flow-1cam`] for `E2.G4`, whereas `conv_02` ran `flow-3cam` only in `656.36 s`.)*
- **Signed Governance (`E2.G2` PASS):** `norm_stats.cowr` (`cid = 122043ea17...`) passed deterministic recomputation, and `flow_policy_evidence.cwrf` carries a verified Ed25519 **`COWRIE_CAP_V2`** gate approval (`cap_v2_signatures_verified: 1`).

---

## 06 · Pipeline 3 Deep Dive: VQ Latent Action World Model + DataComp-VLM (`03_vq_lam`)

Full step-by-step walkthrough & CLI commands: [`examples/cloud_training/03_vq_lam/GUIDE.md`](../examples/cloud_training/03_vq_lam/GUIDE.md).  
Receipts: [`03_vq_lam/receipt_vq_lam.json`](../examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json), [`conv_03_vq_lam/receipt_conv_vq_lam.json`](../examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json).

### Clean Sweep (`10 / 10` Verdict Gates PASS) & Empirical Proof of DataComp-VLM (`arXiv:2606.28551`)

We ingested `2,337` wild TikTok videos (`Shofo/shofo-tiktok-general-small`, `13.33 GB`), automatically skipping **`86` corrupt/audio-only MP4s** (`"No video stream"`) and packing `2,251` valid clips (`299,874` frames) into a single **`705.0 MB` `tiktok.wpack`** (`18.90×` smaller). `wshard qa` (`34.3 s`) then isolated **`94` FAIL clips** (`92` frozen slideshows + `2` VFR corrupt clips) alongside `7` metadata-flagged `is_ai_generated` clips.

Every unsupervised loader enforced **`lanes=["signal", "time"]`** (`0` action/event lane violations, committed to `loader_isolation_cid`), tagged external TikTok provenance with Cowrie's sticky taint **`0x84` (`AUTH_UNTRUSTED_EXT | BIT_TAINTED`)**, and emitted inferred `action/latent` and `event/shots` strictly under **`AUTH_MODEL_SYNTH | EPI_ESTIMATED`**.

Holding architecture (EMA-VQ `K=64` IDM + FDM over frozen DINOv2), optimizer, batch size (`256`), and step budget (`2,000` steps) strictly matched across **3 DataComp-VLM curation/mixing arms + 2 negative controls** (`225` clean held-out TikTok val clips + `92` held-out DROID Franka robot episodes):

| Arm / Model | TikTok Held-Out FDM MSE (`↓`, `measured`) | Active Codes / Perplexity (`measured`) | Zero-Shot DROID 8D Franka Probe Global $R^2$ (`measured`) | Zero-Shot DROID Per-Episode Mean $R^2$ (`measured`) | Key Paired 90% Bootstrap CI (`measured`) |
|---|---:|---:|---:|---:|---|
| **Arm A (Raw Unfiltered TikTok, `2,016` clips)** | `0.35734` | `64/64` (`50.30`) | `-0.00715` | `+0.00143` | Baseline unfiltered W-SHARD arm |
| **Arm B (`wshard qa`-Curated TikTok, `1,925` clips)** | **`0.35653`** | `64/64` (`47.40`) | `-0.00667` | `+0.00346` | **Beats Arm A on TikTok FDM:** `-0.000815` (`CI [-0.00127, -0.00037]`, `0` excl.)<br>**Beats No-Act (`-0.0394`) & Random (`-0.0386`)** |
| **Arm C (70% Curated TikTok + 30% Video-Only DROID)** | `0.36247` | **`64/64` (`51.59`)** | **`+0.00874`** | **`+0.03422`** | **Beats Arm B (`+0.0308`, `CI [+0.0192, +0.0429]`), Arm A (`+0.0328`), Random (`+0.0595`), & Visual-Only (`+0.3561`) on DROID probe — ALL 4 `0` excl.!** |
| **Control: No-Action ($z=0$)** | `0.39594` | `1/64` (`1.00`) | — | — | Beaten by Arm B & Arm C (`0` excl.) |
| **Control: Random Codebook** | `0.39510` | `63/64` (`25.50`) | `-0.02750` | `-0.02533` | Beaten by Arm B & Arm C (`0` excl.) |
| **Control: Visual-Only DROID Probe** | — | — | `-0.15591` | `-0.32188` | Proves learned latent actions carry real motor signal |
| **Conventional A/B (Loose Raw TikTok MP4 + `.npy`, Arm A only — `0%` DROID)** | **`0.34675`** *(same `224p@10fps, ≤150 fr` crop in RAM, zero H.264 re-encode)* | `64/64` (`47.31`) | `-0.00535` | `+0.00468` | **Matched Arm A format comparison:** beats W-SHARD Arm A (`0.35734`, `-0.00715`) & Arm B (`0.35653`, `-0.00667`) due to zero H.264 `crf=23` generation loss; **Conv Arm B & Arm C were NOT run** (and conv lacks QA, lane isolation, `0x84` taint, and `.npy` tamper protection) |

- **Unsupervised Shot-Cut Discovery (`E3.G5` PASS):** Latent-action transition novelty emitted `event/shots` tracks achieving **`F1 = 0.6450`** across `220` held-out TikTok clips with ground-truth cuts, crushing Uniform (`0.5124`, `+0.1326`, `90% CI [+0.1066, +0.1601]`) and Random (`0.3887`, `+0.2563`, `90% CI [+0.2380, +0.2747]`). *(Matched `conv_03` Arm A reached `0.6610` across `219` clips—an unpaired `N=220` vs `N=219` count caused by H.264 `crf=23` shifting 1 borderline episode's HSV/SSIM cut count.)*
- **Derived Overlays (`E3.G6` PASS):** Emitted `15` verified overlays (`10` TikTok + `5` DROID containing `action/latent`, `omen/latent_action/*`, `event/shots`, `uncert/*/entropy`) totaling **`70,240 B` (`70.2 KB`, `80.87×` dedup** vs `5.68 MB` full copies)—**`2.28×` smaller** than conventional loose JSON/Parquet sidecars (`160.4 KB`, `60` files, unverified; `conv_03` did not emit a separate single-Parquet omen-only export) and **`379×` smaller** than full MP4 copies (`26.62 MB`).

---

## 07 · Cross-Pipeline Synthesis: Kept / Not-Kept Ledger, Postmortems & Reproducibility

### 7.1 Kept / Not-Kept Ledger (Drop-with-Numbers)

| Candidate / Design Decision | Measured Delta & Receipt | Decision |
|---|---|---|
| **Single-file `.wpack` consolidation** (`44.27 GB` matched raw / `55.95 GB` full dirs → `19.33 GB`) | `3.42×` (DROID 2-cam; `5.26×` dir), `1.37×` (XVLA 500-ep; `1.79×` dir), `18.88×` (TikTok lossy `224p@10fps, ≤150 fr` audio-stripped transcode); eliminates `26.77 s` dir scans & `55.47 s` Parquet scans (`ingest_receipt.json`, `conv_01/03`) | **KEPT** |
| **Cowrie `CWSP` 16 KB verified feature cache** vs live decode vs `.npy` | `1,790×` vs live (`0.0097 s` vs `17.37 s`); warm rerun `31.47×` faster (`23.16 s` vs `728.65 s`); costs `0.29 ms/ep` vs `.npy` (`0.0039 s`) while stopping `100%` (`3/3`) silent bit-rot (`receipt_ac_jepa.json`, `conv_01`) | **KEPT** |
| **W-SHARD `ep.align(policy="causal_nearest")`** vs raw Parquet rows | Eliminates **`447,985 / 818,828` (`54.711%`) future timestamp leaks** on real `xvla-soft-fold` (`0` leaks across `221,787` audited steps; `receipt_flow_policy.json`, `conv_02`) | **KEPT** |
| **W-SHARD `meta/overlay` derived outputs** vs Parquet/JSON/video sidecars | **`32.2×`–`127.1×` dedup** (`1.39×–1.49×` smaller than column-matched omen-only Parquet; `2.28×–3.26×` vs full Parquet/loose sidecars; `29×–379×` vs video copies), `100%` fail-closed parent verification (`receipt_{ac_jepa,flow_policy,vq_lam}.json`) | **KEPT** |
| **DataComp-VLM Arm B (`wshard qa` filter) & Arm C (70/30 domain mix)** | Arm B cuts TikTok FDM MSE (`-0.000815`, `0` excl.); Arm C delivers **`+0.0308` per-ep $R^2$** zero-shot DROID Franka transfer over Arm B (`90% CI [+0.0192, +0.0429]`; `receipt_vq_lam.json`) | **KEPT** |
| **3-camera wrist+overhead vs 1-camera (`cam_high`)** (`Flow-ACT`) | `-34.5%` MSE (`0.00338` vs `0.00516`, `90% CI [-0.00209, -0.00145]`; `receipt_flow_policy.json`) | **KEPT** |
| **10-step ODE Euler vs 4-step / 1-step** (`Flow-ACT`) | Best MSE (`0.00338` vs `0.00449`/`0.00365`, CIs exclude `0`) and **`12.1×` smoother jerk** (`0.0120` vs `0.1451`; `receipt_flow_policy.json`) | **KEPT** |
| **AC-JEPA `v1` VICReg `cov_weight=0.005` on frozen DINOv2 targets** | Fought frozen target correlations, stalled `train_cos = 0.8652` and suppressed action sensitivity (`-0.0374` vs `-0.1504` in `v2`); `v2` (`cov=0.0`, post-boot diagnostic rerun) overfit 25 epochs (`val_cos 0.8727` vs `v1 0.8794`) (`01_ac_jepa_v1_vicreg_dropped/` & `01_ac_jepa/`) | **DROPPED `cov=0.005`** (both receipts preserved; early stopping / LoRA target next) |
| **W-SHARD `gop=10` + per-call decoder open on local NVMe live seek** | **`1.99×` slower** (`581.5 s` vs `292.8 s`) than persistent-handle `GOP=2` AV1 MP4 on local NVMe; `actual_vs_ideal_gop_ratio = 3.845×` (`receipt_flow_policy.json` vs `conv_02`) | **FLAGGED FOR v0.3** (add persistent `WVID` decoder + index cache + `gop=2..4` preset) |
| **H.264 `crf=23` transcode (`224×224 @ 10 FPS, ≤150 fr`) on wild TikTok video** | `18.88×` storage win (`13.31 GB → 705 MB`) at `+0.0106` in-domain FDM MSE generation-loss cost (`0.3573` vs `0.3467` on identical `224p@10fps` raw decode; `receipt_vq_lam.json` vs `conv_03`) | **TRADEOFF LOGGED** (use `crf=18` when pixel fidelity outweighs storage) |

### 7.2 Seven Real Engineering Postmortems (Zero Glossing Over)

1. **GCP SPOT `STOCKOUT` Preemption & Ubuntu 22.04 `glibc 2.35` Rust Build:** Boot 1 (`23:32:42Z`) was preempted after `~1.88 min` (`lane-reported`) mid-`rustup`, leaving a zero-flushed `rustc` binary (`Exec format error`, `os error 8`) and missing `cc` linker. On Boot 2 (`23:57:27Z`), we installed `build-essential mdadm`, reinstalled `rustup` cleanly (`rustc 1.100.1`, `lane-reported`), compiled `cowrie-ai==1.3.1` from sdist (`shani: True`) in `<10 s`, and isolated ALL durable corpora/receipts onto persistent `pd-ssd` (`~/wshard-cloud/`) while reserving ephemeral RAID0 NVMe (`/mnt/nvme`) strictly for regenerable caches.
2. **Default `wshard qa` Velocity-Spike Thresholds on High-DOF Real Robots:** Default `wshard qa` thresholds (`100σ` MAD velocity spikes + `max_gaps=0` `dt` gaps) flagged `679 / 3,000` DROID episodes and `405 / 500` `xvla-soft-fold` episodes (`0 PASS / 95 WARN / 405 FAIL`, where gripper closures, Euler angle wraps, force contacts, and real 20 Hz camera jitter legitimately spike). Rather than silently overriding `quarantine.json` post-hoc, we honored the frozen `G0.2` quarantine gate strictly (`83` train / `12` eval XVLA episodes) and documented per-channel QA calibration profiles as a high-priority `wshard qa` v0.3 upgrade.
3. **VICReg `cov_loss` Conflict on Frozen Targets (`AC-JEPA v1 → v2`):** Applying VICReg off-diagonal covariance minimization to a predictor targeting *frozen* DINOv2 features mathematically fights the true target covariance matrix. Disabling `cov_weight` unblocked training immediately (`loss 0.2789 → 0.1707`) and quadrupled causal action sensitivity, while revealing that 25 epochs over 2,075 single-scene episodes requires early stopping / dropout regularization on held-out scenes.
4. **Why Persistent-Handle `GOP=2` AV1 Beat `gop=10` W-SHARD on Local NVMe (`292.8 s` vs `581.5 s`):** Pre-flight Carbon fairness review (`carbon-rev-conv`) insisted we give the conventional baseline persistent PyAV file handles (`max_open_handles=64`) rather than crippling it with open-per-frame I/O. That fairness audit paid off enormously: it proved that `xvla-soft-fold`'s `GOP=2` AV1 chunks decode only `1.6` frames/seek with warm decoders, exposing W-SHARD's per-call decoder instantiation + uncached inner `WVID` re-reads (`3.845×` actual/ideal bytes) + `gop=10` as a genuine `2×` local-NVMe bottleneck to fix in v0.3 (while W-SHARD still wins remote HTTP Range-GET bytes by `98.92%`, causality by `54.71% → 0%`, and overlays by `1.49×–115×`).
5. **Browser Viewer (`viewer/`) Single-File & `signal`-Role Overlay Boundary:** Current `viewer/index.html` accepts a **single `.wshard` file** per drop (`files[0]`), renders `meta/overlay.parent_identity` as static metadata (no in-browser cross-file parent hashing), attaches `omen`/`uncert`/`residual` directly onto `signal/*` tracks only (rendering `omen/state/*`, `omen/jepa_latent/*`, and `omen/action/*` as standalone `omen` cards), and sizes `residual/action/sign2nddiff` against `signal/*` channels (mis-unpacking 14D `residual/action` as 1D). Full multi-file overlay drop + `action/*` overlay pairing is logged for `viewer/` v0.3; until then, visually inspect verified merged episodes via offline Python `save_wshard(load_wshard(base, overlays=[ov], verify_links=True), ...)`.
6. **Pre-Flight Dual Carbon Audits Caught 19 Real Bugs Before H100 Dollars Were Spent:** Normal + adversarial reviews on `gemini-4-carbon-high` caught 7 P0 + 6 P1 bugs across the W-SHARD pipelines (including `xvla` clock-scalar leakage into policy state, `CWSP` 68-hex vs 64-hex contract guards, `WPackReader` fork-safety, and synthetic fallback masking) plus 6 fairness bugs in `conventional_baselines.py`. Every single bug was fixed and verified by a 5-suite local CPU smoke harness (`15.36 s`–`15.57 s`, `lane-reported`) before provisioning the H100.
7. **Remote `git_sha: "unknown"`, Missing `1 Hz gpu_telemetry.csv`, & `peak_gpu_vram_mb` Coverage:** Deploying source via tarball without `.git` caused `git rev-parse HEAD` to record `"unknown"` in remote receipts (all runs executed local commits `814774b`–`2b91af4`, `lane-reported`, + frozen `prereg_sha256: ffb24d81...`). Manual H100 invocations wrote outputs to `~/wshard-cloud/out/` rather than `run_all_h100.sh`'s `${RECEIPTS_DIR}/gpu_telemetry.csv` (`samples: 0`), and `peak_gpu_vram_mb` (`MiB`) was logged only in `conventional_baselines.py` (`929.59 MiB`, `2,683.87 MiB`, `87.00 MiB`), not in the 4 W-SHARD receipts (`NOT MEASURED`). Both are disclosed verbatim.

### 7.3 Offline Verification & Reproducibility Commands

Anyone with `cowrie-ai==1.3.1` installed can independently verify all three committed 16 KB `.cwrf` H100 evidence bundles **100% offline** with zero GPU, zero PyTorch, and zero network access (verified locally in [`offline_cwrf_verification_summary.json`](../examples/cloud_training/receipts/offline_cwrf_verification_summary.json)):

```bash
# Example 1 (AC-JEPA: 30 WAL records + 1 signed COWRIE_CAP_V2 approval)
cowrie verify-bundle examples/cloud_training/receipts/01_ac_jepa/jepa_evidence.cwrf \
  --root-key "$(cat examples/cloud_training/receipts/01_ac_jepa/root_pubkey.hex)" \
  --expected-merkle 1220b6d18967f54d273b9e9f67e554a51ee0409021ad2f12756ca3e61f42283c2739

# Example 2 (Flow-ACT: 9 WAL records + 1 signed COWRIE_CAP_V2 approval)
cowrie verify-bundle examples/cloud_training/receipts/02_flow_policy/flow_policy_evidence.cwrf \
  --root-key "$(cat examples/cloud_training/receipts/02_flow_policy/root_pubkey.hex)" \
  --expected-merkle 122058a3edb940471c2c242315291fcf941117ff1b8cee7a944af5ef1cb82f87e475

# Example 3 (VQ-LAM + DataComp-VLM: 7 WAL records, 0x84 taint + EPI_ESTIMATED lineage)
cowrie verify-bundle examples/cloud_training/receipts/03_vq_lam/lam_evidence.cwrf \
  --root-key "$(cat examples/cloud_training/receipts/03_vq_lam/root_pubkey.hex)" \
  --expected-merkle 1220303c947cec8b6e743a9bd6dc5e11f47d5f5476029616017e25650338720d38cd
```

Flipping any single byte (`offset 128`) in any of the three bundles exits non-zero with `VERIFY-BUNDLE FAIL: ERR_ROOT_MISMATCH (code 22)`; passing a mismatched `--root-key` exits non-zero with `VERIFY-BUNDLE FAIL: ERR_AUTH_MAC_MISMATCH (code 32)`.

---

## SUMMARY

- **Six complete real H100 training runs (`44.27 GB` matched dataset files / `55.95 GB` full download dirs across `lerobot/droid_1.0.1`, `lerobot/xvla-soft-fold`, and `Shofo/shofo-tiktok-general-small`)** compared W-SHARD v0.2 + Cowrie v1.3.1 directly against matched conventional baselines under a frozen pre-boot preregistration (`ffb24d81...`; Amendment 2026-12-03 `67d98187...`, zero threshold edits), finishing cleanly with `cowrie-h100` verified **`TERMINATED`** (`~3.09 hr` total, derived spend `$9.06 USD`, `billed_usd: unknown`; [`h100_session_teardown.json`](../examples/cloud_training/receipts/h100_session_teardown.json)).
- **Decisive, receipt-backed W-SHARD + Cowrie wins:** **`1.37×–3.42×`** matched corpus consolidation (`18.88×` on TikTok via lossy `224p@10fps, ≤150 fr` audio-stripped transcode) into 3 sealed `.wpack` files (`19.33 GB`); **`0` future leaks vs `54.711%` (`447,985 / 818,828`) raw Parquet future leaks** on real bimanual hardware clocks; **`3/3` fail-closed `CWSP` tamper rejection** vs silent `.npy` bit-rot acceptance (`silent_corruption_accepted: true`); **`32.2×–127.1×` derived overlay deduplication** (`1.39×–1.49×` smaller than column-matched omen-only Parquet, `2.28×–3.26×` vs full Parquet/loose sidecars, `29×–379×` vs video copies); **`10/10` gates PASS** on VQ-LAM with statistically significant within-W-SHARD confirmation of DataComp-VLM (`arXiv:2606.28551`) cross-domain robot transfer (`+0.0308` per-ep $R^2$ over curated TikTok alone, `90% CI [+0.0192, +0.0429]`); and **3/3 offline-verified 16 KB `.cwrf` evidence bundles** ([`offline_cwrf_verification_summary.json`](../examples/cloud_training/receipts/offline_cwrf_verification_summary.json)).
- **Honest non-wins & engineering findings preserved verbatim:** Persistent-handle `GOP=2` raw AV1 beat `gop=10` per-call W-SHARD by **`1.99×`** (`292.8 s` vs `581.5 s`, with `3.845×` actual/ideal GOP read ratio) on local NVMe live streaming; unverified `.npy` saved **`0.29 ms/ep`** over SHA-NI verified `CWSP` at the cost of silent corruption; H.264 `crf=23` generation loss on matched TikTok Arm A cost `+0.0106` FDM MSE (`0.3573` vs `0.3467`); and 3 frozen Class 3 gates (`E1.G3`, `E1.G5`, `E2.G3`) missed honestly with zero post-hoc threshold tuning.
