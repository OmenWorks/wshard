# Preregistered Benchmarks — W-SHARD Robotics v0.2

**Status:** FROZEN PREREGISTRATION (authored prior to Hour 2 implementation and Hour 3 execution).  
**Base commit:** `354b0af` (`robotics-v02`)  
**Specification:** [docs/ROBOTICS_V02_SPEC.md](../docs/ROBOTICS_V02_SPEC.md)  
**Governing doctrine:**
- Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`, owner-approved 2026-10-16)
- Tolerance Doctrine (`~/agent-lib/TOLERANCE-DOCTRINE.md`, owner-approved 2026-10-15)
- Elpis real-practice margins (`lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md`)
- Fleet house rules (`/home/omen/AGENTS.md`)

> **Preregistration Discipline:** Thresholds, datasets, controls, and statistical forms in this document are **frozen before running Hour 3 benchmarks**. Any subsequent change requires a dated `## Amendments` entry appended at the bottom with explicit justification and a new `sha256sum` receipt. Post-hoc threshold tuning is forbidden.

---

## 1. Audit of Existing Benchmark Flaws (Mandatory Fixes in Hour 3)

Every flaw below was identified by inspecting the existing scripts at `354b0af` and cross-checking against `/home/omen/wsrl-lab/{PHASE2.md,PHASE3.md,bench_recheck.py}`. Hour 3 benchmark suites **MUST** eliminate every one of these flaws:

| Existing Script | Confirmed Flaw | Required Apples-to-Apples Fix |
|---|---|---|
| `bench/bench_parquet.py` | 1. Stores RGB as Python `large_binary` blobs and reads via `.to_pydict()` / `.to_pylist()` + `b"".join()` (1,000 Python allocations/read), distorting Parquet read latency (`wsrl-lab/bench_recheck.py`).<br>2. Uses noise `rng.integers(-10, 11)` (±10 LSB -> 1.00× zstd) instead of `bench_python.py`'s `[-2, +1]` (±2 LSB -> 1.97× zstd), causing inconsistent file sizes across tables.<br>3. Compares `save_wshard` (calls `os.fsync()`) against `pq.write_table` (no `fsync`).<br>4. No columnar projection (`columns=[...]`) vs `channels=[...]` comparison; no real LeRobot v3 Parquet+MP4 vs WShard-video comparison. | Compare **(a)** low-dim state/action Parquet columnar projection (`columns=[...]`, Arrow `.to_numpy()`) vs `load_wshard(channels=..., lanes=...)`, AND **(b)** realistic Parquet+MP4 (LeRobot v3 layout) vs single-file WShard-video (`ContentTypeVideo`). Match `fsync` policy explicitly across both formats. |
| `bench/bench_go_test.go` | 1. `writeEpisodeComp` (lines 160–250) bypasses `CreateWShard`, **omits `meta/identity` and `time/ticks`**, and uses non-canonical `json.Marshal` — so Go ZSTD/LZ4 benchmarks do not write valid sealed W-SHARD files.<br>2. `os.Remove(p)` runs inside the timed `for i := 0; i < b.N` loop.<br>3. `BenchmarkPartialReadCtrl` calls low-level `OpenShard` + `ReadEntryByName` rather than typed `OpenWShardWithOptions`. | Use official `CreateWShardWithOptions` (including `meta/identity` + `time/ticks`) for all compression modes. Wrap `os.Remove` with `b.StopTimer()`/`b.StartTimer()` or write to distinct temp files. Report BOTH typed `OpenWShardWithOptions(Lanes/Channels)` AND low-level `ReadEntryByName`. |
| `bench/bench_streaming.py` | 1. `tracemalloc.start()` runs **during** timed runs (`measure_peak_memory`, line 117), adding 2–5× Python allocator hook overhead specifically to the 10,000-step loop.<br>2. `RUNS=3`, no warmup, no per-step p50/p95/p99 `write_timestep()` latency separation from `end_episode()` `fsync`. | Separate timing pass (`tracemalloc` OFF) from peak-memory pass (`tracemalloc` ON). Report per-step `write_timestep()` p50/p95/p99 (µs) separately from `end_episode()` flush+seal+fsync latency. |
| `bench/bench_python.py` | 1. `fsync` asymmetry: `save_wshard` calls `os.fsync()`, while `np.savez_compressed` and `h5py` do not.<br>2. Python LZ4 `DEFAULT` uses `high_compression` level 9 (397 ms) vs Go's fast LZ4 (100 ms), misrepresenting LZ4 write speed.<br>3. Toy static-gradient ±2 LSB RGB proxy only.<br>4. `_wshard_read_block_partial` adds an extra `.tobytes()` copy that NPZ/HDF5 do not pay.<br>5. `RUNS=5`, no warmup, no CIs. | Report `fsync=True` (all formats fsync'd) and `fsync=False` / buffer paths separately. Label LZ4 `fast` vs `hc9` explicitly. Return numpy arrays identically across formats in partial reads. Use real `pusht` + synthetic 480p/720p motion-textured video workloads. |
| `bench/bench_dataset.py` | 1. Interleaves WShard + NPZ writes into one combined timer.<br>2. Single run (`RUNS=1`), no warmup, no CIs, hot page cache immediately after write.<br>3. Claims NPZ index-only is `"n/a"` instead of measuring `zipfile.ZipFile(p).namelist()`.<br>4. Tiny 2 KB synthetic episodes only; spot-check never compares tensor values. | Time formats independently with warmup + `N >= 10` runs + 90% bootstrap CIs. Compare WShard loose files, WShard `.wpack` (local + HTTP Range-GET), and NPZ (`ZipFile.namelist()` baseline). Assert exact value round-trip on every dataset. |

**Honest Positioning Rule (from `wsrl-lab/PHASE2.md` & `PHASE3.md`):**
- On local SSD with small 96×96 episodes, PyTorch dataloading is ~0.7% of GPU step time. Hour 3 benchmarks **MUST NOT** claim fabricated training-throughput wins from local storage speed.
- The real, measurable v0.2 value propositions under test are: **(1)** single-file sealed video compression + O(1) GOP seek, **(2)** multi-rate leak-proof alignment, **(3)** zero-duplication cryptographically-linked derived overlays + lane-selective IO, **(4)** `.wpack` 100k-scale packing + minimal HTTP/S3 Range-GET bytes/RTTs, and **(5)** automated data-hygiene QA & robotics ecosystem bridges.

---

## 2. Three-Class Verdict System & Statistical Protocol

Aligned with `verdict-gates-v2.md`, `TOLERANCE-DOCTRINE.md`, and `ELPIS-MARGINS.md`:

### 2.1 Verdict Classes
- **Class 1 — Bit-Exact / Cryptographic / Security (Zero Tolerance):**
  - Exact identity parity (`Go == Python == batch == streaming`), v0.1 golden hash preservation, lossless tensor round-trip (`np.array_equal`), CRC32C/identity tamper rejection, fail-closed overlay link verification, zero future-timestamp leakage in causal alignment, bit-exact `.wpack` pack/unpack, and 100% hard-fault recall in QA calibration.
  - Verdict: **PASS** iff 0 violations across all test cases; any single violation = **FAIL (BLOCKING)**.
- **Class 2 — Deterministic Numerical Algorithms (Tight Analytical Bound):**
  - Multi-rate linear interpolation error vs closed-form ground truth (`max_abs_err <= 1e-5` for `f32`, `<= 1e-12` for `f64`), MCAP/HDF5 numeric conversion (`0` diff on int/bool/same-dtype float).
  - Verdict: **PASS** iff max error strictly within declared bound.
- **Class 3 — Lossy Video Codecs & Empirical Performance / Storage (Tolerance-Gated with CIs):**
  - Byte-parity is **explicitly retired** for lossy H.264/AV1/MJPEG video. Uncompressed raw RGB (`u8[T,H,W,3]`) is retained as the `--exact` oracle.
  - **Statistical form:** Every latency/throughput benchmark runs `W >= 3` discarded warmup iterations followed by `N >= 15` timed iterations (or `N >= 50` for sub-millisecond ops; Go `-count=5` with `-benchtime=1s` or fixed `>= 1000x` for µs-scale ops). Report **median**, **p95**, and **90% paired bootstrap CI** (10,000 resamples, seed `42`).
  - **Elpis stability-over-speed rule:** Performance deltas whose 90% CI overlaps `[-1.0%, +1.0%]` (gains `<= 1%`) are classified as **FLAT (noise)**, never claimed as wins, and complexity-adding optimizations that are flat or worse are **DROPPED with numbers**.
  - **Acceptance rule:** A Class 3 gate passes iff the **entire 90% bootstrap CI** satisfies the declared limit (per `TOLERANCE-DOCTRINE.md` §2).
  - **Calibration Controls (Mandatory per `verdict-gates-v2.md` §3):**
    1. *Perfect control MUST PASS:* Clean real `pusht-wshard` (206 eps) -> `wshard qa` 0% false quarantine; lossless video/tensor oracle -> 0.0 error / `inf` dB PSNR.
    2. *Floor-identical control MUST PASS:* Self-comparison of baseline vs baseline yields median ratio within `[0.95, 1.05]` and 0 false regressions.
    3. *Garbage control MUST FAIL:* Corrupted byte / NaN / frozen frames / velocity spike / negative dt / duplicate / tampered overlay / over-compressed video (`crf=51`) -> 100% detected and FAILED.

---

## 3. Frozen Benchmark Datasets (Exact Inputs & Seeds)

| Dataset ID | Source / Generator | Footprint & Characteristics | Usage |
|---|---|---|---|
| `D1-pusht-real` | Real `/home/omen/wsrl-lab/pusht-wshard/wshard/` (read-only! copy/read only, NEVER modify) | 206 real episodes, 25,650 frames, 10 fps, `96×96×3` RGB + `state` `f32[2]` + `action` `f32[2]` + `reward` + `done`; 32.30 MB v0.1 zstd (native LeRobot Parquet+AV1 = 7.68 MB) | B1, B3, B4, B6, B7 |
| `D2-pusht-derived` | Real `/home/omen/wsrl-lab/pusht-derived/` (read-only) + regenerated v0.2 `meta/overlay` overlays from `D1` | 206 derived episodes (`latent` `f32[32]`, `omen`, `uncert`, `residual/sign2nddiff`), 10.58 MB | B3 |
| `D3-syn-480p` | Deterministic procedural robotics camera scene (seed `42`): moving textured checkerboard + articulated arm polygons + lighting drift + sensor shot noise `N(0, 2.0)` (`uint8[300, 480, 640, 3]`, 30 fps) + `joint_pos f32[14]` + `ctrl f32[14]` | 276.5 MB raw per episode (realistic textured motion, NOT static gradient!) | B1, B3, B5 |
| `D4-syn-720p` | Same procedural generator (seed `43`) at `720×1280×3`, `T=150`, 30 fps | 414.7 MB raw per episode | B1 |
| `D5-multirate` | Deterministic 10-second 4-rate robotics episode (seed `42`): `signal/imu` 200 Hz (`T=2000`, `f32[6]`), `signal/joints` 100 Hz (`T=1000`, `f32[14]`), `signal/cam_front` 30 Hz (`T=300`, `96×96×3` or video), `action/ctrl` 50 Hz (`T=500`, `f32[14]`) + jitter `±0.5 ms` + 5 `event/subtasks` segments | Non-uniform asynchronous timestamps; includes analytical sine/ramp ground-truth channel for Class 2 interpolation error check | B2, B7 |
| `D6-pack-1000` | 1,000 deterministic sealed episodes (seed `42`, `T=200`, `joint_pos f32[14]`, `ctrl f32[14]`, `reward`, `done`, plus optional `64×64×3` thumbnails on subset) + `D1` packed as `pusht.wpack` (206 eps) | Tests inode scaling, `WPackReader` mmap vs loose files, and real local HTTP Range-GET server | B4 |
| `D7-qa-faults` | 20 clean synthetic episodes + 8 deterministically fault-injected episodes (1 byte-flip tamper, 1 NaN inject, 1 15-frame freeze, 1 50-sigma action spike, 1 negative dt, 1 4× dropped-frame gap, 1 exact identity duplicate, 1 near-duplicate with `1e-4` perturbation) | Calibration corpus for `wshard qa` (`verdict-gates-v2.md` §3) | B6 |

---

## 4. Frozen Benchmark Suites & Pass / Keep / Drop Thresholds

### Suite B1 — Opaque Keyframe-Indexed Video Blocks (`ContentTypeVideo = 0x0008`)
**Datasets:** `D1-pusht-real` (all 206 eps), `D3-syn-480p`, `D4-syn-720p`.  
**Codecs tested:** `h264` (`crf=23, gop=30`, plus `crf=18, gop=30`), `mjpeg` (`q=90, gop=1`), and `av1` (`crf=30, gop=30`, if encoder present in PyAV/FFmpeg; otherwise logged as `SKIP: encoder unavailable`).  
**Oracle:** Uncompressed raw `u8[T,H,W,3]` RGB tensor.

| Metric | Class | Frozen Threshold (PASS / KEEP) | DROP / FAIL Condition |
|---|---|---|---|
| `WVID` index encode/decode + Go/Py identity parity | Class 1 | Exact 64-hex match; 0 security-fuzz escapes | Any mismatch or fuzz bypass |
| `D1-pusht-real` (206 eps) total size with H.264 `crf=23, gop=30` | Class 3 | `<= 12.0 MB` (vs v0.1 raw zstd `32.30 MB`: `>= 2.7×` smaller; within `1.56×` of LeRobot `7.68 MB`) | `> 12.0 MB` |
| `D3-syn-480p` (`T=300`, 276.5 MB raw) H.264 `crf=23, gop=30` size | Class 3 | `<= 18.4 MB` (`>= 15.0×` vs raw; `>= 5.0×` vs zstd-raw) | `> 18.4 MB` |
| `D3-syn-480p` H.264 `crf=23` visual quality vs raw oracle | Class 3 | Mean PSNR `>= 36.0 dB` (90% CI LB `>= 35.0 dB`), mean SSIM `>= 0.96`, pixel MAE `<= 3.5 / 255` | Any bound violated |
| `D1-pusht-real` H.264 `crf=23` visual quality vs raw oracle | Class 3 | Mean PSNR `>= 35.0 dB`, mean SSIM `>= 0.95`, pixel MAE `<= 4.0 / 255` | Any bound violated |
| `D1-pusht-real` H.264 `crf=18` near-lossless tier | Class 3 | Mean PSNR `>= 40.0 dB`, mean SSIM `>= 0.98`, pixel MAE `<= 2.0 / 255` | Any bound violated |
| `D3-syn-480p` MJPEG `q=90` quality | Class 3 | Mean PSNR `>= 35.0 dB`, mean SSIM `>= 0.95` | Any bound violated |
| `D3-syn-480p` random single-frame seek `read_video_frames(path, cam, [idx])` (`N=30` random indices) | Class 3 | 90% CI UB of median latency `<= 40.0 ms`; disk bytes read `<= 1.15 × enclosing_gop_bytes` (`< 15%` of total video block); `>= 5.0×` faster than full-episode decode | Latency `> 40 ms` OR reads `> 15%` of video block |
| Garbage control (`crf=51` or corrupted `WVID` offset) | Class 1/3 | Must FAIL quality gate (`PSNR < 30 dB`) / reject corrupt index | Silent pass |

---

### Suite B2 — Multi-Rate Asynchronous Timelines & Event Segments
**Dataset:** `D5-multirate` (200/100/50/30 Hz + 5 `event/subtasks` segments).

| Metric | Class | Frozen Threshold (PASS / KEEP) | DROP / FAIL Condition |
|---|---|---|---|
| Causal zero-future-leakage invariant (`causal_nearest` & `hold` across 10,000 randomized queries incl. `t < S[0]`, `t = S[k]-1`, ties) | Class 1 | **0** future samples read; 100% pre-start queries masked `False` | Any single future leak |
| Go/Python multi-rate + `event/*` round-trip & identity parity | Class 1 | Exact 64-hex identity match; exact segment & timestamp preservation | Any mismatch |
| `"linear"` interpolation vs analytical `sin(2π·1.7·t)` ground truth (`f32` & `f64`) | Class 2 | `max_abs_err <= 1e-5` (`f32`) / `<= 1e-12` (`f64`) on interior points; 100% out-of-range masked | Error exceeds bound or extrapolates |
| `ep.align(to="50hz", policy="causal_nearest")` wall latency (`D5-multirate`) | Class 3 | 90% CI UB of median `<= 2.0 ms` | `> 2.0 ms` |
| `ep.active_events("subtasks")` over 500 query timestamps | Class 3 | 90% CI UB of median `<= 1.0 ms` | `> 1.0 ms` |

---

### Suite B3 — Derived Overlay Shards & Lane-Level Selective Read
**Datasets:** `D1-pusht-real` + `D2-pusht-derived` (206 pairs, rewritten as v0.2 `meta/overlay`), plus `D3-syn-480p` + synthetic world-model overlay (`omen` + `uncert` + `residual` + `event`).

| Metric | Class | Frozen Threshold (PASS / KEEP) | DROP / FAIL Condition |
|---|---|---|---|
| Tampered source / tampered overlay / wrong `parent_identity` / missing `meta/overlay` under `verify_links=True` | Class 1 | 100% fail-closed (`OverlayLinkError` in Py, error in Go) | Any silent load |
| Conflicting overlay channel under default `allow_override=False` | Class 1 | 100% fail-closed (`OverlayConflictError`); succeeds iff `allow_override=True` | Silent overwrite |
| Unknown lane name in `lanes=` | Class 1 | 100% fail-closed (`ValueError` / Go error) | Silent ignore |
| Overlay disk size vs derived-only tensors (206 `pusht` overlays) | Class 3 | `<= 1.05×` derived payload + meta overhead; `>= 3.0×` smaller than full-copy `D1`+derived (`>= 20×` smaller on `D3-syn-480p`) | Duplicated raw obs or bloat `> 1.05×` |
| Lane-selective read `lanes=["residual"]` on 206 `pusht` overlays vs full overlay load | Class 3 | `>= 2.0×` faster wall-clock (90% CI LB `>= 2.0×`) AND `<= 25%` payload bytes read | `< 2.0×` speedup or reads unselected blocks |
| Lane-selective read `lanes=["action"]` on `D3-syn-480p` vs full load | Class 3 | `>= 10.0×` faster AND `<= 1.0%` bytes read | `< 10×` speedup or reads video bytes |
| `verify_links=True` vs `verify_links=False` latency | Informational | Both measured and reported honestly with 90% CIs (SHA-256 verification cost explicitly disclosed) | Unreported |

---

### Suite B4 — `.wpack` Packed Dataset Bundles & Real Local HTTP Range-GET
**Datasets:** `D6-pack-1000` (1,000 episodes) + `pusht.wpack` (206 episodes from `D1-pusht-real`), served over real local Python `http.server` implementing RFC 7233 `Range: bytes=A-B` (`206 Partial Content`) with exact request-count and byte-count telemetry.

| Metric | Class | Frozen Threshold (PASS / KEEP) | DROP / FAIL Condition |
|---|---|---|---|
| `pack` -> `unpack` round-trip bit-exactness (100% of episodes) | Class 1 | `sha256(unpacked) == sha256(original)` on 100% of episodes; duplicate `episode_id` rejected | Any byte mismatch |
| 1,000-episode index enumeration (`WPackReader.episode_ids()`) vs opening 1,000 loose `.wshard` files | Class 3 | `>= 5.0×` faster (90% CI LB `>= 5.0×`) | `< 5.0×` |
| HTTP Range-GET startup on `pusht.wpack` (open + load `meta/pack_index`) | Class 1/3 | `<= 2` HTTP Range-GET requests; transfers ONLY `[0,112)` + `meta/pack_index` (`< 1%` of 32 MB pack) | Downloads full pack or `> 2` RTTs |
| HTTP Range-GET single-channel read (`channels=["ctrl"]`, `lanes=["action"]`) from 1 episode inside `pusht.wpack` | Class 1/3 | `<= 3` HTTP requests per episode (target: `2`); bytes transferred `<= 1.05 × (header_bytes + meta_bytes + target_block_bytes)` (`< 0.5%` of total pack size) | `> 3` requests OR `> 0.5%` pack bytes read |
| HTTP Range-GET random single video frame (`wpack.read_video_frames(ep, cam, [idx])`) from video-encoded `pusht-video.wpack` | Class 1/3 | `<= 3` HTTP requests; bytes transferred `<= 1.10 × (header_bytes + meta_bytes + index_bytes + enclosing_gop_bytes)` | Downloads full video block |

---

### Suite B5 — Fair Apples-to-Apples Container Benchmarks (Remediation of Existing Suite)
**Datasets:** `D3-syn-480p` (video + proprio) and `D1-pusht-real` single episode + `T=1000` uniform state/action workload (fixing every flaw in §1).

| Comparison | Controls Matched | Class | Frozen Acceptance Gate |
|---|---|---|---|
| State+Action selective read: WShard (`lanes=["signal","action"], channels=["joint_pos","ctrl"]`) vs Parquet (`columns=[...]`, Arrow `.to_numpy()`, NO `.to_pydict()`) | Same data, same columns, numpy output on both | Class 3 | Honest ratio reported with 90% CI (no artificial handicap on Parquet); WShard `<= 1.5×` of Parquet lean state-only read AND `>= 1.5×` faster than full-file read |
| Full multimodal robotics episode storage: WShard-video (`h264 crf=23`) vs LeRobot-style Parquet + MP4 (`h264 crf=23`) vs NPZ-deflate vs HDF5-gzip4 | Identical encoder params (`crf=23, gop=30`) for WShard-video & MP4; matched `fsync=True` AND `fsync=False` tables reported separately | Class 3 | WShard-video file size within `1.05×` of Parquet+MP4 combined size (single-file overhead `<= 5%`), while `>= 4×` smaller than NPZ/HDF5 raw tensors |
| Go `CreateWShard` (sealed, canonical JSON, `time/ticks`) across NONE / ZSTD / LZ4 | All three modes write valid verified sealed `.wshard` files; `os.Remove` excluded from timer | Class 1/3 | 100% of benchmarked Go outputs pass `VerifyIdentity`; no regression `> 10%` vs v0.1 `BenchmarkReadNone` |
| Streaming `WShardStreamWriter` (`T=10,000`, `tracemalloc` OFF during timing, ON in separate memory pass) | Warmup + `N=10` runs | Class 3 | Per-step `write_timestep()` **p99 `<= 100 µs`** (1 kHz control loop headroom `>= 10×`); peak memory reported separately |
| Many-files index scan (1,000 eps): WShard `.wpack` vs WShard loose vs NPZ `ZipFile.namelist()` | Independent timers, warmup + `N=10` runs | Class 3 | Honest 3-way table with 90% CIs; `.wpack` strictly fastest |

---

### Suite B6 — `wshard qa` Calibration & Throughput
**Datasets:** `D1-pusht-real` (206 clean real episodes — *perfect control*) + `D7-qa-faults` (20 clean + 8 fault-injected — *garbage control*).

| Metric | Class | Frozen Threshold (PASS / KEEP) | DROP / FAIL Condition |
|---|---|---|---|
| Perfect control (`D1-pusht-real`, 206 real episodes) | Class 1 | **0 / 206** false quarantines (`FAIL` count == 0; warnings allowed and documented) | `>= 1` false quarantine on clean `pusht` |
| Clean synthetic control (`D7-qa-faults` 20 clean eps) | Class 1 | **0 / 20** false quarantines | `>= 1` false quarantine |
| Garbage control (`D7-qa-faults` 8 fault-injected eps: tamper, NaN, 15 frozen frames, 50-sigma spike, neg dt, 4× gap, exact dup, near dup) | Class 1 | **8 / 8 (100%)** detected in report (`7/7` hard faults quarantined + near-dup flagged as `WARN`, or `8/8` quarantined under `--fail-on-near-dup`) | Any missed injected fault |
| Full QA throughput on `D1-pusht-real` (206 eps, 32.3 MB) | Class 3 | 90% CI UB of median wall-clock `<= 5.0 s` | `> 5.0 s` |

---

### Suite B7 — Robotics Bridges (ALOHA HDF5, MCAP, Hardened LeRobot)
**Datasets:** Synthetic ALOHA HDF5 (uncompressed + compressed JPEG) + synthetic multi-demo robomimic HDF5 + synthetic 3-topic multi-rate MCAP + `D1-pusht-real` + synthetic `uint16` depth LeRobot dataset.

| Metric | Class | Frozen Threshold (PASS / KEEP) | DROP / FAIL Condition |
|---|---|---|---|
| ALOHA + robomimic HDF5 -> WShard tensor round-trip + `verify_identity` | Class 1 | `0` mismatches (`np.array_equal`), `verify_identity` PASS, `Provenance` populated | Any value diff or unsealed output |
| Multi-rate MCAP -> WShard round-trip + `verify_identity` | Class 1 | Exact per-topic `int64` timestamps & payloads; `event/*` intact; `verify_identity` PASS | Any timestamp/value diff |
| Hardened `wshard.lerobot`: `uint16` depth round-trip + `ep.timebase.tick_hz == meta.fps` | Class 1 | Exact `uint16` preservation; `tick_hz == meta.fps` (e.g. `10.0` on `pusht`) | KeyError, cast loss, or hardcoded `30.0` |
| Hardened `wshard.lerobot`: bounded-MB LRU cache (`cache_max_mb=8`) under 1,000 random reads across 206 `pusht` eps | Class 1 | Peak tracked cache bytes strictly `<= 8 MiB` (0 leaks across reader instances); 0 value mismatches vs uncached read | Exceeds `8 MiB` bound or value mismatch |

---

## 5. Receipt Format & Drop-with-Numbers Ledger (Mandatory for Hour 3)

Every Hour 3 benchmark run MUST emit a machine-readable JSON receipt under `bench/receipts/v02_<suite>_<timestamp>.json` containing:
- `git_sha`, `prereg_sha256` (SHA-256 of this file), `cpu_model`, `python_version`, `go_version`, `package_versions` (`pyarrow`, `av`, `h5py`, `mcap`, `zstandard`, `lz4`), `seed`, `warmup_runs`, `timed_runs`, raw per-run samples, computed `median`, `p95`, `ci90_low`, `ci90_high`, and explicit `verdict` (`PASS` / `FAIL` / `FLAT` / `SKIP`).

Every published summary report MUST include a **Kept / Not-Kept Ledger** in Elpis style (drops carry numbers, e.g. `"ZSTD on H.264 bitstream: −0.3% size, +48 ms write → DROPPED"`), cite exact receipt paths for every number, and end with `## SUMMARY`.

---

## SUMMARY

- **Flaws eliminated:** Documented and locked fixes for every fairness/methodology defect across `bench_parquet.py` (`.to_pydict()` RGB artifact, noise mismatch, fsync asymmetry), `bench_go_test.go` (unsealed `writeEpisodeComp`, timed `os.Remove`), `bench_streaming.py` (`tracemalloc` inside timed loop), `bench_python.py` (`fsync`/LZ4-level asymmetry), and `bench_dataset.py` (missing NPZ index baseline, interleaved timers, `RUNS=1`).
- **Verdict discipline:** 3-class tolerance-gated system (Class 1 bit-exact/security, Class 2 analytical bounds, Class 3 lossy video PSNR/SSIM & 90% paired bootstrap CIs with Elpis `±1%` flat band and mandatory perfect/floor/garbage controls).
- **Frozen gates:** 7 preregistered suites (`B1`–`B7`) covering video compression & GOP seek, leak-proof multi-rate alignment, derived overlays & lane reads, `.wpack` + real local HTTP Range-GET, fair container comparisons, `wshard qa` calibration on real `pusht-wshard` + injected faults, and robotics bridges.
