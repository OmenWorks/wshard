# Why Not LeRobot?

[LeRobot](https://github.com/huggingface/lerobot) is Hugging Face's robotics dataset and policy-training library. It is the best current tool for publishing and sharing robotics datasets on the Hugging Face Hub. W-SHARD and LeRobot operate at different layers of the stack, and W-SHARD ships a tested bidirectional bridge (`wshard.lerobot`) so teams can use both together.

---

## LeRobot strengths

- **Hugging Face Hub publishing & discovery.** `push_to_hub()`, dataset cards, Hub commit versioning, and browser-based Hub dataset previews work out of the box.
- **Large community corpus.** Dozens of real-robot and simulated datasets are already hosted on the Hub in LeRobot format, ready to download and train on immediately.
- **Integrated policy & training ecosystem.** Standard `LeRobotDataset` / `datasets` interfaces plug directly into ACT, Diffusion Policy, TDMPC, and π0 training scripts in the HF ecosystem.

---

## Different primary unit, complementary workflows

**LeRobot's unit is a Hub-hosted dataset repository.** Thousands of episodes are stored across chunked Parquet row tables (`data/chunk-*/file-*.parquet`), separate MP4 video files (`videos/chunk-*/*.mp4`), and `meta/` index tables.

**W-SHARD's unit is a cryptographically sealed episode (`.wshard`), optionally bundled into `.wpack`.** One `.wshard` file holds one complete episode — short-GOP camera video (`ContentTypeVideo = 0x0008`) + 32-byte-per-frame `WVID` seek index (`index/<cam>`), multi-rate asynchronous sensors (`time/<lane>/<ch>`), subtask/language spans (`event/*`), actions, rewards, and world-model `omen/*` / `uncert/*` / `residual/*` lanes — sealed under a single canonical SHA-256 `meta/identity`. Derived passes attach as zero-duplication `meta/overlay` files, and finished corpora pack into 64-byte-aligned `.wpack` bundles (`role = 0x09`) for 2-RTT HTTP 206 / S3 Range-GET access across Python, Go, and TypeScript (`@wshard/core`).

---

## Video, columnar selective reads, and single-file sealing (measured)

All numbers below come from preregistered Robotics v0.2 suites ([`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md), machine-readable receipt [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json)) on AMD Ryzen 7 7700X (Python 3.12.15, PyAV 19.0.2 `libx264` / `SVT-AV1 4.2.0`, PyArrow 26.0.1):

### 1. Camera video storage & O(1) GOP random access (Suite B1 & B5)

In Robotics v0.2, W-SHARD stores short-GOP H.264, AV1, or MJPEG bitstreams uncompressed inside `signal/<cam>` (`ContentTypeVideo = 0x0008`) paired with a fixed-stride `16 + 32×N` byte binary frame index (`index/<cam>`, `WVID` v1), eliminating any multi-file MP4+Parquet drift while matching or beating split-file sizes:

| Workload | W-SHARD v0.2 (`ContentTypeVideo`) | LeRobot / Parquet + Video | Notes & Receipt |
|---|---|---|---|
| **Real PushT (`206` eps, `25,650` frames, `96×96`)** | **`4.91 MiB` (`5.14 MB`)** (`h264 crf=23, gop=30`, PSNR `40.04 dB`, SSIM `0.9905`) | **`7.68 MB`** (native LeRobot Parquet + AV1) | **`0.64×`** of LeRobot size (`6.28×` smaller than v0.1 raw zstd `30.83 MiB`), sealed in 1 file/ep ([`RESULTS_V02.md` B1](../bench/RESULTS_V02.md)) |
| **Multimodal 480p (`300×480×640×3` + 14-DoF proprio/ctrl)** | **`466,656 B`** (`fsync=True` write `278.0 ms`) | **`466,751 B`** (`Parquet + MP4 h264 crf=23, gop=30`, `fsync=True` write `245.1 ms`) | **`0.9998×`** size parity with zero external MP4 sidecars ([`RESULTS_V02.md` B5](../bench/RESULTS_V02.md)) |
| **Random single-frame seek (`480p`, `gop=30`)** | **`1.89 ms`** median (`90% CI [1.76, 2.28] ms`) | Long-GOP MP4 (`gop=250`) seeks at `11.72 ms` (`5.32×` slower) | **`46.8×` faster** than full decode (`88.68 ms`), reading exact `1.000×` enclosing-GOP bytes ([`RESULTS_V02.md` B1](../bench/RESULTS_V02.md)) |

### 2. Fair low-dimensional selective read vs Parquet Arrow `.to_numpy()` (Suite B5)

Parquet excels at SQL/columnar analytics over scalar columns, whereas W-SHARD stores contiguous aligned N-D tensors indexed by `xxHash64` block hashes. Comparing matched `joint_pos` + `ctrl` (`T=1000`) projection using Arrow's fast columnar `.to_numpy()` path (`columns=[...]`, no `.to_pydict()` overhead) against `load_wshard(lanes=["signal", "action"], channels=["joint_pos", "ctrl"])`:

| Path (`T=1000`, `joint_pos f32[7]` + `ctrl f32[7]`) | Median Latency | 90% Bootstrap CI | Receipt |
|---|---|---|---|
| **W-SHARD selective read (`lanes=` + `channels=`)** | **`0.139 ms`** | `[0.135, 0.141] ms` | [`v02_results.json` B5](../bench/receipts/v02_results.json) |
| **Parquet lean state-only (`columns=[...]`, Arrow `.to_numpy()`)** | **`0.580 ms`** | `[0.573, 0.596] ms` | [`v02_results.json` B5](../bench/receipts/v02_results.json) |
| **W-SHARD full multimodal episode load** | `33.60 ms` | `[33.53, 33.71] ms` | [`v02_results.json` B5](../bench/receipts/v02_results.json) |

W-SHARD's pre-seek index filter reads **`4.16×` faster** (`0.24×` latency) than Parquet columnar projection and **`232×` faster** than full-episode loading, because it seeks directly to `(data_offset, disk_size)` and maps contiguous little-endian tensor buffers without reconstructing scalar columns.

> **Honest GPU training caveat:** On local NVMe SSD with small `96×96` episodes (`pusht`), PyTorch dataloading is **~0.7% of GPU step time** (`0.001 s` data vs `0.139 s` model update). Sub-millisecond local container read differences do not speed up GPU training; W-SHARD's practical wins over Parquet+MP4 folders are single-file cryptographic sealing, short-GOP random video seeks, leak-proof multi-rate sensor alignment (`ep.align()`), zero-duplication derived overlays (`4.47×`–`11,870×` smaller), `.wpack` 2-RTT HTTP 206 Range-GET streaming (`0.033%` startup bytes), and automated `wshard qa`.

---

## Bridging the two (`wshard.lerobot`)

W-SHARD ships a hardened bidirectional bridge in `py/wshard/lerobot.py` (verified in Suite B7 of [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md)):

- **LeRobot → W-SHARD (`convert_dataset`):** Converts any `LeRobotDataset` into one cryptographically sealed `.wshard` file per episode (`out_root/wshard/episode_%06d.wshard` + `out_root/meta/`), supporting all **13 W-SHARD dtypes** (including `uint16` depth maps and `bfloat16`), preserving real `meta.fps` in `ep.timebase`, chaining episode provenance (`prev_identity`), and optionally encoding RGB cameras as short-GOP `ContentTypeVideo` blocks (`video_codec="h264" | "av1" | "mjpeg"`).
- **W-SHARD → LeRobot (`WShardDatasetReader`):** Serves sealed `.wshard` episodes directly through LeRobot's dataset reader interface (or standalone without `lerobot`/`pandas` installed via `load_local_lerobot_meta`), automatically decoding `ContentTypeVideo` frames via minimal enclosing GOPs and enforcing a strict per-instance byte-capped LRU cache (`cache_max_mb`, default `512 MiB`; verified at `7.998 MiB <= 8.000 MiB` peak across 1,000 random PushT reads with `0` cross-instance leaks).

```python
from wshard.lerobot import WShardDatasetReader, convert_dataset

# 1. Convert a Hub or local LeRobot dataset into sealed single-file episodes
convert_dataset(
    "lerobot/pusht",
    out_root="pusht_wshard/",
    video_codec="h264",
    gop_size=30,
    crf=23,
)

# 2. Read random frames back with bounded-MB LRU caching & minimal-GOP video decode
reader = WShardDatasetReader(root="pusht_wshard/", cache_max_mb=256)
sample = reader[0]
```

---

## When to pick LeRobot instead

1. **You are publishing a community dataset on the Hugging Face Hub.** LeRobot's Hub workflow (`push_to_hub`, dataset cards, Hub viewer, commit-hash dataset pinning) is purpose-built for public distribution; W-SHARD has no Hub upload client.
2. **You are consuming existing Hub datasets with standard single-rate policies.** If a dataset is already in LeRobot format on the Hub and you do not need sealed per-episode provenance, asynchronous multi-rate `align()`, world-model overlay shards, Go/TypeScript runtime access, or `.wpack` Range-GET bundles, training directly on `LeRobotDataset` avoids a conversion step.
3. **Your entire stack is standardized on HF `datasets` / Arrow tables.** Parquet integrates natively with DuckDB, Polars, and Hugging Face Hub viewers without an adapter.

---

## SUMMARY

- **Use LeRobot** for Hugging Face Hub dataset hosting, community distribution, and turnkey HF policy training.
- **Use W-SHARD** (alone or paired via `wshard.lerobot`) when you need single-file sealed episodes (`meta/identity`), short-GOP keyframe-indexed video (`4.91 MiB` on 206 PushT episodes vs `7.68 MB` LeRobot; `1.89 ms` 480p random seek), causal multi-rate sensor alignment, zero-duplication `meta/overlay` world-model/annotation shards, `.wpack` 2-RTT HTTP 206 Range-GET bundles, `wshard qa` quarantine gates, or zero-CGO Go and browser TypeScript (`@wshard/core`) access.
