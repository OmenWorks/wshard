# Why Not HDF5?

HDF5 is the most widely deployed hierarchical array container in scientific computing and robotics teleoperation (including ALOHA/ACT and robomimic), and it remains the right tool for a large class of workloads. This document explains where HDF5 excels, where its trade-offs land for sealed robotics/world-model episodes, how `wshard.aloha` bridges existing HDF5 datasets, and when you should pick HDF5 instead.

---

## HDF5 strengths

HDF5 has 25+ years of production use, and its strengths are real:

- **Broad scientific ecosystem.** `h5py`, C/C++, MATLAB, Julia, R, IDL, and Fortran all have mature bindings.
- **Rich hierarchical data model.** Arbitrary nested groups, compound struct dtypes, dimension scales, attributes, and cross-file virtual datasets (VDS).
- **Arbitrary N-D chunking.** Per-dataset N-dimensional chunk shapes and filter pipelines (`gzip`, `lzf`, `szip`, plugins) allow sub-array slicing along arbitrary spatial or temporal axes.
- **Coordinated parallel MPI writes (`HDF5-mpio`) & SWMR.** Multi-node parallel writes and Single-Writer/Multiple-Reader live file tailing are genuine capabilities W-SHARD does not target.

---

## Where HDF5 trade-offs bite in robotics & world-model pipelines

1. **Depends on `libhdf5` (CGo / native C binary).** The HDF5 specification spans over 1,000 pages; in practice every language binding wraps The HDF Group's C library. Pure-Go edge daemons and zero-install browser tools cannot read general HDF5 files without CGo or heavy Emscripten builds. W-SHARD's container header (64 B) and index (48 B/block) have independent zero-CGO **Go**, **Python**, and browser **TypeScript** (`@wshard/core`) implementations.
2. **No native keyframe-indexed video codec.** Storing raw camera tensors with HDF5 `gzip-4` inflates a single 10-second 480p episode to `154.3 MB` (`331×` larger than H.264; see table below). Robotics labs (`Mobile ALOHA`) work around this by stuffing variable-length JPEG byte buffers into HDF5 datasets with custom `compress=True` / `compress_len` conventions. W-SHARD standardizes uncompressed short-GOP H.264/AV1/MJPEG bitstreams (`ContentTypeVideo = 0x0008`) paired with a 32-byte-per-frame `WVID` seek index (`index/<cam>`) in the base spec.
3. **Crash fragility & superblock overhead on small episodes.** An interrupted non-journaled HDF5 writer can leave a corrupted B-tree/heap, and an empty HDF5 file carries ~99 KB of superblock/B-tree overhead. W-SHARD's `WShardStreamWriter` writes to `.partial` and publishes via `fsync` + atomic `rename()` only after sealing `meta/identity`, with <400 B of container overhead on tiny episodes.
4. **No cryptographic content seal or fail-closed derived overlays.** HDF5's Fletcher32 filter checksums stored chunks against bit-rot, and Virtual Datasets link external files by path without verifying cryptographic hashes. W-SHARD seals every block's uncompressed SHA-256 into canonical `meta/identity` (invariant across `none`/`zstd`/`lz4`) and verifies derived `meta/overlay` shards fail-closed (`verify_links=True`) against `parent_identity`.
5. **Cloud Range-GET B-tree chatter.** Reading one channel of one episode from HDF5 over S3/HTTP requires traversing B-tree/object-header pointers across multiple round-trips. W-SHARD `.wpack` bundles (`role = 0x09`) pin `meta/pack_index` at Entry 0 so remote readers open a corpus in **2 HTTP 206 Range-GETs** and fetch a single channel or video GOP in **2–3 Range-GETs**.

---

## Performance comparison (measured, receipt-backed)

All benchmarks were run on AMD Ryzen 7 7700X (Fedora Linux, Python 3.12.15, `h5py` 3.16.0, `PyAV` 19.0.2, `zstandard` 0.25.0) with warmup runs, matched `fsync` policies, and 90% bootstrap CIs ([`bench/README.md`](../bench/README.md), [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md), [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json)):

### 1. Multimodal 480p robotics episode (`300×480×640×3` camera + 14-DoF proprio & actions, Suite B5)

| Format | On-Disk Size | Write (`fsync=True`) | Write (`fsync=False`) | Random 1-Frame Seek |
|---|---|---|---|---|
| **W-SHARD v0.2 (`ContentTypeVideo`, `h264 crf=23, gop=30`)** | **`466,656 B` (`0.445 MiB`)** | **`278.0 ms`** | **`270.1 ms`** | **`1.89 ms`** (`[1.76, 2.28] ms`) |
| **HDF5 (`gzip-4` raw tensor)** | `154.3 MB` (`330.6×` larger) | `3,689 ms` | `3,576 ms` | Chunk-decompress bound |

### 2. Matched raw-tensor episode (`T=1000`, `joint_pos` + `84×84×3` RGB + `ctrl` + `reward` + `done`, `20.25 MB` raw)

From [`bench/bench_python.py`](../bench/README.md) (matched `fsync` on both formats):

| Config | Write (`fsync=True`) | Write (`fsync=False`) | Read Median `[90% CI]` | File Size | Ratio |
|---|---|---|---|---|---|
| `wshard-none` | 45.9 ms | 44.9 ms | 4.69 `[4.63, 4.78]` ms | 20.25 MB | 1.00× |
| `hdf5-none` | **8.3 ms** | **8.5 ms** | **3.33 `[3.23, 3.39]` ms** | 20.25 MB | 1.00× |
| `wshard-zstd` | **155.8 ms** | **153.8 ms** | **54.07 `[53.94, 54.83]` ms** | 10.29 MB | 1.97× |
| `hdf5-gzip4` | 251.4 ms | 250.4 ms | 103.72 `[101.80, 105.07]` ms | 9.71 MB | 2.08× |

Note the honest trade-off: on **uncompressed** raw arrays, `h5py`'s C path writes and reads faster (`8.3 ms` / `3.33 ms` vs `45.9 ms` / `4.69 ms`) because W-SHARD computes hardware CRC32C and SHA-256 `meta/identity` over every block to seal the episode. Once compression is enabled, **`wshard-zstd` writes `1.61×` faster and reads `1.92×` faster than `hdf5-gzip4`** at comparable size.

### 3. Partial-block channel read (`action/ctrl` `float32[1000, 7]` from ~50 MB multimodal file)

| Format | File Size | Median Latency | 90% Bootstrap CI |
|---|---|---|---|
| **W-SHARD (`zstd`, `channels=["ctrl"]`)** | 24.63 MB | **`107.9 µs`** | `[107.0, 110.2] µs` |
| **HDF5 (`gzip-4`, dataset read)** | 21.64 MB | `246.6 µs` | `[243.2, 248.7] µs` |

W-SHARD's flat front-of-file `xxHash64` index reads a single action channel **`2.29×` faster** than HDF5 B-tree + object-header lookup (`0.075 ms` on 480p video episodes, `7,769×` faster than full load).

---

## Importing ALOHA / ACT & robomimic HDF5 (`wshard.aloha`)

If your robot teleoperation rig already records ALOHA/ACT (`/observations/qpos`, `/observations/images/<cam>`, `/action`) or robomimic (`/data/demo_*`) HDF5 files, W-SHARD converts them directly into sealed `.wshard` episodes (verified in Suite B7 of [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md)):

- **Auto-detects layout** (`layout="auto" | "aloha" | "robomimic"`).
- **Zero-recompression MJPEG passthrough:** Mobile-ALOHA compressed JPEG camera datasets (`compress=True`, variable-length or `compress_len`-padded) pass straight into `ContentTypeVideo` (`video_codec="mjpeg"`) + `WVID` `index/<cam>` without decoding and re-encoding JPEG pixels, or transcode cleanly to short-GOP `"h264"` / `"av1"`.
- **Seals provenance & language tasks:** Preserves `/timestamps` (`time/timestamps_ns`), converts `attrs["task"]` / `/language_raw` into canonical `event/language` (`wshard.event.v1`), and records `source_sha256` of the original `.hdf5` in `meta/provenance` before sealing `meta/identity`.

```python
import h5py
import numpy as np
from wshard import aloha_hdf5_to_wshard, verify_identity

with h5py.File("episode_0.hdf5", "w") as f:
    f.attrs["task"] = "insert_peg"
    obs = f.create_group("observations")
    obs.create_dataset("qpos", data=np.zeros((20, 14), dtype=np.float32))
    imgs = obs.create_group("images")
    imgs.create_dataset("cam_high", data=np.zeros((20, 64, 64, 3), dtype=np.uint8))
    f.create_dataset("action", data=np.zeros((20, 14), dtype=np.float32))

# Converts single ALOHA episode (or directory of robomimic demo_*.wshard files)
written = aloha_hdf5_to_wshard(
    "episode_0.hdf5",
    "episode_0.wshard",
    fps=50.0,
    video_codec="h264",   # or "mjpeg" for zero-recompression ALOHA JPEG passthrough
    gop_size=10,
)
digest = verify_identity(written[0])
```

---

## When to pick HDF5 instead

1. **You need coordinated parallel MPI writes (`HDF5-mpio`) or live SWMR reader tailing.** W-SHARD is single-writer, publish-once per episode/chunk by design.
2. **You slice large N-D scientific volumes across arbitrary spatial blocks.** W-SHARD indexes whole channels (and temporal video GOPs via `WVID`), not 3-D/4-D spatial sub-cubes.
3. **Your data relies on compound C-struct dtypes or MATLAB / Julia / Fortran tooling.** HDF5 is universally supported across legacy scientific stacks where W-SHARD has no native reader.

---

## SUMMARY

- **Keep HDF5** for multi-node MPI writes, arbitrary N-D spatial chunk slicing, compound scientific structs, and MATLAB/Julia/Fortran interoperability.
- **Use W-SHARD** (or import existing teleop logs via `aloha_hdf5_to_wshard`) when you want single-file cryptographic `meta/identity` seals, native short-GOP `ContentTypeVideo` + `WVID` camera indexing (`331×` smaller than `hdf5-gzip4` on 480p video), zero-duplication `meta/overlay` world-model/annotation shards, `.wpack` 2-RTT HTTP 206 Range-GET bundles, and zero-CGO Go / browser TypeScript readers.
