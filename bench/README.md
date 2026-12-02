# W-SHARD Benchmarks (v0.1 Remediated + Robotics v0.2 Preregistered Suite)

Fair, reproducible write/read/seek/streaming/scaling benchmarks for W-SHARD, remediated under **Verdict Gates v2** and **Tolerance Doctrine**:
- **Preregistration & frozen thresholds:** [PREREGISTERED_BENCHMARKS.md](./PREREGISTERED_BENCHMARKS.md)
- **Full Robotics v0.2 (`B1`–`B7`) report & Kept/Not-Kept Ledger:** [RESULTS_V02.md](./RESULTS_V02.md)
- **Machine-readable JSON receipts:** [receipts/v02_results.json](./receipts/v02_results.json)

## Honest Positioning

Per `/home/omen/wsrl-lab/PHASE2.md` and `PHASE3.md`:
- On local NVMe SSD with small 96×96 episodes (`pusht`), PyTorch dataloading is **~0.7% of GPU step time** (`0.001 s` data vs `0.139 s` model update). W-SHARD does **not** claim fabricated GPU training-throughput speedups from local container decode speed.
- What W-SHARD provides over multi-file or unsealed containers is **single-file cryptographic sealing (`meta/identity`)**, **short-GOP random-access video blocks (`ContentTypeVideo` + `WVID`)**, **causal leak-proof multi-rate alignment (`ep.align()`)**, **zero-duplication cryptographically-linked derived overlays (`meta/overlay` + `lanes=`)**, **`.wpack` 2-RTT HTTP/S3 Range-GET dataset bundles**, and **calibrated data-hygiene QA (`wshard qa`)**.

## How to Run (Memory-Capped Recommended)

```bash
# Full Robotics v0.2 Preregistered Suite (B1-B7 -> emits JSON receipts under bench/receipts/)
# Wrapped in Linux cgroup v2 hard cap (3 GiB RAM, 512 MiB swap) + in-process RSS guard + NVMe scratch:
systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=512M \
  env WSHARD_BENCH_SCRATCH=/tmp/wshard-bench-scratch \
      WSHARD_BENCH_MAX_MEM_MB=2800 \
      OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=py \
      python bench/bench_robotics_v02.py

# Fair Python Container Benchmark (WShard vs NPZ vs HDF5, matched fsync=True & fsync=False)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=py python bench/bench_python.py

# Fair Parquet + MP4 vs WShard-Video & Arrow .to_numpy() Columnar Projection
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=py python bench/bench_parquet.py

# Real-Time Streaming Writer (tracemalloc OFF during timing, ON in isolated memory pass)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=py python bench/bench_streaming.py

# 1,000-Episode Dataset Scaling (.wpack local mmap + HTTP 206 Range-GET vs loose .wshard vs NPZ)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=py python bench/bench_dataset.py

# Go Sealed Benchmarks (CreateWShardWithOptions, VerifyIdentity check, typed & low-level partial reads)
cd bench && GOCACHE=/tmp/go-build-cache go test -v -bench=. -benchmem -benchtime=250ms ./...
```

---

## Remediated Baseline Results (AMD Ryzen 7 7700X, Fedora Linux, Python 3.12, Go 1.25)

### 1. Python Single-Episode Container Comparison (`bench/bench_python.py`)

Workload: `T=1000` steps (`joint_pos f32[7]`, `rgb u8[84,84,3]` ±2 LSB structured scene, `ctrl f32[7]`, `reward f32`, `done bool`; `20.25 MB` raw). Warmup `W=3`, `N=10` timed runs, 90% bootstrap CIs. Both `fsync=True` and `fsync=False` write paths are matched across all containers, and LZ4 `fast` (`CompressionLevel.FASTEST`) is separated from `hc9` (`CompressionLevel.DEFAULT`).

| Config | Write (`fsync=True`) | Write (`fsync=False`) | Read (med [90% CI]) | File Size | Ratio |
|--------|----------------------|-----------------------|---------------------|-----------|-------|
| `wshard-none` | 45.9 ms | 44.9 ms | 4.69 [4.63, 4.78] ms | 20.25 MB | 1.00× |
| `wshard-zstd` | 155.8 ms | 153.8 ms | 54.07 [53.94, 54.83] ms | 10.29 MB | 1.97× |
| `wshard-lz4-fast` | 76.4 ms | 69.3 ms | 36.56 [36.41, 36.80] ms | 17.73 MB | 1.14× |
| `wshard-lz4-hc9` | 395.0 ms | 386.4 ms | 32.70 [32.40, 34.91] ms | 11.93 MB | 1.70× |
| `npz-none` | 13.9 ms | 13.3 ms | 8.49 [8.06, 8.81] ms | 20.25 MB | 1.00× |
| `npz-deflate` | 567.1 ms | 563.2 ms | 56.64 [56.50, 56.88] ms | 9.10 MB | 2.23× |
| `hdf5-none` | 8.3 ms | 8.5 ms | 3.33 [3.23, 3.39] ms | 20.25 MB | 1.00× |
| `hdf5-gzip4` | 251.4 ms | 250.4 ms | 103.72 [101.80, 105.07] ms | 9.71 MB | 2.08× |

#### Partial-Block Read (`action/ctrl` `float32[1000, 7]` from ~50 MB Multimodal Episode)

All three paths return `np.ndarray` directly (`np.array_equal` verified):

| Format | File Size | Median | 90% Bootstrap CI |
|--------|-----------|--------|------------------|
| WShard (`zstd`, `channels=['ctrl']`) | 24.63 MB | **107.9 µs** | [107.0, 110.2] µs |
| NPZ (`deflate`, lazy member) | 22.21 MB | 139.4 µs | [137.2, 141.0] µs |
| HDF5 (`gzip-4`, dataset read) | 21.64 MB | 246.6 µs | [243.2, 248.7] µs |

### 2. Go Sealed Benchmarks (`bench/bench_go_test.go`)

All compression modes (`CompressNone`, `CompressZstd`, `CompressLZ4`) use official `CreateWShardWithOptions` producing canonical sealed `.wshard` files verified by `TestBenchOutputsVerifyIdentity` (`os.Remove` excluded via `b.StopTimer()`):

| Benchmark | ns/op | MB/s | B/op | allocs/op |
|-----------|-------|------|------|-----------|
| `BenchmarkWriteNone` | 30,388,939 | 698.6 | 21,257,689 | 146 |
| `BenchmarkWriteZstd` | 170,770,810 | 124.3 | 79,605,808 | 181 |
| `BenchmarkWriteLz4` | 105,264,104 | 201.7 | 39,258,836 | 156 |
| `BenchmarkReadNone` | 4,983,142 | 4,260.2 | 21,254,560 | 197 |
| `BenchmarkReadZstd` | 50,383,305 | 421.4 | 77,726,488 | 221 |
| `BenchmarkReadLz4` | 10,850,368 | 1,956.5 | 38,958,740 | 200 |
| `BenchmarkOpenAndIndex` | 7,718 | — | 3,192 | 47 |
| `BenchmarkPartialReadCtrlTyped` (`OpenWShardWithOptions`) | 28,024 | — | 43,204 | 252 |
| `BenchmarkPartialReadCtrl` (`ReadEntryByName`) | 12,991 | — | 32,472 | 60 |

### 3. Fair Parquet + MP4 Comparison (`bench/bench_parquet.py`)

Eliminates the prior `.to_pydict()` / `large_binary` RGB artifact and compares Arrow `.to_numpy()` columnar projection directly against `load_wshard(channels=..., lanes=...)`:

| Path (`T=1000`, `joint_pos` + `ctrl`) | File Size | Median | 90% Bootstrap CI |
|---------------------------------------|-----------|--------|------------------|
| WShard `lanes=['signal','action']` (from 10.29 MB multimodal file) | 10.29 MB | **0.106 ms** | [0.098, 0.112] ms |
| Parquet `columns=[...]` + Arrow `.to_numpy()` (lean state-only file) | 58.6 KB | 0.416 ms | [0.394, 0.423] ms |
| WShard full episode load (incl. RGB) | 10.29 MB | 51.206 ms | [50.933, 51.374] ms |

### 4. Real-Time Streaming Writer (`bench/bench_streaming.py`)

`T=10,000` steps (`tracemalloc` strictly OFF during timed runs; isolated memory pass separate; `verify_identity` parity between streaming and batch verified):

| Metric | Median | 90% Bootstrap CI | Peak Mem |
|--------|--------|------------------|----------|
| `write_timestep()` p50 | **3.73 µs** | [3.72, 3.74] µs | — |
| `write_timestep()` p95 | **3.82 µs** | [3.80, 3.85] µs | — |
| `write_timestep()` p99 | **5.58 µs** | [5.37, 6.09] µs | — |
| `end_episode()` (seal + `fsync` + atomic rename) | 0.76 ms | [0.70, 0.81] ms | — |
| Streaming total (`10,000` steps) | 42.33 ms | [42.07, 42.58] ms | 0.95 MiB |
| Batch `save_wshard(NONE)` | 1.17 ms | [1.11, 1.19] ms | 1.98 MiB |

### 5. 1,000-Episode Dataset Scaling (`bench/bench_dataset.py`)

`1,000` episodes (`T=200`, 14-DoF `joint_pos` + `ctrl`), exact `np.array_equal` verified on all 1,000 episodes:

| Metric (`1,000` episodes) | WShard `.wpack` | WShard Loose (`.wshard`) | NPZ (`ZipFile.namelist`) |
|---------------------------|-----------------|--------------------------|--------------------------|
| Total disk size | 22.42 MB | 22.30 MB | 21.31 MB |
| Metadata/index enumeration (`episode_ids`) | **2.44 ms** | 40.55 ms (7.85 ms raw header) | 16.94 ms |
| Sequential full read (`1,000` eps) | **79.2 ms** | 82.8 ms | 204.3 ms |
| HTTP 206 Range-GET startup / 1-ep `ctrl` | **2 reqs** (49.3 KB) / **2 reqs** (11.8 KB, `0.05%` of pack) | N/A (1,000 objects) | N/A |

---

## SUMMARY

- All 5 legacy benchmark scripts (`bench_parquet.py`, `bench_go_test.go`, `bench_streaming.py`, `bench_python.py`, `bench_dataset.py`) have been remediated to enforce matched `fsync` policies, Arrow `.to_numpy()` columnar projection, `tracemalloc`-free timing passes, sealed Go `CreateWShardWithOptions` outputs, and 90% bootstrap CIs.
- Deleted TypeScript writer benchmark references (`bench_node.ts`) have been removed (`@wshard/core` is a read-only browser/Node reader).
- See [RESULTS_V02.md](./RESULTS_V02.md) and [receipts/v02_results.json](./receipts/v02_results.json) for full Robotics v0.2 (`B1`–`B7`) results.
