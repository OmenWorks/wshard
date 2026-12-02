# W-SHARD Deep Dive

## Table of Contents

1. [What W-SHARD Is](#1-what-w-shard-is)
2. [The Binary Format — Byte by Byte](#2-the-binary-format--byte-by-byte)
3. [Robotics v0.2 Architecture & Design Choices](#3-robotics-v02-architecture--design-choices)
4. [Cross-Language Interop — One Format, Three Runtimes](#4-cross-language-interop--one-format-three-runtimes)
5. [DeepData Bridge — Similarity Search Over Episodes](#5-deepdata-bridge--similarity-search-over-episodes)

---

## 1. What W-SHARD Is

W-SHARD (World-Model & Robotics Episode Shard) is a binary file format and cross-language library for storing, sealing, aligning, and streaming trajectory episodes across robotics, reinforcement learning, and world-model pipelines.

A single `.wshard` file (`role = 0x05`) is a self-contained, tamper-evident episode: short-GOP camera video (`ContentTypeVideo = 0x0008`) with a binary keyframe/packet index (`WVID`), multi-rate asynchronous sensors (`time/<lane>/<ch>`), subtask/language intervals (`event/*`), actions, rewards, terminations/truncations, and world-model prediction (`omen/*`), uncertainty (`uncert/*`), and 1-bit residual (`residual/*`) lanes. Derived analyses attach without copying raw sensors via `meta/overlay` shards, and large datasets pack into 64-byte-aligned `.wpack` bundles (`role = 0x09`) for 2-RTT HTTP 206 / S3 Range-GET access.

### Not a database. Not a framework. A container format.

W-SHARD runs no server, requires no GPU, and imposes no training framework. Like Parquet for tabular columns or OpenEXR for multi-layer images, it does one narrow job: store sequential decision-making episodes cleanly across languages.

### The Episode as First-Class Citizen

```text
┌──────────────────────────────────────────────────────────────────────┐
│  episode_001.wshard  (Shard v2, role=0x05, 32/64B aligned, CRC32C)   │
│                                                                      │
│  meta/wshard      → {"endianness":"little","format":"W-SHARD",       │
│                      "residual_edges":"pad","version":"0.2"}         │
│  meta/episode     → {"episode_id":"ep_001","length_T":300,           │
│                      "timebase":{"tick_hz":30,"type":"ticks"}, …}    │
│  meta/channels    → {"channels":[{id, dtype, shape, video, …}]}      │
│  meta/provenance  → {"prev_identity":"…","run_id":"…","source":{…}}  │
│  meta/overlay     → (on derived overlays: parent_identity link)      │
│                                                                      │
│  signal/cam_front → ContentTypeVideo (0x0008): raw short-GOP H.264   │
│  index/cam_front  → WVID v1 frame/GOP index (16 + 32×N bytes)        │
│  signal/imu       → [2000, 6] float32   + time/signal/imu (int64 ns) │
│  signal/joint_pos → [300, 7]  float32                                │
│  action/ctrl      → [300, 7]  float32                                │
│  event/subtasks   → wshard.event.v1 canonical JSON intervals         │
│  reward / done / truncation → [300] float32 / bool / bool            │
│                                                                      │
│  omen/joint_pos/wm_v1          → [300, 7] float32  (predictions)     │
│  uncert/joint_pos/wm_v1/std    → [300, 7] float32  (uncertainty)     │
│  residual/joint_pos/sign2nddiff → 1-bit curvature bitmask            │
│                                                                      │
│  meta/identity    → LAST block: canonical SHA-256 leaf map -> 64-hex │
└──────────────────────────────────────────────────────────────────────┘
```

Each named block is independently addressable via `xxHash64` in the front-of-file index. A DataLoader requesting `lanes=["signal", "action"], channels=["joint_pos", "ctrl"]` seeks directly to those two blocks (`0.139 ms` median in [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md)), never reading or decoding camera video.

### What Ships Today

| Component | Language | Scope | Status |
|-----------|----------|-------|--------|
| `wshard` (`py/wshard/`) | Python | Full v0.1 & Robotics v0.2 reader/writer, `WVID` video, `align()`, overlays, `.wpack`, `wshard qa`, ALOHA/MCAP/LeRobot/Dreamer bridges | Beta (`0.2.0`) |
| `shard` (`go/shard/`) | Go | Zero-CGO full v0.1 & Robotics v0.2 reader/writer, `WVID`, multi-rate/events, overlays, `.wpack`, `-race` clean | Beta (`0.2.0`) |
| `@wshard/core` (`js/`) | TypeScript | Hardened read-only Node.js & browser reader (`WShardReader`, `verifyIdentity`, `parseVideoIndex`, Zstd WASM + LZ4) | Beta (`0.2.0`) |
| `viewer/` | TypeScript / HTML | Zero-install client-side episode inspector (WebCodecs/MJPEG/RGB video, synced multi-rate plots, seal verification) | Beta |
| `golden/` | Go generator | Reference `.wshard` corpus + `golden_hashes.json` verified across Go, Python, and TypeScript in CI | Verified |
| `deepdata_bridge.py` | Python | Optional vector-DB trajectory similarity search bridge | Experimental |

---

## 2. The Binary Format — Byte by Byte

W-SHARD builds on **Shard v2** (`magic = "SHRD"`, `version = 0x02`): single-episode and derived overlay files use `role = 0x05` (`ShardRoleWShard`), and multi-episode dataset bundles (`.wpack`) use `role = 0x09` (`ShardRoleWPack`). Full normative rules live in [FORMAT.md](FORMAT.md) and [ROBOTICS_V02_SPEC.md](ROBOTICS_V02_SPEC.md).

### File Layout (64-byte Header)

```text
Offset    Size    Content
────────────────────────────────────────────────
0x00      4       Magic: "SHRD" (0x53 0x48 0x52 0x44)
0x04      1       Version: 0x02
0x05      1       Role: 0x05 (.wshard episode/overlay) or 0x09 (.wpack bundle)
0x06      2       Flags (LE uint16: LittleEndian | HasChecksums | HasContentTypes …)
0x08      1       Alignment (0, 16, 32, or 64 bytes)
0x09      1       Compression default (0=none, 1=zstd, 2=lz4)
0x0A      2       Index entry size: 48 (LE uint16)
0x0C      4       Entry count (LE uint32, <= 10,000,000)
0x10      8       String table offset (LE uint64)
0x18      8       Data section offset (LE uint64)
0x20      8       Schema offset (LE uint64, 0 if absent)
0x28      8       Total file size (LE uint64; must match exact on-disk size)
0x30      16      Reserved (zeroed)
────────────────────────────────────────────────
0x40      N×48    Index entries
          var     String table (concatenated UTF-8 block names)
          pad     Alignment padding (0x00)
          var     Data blocks (each 32- or 64-byte aligned, non-overlapping)
```

### Index Entry (48 bytes)

```text
Offset    Size    Field
────────────────────────────────────
0x00      8       Name hash (xxHash64 of UTF-8 name, LE uint64)
0x08      4       Name offset into string table (LE uint32)
0x0C      2       Name length (LE uint16, > 0)
0x0E      2       Flags (LE uint16) — 0x0001 compressed, 0x0002 zstd, 0x0004 lz4, 0x0008 chunked
0x10      8       Data offset in file (absolute, LE uint64)
0x18      8       Disk size (compressed, LE uint64)
0x20      8       Original size (uncompressed, LE uint64)
0x28      4       CRC32C checksum of uncompressed bytes (Castagnoli, LE uint32)
0x2C      4       Reserved (LE uint32):
                    low  16 bits — ContentType (0x0000=unknown, 0x0001=tensor,
                                   0x0002=JSON, 0x0008=video bitstream, 0x000A=blob)
                    high 16 bits — tag bits
```

### Why Each Invariant Exists

- **O(1) front-of-file lookup.** Scanning a 50-block episode for `action/ctrl` compares 8-byte `xxHash64` integers inside `64 + 50×48 = 2,464` header+index bytes before touching the string table or unselected blocks.
- **Selective per-block compression — and uncompressed `ContentTypeVideo`.** Tensor and JSON blocks compress independently with Zstd or LZ4 (skipping blocks `< 64 B` or blocks that do not shrink). By contrast, **video bitstream blocks (`ContentTypeVideo = 0x0008`) and `WVID` `index/<cam>` blocks MUST be stored uncompressed (`NONE`)**: entropy-coded H.264/AV1/MJPEG shrinks by only ~2% under outer Zstd (`422.5 KB → 413.9 KB` in our Drop Ledger, [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md)) while outer block compression destroys O(1) byte-range seeking into individual GOPs!
- **32-byte / 64-byte SIMD alignment.** Uncompressed blocks sit at 32-byte (`.wshard`) or 64-byte (`.wpack`) boundaries for zero-copy `mmap` / `np.frombuffer` views.
- **Unconditional CRC32C + cryptographic `meta/identity`.** Hardware Castagnoli CRC32C (`ShardFlagHasChecksums = 0x0020`, never skipping `CRC == 0`) catches accidental bit-rot on every block read. To catch deliberate edits and survive recompression (`none` ↔ `zstd` ↔ `lz4`), writers seal the file with `meta/identity` written last in canonical JSON (`glyph SPEC-CANON`, UTF-8 byte-order keys, RFC 8785 §3.2.2.2 string escaping):

```json
{"entries":{"<block>":"<sha256 of uncompressed bytes>"},"leaf":"sha256","v":1}
```

The episode's identity is `sha256(meta/identity)` (64 lowercase hex). `meta/provenance` (`prev_identity`, `run_id`, `source`) and `meta/overlay` (`parent_identity`) are written *before* `meta/identity` so the seal commits to both run lineage and parent-episode linkage:

| Operation | Python (`wshard`) | Go (`shard`) | TypeScript (`@wshard/core`) |
|---|---|---|---|
| Read sealed digest | `episode_identity(path)` | `EpisodeIdentity(path)` | `reader.episodeIdentity` |
| Re-hash all blocks & verify | `verify_identity(path)` | `VerifyIdentity(path)` | `await reader.verifyIdentity()` |
| Read provenance | `episode_provenance(path)` | `EpisodeProvenance(path)` | `reader.provenance` |

### Block Namespaces, Timebase, Multi-Modal & Latent Actions

| Prefix / Block | Purpose | Examples |
|---|---|---|
| `meta/` | Canonical JSON metadata & cryptographic seal | `meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`, `meta/identity` |
| `signal/` | Observations: N-D tensors or `ContentTypeVideo = 0x0008` bitstreams | `signal/joint_pos`, `signal/cam0/rgb`, `signal/cam_front` |
| `index/` | `WVID` v1 keyframe/packet frame index (`16 + 32×N` bytes) | `index/cam_front` |
| `action/` | Control commands | `action/ctrl`, `action/gripper` |
| `time/` | Uniform ticks (`i32[T]`) or `int64` nanosecond timelines | `time/ticks`, `time/timestamps_ns`, `time/signal/imu` |
| `event/` | Canonical JSON subtask / language / contact spans (`wshard.event.v1`) | `event/subtasks`, `event/language` |
| `omen/` | World-model predictions & latent actions | `omen/joint_pos/wm_v1`, `omen/latent_action/genie_v1`, `omen/latent_action_codebook/genie_v1` |
| `uncert/` | Uncertainty estimates (`std`, `variance`, `entropy`) | `uncert/joint_pos/wm_v1/std` |
| `residual/` | Bit-packed 2nd-difference curvature / error signs | `residual/joint_pos/sign2nddiff` |
| `reward`, `done`, `truncation` | Scalar per-step RL signals (`f32[T]`, `bool[T]`, `bool[T]`) | `reward`, `done`, `truncation` |

**Timebase (`meta/episode.timebase`):** `meta/episode` stores `"timebase": {"type": "ticks", "tick_hz": 30, "dt_ns": 33333333}` (using IEEE-754 round-half-to-even for `dt_ns` so Go and Python produce identical canonical bytes) or `"type": "timestamps_ns"` paired with `time/timestamps_ns` (`int64` LE) and optional `"epoch_ns_str"` (ASCII decimal string preserving full 64-bit Unix nanosecond precision past JSON's `2^53 - 1` integer bound). Per-channel asynchronous sensors attach `time/<lane>/<ch>` (`int64` LE) without record-time resampling.

**13 tensor dtypes:** `f32`, `f64`, `f16`, `bf16` (`ml_dtypes.bfloat16` with 2-byte fallback), `i64`, `i32`, `i16`, `i8`, `u64`, `u32`, `u16` (depth maps), `u8`, `bool`.

---

## 3. Robotics v0.2 Architecture & Design Choices

### Positioning Against Adjacent Ecosystems

| Ecosystem | Where It Excels | Where W-SHARD Fits |
|---|---|---|
| **LeRobot (Parquet + MP4)** | Hugging Face Hub dataset hosting & policy training | Single-file sealed episodes (`4.91 MiB` vs `7.68 MB` on 206 PushT eps), `1.89 ms` short-GOP seeks, `wshard.lerobot` bidirectional bridge ([WHY_NOT_LEROBOT.md](WHY_NOT_LEROBOT.md)) |
| **HDF5 (ALOHA / robomimic)** | Scientific N-D chunking, MPI writes, MATLAB/Fortran | Zero-CGO Go/Py/TS readers, native `WVID` video (`331×` smaller than `hdf5-gzip4`), fail-closed overlays, `aloha_hdf5_to_wshard` bridge ([WHY_NOT_HDF5.md](WHY_NOT_HDF5.md)) |
| **MCAP (ROS2 / Foxglove)** | Live pub/sub message-bus bag capture | Episode/tensor-first container; `mcap_to_wshard` imports CDR & JSON ROS2 bags into per-topic `time/<lane>/<ch>` timelines + `event/*` |
| **NPZ (DreamerV3)** | Zero-ceremony NumPy dumps | Per-block Zstd/LZ4, safe `allow_pickle=False` Dreamer bridge, `O(1)` channel seeks, and SHA-256 identity seals |
| **Zarr** | Chunked N-D arrays in cloud object stores | Episode-centric sealing + `.wpack` 2-RTT HTTP 206 Range-GET bundles (`0.033%` startup bytes) |

### Five Core Engineering Mechanisms

**1. Keyframe-indexed video without codec lock-in (`ContentTypeVideo` + `WVID`).**  
Go and TypeScript core parsers stay zero-CGO and dependency-light because `signal/<cam>` is an opaque uncompressed packet buffer indexed by `index/<cam>` (`16 + 32×N` bytes). Given arbitrary target frames, `minimal_gop_runs` / `MinimalGOPRanges` / `minimalGopRuns` computes the exact `[start_byte, end_byte)` span from the nearest preceding IDR keyframe (`gop_size=30` default), seeking in `1.89 ms` median on 480p video (`46.8×` faster than full decode) and `3` HTTP 206 Range-GETs over `.wpack`.

**2. Publish-once real-time streaming (`WShardStreamWriter`) + hash-chained chunks.**  
`WShardStreamWriter` opens `episode.wshard.partial`, buffers validated steps in RAM at **`3.51 µs` median / `6.26 µs` p99 per step** (`160×` headroom for 1 kHz robot control loops; [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md) Suite B5), and writes, seals `meta/identity`, `fsync`s, and atomically renames to `episode.wshard` at `end_episode()` (`0.785 ms`). Because each Shard index entry is a single contiguous `(offset, size)` extent, mid-episode disk flushes are intentionally rejected in both Python and Go:

```python
from wshard.streaming import ChannelDef, WShardStreamWriter
from wshard.types import DType

channels = [ChannelDef("state", DType.FLOAT32, [4]),
            ChannelDef("ctrl", DType.FLOAT32, [2])]

with WShardStreamWriter(path, "ep_001", channels) as w:
    w.begin_episode(env_id="CartPole-v1")
    for t in range(T):
        w.write_timestep(t, {"state": obs}, {"ctrl": act}, reward, done)
    w.end_episode()   # compress, seal meta/identity, fsync, atomic rename
```

For hours-long recordings requiring incremental crash durability, `ChunkedEpisodeWriter` writes sealed chunk shards chained via `prev_identity`:

```python
from wshard.chunked import (
    ChunkedEpisodeWriter, validate_chunk_chain, validate_chunk_continuity,
)

writer = ChunkedEpisodeWriter("data/ep_001", "ep_001", chunk_size_t=1000)
writer.write_episode_chunked(long_episode)
manifest_path = writer.finalize_manifest()

validate_chunk_continuity(writer.manifest)            # index/range continuity
validate_chunk_chain(writer.manifest, "data/ep_001")  # on-disk verify_identity + prev_identity chain
```

**3. Leak-proof multi-rate causal alignment (`ep.align`).**  
Instead of resampling sensors destructively during capture, sensors keep native `int64` nanosecond clocks (`200 Hz` IMU, `100 Hz` joints, `30 Hz` camera) and align on load in `0.104 ms` median (`50 Hz`). Default `policy="causal_nearest"` (`S[i] <= t`) guarantees **zero future leakage** (`0` violations across 10,000 randomized queries, pre-start samples masked `False`), while `"linear"` interpolates floats (decoding `bf16` through `float32` first) to `6.15e-15` max `f64` error.

**4. Zero-duplication derived overlays (`meta/overlay`) + 9-lane selective IO.**  
World-model rollouts, VQ latent actions, uncertainty bands, and subtask annotations save via `save_overlay(..., parent_path=...)` without copying raw observations (`4.47×` smaller on PushT, `11,870×` smaller on 480p video). `load_wshard(src, overlays=[ov], verify_links=True)` re-hashes both files on disk, checks `ov.parent_identity == src_identity`, and fails closed on any tamper or channel conflict.

**5. `.wpack` Range-GET bundles (`role = 0x09`) & calibrated `wshard qa`.**  
`WPackWriter` places `meta/pack_index` at Entry 0 (solved via a monotonic 64-byte-aligned fixed point) followed by uncompressed 64B-aligned `.wshard` episodes. Remote readers skip the `N × 48 B` Shard index table completely, opening a pack in **2 HTTP 206 requests** (`[0, 112)` + Entry 0) and reading one channel in **2 requests**. Before training, `wshard qa` runs 6 deterministic checks (`integrity`, `nan_inf`, `frozen_frames` with `8×8` local patch guard, `velocity_spikes` with trimmed P90 scale floor, `timestamps`, and corpus `duplicates`), achieving `0 / 206` false quarantines on real PushT in `1.49 s` (`138.6 eps/s`) and `8 / 8` fault detection on injected corruptions.

---

## 4. Cross-Language Interop — One Format, Three Runtimes

### Eliminating Cross-Language Parity Drift

Early W-SHARD prototypes surfaced classic cross-language binary bugs that single-language unit tests never catch:

| Historical Bug | Root Cause | Permanent Fix |
|---|---|---|
| CRC32 IEEE vs Castagnoli | Python/TS used `0xEDB88320`; Go used `0x82F63B78` | Standardized on Castagnoli CRC32C (`CRC32C("hello") = 0x9a71bb4c`) across Go, Python, and TS |
| FNV-1a vs xxHash64 | Python/TS hashed names with FNV-1a; Go used `xxhash.Sum64String` | Standardized on xxHash64 (`xxHash64("signal/obs") = 0x86f8c8413116a0ae`) |
| `bf16` width mismatch | Python mapped 2-byte `bf16` to 4-byte `float32` | Mapped to `ml_dtypes.bfloat16` (or 2-byte raw `uint16` view preserving exact byte shape) |
| Canonical JSON escaping & key order | Go `encoding/json` escaped `<`/`>`/`&` and JS `localeCompare` sorted UTF-16 | Hand-rolled `glyph SPEC-CANON` UTF-8 byte-order canonicalizers in `go/shard/canonjson.go`, `py/wshard/_canonjson.py`, and `js/src/reader.ts` |

### Golden Corpus & CI Verification

`golden/generate.go` generates 6 committed `.wshard` reference files (`simple_episode`, `dtype_zoo`, `per_block_compressed`, `omen_uncert`, `multimodal`, `latent_action`) recorded in `golden/golden_hashes.json`. On every push, CI regenerates `golden/` to assert zero drift and verifies all checksums, tensor values, and 64-hex `meta/identity` digests across Go (`go test -race`), Python (`pytest`), `@wshard/core`, and `viewer/`, plus v0.2 Go↔Python identity parity (`py/tests/test_identity_parity.py`, `go/shard/wshard_v02_test.go`).

---

## 5. DeepData Bridge — Similarity Search Over Episodes

`.wshard` files remain on disk or object storage as the source of truth while `wshard.deepdata_bridge` indexes episode metadata and embeddings into DeepData for behavioral retrieval:

```python
from wshard.deepdata_bridge import TrajectoryIngestor, TrajectoryRetriever

ingestor = TrajectoryIngestor("http://deepdata:8080", embedder=my_embedder)
ingestor.ingest_episode("episodes/ep_001.wshard")

retriever = TrajectoryRetriever("http://deepdata:8080", embedder=my_embedder)
results = retriever.search_similar_episodes(
    query_obs=current_observation,
    top_k=10,
    env_id="ManipulationEnv-v2",
    min_length=100,
    reward_range=(0.8, 1.0),
)
# Returns EpisodeRef(episode_id, file_path, score)
```

---

## Appendix: Repository Map

| Component | Path |
|---|---|
| Python core & v0.2 modules | `py/wshard/` (`wshard.py`, `video.py`, `align.py`, `wpack.py`, `qa.py`, `streaming.py`, `chunked.py`, `residual.py`) |
| Python ecosystem bridges | `py/wshard/aloha.py`, `py/wshard/mcap_bridge.py`, `py/wshard/lerobot.py`, `py/wshard/dreamer.py`, `py/wshard/deepdata_bridge.py` |
| Go zero-CGO package | `go/shard/` (`shard_format.go`, `wshard.go`, `wshard_video.go`, `wpack.go`, `identity.go`, `canonjson.go`) |
| TypeScript `@wshard/core` | `js/src/` (`reader.ts`, `compress.ts`, `video.ts`, `types.ts`) |
| Browser Episode Inspector | `viewer/` (`src/viewer.ts`, `src/inspector.ts`, `index.html`) |
| Golden reference corpus | `golden/` (`generate.go`, `*.wshard`, `golden_hashes.json`) |
| Benchmarks & JSON receipts | `bench/` (`RESULTS_V02.md`, `PREREGISTERED_BENCHMARKS.md`, `receipts/v02_results.json`) |
