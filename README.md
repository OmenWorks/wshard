# W-SHARD

**Cryptographically sealed, single-file trajectories for robotics, RL, and world models.**

One `.wshard` file holds a complete, tamper-evident episode: short-GOP random-access camera video, asynchronous multi-rate sensors, subtask/language events, actions, rewards, and world-model prediction/uncertainty/residual lanes. Derived analyses attach as zero-duplication overlay shards verified fail-closed against the source hash, and 100k+ episodes pack into 64-byte-aligned `.wpack` bundles for 2-RTT HTTP/S3 Range-GET training.

- **Cross-language parity:** Full writers & readers in **Python** and **Go** (zero-CGO) emitting byte-identical 64-hex SHA-256 `episode_identity` digests, plus a hardened read-only **TypeScript/browser** reader (`@wshard/core`) powering the zero-install episode inspector (`viewer/`).
- **Zero unpublished dependencies:** Pure-Python canonical JSON (`glyph SPEC-CANON`), standard PyPI wheels only.
- **Strictly backward compatible:** Built inside unchanged Shard v2 (`SHRD`, `version=2`). v0.1 episodes retain 100% bit-identical golden hashes.

| Capability | Measured Result (AMD Ryzen 7 7700X, Receipt-Backed) | Receipt |
|---|---|---|
| **Real PushT video compression** (`206` eps, H.264 `crf=23, gop=30`) | **`4.91 MiB`** (`6.28×` smaller than v0.1 raw zstd `30.83 MiB`; `0.64×` of 2-file LeRobot Parquet+AV1 `7.68 MB`), **PSNR `40.04 dB`**, **SSIM `0.9905`** | [RESULTS_V02.md](bench/RESULTS_V02.md) |
| **Random single-frame video seek** (`480p`, `gop=30`) | **`1.89 ms`** median (`90% CI [1.76, 2.28] ms`), **`46.8×` faster** than full decode, **`1.000×`** enclosing-GOP bytes read | [v02_results.json](bench/receipts/v02_results.json) |
| **Causal multi-rate alignment** (`200/100/50/30 Hz → 50 Hz`) | **`0.104 ms`** median, **`0` future-timestamp leaks** across 10,000 queries, `f64` linear error `6.15e-15` | [RESULTS_V02.md](bench/RESULTS_V02.md) |
| **Zero-duplication derived overlays + selective lanes** | **`4.47×` smaller** on PushT (**`11,870×`** on 480p); `lanes=["action"]` **`7,769×` faster** (`0.075 ms` vs `583.7 ms`) | [RESULTS_V02.md](bench/RESULTS_V02.md) |
| **`.wpack` 100k-scale packing + HTTP 206 Range-GET** | 1,000-ep enum **`17.9×` faster** than loose files (`2.70 ms`); HTTP startup **`2` RTTs (`0.033%` of pack)**; single channel **`2` RTTs (`0.0086%`)** | [RESULTS_V02.md](bench/RESULTS_V02.md) |
| **Live control-loop streaming** (`T=10,000` steps) | `write_timestep()` **p99 `6.26 µs`** (`160×` headroom for 1 kHz control loops) | [RESULTS_V02.md](bench/RESULTS_V02.md) |
| **Automated data hygiene (`wshard qa`)** | **`0 / 206`** false quarantines on real PushT in **`1.49 s`** (`138.6 eps/s`); **`8 / 8` (100%)** injected faults caught | [RESULTS_V02.md](bench/RESULTS_V02.md) |

---

## Architecture

```text
  ROBOTICS SOURCES / INGEST                                  LIVE CONTROL LOOP (1 kHz)
  +----------------------------------------------------+     +------------------------+
  | MCAP/ROS2 (CDR+JSON) | ALOHA / robomimic HDF5      |     | WShardStreamWriter     |
  | LeRobot datasets     | DreamerV3 NPZ               |     | (p99: 6.3 us/step,     |
  |  aloha.py / mcap_bridge.py / lerobot.py / dreamer  |     |  atomic flush + seal)  |
  +-------------------------+--------------------------+     +-----------+------------+
                            |                                            |
                            v                                            v
  ======================================================================================
  CORE SEALED CONTAINER:  .wshard  (Shard v2, role=0x05, 32/64B aligned, CRC32C)
  +------------------------------------------------------------------------------------+
  |  9 CANONICAL LANES (pre-seek filtered via lanes=[...] & channels=[...])            |
  |                                                                                    |
  |  [signal/*]  Sensors + Opaque Video (ContentTypeVideo=0x0008, short-GOP H264/AV1/  |
  |   + index/*  MJPEG stored UNCOMPRESSED + WVID 32B frame index -> O(1) GOP seeks)   |
  |  [action/*]  Control commands (ZSTD / LZ4 / NONE)                                  |
  |  [reward]    [done] + [truncation] (optional — omitted on derived overlays)        |
  |  [time/*]    Uniform time/ticks OR per-channel async int64 ns (time/<lane>/<ch>)   |
  |  [event/*]   Canonical subtask/language/contact intervals (wshard.event.v1)        |
  |  [omen/*]    World-model predictions   |  [uncert/*]  Uncertainty (var/std/ent)    |
  |  [residual/*] Bit-packed sign2nddiff   |  [meta/*]    episode/channels/provenance/ |
  |                                                       overlay + meta/identity Seal |
  +-----------------------------------+------------------------------------------------+
                                      |
          +---------------------------+---------------------------+
          |                           |                           |
          v                           v                           v
  +-----------------------+   +-----------------------+   +----------------------------+
  | DERIVED OVERLAYS      |   | PACKED BUNDLES .wpack |   | MULTI-LANGUAGE ENGINES     |
  | (meta/overlay)        |   | (Shard v2, role=0x09) |   |                            |
  |                       |   |                       |   | - Python (py/wshard/)      |
  | Stores ONLY new lanes |   | Packs 1k-100k+ eps    |   |   Zero-dep _canonjson.py,  |
  | (omen/uncert/resid/   |   | into 1 file w/ 64B    |   |   PyAV GOP seek, ep.align()|
  | event) - 0 duplicated |   | alignment. Entry 0 =  |   | - Go (go/shard/)           |
  | camera video!         |   | meta/pack_index ->    |   |   Zero-CGO, mmap, -race    |
  |                       |   | 2-RTT HTTP/S3 Range-  |   |   clean, identical SHA-256 |
  | Fails closed if src   |   | GET startup & 2-3 RTT |   | - JS @wshard/core (js/)    |
  | or overlay tampered   |   | single-channel / GOP  |   |   Read-only, Zstd WASM,    |
  | (verify_links=True).  |   | remote video seek!    |   |   browser-clean (0 Node)   |
  +-----------+-----------+   +-----------+-----------+   +-------------+--------------+
              |                           |                             |
              +---------------------------+-----------------------------+
                                          |
                                          v
  DOWNSTREAM CONSUMERS & TOOLING
  +------------------------------------------------------------------------------------+
  | 1. Training & Alignment : ep.align(to="50hz", policy="causal_nearest|linear|hold") |
  |                           0 future leakage + validity masks; bounded-MB LeRobot    |
  |                           LRU cache; selective lane IO (no wasted video reads).    |
  | 2. Data Hygiene QA      : `wshard qa <dir|wpack>` -> 6 checks (crypto integrity,   |
  |                           NaN/Inf, frozen frames, velocity spikes, dt gaps, dups)  |
  |                           -> JSON/Markdown report + quarantine manifest.           |
  | 3. CLI & Packaging      : `wshard inspect | verify --identity --strict | qa |      |
  |                            pack | unpack | convert | doctor`                       |
  | 4. Browser Inspector    : viewer/ (206 KB bundle, zero install) — live VERIFIED /  |
  |                           TAMPERED seal badge, WebCodecs/MJPEG/RGB canvas, synced  |
  |                           multi-lane plots + event swimlanes + scrubber.           |
  +------------------------------------------------------------------------------------+
```

---

## Why W-SHARD Exists (and What It Is Not)

Robot learning teams keep hitting the same six storage and data-hygiene failure modes across HDF5, raw MP4+Parquet folders, MCAP bags, and NPZ archives:

| Robotics Pain Point | How W-SHARD Solves It |
|---|---|
| **Silent drift & broken multi-file folders** (MP4 out of sync with Parquet, partial writes, undetected bit-rot) | **One sealed file per episode.** Atomic temp+`fsync`+rename writes, per-block CRC32C, and a canonical SHA-256 `meta/identity` leaf map over every uncompressed block. |
| **Long-GOP MP4 seek cliffs** (random frame sampling decodes 100–250 frames per sample) | **Opaque short-GOP video blocks (`ContentTypeVideo`) + `WVID` index.** Raw H.264/AV1/MJPEG packets sit uncompressed in `signal/<cam>` with a 32-byte-per-frame binary index in `index/<cam>` for exact enclosing-GOP byte seeks. |
| **Record-time resampling destroys sensor timing & leaks future observations** | **Native per-channel nanosecond timelines (`time/<lane>/<ch>`) + `event/*` spans.** Resample at load time via `ep.align(policy="causal_nearest")` with strict zero-future-leakage semantics and explicit validity masks. |
| **Every world-model / embedding / annotation pass copies terabytes of camera video** | **First-class derived overlays (`meta/overlay`).** Write only `omen/*`, `uncert/*`, `residual/*`, or `event/*` committed to `parent_identity`. `load_wshard(..., overlays=[...], verify_links=True)` re-hashes both files and fails closed on any mismatch or collision. |
| **100k+ loose episode files kill inodes, directory scans, and S3 LIST/GET costs** | **`.wpack` bundles (`role=0x09`).** Packs episodes 64-byte-aligned with `meta/pack_index` pinned at Entry 0 so remote readers open in 2 HTTP Range-GETs and read one channel or GOP in 2–3 Range-GETs. |
| **Frozen cameras, NaN joints, action spikes, and duplicate demos silently poison policy training** | **`wshard qa` + zero-install Browser Inspector (`viewer/`).** Calibrated 6-check CLI emits JSON/Markdown reports and quarantine manifests; drop any `.wshard` into the browser viewer to scrub video, plots, events, and cryptographic seal status locally. |

### Honest Positioning

W-SHARD is a **neutral runtime episode container**, not a database, pub/sub transport, or training framework:

- **On local NVMe SSD with small episodes (`96×96` PushT), PyTorch dataloading is ~0.7% of GPU step time.** W-SHARD does not claim fabricated GPU training-throughput speedups from local decode latency. Its measurable wins are cryptographic sealing, single-file video compression + O(1) GOP seeks, leak-proof multi-rate alignment, zero-duplication overlays, 2-RTT Range-GET packing, and automated QA.
- **Keep using specialized tools where they excel:** [LeRobot][lerobot] for Hugging Face Hub dataset publishing, [MCAP][mcap] for live ROS2 pub/sub bag capture, [Zarr][zarr] for chunked N-D scientific arrays, [HDF5][hdf5] for general lab archives. W-SHARD ships tested bridges (`wshard.aloha`, `wshard.mcap_bridge`, `wshard.lerobot`, `wshard.dreamer`) to move cleanly between them.

[lerobot]: https://github.com/huggingface/lerobot
[mcap]: https://mcap.dev/
[zarr]: https://zarr.dev/
[hdf5]: https://www.hdfgroup.org/solutions/hdf5/

---

## Install & 60-Second Tryout

```bash
# Python (core — zero unpublished deps)
pip install "git+https://github.com/phenomenon0/wshard.git#subdirectory=py"

# Local editable install with all robotics extras (PyAV video, HDF5, MCAP, bf16)
git clone https://github.com/phenomenon0/wshard
cd wshard
pip install -e "./py[dev,robotics]"

# Go (zero-CGO)
go get github.com/phenomenon0/wshard/go@latest

# TypeScript read-only reader (@wshard/core) & Browser Inspector (viewer/)
cd js && npm ci && npm run build
cd ../viewer && npm ci && npm run build
```

Run the 60-second end-to-end check:

```bash
python examples/write_cartpole.py /tmp/cartpole.wshard
wshard inspect /tmp/cartpole.wshard
wshard verify /tmp/cartpole.wshard --identity --strict
wshard qa /tmp/cartpole.wshard
```

---

## Core Recipes (All Python Snippets Live-Tested by CI)

### 1. Write, Cryptographically Verify, and Selectively Read by Lane

```python
from wshard import load_wshard, save_wshard, verify_identity
from wshard.types import Episode, Channel, DType
import numpy as np

ep = Episode(id="ep_001", length=100, env_id="ManipulationEnv-v2")
ep.observations["joint_pos"] = Channel(
    name="joint_pos", dtype=DType.FLOAT32,
    shape=[7], data=np.random.randn(100, 7).astype(np.float32),
)
ep.actions["ctrl"] = Channel(
    name="ctrl", dtype=DType.FLOAT32,
    shape=[7], data=np.random.randn(100, 7).astype(np.float32),
)
ep.rewards = Channel(
    name="reward", dtype=DType.FLOAT32,
    shape=[], data=np.zeros(100, dtype=np.float32),
)
save_wshard(ep, "episode.wshard", compression="zstd")

# Re-hashes every uncompressed block on disk and verifies canonical meta/identity
digest = verify_identity("episode.wshard")

# Pre-seek lane & channel filter: never reads or decompresses unselected blocks
ep_act = load_wshard("episode.wshard", lanes=["action"], channels=["ctrl"])
assert ep_act.actions["ctrl"].data.shape == (100, 7)
```

### 2. Keyframe-Indexed Video Blocks (`ContentTypeVideo` + `WVID`)

Store short-GOP H.264, AV1, or MJPEG bitstreams uncompressed in `signal/<cam>` (`ContentTypeVideo = 0x0008`) alongside a fixed-stride `16 + 32×N` byte binary index `index/<cam>` (`WVID` v1). Both blocks are sealed inside `meta/identity`, and `read_video_frames()` seeks and decodes **only the minimal enclosing GOP**:

```python
from wshard import (
    Episode, Channel, DType, encode_video_channel, read_video_frames, save_wshard,
)
import numpy as np

frames = np.zeros((30, 64, 64, 3), dtype=np.uint8)
frames[:, 16:48, 16:48, 1] = 200

vid_ep = Episode(id="vid_ep_001", length=30, env_id="Tabletop-v2")
vid_ep.observations["cam_front"] = encode_video_channel(
    "cam_front", frames, codec="h264", fps=30.0, gop_size=10, crf=23,
)
vid_ep.actions["ctrl"] = Channel(
    name="ctrl", dtype=DType.FLOAT32, shape=[7],
    data=np.zeros((30, 7), dtype=np.float32),
)
vid_ep.rewards = Channel(
    name="reward", dtype=DType.FLOAT32, shape=[],
    data=np.zeros(30, dtype=np.float32),
)
save_wshard(vid_ep, "video_ep.wshard", compression="zstd")

# Reads ONLY header, meta/channels, index/cam_front, and the single GOP containing frame 25
sampled = read_video_frames("video_ep.wshard", "cam_front", [25])
assert sampled.shape == (1, 64, 64, 3)
```

### 3. Asynchronous Multi-Rate Sensors, Events & Causal Alignment

Keep every sensor at its native clock (`time/<lane>/<ch>` `int64` nanoseconds), attach canonical subtask/language intervals (`event/<name>`), and align on load with zero future leakage:

```python
from wshard import Episode, Channel, DType, EventSegment, EventTrack, save_wshard, load_wshard
import numpy as np

mr = Episode(id="multirate_001", length=0, env_id="Bimanual-v2")
mr.observations["imu"] = Channel(
    name="imu", dtype=DType.FLOAT32, shape=[6],
    data=np.random.randn(200, 6).astype(np.float32),
    timestamps_ns=np.arange(200, dtype=np.int64) * 5_000_000,       # 200 Hz
    sampling_rate_hz=200.0,
)
mr.actions["ctrl"] = Channel(
    name="ctrl", dtype=DType.FLOAT32, shape=[7],
    data=np.random.randn(50, 7).astype(np.float32),
    timestamps_ns=np.arange(50, dtype=np.int64) * 20_000_000,       # 50 Hz
    sampling_rate_hz=50.0,
)
mr.events["subtasks"] = EventTrack(
    name="subtasks",
    segments=[
        EventSegment(start_ns=0, end_ns=500_000_000, label="reach"),
        EventSegment(start_ns=500_000_000, end_ns=1_000_000_000, label="grasp"),
    ],
)
save_wshard(mr, "multirate.wshard", compression="zstd")

# Causal alignment: never peeks at future samples; returns per-channel validity masks
aligned, masks = load_wshard("multirate.wshard").align(
    to="50hz", policy="causal_nearest", return_masks=True,
)
active = aligned.active_events("subtasks")
assert aligned.observations["imu"].data.shape[0] == aligned.length
assert active[0][0].label == "reach"
```

### 4. Fail-Closed Derived Overlays, `.wpack` Range-GET Bundles & `wshard qa`

```python
from wshard import (
    Episode, Channel, DType, save_overlay, load_wshard,
    pack_wshards, WPackReader, run_qa,
)
import numpy as np

# 1. Zero-duplication derived overlay bound cryptographically to episode.wshard
ov = Episode(id="ep_001", length=T)
ov.omens["joint_pos"] = {
    "wm_v1": Channel(
        name="joint_pos", dtype=DType.FLOAT32, shape=[7],
        data=np.zeros((T, 7), dtype=np.float32),
    )
}
save_overlay(ov, "ep_001.overlay.wshard", parent_path="episode.wshard", overlay_kind="world_model")

# Fails closed if parent or overlay is tampered, mismatched, or collides on a channel
merged = load_wshard(
    "episode.wshard",
    overlays=["ep_001.overlay.wshard"],
    lanes=["action", "omen"],
    verify_links=True,
)
assert "wm_v1" in merged.omens["joint_pos"]

# 2. Pack sealed episodes into a 64B-aligned .wpack bundle (local mmap or HTTP 206 Range-GET)
pack_wshards(["episode.wshard"], "dataset.wpack")
with WPackReader("dataset.wpack") as pack:
    sub = pack.load_episode("ep_001", lanes=["action"], channels=["ctrl"])
    assert sub.actions["ctrl"].data.shape == (T, 7)

# 3. Automated 6-check data-hygiene QA (integrity, nan_inf, frozen_frames,
#    velocity_spikes, timestamps, duplicates)
report = run_qa("dataset.wpack")
assert report.failed == 0
```

### 5. Real-Time Streaming, Crash-Safe Chunking & Multi-Modal / Residuals

```python
from wshard.streaming import ChannelDef, WShardStreamWriter
from wshard.types import DType

channels = [
    ChannelDef("joint_pos", DType.FLOAT32, [7]),
    ChannelDef("ctrl", DType.FLOAT32, [7]),
]

with WShardStreamWriter("recording.wshard", "ep_001", channels) as w:
    w.begin_episode(env_id="ManipulationEnv-v2")
    for t in range(1000):
        obs, reward, done = env.step(action)
        w.write_timestep(t, {"joint_pos": obs}, {"ctrl": action}, reward, done)
    w.end_episode()  # compress, seal meta/identity, fsync, atomic rename off .partial
```

For hours-long crash-tolerant recording across hash-chained chunks (`chunk N` commits to `prev_identity` of `chunk N-1`):

```python
from wshard.chunked import (
    ChunkedEpisodeWriter, validate_chunk_chain, validate_chunk_continuity,
)

writer = ChunkedEpisodeWriter("data/ep_001", "ep_001", chunk_size_t=1000)
writer.write_episode_chunked(long_episode)
manifest_path = writer.finalize_manifest()

validate_chunk_continuity(writer.manifest)            # gaps, duplicates, ranges
validate_chunk_chain(writer.manifest, "data/ep_001")  # on-disk verify_identity + prev_identity chain
```

Multi-modal grouping & 1-bit `sign2nddiff` residual packing:

```python
from wshard import add_multimodal_observation, get_multimodal_observations
from wshard.residual import compute_sign2nd_diff, pack_residual_bits
from wshard.types import Modality

add_multimodal_observation(ep, "camera_0", Modality.RGB, rgb_channel)
add_multimodal_observation(ep, "camera_0", Modality.DEPTH, depth_channel)
add_multimodal_observation(ep, "wrist", Modality.PROPRIOCEPTION, joint_channel)
rgb_channels = get_multimodal_observations(ep, modality=Modality.RGB)

packed = pack_residual_bits(compute_sign2nd_diff(signal))  # 1 bit per timestep
```

### 6. Robotics Ecosystem Bridges

- **ALOHA / ACT & robomimic HDF5 (`wshard.aloha`):** `aloha_hdf5_to_wshard(hdf5_path, output_path, video_codec="h264"|"mjpeg"|None)` auto-detects `/observations` (including Mobile-ALOHA `compress=True` zero-recompression MJPEG passthrough) and `/data/demo_*` (robomimic), sealing source SHA-256 provenance.
- **ROS2 / MCAP (`wshard.mcap_bridge`):** `mcap_to_wshard(mcap_path, output_path)` decodes JSON and OMG XCDR1 (`cdr`) ROS2 messages (`JointState`, `Imu`, `Image`, `CompressedImage`, `Twist`, `TwistStamped`, `Float32MultiArray`, `Float64MultiArray`, `String`) into native per-topic `time/<lane>/<ch>` timelines and `event/*` tracks.
- **LeRobot (`wshard.lerobot`):** `convert_dataset` and `WShardDatasetReader` support all 13 WShard dtypes (including `uint16` depth), preserve `meta.fps` in `ep.timebase`, support short-GOP `video_codec` blocks, and enforce a per-instance byte-capped LRU cache (`cache_max_mb`, default 512 MiB).
- **DreamerV3 NPZ (`wshard.convert` / `wshard.dreamer`):**

```python
from wshard import load, save

ep = load("dreamer_episode.npz")    # safe allow_pickle=False NPZ load
save(ep, "episode.wshard")
```

---

## Go & TypeScript / Browser Inspector

### Go (Zero-CGO, `-race` Clean, Exact Identity Parity with Python)

```go
import "github.com/phenomenon0/wshard/go/shard"

// Write sealed episode (supports NONE, ZSTD, LZ4, WVID video, multi-rate, events, overlays)
err := shard.CreateWShardWithOptions("episode.wshard", ep, shard.CreateWShardOptions{
    Compression: shard.CompressZstd,
})

// Cryptographic verification & selective lane + overlay loading
id, err := shard.VerifyIdentity("episode.wshard")
loaded, err := shard.OpenWShardWithOptions("episode.wshard", shard.OpenWShardOptions{
    Lanes:    []string{"signal", "action", "omen"},
    Overlays: []string{"episode.overlay.wshard"}, // VerifyLinks defaults to true (fail-closed)
})

// .wpack packing & RangeReader access
err = shard.PackWShards("dataset.wpack", paths, shard.PackOptions{})
pack, err := shard.OpenWPack("dataset.wpack")
```

### TypeScript Read-Only Reader (`@wshard/core`) & Zero-Install Browser Viewer (`viewer/`)

`@wshard/core` is a browser-clean, read-only reader (no Node `fs`/`Buffer` requirement) powering [`viewer/`](viewer/). Drop any `.wshard` file into `viewer/index.html` to inspect its live `VERIFIED` / `TAMPERED` / `UNSEALED` seal badge, metadata/provenance/overlay cards, sortable block inventory, WebCodecs H.264/AV1 or MJPEG/RGB camera canvas, synchronized multi-rate Canvas 2D telemetry plots (`omen/*`, `uncert/*` ±std bands, `residual/*` ticks), and `event/*` swimlanes:

```typescript
import { WShardReader, parseVideoIndex } from '@wshard/core';

const reader = await WShardReader.open('episode.wshard'); // or openBuffer(arrayBuffer) in browser
const verifiedHex = await reader.verifyIdentity();        // checks canonical meta/identity + SHA-256 leaves

const obs = await reader.getSignalFloat32_2D('state', 4);
const act = await reader.getActionFloat32_2D('ctrl', 2);

if (reader.hasBlock('index/cam_front')) {
  const { gop, packets } = await reader.getVideoGopPackets('cam_front', 42);
  const wvid = parseVideoIndex(await reader.readBlock('index/cam_front'));
  console.log(verifiedHex, wvid.frameCount, gop.keyframeIdx, packets.length);
}
await reader.close();
```

---

## On-Disk Binary Layout

```text
  SINGLE EPISODE (.wshard, role=0x05)             PACKED DATASET (.wpack, role=0x09)
  +---------------------------------------+       +------------------------------------+
  | Shard v2 Header (64 B)                |       | Shard v2 Header (64 B, align=64)   |
  |  SHRD | v2 | role=0x05 | flags(CRC+CT)|       +------------------------------------+
  +---------------------------------------+       | Index Entry 0: "meta/pack_index"   |
  | Index Table (M x 48 B)                |       |  (ALWAYS slot 0 -> remote reader   |
  |  name_hash(xxH64), offset, disk/orig, |       |   fetches ONLY bytes [0..112) +    |
  |  CRC32C, flags(ZSTD/LZ4), contentType |       |   Entry 0, skipping N*48B index!)  |
  +---------------------------------------+       | Index Entries 1..N: "ep/<id>"      |
  | String Table (UTF-8 block names)      |       +------------------------------------+
  +---------------------------------------+       | String Table + 64B Pad             |
  | 32/64B Aligned Data Blocks:           |       +------------------------------------+
  |  meta/{wshard,episode,channels,...}   |       | Data 0: meta/pack_index (ZSTD/JSON)|
  |  signal/<cam>  (raw short-GOP video)  |       |  -> {ep_id: offset, size,          |
  |  index/<cam>   (WVID: 16B + N*32B)    |       |      header_bytes, identity, T}    |
  |  time/<lane>/<ch> (int64 ns)          |       +------------------------------------+
  |  action/*, reward, done, truncation   |       | Data 1: ep[0].wshard (64B aligned, |
  |  omen/*, uncert/*, residual/*, event/*|       |         uncompressed wrapper ->    |
  |  meta/identity (LAST: canonical       |       |         ep.offset + blk.offset!)   |
  |   SHA-256 leaf map -> 64-hex ID)      |       | ...                                |
  +---------------------------------------+       +------------------------------------+
```

**13 tensor dtypes:** `f32`, `f64`, `f16`, `bf16`, `i64`, `i32`, `i16`, `i8`, `u64`, `u32`, `u16`, `u8`, `bool`.  
**Cross-language reference digests:** `CRC32C("hello") = 0x9a71bb4c` · `xxHash64("signal/obs") = 0x86f8c8413116a0ae`.

---

## CLI

```bash
wshard inspect episode.wshard                      # block inventory (also inspects .wpack & --episode <id>)
wshard verify episode.wshard --identity --strict   # streaming CRC32C + xxHash64 + SHA-256 meta/identity check
wshard qa dataset_dir/ --profile robotics_teleop --workers 8 --json qa.json --quarantine quarantine.json
wshard pack episodes_dir/ -o dataset.wpack         # 64B-aligned .wpack bundle for Range-GET
wshard unpack dataset.wpack -o extracted_dir/      # bit-exact verified unpack
wshard convert input.npz output.wshard             # DreamerV3 NPZ <-> W-SHARD
wshard export episode.wshard --format dreamer
wshard doctor                                      # package version + dependency status
```

---

## Security & Reader Hardening

Untrusted `.wshard` and `.wpack` files are treated as hostile input across Python, Go, TypeScript, and the Browser Inspector (details & limits in [`SECURITY.md`](SECURITY.md)):

- **Decompression bomb & pre-alloc defense:** Bounded streaming ZSTD decoding (`WithDecoderMaxMemory`, 64 KiB chunks, RFC 8878 single-frame header validation before WASM) and LZ4 worst-case ratio guards (`orig_size <= disk_size * 255 + 16`) across Go, Python, and JS.
- **Zero-tolerance integrity:** Unconditional CRC32C check whenever `SHARD_FLAG_HAS_CHECKSUMS` is set (rejects `CRC=0` tamper), canonical UTF-8 `meta/identity` verification across Go/Python/JS, and fail-closed `verify_links=True` overlay checks.
- **Container & path safety:** Non-overlapping span checks, duplicate block rejection, `WVID` `MAX_VIDEO_PACKET_GAP_BYTES=64` (including frame 0) & `MAX_VIDEO_GOP_BYTES=256 MiB`, symlink-escape & path-traversal defenses in chunked manifests and `.wpack` unpack, `allow_pickle=False` in `dreamer.py`, and strict schema validation + HTML escaping against DOM XSS in `viewer/`.

---

## Benchmarks & Receipts

All benchmark suites were **preregistered before execution** ([`bench/PREREGISTERED_BENCHMARKS.md`](bench/PREREGISTERED_BENCHMARKS.md)) under Verdict Gates v2 & Elpis CI margins, executed under a hard `MemoryMax=3G` Linux cgroup cap, and recorded with raw samples and 90% paired bootstrap CIs in [`bench/RESULTS_V02.md`](bench/RESULTS_V02.md):

- **Suites B2–B7: 31 / 31 gates PASS** (multi-rate causality, derived overlays & lane reads, `.wpack` + real local HTTP 206 Range-GET, fair Parquet `.to_numpy()` & Parquet+MP4 comparisons, sealed Go benchmarks, streaming p99 µs, `wshard qa` calibration, and ALOHA/MCAP/LeRobot bridges).
- **Suite B1 Video:** Real PushT (`4.91 MiB`, PSNR `40.04 dB`, SSIM `0.9905`), `480p` size (`0.445 MiB`, `592×`), AV1 (`0.313 MiB`, `843×`), MJPEG (`40.58 dB`), `1.89 ms` (`46.8×` faster) single-frame seeks, and `0` `WVID` fuzz escapes all **PASS**. Two synthetic shot-noise SSIM gates (`0.9535`/`0.9523` vs frozen `0.96` while PSNR hits `37.54`/`38.47 dB`, caused by H.264 denoising i.i.d. `N(0,2)` noise at `592×` compression) are reported transparently as **FAIL** with zero post-hoc threshold tuning.
- **Elpis-style Drop Ledger:** ZSTD on H.264 (`-2.04%` size, breaks O(1) GOP seek → **DROPPED**); long GOP=250 vs GOP=30 (`-10.69%` size, `5.32×` slower random seek `2.20 ms → 11.72 ms` → **DROPPED**).

---

## Cloud H100 Training Suite & Matched A/B Comparisons

Three real-world multimodal training pipelines (`55.95 GB` combined across `lerobot/droid_1.0.1`, `lerobot/xvla-soft-fold`, and `Shofo/shofo-tiktok-general-small`) were executed on an NVIDIA H100 80GB (`cowrie-h100`) under a frozen pre-boot preregistration ([`PREREGISTERED_TRAINING.md`](examples/cloud_training/PREREGISTERED_TRAINING.md)), then retrained identically from conventional formats (Parquet + AV1 MP4 + `.npy` + loose MP4 dirs) for an honest head-to-head comparison with committed JSON receipts and 100% offline-verifiable 16 KB Cowrie `.cwrf` evidence bundles:

| Pipeline & Guide | Dataset (`Matched Raw → .wpack`) | Headline W-SHARD v0.2 + Cowrie v1.3.1 vs Conventional A/B Result (`measured` / `derived`) | Receipts |
|---|---|---|---|
| **1. Action-Conditioned Visual JEPA** ([Guide](examples/cloud_training/01_ac_jepa/GUIDE.md)) | `lerobot/droid_1.0.1` (2 cams)<br>`9.09 GB → 2.66 GB` (`3.42×`; `5.26×` vs `13.98 GB` full 3-cam dir) | **`8/10` gates PASS** (`E1.G3`/`E1.G5` honest FAIL); `CWSP` **`1,790×`** read speedup + **`3/3` tamper rejected** vs `.npy` silent bit-rot (`silent_corruption_accepted: true`); **`32.2×` overlay dedup** (`353.6 KB` vs `491.3 KB` omen-only Parquet / `10.35 MB` w/ video); training parity (`471.8 s` vs `467.7 s`) | [receipt](examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json) · [conv A/B](examples/cloud_training/receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json) |
| **2. Conditional Flow-Matching Policy** ([Guide](examples/cloud_training/02_flow_policy/GUIDE.md)) | `lerobot/xvla-soft-fold` (500 eps)<br>`21.87 GB → 15.97 GB` (`1.37×`; `1.79×` vs `28.64 GB` incl. HF `.cache/`) | **`9/10` gates PASS** (`E2.G3` honest near-miss `0.527×`); **`0` future leaks** (`221,787` steps) vs **`54.71%` raw Parquet future leaks** (`447,985 / 818,828`); **`127.1×` overlay dedup** (`2.14 MB` vs `3.19 MB` omen-only Parquet / `246.2 MB` w/ video); honest local-NVMe finding: persistent-handle `GOP=2` AV1 beat `gop=10` W-SHARD `1.99×` (`292.8 s` vs `581.5 s`) | [receipt](examples/cloud_training/receipts/02_flow_policy/receipt_flow_policy.json) · [conv A/B](examples/cloud_training/receipts/conv_02_flow_policy/receipt_conv_flow_policy.json) |
| **3. VQ Latent Action World Model + DataComp-VLM** ([Guide](examples/cloud_training/03_vq_lam/GUIDE.md)) | `Shofo/shofo-tiktok-general-small` + DROID<br>`13.33 GB → 705.0 MB` (`18.90×` via `224p @ 10fps, ≤150 fr`, audio-stripped transcode) | **`10/10` gates PASS**; `86` corrupt MP4s + `94` QA faults isolated; within W-SHARD, Arm B beats Arm A FDM (`-0.000815`, `0` excl.) & Arm C (70/30 mix) beats Arm B/A/Random on zero-shot DROID probe (`+0.0308` per-ep $R^2$, `90% CI [+0.0192, +0.0429]`); on matched Arm A, raw MP4 beat `crf=23` re-encode by `-0.0106` MSE; **`80.9×` overlay dedup** (`70.2 KB` vs `160.4 KB` sidecars / `26.6 MB` w/ MP4) | [receipt](examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json) · [conv A/B](examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json) |

Full comparative monograph, Drop-with-Numbers ledger, postmortems, and offline `cowrie verify-bundle` commands: **[`docs/CLOUD_TRAINING_DEEP_DIVE.md`](docs/CLOUD_TRAINING_DEEP_DIVE.md)**.

---

## Testing & Dependencies

```bash
cd go && go test -race -count=1 ./... && go vet ./...   # Go (zero-CGO, race detector)
cd py && pytest tests/ -v                               # Python (393 tests incl. live doc snippets & Go interop)
cd js && npm ci && npm run build && npm test            # @wshard/core (27 tests incl. all 6 golden fixtures)
cd viewer && npm ci && npm run build && npm test        # Browser inspector (206 KB bundle, 14 tests)
cd golden && go run generate.go                         # Regenerate golden fixtures (CI enforces 0 drift)
```

| Language | Core Dependencies | Optional Extras |
|---|---|---|
| **Python** | `numpy`, `crc32c`, `xxhash`, `zstandard`, `lz4` | `av`, `pillow` (video), `h5py` (ALOHA/robomimic), `mcap` (ROS2), `ml-dtypes` (`bf16`), `torch` (LeRobot) |
| **Go** | `cespare/xxhash/v2`, `klauspost/compress`, `pierrec/lz4/v4`, stdlib `hash/crc32` | None (zero-CGO) |
| **TypeScript (`@wshard/core`)** | `@bokuweb/zstd-wasm` | `xxhash-wasm` (fallback built in) |

---

## Documentation Map

- **[W-SHARD & Cowrie — Closing the Unverified Data Seam in Physical AI](docs/WHY_WSHARD_AND_COWRIE_ROBOTICS.md)** — one-page brief vs. industry standards, robotics failure modes proved on H100, incremental lab adoption ladder, and honest boundaries.
- **[Concrete Architecture & Industry-Standards Wins Guide](docs/ARCHITECTURE_AND_WINS_GUIDE.md)** — exact Shard v2 / `WVID` / `.wpack` wire offsets, zero-`HEAD` S3 Range-GET mechanics, fork-safe PyAV & L2-cache QA internals, CI-executed recipes, and consolidated industry-standards & Drop-with-Numbers ledgers.
- **[Cloud H100 Training Deep Dive](docs/CLOUD_TRAINING_DEEP_DIVE.md)** — 6-run H100 monograph comparing W-SHARD v0.2 + Cowrie v1.3.1 against matched conventional Parquet/AV1/MP4/`.npy` baselines, with companion guides ([AC-JEPA](examples/cloud_training/01_ac_jepa/GUIDE.md), [Flow-ACT](examples/cloud_training/02_flow_policy/GUIDE.md), [VQ-LAM + DataComp-VLM](examples/cloud_training/03_vq_lam/GUIDE.md)).
- **[Robotics v0.2 Wire & API Spec](docs/ROBOTICS_V02_SPEC.md)** — normative specification for `WVID` video, multi-rate/events, overlays, `.wpack`, `wshard qa`, and bridges.
- **[Format Overview](docs/FORMAT.md)** — 64B header, 48B index, namespaces, and identity rules.
- **[Deep Dive](docs/DEEP_DIVE.md)** — architecture and cross-language interop details.
- **[Security](SECURITY.md)** — threat model and reader hardening across Python, Go, JS, and Viewer.
- **[Benchmarks](bench/README.md)** · **[Preregistration](bench/PREREGISTERED_BENCHMARKS.md)** · **[Results & Drop Ledger](bench/RESULTS_V02.md)**
- **[Why not HDF5?](docs/WHY_NOT_HDF5.md)** · **[Why not LeRobot?](docs/WHY_NOT_LEROBOT.md)** · **[FAQ](docs/FAQ.md)** · **[Roadmap](docs/ROADMAP.md)**

## License

Apache-2.0 — see [LICENSE](LICENSE).
