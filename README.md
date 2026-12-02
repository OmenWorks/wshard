# WShard

One-file episodes for robots, RL, and world models.

A `.wshard` file stores one sealed episode: observations (raw tensors or
keyframe-indexed video bitstreams), actions, multi-rate sensor timelines,
event/subtask spans, rewards, termination/truncation flags, and optional
world-model prediction, uncertainty, and residual lanes. Derived lanes can live
inside the episode or in separate cryptographically linked overlay shards, and
finished episodes can be packed into 64-byte-aligned `.wpack` bundles for
2-RTT HTTP 206 / S3 Range-GET access.

```
episode.wshard (role=0x05)
├── meta/wshard              → {"endianness": "little", "format": "W-SHARD", "residual_edges": "pad", "version": "0.2"}
├── meta/episode             → {"episode_id": "ep_001", "env_id": "Manip-v2", "length_T": 500}
├── meta/channels            → sorted channel & video descriptors
├── signal/cam_front         → H.264 / AV1 / MJPEG short-GOP bitstream (ContentTypeVideo, uncompressed)
├── index/cam_front          → WVID v1 frame & keyframe table [16 + 32×500 B]
├── signal/joint_pos         → [500, 7] float32           (32-byte aligned)
├── time/signal/imu          → [2000] int64               (200 Hz asynchronous sensor timeline, ns)
├── action/ctrl              → [500, 7] float32
├── event/subtasks           → wshard.event.v1 JSON       (timestamped subtask / language intervals)
├── reward / done / truncation → [500] float32 / bool / bool
├── omen/joint_pos/dreamer   → [500, 7] float32           (model predictions)
├── uncert/joint_pos/dreamer/std → [500, 7] float32       (uncertainty)
├── residual/joint_pos/sign2nddiff → packed bits          (residual encoding)
└── meta/identity            → canonical SHA-256 leaf map over all uncompressed blocks
```

## Try it in 60 seconds

```bash
git clone https://github.com/phenomenon0/wshard
cd wshard
pip install -e "./py[dev,bf16,hdf5]"

python examples/write_cartpole.py
python examples/read_cartpole.py
wshard inspect examples/cartpole.wshard
wshard verify examples/cartpole.wshard --identity
wshard qa examples/cartpole.wshard
```

## Why WShard?

Robotics and RL trajectory data has good ecosystems for adjacent jobs, but lacked
a small, neutral binary container focused on **self-contained, cryptographically
sealed episodes plus derived world-model lanes**:

- **One file = one sealed episode.** `meta/identity` commits to the SHA-256 of
  every block's uncompressed bytes in canonical JSON (`glyph SPEC-CANON`), so
  `episode_identity` is identical across `none`, `zstd`, and `lz4` layouts and
  across Python and Go writers.
- **Per-block compression & zero-copy alignment.** Zstd or LZ4 tensor blocks,
  leave small vectors raw, keep encoded video uncompressed for direct byte-range
  seeks, and align blocks to 32 or 64 bytes for `mmap()`.
- **O(1) xxHash64 block lookup & selective lane reads.** Scan 48-byte index slots
  and seek straight to `lanes=["action"]` or `channels=["joint_pos"]` without
  touching camera payloads.
- **Publish-once streaming writer.** Record a live control loop step by step;
  `end_episode()` writes, seals `meta/identity`, `fsync`s, and atomically renames
  off `.partial`.
- **Cross-language.** Full readers and writers in Python and Go, plus a hardened
  read-only TypeScript/browser reader (`@wshard/core`) powering `viewer/`.

## What WShard is not

WShard is not a database, a pub/sub transport, or a training framework. It does
not try to replace [LeRobot][lerobot], [MCAP][mcap], [Zarr][zarr], [HDF5][hdf5],
or Parquet:

| When you want… | Reach for… |
|---|---|
| Hugging Face Hub-hosted robotics datasets | [LeRobot][lerobot] (Parquet + MP4) |
| Live pub/sub ROS2 recording bags | [MCAP][mcap] |
| Chunked N-dimensional arrays on cloud storage | [Zarr][zarr] |
| General-purpose scientific array storage | [HDF5][hdf5] |
| Sealed episode files with video GOP seeks, multi-rate alignment, derived overlays, `.wpack` Range-GET bundles, and world-model lanes | WShard |

WShard provides tested importers/adapters for ALOHA/ACT & robomimic HDF5,
ROS2/MCAP, LeRobot, and DreamerV3 NPZ.

[lerobot]: https://github.com/huggingface/lerobot
[mcap]: https://mcap.dev/
[zarr]: https://zarr.dev/
[hdf5]: https://www.hdfgroup.org/solutions/hdf5/

## Install

```bash
# Python
pip install "git+https://github.com/phenomenon0/wshard.git#subdirectory=py"

# TypeScript read-only reader (@wshard/core)
git clone https://github.com/phenomenon0/wshard
cd wshard/js && npm ci && npm run build

# Go
go get github.com/phenomenon0/wshard/go@latest
```

## Quick Start

### Python (read, selective lane read, write)

```python
from wshard import load_wshard, save_wshard, verify_identity
from wshard.types import Episode, Channel, DType
import numpy as np

# Write a sealed episode
ep = Episode(id="ep_001", length=100)
ep.env_id = "ManipulationEnv-v2"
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

# Verify cryptographic seal and selectively read only the action lane
digest = verify_identity("episode.wshard")
ep_act = load_wshard("episode.wshard", lanes=["action"], channels=["ctrl"])
assert ep_act.actions["ctrl"].data.shape == (100, 7)
```

### Streaming (live control-loop recording)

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
    w.end_episode()  # write, seal with meta/identity, fsync, rename off .partial
```

`write_timestep` buffers in RAM (bounded by `max_timesteps`); `end_episode()`
writes each contiguous block once and seals `meta/identity`. Passing
`flush_interval` raises an error rather than pretending to flush incrementally;
for hours-long crash-tolerant recording, use `ChunkedEpisodeWriter`.

### TypeScript (`@wshard/core` read-only Node.js & browser reader)

`@wshard/core` is a hardened read-only reader for Node.js and browsers (powering
[`viewer/`](viewer/)). Episodes are written by Python or Go; TypeScript reads
tensors, verifies CRC32C and `meta/identity`, and slices minimal enclosing video
GOPs for WebCodecs:

```typescript
import { WShardReader, parseVideoIndex } from '@wshard/core';

// Open from a file path (Node.js) or ArrayBuffer/Uint8Array (Browser & Node.js)
const reader = await WShardReader.open('episode.wshard');
const verifiedHex = await reader.verifyIdentity();   // verifies canonical meta/identity + SHA-256 leaves

const obs = await reader.getSignalFloat32_2D('state', 4);
const act = await reader.getActionFloat32_2D('ctrl', 2);

// For Robotics v0.2 video channels: seek only the minimal enclosing GOP for frame 42
if (reader.hasBlock('index/cam_front')) {
  const { gop, packets } = await reader.getVideoGopPackets('cam_front', 42);
  const rawIdx = await reader.readBlock('index/cam_front');
  const wvid = parseVideoIndex(rawIdx);
  console.log(verifiedHex, wvid.frameCount, gop.keyframeIdx, packets.length);
}
await reader.close();
```

### Go

```go
import "github.com/phenomenon0/wshard/go/shard"

// Write (seals meta/identity automatically)
ep := &shard.WShardEpisode{
    ID:      "ep_001",
    EnvID:   "ManipulationEnv-v2",
    LengthT: 100,
    Observations: map[string]*shard.WShardChannel{
        "joint_pos": {Name: "joint_pos", DType: "f32", Shape: []int{7}, Data: jointBytes},
    },
    Actions: map[string]*shard.WShardChannel{
        "ctrl": {Name: "ctrl", DType: "f32", Shape: []int{7}, Data: ctrlBytes},
    },
    Rewards: rewards,
}
err := shard.CreateWShard("episode.wshard", ep)

// Verify seal & selectively read with overlays
id, err := shard.VerifyIdentity("episode.wshard")
loaded, err := shard.OpenWShardWithOptions("episode.wshard", shard.OpenWShardOptions{
    Lanes: []string{"signal", "action"},
})
```

## Robotics v0.2

All Robotics v0.2 features build strictly inside the unchanged Shard v2 binary
container (`meta/wshard.version = "0.1"` when unused so existing v0.1 files keep
100% bit-identical identities, `"0.2"` when any v0.2 feature is active). Full
wire specification: [`docs/ROBOTICS_V02_SPEC.md`](docs/ROBOTICS_V02_SPEC.md).

### 1. Keyframe-indexed video blocks (`ContentTypeVideo` + `WVID`)

Store short-GOP H.264, AV1, or MJPEG bitstreams uncompressed in `signal/<cam>`
(`ContentTypeVideo = 0x0008`) alongside a fixed-stride `16 + 32×N` byte binary
`index/<cam>` (`WVID` v1), both committed into `meta/identity`. Random-access
training reads seek and decode only the minimal enclosing GOP:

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

# Seek-only GOP read: fetches header, index/cam_front, and ONLY the GOP containing frame 25
sampled = read_video_frames("video_ep.wshard", "cam_front", [25])
assert sampled.shape == (1, 64, 64, 3)
```

### 2. Multi-rate sensor timelines, event spans & causal alignment

Store sensors at their native rates (`time/<lane>/<ch>` `int64` nanoseconds),
attach canonical JSON subtask/language annotations (`event/<name>`,
`wshard.event.v1`), and align on load with zero future leakage:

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

aligned, masks = load_wshard("multirate.wshard").align(
    to="50hz", policy="causal_nearest", return_masks=True,
)
active = aligned.active_events("subtasks")
assert aligned.observations["imu"].data.shape[0] == aligned.length
assert active[0][0].label == "reach"
```

### 3. Fail-closed derived overlays, `.wpack` bundles & `wshard qa`

Attach world-model `omen/*`, `uncert/*`, `residual/*`, or `event/*` lanes
without duplicating raw camera data (`save_overlay` commits `parent_identity`
into `meta/overlay`, verified fail-closed on load), pack episodes into a
64-byte-aligned `.wpack` archive (`role=0x09`) for 2-RTT Range-GET reads, and
run automated data-hygiene checks (`wshard qa`):

```python
from wshard import (
    Episode, Channel, DType, save_overlay, load_wshard,
    pack_wshards, WPackReader, run_qa,
)
import numpy as np

# 1. Derived overlay shard bound cryptographically to episode.wshard
ov = Episode(id="ep_001", length=T)
ov.omens["joint_pos"] = {
    "wm_v1": Channel(
        name="joint_pos", dtype=DType.FLOAT32, shape=[7],
        data=np.zeros((T, 7), dtype=np.float32),
    )
}
save_overlay(ov, "ep_001.overlay.wshard", parent_path="episode.wshard", overlay_kind="world_model")

merged = load_wshard(
    "episode.wshard",
    overlays=["ep_001.overlay.wshard"],
    lanes=["action", "omen"],
    verify_links=True,   # re-hashes both parent and overlay identities on disk
)
assert "wm_v1" in merged.omens["joint_pos"]

# 2. Pack sealed episodes into a .wpack bundle and read a single channel via RangeReader
pack_wshards(["episode.wshard"], "dataset.wpack")
with WPackReader("dataset.wpack") as pack:
    sub = pack.load_episode("ep_001", lanes=["action"], channels=["ctrl"])
    assert sub.actions["ctrl"].data.shape == (T, 7)

# 3. Automated 6-check robotics hygiene QA (integrity, nan_inf, frozen_frames,
#    velocity_spikes, timestamps, duplicates)
report = run_qa("dataset.wpack")
assert report.failed == 0
```

### 4. Robotics ecosystem bridges

- **ALOHA / ACT & robomimic HDF5 (`wshard.aloha`):**
  `aloha_hdf5_to_wshard(hdf5_path, output_path, video_codec="h264"|"mjpeg"|None)`
  auto-detects `/observations` (ALOHA, including `compress=True` zero-recompression
  MJPEG passthrough) and `/data/demo_*` (robomimic), sealing provenance with source
  SHA-256.
- **ROS2 / MCAP (`wshard.mcap_bridge`):**
  `mcap_to_wshard(mcap_path, output_path)` decodes JSON and OMG XCDR1 (`cdr`)
  ROS2 messages (`JointState`, `Imu`, `Image`, `CompressedImage`, `Twist`,
  `TwistStamped`, `Float32MultiArray`, `Float64MultiArray`, `String`) into native
  per-topic `time/<lane>/<ch>` timelines and `event/*` tracks.
- **LeRobot (`wshard.lerobot`):**
  `convert_dataset` and `WShardDatasetReader` support all 13 WShard dtypes
  (including `uint16` depth maps), preserve `meta.fps` in `ep.timebase`, support
  short-GOP `video_codec` blocks, and enforce a per-instance byte-bounded LRU
  cache (`cache_max_mb`, default 512 MiB).
- **DreamerV3 NPZ (`wshard.convert` / `wshard.dreamer`):**

```python
from wshard import load, save

ep = load("dreamer_episode.npz")    # safe allow_pickle=False NPZ load
save(ep, "episode.wshard")
```

## Other Core Features

### Chunked Episodes

Split hours-long recordings across chained files where chunk `N` commits to
`prev_identity` of chunk `N - 1`:

```python
from wshard.chunked import (
    ChunkedEpisodeWriter, validate_chunk_chain, validate_chunk_continuity,
)

writer = ChunkedEpisodeWriter("data/ep_001", "ep_001", chunk_size_t=1000)
writer.write_episode_chunked(long_episode)
manifest_path = writer.finalize_manifest()

validate_chunk_continuity(writer.manifest)            # gaps, duplicates, ranges
validate_chunk_chain(writer.manifest, "data/ep_001")  # re-hashes and verifies prev_identity links
```

### Multi-modal observations

```python
from wshard import add_multimodal_observation, get_multimodal_observations
from wshard.types import Modality

add_multimodal_observation(ep, "camera_0", Modality.RGB, rgb_channel)
add_multimodal_observation(ep, "camera_0", Modality.DEPTH, depth_channel)
add_multimodal_observation(ep, "wrist", Modality.PROPRIOCEPTION, joint_channel)

rgb_channels = get_multimodal_observations(ep, modality=Modality.RGB)
```

### Residual compression

```python
from wshard.residual import compute_sign2nd_diff, pack_residual_bits

residual = compute_sign2nd_diff(signal)   # 1-D signal -> {-1, 0, +1} array
packed = pack_residual_bits(residual)     # 1 bit per element
```

## Format Overview

64-byte header, 48-byte index entries, aligned data blocks on Shard v2 (`role = 0x05`
for `.wshard` episodes and overlays; `role = 0x09` for `.wpack` dataset bundles).

```
[Header 64B] [Index N×48B] [String Table] [Padding] [Aligned Data Blocks...]
```

| Prefix / Block | Content |
|---|---|
| `meta/` | Canonical JSON (`meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`, `meta/identity`) |
| `signal/` | Observation tensors or uncompressed `ContentTypeVideo` (`0x0008`) bitstreams |
| `index/` | `WVID` v1 binary video frame/keyframe tables (`ContentTypeBlob = 0x000A`) |
| `action/` | Action tensors |
| `time/` | Episode (`time/ticks`, `time/timestamps_ns`) and per-channel (`time/<lane>/<ch>`) timelines |
| `event/` | Subtask / language / contact segments (`wshard.event.v1`) |
| `omen/` | Model prediction tensors |
| `uncert/` | Uncertainty estimates |
| `residual/` | Packed residual encodings |
| `reward` / `done` / `truncation` | Scalar reward (`f32`), terminal (`bool`), and horizon truncation (`bool`) |

13 data types: `f32`, `f64`, `f16`, `bf16`, `i64`, `i32`, `i16`, `i8`, `u64`, `u32`, `u16`, `u8`, `bool`.

See [`docs/FORMAT.md`](docs/FORMAT.md), [`docs/ROBOTICS_V02_SPEC.md`](docs/ROBOTICS_V02_SPEC.md),
and [`docs/DEEP_DIVE.md`](docs/DEEP_DIVE.md) for byte-level specifications, and
[`bench/`](bench/) for preregistered write/read, GOP seek, Range-GET, and QA benchmarks.

## Cross-language parity

- Go and Python writers emit identical 64-hex `episode_identity` digests across
  v0.1 and Robotics v0.2 episodes and overlays.
- `golden/generate.go` produces committed reference `.wshard` fixtures in
  [`golden/`](golden/); Go, Python, and TypeScript (`@wshard/core`) verify CRC32C,
  xxHash64, tensor values, and `meta/identity` against `golden/golden_hashes.json`
  on every CI run.

```
CRC32C("hello")          = 0x9a71bb4c
xxHash64("signal/obs")   = 0x86f8c8413116a0ae
```

## CLI

After `pip install`, the `wshard` command (or `python -m wshard`) provides 8 subcommands:

```bash
wshard inspect episode.wshard                      # block inventory (also inspects .wpack bundles)
wshard verify episode.wshard --identity            # streaming CRC32C + SHA-256 meta/identity check
wshard qa dataset_dir/ --json qa.json --quarantine quarantine.json
wshard pack episodes_dir/ -o dataset.wpack         # 64B-aligned .wpack bundle for Range-GET
wshard unpack dataset.wpack -o extracted_dir/      # bit-exact verified unpack
wshard convert input.npz output.wshard             # DreamerV3 NPZ <-> WShard
wshard export episode.wshard --format dreamer
wshard doctor                                      # version + dependency status
```

## Synchronized Browser Episode Inspector (`viewer/`)

[`viewer/`](viewer/) is a zero-upload client-side browser inspector powered by
`@wshard/core`. Drop any v0.1 or Robotics v0.2 `.wshard` file in to inspect its
live SHA-256 `verifyIdentity()` seal status, metadata/provenance/overlay cards,
sortable block inventory, WebCodecs H.264/AV1, MJPEG, or raw RGB/depth camera
frames, synchronized multi-rate Canvas 2D plots (with `omen/*` predictions,
`uncert/*` `±std` bands, and `residual/*` ticks), and `event/*` swimlanes:

```bash
cd viewer && npm ci && npm run build && npm test
```

## Testing

```bash
# Python (unit, v0.2, bridges, QA, live doc snippets)
cd py && pytest tests/ -v

# TypeScript (@wshard/core read-only reader)
cd js && npm ci && npm run build && npm test

# Browser viewer
cd viewer && npm ci && npm run build && npm test

# Go (with race detector)
cd go && go test -race -count=1 ./...

# Regenerate golden fixtures (CI checks for zero drift)
cd golden && go run generate.go
```

## Dependencies

| Language | Core Dependencies |
|----------|------------------|
| Python | `numpy`, `crc32c`, `xxhash`, `zstandard`, `lz4` |
| TypeScript (`@wshard/core`) | `@bokuweb/zstd-wasm`, `xxhash-wasm` (optional) |
| Go | `cespare/xxhash/v2`, `klauspost/compress`, `pierrec/lz4/v4`, stdlib `hash/crc32` |

Optional Python extras: `ml-dtypes` (`bf16`), `av` & `Pillow` (`wshard.video` H.264/AV1/MJPEG),
`h5py` (ALOHA/robomimic/HDF5), `mcap` (ROS2/MCAP), `torch` (PyTorch / LeRobot).

## Status & Known Limitations

**Beta (`robotics-v02`).** The container, cryptographic identity, and v0.2 wire
extensions are locked by cross-language golden and parity tests, while APIs may
still refine before 1.0:

- **No Arrow / Polars / DuckDB zero-copy bridge** yet.
- **No mandatory schema registry** — block-name conventions remain advisory.
- **TypeScript (`@wshard/core`) is intentionally read-only** — episodes and `.wpack`
  bundles are written from Python or Go.

## Docs

- [Format at a glance](docs/FORMAT.md) — 64B header, 48B index, namespaces, and identity rules.
- [Robotics v0.2 Spec](docs/ROBOTICS_V02_SPEC.md) — normative wire & API spec for `WVID` video, multi-rate/events, overlays, `.wpack`, `wshard qa`, and bridges.
- [Deep Dive](docs/DEEP_DIVE.md) — architecture and cross-language interop details.
- [FAQ](docs/FAQ.md) — common design and operational questions.
- [Roadmap](docs/ROADMAP.md) — completed milestones and open items.
- [Why not HDF5?](docs/WHY_NOT_HDF5.md) — tradeoffs vs HDF5.
- [Why not LeRobot?](docs/WHY_NOT_LEROBOT.md) — dataset publishing vs runtime episode shards.
- [Security](SECURITY.md) — threat model and shipped reader hardening.
- [Benchmarks](bench/README.md) — preregistered benchmark suites and receipts.

## License

MIT — see [LICENSE](LICENSE).
