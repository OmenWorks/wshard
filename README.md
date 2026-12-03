<p align="center">
  <a href="https://omenworks.dev/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wshard-banner-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/wshard-banner-light.svg">
      <img alt="W-SHARD — Sealed single-file trajectories for robotics, RL, and world models by OmenWorks" src="docs/assets/wshard-banner-dark.svg" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://omenworks.dev/"><strong>omenworks.dev</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/WHY_WSHARD_AND_COWRIE_ROBOTICS.md">Why W-SHARD</a> &nbsp;&middot;&nbsp;
  <a href="docs/ARCHITECTURE_AND_WINS_GUIDE.md">Architecture &amp; Wins</a> &nbsp;&middot;&nbsp;
  <a href="docs/CLOUD_TRAINING_DEEP_DIVE.md">H100 Training Suite</a> &nbsp;&middot;&nbsp;
  <a href="docs/FORMAT.md">Format Spec</a> &nbsp;&middot;&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/OmenWorks/cowrie">Cowrie (Plane 2)</a>
</p>

---

# W-SHARD

**Cryptographically sealed, single-file trajectories for robotics, RL, and world models — built inside Shard v2 (`Apache-2.0`) with byte-identical Python, zero-CGO Go, and TypeScript/Browser engines.**

One `.wshard` file holds a complete, tamper-evident episode: short-GOP random-access camera video, asynchronous multi-rate `int64` nanosecond sensors, subtask/language events, actions, rewards, and world-model prediction/uncertainty/residual lanes. Derived rollouts attach as zero-duplication overlay shards verified against the source hash, and 100k+ episodes pack into 64-byte-aligned `.wpack` bundles for 2-RTT HTTP/S3 Range-GET training.

---

## Proven Wins vs. Industry Standards

Measured across 6 matched NVIDIA H100 80GB training runs (`DROID`, `XVLA-Soft-Fold`, `TikTok-General`) and AMD Ryzen 7 7700X benchmark suites:

| Capability | Industry Baseline | W-SHARD + Cowrie (`measured` / `derived`) | Receipt |
|---|---|---|---|
| **Multi-rate sensor causality** *(H100 `xvla-soft-fold` + Ryzen B2)* | Raw LeRobot v3 Parquet: **`54.711%` future leaks** (`447,985 / 818,828` rows had `hw_time > frame_ts`) + 4 elapsed-time stopwatches inside `observation.state` | **`0` future leaks** across `221,787` H100 steps (`108` ch) & `10,000` Ryzen queries · **`0.104 ms`** 50 Hz align (`f64` err `6.15e-15`) | [`flow_policy`](examples/cloud_training/receipts/02_flow_policy/receipt_flow_policy.json) · [`RESULTS_V02`](bench/RESULTS_V02.md) |
| **Multimodal storage & selective reads** *(Ryzen B1/B5)* | Parquet+H.264 `466.8 KB` · raw-RGB HDF5 `154.3 MB` · NPZ `196.0 MB` · Parquet Arrow `0.580 ms` · LeRobot PushT `7.68 MB` | **`1.00×` Parquet+MP4** (`466.7 KB` sealed) · **`331×`/`420×`** vs raw-RGB HDF5/NPZ · **`4.16×` faster** reads than Arrow (`0.139 ms`) · PushT **`0.64×`** LeRobot (`4.91 MiB`, `40.04 dB`) | [`v02_results.json`](bench/receipts/v02_results.json) |
| **Random video GOP seek & cloud `.wpack`** *(Ryzen B4 / v0.3)* | Loose dirs: `48.42 ms` 1k enum, `88.68 ms` full decode; `59.36 s` DROID load | **`17.93×` faster** 1k enum (`2.70 ms`, **`7.19×`** vs NPZ) · **`2` HTTP 206 RTTs** (`0.033%` pack, zero `HEAD`) · warm seek **`1` Range-GET** (`1.0000×` GOP bytes, **`46.8×`** decode, `1.89 ms`) · Go **`1,323 ns/op`** (`3 allocs/op`) | [`v03_upgrades.json`](bench/receipts/v03_upgrades.json) · [`RESULTS_V02`](bench/RESULTS_V02.md) |
| **Zero-duplication derived overlays** *(H100 Ex 1–3 + Ryzen B3)* | Same-resolution episode copies (`5.68–272.2 MB`) or unverified Parquet/JSON sidecars | **`32.2×–127.1×` smaller** than same-res copies (**`11,870×`** on local 480p) · **`1.39×–2.28×` smaller** than unverified sidecars · **`7,769×` faster** `lanes=["action"]` (`0.075 ms`) | [`CLOUD_TRAINING_DEEP_DIVE`](docs/CLOUD_TRAINING_DEEP_DIVE.md) |
| **Verified NVMe feature cache & offline audit** *(H100 + [`OmenWorks/cowrie`](https://github.com/OmenWorks/cowrie))* | Raw `.npy` / `.pt` (silently accepts 1-byte bit-rot; `~2.1 GB/s`) & ad-hoc logs | **`1,790.0×`** faster `CWSP` reads vs live H.264 decode (**`31.47×`** warm rerun) · **`3/3`** tamper/drift probes blocked (`+0.29 ms/ep`, `~850 MB/s`) · **`16.6 KB`** offline `CWRF` EvidenceBundles | [`ac_jepa`](examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json) · [`WHY_WSHARD`](docs/WHY_WSHARD_AND_COWRIE_ROBOTICS.md) |
| **Parallel data hygiene & DataComp-VLM** *(H100 Ex 3 + v0.3 QA)* | Uncurated clips (`86` broken MP4s, `94` frozen/corrupt) | **`10/10` DataComp-VLM gates PASS** (`+0.0308` per-ep $R^2$, `-0.0067 → +0.0087` global, `0` action leaks) · **`105.1 eps/s`** parallel `wshard qa` (`480×` lower L2 temp buffers, `0/24` synthetic teleop FPs) | [`vq_lam`](examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json) · [`v03_upgrades.json`](bench/receipts/v03_upgrades.json) |
| **Live 1 kHz control-loop streaming** *(Ryzen B6)* | Unsealed frame dumps | `write_timestep()` **p99 `6.26 µs`** (`160×` headroom for 1 kHz control loops, atomic `fsync`+rename seal) | [`RESULTS_V02`](bench/RESULTS_V02.md) |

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
  | (omen/uncert/resid/   |   | into 1 file w/ 64B    |   |   fork-safe PyAV GOP pool  |
  | event) - 0 duplicated |   | alignment. Entry 0 =  |   | - Go (go/shard/)           |
  | camera video!         |   | meta/pack_index ->    |   |   Zero-CGO, mmap, -race    |
  |                       |   | 2-RTT zero-HEAD open  |   |   clean, 1,323 ns/op LRU   |
  | Fails closed if src   |   | & 1-RTT warm GOP      |   | - JS @wshard/core (js/)    |
  | or overlay tampered   |   | remote video seek!    |   |   Read-only, Zstd WASM,    |
  | (verify_links=True).  |   |                       |   |   browser-clean (0 Node)   |
  +-----------+-----------+   +-----------+-----------+   +-------------+--------------+
              |                           |                             |
              +---------------------------+-----------------------------+
                                          |
                                          v
  DOWNSTREAM CONSUMERS & PLANE 2 PROVENANCE
  +------------------------------------------------------------------------------------+
  | 1. Training & Alignment : ep.align(to="50hz", policy="causal_nearest|linear|hold") |
  |                           0 future leakage + validity masks; fork-safe PyAV pool;  |
  |                           selective lane IO (zero wasted video reads).             |
  | 2. Data Hygiene QA      : `wshard qa <dir|wpack> --profile robotics_teleop` ->     |
  |                           6 calibrated checks at 105.1 eps/s + quarantine JSON.    |
  | 3. Browser Inspector    : viewer/ (231.4 KiB JS + 245.9 KiB WASM, zero install) —  |
  |                           live VERIFIED/TAMPERED seal, WebCodecs GOP canvas,       |
  |                           multi-lane plots + 14D action overlays + event lanes.    |
  | 4. Cowrie (Optional)    : Plane 2 via verbatim `episode_identity == doc_cid`:      |
  |                           16 KB SHA-NI CWSP feature caches + 16.6 KB CWRF audits.  |
  +------------------------------------------------------------------------------------+
```

### Two-Plane Physical-AI Stack (`W-SHARD` + [`Cowrie`](https://github.com/OmenWorks/cowrie))

W-SHARD carries **zero Cowrie runtime dependency** and works standalone across Python, Go, and TypeScript. When paired with **[OmenWorks/cowrie](https://github.com/OmenWorks/cowrie)** (`cowrie-ai==1.3.1`), both formats meet at a single 64-character SHA-256 hash (`W-SHARD episode_identity ≡ Cowrie doc_cid`), giving robotics and world-model pipelines verified 16 KB SHA-NI NVMe backbone feature caches, sticky `0x84` taint / `EPI_ESTIMATED` mixed-pretraining governance, and 16.6 KB offline-verifiable RFC 6962 `CWRF` EvidenceBundles.

---

## Why Teams Adopt W-SHARD

| Robotics Pain Point | How W-SHARD Solves It |
|---|---|
| **Broken multi-file folders & silent bit-rot** (MP4 out of sync with Parquet, partial writes) | **One sealed file per episode.** Atomic temp+`fsync`+rename writes, per-block CRC32C, and a canonical SHA-256 `meta/identity` leaf map over every uncompressed block. |
| **Long-GOP MP4 random-seek cliffs** (random frame sampling decodes 100–250 frames/sample) | **Opaque short-GOP video blocks (`ContentTypeVideo`) + `WVID` index.** Raw H.264/AV1/MJPEG packets sit uncompressed in `signal/<cam>` with a 32-byte-per-frame binary index in `index/<cam>` for exact enclosing-GOP byte seeks. |
| **Record-time resampling destroys sensor timing & leaks future states** | **Native per-channel nanosecond timelines (`time/<lane>/<ch>`) + `event/*` spans.** Align at load time via `ep.align(policy="causal_nearest")` with strict `t_sample <= t_query` causality and explicit validity masks. |
| **Every world-model / embedding / annotation pass duplicates terabytes of camera video** | **First-class derived overlays (`meta/overlay`).** Write only `omen/*`, `uncert/*`, `residual/*`, or `event/*` bound to `parent_identity`. `load_wshard(..., overlays=[...], verify_links=True)` re-hashes both files and fails closed on any mismatch. |
| **100k+ loose episode files kill inodes, directory scans, and S3 LIST/GET costs** | **`.wpack` bundles (`role=0x09`).** Packs episodes 64-byte-aligned with `meta/pack_index` pinned at Entry 0 for 2-RTT zero-`HEAD` remote opens and 1-RTT warm GOP seeks (works cleanly with presigned S3 GET URLs). |
| **Frozen cameras, NaN joints, velocity spikes, and duplicate demos poison training** | **`wshard qa` + zero-install Browser Inspector (`viewer/`).** Calibrated 6-check parallel QA (`strict`, `robotics_teleop`, `web_video`) emits JSON/Markdown reports and quarantine manifests; drop any `.wshard` + overlay into the browser viewer locally. |

W-SHARD complements existing robotics formats with tested native bridges (`wshard.aloha`, `wshard.mcap_bridge`, `wshard.lerobot`, `wshard.dreamer`) so teams keep [LeRobot][lerobot] for Hub distribution, [MCAP][mcap] for live ROS 2 capture, and [HDF5][hdf5] / [Zarr][zarr] where needed.

[lerobot]: https://github.com/huggingface/lerobot
[mcap]: https://mcap.dev/
[zarr]: https://zarr.dev/
[hdf5]: https://www.hdfgroup.org/solutions/hdf5/

---

## Install & 60-Second Tryout

```bash
# Python (core — zero unpublished deps)
pip install "git+https://github.com/OmenWorks/wshard.git#subdirectory=py"

# Local editable install with all robotics extras (PyAV video, HDF5, MCAP, bf16)
git clone https://github.com/OmenWorks/wshard
cd wshard
pip install -e "./py[dev,robotics]"

# Go (zero-CGO)
go get github.com/OmenWorks/wshard/go@latest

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

# Pre-seek lane & channel filter: reads and decompresses only the requested blocks
ep_act = load_wshard("episode.wshard", lanes=["action"], channels=["ctrl"])
assert ep_act.actions["ctrl"].data.shape == (100, 7)
```

### 2. Keyframe-Indexed Video Blocks (`ContentTypeVideo` + `WVID`)

Store short-GOP H.264, AV1, or MJPEG bitstreams uncompressed in `signal/<cam>` (`ContentTypeVideo = 0x0008`) alongside a fixed-stride `16 + 32×N` byte binary index `index/<cam>` (`WVID` v1). Both blocks are sealed inside `meta/identity`, and `read_video_frames()` seeks and decodes **only the minimal enclosing GOP** via a fork-safe PyAV decoder pool:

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

# Causal alignment: strictly t_sample <= t_query; returns per-channel validity masks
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
- **ROS 2 / MCAP (`wshard.mcap_bridge`):** `mcap_to_wshard(mcap_path, output_path)` decodes JSON and OMG XCDR1 (`cdr`) ROS 2 messages (`JointState`, `Imu`, `Image`, `CompressedImage`, `Twist`, `TwistStamped`, `Float32MultiArray`, `Float64MultiArray`, `String`) into native per-topic `time/<lane>/<ch>` timelines and `event/*` tracks.
- **LeRobot (`wshard.lerobot`):** `convert_dataset` and `WShardDatasetReader` support all 13 W-SHARD dtypes (including `uint16` depth), preserve `meta.fps` in `ep.timebase`, support short-GOP `video_codec` blocks, and enforce a per-instance byte-capped LRU cache (`cache_max_mb`, default 512 MiB).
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
import "github.com/OmenWorks/wshard/go/shard"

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

// .wpack packing & RangeReader access (dual-budget LRU: 1,323 ns/op, 3 allocs/op)
err = shard.PackWShards("dataset.wpack", paths, shard.PackOptions{})
pack, err := shard.OpenWPack("dataset.wpack")
```

### TypeScript Core (`@wshard/core`) & Zero-Install Browser Inspector (`viewer/`)

`@wshard/core` is a browser-clean, zero-Node-builtin reader powering [`viewer/`](viewer/) (`231.4 KiB` JS + `245.9 KiB` WASM). Drop any `.wshard` + derived overlay into `viewer/index.html` for live 8-state cryptographic verification, WebCodecs full-GOP H.264/AV1 or MJPEG/RGB playback, synchronized multi-rate Canvas 2D telemetry plots, 14D `action/*` overlays, and `event/*` swimlanes:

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

## Cloud H100 Training Suite (`DROID` · `XVLA-Soft-Fold` · `TikTok-General`)

Three real-world multimodal training pipelines (`55.95 GB` full ingested raw across `5,751` episodes packed into `19.33 GB` of sealed `.wpack` bundles; identical `quarantine.json` splits applied across both arms) validated on an NVIDIA H100 80GB against conventional Parquet + AV1 MP4 + `.npy` + loose MP4 directories with committed JSON receipts and 100% offline-verifiable 16.6 KB Cowrie `.cwrf` EvidenceBundles:

| Pipeline & Guide | Corpus (`Full Raw → .wpack`) | Headline Result (`measured` / `derived`) | Receipts |
|---|---|---|---|
| **1. Action-Conditioned Visual JEPA** ([Guide](examples/cloud_training/01_ac_jepa/GUIDE.md)) | `lerobot/droid_1.0.1` (3,000 eps, 2 cams)<br>`13.98 GB → 2.66 GB` (`5.26×`; 2,314 matched = `9.09 GB`) | **`1,790.0×`** verified `CWSP` reads vs live decode (**`31.47×`** warm rerun) · **`3/3`** tamper probes blocked (`+0.29 ms/ep`) · **`32.2×` same-res overlay dedup** (`353.6 KB` vs `11.40 MB`) · both arms `8/10` gates (`E1.G3`/`E1.G5` under-trained model misses) | [receipt](examples/cloud_training/receipts/01_ac_jepa/receipt_ac_jepa.json) · [conv A/B](examples/cloud_training/receipts/conv_01_ac_jepa/receipt_conv_ac_jepa.json) |
| **2. Conditional Flow-Matching Policy** ([Guide](examples/cloud_training/02_flow_policy/GUIDE.md)) | `lerobot/xvla-soft-fold` (500 bimanual eps)<br>`28.64 GB → 15.97 GB` (`1.79×`; 95 matched = `21.87 GB`) | **`0` future-timestamp leaks** (`221,787` steps) vs **`54.711%`** leaks + 4 state stopwatches in raw Parquet · **`127.1×` same-res overlay dedup** (`2.14 MB` vs `272.2 MB`) · disclosed: v0.2 QA over-quarantined `405/500` (`81%`, identical `95`-ep split on both arms); both `9/10` (`E2.G3` `-47.3%` vs `-50%`) | [receipt](examples/cloud_training/receipts/02_flow_policy/receipt_flow_policy.json) · [conv A/B](examples/cloud_training/receipts/conv_02_flow_policy/receipt_conv_flow_policy.json) |
| **3. VQ Latent Action World Model + DataComp-VLM** ([Guide](examples/cloud_training/03_vq_lam/GUIDE.md)) | `Shofo/shofo-tiktok-general-small` + DROID<br>`13.33 GB → 705.0 MB` (`18.90×` lossy `224p@10fps, crf=23`) | **`10/10` gates PASS** · `86` corrupt MP4s + `94` QA clips isolated · **`+0.0308` per-ep $R^2$** (`-0.0067 → +0.0087` global) zero-shot Franka probe (`0` action leaks, `0x84` taint) · **`80.9×` same-res overlay dedup** (`70.2 KB` vs `5.68 MB`) | [receipt](examples/cloud_training/receipts/03_vq_lam/receipt_vq_lam.json) · [conv A/B](examples/cloud_training/receipts/conv_03_vq_lam/receipt_conv_vq_lam.json) |

Full comparative monograph and receipts: **[`docs/CLOUD_TRAINING_DEEP_DIVE.md`](docs/CLOUD_TRAINING_DEEP_DIVE.md)**.

---

## Security & Reader Hardening

Untrusted `.wshard` and `.wpack` files are verified fail-closed across Python, Go, TypeScript, and the Browser Inspector ([`SECURITY.md`](SECURITY.md)):

- **Decompression bomb & pre-alloc defense:** Bounded streaming ZSTD (`WithDecoderMaxMemory`, 64 KiB chunks, RFC 8878 single-frame header validation before WASM) and LZ4 ratio guards (`orig_size <= disk_size * 255 + 16`).
- **Zero-tolerance integrity:** Unconditional CRC32C checks, canonical UTF-8 `meta/identity` across Python/Go/JS, and fail-closed `verify_links=True` overlay verification.
- **Container, fork & DOM safety:** Non-overlapping spans, duplicate block rejection, `WVID` `MAX_VIDEO_PACKET_GAP_BYTES=64` & `MAX_VIDEO_GOP_BYTES=256 MiB`, POSIX `os.register_at_fork` hygiene across `WPackReader` and `_DecoderPool`, symlink/path-traversal guards, `allow_pickle=False` in `dreamer.py`, and full HTML escaping in `viewer/`.

---

## Testing & Dependencies

```bash
cd go && go test -race -count=1 ./... && go vet ./...   # Go (zero-CGO, race detector)
cd py && pytest tests/ -v                               # Python (incl. live doc snippets & Go interop)
cd js && npm ci && npm run build && npm test            # @wshard/core (incl. all 6 golden fixtures)
cd viewer && npm ci && npm run build && npm test        # Browser inspector (231.4 KiB JS + 245.9 KiB WASM)
cd golden && go run generate.go                         # Regenerate golden fixtures (CI enforces 0 drift)
```

| Language | Core Dependencies | Optional Extras |
|---|---|---|
| **Python** | `numpy`, `crc32c`, `xxhash`, `zstandard`, `lz4` | `av`, `pillow` (video), `h5py` (ALOHA/robomimic), `mcap` (ROS 2), `ml-dtypes` (`bf16`), `torch` (LeRobot) |
| **Go** | `cespare/xxhash/v2`, `klauspost/compress`, `pierrec/lz4/v4`, `edsrzf/mmap-go` | None (zero-CGO) |
| **TypeScript (`@wshard/core`)** | `@bokuweb/zstd-wasm` | `xxhash-wasm` (fallback built in) |

---

## Documentation Map

- **[W-SHARD & Cowrie — Closing the Unverified Data Seam in Physical AI](docs/WHY_WSHARD_AND_COWRIE_ROBOTICS.md)** — executive brief, robotics failure modes proved on H100, and incremental lab adoption ladder.
- **[Concrete Architecture & Industry-Standards Wins Guide](docs/ARCHITECTURE_AND_WINS_GUIDE.md)** — Shard v2 / `WVID` / `.wpack` wire offsets, zero-`HEAD` S3 Range-GETs, fork-safe PyAV & L2-cache QA internals, and CI-executed recipes.
- **[Cloud H100 Training Deep Dive](docs/CLOUD_TRAINING_DEEP_DIVE.md)** — 6-run H100 monograph with companion guides ([AC-JEPA](examples/cloud_training/01_ac_jepa/GUIDE.md), [Flow-ACT](examples/cloud_training/02_flow_policy/GUIDE.md), [VQ-LAM + DataComp-VLM](examples/cloud_training/03_vq_lam/GUIDE.md)).
- **[Robotics v0.2 Wire & API Spec](docs/ROBOTICS_V02_SPEC.md)** · **[Format Overview](docs/FORMAT.md)** · **[Deep Dive](docs/DEEP_DIVE.md)** · **[Security](SECURITY.md)**
- **[Benchmarks](bench/README.md)** · **[Results](bench/RESULTS_V02.md)** · **[Why not HDF5?](docs/WHY_NOT_HDF5.md)** · **[Why not LeRobot?](docs/WHY_NOT_LEROBOT.md)** · **[FAQ](docs/FAQ.md)** · **[Roadmap](docs/ROADMAP.md)**

---

## OmenWorks

Built by **[Femi Adeniran](https://femiadeniran.com/)** at **[OmenWorks](https://omenworks.dev/)** (`Apache-2.0` — see [LICENSE](LICENSE)):

- **Repositories:** [`OmenWorks/wshard`](https://github.com/OmenWorks/wshard) · [`OmenWorks/cowrie`](https://github.com/OmenWorks/cowrie) · [`phenomenon0/eureka-engine`](https://github.com/phenomenon0/eureka-engine) ([live browser WebGPU runtime](https://phenomenon0.github.io/eureka-engine/))
- **Proof Hub & Writing:** [omenworks.dev](https://omenworks.dev/) · [omenworks.dev/benchmarks](https://omenworks.dev/benchmarks) · [Mostly Quantized](https://mostlyquantized.com/)
