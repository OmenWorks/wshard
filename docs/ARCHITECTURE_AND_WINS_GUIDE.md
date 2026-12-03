# W-SHARD & Cowrie — Concrete Architecture Guide & Industry-Standards Wins Ledger

**Audience:** Principal Systems Engineers, Robotics Infrastructure Teams & Technical Due Diligence  
**Companion Thesis:** [`WHY_WSHARD_AND_COWRIE_ROBOTICS.md`](WHY_WSHARD_AND_COWRIE_ROBOTICS.md) (one-page brief, robotics failure modes, investor/lab adoption ladder, and honest boundaries)  
**Primary Receipt Families:**
- **Local Container & Robotics Suites B1–B7 (AMD Ryzen 7 7700X):** [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md) · [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json) · [`bench/receipts/v02_b1_recheck_and_drop_probes.json`](../bench/receipts/v02_b1_recheck_and_drop_probes.json)
- **Cloud H100 6-Run Matched Format A/B (`cowrie-h100`):** [`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md) · [`examples/cloud_training/receipts/`](../examples/cloud_training/receipts/)
- **Runtime Cache, Fork-Safety & QA Engineering Receipts:** [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json) (`bench/bench_v03.py`)

> **Verification Guarantee:** Every Python recipe in Section 04 (except the Cowrie bridge snippet marked with optional `cowrie-ai==1.3.1` imports) is live-executed in CI by [`py/tests/test_docs.py`](../py/tests/test_docs.py). Headline benchmarks measure **W-SHARD + Cowrie vs. industry standards**; internal runtime optimization receipts appear cleanly in the implementation ledger.

---

## 01 · System Architecture & Exact Binary Wire Anatomy

W-SHARD and Cowrie form a strictly two-plane physical-AI data stack with **zero core runtime coupling** and **one 64-hex SHA-256 identity seam**:

- **Plane 1 — W-SHARD (`wshard`, zero Cowrie dependency):** Single-file sealed `.wshard` episodes (`role=0x05`) and 64-byte-aligned `.wpack` cloud bundles (`role=0x09`) built inside unchanged **Shard v2** (`SHRD`, `version=2`), with byte-identical canonical hashing verified in CI across Python, zero-CGO Go, and TypeScript/Browser golden fixtures (`golden/generate.go`).
- **Plane 2 — Cowrie (`cowrie-ai==1.3.1`, optional):** Canonical provenance frames (`COWR`), 16 KB hardware SHA-NI `CWSP` feature-cache pages pinned verbatim to W-SHARD's 64-hex `episode_identity ≡ doc_cid`, sticky taint (`0x84`) / epistemic (`EPI_ESTIMATED`) boundaries, hash-chained `.cwwal` ledgers, and 16.6 KB RFC 6962 `CWRF` EvidenceBundles verified 100% offline via native Rust `cowrie verify-bundle`.

### 1.1 Exact Shard v2, `WVID` v1, and `.wpack` Byte Contracts

1. **64-Byte Shard v2 Header (one CPU cache line, little-endian):**
   - `magic = "SHRD"` (`[0:4]`), `version = 2` (`[4]`), `role` (`[5]`: `0x04` chunked manifest, `0x05` `.wshard`, `0x09` `.wpack`), `flags` (`[6:8]`: `SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES`; Go writers also set `SHARD_FLAG_LITTLE_ENDIAN`), `alignment` (`[8]`: literal byte value in `{0, 16, 32, 64}`; default `32` `.wshard`, `64` `.wpack`), `compression_default` (`[9]`: `0=NONE`, `1=ZSTD`, `2=LZ4`), `index_entry_size = 48` (`[10:12]`), `entry_count` (`[12:16]`), `string_table_offset` (`[16:24]`: `64 + entry_count * 48`, capped at `100 MiB`), `data_section_offset` (`[24:32]`), `schema_offset` (`[32:40]`: reserved `0`), `total_file_size` (`[40:48]`), `reserved = 0x00` (`[48:64]`).
2. **48-Byte `IndexEntry` (`entry_count` entries starting at offset `64`):**
   - `name_hash` (`u64` `xxHash64` with `seed = 0`, `[0:8]`; parsers decode exact UTF-8 names, reject duplicates, and resolve lookups by exact UTF-8 equality), `name_offset` (`u32`, `[8:12]`), `name_len` (`u16`, `[12:14]`), `flags` (`u16` compression/chunked bits only: `0x0001 COMPRESSED`, `0x0002 ZSTD`, `0x0004 LZ4`, `0x0008 CHUNKED`, `[14:16]`), `data_offset` (`u64`, `[16:24]`), `disk_size` (`u64`, `[24:32]`), `orig_size` (`u64`, `[32:40]`), `checksum` (`u32` `CRC32C` Castagnoli over **uncompressed** bytes, `[40:44]`; verified unconditionally whenever `SHARD_FLAG_HAS_CHECKSUMS` is set, rejecting zeroed-CRC tampering), `reserved` (`u32`, `[44:48]`, with **lower 16 bits `[44:46]` storing `ContentType`**).
3. **`WVID` v1 Binary Video Index (`index/<cam>`) & Uncompressed `signal/<cam>` GOP Spans:**
   - `16 B` header (`<4sHHII`: `magic="WVID"` `[0:4]`, `version=1` `u16` `[4:6]`, **`entry_size=32` `u16` `[6:8]` strictly enforced `== 32` across Go/Py/TS**, `frame_count` `u32` `[8:12]`, `flags=0` `u32` `[12:16]`), followed by `frame_count × 32 B` fixed records (`frame_idx: u32`, `flags: u32` with `bit 0 = keyframe`, `pts_ns: i64`, `byte_offset: u64`, `byte_len: u32`, `reserved: u32`).
   - Video bitstreams in `signal/<cam>` (`ContentTypeVideo = 0x0008`) forbid B-frames (`bf=0`, enforcing `DTS == PTS`), prepend in-band headers (`repeat-headers=1` Annex-B `SPS/PPS` on every H.264 IDR; low-delay OBU on AV1), record `(codec, W, H, pix_fmt, gop_size, codec_config_b64)` in `meta/channels`, and stay **strictly uncompressed (`COMPRESS_NONE`)** so local mmap and remote HTTP 206 decode any enclosing GOP standalone (`ep.offset + sig.data_offset + gop.byte_offset`).
4. **Canonical Identity (`meta/identity`) & Parent-Bound Overlays (`meta/overlay`):**
   - Written last: sort all block names except `meta/identity` (`name != "meta/identity"`) by UTF-8 byte order, hash each block's uncompressed payload with SHA-256, serialize canonical JSON (`{"v":1,"leaf":"sha256","entries":{...}}`), and SHA-256 hash that JSON to produce the 64-hex `episode_identity`.
   - Derived overlays (`wshard.overlay.v1`) store only newly computed lanes (`omen/*`, `uncert/*`, `residual/*`, `event/*`) bound to `parent_identity`. Python (`load_wshard(..., verify_links=True)`), Go (`OpenWShardWithOptions`), and the Browser Inspector (`inspectEpisodeWithOverlays()`) re-hash both base and overlay, reject `length_T=0` mismatches and cross-lane channel-ID shadowing, and ignore untrusted file-embedded `allow_override: true` unless the caller explicitly opts in.
5. **`.wpack` Corpus Bundles (`role=0x09`):**
   - Places the 48-byte `IndexEntry` *descriptor* for `meta/pack_index` at **Entry 0 (`bytes [64..112)`)** (fetched with the 64 B header in RTT 1; its `data_offset` + `disk_size` direct RTT 2 to the `meta/pack_index` payload) and stores every member `.wshard` verbatim on a 64-byte boundary without outer re-compression, preserving exact episode SHA-256 hashes and enabling 2-RTT remote opens and 1-RTT warm GOP seeks.

### 1.2 Clean Cross-Language Engine Map (Zero Legacy `cowrie.gen2` Bloat)

Core `wshard` carries zero legacy `cowrie.gen2` / `HAS_COWRIE` compatibility branches, zero duplicate header/video parsers, and zero static Node built-ins in TypeScript:

| Component | Path | Core Dependencies | Capabilities |
|---|---|---|---|
| **Python Engine** | `py/wshard/` | `numpy`, `crc32c`, `xxhash`, `zstandard`, `lz4` (optional `av`, `pillow`, `h5py`, `mcap`, `ml-dtypes`, `torch`) | Full R/W `.wshard`/`.wpack`, fork-safe PyAV GOP pool, causal `ep.align()`, 1 kHz `WShardStreamWriter`, calibrated parallel `wshard qa`, ALOHA/LeRobot/MCAP/Dreamer bridges |
| **Go Engine** | `go/shard/` | `cespare/xxhash/v2`, `klauspost/compress`, `pierrec/lz4/v4`, `edsrzf/mmap-go` (**zero CGO**) | Full R/W `.wshard`/`.wpack`, mmap, `ReadVideoIndex`/`ReadVideoGOP`/`ReadVideoGOPs` w/ immutable dual-budget LRU caches (`1,323 ns/op`, `3 allocs/op`, `-race` clean) |
| **TypeScript Core** | `js/src/` (`@wshard/core`) | `@bokuweb/zstd-wasm`, optional `xxhash-wasm` | Hardened read-only reader, RFC 8878 single-frame ZSTD bomb guard, `WVID` GOP slicing, CRC32C + FIPS 180-4 SHA-256, zero static Node builtins |
| **Browser Inspector** | `viewer/dist/` | `231.4 KiB` JS + `245.9 KiB` WASM (zero install) | Drag-and-drop `(base + overlay)` live cryptographic verification (`8` status states), full-GOP WebCodecs bitmap cache, 14D `action/*` overlays, event swimlanes, XSS-escaped |
| **Cowrie v1.3.1 Bridge** | `examples/cloud_training/common/wshard_cowrie_bridge.py` | `cowrie-ai==1.3.1` (isolated outside core `wshard`) | `CowrieRunLedger` (`COWR`, `.cwwal`, `COWRIE_CAP_V2`, `CWRF`) & `save_episode_statepage` / `load_episode_statepage` (`CWSP`) |

---

## 02 · Runtime Systems Internals: Cloud Range-GETs, Fork Safety & L2-Cache QA

### 2.1 Zero-`HEAD` S3 Range-GETs & Bounded Dual-Budget LRU Caching

Presigned S3 `GET` URLs reject `HTTP HEAD` with `403 Forbidden`. On a cold `HttpRangeReader` where total file size is unknown, `WPackReader` reads `bytes=0-111` (`64 B` header + `48 B` Entry 0 descriptor; standalone `read_video_frames()` reads `bytes=0-63`) and parses total size from `Content-Range`, requiring **zero `HEAD` calls** (`2` RTTs total to open a `.wpack` via pinned Entry 0 `meta/pack_index` = `10,523 B` or `0.033%` of a `32.36 MB` pack; `<= 3` RTTs for standalone `read_video_frames()` on local/warm readers, `4` RTTs cold HTTP). Edge cases fail closed: `200 OK` full-body responses are rejected immediately without reading the body, `<112 B` files fail on HTTP `416` or `Content-Range` mismatch, and `Content-Range: bytes 0-111/*` leaves total size unset and fails closed if total length is required.

Once opened, `WPackReader` caches immutable inner Shard headers/entries, `meta/channels`, and `WVID` tracks inside bounded dual-budget LRU caches (`1,024` entries / `64 MiB` default per cache in Python and zero-CGO Go; always bypassed on `verify()` and `verify_identity=True`, evicting on failure). Warm random video seeks drop to **`1` Range-GET fetching `1.0000×` exact ideal enclosing-GOP bytes**; Go instantiates fresh `*ShardReader` wrappers over immutable cached slices to remain 100% `-race` clean (`1,323 ns/op`, `3 allocs/op`). **Working-set sizing:** on 3-camera `xvla-soft-fold` (`~219 KB/ep` `WVID`), `64 MiB` caches `~290` episodes—so 1-RTT warm seeks hold for episode-windowed / shuffle-buffer samplers or RAM-scaled LRUs, whereas uniform i.i.d. single-frame shuffling across 500k uncached remote episodes misses `>99.8%` and reverts to 2–3 RTTs/sample.

### 2.2 Fork-Safe PyAV `_DecoderPool` & Thread-Local `VideoReformatter`

Multi-worker PyTorch `DataLoader` training spawns workers via POSIX `os.fork()`. Naive FFmpeg/PyAV 19 context caching fails in four ways we reproduced and eliminated in `py/wshard/video.py`:

1. **No `.close()` crash:** PyAV 19 `CodecContext` exposes no `.close()`; eviction drops references cleanly.
2. **Zero cross-stream drift (`20/255` on `yuvj420p → yuv420p`) or stale-SPS bypass:** Pool keys bind `(dec_name, width, height, pix_fmt, extradata_or_inline_sps_pps, thread_count)`, validate inline SPS/PPS via C-speed `bytes.find(b"\x00\x00\x01")` when `extradata is None`, check `df.pts == out_idx`, and stop early before EOF drain.
3. **No `libdav1d` thread bomb:** Bounds `thread_count = min(4, cpu_count)` (overridable via `WSHARD_DECODER_THREADS` or `decoder_threads=`).
4. **Zero POSIX `os.fork()` deadlock / `SIGSEGV`:** Registers `os.register_at_fork(before=...)` to bump epochs and orphan inherited contexts without joining vanished FFmpeg/`libdav1d` threads, AND replaces PyAV's global `VideoFrame.to_ndarray(format="rgb24")` reformatter (whose global `libswscale` mutex permanently deadlocks across `fork()`) with a PID-bound thread-local `VideoReformatter`. Verified by live `os.fork()` H.264 + AV1 regression tests (`py/tests/test_v02_video.py`).

### 2.3 L2-Cache Pairwise `uint8` MAD & GIL-Free Parallel `wshard qa`

Computing motion via full-video `np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16))` allocates four `[120, 224, 224, 3]` `int16` buffers (**`144.5 MB/ep`**, `derived`), spilling out of L3 cache and thrashing Linux `mmap_lock` across threads. W-SHARD replaces this with exact pairwise `uint8` arithmetic (`np.maximum(a, b, out=hi); np.minimum(a, b, out=lo); np.subtract(hi, lo, out=hi)`) reusing two `(224, 224, 3)` `uint8` buffers (**`0.301 MB/ep`** — **`480×` lower analytical temp buffers**, resident in CPU L2 cache) and running the `8×8` spatial patch guard lazily only when `mad < frozen_mad_eps`.

Because SHA-256, CRC32C, ZSTD/LZ4, PyAV, and NumPy all release the Python GIL in C, `ThreadPoolExecutor` (`--workers N`, `decoder_threads=1`) avoids spawn startup tax and Jupyter/`<stdin>` breakage while sustaining **`105.1 episodes/sec`** full H.264 + SHA-256 QA with bit-identical JSON output. Named calibration profiles (`strict`, `robotics_teleop`, `web_video`) preserve strict `max_abs_delta` enforcement before any channel exemption, handle unit-range binary grippers without missing `{0, 1000}` broken rails, and hemisphere-align unit quaternions ($q \equiv -q$).

---

## 03 · Security & Fail-Closed Invariants

Untrusted `.wshard` and `.wpack` files are treated as hostile input across Python, Go, TypeScript, and the Browser Inspector (see [`SECURITY.md`](../SECURITY.md)):

- **Integrity:** Unconditional per-block CRC32C (`SHARD_FLAG_HAS_CHECKSUMS`), canonical UTF-8 `meta/identity`, `meta/pack_index` identity cross-check on `VerifyLinks`, and explicit `UNVERIFIED` surfacing whenever `verifyIdentity: false` in `viewer/`.
- **Decompression & allocation bounds:** Streaming ZSTD `MAX_DECOMPRESS_SIZE` + RFC 8878 single-frame header check before WASM allocation, LZ4 ratio ceiling (`orig_size <= disk_size * 255 + 16`), `WVID` `MAX_VIDEO_PACKET_GAP_BYTES = 64` (including frame 0) and `MAX_VIDEO_GOP_BYTES = 256 MiB`, and viewer residual dimension cap (`<= 4096`).
- **Path, fork & DOM hardening:** Non-overlapping block spans, duplicate block rejection, symlink-escape & path-traversal rejection on unpack/manifests, `allow_pickle=False` in `dreamer.py`, POSIX `os.register_at_fork` hygiene across `WPackReader` and `_DecoderPool`, and full HTML escaping (`esc()`) in `viewer/`.

---

## 04 · Production Recipes (CI-Executed via `py/tests/test_docs.py`)

### Recipe 1 — Pack Episodes into `.wpack` & Perform Warm 1-RTT GOP Seeks

```python
import tempfile
from pathlib import Path
import numpy as np
from wshard import (
    Channel, DType, Episode, WPackReader,
    encode_video_channel, pack_wshards, save_wshard,
)

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    frames = np.zeros((30, 64, 64, 3), dtype=np.uint8)
    for t in range(30):
        frames[t, :, :, 0] = (t * 8) % 256

    ep = Episode(id="robot_ep_001", env_id="bimanual", length=30)
    ep.observations["cam_front"] = encode_video_channel(
        "cam_front", frames, codec="h264", fps=30.0, gop_size=15, crf=23
    )
    ep.actions["ctrl"] = Channel(
        "ctrl", DType.FLOAT32, [7], np.zeros((30, 7), dtype=np.float32)
    )
    ep_path = tmp / "robot_ep_001.wshard"
    save_wshard(ep, ep_path)
    pack_path = pack_wshards([ep_path], tmp / "corpus.wpack")

    with WPackReader(pack_path) as pack:
        # Warm seek reads ONLY the enclosing GOP (1 Range-GET, 1.0000x ideal GOP bytes)
        _ = pack.read_video_frames("robot_ep_001", "cam_front", [0])
        rgb = pack.read_video_frames("robot_ep_001", "cam_front", [17, 29])
        stats = pack.cache_stats()
        assert rgb.shape == (2, 64, 64, 3)
        assert stats["video_hits"] >= 1
```

### Recipe 2 — Zero-Leakage Multi-Rate Causal Alignment (`ep.align()`)

```python
import numpy as np
from wshard.types import Channel, DType, Episode

ep_async = Episode(id="async_arm", length=10)
cam_ts = np.arange(10, dtype=np.int64) * 50_000_000   # 20 Hz camera shutters
arm_ts = np.arange(50, dtype=np.int64) * 10_000_000   # 100 Hz asynchronous arm telemetry
ep_async.timestamps_ns = cam_ts
ep_async.observations["qpos"] = Channel(
    name="qpos",
    dtype=DType.FLOAT32,
    shape=[2],
    data=np.stack([np.arange(50, dtype=np.float32), np.ones(50, dtype=np.float32)], axis=1),
    timestamps_ns=arm_ts,
)

# Strictly causal (t_sample <= t_query): zero future leakage + explicit valid_mask
aligned = ep_async.align(to="20hz", policy="causal_nearest")
assert aligned.observations["qpos"].data.shape == (10, 2)
assert aligned.observations["qpos"].valid_mask is not None
assert bool(aligned.observations["qpos"].valid_mask.all())
```

### Recipe 3 — Zero-Duplication Derived Overlays + Fail-Closed Link Verification

```python
import tempfile
from pathlib import Path
import numpy as np
from wshard import Channel, DType, Episode, load_wshard, save_overlay, save_wshard

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    base_ep = Episode(id="eval_ep_01", length=20)
    base_ep.observations["state"] = Channel(
        "state", DType.FLOAT32, [4], np.ones((20, 4), dtype=np.float32)
    )
    base_path = tmp / "base.wshard"
    save_wshard(base_ep, base_path)

    # Write ONLY newly predicted omen/* + uncert/* lanes (0 duplicated camera video)
    ov = Episode(id="eval_ep_01", length=20)
    ov.omens.setdefault("state", {})["jepa_v2"] = Channel(
        "state", DType.FLOAT32, [4], np.full((20, 4), 1.05, dtype=np.float32)
    )
    ov.uncerts.setdefault("state", {}).setdefault("jepa_v2", {})["std"] = Channel(
        "state", DType.FLOAT32, [4], np.full((20, 4), 0.02, dtype=np.float32)
    )
    ov_path = tmp / "jepa_overlay.wshard"
    save_overlay(ov, ov_path, parent_path=base_path, overlay_kind="prediction")

    # Fail-closed verification re-hashes BOTH base and overlay before merging
    merged = load_wshard(base_path, overlays=[ov_path], verify_links=True)
    assert "jepa_v2" in merged.omens["state"]
```

### Recipe 4 — Calibrated Parallel Data Hygiene (`robotics_teleop` + `--workers`)

```python
import tempfile
from pathlib import Path
import numpy as np
from wshard import Channel, DType, Episode, QAConfig, run_qa, save_wshard

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    for i in range(4):
        ep_i = Episode(id=f"teleop_{i:02d}", length=40)
        t = np.linspace(0.0, 2.0, 40, dtype=np.float32)
        ep_i.observations["joint_pos"] = Channel(
            "joint_pos",
            DType.FLOAT32,
            [3],
            np.stack([np.sin(t + i * 0.6), np.cos(t + i * 0.4), np.sin(2 * t + i)], axis=1),
        )
        effort = np.full((40, 1), 0.1, dtype=np.float32)
        effort[15, 0] = 35.0  # legitimate contact force impulse
        ep_i.observations["effort"] = Channel("effort", DType.FLOAT32, [1], effort)
        save_wshard(ep_i, tmp / f"teleop_{i:02d}.wshard")

    cfg = QAConfig.from_profile("robotics_teleop")
    report = run_qa(tmp, config=cfg, workers=2)
    assert report.failed == 0
    assert report.passed == 4
```

### Recipe 5 — Bridging W-SHARD `episode_identity` to Cowrie v1.3.1 `CWSP` StatePages

```python
# pseudo — requires optional `cowrie-ai==1.3.1` (isolated outside core wshard dependencies)
from pathlib import Path
import numpy as np
from wshard import verify_identity
from examples.cloud_training.common.wshard_cowrie_bridge import (
    load_episode_statepage,
    save_episode_statepage,
)

ep_id_64 = verify_identity("episode.wshard")        # exact 64-hex SHA-256 == Cowrie doc_cid
model_sha_64 = "a" * 64                             # SHA-256 of frozen backbone weights
feats = np.zeros((100, 384), dtype=np.float16)

page_path = save_episode_statepage(
    Path("/mnt/nvme/cwsp"),
    model_sha64=model_sha_64,
    episode_identity_64=ep_id_64,
    ctx_tokens=int(feats.shape[0]),
    array=feats,
    runtime_id="dinov2_vits14",
)
verified_feats = load_episode_statepage(
    page_path,
    expected_model_sha64=model_sha_64,
    expected_episode_identity_64=ep_id_64,
    expected_runtime_id="dinov2_vits14",
    dtype=feats.dtype,
    shape=feats.shape,
)
```

### CLI Quick Reference

```bash
wshard inspect corpus.wpack                        # list packed episodes & pack_identity
wshard verify episode.wshard --identity --strict   # CRC32C + xxHash64 + canonical SHA-256 seal
wshard qa corpus.wpack --profile robotics_teleop --workers 8 \
    --json qa.json --quarantine quarantine.json --markdown qa.md --allow-quarantine
wshard pack episodes_dir/ -o corpus.wpack          # 64B-aligned Range-GET corpus bundle
cowrie verify-bundle jepa_evidence.cwrf            # 100% offline Rust Merkle proof audit
```

---

## 05 · Complete Wins Ledger vs. Industry Standards

### 5.1 Head-to-Head vs. Industry Standards (Ryzen B1–B7 + Cloud H100)

Receipts: [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json) (`prereg_sha256: 0089637b...`, `MemoryMax=3G`, Suites B2–B7: **`31/31` PASS**), [`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md) (`prereg_sha256: ffb24d81...`), and [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json):

| Capability | W-SHARD + Cowrie (`measured` / `derived`) | Industry Standard Baseline | Advantage & Honest Caveat |
|---|---|---|---|
| **PushT 206-ep corpus** (`B1`) | **`4.91 MiB` (`5.14 MB`)**, PSNR **`40.04 dB`**, SSIM **`0.9905`** | LeRobot Parquet+AV1: `7.68 MB` (2 files); raw ZSTD tensors: `30.83 MiB` | **`0.64×`** LeRobot size; **`6.28×`** smaller than raw ZSTD. Near-lossless `crf=18` (42 eps): `42.79 dB`, SSIM `0.9939`. Two synthetic `N(0,2)` noise SSIM checks (`0.9535`/`0.9523` vs `0.96`) honestly failed due to H.264 denoising (PSNR PASS). |
| **480p multimodal episode** (`B5`) | **`466,656 B`** (1 sealed file); write w/ `fsync=True`: `278.0 ms` | Parquet+MP4 `466,751 B` (`245.1 ms`); HDF5 `gzip4` `154.3 MB` (`3,689 ms`); NPZ `deflate` `196.0 MB` (`5,313 ms`) | **`331×` smaller** & `13.3×` faster write than HDF5; **`420×` smaller** & `19.1×` faster than NPZ; matches Parquet+MP4 size (`0.9998×`). |
| **Columnar selective read** (`B5`) | **`0.139 ms`** (`lanes=["signal","action"]`, `joint_pos + ctrl`) | Parquet Arrow `.to_numpy(columns=...)`: `0.580 ms` | **`4.16×` faster** than Parquet Arrow columnar extraction on the exact same episode. |
| **1,000-ep enum & HTTP 206** (`B4`) | **`2.70 ms`** enum; HTTP open **`2` RTTs (`0.033%` pack)**; warm GOP **`1` Range-GET (`1.0000×`)** | Loose files `48.42 ms`; Dreamer NPZ `namelist()` `19.41 ms`; full-ep 480p decode `88.68 ms` | **`17.93×` faster** enum vs loose files (**`7.19×`** vs NPZ); 480p random seek **`1.89 ms`** (**`46.8×`** vs full decode); `0` `HEAD` calls (S3 presigned GET safe). |
| **1 kHz control-loop streaming** (`B5`, `T=10,000`) | **`3.51 µs`** median · **`6.26 µs`** p99; `0.95 MiB` peak RAM | Batch peak RAM `1.98 MiB`; 1 kHz budget `1,000 µs` | **`160×` headroom** for real-time 1 kHz robot control loops; `2.08×` lower peak RAM. |
| **Multi-rate causality** (H100 Ex 2 + `B2`) | **`0 / 221,787`** H100 leaks (`0 / 10,000` Ryzen); **`0.104 ms`** 50 Hz align; `6.15e-15` `f64` err | Raw LeRobot v3 Parquet: **`447,985 / 818,828` (`54.711%`) future leaks** | `500/500` XVLA bimanual episodes had real inter-arm clock skew up to `6.540 ms`; native `int64` ns clocks prevent destructive flattening. |
| **NVMe feature cache** (H100 Ex 1 + Ex 3) | **`3/3` tamper probes blocked**; `0.0097 s` / 20 eps (**`1,790.0×`** vs live decode); **`31.47×`** warm rerun | Raw `.npy`: **silent 1-byte bit-rot accepted** (`drift 9.73e-5` DROID, `1.01e-5` TikTok); `0.0039 s` / 20 eps (`~2.1 GB/s`) | Cowrie `CWSP` closes silent NVMe corruption & backbone drift for **`+0.29 ms/ep`** (`~850 MB/s`, `2.49×` slower read; `derived`); cold write `15%–28%` slower than raw `.npy`. |
| **Derived overlays** (H100 Ex 1–3 + `B3`) | Ex1 `353.6 KB` (`32.2×`); Ex2 `2.14 MB` (`127.1×`); Ex3 `70.2 KB` (`80.9×`); 480p local **`11,870×`** | Omen-only Parquet (`491 KB` / `3.19 MB`); loose JSON+pq (`160.4 KB`, 60 files); same-res copies (`5.68–272.2 MB`) | **`32.2×–127.1×` smaller** than same-res copies; **`1.39×–2.28×` smaller** than unverified sidecars; `lanes=["action"]` **`7,769×` faster** on 480p (`0.075 ms` vs `583.7 ms`). |
| **Hygiene & offline audit** (H100 Ex 1–3 + `B6`) | `86` corrupt MP4s + `94` QA faults caught; **`+0.0308` per-ep $R^2$** (`-0.0067 → +0.0087` global, `10/10` PASS); **`16.6 KB`** offline `CWRF` | Uncurated MP4 folders + non-verifiable stdout/JSON logs (`0` offline cryptographic proof) | `0/206` real PushT FPs (`1.49 s`, `138.6 eps/s`); calibrated `robotics_teleop` `0/24` synthetic teleop FPs (`8/8` recall) at **`105.1 eps/s`** (v0.2 over-quarantined `81%` of XVLA before calibration; H100 rerun `NOT MEASURED`). |

### 5.2 Six Matched H100 Training Runs (`cowrie-h100`, Derived SPOT Total `$9.06` at `assumed` `$2.93/hr`, VM `TERMINATED`)

*Full ingested raw across all 5,751 episodes = `55.95 GB` → `19.33 GB` `.wpack` (container overhead at identical codec = `1.00×` vs Parquet+H.264; ratios below include H.264 `crf=23` re-encoding, and `\*` TikTok `18.90×` full / `18.88×` matched reflects disclosed lossy `224p@10fps, <=150 fr, crf=23` audio-stripped transcoding). Both W-SHARD and conventional baselines consumed identical `quarantine.json` episode splits.*

| Pipeline & Public Corpus | W-SHARD + Cowrie Outcome (`measured` / `derived`) | Matched Conventional Baseline Outcome & Disclosed Misses (`measured`) |
|---|---|---|
| **1. AC-JEPA (20.7M)**<br>`lerobot/droid_1.0.1` (`3,000` eps)<br>Full `13.98 GB` → **`2.66 GB`** (`5.26×`)<br>Matched `2,314` eps: `9.09 GB` (`3.42×`) | `CWSP` **`1,790×`** vs live, **`31.47×`** warm rerun (`23.16 s` vs `728.65 s`), **`3/3` tamper rejected**; `32.23×` same-res overlay dedup (`353.6 KB` vs `11.40 MB`); GPU train parity (`471.8 s` vs `467.7 s`, `0.88%`); `uncert_rho = 0.9009`; `jepa_evidence.cwrf` (`16,650 B`, `CAP_V2` signed, offline `ok: true`). | Raw `.npy` accepted 1-byte bit-rot silently (`drift 9.73e-5`); `59.36 s` Parquet startup scan; `.npy` read `+0.29 ms/ep` (`~2.1 GB/s` vs `~850 MB/s`) & cold write `15%` faster. **Failed model gates (both arms `8/10`):** `E1.G3` lost to persistence (`cos 0.8727` vs `0.8828`) & `E1.G5` proprio $R^2 = -0.059$ (under-trained 20.7M model). |
| **2. Flow-ACT (3-cam)**<br>`lerobot/xvla-soft-fold` (`500` eps)<br>Full `28.64 GB` → **`15.97 GB`** (`1.79×`)<br>Matched `95` eps: `21.87 GB` | **`0` future leaks** (`221,787` steps); **`127.14×`** same-res overlay dedup (`2.14 MB` vs `272.18 MB`); 3-cam beat 1-cam `-34.5%` MSE; 10-step ODE cut jerk `12.1×`; `flow_policy_evidence.cwrf` (`16,650 B`, `CAP_V2` signed, offline `ok: true`). | Raw Parquet leaked future timestamps on **`54.711%`** of arm rows + 4 state stopwatches; **honest local-NVMe win:** upstream `GOP=2` AV1 + persistent handles ran `flow-3cam` **`1.99×` faster** (`292.76 s` vs `581.51 s` uncached `gop=10`; matching requires `gop=2`, rerun `NOT MEASURED`). **Disclosed misses:** v0.2 QA over-quarantined `405/500` (`81%`; identical `95`-ep split on both arms); both `9/10` (`E2.G3` `-47.3%` vs `-50%` persistence bar). |
| **3. VQ-LAM + DataComp-VLM**<br>`Shofo/shofo-tiktok` + DROID<br>Full `13.33 GB` → **`705.0 MB`** (`18.90×`\*)<br>Matched: `13.31 GB` (`18.88×`\*) | **`10/10` gates PASS**; `86` corrupt MP4s & `94` QA clips isolated (`-0.000815` FDM MSE); `80.87×` same-res overlay dedup (`70.2 KB` vs `5.68 MB`); **Arm C** (70/30 mix, `lanes=["signal","time"]`, `0x84` taint + `EPI_ESTIMATED`) hit **`+0.0308` per-ep $R^2$** (`-0.0067 → +0.0087` global) zero-shot Franka probe; `lam_evidence.cwrf` (`16,606 B`, `0` `CAP_V2`, offline `ok: true`). | `26.77 s` dir scan re-tripping on `86` corrupt MP4s; silent `.npy` bit-rot (`drift 1.01e-5`); raw MP4 decode beat lossy `crf=23` transcode by `-0.0106` FDM MSE (`0.34675` vs `0.35734`); cold `.npy` extraction faster (`373.4 s` vs `520.3 s`). |

---

## 06 · Engineering Drop-with-Numbers Ledger

| Design Candidate | Measured Evidence & Receipt | Verdict |
|---|---|---|
| **Short-GOP uncompressed `ContentTypeVideo` + `WVID` index** | PushT `4.91 MiB` (`0.64×` LeRobot, `6.28×` vs raw ZSTD), `40.04 dB` PSNR; `1.89 ms` 480p random seek (`46.8×` vs full decode) (`v02_results.json`) | **KEPT** |
| **ZSTD outer compression on H.264 blocks** | Saved `-2.04%` (`422.5 → 413.9 KB`), `+1.15 ms` write cost, **broke O(1) GOP byte-range seek** (`v02_b1_recheck_and_drop_probes.json`) | **DROPPED** |
| **Long-GOP (`gop=250`) default vs. short-GOP (`gop=30`)** | Saved `-10.69%` file size at **`5.32×` slower random seek** (`2.20 → 11.72 ms`) (`v02_b1_recheck_and_drop_probes.json`) | **DROPPED** |
| **Dual-budget LRU + fork-safe PyAV pool + L2-cache QA** | Implementation receipt (`v03_upgrades.json`, ABBA paired): warm seeks **`1` Range-GET / `1.0000×` GOP bytes** (`0` pixel diff, live `os.fork()` H.264/AV1 PASS), Go `ReadVideoGOP` **`1,323 ns/op` / `3 allocs/op`** (`7.38×`), QA **`480×`** lower temp buffers (`144.5 → 0.301 MB/ep`, `derived`) & **`105.1 eps/s`** (`0/24` synthetic teleop FPs, `8/8` recall) | **KEPT** |
| **`ProcessPoolExecutor(spawn)` for `wshard qa --workers`** | Slower than GIL-free `ThreadPoolExecutor` (`2.78×` vs `3.33×` on 48-ep probe, `lane-reported`) and broke `<stdin>`/Jupyter | **DROPPED** (`ThreadPoolExecutor` **KEPT**) |
| **Legacy `cowrie.gen2` / `HAS_COWRIE` compat & duplicate parsers** | Zero external users; removal cut ~400 LOC across `residual.py`, `wpack.py`, `cli.py`, and JS aliases while keeping `100%` golden parity | **DROPPED** |
| **Full-copy derived episodes vs. `meta/overlay`** | Inflated storage `4.47×–11,870×` locally (`v02_results.json`) and `32.2×–127.1×` on H100 runs with zero parent verification | **DROPPED** (`meta/overlay` **KEPT**) |
| **Cowrie `CWSP` 16 KB StatePages vs. raw `.npy` cache** | `1,790×` vs live decode, `31.47×` warm rerun, **`3/3` tamper rejected** vs `.npy` silent bit-rot at `+0.29 ms/ep` (`derived`) | **KEPT** |
| **AC-JEPA `v1` VICReg `cov_weight=0.005` on frozen DINOv2** | Fought frozen target covariance and suppressed causal action sensitivity (`-0.0374` vs `-0.1504` in `v2`; `01_ac_jepa_v1_vicreg_dropped/`) | **DROPPED** |

---

## SUMMARY

- **Clean Two-Plane Wire & Runtime Stack:** W-SHARD (`Shard v2`, `.wshard`/`role=0x05`, `.wpack`/`role=0x09`) delivers deterministic single-file trajectories, short-GOP `WVID` v1 (`entry_size=32`) O(1) seeks, zero-`HEAD` S3 Range-GETs (`2` RTTs open / `1` RTT warm GOP), fork-safe PyAV decoding, `480×`-leaner L2-cache parallel QA (`105.1 eps/s`), and zero-install `(base + overlay)` browser inspection across Python, zero-CGO Go, and TypeScript—with zero Cowrie dependency. Cowrie v1.3.1 binds cleanly through one exact 64-hex SHA-256 `episode_identity ≡ doc_cid` seam for `COWR`, 16 KB SHA-NI `CWSP`, sticky `0x84` taint, and 16.6 KB offline `CWRF` EvidenceBundles.
- **Verified Wins vs. Industry Standards:** Beats raw LeRobot v3 Parquet on causality (`54.711% → 0%` future leaks + 4 state stopwatches removed) and PushT size (`0.64×`), matches Parquet+MP4 (`1.00×`) while shrinking raw-RGB HDF5/NPZ `331×–420×` and beating Parquet Arrow `4.16×` on selective reads, enumerates `17.93×` faster than loose trees (`7.19×` vs NPZ), blocks `3/3` cache tamper probes vs silent `.npy` bit-rot (`+0.29 ms/ep`, `~850 MB/s`), shrinks derived overlays `32.2×–127.1×` below same-res copies (`1.39×–2.28×` below unverified Parquet/JSON sidecars), and passes `10/10` DataComp-VLM transfer gates with offline Merkle auditability.
- **CI & Receipt Discipline:** All Python recipes above execute live in `py/tests/test_docs.py`; all claims trace to committed receipts (`v02_results.json`, `examples/cloud_training/receipts/`, `v03_upgrades.json`) with honest industry boundaries and Drop-with-Numbers preserved verbatim.
