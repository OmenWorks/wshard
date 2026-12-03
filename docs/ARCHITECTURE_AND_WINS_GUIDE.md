# W-SHARD (v0.2 → Pre-v0.3) & Cowrie v1.3.1 — Concrete Architecture Guide & Complete Wins Guide

**Status:** Pre-v0.3 Technical Reference & Consolidated Receipt Ledger  
**Companion Thesis:** [`WHY_WSHARD_AND_COWRIE_ROBOTICS.md`](WHY_WSHARD_AND_COWRIE_ROBOTICS.md) (plain-spoken robotics thesis, failure modes, and adoption ladder)  
**Primary Receipts Consolidated Here:**
- **Family A (Local v0.2 Core & Container Suites B1–B7):** [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md) · [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json) · [`bench/receipts/v02_b1_recheck_and_drop_probes.json`](../bench/receipts/v02_b1_recheck_and_drop_probes.json)
- **Family B (Cloud H100 6-Run Training & Matched A/B):** [`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md) · [`examples/cloud_training/receipts/`](../examples/cloud_training/receipts/)
- **Family C (Pre-v0.3 Paired Upgrades, ABBA Interleaved):** [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json) (`bench/bench_v03.py`)

> **Verification Guarantee:** Every Python snippet in Section 04 (except the Cowrie bridge snippet marked with external `cowrie` imports) is live-executed in CI by [`py/tests/test_docs.py`](../py/tests/test_docs.py). Every quantitative metric carries its receipt path, method, and epistemic tag (`measured` / `derived` / `assumed`).

---

## 01 · System Architecture Blueprint

W-SHARD and Cowrie form a two-plane robotics data stack with **zero core coupling** and a **single 64-hex SHA-256 identity seam**:

```text
  ======================================================================================
  PLANE 1: W-SHARD CONTAINER & RUNTIME LAYER (Python · Go zero-CGO · TypeScript/Browser)
  ======================================================================================

  SINGLE EPISODE (.wshard, Shard v2 role=0x05)        PACKED CORPUS (.wpack, role=0x09)
  +--------------------------------------------+      +--------------------------------+
  | 64B Header  (magic="SHRD", ver=2, role=05) |      | 64B Header  (ver=2, role=0x09) |
  | N × 48B Index Entries (xxHash64 + CRC32C)  |      | Entry 0: meta/pack_index       |
  | UTF-8 String Table                         |      |   (pinned at [64..112) ->      |
  | ------------------------------------------ |      |    2-RTT HTTP/S3 Range-GET!)   |
  | 9 Canonical Block Lanes (32/64B aligned):  |      | 64B-aligned uncompressed eps:  |
  |  • meta/{wshard,episode,channels,models,   |      |   ep[0]: verbatim .wshard      |
  |          provenance,overlay,manifest}      |      |          (ep.offset + blk.off) |
  |  • time/ticks | time/timestamps_ns |       |      |   ep[1]: verbatim .wshard      |
  |    time/<lane>/<ch> (native int64 ns)      |      |   ...                          |
  |  • signal/<ch> (tensors OR uncompressed    |      |   ep[M-1]: verbatim .wshard    |
  |    ContentTypeVideo=0x0008 H264/AV1/MJPEG) |      +---------------+----------------+
  |  • index/<cam> (WVID v1: 16B hdr + N×32B)  |                      |
  |  • action/<ch> | reward | done | truncation|                      |
  |  • event/<track> (wshard.event.v1 spans)   |      Pre-v0.3 Dual-Budget LRU Caches:
  |  • omen/<ch>/<m> | uncert/<ch>/<m>/<type>  |       • Inner headers  (1024 / 64 MiB)
  |  • residual/<ch>/sign2nddiff (1-bit packed)|       • Channel tables (1024 / 64 MiB)
  |  • meta/identity (LAST: canonical SHA-256  |       • WVID tracks    (1024 / 64 MiB)
  |    leaf map over every uncompressed block) |       -> Warm seek = 1 Range-GET,
  +---------------------+----------------------+          1.0000x exact ideal GOP bytes!
                        |
                        | 64-hex SHA-256 `episode_identity` (exact match, zero glue)
                        v
  ======================================================================================
  PLANE 2: COWRIE v1.3.1 PROVENANCE, CACHE & AUDIT LAYER (Optional, `cowrie-ai==1.3.1`)
  ======================================================================================
  • COWR Canonical Frames  : bijective key-sorted config/norm/QA/isolation CIDs (1220..)
  • Trust & Epistemic Bits : 0x84 (AUTH_UNTRUSTED_EXT|BIT_TAINTED) vs EPI_ESTIMATED
  • 16 KB CWSP StatePages  : mmap + SHA-NI Merkle verified against (model_sha, doc_cid)
  • .cwwal + COWRIE_CAP_V2 : append-only hash chain + Ed25519 gate approvals
  • 16 KB CWRF Bundle      : RFC 6962 Merkle proof verified offline (`cowrie` Rust CLI)
```

### 1.1 Wire Format Contracts (Unchanged Shard v2 Container)

Every `.wshard` and `.wpack` is a valid Shard v2 (`SHRD`, `version=0x02`) container with **100% backward compatibility** across all 6 v0.1/v0.2 golden fixtures (`golden/generate.go`, CI-enforced zero drift):

- **Header (`64 B`):** `magic="SHRD"`, `version=2`, `role` (`0x05` for `.wshard`, `0x09` for `.wpack`), `flags` (`SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES`; Go writers also set `SHARD_FLAG_LITTLE_ENDIAN`), `alignment`, `compression_default`, `index_entry_size=48`, `entry_count`, `string_table_offset`, `data_section_offset`, `schema_offset`, `total_file_size`.
- **Index Entry (`48 B`):** `name_hash` (`u64` `xxHash64`, `[0:8]`), `name_offset` (`u32`, `[8:12]`), `name_len` (`u16`, `[12:14]`), `flags` (`u16` compression/chunked flags, `[14:16]`), `data_offset` (`u64`, `[16:24]`), `disk_size` (`u64`, `[24:32]`), `orig_size` (`u64`, `[32:40]`), `checksum` (`u32` `CRC32C` Castagnoli over **uncompressed** bytes, `[40:44]`; verified unconditionally whenever `SHARD_FLAG_HAS_CHECKSUMS` is set, rejecting `CRC=0` tamper), `reserved` (`u32`, `[44:48]`, whose **lower 16 bits `[44:46]` carry `ContentType`**).
- **`WVID` v1 Binary Frame Index (`index/<cam>`):** `16 B` header (`<4sHHII`: `magic="WVID"` `4 B`, `version=1` `u16`, `entry_size=32` `u16` strictly enforced `== 32` across Go/Py/TS, `frame_count` `u32`, `flags=0` `u32`) followed by `frame_count × 32 B` fixed records (`frame_idx: u32`, `flags: u32` with `bit 0 = keyframe`, `pts_ns: i64`, `byte_offset: u64`, `byte_len: u32`, `reserved: u32`). Video bitstreams in `signal/<cam>` (`ContentTypeVideo = 0x0008`) are **strictly uncompressed (`COMPRESS_NONE`)** so enclosing-GOP reads are exact O(1) byte ranges (`offset = ep.offset + sig.data_offset + gop.byte_offset`).
- **Canonical Identity (`meta/identity`):** Computed identically in Python (`_canonjson.py`), Go (`canonjson.go`), and TypeScript (`js/src/reader.ts`): sort every block name except `meta/identity` by UTF-8 byte order, compute lowercase 64-hex SHA-256 of each block's uncompressed payload, serialize as canonical JSON (`glyph SPEC-CANON`), and hash that canonical JSON to produce the 64-hex `episode_identity`.
- **Derived Overlay Contract (`meta/overlay`, schema `wshard.overlay.v1`):** Declares `parent_identity` (64-hex), `parent_episode_id`, and `overlay_kind`. `load_wshard(..., overlays=[...], verify_links=True)` (Python), `OpenWShardWithOptions` (Go), and `inspectEpisodeWithOverlays()` (Browser Viewer) re-verify both base and overlay hashes and **ignore** untrusted file-embedded `allow_override: true` unless the caller explicitly opts in.

### 1.2 Cross-Language Implementation Map (Lean & Zero-Bloat)

| Component | Path | Dependencies | Key Capabilities |
|---|---|---|---|
| **Python Engine** | `py/wshard/` | `numpy`, `crc32c`, `xxhash`, `zstandard`, `lz4` (optional `av`, `pillow`, `h5py`, `mcap`, `ml-dtypes`, `torch`) | Full R/W `.wshard`/`.wpack`, PyAV GOP seek + PID/epoch-safe decoder pool, `ep.align()`, `WShardStreamWriter`, `wshard qa`, ALOHA/MCAP/LeRobot/Dreamer bridges, CLI |
| **Go Engine** | `go/shard/` | `cespare/xxhash/v2`, `klauspost/compress`, `pierrec/lz4/v4`, `edsrzf/mmap-go` (**zero CGO**) | Full R/W `.wshard`/`.wpack`, mmap, `ReadVideoIndex`/`ReadVideoGOP`/`ReadVideoGOPs` on both `ShardReader` & `WPackReader`, dual-budget LRU caches, `-race` clean |
| **TypeScript Core** | `js/src/` (`@wshard/core`) | `@bokuweb/zstd-wasm`, optional `xxhash-wasm` | Read-only hardened reader, RFC 8878 single-frame ZSTD bomb guard, `WVID` index & GOP slicing, CRC32C + FIPS 180-4 SHA-256, zero Node builtins |
| **Browser Inspector** | `viewer/` (`dist/viewer.js` `231.4 KiB` + `dist/zstd.wasm` `245.9 KiB`) | `@wshard/core`, `@bokuweb/zstd-wasm`, `xxhash-wasm` (esbuild ESM bundle) | Zero-install local inspector: drag-and-drop `(base + overlay)` live verification, WebCodecs full-GOP bitmap cache, 14D `action/*` overlays, event swimlanes, XSS-escaped |
| **Cowrie v1.3.1 Bridge** | `examples/cloud_training/common/wshard_cowrie_bridge.py` | `cowrie-ai==1.3.1` (isolated outside core `wshard`) | `CowrieRunLedger` (`COWR`, `.cwwal`, `COWRIE_CAP_V2`, `CWRF`), `save_episode_statepage` / `load_episode_statepage` (`CWSP` pinned to 64-hex `episode_identity`) |

---

## 02 · Pre-v0.3 Architectural Upgrades & Lean Engineering Diet

Our H100 matched A/B campaign exposed three exact runtime bottlenecks (`3.845×` actual-vs-ideal GOP read amplification in `WPackReader`, `1.99×` local-NVMe live-seek gap on `xvla-soft-fold`, and strict-only `wshard qa` over-quarantining contact teleop) plus a multi-file overlay viewer gap. Pre-v0.3 fixes all four systematically—hardened through two rounds of Dual Carbon (`gemini-4-carbon-high`) normal + adversarial reviews—while cutting legacy bloat:

### 2.1 Zero-Overhead Video Seek, Dual-Budget Caching & Fork-Safe PyAV Pool

- **Dual-budget bounded LRU caches (`py/wshard/wpack.py`, `go/shard/wpack.go`):** `WPackReader` caches immutable inner Shard headers/entry tables, decoded `meta/channels`, and parsed `WVID` video tracks (default `1,024` entries / `64 MiB` per cache, configurable, with `clear_caches()` and `cache_stats()` / `CacheStats()`). `verify()` and `load_episode(..., verify_identity=True)` **always bypass** caches and evict on failure. In Go, caches store strictly immutable slices (`wpackCachedInnerHeader`) and instantiate fresh `*ShardReader` wrappers per call so concurrent goroutines stay 100% `-race` clean.
  - **Result:** Warm `WPackReader.read_video_frames()` drops from **`3.0 → 1.0` Range-GETs/seek** and hits **`1.0000×` exact ideal enclosing-GOP bytes** (down from `1.1466×` H.264 / `1.2258×` AV1 on 4-ep 480p `.wpack`, and `3.845×` on H100 `xvla-soft-fold`). Go `WPackReader.ReadVideoGOP` speeds up **`7.38×`** (`9,763 → 1,323 ns/op`) and cuts allocations **`23.67×`** (`71 → 3 allocs/op`; `measured`, [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json)).
- **PID-, thread-, & epoch-safe PyAV `_DecoderPool` + `VideoReformatter` (`py/wshard/video.py`):**
  - Eliminates per-seek `CodecContext` creation while defending against four empirically reproduced PyAV 19 hazards caught during red-teaming:
    1. *No `.close()` crash:* PyAV 19 `CodecContext` has no `.close()` method; eviction drops references cleanly.
    2. *Zero cross-stream pixel corruption (`20/255` diff on `yuvj420p → yuv420p`) or stale-SPS tamper bypass:* Pool keys include `(dec_name, width, height, pix_fmt, extradata_or_inline_sps_pps, thread_count)`, injects `dctx.extradata`, uses C-speed `bytes.find(b"\x00\x00\x01")` to require inline SPS/PPS when `extradata is None`, validates `df.pts == out_idx`, and stops early before EOF drain.
    3. *No `libdav1d` +64 pthread bomb:* Bounds `thread_count = min(4, cpu_count)` (overridable via `WSHARD_DECODER_THREADS` or `decoder_threads=`).
    4. *Zero POSIX `os.fork()` deadlock / `SIGSEGV`:* Registers `os.register_at_fork(before=...)`, orphans any inherited contexts/reformatters in child processes so Cython `__dealloc__` never joins vanished FFmpeg/`libdav1d` pthreads, AND replaces PyAV's global `VideoFrame.to_ndarray(format="rgb24")` reformatter (whose `libswscale` threadpool permanently deadlocks across `os.fork()`) with a PID-bound thread-local `VideoReformatter`. Verified by a real `os.fork()` H.264 + AV1 child-decode test (`py/tests/test_v02_video.py`).
- **Standalone coalesced seeks & S3 presigned GET support (`py/wshard/video.py`):** Standalone `read_video_frames()` uses `FileRangeReader` (`os.pread`), 4 KiB header+index+string-table prefetch, and coalesced `meta/channels + index/<cam>` (**`6 → <= 3` RTTs** on local `FileRangeReader` or warm `HttpRangeReader` with known size). On a **cold** `HttpRangeReader` (`_total_size is None`), it reads the 64 B header first so total size is learned from `Content-Range` with zero extra `HEAD` RTT (**`4` RTTs** total: `64B header` + `index+string_table` + coalesced `meta/channels+index/<cam>` + `GOP`, preventing `403` on S3 presigned `GET` URLs).

### 2.2 Calibrated `wshard qa` Profiles, 480× Temp-Buffer Reduction & Parallel `--workers`

- **Named calibration profiles (`py/wshard/qa.py`):** `QAConfig.from_profile(name, **overrides)` ships `strict` (exact v0.2 default), `robotics_teleop` (contact-force/torque exemption, binary/tristate unit-range `{0, 1}`/`{-1, 0, 1}` auto-skip that still catches `{0, 1000}` broken rails, bounded single-turn Euler angle unwrapping `*rpy*|*euler*|*yaw*|*pitch*|*roll*`, canonical unit-quaternion hemisphere alignment $q \equiv -q$, and `max_gaps=2`), and `web_video` (`video_stride=2`, `max_gaps=1`). Explicit `max_abs_delta` is checked **before** any angle unwrapping or channel exemption, and float `[0, 1]`/`[-1, 1]` RGB tensors are scaled properly instead of truncating to zeros. CLI `--profile` never gets clobbered by argparse defaults, and `--allow-quarantine` exits `0` for `set -e` pipelines after emitting `--quarantine`.
- **480× analytical temporary buffer cut in `_check_frozen_frames` (`144.5 MB → 0.301 MB` per 224p×120f episode, `derived`):** Replaced full-video `np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16))` (4 temporary `[120, 224, 224, 3]` `int16` arrays = `144.5 MB/ep`, causing Linux kernel `mmap_lock` thrashing across threads) with exact L2-cache pairwise `uint8` arithmetic (`np.maximum(a, b, out=hi); np.minimum(a, b, out=lo); np.subtract(hi, lo, out=hi)`) reusing two `(224, 224, 3)` `uint8` buffers (`0.301 MB`) and evaluating the `8×8` spatial patch guard **lazily** only when `mad < frozen_mad_eps`. Result: `2.52×` faster single-threaded (`1.333 s` `lane-reported` pre-upgrade → `0.5282 s` `measured` in `v03_upgrades.json` on 32 × 224p×120f H.264 episodes) and **100% bit-exact**.
- **GIL-free `ThreadPoolExecutor` `--workers N`:** Because SHA-256, CRC32C, ZSTD/LZ4, PyAV, and NumPy all release the GIL in C, bounded thread pooling avoids spawn startup tax, POSIX fork deadlocks, and `<stdin>`/Jupyter crashes while pinning `decoder_threads=1` per worker and preserving 100% bit-identical deterministic output order (`0.6686 s → 0.3046 s` at `w=8`, `2.19×` scaling at matched `tc=1`, **`105.1 episodes/sec`** full H.264 + SHA-256 QA; `measured`, [`bench/receipts/v03_upgrades.json`](../bench/receipts/v03_upgrades.json)).

### 2.3 Live Multi-File `(base, overlay)` Browser Inspector (`viewer/`)

- **`inspectEpisodeWithOverlays(base, overlays, { allowOverride })` (`viewer/src/inspector.ts`):** Always verifies both base and every overlay; ignores untrusted file `meta/overlay.allow_override` unless caller explicitly opts in; scopes collision checks strictly to mergeable data/event/overlay lanes (never `meta/*` or `time/ticks`); rejects `length_T=0` uniform overlays (`LENGTH_MISMATCH`) and cross-lane channel-ID shadowing (`CONFLICT`); distinguishes all 8 verification states (`LINK_VERIFIED`, `PARENT_MISMATCH`, `BASE_UNSEALED`, `BASE_TAMPERED`, `OVERLAY_TAMPERED`, `MISSING_OVERLAY_META`, `LENGTH_MISMATCH`, `CONFLICT`); pairs 14D `action/*` overlays (`omen/action/*`, `uncert/action/*`, `residual/action/sign2nddiff`) without duplicate standalone cards; closes rejected/stale `WShardReader`s immediately.
- **Smooth scrubbing & zero leaks (`viewer/src/viewer.ts`):** Multi-file drag-and-drop & live overlay attachment onto an open base; `"Clear Overlays"` button; `++fileLoadToken` & `cameraRenderToken` guards on the full-GOP WebCodecs `ImageBitmap[]` cache (`Promise.allSettled` cleanup on error, decoding `[kf..gopEnd]` once per GOP); and per-mount `AbortController` teardown of window drag listeners.

### 2.4 Lean Codebase Diet (Zero Legacy `cowrie.gen2` Bloat)

In pre-v0.3, we deliberately cut dead compatibility weight while keeping 100% of W-SHARD functionality and golden wire compatibility intact:
- Removed `cowrie.gen2` imports, `HAS_COWRIE`, and redundant `if HAS_COWRIE:` branches from `py/wshard/residual.py`, `py/wshard/wshard.py`, `py/wshard/__init__.py`, and `py/tests/test_wshard.py` — `residual.py` is now 100% pure vectorized NumPy with hoisted bit-power constants (`-72` net LOC).
- Deleted the 225-line legacy pre-v0.2 duplicate video parser/decoder inside `py/wshard/wpack.py` (consolidated onto `wshard.video._decode_gop_run`).
- Deleted the 85-line unused duplicate Shard v2 header/index parser (`_read_header`, `_read_index_entries`, `_resolve_names`) in `py/wshard/cli.py`.
- Removed `@deprecated` JS migration aliases (`crc32IEEE`, `simpleHash64`) from `js/src/types.ts` and `js/src/index.ts`, plus unused imports across 9 Python modules.
- Applied universal `.expanduser()` across every file-accepting API in Python (`wshard.py`, `wpack.py`, `video.py`, `qa.py`, `cli.py`, `streaming.py`, `chunked.py`, `convert.py`, `dreamer.py`, `lerobot.py`, `aloha.py`, `mcap_bridge.py`, `deepdata_bridge.py`) and fixed PyTorch `bfloat16` bridge handling.

---

## 03 · Security & Fail-Closed Invariants

Untrusted `.wshard` and `.wpack` files are treated as hostile input across Python, Go, TypeScript, and the Browser Inspector (see [`SECURITY.md`](../SECURITY.md)):

- **Integrity:** Unconditional CRC32C per block (`SHARD_FLAG_HAS_CHECKSUMS`), canonical UTF-8 `meta/identity` leaf map, `meta/pack_index` identity cross-check on Go/Python `VerifyLinks`, and `verifyIdentity: false` explicitly surfaced as `UNVERIFIED` (never `VERIFIED`) in `viewer/`.
- **Decompression & allocation ceilings:** Bounded streaming ZSTD (`MAX_DECOMPRESS_SIZE`, RFC 8878 single-frame header check before WASM), LZ4 ratio guard (`orig_size <= disk_size * 255 + 16`), `WVID` `MAX_VIDEO_PACKET_GAP_BYTES = 64` (including frame 0) and `MAX_VIDEO_GOP_BYTES = 256 MiB`, and viewer residual dimension cap (`<= 4096`).
- **Path, fork & DOM safety:** Non-overlapping span checks, duplicate block rejection, symlink-escape & traversal checks on `.wpack` unpack / chunked manifests, `allow_pickle=False` in `dreamer.py`, POSIX `os.register_at_fork` cleanup across `WPackReader` and `_DecoderPool`, and full HTML escaping (`esc()`) in `viewer/`.

---

## 04 · Concrete Production Recipes (CI-Executed)

### Recipe 1 — Pack Episodes into `.wpack` & Perform Warm 1-RTT GOP Video Seeks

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
# 20 Hz camera ticks (0..450 ms) and 100 Hz arm telemetry (0..490 ms)
cam_ts = np.arange(10, dtype=np.int64) * 50_000_000
arm_ts = np.arange(50, dtype=np.int64) * 10_000_000
ep_async.timestamps_ns = cam_ts
ep_async.observations["qpos"] = Channel(
    name="qpos",
    dtype=DType.FLOAT32,
    shape=[2],
    data=np.stack([np.arange(50, dtype=np.float32), np.ones(50, dtype=np.float32)], axis=1),
    timestamps_ns=arm_ts,
)

# Strictly causal: every aligned sample has t_sample <= t_query (zero future leakage)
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

    # Write ONLY newly predicted omen/* + uncert/* lanes (0 duplicated observations)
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
        # Contact force impulse (legitimate in robotics teleop)
        effort = np.full((40, 1), 0.1, dtype=np.float32)
        effort[15, 0] = 35.0
        ep_i.observations["effort"] = Channel("effort", DType.FLOAT32, [1], effort)
        save_wshard(ep_i, tmp / f"teleop_{i:02d}.wshard")

    cfg = QAConfig.from_profile("robotics_teleop")
    report = run_qa(tmp, config=cfg, workers=2)
    assert report.failed == 0
    assert report.passed == 4
```

### Recipe 5 — Bridging W-SHARD `episode_identity` to Cowrie v1.3.1 `CWSP` StatePages

```python
# pseudo — requires optional `cowrie-ai==1.3.1` (outside core wshard dependencies)
from pathlib import Path
import numpy as np
from wshard import verify_identity
from examples.cloud_training.common.wshard_cowrie_bridge import (
    load_episode_statepage,
    save_episode_statepage,
)

ep_id_64 = verify_identity("episode.wshard")        # exact 64-hex SHA-256
model_sha_64 = "a" * 64                             # SHA-256 of frozen backbone weights
feats = np.zeros((100, 384), dtype=np.float16)

# Pin 16 KB SHA-NI CWSP StatePage directly to W-SHARD's 64-hex episode_identity
# (writes /mnt/nvme/cwsp/<ep_id_64>.state.cowrie)
page_path = save_episode_statepage(
    Path("/mnt/nvme/cwsp"),
    model_sha64=model_sha_64,
    episode_identity_64=ep_id_64,
    ctx_tokens=int(feats.shape[0]),
    array=feats,
    runtime_id="dinov2_vits14",
)
# Fails closed on 1-byte bit-rot, model_sha mismatch, or episode_identity mismatch:
verified_feats = load_episode_statepage(
    page_path,
    expected_model_sha64=model_sha_64,
    expected_episode_identity_64=ep_id_64,
    expected_runtime_id="dinov2_vits14",
    dtype=feats.dtype,
    shape=feats.shape,
)
# For full run-level CWRF EvidenceBundle sealing, see CowrieRunLedger in wshard_cowrie_bridge.py.
```

### CLI Quick Reference

```bash
wshard inspect corpus.wpack                        # list packed episodes & pack_identity
wshard inspect corpus.wpack --episode ep_001       # inspect single episode inside .wpack
wshard verify episode.wshard --identity --strict   # CRC32C + xxHash64 + canonical SHA-256 seal
wshard qa corpus.wpack --profile robotics_teleop --workers 8 \
    --json qa.json --quarantine quarantine.json --markdown qa.md --allow-quarantine
wshard pack episodes_dir/ -o corpus.wpack          # 64B-aligned Range-GET corpus bundle
wshard unpack corpus.wpack -o extracted_dir/       # bit-exact verified unpack
```

---

## 05 · Complete Consolidated Wins Guide (All Three Receipt Families)

### 5.1 Family A — Core Container & Local Robotics Suites B1–B7 (AMD Ryzen 7 7700X)

Receipts: [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json) & [`bench/receipts/v02_b1_recheck_and_drop_probes.json`](../bench/receipts/v02_b1_recheck_and_drop_probes.json) (preregistered under `prereg_sha256: 0089637b...`, `MemoryMax=3G`; **Suites B2–B7: `31/31` PASS**):

| Capability (Suite) | Measured Result (`measured` / `derived`) | Comparison / Reference | Honest Caveat |
|---|---|---|---|
| **PushT H.264 `crf=23` video** (`B1`, 206 eps) | **`4.91 MiB` (`5.14 MB`)**, PSNR **`40.04 dB`**, SSIM **`0.9905`** | **`6.28×`** smaller than v0.1 raw zstd (`30.83 MiB`); **`0.64×`** of 2-file LeRobot AV1+Parquet (`7.68 MB`) | Two synthetic `N(0,2)` shot-noise SSIM gates (`0.9535`/`0.9523` vs `0.96`) honestly failed due to H.264 noise denoising (PSNR `37.54`/`38.47 dB` PASS) |
| **480p Random Single-Frame Seek** (`B1`, `gop=30`) | **`1.89 ms`** median (`90% CI [1.76, 2.28] ms`), **`1.000×`** GOP payload bytes | **`46.8×` faster** than full-episode decode (`88.68 ms`) | Unadjusted total-file ratio was `1.48×` when dividing `9.6 KB` fixed header+index by tiny `20 KB` GOPs |
| **Multi-Rate Causal Alignment** (`B2`, 200/100/50/30→50 Hz) | **`0.104 ms`** median, **`0` future leaks** across `10,000` queries | `f64` linear interp error **`6.15e-15`**; `active_events` 500 queries in `0.138 ms` | — |
| **Derived Overlays & Lane Reads** (`B3`) | PushT overlays **`8.90 MiB`** (**`4.47×`** smaller); 480p **`11,870×`** smaller | `lanes=["action"]` **`7,769×` faster** on 480p (`0.075 ms` vs `583.7 ms`); `2.10×` on PushT residuals | `verify_links=True` adds `3.27 ms` (`4.72 ms` vs `1.45 ms`) SHA-256 cost (disclosed transparently) |
| **`.wpack` & Real HTTP 206 Range-GET** (`B4`) | 1,000-ep enum **`2.70 ms`**; HTTP startup **`2` RTTs (`0.033%` of pack)** | **`17.93×` faster** than loose `.wshard` (`48.42 ms`); **`7.19×` faster** than NPZ `namelist()` (`19.41 ms`) | Single-channel remote read = **`2` RTTs (`0.0086%` of pack)** |
| **Columnar & Multimodal Container Parity** (`B5`) | Selective state+act **`0.139 ms`**; 480p file **`466,656 B`** (`0.9998×` Parquet+MP4) | **`4.16×` faster** than Parquet Arrow `.to_numpy()` (`0.580 ms`); **`331×–420×`** smaller than HDF5/NPZ | Write w/ `fsync=True`: `278.0 ms` vs Parquet+MP4 `245.1 ms` (`1.13×`) |
| **1 kHz Control-Loop Streaming** (`B5`, `T=10,000`) | `write_timestep()` median **`3.51 µs`**, **p99 `6.26 µs`** | **`160×` headroom** for 1 kHz loops; `2.08×` lower peak RAM (`0.95` vs `1.98 MiB`) | — |
| **Real PushT QA & Bridges** (`B6`/`B7`) | `0/206` false quarantines in **`1.49 s`** (`138.6 eps/s`); `8/8` faults caught | Bounded LeRobot LRU stayed at **`7.998 MiB <= 8 MiB`** across 1,000 random reads (`0` leaks) | — |

### 5.2 Family B — Cloud H100 6-Run Multimodal Training & Conventional A/B (`cowrie-h100`)

Receipts: [`docs/CLOUD_TRAINING_DEEP_DIVE.md`](CLOUD_TRAINING_DEEP_DIVE.md) & [`examples/cloud_training/receipts/`](../examples/cloud_training/receipts/) (1× NVIDIA H100 80GB, `prereg_sha256: ffb24d81...`, `183.67 min` Boot 2 + `~1.88 min` Boot 1, derived SPOT cost `$9.06 USD` at `assumed` `$2.93/hr`, VM verified **`TERMINATED`**):

| Pipeline & Corpus | Key W-SHARD + Cowrie Wins (`measured` / `derived`) | Honest Conventional Wins / Tradeoffs (`measured`) |
|---|---|---|
| **1. AC-JEPA (20.7M)**<br>`lerobot/droid_1.0.1` (`3,000` eps)<br>`9.09 GB` 2-cam → **`2.66 GB`** (`3.42×`) | • **`CWSP` `1,790×`** read speedup (`0.0097 s`), **`31.47×`** faster rerun (`23.16 s` warm in `01_ac_jepa/receipt_ac_jepa.json` vs `728.65 s` cold in `01_ac_jepa_v1_vicreg_dropped/receipt_ac_jepa.json`), **`3/3` tamper rejected** vs `.npy` silent bit-rot (`drift 9.73e-5` in `conv_01_ac_jepa/receipt_conv_ac_jepa.json`)<br>• **`32.23×` overlay dedup** (`353.6 KB` vs `491.3 KB` omen-only pq / `10.35 MB` w/ video)<br>• GPU train parity (`471.8 s` vs `467.7 s`, `0.88%`); `uncert_rho = 0.9009`; `jepa_evidence.cwrf` (`16.6 KB`, offline `ok: true`) | • `.npy` reads `0.29 ms/ep` faster (`0.0039 s` vs `0.0097 s`, `derived`) and cold Stage 1 writes `15%` faster (`619.1 s` vs `728.7 s`, `derived`)<br>• `8/10` gates PASS (`E1.G3` scene overfit & `E1.G5` uncalibrated proprio probe honest FAIL on both stacks) |
| **2. Flow-ACT (3-cam)**<br>`lerobot/xvla-soft-fold` (`500` eps)<br>`21.87 GB` → **`15.97 GB`** (`1.37×`) | • **`0` future leaks** (`221,787` steps) vs **`54.711%` (`447,985 / 818,828`) raw Parquet future leaks**<br>• **`127.14×` overlay dedup** (`2.14 MB` vs `3.19 MB` omen-only pq / `246.24 MB` w/ video)<br>• 3-cam beats 1-cam `-34.5%` MSE; 10-step ODE cuts jerk **`12.1×`**; `flow_policy_evidence.cwrf` (`16.6 KB`, `CAP_V2` signed, offline `ok: true`) | • **Local-NVMe seek loss:** upstream `GOP=2` AV1 + persistent handles beat v0.2 `gop=10` W-SHARD **`1.99×`** (`292.76 s` vs `581.51 s`; triggered pre-v0.3 cache+pool upgrades!)<br>• `9/10` gates PASS (`E2.G3` `0.527×` vs `<= 0.50×` CI UB near-miss) |
| **3. VQ-LAM + DataComp-VLM**<br>`Shofo/shofo-tiktok` + DROID<br>`13.31 GB` → **`705.0 MB`** (`18.88×`\*) | • **`10/10` gates PASS**; **`86` corrupt MP4s** + **`94` QA faults** isolated; `lanes=["signal","time"]` (`0` violations) + `0x84` taint + `EPI_ESTIMATED`<br>• Arm B beats Arm A FDM (`-0.000815`, `0` excl.); **Arm C (70/30 mix) achieves `+0.0308` per-ep $R^2$** zero-shot DROID Franka transfer over Arm B (`90% CI [+0.0192, +0.0429]`)<br>• **`80.87×` overlay dedup** (`70.2 KB` vs `160.4 KB` loose sidecars / `26.62 MB` w/ MP4); `lam_evidence.cwrf` (`16.6 KB`, offline `ok: true`) | • `18.88×` size ratio includes lossy `224×224 @ 10 FPS, <= 150 fr`, audio-stripped `crf=23` transcode<br>• Matched Arm A raw MP4 beat `crf=23` by `-0.0106` TikTok FDM MSE (`0.34675` vs `0.35734`); cold `.npy` extraction faster (`373.4 s` vs `520.3 s`) |

### 5.3 Family C — Pre-v0.3 Paired Architectural Upgrades (`bench/receipts/v03_upgrades.json`)

Measured on this Ryzen 7 7700X host (`cpu_count: 16`, `Linux-6.17.12`, Python `3.12.15`, invoked under `MemoryMax=3G` with Go `1.25.5`; receipt `git_sha: 3e8c04cf...`, `git_dirty: true` capturing the uncommitted pre-v0.3 working tree; `bit_exact_max_abs_diff = 0`, `bit_identical_json = true`). Note on interleaving: `v03_upgraded_warm` ran **ABBA-interleaved** against `v02_baseline`, whereas `v03_cold_amortized` ran in a sequential pre-pass before the ABBA loop:

| Pre-v0.3 Upgrade | v0.2 Baseline (`measured`) | Pre-v0.3 Upgraded (`measured`) | Net Paired Gain (`measured` / `derived`) |
|---|---|---|---|
| **Python `WPackReader` H.264 480p Seek** (60 seeks) | `3.0` Range-GETs/seek · `1.1466×` ideal bytes · `1.9516 ms/seek` | **Cold amortized (seq. pre-pass):** `1.1333` GETs · `1.0098×` ideal · `1.6788 ms`<br>**Warm steady (ABBA):** **`1.0` GET** · **`1.0000×` ideal** · `1.7437 ms` | **`3.0×` fewer Range-GETs** · exact **`1.0000×`** GOP bytes · **`1.1625×`** cold (`[1.128, 1.196]`) / **`1.1192×`** ABBA warm (`[1.092, 1.147]`), `0` pixel diff |
| **Python `WPackReader` AV1 480p Seek** (60 seeks) | `3.0` Range-GETs/seek · `1.2258×` ideal bytes · `2.2838 ms/seek` | **Cold amortized (seq. pre-pass):** `1.1333` GETs · `1.0151×` ideal · `1.9933 ms`<br>**Warm steady (ABBA):** **`1.0` GET** · **`1.0000×` ideal** · `1.9862 ms` | **`3.0×` fewer Range-GETs** · exact **`1.0000×`** GOP bytes · **`1.1457×`** cold (`[1.113, 1.177]`) / **`1.1498×`** ABBA warm (`[1.133, 1.169]`), `0` pixel diff |
| **Go `WPackReader.ReadVideoGOP`** (zero-CGO, 5 runs) | `9,763 ns/op` · `19,580 B/op` · `71 allocs/op` | **`1,323 ns/op`** · **`8,020 B/op`** · **`3 allocs/op`** | **`7.38×` faster** · **`2.44×` fewer bytes/op** · **`23.67×` fewer allocs/op** |
| **`wshard qa` Profile Calibration** (`synthetic_contact_teleop_stress`, 24 clean + 8 fault) | `strict`: `24/24` (`100%`) false quarantines · `8/8` fault recall | `robotics_teleop`: **`0/24` (`0.0%`)** false quarantines · **`8/8` (`100%`)** fault recall | Eliminates contact-impulse, binary-gripper, ±π-wrap & 1-tick-drop false quarantines while catching `100%` of real faults *(synthetic stress suite; PushT 206-ep control remains `0/206`)* |
| **`wshard qa` L2-Cache MAD + Parallel `--workers`** (32 × 224p×120f H.264) | v0.3 `w=1` (`tc=1`): `0.6686 s` · (`auto`): `0.5282 s`<br>*(Pre-MAD-rewrite `w=1`: `1.3330 s` `lane-reported`; `144.5 MB` temp buffers `derived`)* | `w=4` (`tc=1`): **`0.3064 s`**<br>`w=8` (`tc=1`): **`0.3046 s`**<br>*(analytical `0.301 MB/ep` temp buffers `derived`)* | **`480×` lower analytical temp buffers** (`derived`) · **`2.19×`** scaling (`w=8` vs `w=1 tc=1`, `measured`) · **`1.73×`** vs `w=1 auto` (`measured`) · **`105.1 eps/s`** (`derived`), `bit_identical_json: true` |

---

## 06 · Master Kept / Not-Kept Ledger (Drop-with-Numbers)

| Design Candidate | Measured Result & Receipt | Verdict |
|---|---|---|
| **Short-GOP uncompressed `ContentTypeVideo` + `WVID` index** | PushT `4.91 MiB` (`6.28×` vs v0.1 zstd, `0.64×` vs LeRobot), `40.04 dB` PSNR; `1.89 ms` 480p random seek (`46.8×` vs full decode) (`v02_results.json`) | **KEPT** |
| **ZSTD outer compression on H.264 bitstream** | `-2.04%` size (`422.5 → 413.9 KB`), `+1.15 ms` write cost, **breaks O(1) GOP byte-range seek** (`v02_b1_recheck_and_drop_probes.json`) | **DROPPED** |
| **Long GOP (`gop=250`) default vs Short GOP (`gop=30`)** | `-10.69%` file size, **`5.32×` slower random seek** (`2.20 → 11.72 ms`) (`v02_b1_recheck_and_drop_probes.json`) | **DROPPED** |
| **Pre-v0.3 dual-budget LRU caches + PID/epoch-safe PyAV pool + thread-local `VideoReformatter`** | Warm seeks **`3.0 → 1.0` Range-GETs**, **`1.0000×`** ideal GOP bytes, **`1.12×–1.15×`** ABBA local NVMe, Go **`7.38×`** (`71 → 3 allocs/op`), real `os.fork()` H.264/AV1 PASS (`v03_upgrades.json`) | **KEPT** |
| **Legacy `cowrie.gen2` / `HAS_COWRIE` compat & dead duplicate parsers (`wpack.py`, `cli.py`, JS aliases)** | Zero real users; removing cut **~400 LOC** of dead compat & duplicate decoders while preserving `100%` of wire format & golden hashes | **DROPPED** |
| **`ProcessPoolExecutor(spawn)` for `wshard qa --workers`** | In earlier 48-ep probe (`lane-reported`), slower than `ThreadPoolExecutor` (`2.78×` vs `3.33×` due to spawn startup tax) and broke `<stdin>`/Jupyter; shipped GIL-free `ThreadPoolExecutor` + L2-cache pairwise `uint8` MAD hits **`105.1 eps/s`** (`2.19×` scaling at `tc=1`, `v03_upgrades.json`) with **`480×` lower analytical temp buffers** (`derived`) | **DROPPED** (`ThreadPoolExecutor` **KEPT**) |
| **Full-copy derived episodes vs parent-verified `meta/overlay`** | Full copies inflate storage **`4.47×`–`11,870×`** locally (`v02_results.json`) and **`32.2×`–`127.1×`** on H100 (`receipt_{ac_jepa,flow_policy,vq_lam}.json`) | **DROPPED** (`meta/overlay` **KEPT**) |
| **Cowrie `CWSP` 16 KB StatePages vs raw `.npy` cache** | `1,790×` vs live, `31.47×` faster reruns (`01_ac_jepa_v1_vicreg_dropped/` → `01_ac_jepa/`), **`3/3` tamper rejected** vs `.npy` `silent_corruption_accepted: true` (`conv_01_ac_jepa/`) at `+0.29 ms/ep` (`derived`) | **KEPT** |
| **AC-JEPA `v1` VICReg `cov_weight=0.005` on frozen DINOv2 targets** | Fought frozen target correlations, suppressed causal action sensitivity (`-0.0374` vs `-0.1504` in `v2`) (`01_ac_jepa_v1_vicreg_dropped/`) | **DROPPED** |

---

## SUMMARY

- **Clean Two-Plane Architecture:** W-SHARD (`Shard v2`, `role=0x05`/`.wshard` & `role=0x09`/`.wpack`) owns sealed multimodal episodes, short-GOP `WVID` random seeks, native per-channel causal timelines, zero-duplication parent-bound overlays, calibrated parallel QA, and zero-install browser inspection (`231.4 KiB` JS + `245.9 KiB` WASM) in Python, Go (zero-CGO), and TypeScript—with **zero runtime dependency on Cowrie** after cutting legacy `cowrie.gen2` / `HAS_COWRIE` bloat. Cowrie v1.3.1 attaches cleanly through one exact 64-hex SHA-256 `episode_identity ≡ doc_cid` seam for `COWR` frames, SHA-NI `CWSP` feature caches, sticky taint (`0x84`) / epistemic tags (`EPI_ESTIMATED`), and offline 16.6 KB `CWRF` EvidenceBundles.
- **Pre-v0.3 Verified Upgrades:** Warm `.wpack` seeks cut Range-GETs **`3.0 → 1.0`** (`1.0000×` ideal GOP bytes, `1.12×–1.15×` ABBA local NVMe paired speedup, `bit_exact=0`, real `os.fork()` H.264/AV1 safe); Go `ReadVideoGOP` runs **`7.38×` faster** (`71 → 3 allocs/op`); `wshard qa` cuts frozen-frame temporary buffers **`480×`** (`derived`, `144.5 MB → 0.301 MB/ep`), eliminates synthetic contact-teleop false quarantines (`24/24 → 0/24` with `8/8` recall), and scales `2.19×` (`tc=1`) to **`105.1 eps/s`** with bit-identical JSON; and `viewer/` verifies `(base + overlay)` live in-browser with full-GOP WebCodecs caching.
- **Consolidated Proof:** Backed by three committed receipt families—Suites B1–B7 (`31/31` PASS on B2–B7, `bench/receipts/v02_results.json`), 6 matched H100 training runs (`54.71% → 0%` future leaks, `10/10` VQ-LAM DataComp-VLM sweep, `32×–127×` overlay dedup, `3/3` offline `CWRF` bundles, `docs/CLOUD_TRAINING_DEEP_DIVE.md`), and pre-v0.3 paired upgrades (`bench/receipts/v03_upgrades.json`).
