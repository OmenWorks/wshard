# Roadmap

This document tracks what came out of the adversarial format reviews and what
remains open after the **Robotics v0.2** (`robotics-v02`) and reader-hardening
milestones.

---

## Completed in Robotics v0.2 & Reader Hardening

- **TypeScript identity & read-only reader scope (`@wshard/core`):** Scoped `@wshard/core`
  to a hardened read-only Node.js and browser reader (`WShardReader`) with full
  `episodeIdentity` and `verifyIdentity(expected?)` verification (including strict
  UTF-8 byte-order `glyph SPEC-CANON` checks on `meta/identity`), powering the
  synchronized browser episode inspector in `viewer/`.
- **Opaque keyframe-indexed video blocks (`ContentTypeVideo = 0x0008` + `WVID`):**
  Short-GOP H.264, AV1, and MJPEG bitstreams stored uncompressed in `signal/<cam>`
  alongside a fixed-stride `16 + 32×N` byte `index/<cam>` (`WVID` v1), both sealed in
  `meta/identity`, enabling O(1) enclosing-GOP random frame seeks without pulling codecs
  into the core Go or TypeScript container parsers.
- **Multi-rate asynchronous timelines, event spans & causal alignment:** Per-channel
  `time/<lane>/<ch>` `int64` nanosecond timelines, canonical JSON `event/<name>`
  (`wshard.event.v1`), and `ep.align()` (`"causal_nearest"`, `"hold"`, `"nearest"`,
  `"linear"`) with validity masks and zero future leakage.
- **First-class derived overlay shards & lane-level selective reads:** `meta/overlay`
  (`wshard.overlay.v1`) with fail-closed `verify_identity` parent-link checks, collision
  guards, and 9-lane pre-seek / pre-decompress selective reads in Python and Go.
- **Packed dataset bundles (`.wpack`, `role = 0x09`) & HTTP 206 Range-GET:** 64-byte-aligned
  Shard v2 bundles with Entry 0 `meta/pack_index` (`wshard.pack.v1`), 2-RTT startup,
  range-coalesced partial channel and GOP reads over HTTP 206 (`HttpRangeReader`,
  `WPackReader`, Go `OpenWPackRange`), and `wshard pack` / `unpack` / `inspect`.
- **Automated data-hygiene suite (`wshard qa`) & robotics importers:** Six deterministic
  checks (`integrity`, `nan_inf`, `frozen_frames`, `velocity_spikes`, `timestamps`,
  `duplicates`) calibrated on real PushT (`0/206` false quarantines), plus
  `aloha_hdf5_to_wshard` (ALOHA/ACT & robomimic), `mcap_to_wshard` (ROS2 CDR & JSON),
  and hardened `wshard.lerobot` (all 13 dtypes, `meta.fps`, video mode, bounded-MB LRU).
- **Container & decompression hardening:** Bounded streaming ZSTD/LZ4 decompression bomb
  defenses across Go, Python, and TypeScript, unconditional CRC32C verification under
  `ShardFlagHasChecksums`, symlink-escape protection on chunked manifests and `.wpack`
  unpacking, and live execution of every doc Python block via `py/tests/test_docs.py`.

---

## Open items (considered, not scheduled)

### 1. Per-channel compression API on tensor blocks

The container stores compression flags per block, and writers already leave
`ContentTypeVideo`, `index/*`, tiny (`< 64 B`) blocks, and incompressible blocks
uncompressed automatically while compressing remaining blocks with the file's chosen
codec (`zstd` or `lz4`). Exposing an explicit per-channel codec map (for example,
`zstd` on `signal/depth` and `lz4` on `signal/joint_pos` in a single `save_wshard` call)
remains a small ergonomic addition in Python and Go, testable via `episode_identity`
invariance.

### 2. Arrow / Polars / DuckDB zero-copy bridge (Python, read-only first)

Tensor blocks are contiguous, aligned, typed, and known-shape, mapping cleanly onto
Arrow `FixedSizeList` buffers so Polars and DuckDB can query scalar and low-dimensional
episode channels without copying payloads. Main design details are `bf16` extension
type handling and multi-dimensional shape nesting.

### 3. `Episode.metadata` persistence policy

`Episode.metadata` (`Dict[str, Any]`) is currently an in-memory helper field and is not
serialized to `meta/episode` (nor included in `meta/identity`). Callers needing durable,
sealed key-value metadata today should use `Provenance.source` (`Dict[str, str]`) or
`event/*` segment `meta` objects. Deciding whether to serialize `Episode.metadata` as
canonical JSON inside `meta/episode` or reject non-empty `Episode.metadata` on save is an
open API decision before 1.0.

### 4. Real cloud S3 / GCS multi-client stress benchmarks

`.wpack` Range-GET startup, single-channel reads, and single-GOP video seeks are
benchmarked against a local RFC 7233 HTTP 206 server (`HttpRangeReader`). Running
high-concurrency distributed dataloader benchmarks directly against remote S3 / R2 / GCS
buckets with variable network RTTs is the next empirical step.

### 5. Optional schema validation profiles

Block-name conventions (`signal/`, `action/`, `omen/`, `uncert/`, `residual/`, `event/`)
remain intentionally flexible. An optional schema profile declaring expected channel IDs,
dtypes, and shapes for a robot embodiment could catch producer mismatches early without
making rigid schemas mandatory in the base container.
