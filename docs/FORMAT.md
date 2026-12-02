# WShard Format — At a Glance

A quick reference for readers who need the layout without reading every byte of [DEEP_DIVE.md](DEEP_DIVE.md) or [ROBOTICS_V02_SPEC.md](ROBOTICS_V02_SPEC.md). All field offsets and invariants are confirmed against `go/shard/shard_format.go`, `py/wshard/wshard.py`, and `js/src/reader.ts`.

---

## 1. File layout

```
┌─────────────────────────────────────────────┐
│  Header (64 bytes, fixed)                   │
├─────────────────────────────────────────────┤
│  Index  (N × 48 bytes)                      │
│  one entry per named block                  │
├─────────────────────────────────────────────┤
│  String table  (variable)                   │
│  UTF-8 block names, concatenated            │
├─────────────────────────────────────────────┤
│  Alignment padding (0x00 bytes)             │
├─────────────────────────────────────────────┤
│  Data blocks  (each 32- or 64-byte aligned) │
│  independently addressable, independently   │
│  compressed                                 │
└─────────────────────────────────────────────┘
```

The header is always parseable with a single `read(64)` call. The index immediately follows at byte 64.

---

## 2. Header (64 bytes)

All multi-byte integers are little-endian. Source: `WriteShardHeader` / `ReadShardHeader` in `go/shard/shard_format.go`.

| Offset | Size | Field | Value / Notes |
|--------|------|-------|---------------|
| 0x00 | 4 | magic | `SHRD` (`0x53 0x48 0x52 0x44`) |
| 0x04 | 1 | version | `0x02` |
| 0x05 | 1 | role | `0x05` for `.wshard` episodes & overlays; `0x09` for `.wpack` bundles ([ROBOTICS_V02_SPEC.md §4](ROBOTICS_V02_SPEC.md)) |
| 0x06 | 2 | flags | LE uint16; feature flag bits (see below) |
| 0x08 | 1 | alignment | 0, 16, 32, or 64 bytes (any other value is rejected) |
| 0x09 | 1 | compression\_default | `0`=none, `1`=zstd, `2`=lz4 (values `> 2` are rejected) |
| 0x0A | 2 | index\_entry\_size | LE uint16; must be 48 |
| 0x0C | 4 | entry\_count | LE uint32; number of blocks (`<= 10,000,000`) |
| 0x10 | 8 | string\_table\_offset | LE uint64; absolute byte offset |
| 0x18 | 8 | data\_section\_offset | LE uint64; absolute byte offset |
| 0x20 | 8 | schema\_offset | LE uint64; 0 if no schema |
| 0x28 | 8 | total\_file\_size | LE uint64; when non-zero, must equal exact on-disk file size |
| 0x30 | 16 | reserved | zeroed |

**Total: 64 bytes.** The header fits in one 512-byte disk sector with room to spare.

**Flag bits (offset 0x06):**

| Bit | Constant | Meaning |
|-----|----------|---------|
| 0x0002 | `ShardFlagLittleEndian` | Little-endian payload byte order |
| 0x0010 | `ShardFlagHasSchema` | Schema section present |
| 0x0020 | `ShardFlagHasChecksums` | Per-entry CRC32C checksums required on every block (`checksum == 0` is verified, never skipped) |
| 0x0040 | `ShardFlagStreaming` | Written by streaming writer |
| 0x0080 | `ShardFlagHasContentTypes` | Content type hints present in index entry `reserved[0:2]` |

---

## 3. Index entries (48 bytes each)

The index starts at byte 64 and contains `entry_count` entries of exactly 48 bytes each. Non-empty block extents `[data_offset, data_offset + disk_size)` must lie within `[data_section_offset, file_size]` and must not overlap.

| Offset | Size | Field | Notes |
|--------|------|-------|-------|
| 0x00 | 8 | name\_hash | xxHash64 of UTF-8 name (LE uint64) |
| 0x08 | 4 | name\_offset | Offset into string table (LE uint32) |
| 0x0C | 2 | name\_len | Length of name in bytes (LE uint16; `> 0`) |
| 0x0E | 2 | flags | Compression flags (LE uint16; see below) |
| 0x10 | 8 | data\_offset | Absolute byte offset in file (LE uint64) |
| 0x18 | 8 | disk\_size | Size on disk, compressed (LE uint64) |
| 0x20 | 8 | orig\_size | Uncompressed size (LE uint64) |
| 0x28 | 4 | checksum | CRC32C of uncompressed data (LE uint32) |
| 0x2C | 4 | reserved | LE uint32: low 16 bits = `ContentType` (`0x0000`=unknown, `0x0001`=tensor, `0x0002`=JSON, `0x0008`=video bitstream, `0x000A`=binary blob), high 16 bits = tag bits |

**Total: 48 bytes per entry.**

**Entry flag bits (offset 0x0E):**

| Bit | Constant | Meaning |
|-----|----------|---------|
| 0x0001 | `EntryFlagCompressed` | Block is compressed |
| 0x0002 | `EntryFlagZstd` | Compression type: zstd |
| 0x0004 | `EntryFlagLZ4` | Compression type: lz4 |
| 0x0008 | `EntryFlagChunked` | Block is chunked |

**Codec resolution rules (identical across Go, Python, and TypeScript):**
- If `EntryFlagCompressed` (`0x0001`) is **not** set: neither `EntryFlagZstd` nor `EntryFlagLZ4` may be set, and `disk_size` must equal `orig_size`.
- If `EntryFlagCompressed` **is** set: `EntryFlagZstd` and `EntryFlagLZ4` cannot both be set. If one is set, that codec is used; if neither is set, readers fall back to header `compression_default` (and reject the file if `compression_default == 0`).

**Fast lookup:** a reader scanning for a named block hashes the target name with xxHash64 and compares against `name_hash` values — 8 bytes per entry, no string-table parse needed. For a 50-block file: 64 + 50×8 = 464 bytes read total.

---

## 4. String table

The string table occupies the bytes from `string_table_offset` to `data_section_offset`. It contains the full UTF-8 names of all blocks, concatenated without separators or length prefixes. Each index entry points into it via `name_offset` (from the start of the string table) and `name_len`. Duplicate names and invalid UTF-8 sequences are rejected.

---

## 5. Block namespaces

Readers route blocks into structured `Episode` fields by prefix:

| Prefix / Block | Role | Examples |
|--------|------|---------|
| `meta/` | Canonical JSON metadata | `meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`, `meta/identity` |
| `signal/` | Ground-truth observations (tensors or `ContentTypeVideo = 0x0008` bitstreams) | `signal/rgb`, `signal/joint_pos`, `signal/cam_front` |
| `index/` | `WVID` v1 keyframe/packet frame index (`16 + 32×N` bytes, `ContentTypeBlob = 0x000A`) | `index/cam_front` |
| `action/` | Agent actions | `action/ctrl`, `action/gripper` |
| `time/` | Episode-level or per-channel asynchronous `int64` nanosecond timelines | `time/ticks`, `time/timestamps_ns`, `time/signal/imu`, `time/action/ctrl` |
| `event/` | Canonical JSON subtask / language / contact spans (`wshard.event.v1`) | `event/subtasks`, `event/language` |
| `omen/` | Model predictions | `omen/joint_pos/dreamer` |
| `uncert/` | Uncertainty estimates | `uncert/joint_pos/dreamer/std` |
| `residual/` | Compressed residual encodings | `residual/joint_pos/sign2nddiff` |
| `reward` | Reward signal (`f32[T]`) | `reward` |
| `done` | Terminal flags (`bool[T]`) | `done` |
| `truncation` | Time-limit / horizon truncation flags (`bool[T]`) | `truncation` |

Custom namespaces (`my_team/sensor_x`) remain accessible via the low-level block reader APIs.

---

## 6. Data types

13 types, matching the union of numpy, PyTorch, and Go primitive types.

| WShard | Bytes | numpy equiv | Notes |
|--------|-------|-------------|-------|
| `f32` | 4 | float32 | Default for most signals |
| `f64` | 8 | float64 | High-precision physics |
| `f16` | 2 | float16 | Inference outputs |
| `bf16` | 2 | bfloat16\* | Uses `ml_dtypes.bfloat16` when installed; 2-byte raw fallback |
| `i64` | 8 | int64 | Nanosecond timestamps, large indices |
| `i32` | 4 | int32 | Ticks, action indices, labels |
| `i16` | 2 | int16 | Quantized signals |
| `i8` | 1 | int8 | Quantized weights |
| `u64` | 8 | uint64 | Hashes, addresses |
| `u32` | 4 | uint32 | Indices, masks |
| `u16` | 2 | uint16 | Depth images |
| `u8` | 1 | uint8 | RGB pixels, encoded video bytes |
| `bool` | 1 | bool\_ | `done` / `truncation` flags |

---

## 7. Compression & checksums

Compression is per-block. Each index entry carries its own compression flags independently of header `compression_default`:

| Codec | Flag bits | Notes |
|-------|-----------|-------|
| none | `0x0000` | Raw bytes; aligned for zero-copy mmap (`ContentTypeVideo`, `index/*`, and `.wpack` `ep/*` blocks are always `none`) |
| zstd | `0x0003` | `EntryFlagCompressed` \| `EntryFlagZstd` |
| lz4 | `0x0005` | `EntryFlagCompressed` \| `EntryFlagLZ4` |

CRC32C (Castagnoli) is computed over the **uncompressed** bytes and stored in the index entry. All WShard writers set `ShardFlagHasChecksums` (`0x0020`), under which every reader (Go, Python, TypeScript, and `wshard verify`) verifies every block's CRC32C unconditionally (never skipping `checksum == 0`).

---

## 8. Alignment

Data blocks start at boundaries determined by the `alignment` field in the header (`0`, `16`, `32`, or `64` bytes). `.wshard` episodes default to 32-byte alignment (AVX2); `.wpack` dataset bundles use 64-byte alignment (AVX-512 / cache line) so every embedded `.wshard` preserves inner 32-byte and 64-byte alignment under `mmap`. Padding bytes are `0x00`.

---

## 9. Identity and provenance

Every `meta/` and `event/` JSON block is hashed into `meta/identity`, so every writer emits **canonical JSON** (`glyph SPEC-CANON §1–§4`: UTF-8 byte-order key sorting, zero insignificant whitespace, RFC 8785 §3.2.2.2 string escaping, safe integer bound `±(2^53 - 1)`):

- **`meta/wshard` version negotiation:** When an episode uses only v0.1 features, writers emit `{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.1"}` (preserving 100% bit-exact identity on all v0.1 files). When an episode uses any v0.2 feature (`ContentTypeVideo`, per-channel `time/*`, `event/*`, `epoch_ns_str`, or `meta/overlay`), writers emit `"version":"0.2"`. Readers accept `"0.1"` and `"0.2"`.
- **`meta/channels` is deterministically sorted** by channel id within each group (`signal`, `action`, `omen`, `uncert`) and omits unset optional keys (`modality`, `sampling_rate_hz`, `content_type`, `time_block`, `length`, `index_block`, `video`) so Python and Go produce identical canonical bytes.
- **`meta/identity` is written last**, committing to the uncompressed SHA-256 of every other block in the shard:

```json
{"entries":{"<block name>":"<sha256 hex of its uncompressed bytes>"},
 "leaf":"sha256","v":1}
```

The episode's identity is `sha256(meta/identity)` (64 lowercase hex), invariant across `none` / `zstd` / `lz4` compression, alignment, and writer language.

`meta/provenance` (optional) and `meta/overlay` (required on derived overlay shards) are written **before** `meta/identity` so the seal commits to both run lineage (`prev_identity`) and overlay parent linkage (`parent_identity`).

| Capability | Python (`wshard`) | Go (`shard`) | TypeScript (`@wshard/core`, read-only) |
|---|---|---|---|
| Read sealed identity | `episode_identity(p)` | `EpisodeIdentity(p)` | `reader.episodeIdentity` |
| Re-hash all blocks & verify canonical seal | `verify_identity(p)` | `VerifyIdentity(p)` | `await reader.verifyIdentity()` |
| Verify against expected 64-hex | `verify_identity(p, expected=)` | `VerifyIdentityAgainst(p, hex)` | `await reader.verifyIdentity(hex)` |
| Read provenance | `episode_provenance(p)` | `EpisodeProvenance(p)` | `reader.provenance` |

---

## 10. Robotics v0.2 extensions (normative reference)

All v0.2 additions ride inside the unchanged Shard v2 binary container; see [ROBOTICS_V02_SPEC.md](ROBOTICS_V02_SPEC.md) for the complete wire & API specification:

| Feature | Wire Representation | Spec Section |
|---|---|---|
| Keyframe-indexed video | Uncompressed `signal/<cam>` (`ContentTypeVideo = 0x0008`, H.264/AV1/MJPEG) + fixed-stride `16 + 32×N` byte `WVID` `index/<cam>` (`ContentTypeBlob = 0x000A`) | [ROBOTICS_V02_SPEC.md §1](ROBOTICS_V02_SPEC.md) |
| Multi-rate timelines & events | Per-channel `int64` LE `time/<lane>/<ch>` + canonical JSON `event/<name>` (`wshard.event.v1`) + `ep.align()` | [ROBOTICS_V02_SPEC.md §2](ROBOTICS_V02_SPEC.md) |
| Derived overlay shards & lane reads | `meta/overlay` (`wshard.overlay.v1`, `parent_identity` verified fail-closed) + 9-lane selective pre-seek filtering + `truncation` | [ROBOTICS_V02_SPEC.md §3](ROBOTICS_V02_SPEC.md) |
| Packed dataset bundles (`.wpack`) | Shard v2 `role = 0x09`, `alignment = 64`, Entry 0 `meta/pack_index` (`wshard.pack.v1`) + uncompressed `ep/<episode_id>` shards for 2-RTT HTTP 206 / S3 Range-GET | [ROBOTICS_V02_SPEC.md §4](ROBOTICS_V02_SPEC.md) |
| Automated QA & ecosystem bridges | `wshard qa` (`wshard.qa.v1`, `wshard.quarantine.v1`), ALOHA/robomimic HDF5, ROS2/MCAP multi-rate, hardened `wshard.lerobot` | [ROBOTICS_V02_SPEC.md §5](ROBOTICS_V02_SPEC.md) |

---

## 11. Cross-language parity

Go and Python writers emit identical 64-hex `episode_identity` digests across both v0.1 and v0.2 episodes and overlays. Go (`golden/generate.go`) generates committed reference `.wshard` fixtures in `golden/`, and Go, Python, and the TypeScript `@wshard/core` reader verify CRC32C checksums, xxHash64 hashes, tensor payloads, and `meta/identity` digests against `golden/golden_hashes.json` in CI:

```
CRC32C("hello")          = 0x9a71bb4c
xxHash64("signal/obs")   = 0x86f8c8413116a0ae
```
