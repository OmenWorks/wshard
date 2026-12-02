# Security

WShard is a binary data container, not an execution format. Readers in Go,
Python, and TypeScript (`@wshard/core`) treat `.wshard` and `.wpack` files as
untrusted bytes and never execute code embedded in episode files.

## Shipped reader & container hardening

### 1. Container, index, and decompression-bomb defenses
- **Header & structural validation:** Readers validate `SHRD` magic, `version == 0x02`,
  expected `role` (`0x05` for episodes/overlays, `0x09` for `.wpack`), `alignment`
  in `{0, 16, 32, 64}`, `compression_default` in `{0, 1, 2}`, `index_entry_size == 48`,
  bounded `entry_count` (`<= 10,000,000`), bounded index (`<= 1 GB`) and string-table
  (`<= 100 MB`) extents, and exact `total_file_size` matching on-disk size (rejecting
  truncated files and trailing garbage).
- **Non-overlapping extents & flag invariants:** Readers reject duplicate, empty, or
  invalid-UTF-8 block names, overlapping non-empty `[data_offset, data_offset + disk_size)`
  extents, codec bits (`EntryFlagZstd` / `EntryFlagLZ4`) set without `EntryFlagCompressed`,
  conflicting codec bits, and uncompressed blocks where `disk_size != orig_size`.
- **Streaming bounded ZSTD & LZ4 decompression (bomb & pre-allocation defense):**
  Compressed blocks are capped at `MAX_DECOMPRESS_SIZE` (1 GiB; uncompressed
  `ContentTypeVideo` streams above 1 GiB remain seekable without full-block allocation),
  and all three runtimes guard against small frames claiming huge `orig_size` or
  unknown-content-size decompression bombs:
  - **Go (`go/shard/shard_format.go`):** Validates single-frame RFC 8878 headers up front,
    pools streaming `*zstd.Decoder` instances capped via `WithDecoderMaxMemory(MaxDecompressSize)`
    and `WithDecoderMaxWindow(128 << 20)`, reads through `io.LimitReader(zr, int64(origSize)+1)`
    with bounded initial buffer growth, and requires exact decoded byte length `== origSize`.
    LZ4 enforces `origSize <= uint64(len(data))*255 + 16` before allocating output buffers.
  - **Python (`py/wshard/compress.py`):** Parses single-frame RFC 8878 extents (rejecting
    concatenated frames or trailing bytes), streams unknown-size ZSTD frames in 64 KiB
    chunks (`max_window_size = 128 MiB`, `read_across_frames=False`) aborting immediately
    past `orig_size`, enforces `len(out) == orig_size`, and checks LZ4
    `orig_size <= len(data)*255 + 16` prior to `lz4.block.decompress`.
  - **TypeScript (`js/src/compress.ts`):** `parseZstdFrameHeader` validates RFC 8878 magic,
    descriptor bits, single-frame bounds, and `frameContentSize === origSize <= MAX_DECOMPRESS_SIZE`
    *before* invoking `@bokuweb/zstd-wasm` (rejecting unknown-content-size or multi-frame
    ZSTD inputs without allocating WASM heap), and enforces bounded LZ4 output lengths.
- **Strict `CRC = 0` enforcement under `SHARD_FLAG_HAS_CHECKSUMS` (`0x0020`):**
  All writers set `SHARD_FLAG_HAS_CHECKSUMS` in the 64-byte header and store per-block
  CRC32C (Castagnoli) over uncompressed bytes. Go (`ReadEntryWithVerify`), Python
  (`load_wshard` and `wshard verify`), and TypeScript (`WShardReader`) unconditionally
  verify CRC32C whenever `SHARD_FLAG_HAS_CHECKSUMS` is set or `entry.checksum != 0` —
  zeroing `entry.checksum` after modifying block bytes is rejected across all readers.
- **Dtype & shape validation:** Only the 13 documented dtypes are accepted; shape products
  are overflow-checked and verified against uncompressed tensor byte lengths.

### 2. Cryptographic content identity & canonical JSON (`meta/identity`)
- **All three runtimes + CLI verify `meta/identity`:**
  - **Python:** `verify_identity(path, expected=...)`
  - **Go:** `VerifyIdentity(path)` and `VerifyIdentityAgainst(path, expected)`
  - **TypeScript (`@wshard/core`):** `await reader.verifyIdentity(expected)`
  - **CLI:** `wshard verify <path> --identity [--expected <64hex>]` (streams uncompressed
    blocks in 1 MiB chunks without slurping multi-GB files into RAM).
- **Canonical JSON enforcement (`glyph SPEC-CANON`):** `meta/identity` (along with
  `meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`, and
  `event/*`) must be byte-exact canonical JSON with UTF-8 byte-order key sorting and
  RFC 8785 §3.2.2.2 string escaping (integers bounded to `±(2^53 - 1)`, invalid UTF-8
  and duplicate keys rejected, nesting depth bounded). Python, Go, and TypeScript
  `verifyIdentity()` all reject non-canonical `meta/identity` payloads.

### 3. Robotics v0.2 & converter protections
- **Video index (`WVID`) bounds (`docs/ROBOTICS_V02_SPEC.md` §1.4):** Go, Python, and
  TypeScript enforce `MAX_VIDEO_FRAMES = 1_000_000`, `MAX_VIDEO_PACKET_BYTES = 64 MiB`,
  `MAX_VIDEO_PACKET_GAP_BYTES = 64` (blocking sparse-packet GOP memory amplification),
  `MAX_VIDEO_GOP_BYTES = 256 MiB`, keyframe-at-frame-0, and monotonic `pts_ns` and byte
  extents inside `signal/<cam>`.
- **Derived overlay fail-closed verification (`verify_links=True`):** By default,
  `load_wshard(path, overlays=[...], verify_links=True)` (Python) and
  `OpenWShardWithOptions` (`VerifyLinks` nil/`true` in Go) run full on-disk
  `verify_identity` on both the base episode and every overlay shard, validate
  `meta/overlay` (`wshard.overlay.v1`), assert `overlay.parent_identity == source_identity`
  (`OverlayLinkError` / `ErrOverlayLink`), and reject channel or lane collisions
  (`OverlayConflictError` / `ErrOverlayConflict`) unless `allow_override=True`.
- **Chunked episode symlink-escape defense:** Both Python (`ChunkedEpisodeReader`,
  `validate_chunk_chain`) and Go (`resolveChunkPath` via `filepath.EvalSymlinks`) reject
  empty/dot/`..` chunk URIs and verify that symlink-resolved chunk paths stay strictly
  inside the manifest directory.
- **`.wpack` path-traversal & HTTP 206 Range-GET bounds:** `WPackReader` / `OpenWPackRange`
  enforce `MAX_PACK_EPISODES = 1_000_000`, `MAX_PACK_INDEX_BYTES = 512 MiB`, Entry 0
  CRC32C, and 64-byte-aligned non-overlapping episode extents. `unpack_wpack` and Go
  `WPackReader.Unpack` reject `/`, `\`, `..`, NUL, and symlink targets and verify extracted
  episode identities before atomic rename. Python `HttpRangeReader` restricts URLs to
  `http`/`https`, rejects `200 OK` full-file responses on range requests without reading
  the body, and validates `Content-Range` offsets and exact byte counts.
- **Safe NPZ loading (`py/wshard/dreamer.py`):** `load_dreamer` calls
  `np.load(..., allow_pickle=False)` so untrusted `.npz` files cannot trigger pickle
  deserialization code execution.

## Threat model

CRC32C is **not cryptographic authentication**, and `meta/identity` is a
**content fingerprint, not a signature**. What each one buys is distinct:

| Mechanism | Detects bit rot / truncation | Detects deliberate editing |
|---|---|---|
| CRC32C per block (`SHARD_FLAG_HAS_CHECKSUMS`) | yes | no — an editor recomputes CRC32C in the same pass |
| `meta/identity`, recipient knows expected 64-hex | yes | yes |
| `meta/identity`, recipient does not know expected 64-hex | yes | no — an editor reseals `meta/identity` |

`verify_identity` without an expected digest proves a file is internally consistent
across recompression (none / zstd / lz4), which CRC32C cannot do. It becomes an
authenticity check once the expected 64-hex digest arrives over a trusted or signed
out-of-band channel — a signed manifest, a git commit, `parent_identity` in a
verified overlay, or `prev_identity` in the next chunk of a run:

```python
verify_identity(path, expected=known_64_hex)   # raises if any block or metadata differs
```

```go
id, err := shard.VerifyIdentityAgainst(path, known64Hex)
```

```typescript
const reader = await WShardReader.open(path);
const id = await reader.verifyIdentity(known64Hex);
await reader.close();
```

```bash
wshard verify episode.wshard --identity --expected "$KNOWN_64_HEX"
```

Treat WShard files from untrusted sources as untrusted bytes:

- Always pass `expected=` / `--expected` (or verify a cryptographic signature over the
  64-hex `episode_identity`) when authenticity matters.
- Keep `verify_links=True` (the default) when merging derived overlays onto source episodes.
- See `py/tests/test_malformed.py`, `py/tests/test_h1_remediation.py`,
  `py/tests/test_v02_video.py`, `py/tests/test_v02_overlays.py`, and `py/tests/test_wpack.py`
  for the adversarial inputs tested in CI.

## Reporting issues

Please report security issues by opening a GitHub issue at
https://github.com/phenomenon0/wshard/issues. For sensitive disclosures,
contact the repository owner directly via the email on their GitHub profile.

We do not currently operate a security bug bounty program.
