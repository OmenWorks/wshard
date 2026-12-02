# WShard — Frequently Asked Questions

---

## Why another file format?

There are good formats for adjacent problems — HDF5 for scientific arrays, Parquet for columnar tables, MCAP for timestamped robot logs, LeRobot for hub-distributed datasets. None of them are focused specifically on **self-contained tensor episodes plus named prediction lanes**. WShard is a narrow answer to a narrow question: one file, one episode, independently-addressable named blocks, per-block compression. If your problem fits an existing format better, use that format.

See the "Why W-SHARD Exists (and What It Is Not)" section in [README.md](../README.md) for a quick decision guide.

---

## Should I migrate from HDF5 / NPZ / Parquet?

Probably not, unless you specifically need named tensor blocks per episode file, an episode identity that survives recompression, or cross-language access (Go + Python + TypeScript) with no code-generation step. If HDF5 is working for you today, the migration cost isn't worth it. If NPZ is fine, keep using it.

Where WShard tends to help: collecting data live from robots (streaming writer), running training pipelines across multiple languages, or storing model predictions alongside ground truth in the same file.

See [WHY_NOT_HDF5.md](WHY_NOT_HDF5.md) for the detailed comparison with HDF5.

---

## Is this production-ready?

No. WShard is **beta**. The on-disk format and core API are stable enough to use, and CI verifies cross-language conformance and adversarial reader hardening across Go, Python, `@wshard/core`, and `viewer/`, but we want broader external production mileage before declaring 1.0.

Known limitations:

- **No Arrow / Polars / DuckDB integration** yet.
- **No formal schema registry** — block-name conventions are advisory.
- **Remote cloud object-store stress tests** (multi-client S3/GCS) are not yet benchmarked beyond local HTTP 206 Range-GET (`HttpRangeReader`).
- **Few external users** so far.

---

## How big can a .wshard file get?

The format imposes the following hard limits, taken directly from `go/shard/shard_format.go`:

| Limit | Value | Field |
|-------|-------|-------|
| Max entry count | 10,000,000 blocks | `MaxEntryCount` |
| Max index section | 1 GB | `MaxIndexSize` |
| Max string table | 100 MB | `MaxStringTableSize` |

In practice you will never reach those limits in a single episode. A file is a single seek-addressable region, so random reads are fast. For hours-long continuous recordings, use the chunked-episode API (`ChunkedEpisodeWriter`) to split across multiple files with a manifest shard tracking continuity. For bundling thousands of finished `.wshard` episodes into one HTTP 206 / S3 Range-GET archive, use `.wpack` (`pack_wshards` / `WPackReader`).

---

## Does WShard support video natively?

**Yes (Robotics v0.2).** Camera streams can be stored directly inside a single `.wshard` episode as opaque short-GOP bitstreams (`signal/<cam>`, `ContentTypeVideo = 0x0008`, uncompressed H.264, AV1, or MJPEG) paired with a fixed-stride `16 + 32×N` byte binary frame index (`index/<cam>`, `WVID` v1). Both blocks are committed into `meta/identity`, and `read_video_frames()` seeks and decodes only the minimal enclosing GOP for requested frame indices (see [ROBOTICS_V02_SPEC.md §1](ROBOTICS_V02_SPEC.md)).

If your pipeline instead keeps an external MP4 sidecar alongside a `.wshard` file, **keep the sidecar under the seal**: put the video's sha256 in `provenance.source`, which is written to `meta/provenance` before `meta/identity` commits to it:

```python
import hashlib, pathlib
from wshard.types import Provenance

video = pathlib.Path("cam.mp4")
video.write_bytes(encoded_h264)   # whatever your encoder produced
ep.provenance = Provenance(
    run_id="run-42",
    source={"video_path": video.name,
            "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest()},
)
save_wshard(ep, "episode.wshard")
```

Note that `Episode.metadata` is **not** written to the file and does not affect the identity; use `Provenance.source` (or native `ContentTypeVideo` blocks) instead.

---

## Can I stream / append to a file mid-episode?

You can feed a file timestep by timestep. You cannot read back a partially
written one. `WShardStreamWriter` is a live-recording writer, not an append log:

1. `begin_episode()` opens `episode.wshard.partial` and reserves header + index space
2. `write_timestep()` validates the step and buffers it in memory
3. `end_episode()` writes every buffer, seals the file with `meta/identity`, writes
   the real header and index, `fsync`s, and atomically renames to `episode.wshard`
4. If the process crashes first, no `episode.wshard` exists and the orphan
   `.partial` is by name not a readable episode

So a crash loses the whole episode, cleanly, rather than leaving a corrupt file.
Nothing is durable before `end_episode()`. The constraint is the index: each
block is one `(offset, size)` extent, so a block can be written exactly once —
flushing twice would interleave the channels on disk while each extent grew over
its neighbours' bytes, and the result would pass CRC32C while holding another
channel's values. Both the Python and Go streaming writers flush only at the end,
and both reject a flush-interval argument rather than accepting one that does
nothing.

For collection runs that must survive a crash, write chunk files: each chunk is a
complete sealed episode, and `prev_identity` links chunk N to the exact bytes of
chunk N-1 (`ChunkedEpisodeWriter`, `validate_chunk_chain`).

From the preregistered Robotics v0.2 streaming benchmark ([`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md), receipt [`bench/receipts/v02_results.json`](../bench/receipts/v02_results.json) Suite B5, `T=10,000` steps with `tracemalloc` strictly OFF during timing):
`write_timestep()` takes **`3.51 µs` median** (`90% CI [3.50, 3.53] µs`) and **`6.26 µs` p99** (`90% CI [6.10, 6.57] µs`), with `end_episode()` flush+seal+`fsync` taking `0.785 ms` and `0.95 MiB` peak stream memory (measured in a separate `tracemalloc` pass). That gives **`160×` headroom** for 1 kHz robot control loops; in-memory buffering scales with episode length, bounded by `max_timesteps`.

---

## What about parallel reads?

Each block is independently addressable by file offset, so **multi-threaded reads of different blocks are safe** — threads can each seek and read different blocks simultaneously on a memory-mapped file. The Go reader supports this today; Python can use `np.frombuffer` on an mmap'd file.

**Multi-process append is not supported.** WShard uses a single-writer model. If you need concurrent writes, write separate `.wshard` files per process and merge them later.

---

## What if a file is corrupted?

Every block has a CRC32C (Castagnoli) checksum stored in its index entry, computed over the uncompressed data. The reader verifies it on every block read and raises an error on mismatch.

To validate a whole file without reading all block data into memory:

```bash
wshard verify path/to/episode.wshard
wshard verify path/to/episode.wshard --identity --expected "$KNOWN_64_HEX"
```

Without `--identity`, `wshard verify` checks CRC32C only. CRC32C detects
accidental corruption (bit rot, truncation, partial writes) and nothing else:
whoever rewrites a block can recompute its checksum in the same pass, so it does
not detect editing.

For that, use `meta/identity` (`--identity` on the CLI, `verify_identity(path)`
in Python, `VerifyIdentity(path)` in Go, or `await reader.verifyIdentity()` in
TypeScript). `meta/identity` holds a sha256 of every other block's uncompressed
bytes, and the episode identity is `sha256` of that canonical JSON block — 64 hex
characters, unchanged by recompression, different for any content change.

Which question you asked depends on whether you pass the expected value:

```python
verify_identity(path)                          # internally consistent? (bit rot, truncation)
verify_identity(path, expected=known_64_hex)   # and is it the file that identity names?
```
```go
VerifyIdentity(path)                       // same two calls in Go
VerifyIdentityAgainst(path, known64Hex)
```

A recipient who knows the expected identity out of band detects an edited file;
a recipient who does not still only knows the file is self-consistent. It is a
fingerprint, not a signature — for files from untrusted sources, sign the
identity.

---

## Cross-language byte-identical?

Yes, verified. Go and Python writers emit identical `episode_identity` digests, and Go, Python, and the read-only TypeScript `@wshard/core` reader verify the same binary files and assert byte-level correctness via golden-file tests:

- Reference files are in `golden/` (`simple_episode.wshard`, `dtype_zoo.wshard`, `per_block_compressed.wshard`, `omen_uncert.wshard`, `multimodal.wshard`, `latent_action.wshard`)
- Reference hash values are committed in `golden/golden_hashes.json`
- CI verifies these on every push

Every golden file's `meta/identity` is re-derived and verified by Go (`VerifyIdentity`), Python (`verify_identity`), and TypeScript (`WShardReader.verifyIdentity`) against `identity_<file>` in `golden/golden_hashes.json`.

Reference values:
```
CRC32C("hello")          = 0x9a71bb4c
xxHash64("signal/obs")   = 0x86f8c8413116a0ae
```

---

## Why xxHash64 for block names?

Speed. The index at the front of the file stores an 8-byte xxHash64 hash per block. Finding a named block requires reading the 64-byte header and scanning hash values in the index — for a 50-block file, that is roughly 64 + 50×8 = 464 bytes, with no string-table parse. xxHash64 is fast to compute on all three platforms and wide enough (64 bits) that collisions at realistic block counts (tens to hundreds per episode) are not a practical concern. It is not a cryptographic hash.

---

## Can I add my own block types / namespaces?

Yes. Block names are arbitrary UTF-8 strings with `/` as a hierarchy separator. The existing namespaces (`meta/`, `signal/`, `index/`, `action/`, `time/`, `event/`, `omen/`, `uncert/`, `residual/`) are conventions that readers use to route blocks to structured `Episode` fields. They are advisory, not enforced by the container.

You can use `my_team/sensor_x` or `experiment/ablation_1/ctrl` freely. Reader routing will treat unrecognized prefixes as raw blocks, accessible via the lower-level index API.

---

## What's the relationship to DeepData / Mosh / ColumnShard?

They all use the same underlying **Shard** binary container (magic `SHRD`, v2 header). The `role` byte in the header distinguishes them: WShard episodes and derived overlays use role `0x05`, and multi-episode `.wpack` dataset bundles use role `0x09`. Other roles in the Shard family are separate formats not published in this repository.

---

## Why not just Parquet?

Parquet has no native multi-dimensional array type. Tensor data must be either serialized to bytes (opaque blob per row) or exploded into flat scalar columns — both are awkward for training loops that want `np.frombuffer` directly into an aligned array.

For accessing selected channels out of a multimodal episode (`T=1000`, `joint_pos` + `ctrl`), WShard's flat `xxHash64` index seeks directly to `(data_offset, disk_size)` in **`0.139 ms`** vs **`0.580 ms`** (`4.16×` faster) for Parquet `columns=[...]` Arrow `.to_numpy()` projection (see [`bench/RESULTS_V02.md`](../bench/RESULTS_V02.md) Suite B5 and [WHY_NOT_LEROBOT.md](WHY_NOT_LEROBOT.md)).

---

## Why not just HDF5?

See [WHY_NOT_HDF5.md](WHY_NOT_HDF5.md) for the full comparison.

Short version: HDF5 is a better choice for scientific data with compound types, virtual datasets, or parallel MPI writes. WShard is a simpler answer for episode files where you need a tiny self-contained spec, a content identity that survives recompression, and cross-language readers without a libhdf5 dependency.

---

## Where do I report bugs?

Open a GitHub issue. For security issues, follow [SECURITY.md](../SECURITY.md). The most useful reports right now are real-world breakage — malformed files, wrong values on roundtrip, format conversion failures, or benchmarks that don't match what you see on your hardware.

---

## Things we're still figuring out

These are open questions, not scheduled features:

1. **Per-channel tensor compression API.** The container stores compression flags per block (and writers already leave `ContentTypeVideo`, `index/*`, and `<64 B` blocks raw automatically), but no high-level API yet selects e.g. `zstd` for `signal/depth` and `lz4` for `signal/joint_pos` in one `save_wshard` call.
2. **Arrow / Polars / DuckDB bridge.** An Arrow reader that exposes WShard channels as Arrow `FixedSizeList` arrays would enable zero-copy interop with the columnar analytics ecosystem.
3. **Optional schema profiles.** Block-name conventions are advisory. An optional embodiment schema declaration (expected channels, dtypes, and shapes) could enable producer validation without locking down the base container.
