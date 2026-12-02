# W-SHARD Robotics v0.2 Wire & API Specification

**Status:** Normative implementation specification for `robotics-v02` (branched from `354b0af`).  
**Audience:** Hour 2 implementation engineers (Python, Go, TypeScript/Viewer, CLI) and Hour 3 benchmark/QA engineers.  
**Normative base:** [FORMAT.md](FORMAT.md), `go/shard/shard_format.go`, `go/shard/wshard.go`, `go/shard/identity.go`, `go/shard/canonjson.go`, `py/wshard/wshard.py`, `py/wshard/types.py`.

---

## 0. Cross-Cutting Invariants & Strict v0.1 Backward Compatibility

Every feature in v0.2 builds strictly on top of the existing **Shard v2** container (`magic="SHRD"`, `version=0x02`). No existing v0.1 file format byte changes.

### 0.1 Container & Version Negotiation
1. **Binary container unchanged:** Episodes and derived overlays use `magic="SHRD"`, `version=0x02`, `role=0x05` (`ShardRoleWShard`). Packed bundles (`.wpack`) use `magic="SHRD"`, `version=0x02`, `role=0x09` (`ShardRoleWPack`).
2. **`meta/wshard.version` rule (CRITICAL for v0.1 identity parity):**
   - If an episode uses **only v0.1 features** (no video channels, no per-channel `time/<lane>/<ch>` blocks, no `event/<name>` blocks, no `meta/overlay`), writers **MUST** emit:
     ```json
     {"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.1"}
     ```
     This guarantees 100% bit-for-bit identity parity with all committed `golden/*.wshard` files and `golden/golden_hashes.json`.
   - If an episode uses **any v0.2 feature** (at least one video channel, per-channel timeline, `event/*` block, or `meta/overlay`), writers **MUST** emit:
     ```json
     {"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.2"}
     ```
   - v0.2 readers **MUST** accept both `"0.1"` and `"0.2"` and reject unrecognized major versions or malformed JSON.
3. **Canonical JSON rule (`glyph SPEC-CANON §1–§4`, with RFC 8785 §3.2.2.2 string escaping):**
   - Every `meta/*` and `event/*` JSON block is hashed into `meta/identity`, so every writer (Python, Go, TS) **MUST** emit canonical JSON per `glyph SPEC-CANON`:
     - Object keys sorted strictly by UTF-8 byte order (NOT UTF-16 code unit order; do NOT substitute an RFC 8785 JCS npm/Go library!).
     - Zero insignificant whitespace (`","` and `":"`).
     - String escaping per RFC 8785 §3.2.2.2 (`\"`, `\\`, `\b`, `\f`, `\n`, `\r`, `\t`, `\u00xx` for other C0 controls; raw UTF-8 for U+2028/U+2029 and `<`, `>`, `&`; reject invalid UTF-8).
     - Finite float64 formatting matches Go `strconv.FormatFloat(v, 'g', -1, 64)` and `glyph.canon_json` (whole-number floats like `30.0` render as `30`; `-0.0` -> `0`; reject NaN/Inf).
     - **Rounding rule for `dt_ns`:** `round(1e9 / tick_hz)` **MUST** use IEEE-754 **round-half-to-even** (`round()` in Python, `math.RoundToEven` in Go) so half-integer rates like `tick_hz = 1024.0` yield identical `dt_ns = 976562` and identical `episode_identity` across languages.
     - **Safe integer bound (`±(2^53 - 1)` = `±9007199254740991`):** Every integer serialized into canonical JSON **MUST** be validated against `|v| <= 9007199254740991`; writers **MUST** error rather than silently collapsing to float64. Full 64-bit nanosecond timestamps live in binary `int64` LE tensor blocks (`time/*`, `index/*`) or ASCII decimal strings (`epoch_ns_str`).
   - **Go `canonjson.go` requirement:** Extend `go/shard/canonjson.go` with a general `MarshalCanonJSON(v any) ([]byte, error)` handling `nil`, `bool`, `int`/`int64`/`uint64` (with safe-int check), finite `float64` (rejecting NaN/Inf), valid UTF-8 `string`, slices, and `map[string]any` so Go no longer relies on `encoding/json`'s HTML-escaping (`\u003c`) or U+2028 escaping on `meta/*` and `event/*` blocks.
4. **Closing the v0.1 Go/Python `meta/channels` gap:**
   - Go's `WShardChannel` gains `SamplingRateHz *float64`, `ContentType string`, `TimeBlock string`, `Length int`, `TimestampsNS []int64`, `Video *WShardVideoMeta`, and `VideoIndex *VideoIndex`.
   - All optional fields on `meta/channels` entries use `omitempty` (omitted when unset/nil/zero as specified below), preserving exact v0.1 canonical bytes when unused.
5. **Identity invariance:**
   - `meta/identity` remains `{"entries":{<name>:<sha256_hex>,...},"leaf":"sha256","v":1}` written **last** over the uncompressed bytes of **every** other block in the shard (`meta/*`, `signal/*`, `index/*`, `action/*`, `time/*`, `omen/*`, `uncert/*`, `residual/*`, `event/*`, `reward`, `done`, `truncation`).
   - Compression, alignment, and on-disk entry order never affect `episode_identity`.

---

## 1. Pillar 1: Opaque Keyframe-Indexed Video Blocks (`ContentTypeVideo = 0x0008`)

### 1.1 Block Naming & Container Flags
For any video observation channel with channel id `<cam>` (e.g., `cam_front`, `wrist_rgb`, or hierarchical `obs/cam_front/rgb`):

| Block Name | Shard v2 `ContentType` (`entry.Reserved[0:2]`) | Compression Policy | Contents |
|---|---|---|---|
| `signal/<cam>` | `ContentTypeVideo = 0x0008` | **MUST be `NONE`** (`EntryFlagCompressed == 0`, `disk_size == orig_size`) | Raw concatenated encoded video packets (short-GOP bitstream) |
| `index/<cam>` | `ContentTypeBlob = 0x000A` | **SHOULD be `NONE`** (readers MUST still handle ZSTD/LZ4 if set) | Fixed-stride `WVID` v1 little-endian binary frame index |

- **Header flag & Python index entry update:** Writers **MUST** set `ShardFlagHasContentTypes` (`0x0080`) in the 64-byte Shard header whenever any entry has non-zero `ContentType`, and encode `content_type` in `entry[44:46]` (`<H` LE, lower 16 bits of the 4-byte `reserved` field). Python's `_parse_index_entry` and `_encode_wshard` (which currently leave `entry[44:48]` unread/zeroed) **MUST** be updated to read and write `content_type` (remaining `0` on v0.1 files).
- **Why `signal/<cam>` MUST be uncompressed:**
  1. Video bitstreams (H.264/AV1/MJPEG) are already entropy-coded; zstd/lz4 wastes CPU for <1% reduction.
  2. Uncompressed storage enables direct `O(1)` byte-range seeks (`entry.data_offset + rec[kf].byte_offset`) for local `pread`/`mmap` AND remote `.wpack` / S3 HTTP Range-GET without reading or decompressing the entire video stream.
  3. Python `should_compress()` and Go `CreateWShard()` **MUST** skip compression for any video block (`ContentTypeVideo`) and for `index/*` blocks.

### 1.2 Supported Codecs & Bitstream Framing Rules (v1)
Decode order **MUST** equal presentation order in v1 (no B-frame reordering; `max_b_frames = 0`). Every keyframe packet **MUST** be independently decodable from cold decoder state:

| `codec` value | `content_type` | Bitstream Framing | Cold-Start Seek Requirement |
|---|---|---|---|
| `"h264"` | `"video/h264"` | Annex-B start-code framed (`00 00 00 01`) | `bf=0` (no B-frames); SPS + PPS NALUs **MUST** precede every IDR keyframe in-band (`repeat-headers=1`). |
| `"av1"` | `"video/av1"` | Raw AV1 OBU temporal units | No alt-ref reordering across GOPs; Sequence Header OBU **MUST** precede every keyframe TU. |
| `"mjpeg"` | `"video/mjpeg"` | Concatenated standalone JPEG frames (`FF D8 ... FF D9`) | Every frame is an independent keyframe (`VIDEO_FLAG_KEYFRAME=1`, `gop_size=1`). |

Recommended short-GOP default for robotics random access: `gop_size = 30` (1.0 s at 30 fps; bounds worst-case single-frame decode to <= 30 frames).

### 1.3 Exact Binary Layout of `index/<cam>` (`WVID` v1)
All multi-byte integers are **little-endian**. Total byte length is **strictly** `16 + 32 * frame_count`.

#### Header (16 bytes, offsets `0x00..0x0F`)
| Offset | Size | Type | Field | Value / Notes |
|---|---|---|---|---|
| `0x00` | 4 | `[4]u8` | `magic` | ASCII `"WVID"` (`0x57 0x56 0x49 0x44`) |
| `0x04` | 2 | `u16 LE` | `version` | `0x0001` |
| `0x06` | 2 | `u16 LE` | `entry_size` | `32` (`0x0020`; MUST equal 32 in v1) |
| `0x08` | 4 | `u32 LE` | `frame_count` | Number of frame records `N` |
| `0x0C` | 4 | `u32 LE` | `flags` | Reserved; MUST be `0x00000000` in v1 |

#### Frame Record (32 bytes each; record `i` at byte offset `16 + i * 32`)
| Offset | Size | Type | Field | Value / Notes |
|---|---|---|---|---|
| `0x00` | 4 | `u32 LE` | `frame_idx` | Zero-based frame index; MUST equal `i` |
| `0x04` | 4 | `u32 LE` | `flags` | Bit `0` (`0x00000001`): `VIDEO_FLAG_KEYFRAME`. Bits `1..31`: reserved, MUST be `0`. |
| `0x08` | 8 | `i64 LE` | `pts_ns` | Presentation timestamp in nanoseconds (monotonic non-decreasing) |
| `0x10` | 8 | `u64 LE` | `byte_offset` | Byte offset of packet start within uncompressed `signal/<cam>` |
| `0x18` | 4 | `u32 LE` | `byte_len` | Byte length of packet within `signal/<cam>` |
| `0x1C` | 4 | `u32 LE` | `reserved` | MUST be `0x00000000` in v1 |

Python `struct` format strings:
- Header: `"<4sHHII"` (16 bytes)
- Record: `"<IIqQII"` (32 bytes)

### 1.4 Security Limits & Validation Invariants (Fail-Closed on Encode & Decode)
Every encoder and decoder (Python, Go, TS) **MUST** enforce:
- `MAX_VIDEO_FRAMES = 1_000_000` (max index size = 32 MB + 16 B; covers >9 hours at 30 fps).
- `MAX_VIDEO_PACKET_BYTES = 64 * 1024 * 1024` (64 MiB per single encoded frame packet).
- `MAX_VIDEO_PACKET_GAP_BYTES = 64` (at most 64 bytes alignment padding between consecutive packets — prevents 500 MB GOP gap-amplification attacks!).
- `MAX_VIDEO_GOP_BYTES = 256 * 1024 * 1024` (256 MiB max contiguous byte span returned by `enclosing_gop` / `MinimalGOPRanges`).
- `len(index_bytes) == 16 + 32 * frame_count` (reject truncated or trailing-byte buffers).
- `magic == b"WVID"`, `version == 1`, `entry_size == 32`, `header.flags == 0`.
- If `frame_count > 0`: record `0` **MUST** have `flags & VIDEO_FLAG_KEYFRAME != 0` (stream must begin with a keyframe).
- For every `i in 0..frame_count-1`:
  - `rec[i].frame_idx == i`
  - `rec[i].flags & ~0x1 == 0` and `rec[i].reserved == 0`
  - `rec[i].byte_len <= MAX_VIDEO_PACKET_BYTES`
  - If `i == 0`: `rec[0].byte_offset <= MAX_VIDEO_PACKET_GAP_BYTES` (at most 64B leading alignment pad).
  - If `i > 0`: `rec[i].pts_ns >= rec[i - 1].pts_ns` (monotonic non-decreasing)
  - If `i > 0`: `prev_end = rec[i - 1].byte_offset + rec[i - 1].byte_len`; require `prev_end <= rec[i].byte_offset <= prev_end + MAX_VIDEO_PACKET_GAP_BYTES` (monotonic, non-overlapping, overflow-checked, no gap-amplification).
  - For every enclosing GOP span `[rec[kf].byte_offset, rec[end].byte_offset + rec[end].byte_len)`: span length **MUST** be `<= MAX_VIDEO_GOP_BYTES`.
  - When `bitstream_len` (`signal/<cam>` `orig_size`) is known: `rec[i].byte_offset <= bitstream_len` and `rec[i].byte_len <= bitstream_len - rec[i].byte_offset`.

### 1.5 Exact `meta/channels` Schema for Video Channels
A video channel entry inside `meta/channels.channels[]` **MUST** carry:
```json
{
  "content_type": "video/h264",
  "dtype": "u8",
  "id": "cam_front",
  "index_block": "index/cam_front",
  "length": 300,
  "modality": "video",
  "shape": [480, 640, 3],
  "signal_block": "signal/cam_front",
  "video": {
    "codec": "h264",
    "codec_config_b64": "AAAAAWdNAB...",
    "fps": 30,
    "gop_size": 30,
    "height": 480,
    "pix_fmt": "yuv420p",
    "width": 640
  }
}
```
Field rules:
- `dtype`: `"u8"` (decoded RGB frame element type).
- `shape`: `[height, width, 3]` (decoded HWC frame shape).
- `modality`: `"video"`.
- `content_type`: `"video/h264"`, `"video/av1"`, or `"video/mjpeg"`.
- `index_block`: `"index/<cam>"`.
- `length`: integer `frame_count` (`T_cam`).
- `video`: canonical sub-object with required keys `codec`, `fps`, `gop_size`, `height`, `pix_fmt`, `width`, and optional `codec_config_b64` (standard base64 RFC 4648 of extradata/SPS+PPS/AV1 codec config for browser WebCodecs `VideoDecoderConfig.description`; **omitted** when empty/None).
- `time_block`: optional `"time/signal/<cam>"` when the camera runs on a per-channel asynchronous timeline (see §2). If `time/signal/<cam>` is present, its `int64` entries **MUST** equal `[rec.pts_ns for rec in index.entries]`.

### 1.6 `meta/identity` Coverage
Both `signal/<cam>` and `index/<cam>` are standard Shard v2 blocks and **MUST** both appear in `meta/identity.entries`:
- `"index/<cam>": "<sha256 hex of uncompressed WVID bytes>"`
- `"signal/<cam>": "<sha256 hex of raw bitstream bytes>"`

### 1.7 Enclosing-GOP Random-Access Algorithm (Normative for Python, Go, TS)
Given sorted or arbitrary requested frame indices `Q`:
1. Validate every `q in Q` satisfies `0 <= q < frame_count`.
2. For each unique `q`, scan backward from `q` to find the nearest keyframe `kf(q) = max { k <= q : rec[k].flags & 1 != 0 }` (guaranteed to exist since `rec[0]` is a keyframe; `O(gop_size)` or `O(log K)` binary search on precomputed keyframe table).
3. Group all unique targets by `kf`: for each distinct keyframe `kf`, let `end_idx = max { q : kf(q) == kf }`.
4. The minimal enclosing GOP byte span in `signal/<cam>` is:
   - `start_byte = rec[kf].byte_offset`
   - `end_byte = rec[end_idx].byte_offset + rec[end_idx].byte_len`
   - `span_len = end_byte - start_byte`
5. Feed packets `kf .. end_idx` (sliced directly from `[start_byte, end_byte)` using relative offsets `rec[j].byte_offset - start_byte`) into a fresh decoder, retain decoded frames for `j in targets(kf)`, and assemble the output array in the caller's original `Q` order (preserving duplicates and order).

### 1.8 Python API (`wshard.video` & `wshard.types`)
```python
VIDEO_INDEX_MAGIC = b"WVID"
VIDEO_INDEX_VERSION = 1
VIDEO_INDEX_HEADER_SIZE = 16
VIDEO_INDEX_RECORD_SIZE = 32
VIDEO_FLAG_KEYFRAME = 0x00000001
MAX_VIDEO_FRAMES = 1_000_000
MAX_VIDEO_PACKET_BYTES = 64 * 1024 * 1024

@dataclass(frozen=True)
class VideoMeta:
    codec: str                           # "h264" | "av1" | "mjpeg"
    pix_fmt: str                         # "yuv420p" | "yuvj420p" | "rgb24"
    width: int
    height: int
    gop_size: int
    fps: float
    codec_config_b64: Optional[str] = None

@dataclass(frozen=True)
class VideoFrameEntry:
    frame_idx: int
    flags: int
    pts_ns: int
    byte_offset: int
    byte_len: int

@dataclass
class VideoIndex:
    entries: List[VideoFrameEntry]
    version: int = VIDEO_INDEX_VERSION
    flags: int = 0

    def to_bytes(self) -> bytes: ...
    @classmethod
    def from_bytes(cls, data: bytes, bitstream_len: Optional[int] = None) -> "VideoIndex": ...
    def enclosing_gop(self, frame_idx: int) -> Tuple[int, int, int]:
        """Return (keyframe_idx, byte_offset, byte_len_up_to_frame)."""
    def minimal_gop_runs(self, indices: Sequence[int]) -> List[Tuple[int, int, List[int]]]:
        """Return list of (kf_idx, end_idx, sorted_target_indices_in_gop)."""
```
`Channel` additions in `py/wshard/types.py`:
- `video: Optional[VideoMeta] = None`
- `video_index: Optional[VideoIndex] = None`
- `timestamps_ns: Optional[np.ndarray] = None` (see §2)
- `Channel.is_video` property (`self.video is not None`).
- `Channel.length` returns `len(self.video_index.entries)` when `self.video_index is not None`, else `self.data.shape[0]` for tensor channels.
- For a video `Channel`, `ch.data` holds a 1-D `np.uint8` view/array of the raw encoded bitstream bytes (never eagerly decoded during `load_wshard`).

Functions in `py/wshard/video.py` (PyAV `av` optional dependency for H.264/AV1; Pillow or PyAV for MJPEG):
```python
def encode_video_channel(
    name: str,
    frames: np.ndarray,                   # uint8[T, H, W, 3] RGB HWC
    *,
    codec: str = "h264",                  # "h264" | "av1" | "mjpeg"
    fps: float = 30.0,
    gop_size: int = 30,
    crf: int = 23,
    pix_fmt: str = "yuv420p",
    timestamps_ns: Optional[np.ndarray] = None,
    codec_options: Optional[Dict[str, str]] = None,
) -> Channel: ...

def decode_video_frames(
    channel: Channel,
    indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Decode requested frame indices (or all frames if None) -> uint8[K, H, W, 3] RGB."""

def read_video_frames(
    path_or_reader: Union[str, Path, "RangeReader"],
    cam: str,
    indices: Sequence[int],
    *,
    verify_full_block: bool = False,
) -> np.ndarray:
    """Seek-only GOP reader: reads header+index, meta/channels, index/<cam>, and ONLY the
    minimal enclosing GOP byte ranges from signal/<cam>. Returns uint8[len(indices), H, W, 3].
    CRC32C is verified on meta/channels and index/<cam>; signal/<cam> full-block CRC32C is
    checked only when verify_full_block=True."""
```

### 1.9 Go API (`go/shard/wshard_video.go`, Zero-CGO)
```go
const (
    VideoIndexVersion      uint16 = 1
    VideoIndexHeaderSize          = 16
    VideoIndexRecordSize          = 32
    VideoFlagKeyframe      uint32 = 1 << 0
    MaxVideoFrames         uint32 = 1_000_000
    MaxVideoPacketBytes    uint32 = 64 * 1024 * 1024
)

var VideoIndexMagic = [4]byte{'W', 'V', 'I', 'D'}

type WShardVideoMeta struct {
    Codec          string  `json:"codec"`
    PixFmt         string  `json:"pix_fmt"`
    Width          int     `json:"width"`
    Height         int     `json:"height"`
    GopSize        int     `json:"gop_size"`
    FPS            float64 `json:"fps"`
    CodecConfigB64 string  `json:"codec_config_b64,omitempty"`
}

type VideoFrameEntry struct {
    FrameIdx   uint32
    Flags      uint32
    PTSNS      int64
    ByteOffset uint64
    ByteLen    uint32
}

type VideoIndex struct {
    Version uint16
    Flags   uint32
    Entries []VideoFrameEntry
}

type GOPSlice struct {
    KeyframeIdx uint32
    EndFrameIdx uint32
    ByteOffset  uint64
    ByteLen     uint64
    Targets     []uint32
}

func EncodeVideoIndex(idx *VideoIndex) ([]byte, error)
func DecodeVideoIndex(data []byte, bitstreamLen uint64) (*VideoIndex, error)
func (idx *VideoIndex) EnclosingGOP(frameIdx uint32) (GOPSlice, error)
func (idx *VideoIndex) MinimalGOPRanges(indices []uint32) ([]GOPSlice, error)
func (r *ShardReader) ReadVideoPacketRange(cam string, relOffset, length uint64) ([]byte, error)
```

### 1.10 TypeScript / Browser Viewer Rules (`viewer/src/viewer.ts`, `js/src/`)
- `parseEntries()` reads `contentType = v.getUint32(b + 44, true) & 0xFFFF` and recognizes `CONTENT_TYPE_VIDEO = 0x0008`.
- `parseVideoIndex(buf: ArrayBuffer | Uint8Array, bitstreamLen?: bigint)` validates `WVID`, `version === 1`, `entry_size === 32`, `frame_count <= 1_000_000`, monotonic offsets, and returns `{ frameCount, keyframeCount, entries }`.
- Viewer displays codec, resolution (`W×H`), FPS, GOP size, keyframe count, and compression ratio in the block inventory and video inspector panel.
- When WebCodecs `VideoDecoder` is available in browser, `VideoDecoderConfig` is constructed from `video.codec` + `atob(video.codec_config_b64)` as `description`, feeding `EncodedVideoChunk`s from `kf..target` to render any scrubbed frame onto `<canvas>`.

---

## 2. Pillar 2: Multi-Rate Asynchronous Timelines & Event Segments

### 2.1 Episode-Level vs Per-Channel Timelines
1. **v0.1 uniform episodes (100% preserved):**
   - `meta/episode.length_T = T > 0`.
   - `time/ticks` (`i32[T]`, values `0..T-1`).
   - Optional `time/timestamps_ns` (`i64[T]`, nanoseconds).
   - Every channel has `ch.timestamps_ns == None` and `ch.length == ep.length`.
2. **v0.2 per-channel asynchronous timelines:**
   - Block naming convention: `time/<lane>/<ch>` (e.g., `time/signal/imu`, `time/signal/cam_front`, `time/action/ctrl`, `time/omen/latent/dyn_v1`), or `time/reward` / `time/done` for standalone lanes.
   - Payload format: contiguous little-endian `int64` array (`DType.INT64`, `shape=[]`, `T_ch` elements, exact size `8 * T_ch` bytes).
   - `meta/channels` optional fields on the channel entry (omitted when unset to preserve v0.1 identity):
     - `"time_block"`: string (e.g. `"time/signal/imu"`), present iff `ch.timestamps_ns is not None`.
     - `"sampling_rate_hz"`: finite positive float64, present iff set.
     - `"length"`: integer `T_ch`, present iff `ch.timestamps_ns is not None` OR `ch.is_video` OR `T_ch != ep.length`.
   - `meta/episode.timebase` optional field:
     - `"epoch_ns_str"`: optional base-10 ASCII string representing absolute Unix epoch origin in nanoseconds (e.g. `"1735689600000000000"`). Omitted when empty/unset. Avoids canonical JSON float64 collapse past `2^53 - 1`.

### 2.2 Validation Rules (Relaxed ONLY When Per-Channel Timestamps Present)
Both Python `Episode.validate()` and Go `CreateWShard()` **MUST** enforce:
1. If `ep.overlay is None` (standard episode):
   - If NO channel has `timestamps_ns`: `ep.length > 0` is **REQUIRED** (strict v0.1).
   - If at least one channel has `timestamps_ns`: `ep.length >= 0` is allowed. When `ep.length > 0`, `time/ticks` (`i32[ep.length]`) is emitted; when `ep.length == 0` (pure multi-rate episode with no master grid), `time/ticks` is omitted.
2. If `ep.timestamps_ns is not None`:
   - Must be 1-D `int64`, length `== ep.length`, strictly non-decreasing (`ts[i] >= ts[i-1]`).
3. For every channel `ch` across `observations`, `actions`, `omens`, `uncerts` (and `rewards`/`terminations`):
   - **If `ch.timestamps_ns is None`:** `ch.length == ep.length` is **STRICTLY REQUIRED** (v0.1 invariant).
   - **If `ch.timestamps_ns is not None`:** `ch.length == ep.length` is relaxed, and `ch.timestamps_ns` **MUST** satisfy:
     - 1-D `int64` array (`dtype == np.int64` / `[]int64`).
     - `len(ch.timestamps_ns) == ch.length`.
     - Strictly non-decreasing: `ts[i] >= ts[i - 1]` for all `1 <= i < len(ts)`.
     - If `ch.is_video`: `ch.timestamps_ns[i] == ch.video_index.entries[i].pts_ns` for all `i`.

### 2.3 Event / Subtask Segments (`event/<name>`)
- **Block name:** `event/<name>` (e.g., `event/language`, `event/subtasks`, `event/contact`, `event/grasp`, `event/failures`). `<name>` must be non-empty, no leading/trailing `/`, no `..` path traversal segments.
- **Shard v2 ContentType:** `ContentTypeJSON = 0x0002`.
- **Canonical JSON schema (`wshard.event.v1`):**
  ```json
  {"schema":"wshard.event.v1","segments":[{"end_ns":2500000000,"label":"reach","meta":{"arm":"right","confidence":0.95},"start_ns":0},{"end_ns":6000000000,"label":"grasp","meta":{},"start_ns":2500000000}]}
  ```
- **Normative serialization & validation rules:**
  - `"schema"` MUST equal `"wshard.event.v1"`.
  - `"segments"` MUST be a JSON array; each element MUST contain all four keys (`end_ns`, `label`, `meta`, `start_ns`) — `"meta"` is `{}` when empty, never omitted.
  - `start_ns` and `end_ns` are integers with `|v| <= 2^53 - 1` and `start_ns <= end_ns`.
  - **Coordinate-frame rule (CRITICAL for MCAP & `active_events()`):** Event timestamps `start_ns`/`end_ns` are ALWAYS in **episode-relative nanoseconds** relative to `meta/episode.timebase.epoch_ns_str` (if present; default origin `0`). Consequently:
    - `mcap_to_wshard`: even when `relative_timestamps=False` (so binary `time/*` stores raw absolute Unix `int64` ns), `mcap_to_wshard` **STILL** records `epoch_ns_str = str(t0_ns)` in `meta/episode.timebase` and subtracts `t0_ns` from `event/*` `start_ns`/`end_ns` so `event/*` never exceeds `2^53 - 1`.
    - `ep.active_events(track_name, timestamps_ns=None)`: when `epoch_ns_str` is set and query timestamps are absolute (`>= epoch_ns` when `min(ts) >= epoch_ns // 2`), automatically subtracts `int(epoch_ns_str)` before comparing against segment `[start_ns, end_ns)`!
  - `label` is a UTF-8 string.
  - Writers **MUST** sort `segments` by `(start_ns, end_ns, label)` before serializing so insertion order cannot alter `meta/identity`.
  - Interval semantics: half-open `[start_ns, end_ns)`, except point events where `start_ns == end_ns` which match `t == start_ns`.
  - All `event/*` blocks are included in `meta/identity.entries`.

Python & Go types:
```python
@dataclass
class EventSegment:
    start_ns: int
    end_ns: int
    label: str
    meta: Dict[str, Any] = field(default_factory=dict)

@dataclass
class EventTrack:
    name: str
    segments: List[EventSegment] = field(default_factory=list)
```
```go
type WShardEventSegment struct {
    StartNS int64          `json:"start_ns"`
    EndNS   int64          `json:"end_ns"`
    Label   string         `json:"label"`
    Meta    map[string]any `json:"meta"`
}

type WShardEventTrack struct {
    Name     string
    Segments []WShardEventSegment
}
```
Stored on `Episode.events: Dict[str, EventTrack]` (Python) and `WShardEpisode.Events map[string]*WShardEventTrack` (Go).

### 2.4 Load-Time Alignment API (`ep.align(...)`)
```python
def align(
    self,
    to: Union[str, np.ndarray, Sequence[int]],
    policy: Union[Literal["causal_nearest", "nearest", "linear", "hold"], Dict[str, str]] = "causal_nearest",
    max_gap_ns: Optional[int] = None,
    channels: Optional[Sequence[str]] = None,
    fill_value: Optional[Union[float, int, bool]] = None,
    return_masks: bool = False,
) -> Union["Episode", Tuple["Episode", Dict[str, np.ndarray]]]:
```
#### Target Grid (`to`) Resolution
- `np.ndarray` / `Sequence[int]`: converted to 1-D `np.int64`; validated monotonic non-decreasing (`M = len(target_ts) > 0`).
- `"signal/<ch>"` / `"action/<ch>"` / bare `"<ch>"`: uses that channel's resolved timeline (`ch.timestamps_ns`, or video `pts_ns`, or episode timeline).
- `"episode"`: uses `ep.timestamps_ns` if present, else `np.round(np.arange(ep.length) * (1e9 / ep.timebase.tick_hz)).astype(np.int64)`.
- `"<rate>hz"` (case-insensitive, e.g. `"50hz"`, `"30.0hz"`): validate `0 < rate <= 1e9`; step `dt = max(1, round(1e9 / rate))` (round-half-to-even); uniform grid over non-empty selected channels from `t_start = min_ts_across_selected_channels`, `t_end = max_ts_across_selected_channels`, using overflow-safe `n_steps = (t_end - t_start) // dt + 1`, `t_start + np.arange(n_steps, dtype=np.int64) * dt`.

#### Source Timeline Resolution for Each Channel
1. `ch.timestamps_ns` if present;
2. else `[e.pts_ns for e in ch.video_index.entries]` if `ch.is_video`;
3. else `ep.timestamps_ns` if present;
4. else `np.round(np.arange(ep.length) * (1e9 / ep.timebase.tick_hz)).astype(np.int64)`.

#### Normative Policy Semantics (Exact Edge Behavior & Zero Future Leakage)
Let source timestamps be `S[0..N-1]` (non-decreasing) and target timestamp be `t`. If `N == 0` (empty channel, e.g., 0-frame video), EVERY target point is **INVALID** (`mask = False`, filled per invalid-sample rule).

| Policy | Index / Value Selection | Before First Sample (`t < S[0]`) | After Last Sample (`t > S[N-1]`) | Duplicate `S[j] == S[j+1]` / Ties | `max_gap_ns` Exceeded |
|---|---|---|---|---|---|
| `"causal_nearest"` *(default)* | `i = searchsorted(S, t, "right") - 1` (largest `i` with `S[i] <= t`). **NEVER reads `S[k] > t`.** | **INVALID** (`mask=False`). Never looks ahead to `S[0]`! | Valid (`i = N-1`) iff `max_gap_ns is None` or `t - S[N-1] <= max_gap_ns`; else **INVALID**. | Picks latest index `i` with `S[i] <= t`. | If `t - S[i] > max_gap_ns`: **INVALID**. |
| `"hold"` | Identical causal index selection to `"causal_nearest"` (`S[i] <= t`, zero-order hold). **NEVER reads `S[k] > t`.** | **INVALID** (`mask=False`). | Valid (`i = N-1`) iff within `max_gap_ns`; else **INVALID**. | Picks latest index `i` with `S[i] <= t`. | If `t - S[i] > max_gap_ns`: **INVALID**. |
| `"nearest"` | Compute `L = searchsorted(S, t, "right") - 1` and `R = L + 1` (guard `L < 0` and `R >= N` before indexing!). Pick closer of `dL = t - S[L]` vs `dR = S[R] - t`. | Picks `R = 0` iff `max_gap_ns is None` or `S[0] - t <= max_gap_ns`; else **INVALID**. | Picks `L = N-1` iff `max_gap_ns is None` or `t - S[N-1] <= max_gap_ns`; else **INVALID**. | **Tie (`dL == dR`) MUST pick `L` (causal tie-break).** | If `min(dL, dR) > max_gap_ns`: **INVALID**. |
| `"linear"` | Floating-point tensor channels only (`f16`, `bf16`, `f32`, `f64`). Raises `ValueError` on integer/bool/video channels (pass a per-channel `policy` dict for mixed-dtype episodes!). For `bf16`, MUST decode to `float32` before interpolating and convert back (NEVER interpolate raw `uint16` bit patterns!). Compute `L = searchsorted(S, t, "right") - 1`. **Short-circuit FIRST:** if `0 <= L < N` and `S[L] == t`, return exact `X[L]` (valid regardless of `R` or `max_gap_ns`!). Otherwise require `0 <= L` and `R = L + 1 < N` and (`max_gap_ns is None` or `S[R] - S[L] <= max_gap_ns`); compute `alpha = float64(t - S[L]) / float64(S[R] - S[L])`, `(1-alpha)*X[L] + alpha*X[R]`. | **INVALID** (no extrapolation). | **INVALID** (no extrapolation; exact `t == S[N-1]` handled by `S[L] == t` short-circuit -> `X[N-1]`). | Short-circuit `S[L] == t` picks latest `L` with `S[L] == t`. | Checked only on strict interior `S[L] < t < S[R]`: if `S[R] - S[L] > max_gap_ns`, **INVALID**. |

#### Invalid Sample Fill & Mask Representation
- Every aligned channel produces a boolean `valid_mask` of shape `[M]` (`True` = valid, `False` = invalid/missing).
- Fill value for `valid_mask == False` positions:
  - If `fill_value is not None`: cast `fill_value` to channel dtype.
  - If `fill_value is None`: `np.nan` for floating-point dtypes (`f16`, `bf16`, `f32`, `f64`); `0` for integer dtypes; `False` for `bool`.
- When `policy` is a `dict[str, str]`, lookup order is `policy.get(full_block_name) or policy.get(ch_name) or policy.get("default", "causal_nearest")`.
- For video channels under `"causal_nearest"` / `"hold"` / `"nearest"`, `align()` does NOT force decoding all frames; it aligns the channel's frame-index mapping (`aligned_ch.video_index` or `aligned_ch.aligned_frame_indices: np.ndarray[int64, (M,)]`, `-1` where invalid) so downstream code can decode only needed frames via `decode_video_frames`.
- Returned `Episode` has `length = M`, `timestamps_ns = target_ts`, `timebase = TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS)`, and all aligned channels have `timestamps_ns = None` (now uniform on `ep.timestamps_ns`) plus in-memory `ch.valid_mask`. When `return_masks=True`, returns `(aligned_ep, masks_dict)` keyed by full block name (e.g. `"signal/imu"`).
- Event tracks (`ep.events`) are preserved verbatim on the aligned episode; helper `ep.active_events(track_name, timestamps_ns=None) -> List[List[EventSegment]]` queries active segments at each timestamp.

---

## 3. Pillar 3: First-Class Derived Overlay Shards & Lane-Level Selective Read

### 3.1 Derived Overlay Shard Contract
An overlay shard is a standard `.wshard` file (`magic="SHRD"`, `version=0x02`, `role=0x05`, `meta/wshard.version="0.2"`) that stores **only** newly derived lanes/blocks without duplicating source observations or video.

#### Required `meta/overlay` Block (`ContentTypeJSON = 0x0002`)
Written **before** `meta/identity` so the overlay's cryptographic identity commits to its parent link:
```json
{"allow_override":false,"overlay_kind":"world_model","parent_episode_id":"lerobot_pusht_ep000000","parent_identity":"5fb30e66...64hex...","schema":"wshard.overlay.v1"}
```
Validation rules (enforced on write and read):
- `"schema"` MUST equal `"wshard.overlay.v1"`.
- `"parent_identity"` MUST be exactly 64 lowercase hex characters (`^[0-9a-f]{64}$`).
- `"parent_episode_id"` MUST be a non-empty UTF-8 string.
- `"overlay_kind"` MUST be a non-empty UTF-8 string (e.g. `"world_model"`, `"annotations"`, `"residuals"`, `"embeddings"`, `"qa"`).
- `"allow_override"` is a boolean (informational/advisory only; reader-side `allow_override=False` default always takes precedence for security!).

#### Overlay Block Contents
- **Present:** `meta/wshard`, `meta/episode`, `meta/channels`, `meta/overlay`, optional `meta/provenance`, `meta/identity` (last), plus ONLY derived payload blocks (`omen/*`, `uncert/*`, `residual/*`, `event/*`, optional derived `signal/*`, optional `time/*`).
- **Absent by design:** NO duplicated raw observations/video; `reward`, `done`, and `time/ticks` are **OPTIONAL** (omitted when `None`/empty).
- **Go compatibility fix (REQUIRED):** `OpenWShard` and `OpenWShardWithOptions` in `go/shard/wshard.go` **MUST** treat missing `"reward"` and `"done"` entries as `nil` slices instead of returning `ErrEntryNotFound`. `CreateWShard` **MUST** omit `"reward"`/`"done"`/`"time/ticks"` when `ep.Overlay != nil` and those fields are nil/empty.

### 3.2 Lane-Level Selective Read (`lanes=`)
Canonical lane names (closed set of 9):

| Lane | Matching Shard v2 Blocks |
|---|---|
| `"signal"` | `signal/*` and `index/*` |
| `"action"` | `action/*` |
| `"reward"` | `reward` |
| `"done"` | `done` and `truncation` |
| `"omen"` | `omen/*` |
| `"uncert"` | `uncert/*` |
| `"residual"` | `residual/*` |
| `"event"` | `event/*` |
| `"time"` | `time/*` |

**Normative filtering rules:**
1. Always-loaded structural blocks: `meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`.
2. Any unknown string in `lanes` **MUST** fail closed immediately (`ValueError` in Python, error in Go).
3. **Intersection semantics** when both `lanes` and `channels` are provided: a payload block is read iff it matches BOTH filters.
   - Channel ID extraction for `channels=` filter:
     - For `signal/<rem>`, `action/<rem>`, `index/<rem>`: match if `<rem> in allowed` OR `<rem>.split("/", 1)[0] in allowed`.
     - For `residual/<rem>`: if `<rem>` ends with `"/sign2nddiff"`, let `ch_id = <rem>[:-12]`; match if `ch_id in allowed` OR `<rem>.split("/", 1)[0] in allowed`.
     - For `omen/<id>/<model>`, `uncert/<id>/<model>/<type>`: match if `<id> in allowed` (or full channel id prefix before model/type).
     - For `time/<lane>/<rem>`: match if `"time"` passes lane filter AND (`channels is None` or `<rem>` matches channel filter).
     - For `event/<name>`: match if `"event"` passes lane filter AND (`channels is None` or `<name> in allowed`).
     - For `reward` / `done` / `truncation`: controlled solely by `lanes` (always kept when `lanes is None` or `"reward"`/`"done"` in `lanes`).
4. **Zero-wasted-IO requirement:** Both Python (`_decode_wshard_streaming`) and Go (`OpenWShardWithOptions`) **MUST** evaluate the lane + channel filter against the index & string table **BEFORE** seeking to `data_offset`, reading payload bytes, or decompressing! When `lanes` OR `channels` is passed with a file path, Python **MUST** take the streaming seek path (`_decode_wshard_streaming`), never slurping the entire file.

### 3.3 Overlay Loading, Fail-Closed Link Verification, and Deterministic Merge
#### Python API
```python
@dataclass(frozen=True)
class OverlayMeta:
    parent_identity: str           # 64-hex SHA-256 of source episode
    parent_episode_id: str
    overlay_kind: str
    allow_override: bool = False

class OverlayLinkError(ValueError): ...
class OverlayConflictError(ValueError): ...

def save_overlay(
    overlay_ep: Episode,
    path_or_file: Union[str, Path, BinaryIO],
    *,
    parent_identity: Optional[str] = None,
    parent_path: Optional[Union[str, Path]] = None,
    overlay_kind: Optional[str] = None,
    compression: CompressionType = CompressionType.ZSTD,
    compression_level: CompressionLevel = CompressionLevel.DEFAULT,
) -> str:
    """Save an overlay shard and return its sealed 64-hex identity.
    If parent_path is provided and parent_identity is None, computes verify_identity(parent_path)."""

def load_wshard(
    path_or_file: Union[str, Path, BinaryIO],
    channels: Optional[List[str]] = None,
    lanes: Optional[List[str]] = None,
    overlays: Optional[Sequence[Union[str, Path]]] = None,
    verify_links: bool = True,
    allow_override: bool = False,
) -> Episode: ...
```

#### Go API
```go
type WShardOverlayMeta struct {
    Schema          string `json:"schema"`            // "wshard.overlay.v1"
    ParentIdentity  string `json:"parent_identity"`   // 64 lowercase hex
    ParentEpisodeID string `json:"parent_episode_id"`
    OverlayKind     string `json:"overlay_kind"`
    AllowOverride   bool   `json:"allow_override"`
}

type OpenWShardOptions struct {
    Channels      []string // nil = all
    Lanes         []string // nil = all (validated against canonical 9 lanes)
    Overlays      []string // overlay .wshard paths merged in order
    VerifyLinks   *bool    // nil defaults to true (fail-closed)
    AllowOverride bool     // default false (fail-closed on collision)
}

func OpenWShardWithOptions(path string, opts OpenWShardOptions) (*WShardEpisode, error)
func CreateOverlayWShard(path string, ep *WShardEpisode) error
```

#### Normative Verification & Merge Sequence
When `overlays` is non-empty:
1. **If `verify_links=True` (DEFAULT — fail-closed):**
   - Call `verify_identity(src_path)` on disk (re-hashes EVERY block in source and verifies `meta/identity`; NEVER trusts unverified `episode_identity()`). Fail with `OverlayLinkError` if missing/corrupt/tampered.
   - For each `ov_path` in `overlays`:
     - Call `verify_identity(ov_path)` on disk. Fail with `OverlayLinkError` on tamper/bit-rot/missing identity.
     - Read & validate `meta/overlay` from `ov_path`. Fail with `OverlayLinkError` if missing or invalid schema.
     - Assert `ov_meta.parent_identity == src_identity`. Fail with `OverlayLinkError` naming both expected and actual 64-hex hashes on mismatch!
2. **If `verify_links=False`:**
   - Skips full-file SHA-256 re-hashing (for pre-verified hot training loops), but **STILL** requires valid `meta/overlay` on every overlay file.
3. **Selective load & deterministic merge (in `overlays` order):**
   - When `path_or_file` is a seekable `BinaryIO` and `verify_links=True`, seek back to start (`seek(0)`) after `verify_identity` before loading; reject non-seekable streams with `OverlayLinkError` when `verify_links=True`.
   - Load base episode with `(channels=channels, lanes=lanes)`.
   - Load each overlay with `(channels=channels, lanes=lanes)`.
   - If both base (`base.length > 0`) and overlay (`ov.length > 0`) declare uniform lengths without per-channel timestamps on colliding uniform channels, verify `ov.length == base.length` (else raise `OverlayLinkError`).
   - Merge `observations`, `actions`, `omens`, `uncerts`, `residuals`, `events` (and `rewards`/`terminations`/`truncations` if absent on base). Preserve `base.provenance` (recording applied overlay identities in `ep.overlay_identities: List[str]` in-memory); `ep.overlay` remains `None` on the merged view.
   - **Collision rule:** If any overlay key already exists in the accumulated episode (same observation id, action id, `(ch, model)` omen, `(ch, model, utype)` uncert, residual channel id, event track name, or non-None `rewards`/`terminations`/`truncations`), **MUST** raise `OverlayConflictError` (Go: `ErrOverlayConflict`) unless caller passed `allow_override=True`!

---

## 4. Pillar 4: Packed Dataset Bundles (`.wpack`) for 100k+ Episodes & S3/HTTP Range-GET

### 4.1 Shard-v2-Native Binary Layout (`ShardRoleWPack = 0x09`)
A `.wpack` file is a valid **Shard v2** container (`magic="SHRD"`, `version=0x02`, `role=0x09`, `alignment=64`, `flags |= ShardFlagHasChecksums | ShardFlagHasContentTypes`):

```
┌──────────────────────────────────────────────────────────┐
│ Shard v2 Header (64 bytes, role=0x09, alignment=64)      │
├──────────────────────────────────────────────────────────┤
│ Shard v2 Index ( (1 + N) × 48 bytes )                    │
│   Entry 0: "meta/pack_index"  (ALWAYS first!)            │
│   Entry 1..N: "ep/<episode_id>" (sorted by episode_id)   │
├──────────────────────────────────────────────────────────┤
│ String Table (concatenated UTF-8 entry names)            │
├──────────────────────────────────────────────────────────┤
│ Alignment Padding (0x00 to 64-byte boundary)             │
├──────────────────────────────────────────────────────────┤
│ Data Block 0: meta/pack_index (64B aligned, JSON/ZSTD)   │
├──────────────────────────────────────────────────────────┤
│ Optional Zero-Padding Slack to ep0_offset (64B aligned)  │
├──────────────────────────────────────────────────────────┤
│ Data Block 1: raw .wshard bytes for ep[0] (64B aligned)  │
│   (MUST be stored uncompressed inside .wpack!)           │
├──────────────────────────────────────────────────────────┤
│ ...                                                      │
├──────────────────────────────────────────────────────────┤
│ Data Block N: raw .wshard bytes for ep[N-1] (64B align)  │
└──────────────────────────────────────────────────────────┘
```

#### 4.1.1 Normative Dedicated `WPackWriter` & Monotonic Fixed-Point Layout Rule
Writers **MUST** implement a dedicated `WPackWriter` (do NOT reuse alphabetical `_encode_wshard` or tightly-packed `ShardWriter.Close()`, because `"ep/..." < "meta/pack_index"` alphabetically and ZSTD-compressed `meta/pack_index` depends on the absolute offsets it encodes!):
1. Fix exact Entry order: Entry `0` = `"meta/pack_index"`, Entries `1..N` = `"ep/<episode_id>"` sorted by UTF-8 byte order of `episode_id`.
2. Compute exact `string_table_offset = 64 + (1 + N) * 48`, `string_table_bytes`, and `data_section_offset = align64(string_table_offset + len(string_table_bytes))`.
3. Compute `ep0_offset` via a **monotonic non-decreasing fixed-point** (guaranteed convergence in ≤2 iterations, zero oscillation!):
   - Compute initial JSON using placeholder offsets starting at `ep0_offset = align64(data_section_offset + 64)` (or uncompressed worst-case JSON size with 16-digit offsets).
   - Loop: serialize canonical `meta/pack_index` with `ep[k].offset` laid out sequentially 64B-aligned from `ep0_offset`; compress (if `compress_index == ZSTD` and smaller, else `NONE`) -> `disk_bytes`.
   - Compute `needed = align64(data_section_offset + len(disk_bytes))`.
   - If `needed <= ep0_offset`: **STOP!** Zero-pad `[data_section_offset + len(disk_bytes), ep0_offset)` with `0x00`.
   - Else set `ep0_offset = max(ep0_offset, needed)` (strictly non-decreasing!) and repeat.
4. Because `Entry[0].data_offset = data_section_offset`, `Entry[0].disk_size = len(disk_bytes)`, and `Entry[1].data_offset = ep0_offset >= data_section_offset + len(disk_bytes)`, every generic Shard v2 reader (`OpenShard` in Go, `wshard verify` in Python) validates monotonic non-overlapping offsets and CRC32C checksums cleanly!

**Why Entry 0 = `meta/pack_index` is critical for 100k+ episodes over S3/HTTP:**
- A remote `WPackReader` reads **only bytes `[0, 112)`** (64B header + 48B Entry 0) — NEVER downloading the `N × 48 B` Shard index or string table (~7 MB at 100k episodes)!
- It validates `Entry[0].name_hash == xxHash64("meta/pack_index")`, then issues **one** Range-GET for `[Entry[0].data_offset, Entry[0].data_offset + Entry[0].disk_size)`, decompresses if ZSTD-flagged, verifies Entry 0's CRC32C, and builds the in-memory `episode_id -> PackEpisodeEntry` map!
- Meanwhile, any generic Shard v2 tool (`OpenShard`, `wshard verify`) can still open and checksum every episode in the `.wpack` natively.

**Mandatory `.wpack` invariants:**
1. Every embedded episode block `ep/<episode_id>` **MUST** have `EntryFlagCompressed == 0` (`disk_size == orig_size`) in the outer `.wpack` so inner block byte offsets are directly addressable via `ep.offset + inner_block.data_offset`. (Each embedded `.wshard` keeps its own internal per-block ZSTD/LZ4/video compression!)
2. Every embedded `.wshard` starts on a **64-byte aligned** offset (`alignment = 64`), preserving 32-byte and 64-byte SIMD alignment under `mmap`.
3. `episode_id` values MUST be unique within a `.wpack` (packer fails closed on duplicate `episode_id`) and sorted in UTF-8 byte order.

### 4.2 Exact Canonical JSON Schema of `meta/pack_index` (`wshard.pack.v1`)
```json
{
  "alignment": 64,
  "episode_count": 2,
  "episodes": [
    {
      "env_id": "lerobot/pusht",
      "episode_id": "pusht_ep000000",
      "header_bytes": 1024,
      "identity": "5fb30e66...64hex...",
      "length_T": 161,
      "offset": 4096,
      "size": 174592
    },
    {
      "env_id": "lerobot/pusht",
      "episode_id": "pusht_ep000001",
      "header_bytes": 1024,
      "identity": "a1b2c3d4...64hex...",
      "length_T": 134,
      "offset": 178688,
      "size": 148224
    }
  ],
  "schema": "wshard.pack.v1"
}
```
Field rules:
- `header_bytes`: exact `data_section_offset` of the embedded `.wshard` (header 64B + inner index + inner string table + alignment pad). Enables **exact** 1-RTT inner header+index fetch with zero overshoot!
- `offset`: absolute byte offset of the embedded `.wshard` inside the `.wpack` file (`offset % 64 == 0`, `offset + size <= wpack_total_size`).
- `size`: exact byte size of the embedded `.wshard` (`== inner.total_file_size`).
- `identity`: 64-hex `episode_identity` of the embedded `.wshard` (empty `""` only for legacy unsealed v0.1 files when `--allow-unsealed` is passed; default packer requires sealed `.wshard` files).
- `pack_identity`: `sha256(uncompressed meta/pack_index bytes)` (64-hex).
- Security bounds: `MAX_PACK_EPISODES = 1_000_000`, `MAX_PACK_INDEX_BYTES = 512 * 1024 * 1024` (512 MiB), monotonic non-overlapping `[offset, offset + size)` strictly inside file bounds.

### 4.3 Minimal Range-GET Read Protocol
To load selected `channels` / `lanes` from episode `ep_id` inside a `.wpack` via `RangeReader`:
1. Look up `meta = pack_index[ep_id]` in RAM (`O(1)`).
2. **Range-GET #1:** `hdr_buf = reader.read_range(meta.offset, meta.header_bytes)`.
   - Parse inner 64B Shard header, inner index entries, and inner string table in RAM.
   - Filter entries using `lanes` and `channels` (always keeping `meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`).
3. **Range-GET #2 (range coalescing):**
   - Collect `(meta.offset + e.data_offset, e.disk_size)` for all selected entries, sorted by offset.
   - Coalesce adjacent ranges whose gap is `<= coalesce_gap_bytes` (default `4096` bytes) into merged spans.
   - Issue `reader.read_range(span_start, span_len)` for each merged span (typically **1** range read for metadata + **1** for the target channel, or **1** total if adjacent!).
   - Decompress each selected block and verify its CRC32C checksum.
4. **Random video frame inside `.wpack`:** `wpack.read_video_frames(ep_id, cam, indices)`:
   - Reads inner header+index (`header_bytes`), `meta/channels` + `index/<cam>`, then issues **one** `read_range(meta.offset + sig_entry.data_offset + gop.byte_offset, gop.byte_len)` per minimal enclosing GOP!

### 4.4 Python & Go APIs + CLI
#### Python (`py/wshard/wpack.py`)
```python
class RangeReader(Protocol):
    def read_range(self, offset: int, length: int) -> bytes: ...
    def size(self) -> int: ...
    def close(self) -> None: ...

class FileRangeReader: ...         # os.pread (POSIX) / locked seek+read
class MmapRangeReader: ...         # zero-copy mmap slicing
class HttpRangeReader:             # stdlib urllib + HTTP 206 Partial Content
    bytes_read: int                # telemetry counter
    request_count: int             # telemetry counter
    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 30.0): ...

@dataclass(frozen=True)
class PackEpisodeEntry:
    episode_id: str
    env_id: str
    offset: int
    size: int
    header_bytes: int
    length_T: int
    identity: str

def pack_wshards(
    inputs: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    *,
    verify: bool = True,
    compress_index: CompressionType = CompressionType.ZSTD,
) -> Path: ...

def unpack_wpack(
    wpack_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    episode_ids: Optional[Sequence[str]] = None,
    verify: bool = True,
) -> List[Path]: ...

class WPackReader:
    def __init__(self, source: Union[str, Path, RangeReader], *, use_mmap: bool = True): ...
    @property
    def pack_identity(self) -> str: ...
    def episode_ids(self) -> List[str]: ...
    def get_entry(self, episode_id: str) -> PackEpisodeEntry: ...
    def load_episode(
        self,
        episode_id: str,
        *,
        channels: Optional[List[str]] = None,
        lanes: Optional[List[str]] = None,
        verify_identity: bool = False,
    ) -> Episode: ...
    def read_video_frames(self, episode_id: str, cam: str, indices: Sequence[int]) -> np.ndarray: ...
    def read_raw_wshard(self, episode_id: str) -> bytes: ...
    def verify(self) -> List[str]: ...  # verifies every episode against recorded identity
    def close(self) -> None: ...
```

#### Go (`go/shard/wpack.go`)
```go
const ShardRoleWPack ShardRole = 0x09

type RangeReader interface {
    io.ReaderAt
    Size() int64
}

type PackEpisodeEntry struct {
    EpisodeID   string `json:"episode_id"`
    EnvID       string `json:"env_id"`
    Offset      uint64 `json:"offset"`
    Size        uint64 `json:"size"`
    HeaderBytes uint64 `json:"header_bytes"`
    LengthT     int    `json:"length_T"`
    Identity    string `json:"identity"`
}

func PackWShards(outputPath string, inputPaths []string, opts PackOptions) error
func OpenWPack(path string) (*WPackReader, error)
func OpenWPackRange(rr RangeReader) (*WPackReader, error)
func (p *WPackReader) EpisodeIDs() []string
func (p *WPackReader) OpenEpisode(episodeID string, opts OpenWShardOptions) (*WShardEpisode, error)
```

#### CLI Subcommands (`py/wshard/cli.py`)
- `wshard pack <dir_or_files...> -o <out.wpack> [--no-verify] [--index-compression zstd|none]`
- `wshard unpack <file.wpack> -o <out_dir> [--episodes id1,id2] [--no-verify]`
- `wshard inspect <file.wpack> [--episode <id>]` (auto-detects `role == 0x09` from header byte 5!)

---

## 5. Pillar 5: `wshard qa` Automated Data-Hygiene + Robotics Bridges

### 5.1 `wshard qa` Specification (`py/wshard/qa.py` & CLI)
CLI usage:
```bash
wshard qa <path_or_dir_or_wpack> \
  [--recursive] \
  [--json <report.json>] \
  [--markdown <report.md>] \
  [--quarantine <quarantine.json>] \
  [--frozen-mad-eps 0.5] [--max-frozen-run 10] [--max-frozen-frac 0.5] \
  [--spike-sigma 10.0] [--fail-spike-sigma 20.0] [--max-abs-delta FLOAT] \
  [--gap-multiplier 2.5] [--max-gaps 0] [--max-jitter-cv 0.25] \
  [--dup-cosine 0.9995] [--dup-l1 1e-3] [--fail-on-near-dup] \
  [--video-stride 1]
```

#### Exact 6 Checks, Formulas, and Default Thresholds

| # | Check ID | Scope | Formula / Metric | Default `WARN` | Default `FAIL` (Quarantine) |
|---|---|---|---|---|---|
| 1 | `integrity` | Every episode | `verify_identity(path)` (CRC32C of every block + SHA-256 leaf match + canonical `meta/identity`) | — | Any CRC/hash/canonical failure or missing `meta/identity` |
| 2 | `nan_inf` | Every float channel (`f16`/`bf16`/`f32`/`f64`) | `nan_count = sum(isnan(x))`, `inf_count = sum(isinf(x))` | — | `nan_count > 0` or `inf_count > 0` |
| 3 | `frozen_frames` | Visual channels (`modality in (RGB, VIDEO)` or `u8[T,H,W,C]` with `H,W>=16, C in {1,3,4}`) | Consecutive `int16` frame `MAD(t) = mean(\|F[t] - F[t-1]\|)` in `[0,255]`, paired (when `frozen_mad_eps > 0` and `H,W >= 8`) with an `8x8` spatial patch guard `max_8x8_patch_mad(t) < 4 * frozen_mad_eps`. Frozen transition iff both hold. Tracks `max_frozen_run` and `frozen_frac`. | `max_frozen_run > 5` | `max_frozen_run > 10` OR `frozen_frac > 0.50` |
| 4 | `velocity_spikes` | Numeric continuous `action/*` and proprioceptive `signal/*` (`[T,D]` or `[T]`, `T>=4`, `D<=256`) | `dv = diff(X, axis=0)`, `abs_dv = \|dv\|`, per-dim `med = median(abs_dv)`, `sigma = max(1.4826 * MAD(abs_dv), q_sigma, 1e-3)` with trimmed P90 scale floor `q_sigma = max(P_q(abs_dv) - med, 0) / Phi^{-1}(q)` (`trim = max(2, ceil(0.10 * N_steps))`, `k = N_steps - 1 - trim`, `q = k / max(N_steps - 1, 1)` when `q > 0.55`); `z = \|abs_dv - med\| / sigma`. Spike iff `z > spike_sigma` (`10.0`) AND `abs_dv > 1e-3` (or `abs_dv > max_abs_delta` if set). | `max_z > 10.0` (with `abs_dv > 1e-3`) | `max_z > 20.0` (with `abs_dv > 1e-3`) OR `spike_frac > 0.01` OR (`max_abs_delta` set and `max(\|dv\|) > max_abs_delta`) |
| 5 | `timestamps` | `time/timestamps_ns`, `time/<lane>/<ch>`, video `pts_ns` (or `time/ticks` monotonicity if no ns) | `dt = diff(ts_ns)`. `neg_dt = sum(dt < 0)`, `zero_dt = sum(dt == 0)`, `med_dt = median(dt[dt > 0])`, `gaps = sum(dt > 2.5 * med_dt)`, `jitter_cv = std(dt) / med_dt`. | `zero_dt > 0` OR `jitter_cv > 0.25` | `neg_dt > 0` OR `gaps > 0` |
| 6 | `duplicates` | Corpus-wide (`>= 2` episodes) | (a) Exact: identical `episode_identity`. (b) Near-dup: resample sorted continuous non-image channels to `K=32` points -> vector `v`; for same channel signature and length within 5%, flag if `cos(v_a, v_b) >= 0.9995` AND `mean(\|v_a - v_b\|) <= 1e-3`. | Near-duplicate match (unless `--fail-on-near-dup`) | Exact identity duplicate (quarantines later sorted path) |

#### Calibrated Robustness Guards on Real PushT (`D1-pusht-real`, 206 episodes)
All `QAConfig` default thresholds remain unchanged; two scale/locality guards prevent false quarantines on clean sparse-scene and bimodal-contact manipulation trajectories while preserving 100% fault recall:
1. **`8x8` spatial patch guard (`frozen_frames`):** On sparse-background tasks (such as `96x96` PushT where an ~80 px effector moves smoothly across a noiseless 9,216 px white canvas), global frame `MAD(t)` frequently dips below `0.5` during active motion while local `8x8` patch MAD around the moving effector exceeds `2.0`. Requiring `max_8x8_patch_mad(t) < 4 * frozen_mad_eps` (computed across the full `[H, W]` frame including bottom/right border strips when `H` or `W` is not divisible by 8) distinguishes true dead/frozen camera frames (`max_8x8_patch_mad == 0`) from localized effector motion (`206/206 PASS` on real PushT, `max_frozen_run = 4`).
2. **Trimmed P90 upper-decile scale floor (`velocity_spikes`):** Human teleoperation alternates between dwell/contact phases (`|dv| ~ 0` for >50% of steps, collapsing `MAD(|dv|)` toward `0`) and smooth free-space transport. Flooring `1.4826 * MAD(|dv|)` with the half-normal upper-quantile estimator `(abs_dv_(k) - med) / Phi^{-1}(q)` at `k = N_steps - 1 - max(2, ceil(0.10 * N_steps))` prevents `MAD == 0` scale collapse while trimming at least the top 2 transitions and top 10% of steps so isolated 1-to-2-step velocity glitches never inflate `sigma`.
3. **Verified calibration receipt:** Across all 206 real episodes of `D1-pusht-real`, `wshard qa` achieves **`0 / 206` false quarantines** (`193 PASS`, `13 WARN`, `0 FAIL`, median `2.14 s`) and detects **`8 / 8` (100%)** injected faults on `D7-qa-faults` (`7/7` hard faults quarantined by default; `8/8` with `--fail-on-near-dup`).

#### Output Schemas
- **JSON Report (`wshard.qa.v1`):**
  ```json
  {
    "schema": "wshard.qa.v1",
    "summary": {"total": 206, "passed": 206, "warned": 0, "failed": 0, "quarantined": 0},
    "thresholds": { "...": "..." },
    "episodes": [
      {
        "path": "...",
        "episode_id": "...",
        "identity": "64hex",
        "status": "PASS",
        "checks": {
          "integrity": {"status": "PASS", "metrics": {}},
          "nan_inf": {"status": "PASS", "metrics": {"nan_count": 0, "inf_count": 0}},
          "frozen_frames": {"status": "PASS", "metrics": {"max_frozen_run": 0, "frozen_frac": 0.0}},
          "velocity_spikes": {"status": "PASS", "metrics": {"max_z": 2.1, "spike_count": 0}},
          "timestamps": {"status": "PASS", "metrics": {"neg_dt": 0, "gaps": 0, "jitter_cv": 0.0}}
        }
      }
    ],
    "duplicates": {"exact_groups": [], "near_pairs": []}
  }
  ```
- **Quarantine Manifest (`wshard.quarantine.v1`):**
  ```json
  {
    "schema": "wshard.quarantine.v1",
    "quarantined_count": 2,
    "entries": [
      {"path": "...", "episode_id": "...", "identity": "...", "reasons": ["nan_inf", "timestamps"], "details": {}}
    ]
  }
  ```
- **Markdown Report:** Structured per-check summary table + top anomalies + mandatory `## SUMMARY` closing section.
- **Exit codes:** `0` = no `FAIL` episodes; `1` = `>= 1` `FAIL` (quarantined) episode; `2` = CLI / I/O usage error.

### 5.2 Robotics Bridges

#### A. ALOHA / ACT & robomimic HDF5 Converter (`py/wshard/aloha.py`, exported from `wshard`)
```python
def aloha_hdf5_to_wshard(
    hdf5_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    layout: Literal["auto", "aloha", "robomimic"] = "auto",
    fps: float = 50.0,
    video_codec: Optional[str] = None,        # None = raw RGB tensor; "h264"|"av1"|"mjpeg" = ContentTypeVideo
    gop_size: int = 30,
    crf: int = 23,
    compression: CompressionType = CompressionType.ZSTD,
    env_id: str = "",
) -> List[Path]:
```
- **Auto-detection:** If root contains `"observations"` -> `"aloha"` (writes single `<output_path>` file); if root contains `"data"` with `demo_*` groups -> `"robomimic"` (writes `<output_path>/demo_<k>.wshard` for every sorted demo).
- **ALOHA mapping:**
  - `/observations/qpos` -> `signal/qpos` (`PROPRIOCEPTION`)
  - `/observations/qvel` -> `signal/qvel` (`PROPRIOCEPTION`)
  - `/observations/effort` -> `signal/effort` (`PROPRIOCEPTION`)
  - `/observations/images/<cam>` -> `signal/<cam>` (supports both uncompressed `[T,H,W,3]` uint8 datasets AND compressed JPEG datasets where `attrs.get("compress") == True`, decoded via Pillow/PyAV or stored directly as MJPEG `ContentTypeVideo`!)
  - `/action` -> `action/ctrl`
  - Optional `/timestamps` or `/observations/timestamps` -> `time/timestamps_ns` (seconds floats converted via `round(t * 1e9)` if float, or preserved if `int64` ns)
  - Optional `attrs["task"]` / `/language_raw` -> `event/language` covering `[0, duration_ns)`
- **robomimic mapping:**
  - `/data/<demo>/obs/<k>` -> `signal/<k>` (3-D `[T,H,W,3]` uint8 treated as `RGB` or `VIDEO` if `video_codec` set)
  - `/data/<demo>/actions` -> `action/ctrl`
  - `/data/<demo>/rewards` -> `reward`
  - `/data/<demo>/dones` -> `done`
- Records `Provenance(run_id="aloha_hdf5_to_wshard", source={"layout": ..., "source_file": ..., "source_sha256": ...})`.

#### B. ROS2 / MCAP Multi-Rate Converter (`py/wshard/mcap_bridge.py`, exported from `wshard`)
```python
def mcap_to_wshard(
    mcap_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    topic_map: Optional[Dict[str, str]] = None,       # "/topic" -> "signal/imu" | "action/ctrl" | "event/..."
    decoders: Optional[Dict[str, Callable[[bytes, str], Any]]] = None,
    video_codec: Optional[str] = None,                # None | "h264" | "av1" | "mjpeg"
    gop_size: int = 30,
    crf: int = 23,
    relative_timestamps: bool = True,                 # subtract min log_time_ns -> epoch_ns_str
    compression: CompressionType = CompressionType.ZSTD,
    episode_id: Optional[str] = None,
    env_id: str = "ros2",
) -> Path:
```
- Uses `mcap` reader (`mcap.reader.make_reader`) to iterate messages ordered by timestamp (`publish_time` if > 0 else `log_time`, in nanoseconds).
- Built-in decoders for JSON-encoded MCAP channels (`message_encoding == "json"`) AND standard ROS2 CDR schemas (`sensor_msgs/msg/JointState`, `sensor_msgs/msg/Imu`, `sensor_msgs/msg/Image`, `sensor_msgs/msg/CompressedImage`, `geometry_msgs/msg/Twist`, `std_msgs/msg/Float32MultiArray`, `std_msgs/msg/Float64MultiArray`, `std_msgs/msg/String`) plus caller-supplied `decoders` override.
- Every topic is stored at its **native sampling rate** with its own `time/<lane>/<ch>` `int64` ns block and estimated `sampling_rate_hz = 1e9 / median(dt_ns)`.
- `CompressedImage` JPEG payloads can pass straight into `ContentTypeVideo` (`codec="mjpeg"`) with zero recompression when `video_codec="mjpeg"`.
- String / annotation topics emit `event/<name>` blocks (`wshard.event.v1`).
- When `relative_timestamps=True`, subtracts `t0_ns = min_ts_ns` from all `time/*` and `event/*` timestamps and records `timebase.epoch_ns_str = str(t0_ns)` in `meta/episode`.

#### C. Hardened `wshard.lerobot` (`py/wshard/lerobot.py`)
Four concrete fixes/upgrades over v0.1:
1. **Complete dtype map:** `_NP_TO_DTYPE` and `_TORCH_DTYPE` support all 13 WShard dtypes including `uint16` (depth maps!), `int16`, `int8`, `float16`, `uint32`, `uint64`. (On PyTorch builds lacking native unsigned ops, `uint16` converts safely via `torch.from_numpy` when supported by `torch>=2.3` or explicit documented fallback.)
2. **Preserve `meta.fps` in `ep.timebase`:** `convert_dataset` sets `ep.timebase = TimebaseSpec(type=TimebaseType.TICKS, tick_hz=float(meta.fps))` instead of hardcoding default `30.0`.
3. **Optional video-block mode:** `convert_dataset(..., video_codec: Optional[str] = None, gop_size: int = 30, crf: int = 23)` encodes camera keys with `encode_video_channel` (`ContentTypeVideo = 0x0008`). `WShardDatasetReader` detects video channels automatically and decodes requested frames via minimal enclosing GOPs (with per-GOP frame caching inside the bounded cache).
4. **Bounded-MB per-instance LRU cache (replaces module-global `@lru_cache(maxsize=256)`):**
   - `WShardDatasetReader(..., cache_max_mb: int = 512)` (overridable via `WSHARD_LEROBOT_CACHE_MB` env var).
   - Backed by an `OrderedDict[str, Tuple[int, Dict[str, np.ndarray]]]` tracking exact `nbytes` of cached arrays; evicts LRU entries before inserting so `cached_bytes <= cache_max_bytes` (except if a single episode exceeds `cache_max_bytes`, in which case it is served uncached rather than blowing the budget).

---

## 6. Cross-Language Parity & Test Matrix (Required for Hour 2 Sign-Off)

Every Hour 2 PR MUST pass all existing tests PLUS:
1. **v0.1 regression lock:** All existing `golden/*.wshard` files preserve identical `episode_identity` across Python, Go, and TS.
2. **Cross-language v0.2 identity parity:** Go and Python write an identical v0.2 episode containing (a) `ContentTypeVideo` + `WVID` `index/<cam>`, (b) multi-rate `time/signal/imu` + `time/action/ctrl`, (c) `event/subtasks`, and (d) `meta/overlay` — both MUST produce the **exact same 64-hex `episode_identity`**.
3. **Security / fail-closed negative tests:**
   - Truncated/overlapping/out-of-bounds/non-keyframe-0 `WVID` index -> rejected in Go, Python, and TS.
   - Tampered source episode or tampered overlay -> `load_wshard(..., overlays=[...], verify_links=True)` fails closed in Go and Python.
   - Conflicting overlay channel -> fails closed unless `allow_override=True`.
   - Unknown lane in `lanes=` -> fails closed in Go and Python.
   - `"causal_nearest"` / `"hold"` alignment queried at `t < S[0]` or `t = S[k] - 1` -> NEVER leaks `X[k]`.
   - `.wpack` duplicate `episode_id` or out-of-bounds offset -> rejected.

---

## SUMMARY

- **Wire format:** Strictly Shard v2 (`role=0x05` for episodes/overlays, new `role=0x09` for `.wpack`), preserving 100% bit-exact v0.1 identity (`meta/wshard.version="0.1"` when no v0.2 features are used, `"0.2"` otherwise).
- **Video (`ContentTypeVideo = 0x0008`):** Uncompressed short-GOP bitstream `signal/<cam>` + fixed-stride 16B+N×32B `WVID` binary `index/<cam>`, both sealed in `meta/identity`, enabling O(1) enclosing-GOP random frame seeks locally and over HTTP Range-GET.
- **Multi-rate & events:** Binary `int64` LE `time/<lane>/<ch>` blocks + canonical JSON `event/<name>` (`wshard.event.v1`) + leak-proof `ep.align(policy="causal_nearest"|"hold"|"nearest"|"linear")` with validity masks.
- **Overlays & lanes:** Dedicated `meta/overlay` (`wshard.overlay.v1`) with fail-closed `verify_identity` link checks and collision guards + 9-lane pre-seek/pre-decompress selective reading in Python and Go.
- **`.wpack`:** Entry 0 = `meta/pack_index` (`wshard.pack.v1`) + 64B-aligned uncompressed `.wshard` payloads with `header_bytes` recorded, giving 2-RTT minimal Range-GET single-channel access over HTTP/S3 at 100k+ episode scale.
- **QA & bridges:** 6 automated hygiene checks with quarantine manifest (`wshard.qa.v1`/`wshard.quarantine.v1`), ALOHA/robomimic HDF5 + multi-rate MCAP converters, and hardened `wshard.lerobot` (all 13 dtypes, real `meta.fps`, video-block mode, bounded-MB LRU cache).
