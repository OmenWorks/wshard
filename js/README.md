# W-SHARD TypeScript Reader

Read-only TypeScript/JavaScript reader for the W-SHARD (World-Model Episode Shard) format.

## Features

- Full Shard v2 reader support (role=0x05, v0.1 & Robotics v0.2) in Node.js and browsers (`openBuffer`)
- Auto-initialized Zstd (`@bokuweb/zstd-wasm`) and hardened LZ4 block decompression
- Security bounds enforcement (`MAX_ENTRY_COUNT`, `MAX_DECOMPRESS_SIZE`, non-overlapping blocks, duplicate-name & dtype/shape validation)
- Sealed SHA-256 `meta/identity` verification (`verifyIdentity`), `meta/provenance`, `meta/overlay`, and `event/*` segment tracks
- Keyframe-indexed `WVID` v1 video index parser (`parseVideoIndex`, `enclosingGop`, `minimalGopRuns`)
- Sign2ndDiff 1-bit & multi-dimensional residual unpacking matching Go and Python bit-for-bit

## Installation

`@wshard/core` is not on the npm registry yet. Clone and build:

```bash
git clone https://github.com/phenomenon0/wshard.git
cd wshard/js && npm ci && npm run build
```

Then depend on it by path (`"@wshard/core": "file:../wshard/js"`) or import from
`dist/` directly.

## Usage

### Reading W-SHARD files

```typescript
import { WShardReader, parseVideoIndex } from '@wshard/core';

// Zstd WASM is initialized automatically when opening compressed files or buffers
const reader = await WShardReader.open('episode.wshard');

console.log('Episode ID:', reader.episodeMeta?.episode_id);
console.log('Identity:', await reader.verifyIdentity());
console.log('Timesteps:', reader.lengthT);
console.log('Channels:', reader.channelIDs());

const actions = await reader.getActionFloat32_2D('main', 4);
const signals = await reader.getSignalFloat32_2D('state/pos', 3);
const rewards = await reader.getRewardOrNull();

await reader.close();
```

### Using compression

```typescript
import { Compressor } from '@wshard/core';

const compressor = new Compressor('lz4', 'default');
const compressed = compressor.compress(data);
const decompressed = compressor.decompress(compressed, originalSize);
compressor.close();
```

## Format

W-SHARD uses the Shard container format with role=0x05. Layout:

```
Header (64 bytes)
Index entries (entry_count * 48 bytes)
String table (variable)
[Padding to alignment]
Data section (aligned entries)
```

### Block naming conventions

| Namespace | Purpose | Example |
|-----------|---------|---------|
| `meta/` | Canonical JSON metadata & cryptographic seal | `meta/wshard`, `meta/episode`, `meta/channels`, `meta/provenance`, `meta/overlay`, `meta/identity` |
| `signal/` | Ground-truth observations (tensors or `ContentTypeVideo = 0x0008` bitstreams) | `signal/state/pos`, `signal/cam_front` |
| `index/` | `WVID` v1 keyframe/packet video index (`16 + 32×N` bytes) | `index/cam_front` |
| `action/` | Action streams | `action/main`, `action/ctrl` |
| `time/` | Uniform ticks or `int64` nanosecond timelines | `time/ticks`, `time/timestamps_ns`, `time/signal/imu` |
| `event/` | Canonical JSON subtask / language spans (`wshard.event.v1`) | `event/subtasks`, `event/language` |
| `omen/` | World-model predictions & latent actions | `omen/state/pos/dreamer` |
| `uncert/` | Uncertainty estimates | `uncert/state/pos/dreamer/std` |
| `residual/` | Bit-packed residual encodings | `residual/state/pos/sign2nddiff` |

### Special blocks

- `reward` — Reward signal (`float32`)
- `done` — Episode termination flags (`bool` / `uint8`)
- `truncation` — Time-limit / horizon truncation flags (`bool`)

## Cross-language compatibility

W-SHARD files are binary-compatible across:
- Go: `../go/shard/`
- Python: `../py/wshard/`
- TypeScript: `./src/` (this package)

See the [project README](../README.md) for the format spec and the
"Why W-SHARD Exists (and What It Is Not)" section.

## Testing

```bash
npm test
```

## License

Apache-2.0
