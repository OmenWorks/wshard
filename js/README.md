# W-SHARD TypeScript Reader

Read-only TypeScript/JavaScript reader for the W-SHARD (World-Model Episode Shard) format.

## Features

- Full Shard v2 reader support (role=0x05)
- Zstd (`@bokuweb/zstd-wasm`) and LZ4 block decompression
- Sign2ndDiff residual unpacking
- Cross-language compatible with Go and Python writers
- TypeScript-first with full type definitions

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
import { WShardReader, initZstd } from '@wshard/core';

await initZstd();

const reader = new WShardReader('episode.wshard');
await reader.open();

console.log('Episode ID:', reader.episodeMeta?.episode_id);
console.log('Timesteps:', reader.lengthT);
console.log('Channels:', reader.channelIDs());

const actions = await reader.getActionFloat32_2D('main', 4);
const signals = await reader.getSignalFloat32_2D('state/pos', 3);
const rewards = await reader.getReward();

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
| `meta/` | Metadata blocks | `meta/wshard`, `meta/episode` |
| `time/` | Time representation | `time/ticks`, `time/timestamps_ns` |
| `action/` | Action streams | `action/main` |
| `signal/` | Ground truth observations | `signal/state/pos` |
| `omen/` | Model predictions | `omen/state/pos/dreamer` |
| `uncert/` | Uncertainty estimates | `uncert/state/pos/dreamer/std` |
| `residual/` | Residual encodings | `residual/state/pos/sign2nddiff` |

### Special blocks

- `reward` - Reward signal (float32)
- `done` - Episode termination flags (bool/uint8)

## Cross-language compatibility

W-SHARD files are binary-compatible across:
- Go: `../go/shard/`
- Python: `../py/wshard/`
- TypeScript: `./src/` (this package)

See the [project README](../README.md) for the format spec and the
"What WShard is not" section.

## Testing

```bash
npm test
```

## License

MIT
