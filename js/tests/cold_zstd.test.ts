/**
 * Cold-start Zstd auto-initialization test.
 *
 * Runs in its own test file so @bokuweb/zstd-wasm has NOT been initialized yet
 * when WShardReader.open() / openBuffer() is invoked.
 */

import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { WShardReader, hasZstdSupport } from '../src/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_COMPRESSED = path.resolve(
  __dirname,
  '..',
  '..',
  'golden',
  'per_block_compressed.wshard'
);

describe('WShardReader cold-start zstd auto-initialization', () => {
  it('auto-initializes zstd on openBuffer() without prior initZstd() call', async () => {
    expect(hasZstdSupport()).toBe(false);

    const rawBytes = fs.readFileSync(GOLDEN_COMPRESSED);
    const reader = await WShardReader.openBuffer(rawBytes);

    expect(hasZstdSupport()).toBe(true);
    expect(reader.episodeMeta?.episode_id).toBe('golden_compressed');
    const obs = await reader.getSignalFloat32_2D('obs', 8);
    expect(obs.length).toBe(100);
    expect(obs[0][0]).toBeCloseTo(1.25, 5);
    await reader.close();
  });
});
