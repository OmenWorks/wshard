/**
 * W-SHARD TypeScript reader tests.
 *
 * Verifies read-only WShardReader, type codecs, and decompression against
 * canonical cross-language fixtures in ../../golden/*.wshard.
 */

import { describe, it, expect, beforeAll } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import {
  WShardReader,
  SHARD_HEADER_SIZE,
  SHARD_INDEX_ENTRY_SIZE,
  crc32C,
  initXxHash,
  nameHash64,
  simpleHash64,
  dtypeSize,
  encodeFloat32,
  decodeFloat32,
  encodeInt32,
  decodeInt32,
  encodeBool,
  decodeBool,
  Compressor,
  initZstd,
  parseIndexEntry,
  type DType,
} from '../src/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_DIR = path.resolve(__dirname, '..', '..', 'golden');

function goldenPath(name: string): string {
  return path.join(GOLDEN_DIR, name);
}

function readIndexEntryByName(filePath: string, targetName: string) {
  const file = fs.readFileSync(filePath);
  const entryCount = file.readUInt32LE(12);
  const stringTableOffset = Number(file.readBigUInt64LE(16));
  const dataSectionOffset = Number(file.readBigUInt64LE(24));
  const stringTable = file.subarray(stringTableOffset, dataSectionOffset);

  for (let i = 0; i < entryCount; i++) {
    const offset = SHARD_HEADER_SIZE + i * SHARD_INDEX_ENTRY_SIZE;
    const entry = parseIndexEntry(file.subarray(offset, offset + SHARD_INDEX_ENTRY_SIZE));
    entry.name = stringTable
      .subarray(entry.nameOffset, entry.nameOffset + entry.nameLen)
      .toString('utf-8');
    if (entry.name === targetName) {
      return entry;
    }
  }

  throw new Error(`Index entry not found: ${targetName}`);
}

beforeAll(async () => {
  await initZstd();
  await initXxHash();
});

describe('W-SHARD types and golden hash parity', () => {
  it('should compute CRC32C (Castagnoli) matching Go golden value', () => {
    const data = Buffer.from('hello', 'utf-8');
    const crc = crc32C(data);
    expect(crc).toBe(0x9a71bb4c);

    const hashes = JSON.parse(fs.readFileSync(goldenPath('golden_hashes.json'), 'utf-8'));
    expect(crc).toBe(parseInt(hashes.crc32c_hello, 16));
  });

  it('should compute xxHash64 matching Go golden values', () => {
    const hashes = JSON.parse(fs.readFileSync(goldenPath('golden_hashes.json'), 'utf-8'));
    expect(nameHash64('signal/obs')).toBe(BigInt(hashes.xxhash64_signal_obs));
    expect(simpleHash64('meta/manifest')).toBe(BigInt(hashes.xxhash64_meta_manifest));
  });

  it('should report dtype sizes matching Go golden values', () => {
    const hashes = JSON.parse(fs.readFileSync(goldenPath('golden_hashes.json'), 'utf-8'));
    for (const [dt, expected] of Object.entries(hashes.dtype_sizes as Record<string, number>)) {
      expect(dtypeSize(dt as DType)).toBe(expected);
    }
  });

  it('should encode/decode float32, int32, and bool', () => {
    const floats = [1.5, 2.5, 3.5, -4.5];
    expect(decodeFloat32(encodeFloat32(floats))).toEqual(floats);

    const ints = [1, -2, 3, -4, 1000000];
    expect(decodeInt32(encodeInt32(ints))).toEqual(ints);

    const bools = [true, false, true, true, false];
    expect(decodeBool(encodeBool(bools))).toEqual(bools);
  });
});

describe('W-SHARD decompression helpers', () => {
  it('should pass through uncompressed data', () => {
    const c = new Compressor('none', 'default');
    const data = Buffer.from('hello world', 'utf-8');
    expect(c.decompress(data, data.length)).toEqual(data);
    c.close();
  });

  it('should round-trip LZ4 block compression/decompression', () => {
    const c = new Compressor('lz4', 'default');
    const data = Buffer.alloc(1000);
    for (let i = 0; i < 1000; i++) {
      data[i] = i % 256;
    }
    const compressed = c.compress(data);
    expect(compressed.length).toBeLessThan(data.length);
    const decompressed = c.decompress(compressed, data.length);
    expect(decompressed).toEqual(data);
    c.close();
  });
});

describe('W-SHARD golden reader: simple_episode.wshard', () => {
  it('should read metadata, ticks, signals, actions, reward, and done', async () => {
    const reader = new WShardReader(goldenPath('simple_episode.wshard'));
    await reader.open();

    expect(reader.wshardMeta?.format).toBe('W-SHARD');
    expect(reader.episodeMeta?.episode_id).toBe('golden_simple');
    expect(reader.episodeMeta?.env_id).toBe('TestEnv-v1');
    expect(reader.lengthT).toBe(10);

    expect(reader.channelIDs()).toEqual(['state', 'ctrl']);
    const stateDef = reader.getChannelDef('state');
    expect(stateDef?.dtype).toBe('f32');
    expect(stateDef?.shape).toEqual([4]);

    expect(reader.blockNames()).toContain('time/ticks');
    expect(reader.blockNames()).toContain('signal/state');
    expect(reader.blockNames()).toContain('action/ctrl');
    expect(reader.blockNames()).toContain('reward');
    expect(reader.blockNames()).toContain('done');

    const ticks = await reader.getTimeTicks();
    expect(ticks).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

    const state = await reader.getSignalFloat32_2D('state', 4);
    expect(state.length).toBe(10);
    expect(state[0]).toEqual([0, 1, 2, 3]);
    expect(state[9]).toEqual([36, 37, 38, 39]);

    const ctrl = await reader.getActionFloat32_2D('ctrl', 2);
    expect(ctrl.length).toBe(10);
    expect(ctrl[0][0]).toBeCloseTo(0.1, 5);
    expect(ctrl[0][1]).toBeCloseTo(0.2, 5);

    const rewards = await reader.getReward();
    expect(rewards.length).toBe(10);
    expect(rewards[0]).toBeCloseTo(1.0, 5);
    expect(rewards[1]).toBeCloseTo(0.5, 5);

    const done = await reader.getDone();
    expect(done).toEqual([false, false, false, false, false, false, false, false, false, true]);

    await reader.close();
  });
});

describe('W-SHARD golden reader: dtype_zoo.wshard', () => {
  it('should read multi-dtype channels cleanly', async () => {
    const reader = new WShardReader(goldenPath('dtype_zoo.wshard'));
    await reader.open();

    expect(reader.episodeMeta?.episode_id).toBe('golden_dtypes');
    expect(reader.lengthT).toBe(4);
    expect(reader.channelIDs()).toEqual(['bf16_ch', 'f32_ch', 'f64_ch', 'i32_ch', 'u8_ch']);

    const f32Vals = await reader.getSignalFloat32('f32_ch');
    expect(f32Vals).toEqual([1.0, 2.0, 3.0, 4.0]);

    const i32Vals = decodeInt32(await reader.getSignal('i32_ch'));
    expect(i32Vals).toEqual([-1, 0, 1, 2147483647]);

    const u8Raw = await reader.getSignal('u8_ch');
    expect(Array.from(u8Raw)).toEqual([0, 127, 255, 42]);

    const bf16Raw = await reader.getSignal('bf16_ch');
    expect(bf16Raw.length).toBe(8);
    expect(bf16Raw.readUInt16LE(0)).toBe(0x3f80);

    await reader.close();
  });
});

describe('W-SHARD golden reader: per_block_compressed.wshard', () => {
  it('should decompress zstd blocks and validate CRC32C', async () => {
    const filePath = goldenPath('per_block_compressed.wshard');
    const obsEntry = readIndexEntryByName(filePath, 'signal/obs');
    expect(Number(obsEntry.diskSize)).toBeLessThan(Number(obsEntry.origSize));

    const reader = new WShardReader(filePath);
    await reader.open();

    expect(reader.episodeMeta?.episode_id).toBe('golden_compressed');
    expect(reader.lengthT).toBe(100);

    const obs = await reader.getSignalFloat32_2D('obs', 8);
    expect(obs.length).toBe(100);
    expect(obs[0].length).toBe(8);
    for (let t = 0; t < 100; t++) {
      for (let d = 0; d < 8; d++) {
        expect(obs[t][d]).toBeCloseTo(1.25, 5);
      }
    }

    const rewards = await reader.getReward();
    expect(rewards.length).toBe(100);
    expect(rewards[0]).toBeCloseTo(1.0, 5);

    await reader.close();
  });
});

describe('W-SHARD golden reader: multimodal, latent actions, and omen/uncert/residual', () => {
  it('should read multi-modal signals from multimodal.wshard', async () => {
    const reader = new WShardReader(goldenPath('multimodal.wshard'));
    await reader.open();

    expect(reader.episodeMeta?.episode_id).toBe('golden_multimodal');
    expect(reader.lengthT).toBe(5);
    expect(reader.hasBlock('signal/obs/rgb')).toBe(true);
    expect(reader.hasBlock('signal/obs/depth')).toBe(true);
    expect(reader.hasBlock('signal/obs/proprioception')).toBe(true);

    const rgb = await reader.getMultiModalSignal('obs', 'rgb');
    expect(rgb.length).toBe(5 * 8 * 8 * 3);
    expect(rgb[0]).toBe(0);
    expect(rgb[255]).toBe(255);

    const prop = await reader.getMultiModalSignalFloat32_2D('obs', 'proprioception', 7);
    expect(prop.length).toBe(5);
    expect(prop[0][1]).toBeCloseTo(0.1, 5);

    await reader.close();
  });

  it('should read latent actions and codebook from latent_action.wshard', async () => {
    const reader = new WShardReader(goldenPath('latent_action.wshard'));
    await reader.open();

    expect(reader.episodeMeta?.episode_id).toBe('golden_latent_action');
    expect(reader.lengthT).toBe(8);
    expect(reader.hasBlock('omen/latent_action/genie3')).toBe(true);
    expect(reader.hasBlock('omen/latent_action_codebook/genie3')).toBe(true);

    const latent = await reader.getLatentActionFloat32_2D('genie3', 16);
    expect(latent.length).toBe(8);
    expect(latent[0].length).toBe(16);
    expect(latent[0][5]).toBeCloseTo(0.05, 5);

    const codebook = await reader.getLatentActionCodebookInt32('genie3');
    expect(codebook).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);

    await reader.close();
  });

  it('should read omen, uncert, and residual blocks from omen_uncert.wshard', async () => {
    const reader = new WShardReader(goldenPath('omen_uncert.wshard'));
    await reader.open();

    expect(reader.episodeMeta?.episode_id).toBe('golden_omen_uncert');
    expect(reader.lengthT).toBe(10);

    const omen = await reader.getOmenFloat32_2D('joint_pos', 'dreamer', 3);
    expect(omen.length).toBe(10);
    expect(omen[0][0]).toBeCloseTo(0.01, 5);

    const uncert = await reader.getUncertFloat32('joint_pos', 'dreamer', 'variance');
    expect(uncert.length).toBe(30);
    expect(uncert[0]).toBeCloseTo(0.05, 5);

    const packed = await reader.getResidualSign2ndDiff('joint_pos');
    expect(packed.length).toBe(2);

    const unpacked = await reader.getResidualSign2ndDiffUnpacked('joint_pos');
    expect(unpacked.length).toBe(10);
    expect(unpacked[0]).toBe(0);
    expect(unpacked[9]).toBe(0);

    await reader.close();
  });
});
