/**
 * W-SHARD TypeScript reader, security bounds, and Robotics v0.2 test suite.
 *
 * Covers:
 * - All 6 canonical golden/*.wshard files WITHOUT manual initZstd() pre-call,
 *   verifying meta/identity against golden/golden_hashes.json
 * - Real PushT zstd episode and derived episode (optional reward/done)
 * - Compression default fallback, sign2nddiff -1 edge parity with Go/Python
 * - Robotics v0.2 contentType, meta/identity, meta/provenance, meta/overlay,
 *   event/*, WVID parseVideoIndex + enclosingGop + GOP packet range reads
 * - Malformed input & crafted LZ4 / WVID security rejection tests
 */

import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { fileURLToPath } from 'url';
import {
  WShardReader,
  SHARD_HEADER_SIZE,
  SHARD_INDEX_ENTRY_SIZE,
  COMPRESS_NONE,
  COMPRESS_ZSTD,
  COMPRESS_LZ4,
  BLOCK_FLAG_COMPRESSED,
  BLOCK_FLAG_ZSTD,
  BLOCK_FLAG_LZ4,
  BLOCK_TRUNCATION,
  CONTENT_TYPE_UNKNOWN,
  CONTENT_TYPE_JSON,
  CONTENT_TYPE_VIDEO,
  CONTENT_TYPE_BLOB,
  SHARD_FLAG_HAS_CHECKSUMS,
  SHARD_FLAG_HAS_CONTENT_TYPES,
  MAX_ENTRY_COUNT,
  MAX_DECOMPRESS_SIZE,
  VIDEO_FLAG_KEYFRAME,
  MAX_VIDEO_FRAMES,
  MAX_VIDEO_PACKET_BYTES,
  MAX_VIDEO_PACKET_GAP_BYTES,
  MAX_VIDEO_GOP_BYTES,
  createShardHeader,
  serializeHeader,
  serializeIndexEntry,
  parseIndexEntry,
  crc32C,
  sha256Hex,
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
  parseZstdFrameHeader,
  lz4CompressBlock,
  lz4DecompressBlock,
  unpackResidualBits,
  parseVideoIndex,
  encodeVideoIndex,
  enclosingGop,
  minimalGopRuns,
  type DType,
  type IndexEntry,
  type VideoFrameEntry,
} from '../src/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_DIR = path.resolve(__dirname, '..', '..', 'golden');
const PUSHT_EPISODE_PATH = '/home/omen/wsrl-lab/pusht-wshard/wshard/episode_000000.wshard';
const PUSHT_DERIVED_PATH = '/home/omen/wsrl-lab/pusht-derived/episode_000000.wshard';

function goldenPath(name: string): string {
  return path.join(GOLDEN_DIR, name);
}

interface SyntheticBlockSpec {
  name: string;
  data: Buffer; // raw on-disk bytes
  origSize?: number;
  flags?: number;
  checksum?: number;
  contentType?: number;
}

/**
 * Helper to assemble a valid (or intentionally tweaked) Shard v2 W-SHARD binary buffer.
 */
function buildShardBuffer(
  blocks: SyntheticBlockSpec[],
  opts: {
    compressionDefault?: number;
    alignment?: number;
    headerFlags?: number;
  } = {}
): Buffer {
  const alignment = opts.alignment ?? 32;
  const entryCount = blocks.length;
  const indexBytes = entryCount * SHARD_INDEX_ENTRY_SIZE;
  const stringTableOffset = SHARD_HEADER_SIZE + indexBytes;

  const nameBuffers = blocks.map((b) => Buffer.from(b.name, 'utf-8'));
  const stringTable = Buffer.concat(nameBuffers);
  let dataSectionOffset = stringTableOffset + stringTable.length;
  if (alignment > 0 && dataSectionOffset % alignment !== 0) {
    dataSectionOffset += alignment - (dataSectionOffset % alignment);
  }

  let curOffset = dataSectionOffset;
  const entries: IndexEntry[] = [];
  const dataChunks: Buffer[] = [];
  let nameOff = 0;

  for (let i = 0; i < blocks.length; i++) {
    const blk = blocks[i];
    if (alignment > 0 && curOffset % alignment !== 0) {
      const pad = alignment - (curOffset % alignment);
      dataChunks.push(Buffer.alloc(pad));
      curOffset += pad;
    }

    const origSize = blk.origSize ?? blk.data.length;
    const checksum = blk.checksum ?? crc32C(blk.data);
    entries.push({
      nameHash: nameHash64(blk.name),
      nameOffset: nameOff,
      nameLen: nameBuffers[i].length,
      flags: blk.flags ?? 0,
      dataOffset: BigInt(curOffset),
      diskSize: BigInt(blk.data.length),
      origSize: BigInt(origSize),
      checksum,
      contentType: blk.contentType ?? CONTENT_TYPE_UNKNOWN,
      name: blk.name,
    });

    dataChunks.push(blk.data);
    curOffset += blk.data.length;
    nameOff += nameBuffers[i].length;
  }

  const hdr = createShardHeader();
  hdr.alignment = alignment;
  hdr.compressionDefault = opts.compressionDefault ?? COMPRESS_NONE;
  hdr.flags = opts.headerFlags ?? SHARD_FLAG_HAS_CHECKSUMS;
  hdr.entryCount = entryCount;
  hdr.stringTableOffset = BigInt(stringTableOffset);
  hdr.dataSectionOffset = BigInt(dataSectionOffset);
  hdr.totalFileSize = BigInt(curOffset);

  const headerBuf = serializeHeader(hdr);
  const indexBuf = Buffer.concat(entries.map((e) => serializeIndexEntry(e)));
  const preDataPad = Buffer.alloc(dataSectionOffset - (stringTableOffset + stringTable.length));

  return Buffer.concat([headerBuf, indexBuf, stringTable, preDataPad, ...dataChunks]);
}

function minimalValidBlocks(extra: SyntheticBlockSpec[] = []): SyntheticBlockSpec[] {
  const jsonBlock = (name: string, obj: unknown): SyntheticBlockSpec => ({
    name,
    data: Buffer.from(JSON.stringify(obj), 'utf-8'),
    contentType: CONTENT_TYPE_JSON,
  });

  return [
    jsonBlock('meta/wshard', {
      endianness: 'little',
      format: 'W-SHARD',
      residual_edges: 'pad',
      version: '0.1',
    }),
    jsonBlock('meta/episode', {
      episode_id: 'ep_test',
      length_T: 4,
      timebase: { type: 'ticks', tick_hz: 10, dt_ns: 100000000 },
    }),
    jsonBlock('meta/channels', {
      channels: [
        { id: 'state', dtype: 'f32', shape: [2], signal_block: 'signal/state' },
      ],
    }),
    {
      name: 'signal/state',
      data: encodeFloat32([1, 2, 3, 4, 5, 6, 7, 8]),
    },
    {
      name: 'time/ticks',
      data: encodeInt32([0, 1, 2, 3]),
    },
    ...extra,
  ];
}

// ============================================================
// 1. All 6 Golden Files WITHOUT manual initZstd() pre-call
// ============================================================

describe('All 6 golden/*.wshard files (auto-zstd + golden_hashes.json identity parity)', () => {
  const hashes = JSON.parse(
    fs.readFileSync(goldenPath('golden_hashes.json'), 'utf-8')
  ) as Record<string, unknown>;

  const goldenCases: Array<{ file: string; hashKey: string; epId: string; lengthT: number }> = [
    {
      file: 'simple_episode.wshard',
      hashKey: 'identity_simple_episode',
      epId: 'golden_simple',
      lengthT: 10,
    },
    {
      file: 'dtype_zoo.wshard',
      hashKey: 'identity_dtype_zoo',
      epId: 'golden_dtypes',
      lengthT: 4,
    },
    {
      file: 'per_block_compressed.wshard',
      hashKey: 'identity_per_block_compressed',
      epId: 'golden_compressed',
      lengthT: 100,
    },
    {
      file: 'omen_uncert.wshard',
      hashKey: 'identity_omen_uncert',
      epId: 'golden_omen_uncert',
      lengthT: 10,
    },
    {
      file: 'multimodal.wshard',
      hashKey: 'identity_multimodal',
      epId: 'golden_multimodal',
      lengthT: 5,
    },
    {
      file: 'latent_action.wshard',
      hashKey: 'identity_latent_action',
      epId: 'golden_latent_action',
      lengthT: 8,
    },
  ];

  for (const tc of goldenCases) {
    it(`opens ${tc.file} via open() and openBuffer() without initZstd() and matches ${tc.hashKey}`, async () => {
      const expectedIdentity = hashes[tc.hashKey] as string;
      const filePath = goldenPath(tc.file);

      // File reader path
      const reader = new WShardReader(filePath);
      await reader.open();

      expect(reader.episodeMeta?.episode_id).toBe(tc.epId);
      expect(reader.lengthT).toBe(tc.lengthT);
      expect(reader.identityMeta?.v).toBe(1);
      expect(reader.identityMeta?.leaf).toBe('sha256');
      expect(reader.episodeIdentity).toBe(expectedIdentity);
      expect(await reader.verifyIdentity(expectedIdentity)).toBe(expectedIdentity);

      // Index contentType parsed cleanly (meta/* entries have CONTENT_TYPE_JSON = 0x0002)
      expect(reader.getEntry('meta/wshard')?.contentType).toBe(CONTENT_TYPE_JSON);
      expect(reader.getEntry('meta/identity')?.contentType).toBe(CONTENT_TYPE_JSON);

      await reader.close();

      // Browser/in-memory buffer path
      const bufReader = await WShardReader.openBuffer(fs.readFileSync(filePath));
      expect(bufReader.episodeIdentity).toBe(expectedIdentity);
      expect(await bufReader.verifyIdentity(expectedIdentity)).toBe(expectedIdentity);
      await bufReader.close();
    });
  }

  it('decodes detailed payloads across simple_episode, dtype_zoo, per_block_compressed, multimodal, latent_action, and omen_uncert', async () => {
    // simple_episode
    {
      const reader = await WShardReader.open(goldenPath('simple_episode.wshard'));
      expect(await reader.getTimeTicks()).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
      const state = await reader.getSignalFloat32_2D('state', 4);
      expect(state[0]).toEqual([0, 1, 2, 3]);
      expect(state[9]).toEqual([36, 37, 38, 39]);
      const ctrl = await reader.getActionFloat32_2D('ctrl', 2);
      expect(ctrl[0][0]).toBeCloseTo(0.1, 5);
      expect(ctrl[0][1]).toBeCloseTo(0.2, 5);
      const rewards = await reader.getReward();
      expect(rewards[0]).toBeCloseTo(1.0, 5);
      expect(await reader.getDone()).toEqual([
        false, false, false, false, false, false, false, false, false, true,
      ]);
      await reader.close();
    }

    // dtype_zoo
    {
      const reader = await WShardReader.open(goldenPath('dtype_zoo.wshard'));
      expect(await reader.getSignalFloat32('f32_ch')).toEqual([1.0, 2.0, 3.0, 4.0]);
      expect(decodeInt32(await reader.getSignal('i32_ch'))).toEqual([-1, 0, 1, 2147483647]);
      expect(Array.from(await reader.getSignal('u8_ch'))).toEqual([0, 127, 255, 42]);
      const bf16Raw = await reader.getSignal('bf16_ch');
      expect(bf16Raw.readUInt16LE(0)).toBe(0x3f80);
      await reader.close();
    }

    // per_block_compressed
    {
      const reader = await WShardReader.open(goldenPath('per_block_compressed.wshard'));
      const obsEntry = reader.getEntry('signal/obs')!;
      expect(Number(obsEntry.diskSize)).toBeLessThan(Number(obsEntry.origSize));
      const obs = await reader.getSignalFloat32_2D('obs', 8);
      expect(obs.length).toBe(100);
      expect(obs[99][7]).toBeCloseTo(1.25, 5);
      await reader.close();
    }

    // multimodal
    {
      const reader = await WShardReader.open(goldenPath('multimodal.wshard'));
      const rgb = await reader.getMultiModalSignal('obs', 'rgb');
      expect(rgb.length).toBe(5 * 8 * 8 * 3);
      expect(rgb[0]).toBe(0);
      expect(rgb[255]).toBe(255);
      const prop = await reader.getMultiModalSignalFloat32_2D('obs', 'proprioception', 7);
      expect(prop[0][1]).toBeCloseTo(0.1, 5);
      await reader.close();
    }

    // latent_action
    {
      const reader = await WShardReader.open(goldenPath('latent_action.wshard'));
      const latent = await reader.getLatentActionFloat32_2D('genie3', 16);
      expect(latent[0][5]).toBeCloseTo(0.05, 5);
      expect(await reader.getLatentActionCodebookInt32('genie3')).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
      await reader.close();
    }

    // omen_uncert + sign2nddiff -1 edge parity with Go/Python
    {
      const reader = await WShardReader.open(goldenPath('omen_uncert.wshard'));
      const omen = await reader.getOmenFloat32_2D('joint_pos', 'dreamer', 3);
      expect(omen[0][0]).toBeCloseTo(0.01, 5);
      const uncert = await reader.getUncertFloat32('joint_pos', 'dreamer', 'variance');
      expect(uncert[0]).toBeCloseTo(0.05, 5);

      const unpacked = await reader.getResidualSign2ndDiffUnpacked('joint_pos');
      expect(unpacked.length).toBe(10);
      // Go UnpackResidualBits & Python unpack_residual_bits map bit 0 -> -1, bit 1 -> +1 at all indices including edges
      expect(unpacked[0]).toBe(-1);
      expect(unpacked[9]).toBe(-1);
      for (const v of unpacked) {
        expect(v === -1 || v === 1).toBe(true);
      }
      await reader.close();
    }
  });
});

// ============================================================
// 2. Hash, codec, sign2nddiff, and compressionDefault fallback
// ============================================================

describe('Primitives, sign2nddiff parity, and compressionDefault fallback', () => {
  it('matches CRC32C, xxHash64, SHA-256, and dtype sizes against golden values', async () => {
    await initXxHash();
    const hashes = JSON.parse(fs.readFileSync(goldenPath('golden_hashes.json'), 'utf-8'));

    expect(crc32C(Buffer.from('hello', 'utf-8'))).toBe(0x9a71bb4c);
    expect(crc32C(Buffer.from('hello', 'utf-8'))).toBe(parseInt(hashes.crc32c_hello, 16));
    expect(sha256Hex(Buffer.from('hello', 'utf-8'))).toBe(
      '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'
    );

    expect(nameHash64('signal/obs')).toBe(BigInt(hashes.xxhash64_signal_obs));
    expect(simpleHash64('meta/manifest')).toBe(BigInt(hashes.xxhash64_meta_manifest));

    for (const [dt, expected] of Object.entries(hashes.dtype_sizes as Record<string, number>)) {
      expect(dtypeSize(dt as DType)).toBe(expected);
    }

    expect(decodeFloat32(encodeFloat32([1.5, -4.5]))).toEqual([1.5, -4.5]);
    expect(decodeInt32(encodeInt32([1, -2, 1000000]))).toEqual([1, -2, 1000000]);
    expect(decodeBool(encodeBool([true, false, true]))).toEqual([true, false, true]);
  });

  it('unpacks residual bits identically to Go UnpackResidualBits / Python unpack_residual_bits', () => {
    // Residuals [+1, -1, 0, +1, -1, +1, -1, -1, +1, 0] -> bits [1, 0, 0, 1, 0, 1, 0, 0 | 1, 0]
    // byte 0 = 0b00101001 = 0x29, byte 1 = 0b00000001 = 0x01
    const packed = Uint8Array.from([0x29, 0x01]);
    const unpacked = unpackResidualBits(packed, 10);
    expect(Array.from(unpacked)).toEqual([1, -1, -1, 1, -1, 1, -1, -1, 1, -1]);
  });

  it('falls back to header compressionDefault when BLOCK_FLAG_COMPRESSED lacks explicit ZSTD/LZ4 bit', async () => {
    await initZstd();

    const payload = encodeFloat32(new Array(64).fill(3.25));

    // Case A: header compressionDefault = ZSTD, entry flags = BLOCK_FLAG_COMPRESSED (0x0001 only)
    const zstdComp = new Compressor('zstd');
    const zstdBytes = await zstdComp.compressAsync(payload);
    const zstdBlocks = [
      ...minimalValidBlocks().slice(0, 3),
      {
        name: 'signal/state',
        data: zstdBytes,
        origSize: payload.length,
        flags: BLOCK_FLAG_COMPRESSED, // No BLOCK_FLAG_ZSTD bit!
        checksum: crc32C(payload),
      },
      {
        name: 'time/ticks',
        data: encodeInt32(Array.from({ length: 32 }, (_, i) => i)),
      },
    ];
    // Adjust episode length_T = 32 for 32 * 2 = 64 floats
    zstdBlocks[1] = {
      name: 'meta/episode',
      data: Buffer.from(
        JSON.stringify({
          episode_id: 'fallback_zstd',
          length_T: 32,
          timebase: { type: 'ticks', tick_hz: 10 },
        })
      ),
      contentType: CONTENT_TYPE_JSON,
    };

    const rZstd = await WShardReader.openBuffer(
      buildShardBuffer(zstdBlocks, { compressionDefault: COMPRESS_ZSTD })
    );
    const decodedZstd = await rZstd.getSignalFloat32('state');
    expect(decodedZstd.length).toBe(64);
    expect(decodedZstd[0]).toBeCloseTo(3.25, 5);
    await rZstd.close();

    // Case B: header compressionDefault = LZ4, entry flags = BLOCK_FLAG_COMPRESSED (0x0001 only)
    const lz4Comp = new Compressor('lz4');
    const lz4Bytes = lz4Comp.compress(payload);
    const lz4Blocks = [...zstdBlocks];
    lz4Blocks[3] = {
      name: 'signal/state',
      data: lz4Bytes,
      origSize: payload.length,
      flags: BLOCK_FLAG_COMPRESSED, // No BLOCK_FLAG_LZ4 bit!
      checksum: crc32C(payload),
    };

    const rLz4 = await WShardReader.openBuffer(
      buildShardBuffer(lz4Blocks, { compressionDefault: COMPRESS_LZ4 })
    );
    const decodedLz4 = await rLz4.getSignalFloat32('state');
    expect(decodedLz4.length).toBe(64);
    expect(decodedLz4[63]).toBeCloseTo(3.25, 5);
    await rLz4.close();
  });
});

// ============================================================
// 3. Real PushT & Derived Episode Tests (when present on disk)
// ============================================================

describe('Real PushT & PushT-derived episodes on disk', () => {
  it.runIf(fs.existsSync(PUSHT_EPISODE_PATH))(
    'opens zstd-compressed PushT episode_000000.wshard cleanly and verifies identity + provenance',
    async () => {
      const reader = await WShardReader.open(PUSHT_EPISODE_PATH);

      expect(reader.episodeMeta?.episode_id).toBe('lerobot_pusht_ep000000');
      expect(reader.episodeMeta?.env_id).toBe('lerobot/pusht');
      expect(reader.lengthT).toBe(161);
      expect(reader.provenanceMeta?.run_id).toBe('lerobot_to_wshard:lerobot/pusht');
      expect(reader.provenanceMeta?.source.repo_id).toBe('lerobot/pusht');

      const identity = await reader.verifyIdentity();
      expect(identity).toMatch(/^[0-9a-f]{64}$/);
      expect(reader.episodeIdentity).toBe(identity);

      const image = await reader.getSignal('image');
      expect(image.length).toBe(161 * 96 * 96 * 3);

      const state = await reader.getSignalFloat32_2D('state', 2);
      expect(state.length).toBe(161);

      const ctrl = await reader.getActionFloat32_2D('ctrl', 2);
      expect(ctrl.length).toBe(161);

      expect((await reader.getReward()).length).toBe(161);
      expect((await reader.getDone()).length).toBe(161);

      await reader.close();
    }
  );

  it.runIf(fs.existsSync(PUSHT_DERIVED_PATH))(
    'opens pusht-derived episode_000000.wshard with optional reward/done absent',
    async () => {
      const reader = await WShardReader.open(PUSHT_DERIVED_PATH);

      expect(reader.episodeMeta?.episode_id).toBe('lerobot_pusht_ep000000:dyn_v1');
      expect(reader.lengthT).toBe(161);
      expect(reader.hasReward()).toBe(false);
      expect(reader.hasDone()).toBe(false);
      expect(await reader.getRewardOrNull()).toBeNull();
      expect(await reader.getDoneOrNull()).toBeNull();

      const ep = await reader.toEpisode();
      expect(ep.rewards).toBeNull();
      expect(ep.terminations).toBeNull();
      expect(ep.provenance?.run_id).toBe('phase3');

      if (fs.existsSync(PUSHT_EPISODE_PATH)) {
        const srcReader = await WShardReader.open(PUSHT_EPISODE_PATH);
        expect(ep.provenance?.prev_identity).toBe(srcReader.episodeIdentity);
        await srcReader.close();
      }

      const verified = await reader.verifyIdentity();
      expect(verified).toMatch(/^[0-9a-f]{64}$/);

      const latent = await reader.getSignalFloat32_2D('latent', 32);
      expect(latent.length).toBe(161);
      const omen = await reader.getOmenFloat32_2D('latent', 'dyn_v1', 32);
      expect(omen.length).toBe(161);
      const residualRows = await reader.getResidualSign2ndDiffMultiDimUnpacked('latent', 32);
      expect(residualRows.length).toBe(161);
      expect(residualRows[0].length).toBe(32);

      await reader.close();
    }
  );
});

// ============================================================
// 4. Robotics v0.2 Metadata (overlay, events) & WVID Video Index
// ============================================================

describe('Robotics v0.2 metadata, event/* tracks, and WVID video index', () => {
  it('parses WVID v1 video index, enclosingGop, minimalGopRuns, overlay, and event/* blocks', async () => {
    // 6 frames across 2 GOPs (GOP size = 3: keyframes at 0 and 3)
    const packetSizes = [120, 40, 50, 130, 45, 55];
    const packets = packetSizes.map((sz, idx) => Buffer.alloc(sz, idx + 1));
    const bitstream = Buffer.concat(packets);

    let offset = 0;
    const wvidBytes = encodeVideoIndex(
      packetSizes.map((sz, i) => {
        const rec = {
          frameIdx: i,
          isKeyframe: i % 3 === 0,
          ptsNs: BigInt(i) * 33_333_333n,
          byteOffset: offset,
          byteLen: sz,
        };
        offset += sz;
        return rec;
      }),
      bitstream.length
    );

    const parsedIdx = parseVideoIndex(wvidBytes, bitstream.length);
    expect(parsedIdx.frameCount).toBe(6);
    expect(parsedIdx.keyframeCount).toBe(2);
    expect(parsedIdx.keyframeIndices).toEqual([0, 3]);

    // GOP 0: frames 0, 1, 2 -> keyframe 0, offset 0
    expect(parsedIdx.enclosingGop(0)).toMatchObject({
      keyframeIdx: 0,
      frameIdx: 0,
      byteOffset: 0,
      byteLen: 120,
      packetCount: 1,
    });
    expect(enclosingGop(parsedIdx, 2)).toMatchObject({
      keyframeIdx: 0,
      frameIdx: 2,
      byteOffset: 0,
      byteLen: 120 + 40 + 50,
      packetCount: 3,
    });

    // GOP 1: frames 3, 4, 5 -> keyframe 3, offset 210
    expect(parsedIdx.enclosingGop(4)).toMatchObject({
      keyframeIdx: 3,
      frameIdx: 4,
      byteOffset: 210,
      byteLen: 130 + 45,
      packetCount: 2,
    });

    const runs = parsedIdx.minimalGopRuns([5, 1, 4, 1]);
    expect(runs).toHaveLength(2);
    expect(runs[0]).toMatchObject({
      keyframeIdx: 0,
      endFrameIdx: 1,
      byteOffset: 0,
      byteLen: 160,
      targets: [1],
    });
    expect(runs[1]).toMatchObject({
      keyframeIdx: 3,
      endFrameIdx: 5,
      byteOffset: 210,
      byteLen: 230,
      targets: [4, 5],
    });

    // Embed into a full v0.2 W-SHARD buffer with meta/overlay, meta/provenance, and event/subtasks
    const parentId = 'a'.repeat(64);
    const v02Buf = buildShardBuffer(
      [
        {
          name: 'meta/wshard',
          data: Buffer.from(
            JSON.stringify({
              endianness: 'little',
              format: 'W-SHARD',
              residual_edges: 'pad',
              version: '0.2',
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'meta/episode',
          data: Buffer.from(
            JSON.stringify({
              episode_id: 'v02_video_ep',
              env_id: 'AlohaSim-v0',
              length_T: 6,
              timebase: {
                type: 'timestamps_ns',
                epoch_ns_str: '1735689600000000000',
              },
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'meta/channels',
          data: Buffer.from(
            JSON.stringify({
              channels: [
                {
                  id: 'cam_front',
                  dtype: 'u8',
                  shape: [64, 64, 3],
                  modality: 'video',
                  content_type: 'video/h264',
                  signal_block: 'signal/cam_front',
                  index_block: 'index/cam_front',
                  length: 6,
                  video: {
                    codec: 'h264',
                    pix_fmt: 'yuv420p',
                    width: 64,
                    height: 64,
                    gop_size: 3,
                    fps: 30,
                  },
                },
              ],
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'meta/overlay',
          data: Buffer.from(
            JSON.stringify({
              allow_override: false,
              overlay_kind: 'annotations',
              parent_episode_id: 'base_ep_000',
              parent_identity: parentId,
              schema: 'wshard.overlay.v1',
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'meta/provenance',
          data: Buffer.from(
            JSON.stringify({
              v: 1,
              run_id: 'v02_run',
              epoch: 2,
              first_seq: 0,
              last_seq: 5,
              start_state: '',
              end_state: '',
              prev_identity: '',
              source: { camera_rig: 'front' },
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'event/subtasks',
          data: Buffer.from(
            JSON.stringify({
              schema: 'wshard.event.v1',
              segments: [
                { start_ns: 0, end_ns: 100_000_000, label: 'reach', meta: { arm: 'left' } },
                { start_ns: 100_000_000, end_ns: 200_000_000, label: 'grasp', meta: {} },
              ],
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'index/cam_front',
          data: Buffer.from(wvidBytes),
          contentType: CONTENT_TYPE_BLOB,
        },
        {
          name: 'signal/cam_front',
          data: bitstream,
          contentType: CONTENT_TYPE_VIDEO,
        },
      ],
      { headerFlags: SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES }
    );

    const reader = await WShardReader.openBuffer(v02Buf);
    expect(reader.getEntry('signal/cam_front')?.contentType).toBe(CONTENT_TYPE_VIDEO);
    expect(reader.getEntry('index/cam_front')?.contentType).toBe(CONTENT_TYPE_BLOB);

    expect(reader.overlayMeta).toEqual({
      schema: 'wshard.overlay.v1',
      parent_identity: parentId,
      parent_episode_id: 'base_ep_000',
      overlay_kind: 'annotations',
      allow_override: false,
    });
    expect(reader.provenanceMeta?.run_id).toBe('v02_run');
    expect(reader.eventNames()).toEqual(['subtasks']);
    expect(reader.getEventTrack('subtasks')?.segments).toHaveLength(2);
    expect(reader.getEventTrack('subtasks')?.segments[0].label).toBe('reach');

    const { gop, packets: gopPkts } = await reader.getVideoGopPackets('cam_front', 4);
    expect(gop.keyframeIdx).toBe(3);
    expect(gopPkts).toHaveLength(2);
    expect(gopPkts[0].data.byteLength).toBe(130);
    expect(gopPkts[0].data[0]).toBe(4);
    expect(gopPkts[1].data.byteLength).toBe(45);
    expect(gopPkts[1].data[0]).toBe(5);

    const ep = await reader.toEpisode();
    expect(ep.overlay?.overlay_kind).toBe('annotations');
    expect(ep.events.subtasks.segments[1].label).toBe('grasp');
    expect(ep.rewards).toBeNull();
    expect(ep.terminations).toBeNull();

    await reader.close();
  });
});

// ============================================================
// 5. Malformed Input Security & Bounds Rejection Suite
// ============================================================

describe('Malformed container, crafted LZ4, and invalid WVID security suite', () => {
  it('rejects truncated headers, bad magic, bad version, bad role, and bad indexEntrySize', async () => {
    await expect(WShardReader.openBuffer(Buffer.alloc(32))).rejects.toThrow(/too short/i);

    const base = buildShardBuffer(minimalValidBlocks());

    // Bad magic
    const badMagic = Buffer.from(base);
    badMagic.write('XXXX', 0, 'ascii');
    await expect(WShardReader.openBuffer(badMagic)).rejects.toThrow(/magic/i);

    // Bad version
    const badVer = Buffer.from(base);
    badVer.writeUInt8(0x99, 4);
    await expect(WShardReader.openBuffer(badVer)).rejects.toThrow(/version/i);

    // Bad role
    const badRole = Buffer.from(base);
    badRole.writeUInt8(0x01, 5);
    await expect(WShardReader.openBuffer(badRole)).rejects.toThrow(/role/i);

    // Bad alignment
    const badAlign = Buffer.from(base);
    badAlign.writeUInt8(17, 8);
    await expect(WShardReader.openBuffer(badAlign)).rejects.toThrow(/alignment/i);

    // Bad indexEntrySize (!== 48)
    const badEntrySize = Buffer.from(base);
    badEntrySize.writeUInt16LE(32, 10);
    await expect(WShardReader.openBuffer(badEntrySize)).rejects.toThrow(/indexEntrySize/i);
  });

  it('rejects inflated entryCount and invalid section / block offsets', async () => {
    const base = buildShardBuffer(minimalValidBlocks());

    // entryCount > MAX_ENTRY_COUNT
    const hugeEntries = Buffer.from(base);
    hugeEntries.writeUInt32LE(MAX_ENTRY_COUNT + 1, 12);
    await expect(WShardReader.openBuffer(hugeEntries)).rejects.toThrow(/MAX_ENTRY_COUNT/i);

    // stringTableOffset < 64 + entryCount * 48
    const badStOff = Buffer.from(base);
    badStOff.writeBigUInt64LE(64n, 16);
    await expect(WShardReader.openBuffer(badStOff)).rejects.toThrow(/stringTableOffset/i);

    // dataSectionOffset < stringTableOffset
    const badDsOff = Buffer.from(base);
    const stOff = badDsOff.readBigUInt64LE(16);
    badDsOff.writeBigUInt64LE(stOff - 8n, 24);
    await expect(WShardReader.openBuffer(badDsOff)).rejects.toThrow(/dataSectionOffset/i);

    // Block dataOffset < dataSectionOffset (pointing inside header/index)
    const preDataBlock = Buffer.from(base);
    preDataBlock.writeBigUInt64LE(64n, SHARD_HEADER_SIZE + 16);
    await expect(WShardReader.openBuffer(preDataBlock)).rejects.toThrow(/dataOffset/i);

    // Block dataOffset + diskSize > fileSize (and uint64 max overflow)
    const oobBlock = Buffer.from(base);
    oobBlock.writeBigUInt64LE(BigInt(base.length) + 1024n, SHARD_HEADER_SIZE + 24);
    await expect(WShardReader.openBuffer(oobBlock)).rejects.toThrow(/exceeds file size/i);

    const u64OverflowBlock = Buffer.from(base);
    u64OverflowBlock.writeBigUInt64LE(0xfffffffffffffff0n, SHARD_HEADER_SIZE + 16);
    u64OverflowBlock.writeBigUInt64LE(64n, SHARD_HEADER_SIZE + 24);
    await expect(WShardReader.openBuffer(u64OverflowBlock)).rejects.toThrow(/exceeds file size/i);

    // Overlapping block data ranges between entry 0 and entry 1
    const overlapBuf = Buffer.from(base);
    const entry0Offset = overlapBuf.readBigUInt64LE(SHARD_HEADER_SIZE + 16);
    overlapBuf.writeBigUInt64LE(
      entry0Offset + 4n,
      SHARD_HEADER_SIZE + SHARD_INDEX_ENTRY_SIZE + 16
    );
    await expect(WShardReader.openBuffer(overlapBuf)).rejects.toThrow(/Overlapping block/i);
  });

  it('rejects duplicate block names, string table overflow, oversized origSize, bad CRC, and unknown dtype/shape mismatch', async () => {
    // Duplicate block names
    const dupBlocks = [
      ...minimalValidBlocks(),
      { name: 'time/ticks', data: encodeInt32([0, 1, 2, 3]) },
    ];
    const dupBuf = buildShardBuffer(dupBlocks);
    await expect(WShardReader.openBuffer(dupBuf)).rejects.toThrow(/Duplicate block name/i);

    // String table nameLen overflow
    const nameOverflow = buildShardBuffer(minimalValidBlocks());
    nameOverflow.writeUInt16LE(0xffff, SHARD_HEADER_SIZE + 12);
    await expect(WShardReader.openBuffer(nameOverflow)).rejects.toThrow(/exceeds string table/i);

    // Oversized origSize > MAX_DECOMPRESS_SIZE (1 TiB bomb)
    const bombBuf = buildShardBuffer(minimalValidBlocks());
    bombBuf.writeUInt16LE(BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD, SHARD_HEADER_SIZE + 14);
    bombBuf.writeBigUInt64LE(1n << 40n, SHARD_HEADER_SIZE + 32);
    await expect(WShardReader.openBuffer(bombBuf)).rejects.toThrow(/MAX_DECOMPRESS_SIZE/i);
    expect(MAX_DECOMPRESS_SIZE).toBe(1024 * 1024 * 1024);

    // Unknown compression flag bits (0x00ff)
    const badFlags = buildShardBuffer(minimalValidBlocks());
    badFlags.writeUInt16LE(0x00ff, SHARD_HEADER_SIZE + 14);
    await expect(WShardReader.openBuffer(badFlags)).rejects.toThrow(/Invalid flags/i);

    // Bad CRC32C bit flip
    const badCrc = buildShardBuffer(minimalValidBlocks());
    badCrc[badCrc.length - 1] ^= 0xff;
    const crcReader = await WShardReader.openBuffer(badCrc);
    await expect(crcReader.getTimeTicks()).rejects.toThrow(/Checksum mismatch/i);
    await crcReader.close();

    // Unknown dtype in meta/channels
    const badDtypeBlocks = minimalValidBlocks();
    badDtypeBlocks[2] = {
      name: 'meta/channels',
      data: Buffer.from(
        JSON.stringify({
          channels: [{ id: 'state', dtype: 'zz99', shape: [2], signal_block: 'signal/state' }],
        })
      ),
      contentType: CONTENT_TYPE_JSON,
    };
    await expect(WShardReader.openBuffer(buildShardBuffer(badDtypeBlocks))).rejects.toThrow(
      /Unknown dtype/i
    );

    // Shape product mismatch against block size (4 * 7 * 4 = 112 != 32)
    const badShapeBlocks = minimalValidBlocks();
    badShapeBlocks[2] = {
      name: 'meta/channels',
      data: Buffer.from(
        JSON.stringify({
          channels: [{ id: 'state', dtype: 'f32', shape: [7], signal_block: 'signal/state' }],
        })
      ),
      contentType: CONTENT_TYPE_JSON,
    };
    await expect(WShardReader.openBuffer(buildShardBuffer(badShapeBlocks))).rejects.toThrow(
      /origSize/i
    );
  });

  it('rejects crafted OOB and malformed LZ4 streams safely', () => {
    // 1. Match offset = 0
    const zeroOffset = Buffer.from([0x10, 0x41, 0x00, 0x00]);
    expect(() => lz4DecompressBlock(zeroOffset, 16)).toThrow(/offset/i);

    // 2. Match offset > dstPos (reads before start of output buffer)
    const beforeStartOffset = Buffer.from([0x10, 0x41, 0x05, 0x00]);
    expect(() => lz4DecompressBlock(beforeStartOffset, 16)).toThrow(/offset/i);

    // 3. Literal length exceeds remaining source bytes (token claims 8 literals, only 2 bytes left)
    const oobLiteralSrc = Buffer.from([0x80, 0x41, 0x42]);
    expect(() => lz4DecompressBlock(oobLiteralSrc, 8)).toThrow(/exceeds remaining source/i);

    // 4. Literal write overflows dstSize (token claims 6 literals into dstSize=4)
    const oobLiteralDst = Buffer.from([0x60, 1, 2, 3, 4, 5, 6]);
    expect(() => lz4DecompressBlock(oobLiteralDst, 4)).toThrow(/overflows destination/i);

    // 5. Match copy overflows dstSize (1 literal + match length 4+10=14 into dstSize=6)
    const oobMatchDst = Buffer.from([0x1a, 0x41, 0x01, 0x00]);
    expect(() => lz4DecompressBlock(oobMatchDst, 6)).toThrow(/overflows destination/i);

    // 6. Truncated 0xff literal length extension loop (no infinite loop / NaN!)
    const truncLitExt = Buffer.from([0xf0, 0xff, 0xff]);
    expect(() => lz4DecompressBlock(truncLitExt, 1024)).toThrow(/truncated literal length/i);

    // 7. Truncated 1-byte match offset at end of src
    const truncOffset = Buffer.from([0x10, 0x41, 0x01]);
    expect(() => lz4DecompressBlock(truncOffset, 8)).toThrow(/truncated match offset/i);

    // 8. Truncated 0xff match length extension loop
    const truncMatchExt = Buffer.from([0x1f, 0x41, 0x01, 0x00, 0xff]);
    expect(() => lz4DecompressBlock(truncMatchExt, 1024)).toThrow(/truncated match length/i);

    // 9. Oversized dstSize > MAX_DECOMPRESS_SIZE
    expect(() => lz4DecompressBlock(Buffer.from([0x10, 0x41]), MAX_DECOMPRESS_SIZE + 1)).toThrow(
      /out of bounds/i
    );
  });

  it('rejects malformed WVID video indices (bad magic, non-keyframe-0, overlapping offset, OOB length)', () => {
    const valid = Buffer.from(
      encodeVideoIndex(
        [
          { frameIdx: 0, isKeyframe: true, ptsNs: 0n, byteOffset: 0, byteLen: 100 },
          { frameIdx: 1, isKeyframe: false, ptsNs: 33_000_000n, byteOffset: 100, byteLen: 50 },
        ],
        150
      )
    );

    // Truncated buffer
    expect(() => parseVideoIndex(valid.subarray(0, 10))).toThrow(/too short/i);
    expect(() => parseVideoIndex(valid.subarray(0, valid.length - 4))).toThrow(/byteLength/i);

    // Bad magic
    const badMagic = Buffer.from(valid);
    badMagic.write('XXXX', 0, 'ascii');
    expect(() => parseVideoIndex(badMagic)).toThrow(/magic/i);

    // Bad version
    const badVer = Buffer.from(valid);
    badVer.writeUInt16LE(2, 4);
    expect(() => parseVideoIndex(badVer)).toThrow(/version/i);

    // Bad entry_size
    const badEntrySz = Buffer.from(valid);
    badEntrySz.writeUInt16LE(24, 6);
    expect(() => parseVideoIndex(badEntrySz)).toThrow(/entry_size/i);

    // Excessive frame_count
    const hugeFrames = Buffer.from(valid.subarray(0, 16));
    hugeFrames.writeUInt32LE(MAX_VIDEO_FRAMES + 1, 8);
    expect(() => parseVideoIndex(hugeFrames)).toThrow(/MAX_VIDEO_FRAMES/i);

    // Non-keyframe frame 0
    const nonKf0 = Buffer.from(valid);
    nonKf0.writeUInt32LE(0, 16 + 4); // clear VIDEO_FLAG_KEYFRAME on record 0
    expect(() => parseVideoIndex(nonKf0)).toThrow(/frame 0 must be a keyframe/i);

    // Reserved flag bits set on record
    const badRecFlags = Buffer.from(valid);
    badRecFlags.writeUInt32LE(VIDEO_FLAG_KEYFRAME | 0x2, 16 + 4);
    expect(() => parseVideoIndex(badRecFlags)).toThrow(/reserved flag/i);

    // Non-monotonic pts_ns
    const nonMonoPts = Buffer.from(valid);
    nonMonoPts.writeBigInt64LE(-10n, 16 + 32 + 8);
    expect(() => parseVideoIndex(nonMonoPts)).toThrow(/non-monotonic pts_ns/i);

    // Overlapping byte_offset (record 1 starts at 80 < 0 + 100)
    const overlapping = Buffer.from(valid);
    overlapping.writeBigUInt64LE(80n, 16 + 32 + 16);
    expect(() => parseVideoIndex(overlapping, 200)).toThrow(/overlapping/i);

    // Out-of-bounds packet exceeding bitstreamLen (100 + 50 > 140)
    expect(() => parseVideoIndex(valid, 140)).toThrow(/exceeds bitstream length/i);

    // Single packet > MAX_VIDEO_PACKET_BYTES
    const hugePkt = Buffer.from(valid);
    hugePkt.writeUInt32LE(MAX_VIDEO_PACKET_BYTES + 1, 16 + 32 + 24);
    expect(() => parseVideoIndex(hugePkt)).toThrow(/MAX_VIDEO_PACKET_BYTES/i);
  });

  it('rejects malformed meta/overlay and path-traversal event/* blocks', async () => {
    // Bad parent_identity in meta/overlay
    const badOverlay = buildShardBuffer(
      minimalValidBlocks([
        {
          name: 'meta/overlay',
          data: Buffer.from(
            JSON.stringify({
              schema: 'wshard.overlay.v1',
              parent_identity: 'not-64-hex',
              parent_episode_id: 'ep0',
              overlay_kind: 'qa',
              allow_override: false,
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
      ])
    );
    await expect(WShardReader.openBuffer(badOverlay)).rejects.toThrow(/parent_identity/i);

    // Path traversal in event/..
    const traversalEvent = buildShardBuffer(
      minimalValidBlocks([
        {
          name: 'event/../evil',
          data: Buffer.from(JSON.stringify({ schema: 'wshard.event.v1', segments: [] })),
          contentType: CONTENT_TYPE_JSON,
        },
      ])
    );
    await expect(WShardReader.openBuffer(traversalEvent)).rejects.toThrow(/path segment/i);
  });
});

// ============================================================
// 6. Hour 1 Adversarial Critique Regressions (P0-2, P0-4, P1-6, P1-7, P1-9d, P2-2, P2-3)
// ============================================================

describe('Hour 1 adversarial critique regressions', () => {
  it('P0-2: rejects 531-byte 16 MiB ZSTD bomb (and unknown-size / concatenated bombs) BEFORE allocating in WASM', async () => {
    await initZstd();

    // Exact 531-byte RFC 8878 ZSTD frame expanding to 16 MiB (16,777,216 B) of zeros
    const zstdBomb531 = Buffer.concat([
      Buffer.from('28b52ffd8058000000015400001000000100fbff39c002', 'hex'),
      ...Array.from({ length: 126 }, () => Buffer.from('02001000', 'hex')),
      Buffer.from('03001000', 'hex'),
    ]);
    expect(zstdBomb531.byteLength).toBe(531);

    const parsedHdr = parseZstdFrameHeader(zstdBomb531);
    expect(parsedHdr.frameContentSize).toBe(16_777_216n);
    expect(parsedHdr.singleSegment).toBe(false);

    const comp = new Compressor('zstd');
    // Warm up codec once so WASM module init pages are already resident
    const valid16 = comp.compress(Buffer.alloc(16, 7));
    expect(comp.decompress(valid16, 16)).toEqual(Buffer.alloc(16, 7));

    const memBefore = process.memoryUsage();
    for (let iter = 0; iter < 8; iter++) {
      expect(() => comp.decompress(zstdBomb531, 16)).toThrow(/size mismatch/i);
    }
    const memAfter = process.memoryUsage();
    expect(memAfter.external - memBefore.external).toBeLessThan(1024 * 1024);
    expect(memAfter.rss - memBefore.rss).toBeLessThan(1024 * 1024);

    // Also verify WShardReader rejects a Shard entry wrapping the 531B bomb with origSize=32
    const blocks = minimalValidBlocks();
    blocks[3] = {
      name: 'signal/state',
      data: zstdBomb531,
      origSize: 32,
      flags: BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD,
      checksum: 0xdeadbeef,
    };
    const bombReader = await WShardReader.openBuffer(buildShardBuffer(blocks));
    await expect(bombReader.getSignal('state')).rejects.toThrow(/size mismatch/i);
    await bombReader.close();

    // Unknown-content-size ZSTD bomb (FCS omitted) -> rejected cleanly before WASM
    const unknownSizeBomb = Buffer.concat([
      Buffer.from('28b52ffd00585400001000000100fbff39c002', 'hex'),
      ...Array.from({ length: 126 }, () => Buffer.from('02001000', 'hex')),
      Buffer.from('03001000', 'hex'),
    ]);
    expect(() => parseZstdFrameHeader(unknownSizeBomb)).toThrow(/Frame_Content_Size/i);
    expect(() => comp.decompress(unknownSizeBomb, 16)).toThrow(/Frame_Content_Size/i);

    // Concatenated multi-frame bomb (valid 16B ZSTD frame + trailing 531B 16 MiB ZSTD bomb)
    const concatBomb = Buffer.concat([valid16, zstdBomb531]);
    expect(() => parseZstdFrameHeader(concatBomb)).toThrow(/concatenated|trailing/i);
    expect(() => comp.decompress(concatBomb, 16)).toThrow(/concatenated|trailing/i);

    // Reserved bit 3 set in Frame_Header_Descriptor -> rejected
    const reservedBitFrame = Buffer.from(valid16);
    reservedBitFrame[4] |= 0x08;
    expect(() => parseZstdFrameHeader(reservedBitFrame)).toThrow(/reserved bit/i);

    // Crafted header lying FCS=16 while RLE block expands to 131072 B -> rejected before WASM
    // Header: magic (4B) + FHD=0x20 (Single_Segment=1, FCS=1B) + FCS=0x10 (16) + RLE block (last=1, type=1, size=131072 -> (131072<<3)|3 = 0x100003 LE = 03 00 10) + payload 0x00
    const lyingRleBomb = Buffer.from('28b52ffd201003001000', 'hex');
    expect(() => parseZstdFrameHeader(lyingRleBomb)).toThrow(/exceeds Frame_Content_Size/i);
  });

  it('P0-4: rejects tampered payload with zeroed entry.checksum when SHARD_FLAG_HAS_CHECKSUMS is set', async () => {
    const blocks = minimalValidBlocks();
    const tamperedState = Buffer.from(blocks[3].data);
    tamperedState[0] ^= 0xff;
    blocks[3] = {
      ...blocks[3],
      data: tamperedState,
      checksum: 0, // Attacker zeroes CRC while header still has SHARD_FLAG_HAS_CHECKSUMS
    };

    const shardBuf = buildShardBuffer(blocks, { headerFlags: SHARD_FLAG_HAS_CHECKSUMS });
    const reader = await WShardReader.openBuffer(shardBuf);
    await expect(reader.getSignal('state')).rejects.toThrow(/Checksum mismatch/i);
    await reader.close();

    // Also verify metadata block with checksum=0 & tampered bytes fails immediately on openBuffer()
    const metaTampered = minimalValidBlocks();
    metaTampered[1] = {
      ...metaTampered[1],
      checksum: 0,
    };
    await expect(
      WShardReader.openBuffer(
        buildShardBuffer(metaTampered, { headerFlags: SHARD_FLAG_HAS_CHECKSUMS })
      )
    ).rejects.toThrow(/Checksum mismatch/i);
  });

  it('P1-6: rejects non-canonical meta/identity (pretty-printed, unsorted keys, and UTF-16 vs UTF-8 key sort)', async () => {
    const baseBlocks = minimalValidBlocks();
    const entries: Record<string, string> = {};
    for (const blk of baseBlocks) {
      entries[blk.name] = sha256Hex(blk.data);
    }

    // (a) Pretty-printed meta/identity with valid leaf hashes and valid CRC32C
    const prettyIdent = Buffer.from(
      JSON.stringify({ entries, leaf: 'sha256', v: 1 }, null, 2),
      'utf-8'
    );
    const rPretty = await WShardReader.openBuffer(
      buildShardBuffer([
        ...baseBlocks,
        { name: 'meta/identity', data: prettyIdent, contentType: CONTENT_TYPE_JSON },
      ])
    );
    await expect(rPretty.verifyIdentity()).rejects.toThrow(
      'meta/identity is not canonical JSON'
    );
    await rPretty.close();

    // (b) Compact JSON with wrong top-level key order ("v" before "entries")
    const sortedEntryPairs = Object.keys(entries)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${JSON.stringify(entries[k])}`)
      .join(',');
    const wrongTopOrder = Buffer.from(
      `{"v":1,"leaf":"sha256","entries":{${sortedEntryPairs}}}`,
      'utf-8'
    );
    const rTop = await WShardReader.openBuffer(
      buildShardBuffer([
        ...baseBlocks,
        { name: 'meta/identity', data: wrongTopOrder, contentType: CONTENT_TYPE_JSON },
      ])
    );
    await expect(rTop.verifyIdentity()).rejects.toThrow(
      'meta/identity is not canonical JSON'
    );
    await rTop.close();

    // (c) UTF-16 code unit order vs UTF-8 byte order trap:
    // U+FF00 ('\uff00', UTF-8: ef bc 80) vs U+1F600 ('\ud83d\ude00', UTF-8: f0 9f 98 80).
    // In JS UTF-16 `<`, '\ud83d\ude00' < '\uff00' (0xd83d < 0xff00),
    // whereas in canonical UTF-8 byte order '\uff00' < '\ud83d\ude00' (0xef < 0xf0)!
    const keyBmpHigh = 'aux/\uff00';
    const keyAstral = 'aux/\ud83d\ude00';
    expect(keyAstral < keyBmpHigh).toBe(true); // confirms UTF-16 `<` would mis-sort!

    const unicodeBlocks: SyntheticBlockSpec[] = [
      ...baseBlocks,
      { name: keyBmpHigh, data: Buffer.from([1, 2, 3, 4]) },
      { name: keyAstral, data: Buffer.from([5, 6, 7, 8]) },
    ];
    const uniEntries: Record<string, string> = {};
    for (const blk of unicodeBlocks) {
      uniEntries[blk.name] = sha256Hex(blk.data);
    }

    // UTF-16-sorted (NON-canonical!) meta/identity -> MUST be rejected!
    const utf16SortedKeys = Object.keys(uniEntries).sort();
    const utf16Ident = Buffer.from(
      `{"entries":{${utf16SortedKeys.map((k) => `"${k}":"${uniEntries[k]}"`).join(',')}},"leaf":"sha256","v":1}`,
      'utf-8'
    );
    const rUtf16 = await WShardReader.openBuffer(
      buildShardBuffer([
        ...unicodeBlocks,
        { name: 'meta/identity', data: utf16Ident, contentType: CONTENT_TYPE_JSON },
      ])
    );
    await expect(rUtf16.verifyIdentity()).rejects.toThrow(
      'meta/identity is not canonical JSON'
    );
    await rUtf16.close();

    // UTF-8 byte-sorted (canonical!) meta/identity -> MUST pass!
    const utf8SortedKeys = Object.keys(uniEntries).sort((a, b) =>
      Buffer.compare(Buffer.from(a, 'utf-8'), Buffer.from(b, 'utf-8'))
    );
    const utf8Ident = Buffer.from(
      `{"entries":{${utf8SortedKeys.map((k) => `"${k}":"${uniEntries[k]}"`).join(',')}},"leaf":"sha256","v":1}`,
      'utf-8'
    );
    const rUtf8 = await WShardReader.openBuffer(
      buildShardBuffer([
        ...unicodeBlocks,
        { name: 'meta/identity', data: utf8Ident, contentType: CONTENT_TYPE_JSON },
      ])
    );
    expect(await rUtf8.verifyIdentity()).toBe(sha256Hex(utf8Ident));
    await rUtf8.close();
  });

  it('P1-7: supports BLOCK_TRUNCATION accessors + Episode.truncations and opens >1 GiB uncompressed video shards cleanly', async () => {
    expect(BLOCK_TRUNCATION).toBe('truncation');

    // 1. Shard without truncation -> null
    const rNoTrunc = await WShardReader.openBuffer(buildShardBuffer(minimalValidBlocks()));
    expect(rNoTrunc.hasTruncation()).toBe(false);
    expect(await rNoTrunc.getTruncationOrNull()).toBeNull();
    expect((await rNoTrunc.toEpisode()).truncations).toBeNull();
    await rNoTrunc.close();

    // 2. Shard with truncation -> decoded boolean[]
    const rTrunc = await WShardReader.openBuffer(
      buildShardBuffer(
        minimalValidBlocks([
          {
            name: BLOCK_TRUNCATION,
            data: encodeBool([false, false, true, false]),
          },
        ])
      )
    );
    expect(rTrunc.hasTruncation()).toBe(true);
    expect(await rTrunc.getTruncation()).toEqual([false, false, true, false]);
    expect(await rTrunc.getTruncationOrNull()).toEqual([false, false, true, false]);
    expect((await rTrunc.toEpisode()).truncations).toEqual([false, false, true, false]);
    await rTrunc.close();

    // 3. Sparse >1 GiB (1.1 GiB) uncompressed ContentTypeVideo block opens and seeks via getVideoPacketRange / getVideoGopPackets
    const tmpPath = path.join(
      os.tmpdir(),
      `wshard-large-video-${process.pid}-${Date.now()}.wshard`
    );
    const videoOrigSize = 1_100_000_000n; // > MAX_DECOMPRESS_SIZE (1 GiB)
    const pkt0 = Buffer.alloc(32, 0xaa);
    const pkt1 = Buffer.alloc(24, 0xbb);
    const wvid = Buffer.from(
      encodeVideoIndex([
        { frameIdx: 0, isKeyframe: true, ptsNs: 0n, byteOffset: 0n, byteLen: pkt0.length },
        {
          frameIdx: 1,
          isKeyframe: false,
          ptsNs: 33_333_333n,
          byteOffset: BigInt(pkt0.length),
          byteLen: pkt1.length,
        },
      ])
    );

    const metaWshard = Buffer.from(
      JSON.stringify({ endianness: 'little', format: 'W-SHARD', version: '0.2' }),
      'utf-8'
    );
    const metaEp = Buffer.from(
      JSON.stringify({
        episode_id: 'large_video_ep',
        length_T: 2,
        timebase: { type: 'ticks', tick_hz: 30, dt_ns: 33333333 },
      }),
      'utf-8'
    );
    const metaCh = Buffer.from(
      JSON.stringify({
        channels: [
          {
            id: 'cam_front',
            dtype: 'u8',
            shape: [1080, 1920, 3],
            modality: 'video',
            content_type: 'video/h264',
            signal_block: 'signal/cam_front',
            index_block: 'index/cam_front',
            length: 2,
            video: {
              codec: 'h264',
              pix_fmt: 'yuv420p',
              width: 1920,
              height: 1080,
              gop_size: 30,
              fps: 30,
            },
          },
        ],
      }),
      'utf-8'
    );

    const smallBlocks = [
      { name: 'meta/wshard', data: metaWshard, ct: CONTENT_TYPE_JSON },
      { name: 'meta/episode', data: metaEp, ct: CONTENT_TYPE_JSON },
      { name: 'meta/channels', data: metaCh, ct: CONTENT_TYPE_JSON },
      { name: 'index/cam_front', data: wvid, ct: CONTENT_TYPE_BLOB },
    ];
    const allNames = [...smallBlocks.map((b) => b.name), 'signal/cam_front'];
    const nameBufs = allNames.map((n) => Buffer.from(n, 'utf-8'));
    const entryCount = allNames.length;
    const stringTableOffset = SHARD_HEADER_SIZE + entryCount * SHARD_INDEX_ENTRY_SIZE;
    const stringTable = Buffer.concat(nameBufs);
    const align64 = (n: number) => (n % 64 === 0 ? n : n + (64 - (n % 64)));
    const dataSectionOffset = align64(stringTableOffset + stringTable.length);

    let curOff = dataSectionOffset;
    let nameOff = 0;
    const indexEntries: IndexEntry[] = [];
    const prefixChunks: Buffer[] = [];

    for (let i = 0; i < smallBlocks.length; i++) {
      curOff = align64(curOff);
      const b = smallBlocks[i];
      indexEntries.push({
        nameHash: nameHash64(b.name),
        nameOffset: nameOff,
        nameLen: nameBufs[i].length,
        flags: 0,
        dataOffset: BigInt(curOff),
        diskSize: BigInt(b.data.length),
        origSize: BigInt(b.data.length),
        checksum: crc32C(b.data),
        contentType: b.ct,
        name: b.name,
      });
      nameOff += nameBufs[i].length;
      curOff += b.data.length;
    }

    const videoOffset = BigInt(align64(curOff));
    indexEntries.push({
      nameHash: nameHash64('signal/cam_front'),
      nameOffset: nameOff,
      nameLen: nameBufs[nameBufs.length - 1].length,
      flags: 0,
      dataOffset: videoOffset,
      diskSize: videoOrigSize,
      origSize: videoOrigSize,
      checksum: 0,
      contentType: CONTENT_TYPE_VIDEO,
      name: 'signal/cam_front',
    });

    const totalFileSize = videoOffset + videoOrigSize;
    const hdr = createShardHeader();
    hdr.alignment = 64;
    hdr.flags = SHARD_FLAG_HAS_CONTENT_TYPES;
    hdr.entryCount = entryCount;
    hdr.stringTableOffset = BigInt(stringTableOffset);
    hdr.dataSectionOffset = BigInt(dataSectionOffset);
    hdr.totalFileSize = totalFileSize;

    prefixChunks.push(serializeHeader(hdr));
    prefixChunks.push(Buffer.concat(indexEntries.map((e) => serializeIndexEntry(e))));
    prefixChunks.push(stringTable);

    const fd = fs.openSync(tmpPath, 'w');
    try {
      const prefix = Buffer.concat(prefixChunks);
      fs.writeSync(fd, prefix, 0, prefix.length, 0);
      for (let i = 0; i < smallBlocks.length; i++) {
        const d = smallBlocks[i].data;
        fs.writeSync(fd, d, 0, d.length, Number(indexEntries[i].dataOffset));
      }
      // Write pkt0 + pkt1 at start of >1 GiB video block and sparse-truncate total file size
      const firstGop = Buffer.concat([pkt0, pkt1]);
      fs.writeSync(fd, firstGop, 0, firstGop.length, Number(videoOffset));
      fs.ftruncateSync(fd, Number(totalFileSize));
    } finally {
      fs.closeSync(fd);
    }

    try {
      const vReader = await WShardReader.open(tmpPath);
      expect(vReader.getEntry('signal/cam_front')?.origSize).toBe(videoOrigSize);

      const { gop, packets } = await vReader.getVideoGopPackets('cam_front', 1);
      expect(gop.byteLen).toBe(pkt0.length + pkt1.length);
      expect(Buffer.from(packets[0].data)).toEqual(pkt0);
      expect(Buffer.from(packets[1].data)).toEqual(pkt1);

      // Full-block readBlock() MUST still fail closed at MAX_DECOMPRESS_SIZE
      await expect(vReader.readBlock('signal/cam_front')).rejects.toThrow(
        /MAX_DECOMPRESS_SIZE/i
      );
      await vReader.close();
    } finally {
      fs.unlinkSync(tmpPath);
    }
  });

  it('P1-9d: rejects WVID GOP gap amplification (two 16B packets separated by a 500 MB gap)', () => {
    expect(MAX_VIDEO_PACKET_GAP_BYTES).toBe(64);
    expect(MAX_VIDEO_GOP_BYTES).toBe(256 * 1024 * 1024);

    // Build raw WVID buffer: record 0 = [0, 16) keyframe, record 1 = [500_000_000, 500_000_016)
    const gap500MB = Buffer.alloc(16 + 2 * 32);
    gap500MB.write('WVID', 0, 'ascii');
    gap500MB.writeUInt16LE(1, 4);  // version
    gap500MB.writeUInt16LE(32, 6); // entry_size
    gap500MB.writeUInt32LE(2, 8);  // frame_count
    // Record 0: frame 0, keyframe, pts 0, offset 0, len 16
    gap500MB.writeUInt32LE(0, 16);
    gap500MB.writeUInt32LE(VIDEO_FLAG_KEYFRAME, 16 + 4);
    gap500MB.writeBigInt64LE(0n, 16 + 8);
    gap500MB.writeBigUint64LE(0n, 16 + 16);
    gap500MB.writeUInt32LE(16, 16 + 24);
    // Record 1: frame 1, P-frame, pts 33ms, offset 500_000_000, len 16
    gap500MB.writeUInt32LE(1, 48);
    gap500MB.writeUInt32LE(0, 48 + 4);
    gap500MB.writeBigInt64LE(33_000_000n, 48 + 8);
    gap500MB.writeBigUint64LE(500_000_000n, 48 + 16);
    gap500MB.writeUInt32LE(16, 48 + 24);

    expect(() => parseVideoIndex(gap500MB)).toThrow(/MAX_VIDEO_PACKET_GAP_BYTES/i);
    expect(() =>
      encodeVideoIndex([
        { frameIdx: 0, isKeyframe: true, ptsNs: 0n, byteOffset: 0, byteLen: 16 },
        { frameIdx: 1, isKeyframe: false, ptsNs: 33_000_000n, byteOffset: 500_000_000, byteLen: 16 },
      ])
    ).toThrow(/MAX_VIDEO_PACKET_GAP_BYTES/i);

    // Direct enclosingGop / minimalGopRuns calls on synthetic structs also fail closed
    const syntheticEntries: VideoFrameEntry[] = [
      {
        frameIdx: 0,
        flags: VIDEO_FLAG_KEYFRAME,
        isKeyframe: true,
        ptsNs: 0n,
        byteOffset: 0,
        byteOffsetBigInt: 0n,
        byteLen: 16,
      },
      {
        frameIdx: 1,
        flags: 0,
        isKeyframe: false,
        ptsNs: 33_000_000n,
        byteOffset: 500_000_000,
        byteOffsetBigInt: 500_000_000n,
        byteLen: 16,
      },
    ];
    expect(() =>
      enclosingGop({ entries: syntheticEntries, keyframeIndices: [0] }, 1)
    ).toThrow(/MAX_VIDEO_PACKET_GAP_BYTES/i);
    expect(() =>
      minimalGopRuns({ entries: syntheticEntries, keyframeIndices: [0] }, [1])
    ).toThrow(/MAX_VIDEO_PACKET_GAP_BYTES/i);

    // Valid <=64B alignment padding (e.g. 48B gap to 64B boundary) still succeeds
    const padded = encodeVideoIndex([
      { frameIdx: 0, isKeyframe: true, ptsNs: 0n, byteOffset: 0, byteLen: 16 },
      { frameIdx: 1, isKeyframe: false, ptsNs: 33_000_000n, byteOffset: 64, byteLen: 16 },
    ]);
    expect(parseVideoIndex(padded).enclosingGop(1).byteLen).toBe(80);
  });

  it('P2-2 & P2-3: lz4CompressBlock roundtrips incompressible inputs cleanly and package.json omits fflate', () => {
    for (const len of [0, 1, 4, 15, 16, 64, 256, 4096]) {
      const incomp = Buffer.alloc(len);
      // Multiplicative PRNG sequence with no 4-byte repeats in small buffers
      let state = 0x12345679;
      for (let i = 0; i < len; i++) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        incomp[i] = (state >>> 24) & 0xff;
      }

      const compressed = lz4CompressBlock(incomp);
      if (len > 0) {
        // Must NEVER silently return raw uncompressed bytes
        expect(compressed.equals(incomp)).toBe(false);
      }
      const roundtrip = lz4DecompressBlock(compressed, len);
      expect(roundtrip).toEqual(incomp);
    }

    const pkgJson = JSON.parse(
      fs.readFileSync(path.resolve(__dirname, '..', 'package.json'), 'utf-8')
    ) as { dependencies?: Record<string, string> };
    expect(pkgJson.dependencies?.fflate).toBeUndefined();
  });

  it('Hour 2 P0-1: rejects non-numeric/XSS video.fps, sampling_rate_hz, invalid video.codec, and compressed video blocks', async () => {
    const xssPayload = '<img src=x onerror=alert(1)>';
    const wvid = Buffer.from(
      encodeVideoIndex([
        { frameIdx: 0, isKeyframe: true, ptsNs: 0n, byteOffset: 0, byteLen: 8 },
      ])
    );
    const bitstream = Buffer.from([0, 0, 0, 1, 0x65, 1, 2, 3]);

    const makeBuf = (
      chEntry: Record<string, unknown>,
      sigOpts: { flags?: number; diskData?: Buffer } = {}
    ) =>
      buildShardBuffer(
        [
          {
            name: 'meta/wshard',
            data: Buffer.from(
              JSON.stringify({ endianness: 'little', format: 'W-SHARD', residual_edges: 'pad', version: '0.2' })
            ),
            contentType: CONTENT_TYPE_JSON,
          },
          {
            name: 'meta/episode',
            data: Buffer.from(JSON.stringify({ episode_id: 'xss_test', env_id: 'test', length_T: 1 })),
            contentType: CONTENT_TYPE_JSON,
          },
          {
            name: 'meta/channels',
            data: Buffer.from(JSON.stringify({ channels: [chEntry] })),
            contentType: CONTENT_TYPE_JSON,
          },
          {
            name: 'index/cam',
            data: wvid,
            contentType: CONTENT_TYPE_BLOB,
          },
          {
            name: 'signal/cam',
            data: bitstream,
            diskData: sigOpts.diskData,
            flags: sigOpts.flags,
            contentType: CONTENT_TYPE_VIDEO,
          },
        ],
        { headerFlags: SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES }
      );

    // 1. XSS string in video.fps -> rejected
    const badFps = makeBuf({
      id: 'cam',
      dtype: 'u8',
      shape: [8, 8, 3],
      modality: 'video',
      content_type: 'video/h264',
      signal_block: 'signal/cam',
      index_block: 'index/cam',
      length: 1,
      video: { codec: 'h264', pix_fmt: 'yuv420p', width: 8, height: 8, gop_size: 1, fps: xssPayload },
    });
    await expect(WShardReader.openBuffer(badFps)).rejects.toThrow(/video\.fps/i);

    // 2. XSS string in sampling_rate_hz -> rejected
    const badRate = makeBuf({
      id: 'cam',
      dtype: 'u8',
      shape: [8, 8, 3],
      modality: 'video',
      content_type: 'video/h264',
      signal_block: 'signal/cam',
      index_block: 'index/cam',
      length: 1,
      sampling_rate_hz: xssPayload,
      video: { codec: 'h264', pix_fmt: 'yuv420p', width: 8, height: 8, gop_size: 1, fps: 30 },
    });
    await expect(WShardReader.openBuffer(badRate)).rejects.toThrow(/sampling_rate_hz/i);

    // 3. Invalid / non-string video.codec -> rejected
    const badCodec = makeBuf({
      id: 'cam',
      dtype: 'u8',
      shape: [8, 8, 3],
      modality: 'video',
      content_type: 'video/h264',
      signal_block: 'signal/cam',
      index_block: 'index/cam',
      length: 1,
      video: { codec: 12345, pix_fmt: 'yuv420p', width: 8, height: 8, gop_size: 1, fps: 30 },
    });
    await expect(WShardReader.openBuffer(badCodec)).rejects.toThrow(/video\.codec/i);

    // 4. Spec §1.1: compressed ContentTypeVideo block -> rejected
    const compVideo = makeBuf(
      {
        id: 'cam',
        dtype: 'u8',
        shape: [8, 8, 3],
        modality: 'video',
        content_type: 'video/h264',
        signal_block: 'signal/cam',
        index_block: 'index/cam',
        length: 1,
        video: { codec: 'h264', pix_fmt: 'yuv420p', width: 8, height: 8, gop_size: 1, fps: 30 },
      },
      {
        flags: BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_LZ4,
        diskData: lz4CompressBlock(bitstream),
      }
    );
    await expect(WShardReader.openBuffer(compVideo)).rejects.toThrow(/uncompressed|compressed/i);
  });
});
