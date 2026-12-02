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
  lz4DecompressBlock,
  unpackResidualBits,
  parseVideoIndex,
  encodeVideoIndex,
  enclosingGop,
  type DType,
  type IndexEntry,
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
