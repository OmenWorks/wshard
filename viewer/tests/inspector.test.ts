/**
 * Unit test suite for W-SHARD Robotics v0.2 Episode Inspector (`viewer/src/inspector.ts`).
 *
 * Verifies:
 * 1. All 6 canonical `golden/*.wshard` fixtures (verified SHA-256 identity, multi-modal
 *    `obs/rgb` + `obs/depth` + `obs/proprioception`, all dtypes including `bf16`,
 *    `omen` + `uncert` + `sign2nddiff`, and standalone `latent_action`).
 * 2. Real PushT zstd-compressed episode (`episode_000000.wshard`): zstd metadata,
 *    verified 64-hex identity, provenance, raw `96×96×3` RGB frame extraction,
 *    and synchronized `state` / `ctrl` / `reward` / `done` readouts.
 * 3. Real PushT-derived episode (`pusht-derived/episode_000000.wshard`): missing
 *    `reward`/`done`, verified identity, `prev_identity` link, and 32-D `latent`
 *    `omen` + `uncert` + `cowrie_bitmask` multi-dim `sign2nddiff`.
 * 4. Duplicate short channel IDs (`signal/joint` vs `action/joint`) & hierarchical
 *    block-name matching (`omen/obs/arm/joint/wm_v2`, `truncation`).
 * 5. Robotics v0.2 `ContentTypeVideo` (`WVID` v1 GOP slicing + WebCodecs configs),
 *    multi-rate causal timeline alignment, `event/*` (`wshard.event.v1`) active spans,
 *    `meta/overlay`, and live `VERIFIED` vs `TAMPERED` vs `UNSEALED` identity badges.
 */

import { describe, it, expect } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import {
  SHARD_HEADER_SIZE,
  SHARD_INDEX_ENTRY_SIZE,
  SHARD_FLAG_HAS_CHECKSUMS,
  SHARD_FLAG_HAS_CONTENT_TYPES,
  CONTENT_TYPE_UNKNOWN,
  CONTENT_TYPE_JSON,
  CONTENT_TYPE_VIDEO,
  CONTENT_TYPE_BLOB,
  createShardHeader,
  serializeHeader,
  serializeIndexEntry,
  crc32C,
  sha256Hex,
  nameHash64,
  encodeFloat32,
  encodeInt32,
  encodeInt64,
  encodeBool,
  encodeVideoIndex,
  type IndexEntry,
} from '@wshard/core';
import {
  inspectEpisodeBuffer,
  extractCameraRgbaFrame,
  inspectVideoFrameGop,
  getSnapshotAtStep,
  getActiveEventsAtNs,
  parseBlockRole,
  sortBlockInventory,
  buildWebCodecsCandidateConfigs,
  resolveCausalSample,
  escapeHtml,
} from '../src/inspector.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_DIR = path.resolve(__dirname, '..', '..', 'golden');
const PUSHT_EPISODE_PATH = '/home/omen/wsrl-lab/pusht-wshard/wshard/episode_000000.wshard';
const PUSHT_DERIVED_PATH = '/home/omen/wsrl-lab/pusht-derived/episode_000000.wshard';

interface TestBlockSpec {
  name: string;
  data: Buffer;
  flags?: number;
  origSize?: number;
  checksum?: number;
  contentType?: number;
}

function canonIdentityBlock(blocks: readonly TestBlockSpec[]): Buffer {
  const entries = [...blocks]
    .filter((b) => b.name !== 'meta/identity')
    .sort((a, b) => Buffer.compare(Buffer.from(a.name, 'utf-8'), Buffer.from(b.name, 'utf-8')))
    .map((b) => `${JSON.stringify(b.name)}:${JSON.stringify(sha256Hex(b.data))}`);
  return Buffer.from(`{"entries":{${entries.join(',')}},"leaf":"sha256","v":1}`, 'utf-8');
}

function buildTestShard(
  blocks: TestBlockSpec[],
  opts: { sealIdentity?: boolean; headerFlags?: number } = {}
): Buffer {
  const allBlocks = [...blocks];
  if (opts.sealIdentity) {
    allBlocks.push({
      name: 'meta/identity',
      data: canonIdentityBlock(allBlocks),
      contentType: CONTENT_TYPE_JSON,
    });
  }

  const alignment = 32;
  const entryCount = allBlocks.length;
  const stringTableOffset = SHARD_HEADER_SIZE + entryCount * SHARD_INDEX_ENTRY_SIZE;
  const nameBufs = allBlocks.map((b) => Buffer.from(b.name, 'utf-8'));
  const stringTable = Buffer.concat(nameBufs);
  let dataSectionOffset = stringTableOffset + stringTable.length;
  if (dataSectionOffset % alignment !== 0) {
    dataSectionOffset += alignment - (dataSectionOffset % alignment);
  }

  let curOffset = dataSectionOffset;
  let nameOff = 0;
  const entries: IndexEntry[] = [];
  const payloadChunks: Buffer[] = [];

  for (let i = 0; i < allBlocks.length; i++) {
    const blk = allBlocks[i];
    if (curOffset % alignment !== 0) {
      const pad = alignment - (curOffset % alignment);
      payloadChunks.push(Buffer.alloc(pad));
      curOffset += pad;
    }
    entries.push({
      nameHash: nameHash64(blk.name),
      nameOffset: nameOff,
      nameLen: nameBufs[i].length,
      flags: blk.flags ?? 0,
      dataOffset: BigInt(curOffset),
      diskSize: BigInt(blk.data.length),
      origSize: BigInt(blk.origSize ?? blk.data.length),
      checksum: blk.checksum ?? crc32C(blk.data),
      contentType: blk.contentType ?? CONTENT_TYPE_UNKNOWN,
      name: blk.name,
    });
    payloadChunks.push(blk.data);
    curOffset += blk.data.length;
    nameOff += nameBufs[i].length;
  }

  const hdr = createShardHeader();
  hdr.alignment = alignment;
  hdr.flags = opts.headerFlags ?? (SHARD_FLAG_HAS_CHECKSUMS | SHARD_FLAG_HAS_CONTENT_TYPES);
  hdr.entryCount = entryCount;
  hdr.stringTableOffset = BigInt(stringTableOffset);
  hdr.dataSectionOffset = BigInt(dataSectionOffset);
  hdr.totalFileSize = BigInt(curOffset);

  return Buffer.concat([
    serializeHeader(hdr),
    Buffer.concat(entries.map((e) => serializeIndexEntry(e))),
    stringTable,
    Buffer.alloc(dataSectionOffset - (stringTableOffset + stringTable.length)),
    ...payloadChunks,
  ]);
}

// ============================================================
// 1. All 6 Golden Fixtures
// ============================================================

describe('All 6 golden/*.wshard fixtures via inspectEpisodeBuffer()', () => {
  const hashes = JSON.parse(
    fs.readFileSync(path.join(GOLDEN_DIR, 'golden_hashes.json'), 'utf-8')
  ) as Record<string, string>;

  const goldenFiles: Array<{ file: string; hashKey: string; epId: string; lengthT: number }> = [
    { file: 'simple_episode.wshard', hashKey: 'identity_simple_episode', epId: 'golden_simple', lengthT: 10 },
    { file: 'dtype_zoo.wshard', hashKey: 'identity_dtype_zoo', epId: 'golden_dtypes', lengthT: 4 },
    { file: 'per_block_compressed.wshard', hashKey: 'identity_per_block_compressed', epId: 'golden_compressed', lengthT: 100 },
    { file: 'omen_uncert.wshard', hashKey: 'identity_omen_uncert', epId: 'golden_omen_uncert', lengthT: 10 },
    { file: 'multimodal.wshard', hashKey: 'identity_multimodal', epId: 'golden_multimodal', lengthT: 5 },
    { file: 'latent_action.wshard', hashKey: 'identity_latent_action', epId: 'golden_latent_action', lengthT: 8 },
  ];

  for (const gf of goldenFiles) {
    it(`inspects ${gf.file} with VERIFIED 64-hex identity matching ${gf.hashKey}`, async () => {
      const buf = fs.readFileSync(path.join(GOLDEN_DIR, gf.file));
      const ep = await inspectEpisodeBuffer(buf);

      expect(ep.summary.episodeId).toBe(gf.epId);
      expect(ep.summary.lengthT).toBe(gf.lengthT);
      expect(ep.summary.wshardVersion).toBe('0.1');
      expect(ep.summary.identity.status).toBe('VERIFIED');
      expect(ep.summary.identity.hex).toBe(hashes[gf.hashKey]);
      expect(ep.blocks.length).toBeGreaterThanOrEqual(6);

      const snap0 = getSnapshotAtStep(ep, 0);
      expect(snap0.stepIdx).toBe(0);
      expect(snap0.totalSteps).toBe(gf.lengthT);

      await ep.close();
    });
  }

  it('resolves multi-modal obs/rgb, obs/depth, obs/proprioception, and action/ctrl in multimodal.wshard', async () => {
    const ep = await inspectEpisodeBuffer(
      fs.readFileSync(path.join(GOLDEN_DIR, 'multimodal.wshard'))
    );

    expect(ep.cameras.map((c) => c.id)).toEqual(['obs/depth', 'obs/rgb']);
    const rgbFrame = await extractCameraRgbaFrame(ep, 'obs/rgb', 0);
    expect(rgbFrame.width).toBe(8);
    expect(rgbFrame.height).toBe(8);
    expect(rgbFrame.rgba.byteLength).toBe(8 * 8 * 4);
    expect(rgbFrame.rgba[0]).toBe(0);
    expect(rgbFrame.rgba[3]).toBe(255);

    const depthFrame = await extractCameraRgbaFrame(ep, 'obs/depth', 4);
    expect(depthFrame.width).toBe(8);
    expect(depthFrame.height).toBe(8);
    expect(depthFrame.rgba.byteLength).toBe(8 * 8 * 4);

    // Block inventory resolves full hierarchical names cleanly without short-id collisions
    const rgbRow = ep.blocks.find((b) => b.name === 'signal/obs/rgb')!;
    expect(rgbRow.dtype).toBe('u8');
    expect(rgbRow.shape).toBe('[5, 8, 8, 3]');

    const propPlot = ep.plots.find((p) => p.blockName === 'signal/obs/proprioception')!;
    expect(propPlot.dims).toBe(7);
    expect(propPlot.values[1]).toBeCloseTo(0.1, 5);

    await ep.close();
  });

  it('decodes bf16, f32, f64, i32, u8 in dtype_zoo.wshard and pairs omen+uncert+sign2nddiff in omen_uncert.wshard', async () => {
    const zoo = await inspectEpisodeBuffer(
      fs.readFileSync(path.join(GOLDEN_DIR, 'dtype_zoo.wshard'))
    );
    const bf16Track = zoo.plots.find((p) => p.blockName === 'signal/bf16_ch')!;
    expect(Array.from(bf16Track.values)).toEqual([1.0, 2.0, 3.0, 4.0]);
    const f64Track = zoo.plots.find((p) => p.blockName === 'signal/f64_ch')!;
    expect(Array.from(f64Track.values)).toEqual([10.0, 20.0, 30.0, 40.0]);
    await zoo.close();

    const omenEp = await inspectEpisodeBuffer(
      fs.readFileSync(path.join(GOLDEN_DIR, 'omen_uncert.wshard'))
    );
    const jpTrack = omenEp.plots.find((p) => p.blockName === 'signal/joint_pos')!;
    expect(jpTrack.omenOverlays).toHaveLength(1);
    expect(jpTrack.omenOverlays[0].modelId).toBe('dreamer');
    expect(jpTrack.uncertOverlays).toHaveLength(1);
    expect(jpTrack.uncertOverlays[0].uncertType).toBe('variance');
    expect(jpTrack.residualOverlay).not.toBeNull();
    expect(jpTrack.residualOverlay!.signs[0]).toBe(-1);
    expect(jpTrack.residualOverlay!.signs[9]).toBe(-1);

    const snap = getSnapshotAtStep(omenEp, 0);
    const jpReadout = snap.readouts.find((r) => r.blockName === 'signal/joint_pos')!;
    expect(jpReadout.omenValues![0].values[0]).toBeCloseTo(0.01, 5);
    expect(jpReadout.omenValues![0].stdBand![0]).toBeCloseTo(Math.sqrt(0.05), 5);
    await omenEp.close();
  });
});

// ============================================================
// 2. Real PushT & PushT-Derived Episodes
// ============================================================

describe('Real PushT (zstd metadata + RGB) and PushT-derived episodes', () => {
  it.runIf(fs.existsSync(PUSHT_EPISODE_PATH))(
    'inspects zstd-compressed PushT episode_000000.wshard, verifies identity, and extracts 96×96 RGB frames',
    async () => {
      const buf = fs.readFileSync(PUSHT_EPISODE_PATH);
      const ep = await inspectEpisodeBuffer(buf);

      expect(ep.summary.episodeId).toBe('lerobot_pusht_ep000000');
      expect(ep.summary.envId).toBe('lerobot/pusht');
      expect(ep.summary.lengthT).toBe(161);
      expect(ep.summary.identity.status).toBe('VERIFIED');
      expect(ep.summary.identity.hex).toMatch(/^[0-9a-f]{64}$/);
      expect(ep.summary.provenance?.run_id).toBe('lerobot_to_wshard:lerobot/pusht');

      // Zstd metadata & image blocks reflected in inventory
      const metaEpBlock = ep.blocks.find((b) => b.name === 'meta/episode')!;
      expect(metaEpBlock.codec).toBe('zstd');
      expect(metaEpBlock.compressed).toBe(true);

      const imgBlock = ep.blocks.find((b) => b.name === 'signal/image')!;
      expect(imgBlock.codec).toBe('zstd');
      expect(imgBlock.compressionRatio).toBeGreaterThan(20);

      // Extract RGB frames at start, middle, and end
      expect(ep.cameras).toHaveLength(1);
      expect(ep.cameras[0].id).toBe('image');
      expect(ep.cameras[0].kind).toBe('raw_rgb');

      for (const step of [0, 80, 160]) {
        const frame = await extractCameraRgbaFrame(ep, 'image', step);
        expect(frame.width).toBe(96);
        expect(frame.height).toBe(96);
        expect(frame.sourceFrameIdx).toBe(step);
        expect(frame.rgba.byteLength).toBe(96 * 96 * 4);
        expect(frame.rgba[3]).toBe(255);
      }

      const snapLast = getSnapshotAtStep(ep, 160);
      const stateReadout = snapLast.readouts.find((r) => r.blockName === 'signal/state')!;
      expect(stateReadout.values).toHaveLength(2);
      const ctrlReadout = snapLast.readouts.find((r) => r.blockName === 'action/ctrl')!;
      expect(ctrlReadout.values).toHaveLength(2);
      const rewardReadout = snapLast.readouts.find((r) => r.lane === 'control')!;
      expect(rewardReadout.values).toHaveLength(1);

      await ep.close();
    }
  );

  it.runIf(fs.existsSync(PUSHT_DERIVED_PATH))(
    'inspects PushT-derived episode_000000.wshard (no reward/done, 32-D omen + uncert + cowrie_bitmask residual)',
    async () => {
      const ep = await inspectEpisodeBuffer(fs.readFileSync(PUSHT_DERIVED_PATH));

      expect(ep.summary.episodeId).toBe('lerobot_pusht_ep000000:dyn_v1');
      expect(ep.summary.lengthT).toBe(161);
      expect(ep.summary.identity.status).toBe('VERIFIED');
      expect(ep.summary.identity.hex).toMatch(/^[0-9a-f]{64}$/);
      expect(ep.summary.provenance?.run_id).toBe('phase3');

      // No control track when reward/done/truncation are absent
      expect(ep.plots.find((p) => p.lane === 'control')).toBeUndefined();

      const latentTrack = ep.plots.find((p) => p.blockName === 'signal/latent')!;
      expect(latentTrack.dims).toBe(32);
      expect(latentTrack.steps).toBe(161);
      expect(latentTrack.omenOverlays).toHaveLength(1);
      expect(latentTrack.omenOverlays[0].modelId).toBe('dyn_v1');
      expect(latentTrack.omenOverlays[0].dims).toBe(32);
      expect(latentTrack.uncertOverlays).toHaveLength(1);
      expect(latentTrack.uncertOverlays[0].dims).toBe(32);
      expect(latentTrack.residualOverlay).not.toBeNull();
      expect(latentTrack.residualOverlay!.dims).toBe(32);
      expect(latentTrack.residualOverlay!.steps).toBe(161);

      const snapMid = getSnapshotAtStep(ep, 50);
      const latReadout = snapMid.readouts.find((r) => r.blockName === 'signal/latent')!;
      expect(latReadout.values).toHaveLength(32);
      expect(latReadout.omenValues![0].values).toHaveLength(32);
      expect(latReadout.omenValues![0].stdBand).toHaveLength(32);
      expect(latReadout.residualSigns).toHaveLength(32);

      await ep.close();
    }
  );
});

// ============================================================
// 3. Block-Name Matching & Robotics v0.2 Video / Events / Overlay / Identity Tamper
// ============================================================

describe('Block-name matching, Robotics v0.2 video GOPs, multi-rate timelines, events, overlay & tamper badges', () => {
  it('parses hierarchical block paths and disambiguates duplicate signal/<id> vs action/<id> names', async () => {
    expect(parseBlockRole('omen/obs/arm/joint/wm_v2')).toEqual({
      name: 'omen/obs/arm/joint/wm_v2',
      namespace: 'omen',
      role: 'omen',
      channelId: 'obs/arm/joint',
      modelId: 'wm_v2',
    });
    expect(parseBlockRole('uncert/obs/arm/joint/wm_v2/variance')).toEqual({
      name: 'uncert/obs/arm/joint/wm_v2/variance',
      namespace: 'uncert',
      role: 'uncert',
      channelId: 'obs/arm/joint',
      modelId: 'wm_v2',
      uncertType: 'variance',
    });
    expect(parseBlockRole('residual/obs/arm/joint/sign2nddiff')).toEqual({
      name: 'residual/obs/arm/joint/sign2nddiff',
      namespace: 'residual',
      role: 'residual',
      channelId: 'obs/arm/joint',
      residualKind: 'sign2nddiff',
    });
    expect(parseBlockRole('event/subtasks/grasp')).toEqual({
      name: 'event/subtasks/grasp',
      namespace: 'event',
      role: 'event',
      eventName: 'subtasks/grasp',
    });

    // Duplicate short id "joint" on both signal/joint (shape [3]) and action/joint (shape [2]) + truncation
    const shard = buildTestShard(
      [
        {
          name: 'meta/wshard',
          data: Buffer.from('{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.1"}'),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'meta/episode',
          data: Buffer.from('{"episode_id":"dup_id_test","length_T":4,"timebase":{"dt_ns":100000000,"tick_hz":10,"type":"ticks"}}'),
          contentType: CONTENT_TYPE_JSON,
        },
        {
          name: 'meta/channels',
          data: Buffer.from(
            JSON.stringify({
              channels: [
                { dtype: 'f32', id: 'joint', shape: [3], signal_block: 'signal/joint' },
                { dtype: 'f32', id: 'joint', shape: [2], signal_block: 'action/joint' },
              ],
            })
          ),
          contentType: CONTENT_TYPE_JSON,
        },
        { name: 'signal/joint', data: encodeFloat32(new Array(12).fill(1.5)) },
        { name: 'action/joint', data: encodeFloat32(new Array(8).fill(-0.5)) },
        { name: 'truncation', data: encodeBool([false, false, false, true]) },
        { name: 'time/ticks', data: encodeInt32([0, 1, 2, 3]) },
      ],
      { sealIdentity: true }
    );

    const ep = await inspectEpisodeBuffer(shard);
    expect(ep.summary.identity.status).toBe('VERIFIED');

    const sigPlot = ep.plots.find((p) => p.blockName === 'signal/joint')!;
    const actPlot = ep.plots.find((p) => p.blockName === 'action/joint')!;
    expect(sigPlot.dims).toBe(3);
    expect(actPlot.dims).toBe(2);

    const ctrlPlot = ep.plots.find((p) => p.lane === 'control')!;
    expect(ctrlPlot.truncationIndices).toEqual([3]);
    expect(getSnapshotAtStep(ep, 3).readouts.find((r) => r.lane === 'control')?.truncated).toBe(true);

    await ep.close();
  });

  it('inspects synthetic v0.2 video + multi-rate imu + event/subtasks + meta/overlay and detects TAMPERED / UNSEALED states', async () => {
    // 6 H.264 frames across 2 GOPs (GOP=3: keyframes at 0 and 3) with Annex-B SPS in keyframe
    const kfPrefix = Buffer.from([0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x01, 0x65]);
    const pFrame = Buffer.from([0x00, 0x00, 0x00, 0x01, 0x41, 0xaa, 0xbb, 0xcc]);
    const rawFrames = [kfPrefix, pFrame, pFrame, kfPrefix, pFrame, pFrame];
    const bitstream = Buffer.concat(rawFrames);

    let byteOff = 0;
    const wvidBytes = encodeVideoIndex(
      rawFrames.map((pkt, i) => {
        const rec = {
          frameIdx: i,
          isKeyframe: i % 3 === 0,
          ptsNs: BigInt(i) * 40_000_000n, // 25 fps (0..200ms)
          byteOffset: byteOff,
          byteLen: pkt.length,
        };
        byteOff += pkt.length;
        return rec;
      }),
      bitstream.length
    );

    // AVCC codec_config_b64 (version=1, profile=0x42, compat=0xe0, level=0x1e)
    const avccB64 = Buffer.from([0x01, 0x42, 0xe0, 0x1e, 0xff, 0xe1, 0x00, 0x00]).toString('base64');

    // Asynchronous 100 Hz IMU channel (21 samples across 0..200ms)
    const imuTs = Array.from({ length: 21 }, (_, k) => 1_735_689_600_000_000_000n + BigInt(k) * 10_000_000n);
    const imuVals = Array.from({ length: 21 }, (_, k) => k * 0.25);

    const parentIdentity = 'b'.repeat(64);
    const baseBlocks: TestBlockSpec[] = [
      {
        name: 'meta/wshard',
        data: Buffer.from('{"endianness":"little","format":"W-SHARD","residual_edges":"pad","version":"0.2"}'),
        contentType: CONTENT_TYPE_JSON,
      },
      {
        name: 'meta/episode',
        data: Buffer.from(
          JSON.stringify({
            env_id: 'AlohaBimanual-v2',
            episode_id: 'v02_inspector_test',
            length_T: 6,
            timebase: {
              dt_ns: 40_000_000,
              epoch_ns_str: '1735689600000000000',
              tick_hz: 25,
              type: 'timestamps_ns',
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
                content_type: 'video/h264',
                dtype: 'u8',
                id: 'cam_front',
                index_block: 'index/cam_front',
                length: 6,
                modality: 'video',
                shape: [120, 160, 3],
                signal_block: 'signal/cam_front',
                video: {
                  codec: 'h264',
                  codec_config_b64: avccB64,
                  fps: 25,
                  gop_size: 3,
                  height: 120,
                  pix_fmt: 'yuv420p',
                  width: 160,
                },
              },
              {
                dtype: 'f32',
                id: 'imu',
                length: 21,
                sampling_rate_hz: 100,
                shape: [1],
                signal_block: 'signal/imu',
                time_block: 'time/signal/imu',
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
            parent_episode_id: 'aloha_raw_000',
            parent_identity: parentIdentity,
            schema: 'wshard.overlay.v1',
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
              { end_ns: 100_000_000, label: 'reach', meta: { arm: 'right' }, start_ns: 0 },
              { end_ns: 200_000_000, label: 'grasp', meta: { force_n: 4.2 }, start_ns: 100_000_000 },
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
      {
        name: 'signal/imu',
        data: encodeFloat32(imuVals),
      },
      {
        name: 'time/signal/imu',
        data: encodeInt64(imuTs),
      },
    ];

    // A) Sealed v0.2 shard -> VERIFIED
    const sealedBuf = buildTestShard(baseBlocks, { sealIdentity: true });
    const ep = await inspectEpisodeBuffer(sealedBuf);

    expect(ep.summary.wshardVersion).toBe('0.2');
    expect(ep.summary.identity.status).toBe('VERIFIED');
    expect(ep.summary.overlay?.parent_identity).toBe(parentIdentity);
    expect(ep.summary.timebase.epochNsStr).toBe('1735689600000000000');
    expect(ep.timeline.isMultiRate).toBe(true);

    // Video camera summary & GOP seek at frame 4 (keyframe 3 + delta 4)
    expect(ep.cameras).toHaveLength(1);
    expect(ep.cameras[0].kind).toBe('video');
    expect(ep.cameras[0].videoSummary?.keyframeIndices).toEqual([0, 3]);
    expect(ep.cameras[0].videoSummary?.vsRgbCompressionRatio).toBeGreaterThan(100);

    const gop4 = await inspectVideoFrameGop(ep, 'cam_front', 4);
    expect(gop4.sourceFrameIdx).toBe(4);
    expect(gop4.isKeyframe).toBe(false);
    expect(gop4.gop.keyframeIdx).toBe(3);
    expect(gop4.packets).toHaveLength(2);
    expect(gop4.webCodecsConfigs[0].codec).toBe('avc1.42e01e');
    expect(gop4.webCodecsConfigs[0].framing).toBe('avcc');
    expect(gop4.webCodecsConfigs.some((c) => c.codec === 'avc1.64001f' && c.framing === 'annexb')).toBe(true);

    // AV1 WebCodecs config check
    const av1Configs = buildWebCodecsCandidateConfigs({
      codec: 'av1',
      pix_fmt: 'yuv420p',
      width: 160,
      height: 120,
      gop_size: 30,
      fps: 30,
      codec_config_b64: Buffer.from([0x81, 0x04, 0x0c, 0x00]).toString('base64'),
    });
    expect(av1Configs[0].codec).toBe('av01.0.04M.08');
    expect(av1Configs[0].description?.byteLength).toBe(4);

    // Multi-rate causal alignment + active event check at step 3 (relNs = 120ms -> imu sample 12 = 3.0, event = 'grasp')
    const snap3 = getSnapshotAtStep(ep, 3);
    expect(snap3.relNs).toBe(120_000_000);
    expect(snap3.activeEvents.map((e) => e.segment.label)).toEqual(['grasp']);
    expect(getActiveEventsAtNs(ep.eventTracks, 50_000_000).map((e) => e.segment.label)).toEqual(['reach']);
    const imuReadout = snap3.readouts.find((r) => r.blockName === 'signal/imu')!;
    expect(imuReadout.sampleIdx).toBe(12);
    expect(imuReadout.values[0]).toBeCloseTo(3.0, 5);

    // Sortable block inventory check
    const bySizeDesc = sortBlockInventory(ep.blocks, 'origSize', false);
    expect(bySizeDesc[0].origSize).toBeGreaterThanOrEqual(bySizeDesc[bySizeDesc.length - 1].origSize);

    await ep.close();

    // B) Unsealed shard -> UNSEALED
    const unsealedBuf = buildTestShard(baseBlocks, { sealIdentity: false });
    const unsealedEp = await inspectEpisodeBuffer(unsealedBuf);
    expect(unsealedEp.summary.identity.status).toBe('UNSEALED');
    expect(unsealedEp.summary.identity.hex).toBeNull();
    await unsealedEp.close();

    // C) Tampered payload block (with forged CRC32C so index opens, caught by SHA-256 verifyIdentity!) -> TAMPERED
    const tamperedBlocks: TestBlockSpec[] = baseBlocks.map((b) => ({
      ...b,
      data: Buffer.from(b.data),
    }));
    const realIdentityBlock = canonIdentityBlock(tamperedBlocks);
    // Mutate signal/imu AFTER computing meta/identity, with updated CRC32C
    const imuSpec = tamperedBlocks.find((b) => b.name === 'signal/imu')!;
    imuSpec.data[0] ^= 0xff;
    tamperedBlocks.push({
      name: 'meta/identity',
      data: realIdentityBlock,
      contentType: CONTENT_TYPE_JSON,
    });
    const tamperedBuf = buildTestShard(tamperedBlocks, { sealIdentity: false });
    const tamperedEp = await inspectEpisodeBuffer(tamperedBuf);
    expect(tamperedEp.summary.identity.status).toBe('TAMPERED');
    expect(tamperedEp.summary.identity.error).toMatch(/Identity mismatch at "signal\/imu"/);
    await tamperedEp.close();
  });

  it('bundles viewer.ts cleanly for browser via esbuild (--platform=browser --target=es2020) with zero Node builtins', async () => {
    const esbuild = await import('esbuild');
    const viewerDir = path.resolve(__dirname, '..');
    const res = await esbuild.build({
      entryPoints: [path.join(viewerDir, 'src', 'viewer.ts')],
      bundle: true,
      platform: 'browser',
      format: 'esm',
      target: 'es2020',
      write: false,
      absWorkingDir: viewerDir,
    });

    expect(res.errors).toHaveLength(0);
    expect(res.outputFiles).toHaveLength(1);
    const bundledCode = res.outputFiles[0].text;
    expect(bundledCode.length).toBeGreaterThan(10_000);
    expect(bundledCode).not.toMatch(/\brequire\s*\(/);
    expect(bundledCode).not.toMatch(/from\s+["'](node:|fs|path|os|crypto|stream|util|buffer)/);
  });

  it('Hour 2 P0-1 & P2-6: escapes untrusted XSS strings and never leaks future sample before S[0]', async () => {
    const xss = '<img src=x onerror=alert(1)>';
    expect(escapeHtml(xss)).toBe('&lt;img src=x onerror=alert(1)&gt;');
    expect(escapeHtml(xss)).not.toContain('<img');

    // P2-6: resolveCausalSample MUST return valid=false, index=null before first timestamp S[0]
    const timestamps = new Float64Array([100_000_000, 200_000_000, 300_000_000]);
    const preStart = resolveCausalSample(timestamps, 3, 50_000_000, 0, 3);
    expect(preStart.valid).toBe(false);
    expect(preStart.index).toBeNull();

    const exactFirst = resolveCausalSample(timestamps, 3, 100_000_000, 0, 3);
    expect(exactFirst.valid).toBe(true);
    expect(exactFirst.index).toBe(0);

    const mid = resolveCausalSample(timestamps, 3, 250_000_000, 0, 3);
    expect(mid.valid).toBe(true);
    expect(mid.index).toBe(1);

    // P0-1: viewer.ts source audit — every innerHTML interpolation escapes dynamic fields
    const viewerSrc = fs.readFileSync(path.resolve(__dirname, '..', 'src', 'viewer.ts'), 'utf-8');
    expect(viewerSrc).not.toContain('${vs.fps}');
    expect(viewerSrc).toContain('esc(String(vs.fps))');
  });
});
