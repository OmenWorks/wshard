/**
 * W-SHARD Robotics v0.2 Pure Inspection & Alignment Engine (DOM-free).
 *
 * Wraps `@wshard/core` (`WShardReader`, `parseVideoIndex`, `enclosingGop`,
 * `CONTENT_TYPE_VIDEO`, residual bit unpackers, CRC32C + SHA-256 identity
 * verification) into clean, testable data structures for both the browser UI
 * (`viewer.ts`) and automated Vitest unit suites.
 */

import {
  WShardReader,
  parseVideoIndex,
  enclosingGop,
  minimalGopRuns,
  unpackResidualBits,
  unpackMultiDimResidualBits,
  CONTENT_TYPE_UNKNOWN,
  CONTENT_TYPE_TENSOR,
  CONTENT_TYPE_JSON,
  CONTENT_TYPE_IMAGE,
  CONTENT_TYPE_VIDEO,
  CONTENT_TYPE_BLOB,
  SHARD_FLAG_HAS_CHECKSUMS,
  SHARD_FLAG_HAS_CONTENT_TYPES,
  BLOCK_REWARD,
  BLOCK_DONE,
  BLOCK_TRUNCATION,
  BLOCK_META_IDENTITY,
  BLOCK_TIME_TICKS,
  BLOCK_TIME_TIMESTAMPS_NS,
  contentTypeName,
  compressionFromByte,
  resolveEntryCompression,
  isCompressed,
  dtypeSize,
  signalBlock,
  indexBlock,
  decodeInt64,
  type ChannelDef,
  type DType,
  type CompressionType,
  type IndexEntry,
  type ProvenanceMeta,
  type OverlayMeta,
  type ModelDef,
  type EventSegment,
  type EventTrack,
  type VideoMeta,
  type VideoIndex,
  type VideoFrameEntry,
  type EnclosingGop,
} from '@wshard/core';

export { parseVideoIndex, enclosingGop, minimalGopRuns, CONTENT_TYPE_VIDEO };

// ============================================================
// Public Types
// ============================================================

export type BlockRole =
  | 'meta'
  | 'signal'
  | 'action'
  | 'video_index'
  | 'omen'
  | 'uncert'
  | 'residual'
  | 'event'
  | 'time_ticks'
  | 'time_timestamps_ns'
  | 'channel_time'
  | 'reward'
  | 'done'
  | 'truncation'
  | 'other';

export interface ParsedBlockPath {
  name: string;
  namespace: string;
  role: BlockRole;
  channelId?: string;
  modelId?: string;
  uncertType?: string;
  residualKind?: string;
  eventName?: string;
  metaKey?: string;
  timeLane?: string;
}

export type IdentityStatusKind = 'VERIFIED' | 'TAMPERED' | 'UNSEALED';

export interface IdentityVerificationResult {
  status: IdentityStatusKind;
  hex: string | null;
  claimedHex: string | null;
  leafCount: number;
  detail: string;
  error?: string;
}

export interface TimebaseSummary {
  type: 'ticks' | 'timestamps_ns';
  tickHz: number | null;
  effectiveHz: number | null;
  dtNs: number | null;
  epochNsStr: string | null;
}

export interface EpisodeSummary {
  episodeId: string;
  envId: string;
  wshardVersion: '0.1' | '0.2' | string;
  endianness: string;
  residualEdges: string;
  residualEncoding: string;
  lengthT: number;
  actionSpace: string | null;
  fileSize: number;
  totalBlocks: number;
  compressedBlocks: number;
  totalDiskBytes: number;
  totalOrigBytes: number;
  overallCompressionRatio: number;
  header: {
    version: number;
    role: number;
    flags: number;
    alignment: number;
    compressionDefault: CompressionType;
    entryCount: number;
    hasChecksums: boolean;
    hasContentTypes: boolean;
  };
  timebase: TimebaseSummary;
  identity: IdentityVerificationResult;
  provenance: ProvenanceMeta | null;
  overlay: OverlayMeta | null;
  models: ModelDef[];
}

export type BlockSortKey =
  | 'index'
  | 'name'
  | 'namespace'
  | 'codec'
  | 'contentTypeLabel'
  | 'dtype'
  | 'shape'
  | 'diskSize'
  | 'origSize'
  | 'compressionRatio';

export interface BlockInventoryRow {
  index: number;
  name: string;
  namespace: string;
  role: BlockRole;
  channelId?: string;
  codec: CompressionType;
  compressed: boolean;
  contentTypeCode: number;
  shardContentType: string;
  contentTypeLabel: string;
  dtype: string;
  shape: string;
  diskSize: number;
  diskSizeBigInt: bigint;
  origSize: number;
  origSizeBigInt: bigint;
  compressionRatio: number;
  vsRawVideoRatio?: number;
  checksumHex: string;
}

export interface TimelineModel {
  totalSteps: number;
  stepRelNs: Float64Array;
  durationNs: number;
  originEpochNs: bigint | null;
  isMultiRate: boolean;
  hasTimestampsNs: boolean;
  ticks: number[] | null;
  rawTimestampsNs: bigint[] | null;
}

export interface VideoChannelSummary {
  codec: string;
  pixFmt: string;
  width: number;
  height: number;
  fps: number;
  gopSize: number;
  codecConfigB64?: string;
  frameCount: number;
  keyframeCount: number;
  keyframeIndices: number[];
  bitstreamBytes: number;
  rawRgbEquivalentBytes: number;
  vsRgbCompressionRatio: number;
}

export interface InspectedCameraChannel {
  id: string;
  kind: 'raw_rgb' | 'depth' | 'video';
  signalBlock: string;
  indexBlock?: string;
  timeBlock?: string;
  dtype: DType;
  width: number;
  height: number;
  channels: number;
  frameCount: number;
  samplingRateHz?: number;
  sampleRelNs: Float64Array | null;
  videoMeta?: VideoMeta;
  videoIndex?: VideoIndex;
  videoSummary?: VideoChannelSummary;
  /** Internal lazy cache for decoded tensor camera block */
  _cachedRawBytes?: Uint8Array;
}

export interface WebCodecsConfigCandidate {
  codec: string;
  codedWidth: number;
  codedHeight: number;
  description?: Uint8Array;
  framing: 'avcc' | 'annexb' | 'obu';
}

export interface ExtractedRgbaFrame {
  channelId: string;
  kind: 'raw_rgb' | 'depth';
  width: number;
  height: number;
  rgba: Uint8Array;
  sourceFrameIdx: number | null;
  frameCount: number;
  relNs: number;
  valid: boolean;
}

export interface InspectedVideoFrameGop {
  channelId: string;
  codec: string;
  width: number;
  height: number;
  sourceFrameIdx: number | null;
  frameCount: number;
  ptsNs: bigint;
  relNs: number;
  isKeyframe: boolean;
  valid: boolean;
  gop: EnclosingGop;
  packets: Array<{ entry: VideoFrameEntry; data: Uint8Array }>;
  targetPacket: Uint8Array;
  packetHeaderHex: string;
  webCodecsConfigs: WebCodecsConfigCandidate[];
}

export interface OmenOverlaySeries {
  blockName: string;
  channelId: string;
  modelId: string;
  dtype: DType;
  steps: number;
  dims: number;
  values: Float64Array;
  min: number;
  max: number;
  sampleRelNs: Float64Array | null;
}

export interface UncertOverlaySeries {
  blockName: string;
  channelId: string;
  modelId: string;
  uncertType: string;
  dtype: DType;
  steps: number;
  dims: number;
  values: Float64Array;
  sampleRelNs: Float64Array | null;
}

export interface ResidualOverlaySeries {
  blockName: string;
  channelId: string;
  residualKind: string;
  steps: number;
  dims: number;
  /** Row-major [steps * dims] values in {-1, +1} */
  signs: Int8Array;
}

export interface InspectedPlotTrack {
  id: string;
  blockName: string;
  lane: 'signal' | 'action' | 'omen' | 'control';
  channelId: string;
  dtype: string;
  steps: number;
  dims: number;
  shape: number[];
  unit?: string;
  samplingRateHz?: number;
  values: Float64Array;
  min: number;
  max: number;
  sampleRelNs: Float64Array | null;
  omenOverlays: OmenOverlaySeries[];
  uncertOverlays: UncertOverlaySeries[];
  residualOverlay: ResidualOverlaySeries | null;
  /** Control-lane auxiliary markers */
  doneFlags?: boolean[] | null;
  truncationFlags?: boolean[] | null;
  doneIndices?: number[];
  truncationIndices?: number[];
  cumulativeReward?: number;
}

export interface InspectedEventSpan {
  index: number;
  label: string;
  startNs: number;
  endNs: number;
  startFrac: number;
  endFrac: number;
  isPoint: boolean;
  meta: Record<string, unknown>;
}

export interface InspectedEventTrack {
  name: string;
  blockName: string;
  schema: 'wshard.event.v1';
  spans: InspectedEventSpan[];
}

export interface StepChannelReadout {
  trackId: string;
  blockName: string;
  lane: InspectedPlotTrack['lane'];
  sampleIdx: number | null;
  valid: boolean;
  values: number[];
  omenValues?: Array<{ modelId: string; values: number[]; stdBand?: number[] }>;
  residualSigns?: number[];
  done?: boolean;
  truncated?: boolean;
}

export interface StepSnapshot {
  stepIdx: number;
  totalSteps: number;
  relNs: number;
  timeSec: number;
  tick: number | null;
  rawTimestampNs: bigint | null;
  activeEvents: Array<{ trackName: string; segment: InspectedEventSpan }>;
  cameraFrames: Array<{
    channelId: string;
    kind: InspectedCameraChannel['kind'];
    sourceFrameIdx: number | null;
    frameCount: number;
    valid: boolean;
  }>;
  readouts: StepChannelReadout[];
}

export interface InspectedEpisode {
  reader: WShardReader;
  summary: EpisodeSummary;
  blocks: BlockInventoryRow[];
  timeline: TimelineModel;
  cameras: InspectedCameraChannel[];
  plots: InspectedPlotTrack[];
  eventTracks: InspectedEventTrack[];
  close(): Promise<void>;
}

// ============================================================
// Block Name Parsing & Formatting Helpers
// ============================================================

/**
 * Parse any Shard v2 block name into its exact W-SHARD v0.1/v0.2 role and full
 * hierarchical channel/model/event identifiers (preserving `/` inside `<id>`).
 */
export function parseBlockRole(name: string): ParsedBlockPath {
  if (name === BLOCK_REWARD) {
    return { name, namespace: 'control', role: 'reward' };
  }
  if (name === BLOCK_DONE) {
    return { name, namespace: 'control', role: 'done' };
  }
  if (name === BLOCK_TRUNCATION) {
    return { name, namespace: 'control', role: 'truncation' };
  }
  if (name === BLOCK_TIME_TICKS) {
    return { name, namespace: 'time', role: 'time_ticks' };
  }
  if (name === BLOCK_TIME_TIMESTAMPS_NS) {
    return { name, namespace: 'time', role: 'time_timestamps_ns' };
  }

  const firstSlash = name.indexOf('/');
  if (firstSlash < 0) {
    return { name, namespace: 'root', role: 'other' };
  }

  const ns = name.slice(0, firstSlash);
  const rest = name.slice(firstSlash + 1);

  switch (ns) {
    case 'meta':
      return { name, namespace: 'meta', role: 'meta', metaKey: rest };
    case 'signal':
      return { name, namespace: 'signal', role: 'signal', channelId: rest };
    case 'action':
      return { name, namespace: 'action', role: 'action', channelId: rest };
    case 'index':
      return { name, namespace: 'index', role: 'video_index', channelId: rest };
    case 'event':
      return { name, namespace: 'event', role: 'event', eventName: rest };
    case 'omen': {
      const lastSlash = rest.lastIndexOf('/');
      if (lastSlash > 0) {
        return {
          name,
          namespace: 'omen',
          role: 'omen',
          channelId: rest.slice(0, lastSlash),
          modelId: rest.slice(lastSlash + 1),
        };
      }
      return { name, namespace: 'omen', role: 'omen', channelId: rest, modelId: 'default' };
    }
    case 'uncert': {
      const parts = rest.split('/');
      if (parts.length >= 3) {
        const uncertType = parts[parts.length - 1];
        const modelId = parts[parts.length - 2];
        const channelId = parts.slice(0, -2).join('/');
        return {
          name,
          namespace: 'uncert',
          role: 'uncert',
          channelId,
          modelId,
          uncertType,
        };
      }
      return { name, namespace: 'uncert', role: 'uncert', channelId: rest };
    }
    case 'residual': {
      const suffix = '/sign2nddiff';
      if (rest.endsWith(suffix) && rest.length > suffix.length) {
        return {
          name,
          namespace: 'residual',
          role: 'residual',
          channelId: rest.slice(0, -suffix.length),
          residualKind: 'sign2nddiff',
        };
      }
      const lastSlash = rest.lastIndexOf('/');
      if (lastSlash > 0) {
        return {
          name,
          namespace: 'residual',
          role: 'residual',
          channelId: rest.slice(0, lastSlash),
          residualKind: rest.slice(lastSlash + 1),
        };
      }
      return { name, namespace: 'residual', role: 'residual', channelId: rest };
    }
    case 'time': {
      const subSlash = rest.indexOf('/');
      if (subSlash > 0) {
        return {
          name,
          namespace: 'time',
          role: 'channel_time',
          timeLane: rest.slice(0, subSlash),
          channelId: rest.slice(subSlash + 1),
        };
      }
      return {
        name,
        namespace: 'time',
        role: 'channel_time',
        timeLane: rest,
        channelId: rest,
      };
    }
    default:
      return { name, namespace: ns, role: 'other' };
  }
}

export function formatBytes(bytes: number | bigint): string {
  const v = Number(bytes);
  if (!Number.isFinite(v) || v < 0) return '0 B';
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KB`;
  if (v < 1024 * 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(2)} MB`;
  return `${(v / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatDurationNs(ns: number): string {
  if (!Number.isFinite(ns)) return '0.000 s';
  const abs = Math.abs(ns);
  const sign = ns < 0 ? '-' : '';
  if (abs < 1_000) return `${sign}${Math.round(abs)} ns`;
  if (abs < 1_000_000) return `${sign}${(abs / 1_000).toFixed(1)} µs`;
  if (abs < 1_000_000_000) return `${sign}${(abs / 1_000_000).toFixed(2)} ms`;
  return `${sign}${(abs / 1_000_000_000).toFixed(3)} s`;
}

/**
 * Escape untrusted values for safe interpolation into HTML elements or quoted attributes.
 */
export function escapeHtml(s: unknown): string {
  return String(s ?? '—')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeFinitePositiveNumber(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : undefined;
}

function safePositiveInt(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isSafeInteger(v) && v > 0 ? v : undefined;
}

function safeCodecString(v: unknown, fallback = 'h264'): string {
  return typeof v === 'string' && v.trim().length > 0 ? v.trim() : fallback;
}

export function decodeBase64(b64: string): Uint8Array {
  const clean = b64.trim();
  if (clean.length === 0) return new Uint8Array(0);
  if (typeof atob === 'function') {
    const bin = atob(clean);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(clean, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  throw new Error('No base64 decoder available in environment');
}

// ============================================================
// All-13-DType Tensor Decoding
// ============================================================

function decodeFloat16Word(h: number): number {
  const sign = (h & 0x8000) !== 0 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const frac = h & 0x03ff;
  if (exp === 0) {
    if (frac === 0) return sign === -1 ? -0 : 0;
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

const bf16ScratchBuf = new ArrayBuffer(4);
const bf16ScratchView = new DataView(bf16ScratchBuf);

function decodeBFloat16Word(u16: number): number {
  bf16ScratchView.setUint32(0, (u16 & 0xffff) << 16, true);
  return bf16ScratchView.getFloat32(0, true);
}

export function shapeStepElements(shape: readonly number[]): number {
  if (shape.length === 0) return 1;
  let prod = 1;
  for (const d of shape) {
    prod *= d;
  }
  return prod;
}

export function decodeNumericTensor(
  bytes: Uint8Array,
  dtype: DType,
  dims: number
): { values: Float64Array; steps: number; dims: number; min: number; max: number } {
  const elemBytes = dtypeSize(dtype);
  const stepBytes = dims * elemBytes;
  if (stepBytes <= 0 || bytes.byteLength % stepBytes !== 0) {
    throw new Error(
      `Tensor byteLength ${bytes.byteLength} is not divisible by stepBytes ${stepBytes} (dtype=${dtype}, dims=${dims})`
    );
  }
  const steps = bytes.byteLength / stepBytes;
  const total = steps * dims;
  const values = new Float64Array(total);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  let min = Infinity;
  let max = -Infinity;

  for (let i = 0; i < total; i++) {
    const off = i * elemBytes;
    let v: number;
    switch (dtype) {
      case 'f32':
        v = view.getFloat32(off, true);
        break;
      case 'f64':
        v = view.getFloat64(off, true);
        break;
      case 'f16':
        v = decodeFloat16Word(view.getUint16(off, true));
        break;
      case 'bf16':
        v = decodeBFloat16Word(view.getUint16(off, true));
        break;
      case 'i8':
        v = view.getInt8(off);
        break;
      case 'u8':
        v = bytes[off];
        break;
      case 'i16':
        v = view.getInt16(off, true);
        break;
      case 'u16':
        v = view.getUint16(off, true);
        break;
      case 'i32':
        v = view.getInt32(off, true);
        break;
      case 'u32':
        v = view.getUint32(off, true);
        break;
      case 'i64':
        v = Number(view.getBigInt64(off, true));
        break;
      case 'u64':
        v = Number(view.getBigUint64(off, true));
        break;
      case 'bool':
        v = bytes[off] !== 0 ? 1 : 0;
        break;
      default:
        throw new Error(`Unsupported dtype: ${String(dtype)}`);
    }
    values[i] = v;
    if (Number.isFinite(v)) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }

  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    min = 0;
    max = 1;
  }

  return { values, steps, dims, min, max };
}

// ============================================================
// Timeline & Causal Alignment Helpers
// ============================================================

function parseEpochOriginNs(epochNsStr?: string): bigint | null {
  if (!epochNsStr || epochNsStr.trim().length === 0) return null;
  try {
    return BigInt(epochNsStr.trim());
  } catch {
    return null;
  }
}

export function timestampsToRelativeNs(
  ts: readonly bigint[],
  originEpochNs: bigint | null
): Float64Array {
  const out = new Float64Array(ts.length);
  if (ts.length === 0) return out;

  // Per ROBOTICS_V02_SPEC.md §2.3: if epoch_ns_str is set and timestamps are absolute
  // (>= epoch_ns / 2), subtract originEpochNs before converting to episode-relative ns.
  let sub = 0n;
  if (originEpochNs !== null && originEpochNs > 0n && ts[0] >= originEpochNs / 2n) {
    sub = originEpochNs;
  } else if (originEpochNs === null && ts[0] >= 100_000_000_000_000_000n) {
    // Absolute Unix epoch ns without explicit epoch_ns_str: rebase relative to ts[0]
    sub = ts[0];
  }

  for (let i = 0; i < ts.length; i++) {
    out[i] = Number(ts[i] - sub);
  }
  return out;
}

/**
 * Causal-nearest index lookup (`largest i with sampleRelNs[i] <= queryRelNs`),
 * matching ROBOTICS_V02_SPEC.md §2.4 without future leakage (`index: null, valid: false`
 * whenever `queryRelNs < sampleRelNs[0]` or `sampleCount <= 0`).
 */
export function resolveCausalSample(
  sampleRelNs: Float64Array | null,
  sampleCount: number,
  queryRelNs: number,
  fallbackStep: number,
  totalSteps: number
): { index: number | null; valid: boolean; relNs: number } {
  if (sampleCount <= 0) {
    return { index: null, valid: false, relNs: queryRelNs };
  }

  if (sampleRelNs !== null && sampleRelNs.length === sampleCount) {
    let lo = 0;
    let hi = sampleCount - 1;
    let pos = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (sampleRelNs[mid] <= queryRelNs) {
        pos = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (pos < 0) {
      return { index: null, valid: false, relNs: queryRelNs };
    }
    return { index: pos, valid: true, relNs: sampleRelNs[pos] };
  }

  if (sampleCount === totalSteps) {
    const idx = Math.max(0, Math.min(sampleCount - 1, fallbackStep));
    return { index: idx, valid: true, relNs: queryRelNs };
  }

  const idx =
    totalSteps > 1
      ? Math.max(
          0,
          Math.min(
            sampleCount - 1,
            Math.floor((fallbackStep / (totalSteps - 1)) * (sampleCount - 1))
          )
        )
      : 0;
  return { index: idx, valid: true, relNs: queryRelNs };
}

// ============================================================
// WebCodecs Candidate Config Builder (H.264 AVCC/Annex-B & AV1)
// ============================================================

function hex2(b: number): string {
  return (b & 0xff).toString(16).padStart(2, '0');
}

/**
 * Scan an Annex-B byte buffer for an H.264 SPS NALU (`nal_unit_type === 7`)
 * and extract `avc1.PPCCLL` (`profile_idc`, `constraint_flags`, `level_idc`).
 */
export function extractAnnexBSpsCodec(buf: Uint8Array): string | null {
  const len = buf.byteLength;
  let i = 0;
  while (i + 6 < len) {
    let startCodeLen = 0;
    if (buf[i] === 0 && buf[i + 1] === 0 && buf[i + 2] === 1) {
      startCodeLen = 3;
    } else if (
      i + 7 < len &&
      buf[i] === 0 &&
      buf[i + 1] === 0 &&
      buf[i + 2] === 0 &&
      buf[i + 3] === 1
    ) {
      startCodeLen = 4;
    }
    if (startCodeLen > 0) {
      const nalStart = i + startCodeLen;
      if (nalStart + 3 < len && (buf[nalStart] & 0x1f) === 7) {
        return `avc1.${hex2(buf[nalStart + 1])}${hex2(buf[nalStart + 2])}${hex2(buf[nalStart + 3])}`;
      }
      i = nalStart;
    } else {
      i++;
    }
  }
  return null;
}

/**
 * Construct prioritized WebCodecs `VideoDecoderConfig` candidates from `VideoMeta`
 * and optional keyframe packet bytes (`ROBOTICS_V02_SPEC.md` §1.2, §1.5, §1.10).
 */
export function buildWebCodecsCandidateConfigs(
  video: VideoMeta,
  firstKeyframePacket?: Uint8Array
): WebCodecsConfigCandidate[] {
  const codecLower = safeCodecString(video?.codec, '').toLowerCase();
  const cfgBytes =
    typeof video?.codec_config_b64 === 'string' && video.codec_config_b64.length > 0
      ? decodeBase64(video.codec_config_b64)
      : undefined;
  const out: WebCodecsConfigCandidate[] = [];

  if (codecLower === 'h264' || codecLower === 'avc' || codecLower === 'video/h264') {
    const isAvcc = cfgBytes !== undefined && cfgBytes.byteLength >= 7 && cfgBytes[0] === 0x01;
    if (isAvcc && cfgBytes) {
      const avccCodec = `avc1.${hex2(cfgBytes[1])}${hex2(cfgBytes[2])}${hex2(cfgBytes[3])}`;
      out.push({
        codec: avccCodec,
        codedWidth: video.width,
        codedHeight: video.height,
        description: cfgBytes,
        framing: 'avcc',
      });
    }

    const annexBSps =
      (cfgBytes ? extractAnnexBSpsCodec(cfgBytes) : null) ??
      (firstKeyframePacket ? extractAnnexBSpsCodec(firstKeyframePacket) : null);

    if (annexBSps) {
      out.push({
        codec: annexBSps,
        codedWidth: video.width,
        codedHeight: video.height,
        framing: 'annexb',
      });
    }

    // Standard H.264 profile fallbacks (High L4.0 + Constrained Baseline L3.1)
    for (const fallbackCodec of ['avc1.640028', 'avc1.42e01f']) {
      if (!out.some((c) => c.codec === fallbackCodec && !c.description)) {
        out.push({
          codec: fallbackCodec,
          codedWidth: video.width,
          codedHeight: video.height,
          framing: 'annexb',
        });
      }
    }
    return out;
  }

  if (codecLower === 'av1' || codecLower === 'video/av1') {
    if (cfgBytes && cfgBytes.byteLength > 0) {
      out.push({
        codec: 'av01.0.04M.08',
        codedWidth: video.width,
        codedHeight: video.height,
        description: cfgBytes,
        framing: 'obu',
      });
    }
    out.push({
      codec: 'av01.0.04M.08',
      codedWidth: video.width,
      codedHeight: video.height,
      framing: 'obu',
    });
    return out;
  }

  return out;
}

// ============================================================
// Channel Classification & Metadata Resolution
// ============================================================

interface LegacyAuxChannelSpec {
  block: string;
  dtype: DType;
  shape: number[];
}

function resolveChannelMaps(reader: WShardReader): {
  byPrimaryBlock: Map<string, ChannelDef>;
  videoByIndexBlock: Map<string, ChannelDef>;
  byTimeBlock: Map<string, ChannelDef>;
  signalChannelById: Map<string, ChannelDef>;
} {
  const byPrimaryBlock = new Map<string, ChannelDef>();
  const videoByIndexBlock = new Map<string, ChannelDef>();
  const byTimeBlock = new Map<string, ChannelDef>();
  const signalChannelById = new Map<string, ChannelDef>();

  const channels = reader.channelsMeta?.channels ?? [];
  for (const ch of channels) {
    let primary: string;
    if (typeof ch.signal_block === 'string' && ch.signal_block.length > 0) {
      primary = ch.signal_block;
    } else if (reader.hasBlock(`signal/${ch.id}`)) {
      primary = `signal/${ch.id}`;
    } else if (reader.hasBlock(`action/${ch.id}`) && !byPrimaryBlock.has(`action/${ch.id}`)) {
      primary = `action/${ch.id}`;
    } else {
      primary = signalBlock(ch.id);
    }

    byPrimaryBlock.set(primary, ch);
    if (primary.startsWith('signal/')) {
      signalChannelById.set(ch.id, ch);
    }

    const sigEntry = reader.getEntry(primary);
    const isVideo =
      ch.modality === 'video' ||
      ch.video !== undefined ||
      sigEntry?.contentType === CONTENT_TYPE_VIDEO;

    if (isVideo) {
      const idxBlk = ch.index_block ?? indexBlock(ch.id);
      videoByIndexBlock.set(idxBlk, ch);
    }
    if (ch.time_block) {
      byTimeBlock.set(ch.time_block, ch);
    }
  }

  // Support v0.1 derived shards that declare omen_channels / uncert_channels in meta/wshard
  const rawWshard = reader.wshardMeta as unknown as Record<string, unknown> | null;
  if (rawWshard) {
    for (const listKey of ['omen_channels', 'uncert_channels']) {
      const arr = rawWshard[listKey];
      if (Array.isArray(arr)) {
        for (const item of arr) {
          if (
            item &&
            typeof item === 'object' &&
            typeof (item as LegacyAuxChannelSpec).block === 'string' &&
            typeof (item as LegacyAuxChannelSpec).dtype === 'string' &&
            Array.isArray((item as LegacyAuxChannelSpec).shape)
          ) {
            const spec = item as LegacyAuxChannelSpec;
            if (!byPrimaryBlock.has(spec.block)) {
              byPrimaryBlock.set(spec.block, {
                id: spec.block,
                dtype: spec.dtype,
                shape: spec.shape,
                signal_block: spec.block,
              });
            }
          }
        }
      }
    }
  }

  return { byPrimaryBlock, videoByIndexBlock, byTimeBlock, signalChannelById };
}

function classifyVisualChannel(
  ch: ChannelDef,
  entry: IndexEntry
): 'video' | 'raw_rgb' | 'depth' | null {
  if (
    ch.modality === 'video' ||
    ch.video !== undefined ||
    entry.contentType === CONTENT_TYPE_VIDEO
  ) {
    return 'video';
  }

  if (ch.modality === 'depth' && (ch.shape.length === 2 || (ch.shape.length === 3 && ch.shape[2] === 1))) {
    return 'depth';
  }

  if (
    ch.dtype === 'u8' &&
    ch.shape.length === 3 &&
    (ch.shape[2] === 1 || ch.shape[2] === 3 || ch.shape[2] === 4)
  ) {
    if (
      ch.modality === 'rgb' ||
      entry.contentType === CONTENT_TYPE_IMAGE ||
      (ch.shape[0] >= 4 && ch.shape[1] >= 4)
    ) {
      return 'raw_rgb';
    }
  }

  return null;
}

// ============================================================
// Cryptographic Identity Verification
// ============================================================

export async function verifyReaderIdentity(
  reader: WShardReader
): Promise<IdentityVerificationResult> {
  if (!reader.hasBlock(BLOCK_META_IDENTITY)) {
    return {
      status: 'UNSEALED',
      hex: null,
      claimedHex: null,
      leafCount: 0,
      detail: 'No meta/identity seal present in episode',
    };
  }

  const claimedHex = reader.episodeIdentity;
  const leafCount = Object.keys(reader.identityMeta?.entries ?? {}).length;

  try {
    const verifiedHex = await reader.verifyIdentity();
    return {
      status: 'VERIFIED',
      hex: verifiedHex,
      claimedHex,
      leafCount,
      detail: `Verified ${leafCount} SHA-256 block leaves & canonical meta/identity`,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      status: 'TAMPERED',
      hex: null,
      claimedHex,
      leafCount,
      detail: `Cryptographic verification failed: ${msg}`,
      error: msg,
    };
  }
}

// ============================================================
// Block Inventory Sorting
// ============================================================

export function sortBlockInventory(
  rows: readonly BlockInventoryRow[],
  key: BlockSortKey,
  asc: boolean
): BlockInventoryRow[] {
  const copy = [...rows];
  copy.sort((a, b) => {
    let cmp = 0;
    switch (key) {
      case 'index':
        cmp = a.index - b.index;
        break;
      case 'diskSize':
        cmp = a.diskSizeBigInt < b.diskSizeBigInt ? -1 : a.diskSizeBigInt > b.diskSizeBigInt ? 1 : 0;
        break;
      case 'origSize':
        cmp = a.origSizeBigInt < b.origSizeBigInt ? -1 : a.origSizeBigInt > b.origSizeBigInt ? 1 : 0;
        break;
      case 'compressionRatio':
        cmp = a.compressionRatio - b.compressionRatio;
        break;
      default: {
        const av = String(a[key]);
        const bv = String(b[key]);
        cmp = av < bv ? -1 : av > bv ? 1 : 0;
        break;
      }
    }
    if (cmp === 0) cmp = a.index - b.index;
    return asc ? cmp : -cmp;
  });
  return copy;
}

// ============================================================
// Main Episode Inspection Pipeline
// ============================================================

export async function inspectEpisodeBuffer(
  data: ArrayBuffer | Uint8Array,
  options: { verifyIdentity?: boolean } = {}
): Promise<InspectedEpisode> {
  const u8 = data instanceof Uint8Array ? data : new Uint8Array(data);
  const reader = await WShardReader.openBuffer(u8);

  const hdr = reader.shardHeader!;
  const wshardMeta = reader.wshardMeta!;
  const epMeta = reader.episodeMeta!;
  const compDefault = compressionFromByte(hdr.compressionDefault);

  const { byPrimaryBlock, videoByIndexBlock, byTimeBlock, signalChannelById } =
    resolveChannelMaps(reader);

  // Verify cryptographic identity (live SHA-256 leaf re-hash unless explicitly skipped)
  const identity: IdentityVerificationResult =
    options.verifyIdentity === false
      ? reader.hasBlock(BLOCK_META_IDENTITY)
        ? {
            status: 'VERIFIED',
            hex: reader.episodeIdentity,
            claimedHex: reader.episodeIdentity,
            leafCount: Object.keys(reader.identityMeta?.entries ?? {}).length,
            detail: 'Sealed episode identity loaded',
          }
        : {
            status: 'UNSEALED',
            hex: null,
            claimedHex: null,
            leafCount: 0,
            detail: 'No meta/identity seal present in episode',
          }
      : await verifyReaderIdentity(reader);

  // Preload WVID video indices so block inventory & camera inspector know frame/keyframe counts
  const parsedVideoIndices = new Map<string, VideoIndex>();
  for (const ch of reader.channelsMeta?.channels ?? []) {
    const primary = ch.signal_block ?? signalBlock(ch.id);
    const entry = reader.getEntry(primary);
    if (!entry) continue;
    if (classifyVisualChannel(ch, entry) === 'video') {
      const idxBlk = ch.index_block ?? indexBlock(ch.id);
      if (reader.hasBlock(idxBlk)) {
        const vIdx = await reader.getVideoIndex(ch.id);
        parsedVideoIndices.set(primary, vIdx);
      }
    }
  }

  // Build full Block Inventory rows
  const entries = reader.indexEntries();
  let totalDiskBytes = 0;
  let totalOrigBytes = 0;
  let compressedBlocks = 0;

  const blocks: BlockInventoryRow[] = entries.map((entry, idx) => {
    const parsed = parseBlockRole(entry.name);
    const codec = resolveEntryCompression(entry, compDefault);
    const compressed = isCompressed(entry);
    if (compressed) compressedBlocks++;

    const diskSize = Number(entry.diskSize);
    const origSize = Number(entry.origSize);
    totalDiskBytes += diskSize;
    totalOrigBytes += origSize;

    const ch =
      byPrimaryBlock.get(entry.name) ??
      videoByIndexBlock.get(entry.name) ??
      byTimeBlock.get(entry.name);

    const shardCt = contentTypeName(entry.contentType);
    let ctLabel = shardCt;
    if (entry.contentType === CONTENT_TYPE_VIDEO) {
      ctLabel = ch?.content_type ? `video (${ch.content_type})` : 'video';
    } else if (entry.contentType === CONTENT_TYPE_BLOB && parsed.role === 'video_index') {
      ctLabel = 'blob (WVID)';
    } else if (entry.contentType === CONTENT_TYPE_UNKNOWN) {
      if (parsed.role === 'meta' || parsed.role === 'event') ctLabel = 'json';
      else if (parsed.role === 'video_index') ctLabel = 'blob (WVID)';
      else if (ch?.content_type) ctLabel = ch.content_type;
      else ctLabel = 'tensor';
    } else if (entry.contentType === CONTENT_TYPE_TENSOR && ch?.content_type) {
      ctLabel = `tensor (${ch.content_type})`;
    }

    let dtype = '—';
    let shape = '—';
    let vsRawVideoRatio: number | undefined;

    if (parsed.role === 'meta' || parsed.role === 'event') {
      dtype = 'json';
      shape = `${origSize} B`;
    } else if (parsed.role === 'video_index') {
      dtype = 'wvid.v1';
      const sigName = ch?.signal_block ?? (parsed.channelId ? `signal/${parsed.channelId}` : '');
      const vIdx = parsedVideoIndices.get(sigName);
      shape = vIdx ? `${vIdx.frameCount} frames (${vIdx.keyframeCount} KF)` : 'WVID';
    } else if (parsed.role === 'reward') {
      dtype = 'f32';
      shape = `[${Math.floor(origSize / 4)}]`;
    } else if (parsed.role === 'done' || parsed.role === 'truncation') {
      dtype = 'bool';
      shape = `[${origSize}]`;
    } else if (parsed.role === 'time_ticks') {
      dtype = 'i32';
      shape = `[${Math.floor(origSize / 4)}]`;
    } else if (parsed.role === 'time_timestamps_ns' || parsed.role === 'channel_time') {
      dtype = 'i64';
      shape = `[${Math.floor(origSize / 8)}]`;
    } else if (parsed.role === 'residual') {
      dtype = 'bitmask';
      const targetCh = parsed.channelId ? signalChannelById.get(parsed.channelId) : undefined;
      const d = targetCh ? shapeStepElements(targetCh.shape) : 1;
      const t = epMeta.length_T;
      const bytesPerDim = Math.ceil(Math.max(1, t) / 8);
      const isMulti =
        d > 1 && (origSize === d * bytesPerDim || origSize === d * (4 + bytesPerDim));
      shape = isMulti ? `[${t}, ${d}]` : `[${t}]`;
    } else if (ch) {
      dtype = ch.dtype;
      if (
        ch.modality === 'video' ||
        ch.video !== undefined ||
        entry.contentType === CONTENT_TYPE_VIDEO
      ) {
        const vm = ch.video;
        const vIdx = parsedVideoIndices.get(entry.name);
        const fCount = vIdx?.frameCount ?? ch.length ?? epMeta.length_T;
        const w = safePositiveInt(vm?.width) ?? ch.shape[1] ?? 0;
        const h = safePositiveInt(vm?.height) ?? ch.shape[0] ?? 0;
        const vmCodec = safeCodecString(vm?.codec, 'video');
        const vmFps = safeFinitePositiveNumber(vm?.fps) ?? 30;
        const vmGop = safePositiveInt(vm?.gop_size) ?? 1;
        shape = vm
          ? `${w}×${h} · ${vmCodec.toUpperCase()} @ ${vmFps}fps (GOP ${vmGop}, ${fCount}f)`
          : `[${fCount}, ${ch.shape.join(', ')}]`;
        const rawBytes = fCount * w * h * 3;
        if (origSize > 0 && rawBytes > 0) {
          vsRawVideoRatio = rawBytes / origSize;
        }
      } else {
        const elemSz = dtypeSize(ch.dtype);
        const stepElems = shapeStepElements(ch.shape);
        const steps = stepElems * elemSz > 0 ? Math.floor(origSize / (stepElems * elemSz)) : 0;
        shape =
          ch.shape.length > 0 ? `[${steps}, ${ch.shape.join(', ')}]` : `[${steps}]`;
      }
    } else if (parsed.role === 'omen' || parsed.role === 'uncert') {
      // Infer from target signal channel if omitted from meta/channels
      const targetCh = parsed.channelId ? signalChannelById.get(parsed.channelId) : undefined;
      dtype = targetCh?.dtype ?? 'f32';
      const elemSz = dtypeSize(dtype as DType);
      const t = epMeta.length_T > 0 ? epMeta.length_T : 1;
      const stepElems = t * elemSz > 0 ? Math.max(1, Math.floor(origSize / (t * elemSz))) : 1;
      shape = stepElems > 1 ? `[${t}, ${stepElems}]` : `[${t}]`;
    }

    const compressionRatio = diskSize > 0 && origSize > 0 ? origSize / diskSize : 1.0;

    return {
      index: idx,
      name: entry.name,
      namespace: parsed.namespace,
      role: parsed.role,
      channelId: parsed.channelId,
      codec,
      compressed,
      contentTypeCode: entry.contentType,
      shardContentType: shardCt,
      contentTypeLabel: ctLabel,
      dtype,
      shape,
      diskSize,
      diskSizeBigInt: entry.diskSize,
      origSize,
      origSizeBigInt: entry.origSize,
      compressionRatio,
      vsRawVideoRatio,
      checksumHex: `0x${entry.checksum.toString(16).padStart(8, '0')}`,
    };
  });

  // Load master timebase & per-channel timelines
  const tb = epMeta.timebase ?? { type: 'ticks' as const };
  const tickHz = typeof tb.tick_hz === 'number' && tb.tick_hz > 0 ? tb.tick_hz : null;
  const dtNs =
    typeof tb.dt_ns === 'number' && tb.dt_ns > 0
      ? tb.dt_ns
      : tickHz !== null
        ? Math.round(1e9 / tickHz)
        : null;
  const effectiveHz =
    tickHz ?? (dtNs !== null && dtNs > 0 ? Number((1e9 / dtNs).toFixed(3)) : null);
  const epochNsStr =
    typeof tb.epoch_ns_str === 'string' && tb.epoch_ns_str.length > 0 ? tb.epoch_ns_str : null;
  const originEpochNs = parseEpochOriginNs(epochNsStr ?? undefined);

  const ticks = reader.hasBlock(BLOCK_TIME_TICKS) ? await reader.getTimeTicks() : null;
  const rawTimestampsNs = reader.hasBlock(BLOCK_TIME_TIMESTAMPS_NS)
    ? await reader.getTimeTimestampsNs()
    : null;

  // Helper to load per-channel relative timestamps if present
  const channelRelNsCache = new Map<string, Float64Array | null>();
  let anyPerChannelTime = false;
  let maxObservedRelNs = 0;
  let maxChannelSamples = 0;

  const loadChannelRelNs = async (
    timeBlockName: string | undefined,
    fallbackBlockName?: string
  ): Promise<Float64Array | null> => {
    const key = timeBlockName ?? fallbackBlockName ?? '';
    if (!key) return null;
    if (channelRelNsCache.has(key)) return channelRelNsCache.get(key)!;
    if (!reader.hasBlock(key)) {
      channelRelNsCache.set(key, null);
      return null;
    }
    anyPerChannelTime = true;
    const raw = await reader.readBlock(key);
    const i64 = decodeInt64(raw);
    const rel = timestampsToRelativeNs(i64, originEpochNs);
    if (rel.length > 0 && rel[rel.length - 1] > maxObservedRelNs) {
      maxObservedRelNs = rel[rel.length - 1];
    }
    if (rel.length > maxChannelSamples) {
      maxChannelSamples = rel.length;
    }
    channelRelNsCache.set(key, rel);
    return rel;
  };

  // Build Camera Channels (raw RGB, depth, and v0.2 ContentTypeVideo)
  const cameras: InspectedCameraChannel[] = [];
  const cameraBlockNames = new Set<string>();

  for (const ch of reader.channelsMeta?.channels ?? []) {
    const sigBlk = ch.signal_block ?? signalBlock(ch.id);
    const sigEntry = reader.getEntry(sigBlk);
    if (!sigEntry) continue;

    const camKind = classifyVisualChannel(ch, sigEntry);
    if (!camKind) continue;

    cameraBlockNames.add(sigBlk);
    const perChanRelNs = await loadChannelRelNs(ch.time_block, `time/signal/${ch.id}`);

    if (camKind === 'video') {
      const idxBlk = ch.index_block ?? indexBlock(ch.id);
      const vIdx = parsedVideoIndices.get(sigBlk) ?? (await reader.getVideoIndex(ch.id));
      const ptsRelNs =
        perChanRelNs ??
        timestampsToRelativeNs(
          vIdx.entries.map((e) => e.ptsNs),
          originEpochNs
        );
      if (ptsRelNs.length > 0 && ptsRelNs[ptsRelNs.length - 1] > maxObservedRelNs) {
        maxObservedRelNs = ptsRelNs[ptsRelNs.length - 1];
      }
      if (vIdx.frameCount > maxChannelSamples) {
        maxChannelSamples = vIdx.frameCount;
      }
      if (vIdx.frameCount !== epMeta.length_T) {
        anyPerChannelTime = true;
      }

      const w = safePositiveInt(ch.video?.width) ?? ch.shape[1] ?? 0;
      const h = safePositiveInt(ch.video?.height) ?? ch.shape[0] ?? 0;
      const fps =
        safeFinitePositiveNumber(ch.video?.fps) ??
        safeFinitePositiveNumber(ch.sampling_rate_hz) ??
        safeFinitePositiveNumber(effectiveHz) ??
        30;
      const gopSize = safePositiveInt(ch.video?.gop_size) ?? 1;
      const codecFallback =
        typeof ch.content_type === 'string' && ch.content_type.startsWith('video/')
          ? ch.content_type.slice(6)
          : 'h264';
      const codec = safeCodecString(ch.video?.codec, codecFallback);
      const pixFmt =
        typeof ch.video?.pix_fmt === 'string' && ch.video.pix_fmt.length > 0
          ? ch.video.pix_fmt
          : 'yuv420p';
      const codecConfigB64 =
        typeof ch.video?.codec_config_b64 === 'string' && ch.video.codec_config_b64.length > 0
          ? ch.video.codec_config_b64
          : undefined;
      const bitstreamBytes = Number(sigEntry.origSize);
      const rawRgbEquivalentBytes = vIdx.frameCount * w * h * 3;
      const vsRgbCompressionRatio =
        bitstreamBytes > 0 && rawRgbEquivalentBytes > 0
          ? rawRgbEquivalentBytes / bitstreamBytes
          : 1.0;

      cameras.push({
        id: ch.id,
        kind: 'video',
        signalBlock: sigBlk,
        indexBlock: idxBlk,
        timeBlock: ch.time_block,
        dtype: ch.dtype,
        width: w,
        height: h,
        channels: 3,
        frameCount: vIdx.frameCount,
        samplingRateHz: fps,
        sampleRelNs: ptsRelNs,
        videoMeta: {
          codec,
          pix_fmt: pixFmt,
          width: w,
          height: h,
          gop_size: gopSize,
          fps,
          ...(codecConfigB64 ? { codec_config_b64: codecConfigB64 } : {}),
        },
        videoIndex: vIdx,
        videoSummary: {
          codec,
          pixFmt,
          width: w,
          height: h,
          fps,
          gopSize,
          codecConfigB64,
          frameCount: vIdx.frameCount,
          keyframeCount: vIdx.keyframeCount,
          keyframeIndices: [...vIdx.keyframeIndices],
          bitstreamBytes,
          rawRgbEquivalentBytes,
          vsRgbCompressionRatio,
        },
      });
    } else if (camKind === 'raw_rgb') {
      const h = ch.shape[0];
      const w = ch.shape[1];
      const c = ch.shape[2];
      const stepBytes = h * w * c;
      const frameCount = stepBytes > 0 ? Math.floor(Number(sigEntry.origSize) / stepBytes) : 0;
      if (frameCount > maxChannelSamples) maxChannelSamples = frameCount;

      cameras.push({
        id: ch.id,
        kind: 'raw_rgb',
        signalBlock: sigBlk,
        timeBlock: ch.time_block,
        dtype: ch.dtype,
        width: w,
        height: h,
        channels: c,
        frameCount,
        samplingRateHz: safeFinitePositiveNumber(ch.sampling_rate_hz),
        sampleRelNs: perChanRelNs,
      });
    } else {
      const h = ch.shape[0];
      const w = ch.shape[1];
      const stepBytes = h * w * dtypeSize(ch.dtype);
      const frameCount = stepBytes > 0 ? Math.floor(Number(sigEntry.origSize) / stepBytes) : 0;
      if (frameCount > maxChannelSamples) maxChannelSamples = frameCount;

      cameras.push({
        id: ch.id,
        kind: 'depth',
        signalBlock: sigBlk,
        timeBlock: ch.time_block,
        dtype: ch.dtype,
        width: w,
        height: h,
        channels: 1,
        frameCount,
        samplingRateHz: safeFinitePositiveNumber(ch.sampling_rate_hz),
        sampleRelNs: perChanRelNs,
      });
    }
  }

  // Decode Omen, Uncert, and Residual blocks grouped by target channelId
  const omensByChannel = new Map<string, OmenOverlaySeries[]>();
  const uncertsByChannel = new Map<string, UncertOverlaySeries[]>();
  const residualsByChannel = new Map<string, ResidualOverlaySeries>();

  for (const entry of entries) {
    const parsed = parseBlockRole(entry.name);
    if (parsed.role === 'omen' && parsed.channelId && parsed.modelId) {
      const chDef = byPrimaryBlock.get(entry.name);
      const targetSig = signalChannelById.get(parsed.channelId);
      const dt: DType = chDef?.dtype ?? targetSig?.dtype ?? 'f32';
      const elemSz = dtypeSize(dt);
      let dims = chDef
        ? shapeStepElements(chDef.shape)
        : targetSig
          ? shapeStepElements(targetSig.shape)
          : 1;
      const raw = await reader.readBlock(entry.name);
      if (raw.byteLength % (dims * elemSz) !== 0) {
        dims =
          epMeta.length_T > 0 && raw.byteLength % (epMeta.length_T * elemSz) === 0
            ? Math.max(1, raw.byteLength / (epMeta.length_T * elemSz))
            : 1;
      }
      const decoded = decodeNumericTensor(raw, dt, dims);
      const relNs = await loadChannelRelNs(
        chDef?.time_block,
        `time/omen/${parsed.channelId}/${parsed.modelId}`
      );
      if (decoded.steps > maxChannelSamples) maxChannelSamples = decoded.steps;

      const list = omensByChannel.get(parsed.channelId) ?? [];
      list.push({
        blockName: entry.name,
        channelId: parsed.channelId,
        modelId: parsed.modelId,
        dtype: dt,
        steps: decoded.steps,
        dims: decoded.dims,
        values: decoded.values,
        min: decoded.min,
        max: decoded.max,
        sampleRelNs: relNs,
      });
      omensByChannel.set(parsed.channelId, list);
    } else if (
      parsed.role === 'uncert' &&
      parsed.channelId &&
      parsed.modelId &&
      parsed.uncertType
    ) {
      const chDef = byPrimaryBlock.get(entry.name);
      const targetSig = signalChannelById.get(parsed.channelId);
      const dt: DType = chDef?.dtype ?? targetSig?.dtype ?? 'f32';
      const elemSz = dtypeSize(dt);
      const raw = await reader.readBlock(entry.name);
      let dims = chDef
        ? shapeStepElements(chDef.shape)
        : epMeta.length_T > 0 && raw.byteLength % (epMeta.length_T * elemSz) === 0
          ? Math.max(1, raw.byteLength / (epMeta.length_T * elemSz))
          : 1;
      if (raw.byteLength % (dims * elemSz) !== 0) {
        dims = 1;
      }
      const decoded = decodeNumericTensor(raw, dt, dims);
      const relNs = await loadChannelRelNs(
        chDef?.time_block,
        `time/uncert/${parsed.channelId}/${parsed.modelId}/${parsed.uncertType}`
      );

      const list = uncertsByChannel.get(parsed.channelId) ?? [];
      list.push({
        blockName: entry.name,
        channelId: parsed.channelId,
        modelId: parsed.modelId,
        uncertType: parsed.uncertType,
        dtype: dt,
        steps: decoded.steps,
        dims: decoded.dims,
        values: decoded.values,
        sampleRelNs: relNs,
      });
      uncertsByChannel.set(parsed.channelId, list);
    } else if (parsed.role === 'residual' && parsed.channelId) {
      const packed = await reader.readBlock(entry.name);
      const targetSig = signalChannelById.get(parsed.channelId);
      const candidateD = targetSig ? shapeStepElements(targetSig.shape) : 1;
      const steps = epMeta.length_T > 0 ? epMeta.length_T : Math.max(1, maxChannelSamples);
      const bytesPerDim = Math.ceil(steps / 8);

      const isMultiDim =
        candidateD > 1 &&
        (packed.byteLength === candidateD * bytesPerDim ||
          packed.byteLength === candidateD * (4 + bytesPerDim));

      if (isMultiDim) {
        const rows = unpackMultiDimResidualBits(
          packed,
          steps,
          candidateD,
          wshardMeta.residual_encoding
        );
        const flat = new Int8Array(steps * candidateD);
        for (let t = 0; t < steps; t++) {
          flat.set(rows[t], t * candidateD);
        }
        residualsByChannel.set(parsed.channelId, {
          blockName: entry.name,
          channelId: parsed.channelId,
          residualKind: parsed.residualKind ?? 'sign2nddiff',
          steps,
          dims: candidateD,
          signs: flat,
        });
      } else if (packed.byteLength >= bytesPerDim) {
        const signs1D = unpackResidualBits(packed, steps);
        residualsByChannel.set(parsed.channelId, {
          blockName: entry.name,
          channelId: parsed.channelId,
          residualKind: parsed.residualKind ?? 'sign2nddiff',
          steps,
          dims: 1,
          signs: signs1D,
        });
      }
    }
  }

  // Decode plottable Signal, Action, Standalone Omen, and Control tracks
  const plots: InspectedPlotTrack[] = [];
  const consumedOmenChannels = new Set<string>();

  for (const entry of entries) {
    if (cameraBlockNames.has(entry.name)) continue;
    const parsed = parseBlockRole(entry.name);

    if ((parsed.role === 'signal' || parsed.role === 'action') && parsed.channelId) {
      const chDef = byPrimaryBlock.get(entry.name);
      if (!chDef) continue;

      const dims = shapeStepElements(chDef.shape);
      // Skip giant spatial tensors (> 64 dims per step) from curve plots unless 1-D vector
      if (dims > 128) continue;

      const raw = await reader.readBlock(entry.name);
      const decoded = decodeNumericTensor(raw, chDef.dtype, dims);
      const lanePrefix = parsed.role === 'signal' ? 'signal' : 'action';
      const relNs = await loadChannelRelNs(
        chDef.time_block,
        `time/${lanePrefix}/${parsed.channelId}`
      );
      if (decoded.steps > maxChannelSamples) maxChannelSamples = decoded.steps;
      if (epMeta.length_T > 0 && decoded.steps !== epMeta.length_T) {
        anyPerChannelTime = true;
      }

      const omenOverlays =
        parsed.role === 'signal' ? (omensByChannel.get(parsed.channelId) ?? []) : [];
      const uncertOverlays =
        parsed.role === 'signal' ? (uncertsByChannel.get(parsed.channelId) ?? []) : [];
      const residualOverlay =
        parsed.role === 'signal' ? (residualsByChannel.get(parsed.channelId) ?? null) : null;

      if (parsed.role === 'signal') {
        consumedOmenChannels.add(parsed.channelId);
      }

      // Expand plot min/max range to cover omen ± std overlays
      let min = decoded.min;
      let max = decoded.max;
      for (const om of omenOverlays) {
        if (om.min < min) min = om.min;
        if (om.max > max) max = om.max;
      }
      for (const un of uncertOverlays) {
        let maxBand = 0;
        for (let i = 0; i < un.values.length; i++) {
          const v = un.values[i];
          if (Number.isFinite(v) && v > 0) {
            const b = un.uncertType === 'variance' ? Math.sqrt(v) : v;
            if (b > maxBand) maxBand = b;
          }
        }
        min -= maxBand;
        max += maxBand;
      }

      plots.push({
        id: entry.name,
        blockName: entry.name,
        lane: parsed.role,
        channelId: parsed.channelId,
        dtype: chDef.dtype,
        steps: decoded.steps,
        dims: decoded.dims,
        shape: [...chDef.shape],
        unit: chDef.unit,
        samplingRateHz: safeFinitePositiveNumber(chDef.sampling_rate_hz),
        values: decoded.values,
        min,
        max,
        sampleRelNs: relNs,
        omenOverlays,
        uncertOverlays,
        residualOverlay,
      });
    }
  }

  // Standalone omen/* tracks (e.g. latent_action/genie3 or derived overlay shards without signal/*)
  for (const [channelId, omenList] of omensByChannel.entries()) {
    if (consumedOmenChannels.has(channelId) || omenList.length === 0) continue;
    const primaryOmen = omenList[0];
    const uncertOverlays = uncertsByChannel.get(channelId) ?? [];
    const residualOverlay = residualsByChannel.get(channelId) ?? null;

    let min = primaryOmen.min;
    let max = primaryOmen.max;
    for (const om of omenList) {
      if (om.min < min) min = om.min;
      if (om.max > max) max = om.max;
    }
    for (const un of uncertOverlays) {
      let maxBand = 0;
      for (let i = 0; i < un.values.length; i++) {
        const v = un.values[i];
        if (Number.isFinite(v) && v > 0) {
          const b = un.uncertType === 'variance' ? Math.sqrt(v) : v;
          if (b > maxBand) maxBand = b;
        }
      }
      min -= maxBand;
      max += maxBand;
    }

    plots.push({
      id: primaryOmen.blockName,
      blockName: primaryOmen.blockName,
      lane: 'omen',
      channelId,
      dtype: primaryOmen.dtype,
      steps: primaryOmen.steps,
      dims: primaryOmen.dims,
      shape: primaryOmen.dims > 1 ? [primaryOmen.dims] : [],
      values: primaryOmen.values,
      min,
      max,
      sampleRelNs: primaryOmen.sampleRelNs,
      omenOverlays: omenList,
      uncertOverlays,
      residualOverlay,
    });
  }

  // Control track: reward + done + truncation markers
  const rewards = await reader.getRewardOrNull();
  const doneFlags = await reader.getDoneOrNull();
  const truncationFlags = await reader.getTruncationOrNull();

  if (rewards !== null || doneFlags !== null || truncationFlags !== null) {
    const controlSteps =
      rewards?.length ?? doneFlags?.length ?? truncationFlags?.length ?? epMeta.length_T;
    const vals = new Float64Array(controlSteps);
    let min = Infinity;
    let max = -Infinity;
    let cumReward = 0;

    if (rewards !== null) {
      for (let i = 0; i < rewards.length; i++) {
        const r = rewards[i];
        vals[i] = r;
        if (Number.isFinite(r)) {
          cumReward += r;
          if (r < min) min = r;
          if (r > max) max = r;
        }
      }
    } else {
      min = 0;
      max = 1;
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      min = 0;
      max = 1;
    }

    const doneIndices: number[] = [];
    if (doneFlags) {
      for (let i = 0; i < doneFlags.length; i++) {
        if (doneFlags[i]) doneIndices.push(i);
      }
    }
    const truncationIndices: number[] = [];
    if (truncationFlags) {
      for (let i = 0; i < truncationFlags.length; i++) {
        if (truncationFlags[i]) truncationIndices.push(i);
      }
    }

    const rewardRelNs = await loadChannelRelNs('time/reward');
    plots.push({
      id: 'control/reward',
      blockName: rewards !== null ? 'reward' : doneFlags !== null ? 'done' : 'truncation',
      lane: 'control',
      channelId: 'reward',
      dtype: rewards !== null ? 'f32' : 'bool',
      steps: controlSteps,
      dims: 1,
      shape: [],
      values: vals,
      min,
      max,
      sampleRelNs: rewardRelNs,
      omenOverlays: [],
      uncertOverlays: [],
      residualOverlay: null,
      doneFlags,
      truncationFlags,
      doneIndices,
      truncationIndices,
      cumulativeReward: rewards !== null ? cumReward : undefined,
    });
  }

  // Event tracks (`event/*`, wshard.event.v1)
  const rawEvents = reader.events;
  for (const track of Object.values(rawEvents)) {
    for (const seg of track.segments) {
      if (seg.end_ns > maxObservedRelNs) {
        maxObservedRelNs = seg.end_ns;
      }
    }
  }

  // Construct unified TimelineModel
  const totalSteps =
    epMeta.length_T > 0
      ? epMeta.length_T
      : maxChannelSamples > 0
        ? Math.min(1000, maxChannelSamples)
        : 1;

  let stepRelNs: Float64Array;
  if (rawTimestampsNs !== null && rawTimestampsNs.length === totalSteps) {
    stepRelNs = timestampsToRelativeNs(rawTimestampsNs, originEpochNs);
  } else if (epMeta.length_T > 0) {
    const stepDt = dtNs ?? 33_333_333;
    stepRelNs = new Float64Array(totalSteps);
    for (let i = 0; i < totalSteps; i++) {
      stepRelNs[i] = i * stepDt;
    }
  } else {
    stepRelNs = new Float64Array(totalSteps);
    const span = maxObservedRelNs > 0 ? maxObservedRelNs : (totalSteps - 1) * 33_333_333;
    for (let i = 0; i < totalSteps; i++) {
      stepRelNs[i] = totalSteps > 1 ? (i / (totalSteps - 1)) * span : 0;
    }
  }

  const timelineEndNs = stepRelNs.length > 0 ? stepRelNs[stepRelNs.length - 1] : 0;
  const durationNs = Math.max(timelineEndNs, maxObservedRelNs);

  const timeline: TimelineModel = {
    totalSteps,
    stepRelNs,
    durationNs,
    originEpochNs,
    isMultiRate: anyPerChannelTime,
    hasTimestampsNs: rawTimestampsNs !== null || anyPerChannelTime,
    ticks,
    rawTimestampsNs,
  };

  // Finalize EventTracks with normalized [0..1] span fractions
  const eventTracks: InspectedEventTrack[] = Object.keys(rawEvents)
    .sort()
    .map((trackName) => {
      const tr: EventTrack = rawEvents[trackName];
      const denom = durationNs > 0 ? durationNs : 1;
      const spans: InspectedEventSpan[] = tr.segments.map((seg: EventSegment, idx: number) => ({
        index: idx,
        label: seg.label,
        startNs: seg.start_ns,
        endNs: seg.end_ns,
        startFrac: Math.max(0, Math.min(1, seg.start_ns / denom)),
        endFrac: Math.max(0, Math.min(1, seg.end_ns / denom)),
        isPoint: seg.start_ns === seg.end_ns,
        meta: seg.meta,
      }));
      return {
        name: trackName,
        blockName: `event/${trackName}`,
        schema: tr.schema,
        spans,
      };
    });

  const wshardVersion = wshardMeta.version ?? wshardMeta.wshard_version ?? '0.1';
  const summary: EpisodeSummary = {
    episodeId: epMeta.episode_id,
    envId: epMeta.env_id ?? '',
    wshardVersion,
    endianness: wshardMeta.endianness ?? 'little',
    residualEdges: wshardMeta.residual_edges ?? 'pad',
    residualEncoding: wshardMeta.residual_encoding ?? 'raw',
    lengthT: epMeta.length_T,
    actionSpace: epMeta.action_space ?? null,
    fileSize: u8.byteLength,
    totalBlocks: entries.length,
    compressedBlocks,
    totalDiskBytes,
    totalOrigBytes,
    overallCompressionRatio: totalDiskBytes > 0 ? totalOrigBytes / totalDiskBytes : 1.0,
    header: {
      version: hdr.version,
      role: hdr.role,
      flags: hdr.flags,
      alignment: hdr.alignment,
      compressionDefault: compDefault,
      entryCount: hdr.entryCount,
      hasChecksums: (hdr.flags & SHARD_FLAG_HAS_CHECKSUMS) !== 0,
      hasContentTypes: (hdr.flags & SHARD_FLAG_HAS_CONTENT_TYPES) !== 0,
    },
    timebase: {
      type: tb.type ?? 'ticks',
      tickHz,
      effectiveHz,
      dtNs,
      epochNsStr,
    },
    identity,
    provenance: reader.provenanceMeta,
    overlay: reader.overlayMeta,
    models: reader.modelsMeta?.models ?? [],
  };

  return {
    reader,
    summary,
    blocks,
    timeline,
    cameras,
    plots,
    eventTracks,
    async close(): Promise<void> {
      await reader.close();
    },
  };
}

// ============================================================
// Frame Extraction, Video GOP Seek, and Synchronized Snapshots
// ============================================================

/**
 * Extract an RGBA (`width * height * 4`) frame buffer for a `raw_rgb` or `depth`
 * camera channel at `stepIdx` (lazily caching the decompressed tensor block once).
 */
export async function extractCameraRgbaFrame(
  inspected: InspectedEpisode,
  channelId: string,
  stepIdx: number
): Promise<ExtractedRgbaFrame> {
  const cam = inspected.cameras.find((c) => c.id === channelId);
  if (!cam) {
    throw new Error(`Camera channel not found: ${channelId}`);
  }
  if (cam.kind === 'video') {
    throw new Error(
      `Camera "${channelId}" is ContentTypeVideo; use inspectVideoFrameGop() instead`
    );
  }

  const clampedStep = Math.max(0, Math.min(inspected.timeline.totalSteps - 1, stepIdx));
  const queryRelNs = inspected.timeline.stepRelNs[clampedStep] ?? 0;
  const { index: frameIdx, valid, relNs } = resolveCausalSample(
    cam.sampleRelNs,
    cam.frameCount,
    queryRelNs,
    clampedStep,
    inspected.timeline.totalSteps
  );

  const w = cam.width;
  const h = cam.height;
  const pixelCount = w * h;
  const rgba = new Uint8Array(pixelCount * 4);

  if (cam.frameCount === 0 || !valid || frameIdx === null) {
    for (let p = 0; p < pixelCount; p++) {
      rgba[p * 4 + 3] = 255;
    }
    return {
      channelId: cam.id,
      kind: cam.kind,
      width: w,
      height: h,
      rgba,
      sourceFrameIdx: null,
      frameCount: cam.frameCount,
      relNs,
      valid: false,
    };
  }

  if (!cam._cachedRawBytes) {
    cam._cachedRawBytes = await inspected.reader.readBlock(cam.signalBlock);
  }
  const raw = cam._cachedRawBytes;

  if (cam.kind === 'raw_rgb') {
    const c = cam.channels;
    const frameBytes = pixelCount * c;
    const base = frameIdx * frameBytes;
    if (base + frameBytes > raw.byteLength) {
      throw new RangeError(`RGB frame ${frameIdx} out of bounds for ${cam.signalBlock}`);
    }
    if (c === 3) {
      for (let p = 0; p < pixelCount; p++) {
        const s = base + p * 3;
        const d = p * 4;
        rgba[d] = raw[s];
        rgba[d + 1] = raw[s + 1];
        rgba[d + 2] = raw[s + 2];
        rgba[d + 3] = 255;
      }
    } else if (c === 4) {
      rgba.set(raw.subarray(base, base + frameBytes));
    } else {
      for (let p = 0; p < pixelCount; p++) {
        const g = raw[base + p];
        const d = p * 4;
        rgba[d] = g;
        rgba[d + 1] = g;
        rgba[d + 2] = g;
        rgba[d + 3] = 255;
      }
    }
  } else {
    // Depth map colormap normalization
    const elemSz = dtypeSize(cam.dtype);
    const frameBytes = pixelCount * elemSz;
    const base = frameIdx * frameBytes;
    const slice = raw.subarray(base, base + frameBytes);
    const decoded = decodeNumericTensor(slice, cam.dtype, 1);
    const span = decoded.max > decoded.min ? decoded.max - decoded.min : 1;
    for (let p = 0; p < pixelCount; p++) {
      const v = decoded.values[p];
      const norm = Number.isFinite(v) ? Math.max(0, Math.min(1, (v - decoded.min) / span)) : 0;
      const d = p * 4;
      // High-contrast Viridis-like perceptual depth ramp
      rgba[d] = Math.round(68 + norm * 185);
      rgba[d + 1] = Math.round(1 + norm * 220);
      rgba[d + 2] = Math.round(84 + (1 - Math.abs(norm - 0.5) * 2) * 140);
      rgba[d + 3] = 255;
    }
  }

  return {
    channelId: cam.id,
    kind: cam.kind,
    width: w,
    height: h,
    rgba,
    sourceFrameIdx: frameIdx,
    frameCount: cam.frameCount,
    relNs,
    valid,
  };
}

/**
 * Resolve the causal video frame for `stepIdx` and slice ONLY its minimal
 * enclosing GOP packets via `reader.getVideoGopPackets(cam.id, frameIdx)`.
 */
export async function inspectVideoFrameGop(
  inspected: InspectedEpisode,
  channelId: string,
  stepIdx: number
): Promise<InspectedVideoFrameGop> {
  const cam = inspected.cameras.find((c) => c.id === channelId);
  if (!cam || cam.kind !== 'video' || !cam.videoIndex || !cam.videoMeta) {
    throw new Error(`Video camera channel not found: ${channelId}`);
  }

  const clampedStep = Math.max(0, Math.min(inspected.timeline.totalSteps - 1, stepIdx));
  const queryRelNs = inspected.timeline.stepRelNs[clampedStep] ?? 0;
  const { index: frameIdx, valid, relNs } = resolveCausalSample(
    cam.sampleRelNs,
    cam.frameCount,
    queryRelNs,
    clampedStep,
    inspected.timeline.totalSteps
  );

  if (cam.frameCount === 0) {
    throw new Error(`Video channel "${channelId}" has 0 frames`);
  }

  const codecStr = safeCodecString(cam.videoMeta.codec, 'h264');

  if (!valid || frameIdx === null) {
    return {
      channelId: cam.id,
      codec: codecStr,
      width: cam.width,
      height: cam.height,
      sourceFrameIdx: null,
      frameCount: cam.frameCount,
      ptsNs: 0n,
      relNs,
      isKeyframe: false,
      valid: false,
      gop: {
        keyframeIdx: 0,
        frameIdx: 0,
        byteOffset: 0,
        byteOffsetBigInt: 0n,
        byteLen: 0,
        byteLenBigInt: 0n,
        packetCount: 0,
      },
      packets: [],
      targetPacket: new Uint8Array(0),
      packetHeaderHex: '',
      webCodecsConfigs: [],
    };
  }

  const { gop, packets } = await inspected.reader.getVideoGopPackets(cam.id, frameIdx);
  const targetEntry = cam.videoIndex.entries[frameIdx];
  const targetPacket = packets[packets.length - 1].data;
  const firstKeyframePacket = packets[0]?.data;

  const previewLen = Math.min(16, targetPacket.byteLength);
  const packetHeaderHex = Array.from(targetPacket.subarray(0, previewLen))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join(' ');

  const webCodecsConfigs = buildWebCodecsCandidateConfigs(cam.videoMeta, firstKeyframePacket);

  return {
    channelId: cam.id,
    codec: codecStr,
    width: cam.width,
    height: cam.height,
    sourceFrameIdx: frameIdx,
    frameCount: cam.frameCount,
    ptsNs: targetEntry.ptsNs,
    relNs,
    isKeyframe: targetEntry.isKeyframe,
    valid,
    gop,
    packets,
    targetPacket,
    packetHeaderHex,
    webCodecsConfigs,
  };
}

/**
 * Query active event segments across all `event/*` tracks at `queryRelNs`
 * using half-open `[start_ns, end_ns)` semantics (and exact match for point events).
 */
export function getActiveEventsAtNs(
  eventTracks: readonly InspectedEventTrack[],
  queryRelNs: number
): Array<{ trackName: string; segment: InspectedEventSpan }> {
  const active: Array<{ trackName: string; segment: InspectedEventSpan }> = [];
  for (const tr of eventTracks) {
    for (const seg of tr.spans) {
      const hit = seg.isPoint
        ? queryRelNs === seg.startNs
        : queryRelNs >= seg.startNs && queryRelNs < seg.endNs;
      if (hit) {
        active.push({ trackName: tr.name, segment: seg });
      }
    }
  }
  return active;
}

/**
 * Compute synchronized values across all timelines, cameras, plots, omens/uncerts/residuals,
 * and event tracks at scrubber step `stepIdx`.
 */
export function getSnapshotAtStep(inspected: InspectedEpisode, stepIdx: number): StepSnapshot {
  const totalSteps = inspected.timeline.totalSteps;
  const clamped = Math.max(0, Math.min(totalSteps - 1, stepIdx));
  const relNs = inspected.timeline.stepRelNs[clamped] ?? 0;

  const activeEvents = getActiveEventsAtNs(inspected.eventTracks, relNs);

  const cameraFrames = inspected.cameras.map((cam) => {
    const resolved = resolveCausalSample(
      cam.sampleRelNs,
      cam.frameCount,
      relNs,
      clamped,
      totalSteps
    );
    return {
      channelId: cam.id,
      kind: cam.kind,
      sourceFrameIdx: resolved.valid && resolved.index !== null ? resolved.index : null,
      frameCount: cam.frameCount,
      valid: resolved.valid && resolved.index !== null,
    };
  });

  const readouts: StepChannelReadout[] = inspected.plots.map((plot) => {
    const resolved = resolveCausalSample(
      plot.sampleRelNs,
      plot.steps,
      relNs,
      clamped,
      totalSteps
    );
    const isValid = resolved.valid && resolved.index !== null;
    const sIdx = isValid ? resolved.index : null;
    const vals: number[] = [];
    if (isValid && sIdx !== null && plot.steps > 0) {
      const base = sIdx * plot.dims;
      for (let d = 0; d < plot.dims; d++) {
        vals.push(plot.values[base + d]);
      }
    }

    const omenValues =
      plot.omenOverlays.length > 0
        ? plot.omenOverlays.map((om) => {
            const omRes = resolveCausalSample(
              om.sampleRelNs,
              om.steps,
              relNs,
              clamped,
              totalSteps
            );
            const omVals: number[] = [];
            let stdBand: number[] | undefined;
            if (omRes.valid && omRes.index !== null && om.steps > 0) {
              for (let d = 0; d < om.dims; d++) {
                omVals.push(om.values[omRes.index * om.dims + d]);
              }
              const matchingUncert = plot.uncertOverlays.find((u) => u.modelId === om.modelId);
              if (matchingUncert && matchingUncert.steps > 0) {
                const uRes = resolveCausalSample(
                  matchingUncert.sampleRelNs,
                  matchingUncert.steps,
                  relNs,
                  clamped,
                  totalSteps
                );
                if (uRes.valid && uRes.index !== null) {
                  stdBand = [];
                  for (let d = 0; d < om.dims; d++) {
                    const uDim = matchingUncert.dims === om.dims ? d : 0;
                    const rawU = matchingUncert.values[uRes.index * matchingUncert.dims + uDim];
                    const std =
                      matchingUncert.uncertType === 'variance'
                        ? Math.sqrt(Math.max(0, rawU))
                        : Math.abs(rawU);
                    stdBand.push(std);
                  }
                }
              }
            }
            return { modelId: om.modelId, values: omVals, stdBand };
          })
        : undefined;

    let residualSigns: number[] | undefined;
    if (isValid && sIdx !== null && plot.residualOverlay && sIdx < plot.residualOverlay.steps) {
      residualSigns = [];
      const rDims = plot.residualOverlay.dims;
      for (let d = 0; d < rDims; d++) {
        residualSigns.push(plot.residualOverlay.signs[sIdx * rDims + d]);
      }
    }

    return {
      trackId: plot.id,
      blockName: plot.blockName,
      lane: plot.lane,
      sampleIdx: sIdx,
      valid: isValid,
      values: vals,
      omenValues,
      residualSigns,
      done: isValid && sIdx !== null && plot.doneFlags ? Boolean(plot.doneFlags[sIdx]) : undefined,
      truncated:
        isValid && sIdx !== null && plot.truncationFlags
          ? Boolean(plot.truncationFlags[sIdx])
          : undefined,
    };
  });

  return {
    stepIdx: clamped,
    totalSteps,
    relNs,
    timeSec: relNs / 1e9,
    tick: inspected.timeline.ticks ? (inspected.timeline.ticks[clamped] ?? clamped) : null,
    rawTimestampNs: inspected.timeline.rawTimestampsNs
      ? (inspected.timeline.rawTimestampsNs[clamped] ?? null)
      : null,
    activeEvents,
    cameraFrames,
    readouts,
  };
}
