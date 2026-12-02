/**
 * W-SHARD type definitions.
 *
 * W-SHARD v0.1 / v0.2: World-Model & Robotics Episode Shard format.
 * Built on Shard v2 container format with role=0x05.
 *
 * Works in both Node.js (returning Buffer) and browser environments
 * (falling back cleanly to Uint8Array + DataView when global Buffer is absent).
 */

const HAS_NODE_BUFFER = typeof Buffer !== 'undefined';
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false });
const UTF8_DECODER_FATAL = new TextDecoder('utf-8', { fatal: true });
const UTF8_ENCODER = new TextEncoder();

/**
 * Allocate zero-initialized byte buffer (Node Buffer when available, Uint8Array in browser).
 */
export function allocBytes(size: number): Buffer {
  if (!Number.isInteger(size) || size < 0) {
    throw new RangeError(`Invalid allocation size: ${size}`);
  }
  if (HAS_NODE_BUFFER) {
    return Buffer.alloc(size);
  }
  return new Uint8Array(size) as unknown as Buffer;
}

/**
 * Wrap or copy bytes into Buffer (Node) or Uint8Array (browser).
 */
export function toBufferView(data: Uint8Array | ArrayBuffer): Buffer {
  const u8 = data instanceof Uint8Array ? data : new Uint8Array(data);
  if (HAS_NODE_BUFFER) {
    if (Buffer.isBuffer(u8)) {
      return u8;
    }
    return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength);
  }
  return u8 as unknown as Buffer;
}

/**
 * Convert ArrayBuffer or Uint8Array to Uint8Array view.
 */
export function toUint8Array(data: Uint8Array | ArrayBuffer): Uint8Array {
  return data instanceof Uint8Array ? data : new Uint8Array(data);
}

/**
 * Decode UTF-8 bytes strictly (throws on invalid UTF-8 sequences).
 */
export function decodeUtf8Strict(data: Uint8Array): string {
  return UTF8_DECODER_FATAL.decode(data);
}

/**
 * Decode UTF-8 bytes.
 */
export function decodeUtf8(data: Uint8Array): string {
  return UTF8_DECODER.decode(data);
}

/**
 * Encode UTF-8 string to bytes.
 */
export function encodeUtf8(s: string): Buffer {
  return toBufferView(UTF8_ENCODER.encode(s));
}

function viewOf(data: Uint8Array): DataView {
  return new DataView(data.buffer, data.byteOffset, data.byteLength);
}

// Magic bytes ("SHRD")
export const SHARD_MAGIC: Buffer = HAS_NODE_BUFFER
  ? Buffer.from('SHRD', 'ascii')
  : (new Uint8Array([0x53, 0x48, 0x52, 0x44]) as unknown as Buffer);

// Version
export const SHARD_VERSION_2 = 0x02;

// W-SHARD role in Shard v2
export const WSHARD_ROLE = 0x05;

// Packed bundle role in Shard v2 (v0.2 .wpack)
export const WPACK_ROLE = 0x09;

// Header and index sizes
export const SHARD_HEADER_SIZE = 64;
export const SHARD_INDEX_ENTRY_SIZE = 48;

// Default alignment (AVX-friendly)
export const DEFAULT_ALIGNMENT = 32;

// Security limits (matching Go shard_format.go & SECURITY.md)
export const MAX_ENTRY_COUNT = 10_000_000;
export const MAX_INDEX_SIZE = 1024 * 1024 * 1024;        // 1 GiB
export const MAX_STRING_TABLE_SIZE = 100 * 1024 * 1024;  // 100 MiB
export const MAX_DECOMPRESS_SIZE = 1024 * 1024 * 1024;    // 1 GiB

// Compression types
export const COMPRESS_NONE = 0x00;
export const COMPRESS_ZSTD = 0x01;
export const COMPRESS_LZ4 = 0x02;

// Content types (entry.reserved[0:2]) - Shard v2.1 / Robotics v0.2
export const CONTENT_TYPE_UNKNOWN = 0x0000;
export const CONTENT_TYPE_TENSOR = 0x0001;  // TensorV1 encoded tensor
export const CONTENT_TYPE_JSON = 0x0002;    // Standard JSON
export const CONTENT_TYPE_COWRIE = 0x0003;  // Cowrie binary format
export const CONTENT_TYPE_GLYPH = 0x0004;   // GLYPH text format
export const CONTENT_TYPE_TEXT = 0x0005;    // Plain text (UTF-8)
export const CONTENT_TYPE_IMAGE = 0x0006;   // Image (PNG, JPEG, etc.)
export const CONTENT_TYPE_AUDIO = 0x0007;   // Audio (WAV, MP3, etc.)
export const CONTENT_TYPE_VIDEO = 0x0008;   // Video (H.264, AV1, MJPEG)
export const CONTENT_TYPE_PROTO = 0x0009;   // Protocol Buffers
export const CONTENT_TYPE_BLOB = 0x000a;    // Opaque binary blob (e.g. WVID index)
export const CONTENT_TYPE_USER_BASE = 0x8000;

// Header flags
export const SHARD_FLAG_LITTLE_ENDIAN = 0x0002;
export const SHARD_FLAG_HAS_SCHEMA = 0x0010;
export const SHARD_FLAG_HAS_CHECKSUMS = 0x0020;
export const SHARD_FLAG_STREAMING = 0x0040;
export const SHARD_FLAG_HAS_CONTENT_TYPES = 0x0080;

// Index entry flags (offset 0x0E)
export const BLOCK_FLAG_COMPRESSED = 0x0001;
export const BLOCK_FLAG_ZSTD = 0x0002;
export const BLOCK_FLAG_LZ4 = 0x0004;
export const BLOCK_FLAG_CHUNKED = 0x0008;
export const KNOWN_BLOCK_FLAGS =
  BLOCK_FLAG_COMPRESSED | BLOCK_FLAG_ZSTD | BLOCK_FLAG_LZ4 | BLOCK_FLAG_CHUNKED;

// Namespace prefixes for block names
export const NS_META = 'meta';
export const NS_TIME = 'time';
export const NS_ACTION = 'action';
export const NS_SIGNAL = 'signal';
export const NS_INDEX = 'index';
export const NS_OMEN = 'omen';
export const NS_UNCERT = 'uncert';
export const NS_RESIDUAL = 'residual';
export const NS_EVENT = 'event';
export const NS_AUX = 'aux';
export const NS_DEBUG = 'debug';

// Special block names (no namespace)
export const BLOCK_REWARD = 'reward';
export const BLOCK_DONE = 'done';
export const BLOCK_TRUNCATION = 'truncation';

// Metadata block names
export const BLOCK_META_WSHARD = 'meta/wshard';
export const BLOCK_META_EPISODE = 'meta/episode';
export const BLOCK_META_CHANNELS = 'meta/channels';
export const BLOCK_META_MODELS = 'meta/models';
export const BLOCK_META_MANIFEST = 'meta/manifest';
export const BLOCK_META_IDENTITY = 'meta/identity';
export const BLOCK_META_PROVENANCE = 'meta/provenance';
export const BLOCK_META_OVERLAY = 'meta/overlay';

// Time block names
export const BLOCK_TIME_TICKS = 'time/ticks';
export const BLOCK_TIME_TIMESTAMPS_NS = 'time/timestamps_ns';

// Residual encoding identifiers (Gap 3: BITMASK integration)
export const RESIDUAL_ENCODING_RAW = 'raw';
export const RESIDUAL_ENCODING_COWRIE_BITMASK = 'cowrie_bitmask';

// Gap 5: VLA Multi-Modal modality constants
export const MODALITY_RGB = 'rgb';
export const MODALITY_DEPTH = 'depth';
export const MODALITY_LANGUAGE = 'language';
export const MODALITY_PROPRIOCEPTION = 'proprioception';
export const MODALITY_AUDIO = 'audio';
export const MODALITY_VIDEO = 'video';
export const MODALITY_POINTCLOUD = 'pointcloud';

export type Modality =
  | typeof MODALITY_RGB
  | typeof MODALITY_DEPTH
  | typeof MODALITY_LANGUAGE
  | typeof MODALITY_PROPRIOCEPTION
  | typeof MODALITY_AUDIO
  | typeof MODALITY_VIDEO
  | typeof MODALITY_POINTCLOUD;

// Gap 2: Latent Action Storage constants
export const LATENT_ACTION_CHANNEL = 'latent_action';
export const LATENT_CODEBOOK_CHANNEL = 'latent_action_codebook';

/**
 * Get the shard v2 content type code for a modality.
 */
export function modalityContentType(m: Modality): number {
  switch (m) {
    case MODALITY_RGB: return CONTENT_TYPE_IMAGE;
    case MODALITY_DEPTH: return CONTENT_TYPE_TENSOR;
    case MODALITY_LANGUAGE: return CONTENT_TYPE_TEXT;
    case MODALITY_PROPRIOCEPTION: return CONTENT_TYPE_TENSOR;
    case MODALITY_AUDIO: return CONTENT_TYPE_AUDIO;
    case MODALITY_VIDEO: return CONTENT_TYPE_VIDEO;
    case MODALITY_POINTCLOUD: return CONTENT_TYPE_TENSOR;
    default: return CONTENT_TYPE_UNKNOWN;
  }
}

/**
 * Construct a latent action omen block path.
 */
export function latentActionBlock(modelID: string): string {
  return blockPath(NS_OMEN, LATENT_ACTION_CHANNEL, modelID);
}

/**
 * Construct a latent action codebook omen block path.
 */
export function latentCodebookBlock(modelID: string): string {
  return blockPath(NS_OMEN, LATENT_CODEBOOK_CHANNEL, modelID);
}

/**
 * Construct a multi-modal signal block path.
 */
export function multiModalSignalBlock(group: string, modality: Modality): string {
  return blockPath(NS_SIGNAL, group, modality);
}

/**
 * Compression type enumeration.
 */
export type CompressionType = 'none' | 'zstd' | 'lz4';

/**
 * Compression level enumeration.
 */
export type CompressionLevel = 'fastest' | 'default' | 'best';

/**
 * Data types for tensors (13 total, matching Python DType enum).
 */
export type DType =
  | 'f32' | 'f64' | 'f16' | 'bf16'
  | 'i32' | 'i64' | 'i16' | 'i8'
  | 'u8' | 'u16' | 'u32' | 'u64'
  | 'bool';

/**
 * Get byte size for a dtype.
 * Throws on unknown dtype to prevent silent corruption.
 */
export function dtypeSize(dt: DType): number {
  switch (dt) {
    case 'f64':
    case 'i64':
    case 'u64':
      return 8;
    case 'f32':
    case 'i32':
    case 'u32':
      return 4;
    case 'f16':
    case 'bf16':
    case 'i16':
    case 'u16':
      return 2;
    case 'i8':
    case 'u8':
    case 'bool':
      return 1;
    default:
      throw new Error(`Unknown dtype: '${String(dt)}'`);
  }
}

/**
 * Shard v2 header (64 bytes).
 */
export interface ShardHeader {
  magic: Buffer;
  version: number;
  role: number;
  flags: number;
  alignment: number;
  compressionDefault: number;
  indexEntrySize: number;
  entryCount: number;
  stringTableOffset: bigint;
  dataSectionOffset: bigint;
  schemaOffset: bigint;
  totalFileSize: bigint;
}

/**
 * Shard v2 index entry (48 bytes).
 */
export interface IndexEntry {
  nameHash: bigint;
  nameOffset: number;
  nameLen: number;
  flags: number;
  dataOffset: bigint;
  diskSize: bigint;
  origSize: bigint;
  checksum: number;
  contentType: number; // Lower 16 bits of reserved field (v2.1 / v0.2)
  tagBits?: number;    // Upper 16 bits of reserved field
  name: string;        // Populated after reading string table
}

/**
 * W-SHARD metadata (meta/wshard block).
 */
export interface WShardMeta {
  format: string;
  version?: string;
  wshard_version?: string;
  endianness?: 'little' | 'big';
  residual_edges?: 'pad' | 'overlap';
  residual_encoding?: string;
  schema_hash?: string;
  schema_hash_kind?: string;
}

/**
 * Timebase metadata.
 */
export interface TimebaseMeta {
  type: 'ticks' | 'timestamps_ns';
  dt_ns?: number;
  tick_hz?: number;
  epoch_ns_str?: string;
}

/**
 * Episode metadata (meta/episode block).
 */
export interface EpisodeMeta {
  episode_id: string;
  length_T: number;
  source?: string;
  env_id?: string;
  timebase: TimebaseMeta;
  action_space?: 'discrete' | 'continuous';
  chunk_index?: number;
  total_chunks?: number;
  timestep_range?: [number, number];
  metadata?: Record<string, unknown>;
}

/**
 * Video codec metadata on a video channel (ROBOTICS_V02_SPEC.md §1.5).
 */
export interface VideoMeta {
  codec: 'h264' | 'av1' | 'mjpeg' | string;
  pix_fmt: string;
  width: number;
  height: number;
  gop_size: number;
  fps: number;
  codec_config_b64?: string;
}

/**
 * Channel definition (meta/channels entry).
 */
export interface ChannelDef {
  id: string;
  dtype: DType;
  shape: number[];
  signal_block?: string;
  index_block?: string;
  time_block?: string;
  length?: number;
  unit?: string;
  description?: string;
  modality?: Modality;
  sampling_rate_hz?: number;
  content_type?: string;
  video?: VideoMeta;
}

/**
 * Channels metadata (meta/channels block).
 */
export interface ChannelsMeta {
  channels: ChannelDef[];
}

/**
 * Model definition.
 */
export interface ModelDef {
  id: string;
  name: string;
  type?: string;
  version?: string;
  latent_dim?: number;
  codebook_size?: number;
  action_type?: 'continuous' | 'discrete' | 'vq';
}

/**
 * Models metadata (meta/models block).
 */
export interface ModelsMeta {
  models: ModelDef[];
}

/**
 * Content identity block (meta/identity).
 */
export interface IdentityMeta {
  v: number;
  leaf: string;
  entries: Record<string, string>;
}

/**
 * Run provenance block (meta/provenance).
 */
export interface ProvenanceMeta {
  v: number;
  run_id: string;
  epoch: number;
  first_seq: number;
  last_seq: number;
  start_state: string;
  end_state: string;
  prev_identity: string;
  source: Record<string, string>;
}

/**
 * Derived overlay link metadata (meta/overlay, ROBOTICS_V02_SPEC.md §3.1).
 */
export interface OverlayMeta {
  schema: 'wshard.overlay.v1';
  parent_identity: string;
  parent_episode_id: string;
  overlay_kind: string;
  allow_override: boolean;
}

/**
 * Single event/subtask segment in an event/* track (ROBOTICS_V02_SPEC.md §2.3).
 */
export interface EventSegment {
  start_ns: number;
  end_ns: number;
  label: string;
  meta: Record<string, unknown>;
}

/**
 * Decoded event/* track (wshard.event.v1).
 */
export interface EventTrack {
  name: string;
  schema: 'wshard.event.v1';
  segments: EventSegment[];
}

/**
 * High-level decoded W-SHARD Episode view.
 */
export interface Episode {
  id: string;
  envId: string;
  lengthT: number;
  wshardMeta: WShardMeta;
  episodeMeta: EpisodeMeta;
  channelsMeta: ChannelsMeta;
  modelsMeta: ModelsMeta | null;
  identityMeta: IdentityMeta | null;
  episodeIdentity: string | null;
  provenance: ProvenanceMeta | null;
  overlay: OverlayMeta | null;
  events: Record<string, EventTrack>;
  rewards: number[] | null;
  terminations: boolean[] | null;
  truncations: boolean[] | null;
  ticks: number[] | null;
  timestampsNs: bigint[] | null;
}

/**
 * Create a new ShardHeader with W-SHARD defaults.
 */
export function createShardHeader(): ShardHeader {
  return {
    magic: SHARD_MAGIC,
    version: SHARD_VERSION_2,
    role: WSHARD_ROLE,
    flags: 0,
    alignment: DEFAULT_ALIGNMENT,
    compressionDefault: COMPRESS_NONE,
    indexEntrySize: SHARD_INDEX_ENTRY_SIZE,
    entryCount: 0,
    stringTableOffset: BigInt(SHARD_HEADER_SIZE),
    dataSectionOffset: BigInt(SHARD_HEADER_SIZE),
    schemaOffset: 0n,
    totalFileSize: 0n,
  };
}

/**
 * Serialize header to 64 bytes.
 */
export function serializeHeader(header: ShardHeader): Buffer {
  const buf = allocBytes(SHARD_HEADER_SIZE);
  const view = viewOf(buf);

  buf[0] = header.magic[0];
  buf[1] = header.magic[1];
  buf[2] = header.magic[2];
  buf[3] = header.magic[3];
  view.setUint8(4, header.version);
  view.setUint8(5, header.role);
  view.setUint16(6, header.flags, true);
  view.setUint8(8, header.alignment);
  view.setUint8(9, header.compressionDefault);
  view.setUint16(10, header.indexEntrySize ?? SHARD_INDEX_ENTRY_SIZE, true);
  view.setUint32(12, header.entryCount, true);
  view.setBigUint64(16, header.stringTableOffset, true);
  view.setBigUint64(24, header.dataSectionOffset, true);
  view.setBigUint64(32, header.schemaOffset, true);
  view.setBigUint64(40, header.totalFileSize, true);

  return buf;
}

/**
 * Parse and validate a 64-byte Shard v2 header (enforcing SECURITY.md bounds).
 */
export function parseHeader(data: Uint8Array): ShardHeader {
  if (data.byteLength < SHARD_HEADER_SIZE) {
    throw new Error(`Header too short: ${data.byteLength} < ${SHARD_HEADER_SIZE}`);
  }

  if (
    data[0] !== 0x53 ||
    data[1] !== 0x48 ||
    data[2] !== 0x52 ||
    data[3] !== 0x44
  ) {
    const hex = Array.from(data.subarray(0, 4))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    throw new Error(`Invalid magic: ${hex}`);
  }

  const view = viewOf(data);
  const version = view.getUint8(4);
  if (version !== SHARD_VERSION_2) {
    throw new Error(`Unsupported version: ${version}`);
  }

  const role = view.getUint8(5);
  if (role !== WSHARD_ROLE) {
    throw new Error(`Not a W-SHARD file: role=${role}, expected=${WSHARD_ROLE}`);
  }

  const flags = view.getUint16(6, true);
  const alignment = view.getUint8(8);
  if (alignment !== 0 && alignment !== 16 && alignment !== 32 && alignment !== 64) {
    throw new Error(`Invalid header alignment: ${alignment} (expected 0, 16, 32, or 64)`);
  }

  const compressionDefault = view.getUint8(9);
  if (
    compressionDefault !== COMPRESS_NONE &&
    compressionDefault !== COMPRESS_ZSTD &&
    compressionDefault !== COMPRESS_LZ4
  ) {
    throw new Error(`Unknown header compressionDefault: ${compressionDefault}`);
  }

  const indexEntrySize = view.getUint16(10, true);
  if (indexEntrySize !== SHARD_INDEX_ENTRY_SIZE) {
    throw new Error(
      `Invalid indexEntrySize: ${indexEntrySize} (expected ${SHARD_INDEX_ENTRY_SIZE})`
    );
  }

  const entryCount = view.getUint32(12, true);
  if (entryCount > MAX_ENTRY_COUNT) {
    throw new Error(`Entry count ${entryCount} exceeds MAX_ENTRY_COUNT (${MAX_ENTRY_COUNT})`);
  }

  const indexBytes = BigInt(entryCount) * BigInt(SHARD_INDEX_ENTRY_SIZE);
  if (indexBytes > BigInt(MAX_INDEX_SIZE)) {
    throw new Error(`Index byte size ${indexBytes} exceeds MAX_INDEX_SIZE (${MAX_INDEX_SIZE})`);
  }

  const minStringTableOffset = BigInt(SHARD_HEADER_SIZE) + indexBytes;
  const stringTableOffset = view.getBigUint64(16, true);
  const dataSectionOffset = view.getBigUint64(24, true);
  const schemaOffset = view.getBigUint64(32, true);
  const totalFileSize = view.getBigUint64(40, true);

  if (stringTableOffset < minStringTableOffset) {
    throw new Error(
      `Invalid stringTableOffset: ${stringTableOffset} < ${minStringTableOffset} (64 + ${entryCount} * 48)`
    );
  }
  if (dataSectionOffset < stringTableOffset) {
    throw new Error(
      `Invalid dataSectionOffset: ${dataSectionOffset} < stringTableOffset ${stringTableOffset}`
    );
  }

  const stringTableSpan = dataSectionOffset - stringTableOffset;
  if (stringTableSpan > BigInt(MAX_STRING_TABLE_SIZE)) {
    throw new Error(
      `String table span ${stringTableSpan} exceeds MAX_STRING_TABLE_SIZE (${MAX_STRING_TABLE_SIZE})`
    );
  }

  return {
    magic: toBufferView(data.subarray(0, 4)),
    version,
    role,
    flags,
    alignment,
    compressionDefault,
    indexEntrySize,
    entryCount,
    stringTableOffset,
    dataSectionOffset,
    schemaOffset,
    totalFileSize,
  };
}

/**
 * Serialize index entry to 48 bytes.
 */
export function serializeIndexEntry(entry: IndexEntry): Buffer {
  const buf = allocBytes(SHARD_INDEX_ENTRY_SIZE);
  const view = viewOf(buf);

  view.setBigUint64(0, entry.nameHash, true);
  view.setUint32(8, entry.nameOffset, true);
  view.setUint16(12, entry.nameLen, true);
  view.setUint16(14, entry.flags, true);
  view.setBigUint64(16, entry.dataOffset, true);
  view.setBigUint64(24, entry.diskSize, true);
  view.setBigUint64(32, entry.origSize, true);
  view.setUint32(40, entry.checksum >>> 0, true);
  const reserved = (((entry.tagBits ?? 0) & 0xffff) << 16) | ((entry.contentType ?? 0) & 0xffff);
  view.setUint32(44, reserved >>> 0, true);

  return buf;
}

/**
 * Parse index entry from 48 bytes.
 */
export function parseIndexEntry(data: Uint8Array): IndexEntry {
  if (data.byteLength < SHARD_INDEX_ENTRY_SIZE) {
    throw new Error(`Entry too short: ${data.byteLength} < ${SHARD_INDEX_ENTRY_SIZE}`);
  }

  const view = viewOf(data);
  const reserved = view.getUint32(44, true);
  return {
    nameHash: view.getBigUint64(0, true),
    nameOffset: view.getUint32(8, true),
    nameLen: view.getUint16(12, true),
    flags: view.getUint16(14, true),
    dataOffset: view.getBigUint64(16, true),
    diskSize: view.getBigUint64(24, true),
    origSize: view.getBigUint64(32, true),
    checksum: view.getUint32(40, true),
    contentType: reserved & 0xffff,
    tagBits: reserved >>> 16,
    name: '',
  };
}

/**
 * Get human-readable content type name.
 */
export function contentTypeName(ct: number): string {
  switch (ct) {
    case CONTENT_TYPE_TENSOR: return 'tensor';
    case CONTENT_TYPE_JSON: return 'json';
    case CONTENT_TYPE_COWRIE: return 'cowrie';
    case CONTENT_TYPE_GLYPH: return 'glyph';
    case CONTENT_TYPE_TEXT: return 'text';
    case CONTENT_TYPE_IMAGE: return 'image';
    case CONTENT_TYPE_AUDIO: return 'audio';
    case CONTENT_TYPE_VIDEO: return 'video';
    case CONTENT_TYPE_PROTO: return 'proto';
    case CONTENT_TYPE_BLOB: return 'blob';
    default:
      if (ct >= CONTENT_TYPE_USER_BASE) {
        return `user:${ct - CONTENT_TYPE_USER_BASE}`;
      }
      return 'unknown';
  }
}

/**
 * Check if entry is compressed.
 */
export function isCompressed(entry: IndexEntry): boolean {
  return (entry.flags & BLOCK_FLAG_COMPRESSED) !== 0;
}

/**
 * Resolve the compression codec for an index entry, honoring header compressionDefault fallback
 * and rejecting unknown or conflicting flag combinations.
 */
export function resolveEntryCompression(
  entry: IndexEntry,
  headerCompressionDefault: CompressionType
): CompressionType {
  if ((entry.flags & ~KNOWN_BLOCK_FLAGS) !== 0) {
    throw new Error(
      `Invalid flags 0x${entry.flags.toString(16)} on block "${entry.name || '<unnamed>'}"`
    );
  }
  const hasZstd = (entry.flags & BLOCK_FLAG_ZSTD) !== 0;
  const hasLz4 = (entry.flags & BLOCK_FLAG_LZ4) !== 0;
  if (hasZstd && hasLz4) {
    throw new Error(
      `Conflicting compression flags (both ZSTD and LZ4 set) on block "${entry.name || '<unnamed>'}"`
    );
  }
  if (!isCompressed(entry)) {
    if (hasZstd || hasLz4) {
      throw new Error(
        `Codec flag set without BLOCK_FLAG_COMPRESSED on block "${entry.name || '<unnamed>'}"`
      );
    }
    return 'none';
  }
  if (hasZstd) return 'zstd';
  if (hasLz4) return 'lz4';
  if (headerCompressionDefault !== 'none') {
    return headerCompressionDefault;
  }
  throw new Error(
    `Block "${entry.name || '<unnamed>'}" has BLOCK_FLAG_COMPRESSED set without codec bit and header compressionDefault is none`
  );
}

/**
 * Get compression byte from type.
 */
export function compressionByte(ct: CompressionType): number {
  switch (ct) {
    case 'zstd':
      return COMPRESS_ZSTD;
    case 'lz4':
      return COMPRESS_LZ4;
    default:
      return COMPRESS_NONE;
  }
}

/**
 * Get compression type from byte.
 */
export function compressionFromByte(b: number): CompressionType {
  switch (b) {
    case COMPRESS_ZSTD:
      return 'zstd';
    case COMPRESS_LZ4:
      return 'lz4';
    case COMPRESS_NONE:
      return 'none';
    default:
      throw new Error(`Unknown compression byte: ${b}`);
  }
}

// ============================================================
// Block path helpers
// ============================================================

/**
 * Construct a block path from components.
 */
export function blockPath(...parts: string[]): string {
  return parts.join('/');
}

/**
 * Normalize a path to use the canonical prefix.
 */
export function normalizePath(namespace: string, name: string): string {
  const prefix = namespace + '/';
  if (name.startsWith(prefix)) {
    return name;
  }
  return prefix + name;
}

/**
 * Get signal block name.
 */
export function signalBlock(channelID: string): string {
  return normalizePath(NS_SIGNAL, channelID);
}

/**
 * Get video index block name (`index/<cam>`).
 */
export function indexBlock(channelID: string): string {
  return normalizePath(NS_INDEX, channelID);
}

/**
 * Get event track block name (`event/<name>`).
 */
export function eventBlock(trackName: string): string {
  return normalizePath(NS_EVENT, trackName);
}

/**
 * Get per-channel timeline block name (`time/<lane>/<channelID>`).
 */
export function channelTimeBlock(lane: string, channelID: string): string {
  return blockPath(NS_TIME, lane, channelID);
}

/**
 * Get action block name.
 */
export function actionBlock(name: string): string {
  return normalizePath(NS_ACTION, name);
}

/**
 * Get omen block name.
 */
export function omenBlock(channelID: string, modelID: string): string {
  return blockPath(NS_OMEN, channelID, modelID);
}

/**
 * Get uncertainty block name.
 */
export function uncertBlock(channelID: string, modelID: string, uncertType: string): string {
  return blockPath(NS_UNCERT, channelID, modelID, uncertType);
}

/**
 * Get sign2nddiff residual block name.
 */
export function residualSign2ndDiffBlock(channelID: string): string {
  return blockPath(NS_RESIDUAL, channelID, 'sign2nddiff');
}

// ============================================================
// Hashing and checksum (CRC32C, SHA-256, xxHash64)
// ============================================================

let crc32CTable: Uint32Array | null = null;

function getCrc32CTable(): Uint32Array {
  if (crc32CTable !== null) {
    return crc32CTable;
  }

  // Castagnoli polynomial: 0x82F63B78 (reversed form of 0x1EDC6F41)
  const polynomial = 0x82f63b78;
  crc32CTable = new Uint32Array(256);

  for (let i = 0; i < 256; i++) {
    let crc = i;
    for (let j = 0; j < 8; j++) {
      if (crc & 1) {
        crc = (crc >>> 1) ^ polynomial;
      } else {
        crc >>>= 1;
      }
    }
    crc32CTable[i] = crc >>> 0;
  }

  return crc32CTable;
}

/**
 * CRC32C (Castagnoli) checksum — matching Go's crc32.Castagnoli.
 *
 * @deprecated Use crc32C() instead. This alias exists for migration.
 */
export function crc32IEEE(data: Uint8Array): number {
  return crc32C(data);
}

/**
 * CRC32C (Castagnoli) checksum — matching Go's crc32.Castagnoli.
 */
export function crc32C(data: Uint8Array): number {
  const table = getCrc32CTable();
  let crc = 0xffffffff;

  for (let i = 0; i < data.byteLength; i++) {
    crc = (crc >>> 8) ^ table[(crc ^ data[i]) & 0xff];
  }

  return (crc ^ 0xffffffff) >>> 0;
}

// Pure-JS FIPS 180-4 SHA-256 (zero external deps; works in Node & Browser HTTP/HTTPS/file://)
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/**
 * Compute SHA-256 digest as 32-byte Uint8Array.
 */
export function sha256(data: Uint8Array): Uint8Array {
  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const msgLen = data.byteLength;
  const bitLenHi = Math.floor(msgLen / 0x20000000);
  const bitLenLo = (msgLen << 3) >>> 0;
  const paddedLen = (msgLen + 9 + 63) & ~63;
  const padded = new Uint8Array(paddedLen);
  padded.set(data);
  padded[msgLen] = 0x80;
  const pv = new DataView(padded.buffer);
  pv.setUint32(paddedLen - 8, bitLenHi, false);
  pv.setUint32(paddedLen - 4, bitLenLo, false);

  const w = new Uint32Array(64);
  for (let chunk = 0; chunk < paddedLen; chunk += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = pv.getUint32(chunk + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const w15 = w[i - 15];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const w2 = w[i - 2];
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = new Uint8Array(32);
  const ov = new DataView(out.buffer);
  ov.setUint32(0, h0, false);
  ov.setUint32(4, h1, false);
  ov.setUint32(8, h2, false);
  ov.setUint32(12, h3, false);
  ov.setUint32(16, h4, false);
  ov.setUint32(20, h5, false);
  ov.setUint32(24, h6, false);
  ov.setUint32(28, h7, false);
  return out;
}

/**
 * Compute lowercase 64-hex SHA-256 digest.
 */
export function sha256Hex(data: Uint8Array): string {
  const digest = sha256(data);
  let hex = '';
  for (let i = 0; i < digest.length; i++) {
    hex += digest[i].toString(16).padStart(2, '0');
  }
  return hex;
}

// xxHash64 state — initialized asynchronously from xxhash-wasm
let xxhash64Fn: ((input: string) => bigint) | null = null;
let xxhashInitPromise: Promise<void> | null = null;

/**
 * Initialize xxHash64. Call once at startup before using nameHash64().
 * Falls back to FNV-1a if xxhash-wasm is unavailable.
 */
export async function initXxHash(): Promise<void> {
  if (xxhash64Fn) return;
  if (xxhashInitPromise) return xxhashInitPromise;

  xxhashInitPromise = (async () => {
    try {
      const mod = await import('xxhash-wasm');
      const hasher = await mod.default();
      xxhash64Fn = (s: string) => hasher.h64(s);
    } catch {
      xxhash64Fn = fnv1aHash64;
    }
  })();

  return xxhashInitPromise;
}

function fnv1aHash64(s: string): bigint {
  let h = 14695981039346656037n;
  for (const c of s) {
    h ^= BigInt(c.charCodeAt(0));
    h = (h * 1099511628211n) & 0xffffffffffffffffn;
  }
  return h;
}

/**
 * Compute xxHash64 name hash, matching Go's xxhash.Sum64String().
 *
 * @deprecated Alias for nameHash64(). Use nameHash64() in new code.
 */
export function simpleHash64(s: string): bigint {
  return nameHash64(s);
}

/**
 * Compute name hash for index entries.
 */
export function nameHash64(s: string): bigint {
  if (xxhash64Fn) {
    return xxhash64Fn(s);
  }
  return fnv1aHash64(s);
}

// ============================================================
// Encoding helpers
// ============================================================

export function encodeFloat32(data: number[]): Buffer {
  const buf = allocBytes(data.length * 4);
  const view = viewOf(buf);
  for (let i = 0; i < data.length; i++) {
    view.setFloat32(i * 4, data[i], true);
  }
  return buf;
}

export function encodeFloat32_2D(data: number[][]): Buffer {
  if (data.length === 0) return allocBytes(0);
  const T = data.length;
  const D = data[0].length;
  const buf = allocBytes(T * D * 4);
  const view = viewOf(buf);
  for (let t = 0; t < T; t++) {
    for (let d = 0; d < D; d++) {
      view.setFloat32((t * D + d) * 4, data[t][d], true);
    }
  }
  return buf;
}

export function encodeInt32(data: number[]): Buffer {
  const buf = allocBytes(data.length * 4);
  const view = viewOf(buf);
  for (let i = 0; i < data.length; i++) {
    view.setInt32(i * 4, data[i], true);
  }
  return buf;
}

export function encodeInt64(data: bigint[]): Buffer {
  const buf = allocBytes(data.length * 8);
  const view = viewOf(buf);
  for (let i = 0; i < data.length; i++) {
    view.setBigInt64(i * 8, data[i], true);
  }
  return buf;
}

export function encodeBool(data: boolean[]): Buffer {
  const buf = allocBytes(data.length);
  for (let i = 0; i < data.length; i++) {
    buf[i] = data[i] ? 1 : 0;
  }
  return buf;
}

// ============================================================
// Decoding helpers
// ============================================================

export function decodeFloat32(data: Uint8Array): number[] {
  if (data.byteLength % 4 !== 0) {
    throw new Error(`Float32 buffer byteLength ${data.byteLength} is not a multiple of 4`);
  }
  const n = data.byteLength / 4;
  const view = viewOf(data);
  const result = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    result[i] = view.getFloat32(i * 4, true);
  }
  return result;
}

export function decodeFloat32_2D(data: Uint8Array, D: number): number[][] {
  if (!Number.isInteger(D) || D <= 0) {
    throw new Error(`Invalid dimension D=${D}`);
  }
  if (data.byteLength % (4 * D) !== 0) {
    throw new Error(`Float32_2D buffer byteLength ${data.byteLength} is not a multiple of ${4 * D}`);
  }
  const total = data.byteLength / 4;
  const T = total / D;
  const view = viewOf(data);
  const result = new Array<number[]>(T);
  for (let t = 0; t < T; t++) {
    const row = new Array<number>(D);
    for (let d = 0; d < D; d++) {
      row[d] = view.getFloat32((t * D + d) * 4, true);
    }
    result[t] = row;
  }
  return result;
}

export function decodeInt32(data: Uint8Array): number[] {
  if (data.byteLength % 4 !== 0) {
    throw new Error(`Int32 buffer byteLength ${data.byteLength} is not a multiple of 4`);
  }
  const n = data.byteLength / 4;
  const view = viewOf(data);
  const result = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    result[i] = view.getInt32(i * 4, true);
  }
  return result;
}

export function decodeInt64(data: Uint8Array): bigint[] {
  if (data.byteLength % 8 !== 0) {
    throw new Error(`Int64 buffer byteLength ${data.byteLength} is not a multiple of 8`);
  }
  const n = data.byteLength / 8;
  const view = viewOf(data);
  const result = new Array<bigint>(n);
  for (let i = 0; i < n; i++) {
    result[i] = view.getBigInt64(i * 8, true);
  }
  return result;
}

export function decodeBool(data: Uint8Array): boolean[] {
  const result = new Array<boolean>(data.byteLength);
  for (let i = 0; i < data.byteLength; i++) {
    result[i] = data[i] !== 0;
  }
  return result;
}

// ============================================================
// Path helpers (Shard v2.1)
// ============================================================

export const PATH_SEPARATOR = '/';

export function splitPath(name: string): string[] {
  return name.split(PATH_SEPARATOR).filter((p) => p !== '');
}

export function joinPath(...parts: string[]): string {
  return parts.join(PATH_SEPARATOR);
}

export function pathPrefix(name: string, prefix: string): boolean {
  if (prefix === '') return true;
  if (!prefix.endsWith(PATH_SEPARATOR)) prefix += PATH_SEPARATOR;
  return name.startsWith(prefix) || name === prefix.slice(0, -1);
}

export function pathParent(name: string): string {
  const idx = name.lastIndexOf(PATH_SEPARATOR);
  if (idx < 0) return '';
  return name.substring(0, idx);
}

export function pathBase(name: string): string {
  const idx = name.lastIndexOf(PATH_SEPARATOR);
  if (idx < 0) return name;
  return name.substring(idx + 1);
}
