/**
 * W-SHARD - World-Model & Robotics Episode Shard format (v0.1 & v0.2)
 *
 * Hardened read-only TypeScript/JavaScript reader for W-SHARD episodes.
 * Compatible with Go and Python writers across Node.js and Browser environments.
 */

// Re-export core types, constants, and codecs
export {
  // Container & security constants
  SHARD_MAGIC,
  SHARD_VERSION_2,
  WSHARD_ROLE,
  WPACK_ROLE,
  SHARD_HEADER_SIZE,
  SHARD_INDEX_ENTRY_SIZE,
  DEFAULT_ALIGNMENT,
  MAX_ENTRY_COUNT,
  MAX_INDEX_SIZE,
  MAX_STRING_TABLE_SIZE,
  MAX_DECOMPRESS_SIZE,

  // Compression & flag constants
  COMPRESS_NONE,
  COMPRESS_ZSTD,
  COMPRESS_LZ4,
  BLOCK_FLAG_COMPRESSED,
  BLOCK_FLAG_ZSTD,
  BLOCK_FLAG_LZ4,
  BLOCK_FLAG_CHUNKED,
  KNOWN_BLOCK_FLAGS,
  SHARD_FLAG_LITTLE_ENDIAN,
  SHARD_FLAG_HAS_SCHEMA,
  SHARD_FLAG_HAS_CHECKSUMS,
  SHARD_FLAG_STREAMING,
  SHARD_FLAG_HAS_CONTENT_TYPES,

  // Content types (Shard v2.1 / Robotics v0.2)
  CONTENT_TYPE_UNKNOWN,
  CONTENT_TYPE_TENSOR,
  CONTENT_TYPE_JSON,
  CONTENT_TYPE_COWRIE,
  CONTENT_TYPE_GLYPH,
  CONTENT_TYPE_TEXT,
  CONTENT_TYPE_IMAGE,
  CONTENT_TYPE_AUDIO,
  CONTENT_TYPE_VIDEO,
  CONTENT_TYPE_PROTO,
  CONTENT_TYPE_BLOB,
  CONTENT_TYPE_USER_BASE,
  contentTypeName,

  // Namespace prefixes
  NS_META,
  NS_TIME,
  NS_ACTION,
  NS_SIGNAL,
  NS_INDEX,
  NS_OMEN,
  NS_UNCERT,
  NS_RESIDUAL,
  NS_EVENT,
  NS_AUX,
  NS_DEBUG,

  // Block names
  BLOCK_REWARD,
  BLOCK_DONE,
  BLOCK_META_WSHARD,
  BLOCK_META_EPISODE,
  BLOCK_META_CHANNELS,
  BLOCK_META_MODELS,
  BLOCK_META_MANIFEST,
  BLOCK_META_IDENTITY,
  BLOCK_META_PROVENANCE,
  BLOCK_META_OVERLAY,
  BLOCK_TIME_TICKS,
  BLOCK_TIME_TIMESTAMPS_NS,

  // Residual encoding
  RESIDUAL_ENCODING_RAW,
  RESIDUAL_ENCODING_COWRIE_BITMASK,

  // Multi-modal constants
  MODALITY_RGB,
  MODALITY_DEPTH,
  MODALITY_LANGUAGE,
  MODALITY_PROPRIOCEPTION,
  MODALITY_AUDIO,
  MODALITY_VIDEO,
  MODALITY_POINTCLOUD,
  type Modality,
  modalityContentType,
  multiModalSignalBlock,

  // Latent action constants
  LATENT_ACTION_CHANNEL,
  LATENT_CODEBOOK_CHANNEL,
  latentActionBlock,
  latentCodebookBlock,

  // Types & v0.2 interfaces
  type CompressionType,
  type CompressionLevel,
  type DType,
  type ShardHeader,
  type IndexEntry,
  type WShardMeta,
  type TimebaseMeta,
  type EpisodeMeta,
  type VideoMeta,
  type ChannelDef,
  type ChannelsMeta,
  type ModelDef,
  type ModelsMeta,
  type IdentityMeta,
  type ProvenanceMeta,
  type OverlayMeta,
  type EventSegment,
  type EventTrack,
  type Episode,

  // Functions
  dtypeSize,
  createShardHeader,
  serializeHeader,
  parseHeader,
  serializeIndexEntry,
  parseIndexEntry,
  isCompressed,
  resolveEntryCompression,
  compressionByte,
  compressionFromByte,
  blockPath,
  normalizePath,
  signalBlock,
  indexBlock,
  eventBlock,
  channelTimeBlock,
  actionBlock,
  omenBlock,
  uncertBlock,
  residualSign2ndDiffBlock,
  crc32C,
  crc32IEEE,
  sha256,
  sha256Hex,
  initXxHash,
  nameHash64,
  simpleHash64,
  encodeFloat32,
  encodeFloat32_2D,
  encodeInt32,
  encodeInt64,
  encodeBool,
  decodeFloat32,
  decodeFloat32_2D,
  decodeInt32,
  decodeInt64,
  decodeBool,
  PATH_SEPARATOR,
  splitPath,
  joinPath,
  pathPrefix,
  pathParent,
  pathBase,
} from './types.js';

// Re-export compression & auto-init zstd
export {
  Compressor,
  compressBlock,
  compressBlockAsync,
  decompressBlock,
  decompressBlockAsync,
  shouldCompress,
  initZstd,
  hasZstdSupport,
  lz4CompressBlock,
  lz4DecompressBlock,
} from './compress.js';

// Re-export Robotics v0.2 WVID video index parser, encoder, and GOP helpers
export {
  VIDEO_INDEX_MAGIC,
  VIDEO_INDEX_VERSION,
  VIDEO_INDEX_HEADER_SIZE,
  VIDEO_INDEX_RECORD_SIZE,
  VIDEO_FLAG_KEYFRAME,
  MAX_VIDEO_FRAMES,
  MAX_VIDEO_PACKET_BYTES,
  parseVideoIndex,
  encodeVideoIndex,
  enclosingGop,
  minimalGopRuns,
  type VideoFrameEntry,
  type VideoFrameInput,
  type EnclosingGop,
  type GopRun,
  type VideoIndex,
} from './video.js';

// Re-export reader & residual bit unpackers
export {
  WShardReader,
  unpackResidualBits,
  unpackMultiDimResidualBits,
} from './reader.js';
