/**
 * W-SHARD hardened read-only reader implementation (v0.1 & Robotics v0.2).
 *
 * Supports reading from both local file paths (Node.js lazy `fs`) and in-memory
 * `ArrayBuffer` / `Uint8Array` buffers (Node.js & Browser Viewer).
 *
 * Security invariants enforced (SECURITY.md & ROBOTICS_V02_SPEC.md):
 * - Header magic, version=0x02, role=0x05, alignment, compressionDefault
 * - indexEntrySize === 48, entryCount <= MAX_ENTRY_COUNT
 * - stringTableOffset >= 64 + entryCount * 48, dataSectionOffset >= stringTableOffset
 * - Non-overlapping block ranges with dataOffset >= dataSectionOffset and
 *   dataOffset + diskSize <= fileSize
 * - Duplicate and empty/OOB block names rejected
 * - origSize <= MAX_DECOMPRESS_SIZE
 * - Strict dtype & shape product validation against actual tensor block sizes
 * - Automatic Zstd WASM initialization when opening files/buffers with zstd blocks
 * - CRC32C block integrity verification + optional SHA-256 `verifyIdentity()`
 */

import {
  allocBytes,
  toBufferView,
  toUint8Array,
  decodeUtf8Strict,
  encodeUtf8,
  SHARD_HEADER_SIZE,
  SHARD_INDEX_ENTRY_SIZE,
  SHARD_FLAG_HAS_CHECKSUMS,
  MAX_DECOMPRESS_SIZE,
  COMPRESS_ZSTD,
  CONTENT_TYPE_VIDEO,
  BLOCK_META_WSHARD,
  BLOCK_META_EPISODE,
  BLOCK_META_CHANNELS,
  BLOCK_META_MODELS,
  BLOCK_META_IDENTITY,
  BLOCK_META_PROVENANCE,
  BLOCK_META_OVERLAY,
  BLOCK_TIME_TICKS,
  BLOCK_TIME_TIMESTAMPS_NS,
  BLOCK_REWARD,
  BLOCK_DONE,
  BLOCK_TRUNCATION,
  NS_EVENT,
  dtypeSize,
  parseHeader,
  parseIndexEntry,
  isCompressed,
  resolveEntryCompression,
  compressionFromByte,
  signalBlock,
  indexBlock,
  actionBlock,
  omenBlock,
  uncertBlock,
  residualSign2ndDiffBlock,
  latentActionBlock,
  latentCodebookBlock,
  multiModalSignalBlock,
  crc32C,
  sha256Hex,
  decodeFloat32,
  decodeFloat32_2D,
  decodeInt32,
  decodeInt64,
  decodeBool,
} from './types.js';
import type {
  ShardHeader,
  IndexEntry,
  WShardMeta,
  EpisodeMeta,
  ChannelsMeta,
  ModelsMeta,
  ChannelDef,
  IdentityMeta,
  ProvenanceMeta,
  OverlayMeta,
  EventSegment,
  EventTrack,
  Episode,
  Modality,
  CompressionType,
} from './types.js';
import { Compressor, initZstd, hasZstdSupport } from './compress.js';
import { parseVideoIndex } from './video.js';
import type { VideoIndex, VideoFrameEntry, EnclosingGop } from './video.js';

interface NodeFsLike {
  openSync(path: string, flags: string): number;
  fstatSync(fd: number): { size: number | bigint };
  readSync(
    fd: number,
    buffer: Uint8Array,
    offset: number,
    length: number,
    position: number
  ): number;
  closeSync(fd: number): void;
}

const HEX64_RE = /^[0-9a-f]{64}$/;
const BASE64_STD_RE = /^[A-Za-z0-9+/]*={0,2}$/;
const SUPPORTED_VIDEO_CODECS = new Set(['h264', 'av1', 'mjpeg']);
const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function parseJsonObject(bytes: Uint8Array, blockName: string): Record<string, unknown> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(decodeUtf8Strict(bytes));
  } catch (e) {
    throw new Error(`Invalid JSON in ${blockName}: ${e}`);
  }
  if (!isPlainObject(parsed)) {
    throw new Error(`Expected JSON object in ${blockName}`);
  }
  return parsed;
}

function validateSafeInteger(v: unknown, field: string): number {
  if (typeof v !== 'number' || !Number.isSafeInteger(v)) {
    throw new Error(`Expected safe integer for ${field}, got ${String(v)}`);
  }
  return v;
}

function validateFinitePositiveNumber(v: unknown, field: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
    throw new Error(`Expected finite positive number for ${field}, got ${String(v)}`);
  }
  return v;
}

function validateOptionalString(v: unknown, field: string, nonEmpty = false): void {
  if (v === undefined) return;
  if (typeof v !== 'string' || (nonEmpty && v.length === 0)) {
    throw new Error(
      `Expected ${nonEmpty ? 'non-empty ' : ''}string for ${field}, got ${typeof v}`
    );
  }
}

function compareUtf8Bytes(a: Uint8Array, b: Uint8Array): number {
  const minLen = Math.min(a.byteLength, b.byteLength);
  for (let i = 0; i < minLen; i++) {
    if (a[i] !== b[i]) {
      return a[i] - b[i];
    }
  }
  return a.byteLength - b.byteLength;
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) {
    return false;
  }
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Escape a string per glyph SPEC-CANON (with RFC 8785 §3.2.2.2 string escaping):
 * short forms for `"`, `\`, `\b`, `\f`, `\n`, `\r`, `\t`, `\u00xx` for other C0
 * controls, raw UTF-8 for all characters >= 0x20, rejecting lone surrogates.
 */
function quoteCanonString(s: string): string {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      if (i + 1 >= s.length) {
        throw new Error('Invalid lone high surrogate in canonical JSON string');
      }
      const low = s.charCodeAt(i + 1);
      if (low < 0xdc00 || low > 0xdfff) {
        throw new Error('Invalid surrogate pair in canonical JSON string');
      }
      out += s.slice(i, i + 2);
      i++;
      continue;
    }
    if (code >= 0xdc00 && code <= 0xdfff) {
      throw new Error('Invalid lone low surrogate in canonical JSON string');
    }
    switch (code) {
      case 0x22:
        out += '\\"';
        break;
      case 0x5c:
        out += '\\\\';
        break;
      case 0x08:
        out += '\\b';
        break;
      case 0x0c:
        out += '\\f';
        break;
      case 0x0a:
        out += '\\n';
        break;
      case 0x0d:
        out += '\\r';
        break;
      case 0x09:
        out += '\\t';
        break;
      default:
        if (code < 0x20) {
          out += '\\u' + code.toString(16).padStart(4, '0');
        } else {
          out += s[i];
        }
    }
  }
  out += '"';
  return out;
}

/**
 * Reconstruct canonical UTF-8 bytes for `meta/identity` (`{"entries":{...},"leaf":"sha256","v":1}`)
 * with object keys sorted strictly by UTF-8 byte order (glyph SPEC-CANON).
 */
function canonicalizeIdentityMeta(entries: Record<string, string>): Buffer {
  const keyed = Object.keys(entries).map((key) => ({
    key,
    utf8: encodeUtf8(key),
  }));
  keyed.sort((a, b) => compareUtf8Bytes(a.utf8, b.utf8));

  const pairs = keyed.map(
    ({ key }) => `${quoteCanonString(key)}:${quoteCanonString(entries[key])}`
  );
  const canonJson = `{"entries":{${pairs.join(',')}},"leaf":"sha256","v":1}`;
  return encodeUtf8(canonJson);
}

function parseIdentityMeta(bytes: Uint8Array): IdentityMeta {
  const doc = parseJsonObject(bytes, BLOCK_META_IDENTITY);
  if (doc.v !== 1) {
    throw new Error(`Unsupported ${BLOCK_META_IDENTITY} version: ${String(doc.v)}`);
  }
  if (doc.leaf !== 'sha256') {
    throw new Error(`Unsupported ${BLOCK_META_IDENTITY} leaf hash: ${String(doc.leaf)}`);
  }
  if (!isPlainObject(doc.entries)) {
    throw new Error(`Invalid ${BLOCK_META_IDENTITY}.entries: expected object`);
  }
  const entries: Record<string, string> = {};
  for (const [k, v] of Object.entries(doc.entries)) {
    if (typeof v !== 'string' || !HEX64_RE.test(v)) {
      throw new Error(
        `Invalid SHA-256 hex digest for "${k}" in ${BLOCK_META_IDENTITY}: ${String(v)}`
      );
    }
    entries[k] = v;
  }
  return {
    v: 1,
    leaf: 'sha256',
    entries,
  };
}

function parseProvenanceMeta(bytes: Uint8Array): ProvenanceMeta {
  const doc = parseJsonObject(bytes, BLOCK_META_PROVENANCE);
  if (doc.v !== 1) {
    throw new Error(`Unsupported ${BLOCK_META_PROVENANCE} version: ${String(doc.v)}`);
  }
  const epoch = validateSafeInteger(doc.epoch ?? 0, 'meta/provenance.epoch');
  const firstSeq = validateSafeInteger(doc.first_seq ?? 0, 'meta/provenance.first_seq');
  const lastSeq = validateSafeInteger(doc.last_seq ?? 0, 'meta/provenance.last_seq');

  const checkStr = (val: unknown, name: string): string => {
    if (val === undefined) return '';
    if (typeof val !== 'string') {
      throw new Error(`Expected string for meta/provenance.${name}`);
    }
    return val;
  };

  const source: Record<string, string> = {};
  if (doc.source !== undefined && doc.source !== null) {
    if (!isPlainObject(doc.source)) {
      throw new Error('Expected object for meta/provenance.source');
    }
    for (const [k, v] of Object.entries(doc.source)) {
      if (typeof v !== 'string') {
        throw new Error(`Expected string value for meta/provenance.source["${k}"]`);
      }
      source[k] = v;
    }
  }

  return {
    v: 1,
    run_id: checkStr(doc.run_id, 'run_id'),
    epoch,
    first_seq: firstSeq,
    last_seq: lastSeq,
    start_state: checkStr(doc.start_state, 'start_state'),
    end_state: checkStr(doc.end_state, 'end_state'),
    prev_identity: checkStr(doc.prev_identity, 'prev_identity'),
    source,
  };
}

function parseOverlayMeta(bytes: Uint8Array): OverlayMeta {
  const doc = parseJsonObject(bytes, BLOCK_META_OVERLAY);
  if (doc.schema !== 'wshard.overlay.v1') {
    throw new Error(
      `Unsupported ${BLOCK_META_OVERLAY} schema: ${String(doc.schema)} (expected "wshard.overlay.v1")`
    );
  }
  if (typeof doc.parent_identity !== 'string' || !HEX64_RE.test(doc.parent_identity)) {
    throw new Error(
      `Invalid ${BLOCK_META_OVERLAY}.parent_identity: expected 64 lowercase hex chars`
    );
  }
  if (typeof doc.parent_episode_id !== 'string' || doc.parent_episode_id.length === 0) {
    throw new Error(`Invalid ${BLOCK_META_OVERLAY}.parent_episode_id: expected non-empty string`);
  }
  if (typeof doc.overlay_kind !== 'string' || doc.overlay_kind.length === 0) {
    throw new Error(`Invalid ${BLOCK_META_OVERLAY}.overlay_kind: expected non-empty string`);
  }
  const allowOverride = doc.allow_override ?? false;
  if (typeof allowOverride !== 'boolean') {
    throw new Error(`Invalid ${BLOCK_META_OVERLAY}.allow_override: expected boolean`);
  }
  return {
    schema: 'wshard.overlay.v1',
    parent_identity: doc.parent_identity,
    parent_episode_id: doc.parent_episode_id,
    overlay_kind: doc.overlay_kind,
    allow_override: allowOverride,
  };
}

function validateEventTrackName(trackName: string): void {
  if (
    trackName.length === 0 ||
    trackName.startsWith('/') ||
    trackName.endsWith('/')
  ) {
    throw new Error(`Invalid event track name: "${trackName}"`);
  }
  const parts = trackName.split('/');
  for (const part of parts) {
    if (part.length === 0 || part === '.' || part === '..') {
      throw new Error(`Invalid path segment "${part}" in event track "event/${trackName}"`);
    }
  }
}

function parseEventTrack(trackName: string, bytes: Uint8Array): EventTrack {
  validateEventTrackName(trackName);
  const blockName = `${NS_EVENT}/${trackName}`;
  const doc = parseJsonObject(bytes, blockName);
  if (doc.schema !== 'wshard.event.v1') {
    throw new Error(
      `Unsupported ${blockName} schema: ${String(doc.schema)} (expected "wshard.event.v1")`
    );
  }
  if (!Array.isArray(doc.segments)) {
    throw new Error(`Invalid ${blockName}.segments: expected array`);
  }

  const segments: EventSegment[] = [];
  for (let i = 0; i < doc.segments.length; i++) {
    const seg = doc.segments[i];
    if (!isPlainObject(seg)) {
      throw new Error(`Invalid ${blockName}.segments[${i}]: expected object`);
    }
    if (
      !('start_ns' in seg) ||
      !('end_ns' in seg) ||
      !('label' in seg) ||
      !('meta' in seg)
    ) {
      throw new Error(
        `Invalid ${blockName}.segments[${i}]: must contain start_ns, end_ns, label, and meta`
      );
    }
    const startNs = validateSafeInteger(seg.start_ns, `${blockName}.segments[${i}].start_ns`);
    const endNs = validateSafeInteger(seg.end_ns, `${blockName}.segments[${i}].end_ns`);
    if (startNs > endNs) {
      throw new Error(
        `Invalid ${blockName}.segments[${i}]: start_ns (${startNs}) > end_ns (${endNs})`
      );
    }
    if (typeof seg.label !== 'string') {
      throw new Error(`Invalid ${blockName}.segments[${i}].label: expected string`);
    }
    if (!isPlainObject(seg.meta)) {
      throw new Error(`Invalid ${blockName}.segments[${i}].meta: expected plain object`);
    }
    segments.push({
      start_ns: startNs,
      end_ns: endNs,
      label: seg.label,
      meta: seg.meta,
    });
  }

  return {
    name: trackName,
    schema: 'wshard.event.v1',
    segments,
  };
}

/**
 * Reader for W-SHARD files and in-memory buffers.
 */
export class WShardReader {
  private path: string | null = null;
  private fd: number | null = null;
  private fsMod: NodeFsLike | null = null;
  private memBuf: Uint8Array | null = null;
  private isOpen = false;

  private header: ShardHeader | null = null;
  private entries: IndexEntry[] = [];
  private entryByName: Map<string, IndexEntry> = new Map();
  private stringTable: Uint8Array | null = null;
  private compressionDefault: CompressionType = 'none';

  // Cached metadata & v0.2 blocks
  private _wshardMeta: WShardMeta | null = null;
  private _episodeMeta: EpisodeMeta | null = null;
  private _channelsMeta: ChannelsMeta | null = null;
  private _modelsMeta: ModelsMeta | null = null;
  private _identityMeta: IdentityMeta | null = null;
  private _episodeIdentity: string | null = null;
  private _provenanceMeta: ProvenanceMeta | null = null;
  private _overlayMeta: OverlayMeta | null = null;
  private _events: Record<string, EventTrack> = {};

  constructor(pathOrBuffer?: string | ArrayBuffer | Uint8Array) {
    if (typeof pathOrBuffer === 'string') {
      this.path = pathOrBuffer;
    } else if (pathOrBuffer !== undefined) {
      this.memBuf = toUint8Array(pathOrBuffer);
    }
  }

  /**
   * Static convenience factory to open a W-SHARD file by path.
   */
  static async open(path: string): Promise<WShardReader> {
    const reader = new WShardReader(path);
    await reader.open();
    return reader;
  }

  /**
   * Static convenience factory to open a W-SHARD episode from an in-memory buffer
   * (works in both Node.js and browser environments).
   */
  static async openBuffer(data: ArrayBuffer | Uint8Array): Promise<WShardReader> {
    const reader = new WShardReader();
    await reader.openBuffer(data);
    return reader;
  }

  /**
   * Open an in-memory `ArrayBuffer` or `Uint8Array` for reading.
   * Automatically initializes Zstd WASM when any block uses Zstd compression.
   */
  async openBuffer(data: ArrayBuffer | Uint8Array): Promise<this> {
    if (this.isOpen) {
      return this;
    }

    this.memBuf = toUint8Array(data);
    const fileSize = BigInt(this.memBuf.byteLength);

    if (this.memBuf.byteLength < SHARD_HEADER_SIZE) {
      throw new Error(
        `Buffer too short for W-SHARD header: ${this.memBuf.byteLength} < ${SHARD_HEADER_SIZE}`
      );
    }

    this.header = parseHeader(this.memBuf.subarray(0, SHARD_HEADER_SIZE));
    this.validateHeaderAgainstFileSize(this.header, fileSize);
    this.compressionDefault = compressionFromByte(this.header.compressionDefault);

    const indexByteLen = this.header.entryCount * SHARD_INDEX_ENTRY_SIZE;
    const indexBytes = this.memBuf.subarray(
      SHARD_HEADER_SIZE,
      SHARD_HEADER_SIZE + indexByteLen
    );

    const stOff = Number(this.header.stringTableOffset);
    const dsOff = Number(this.header.dataSectionOffset);
    this.stringTable = this.memBuf.subarray(stOff, dsOff);

    this.parseAndValidateIndex(indexBytes, this.stringTable, fileSize);
    await this.ensureZstdReady();
    await this.loadMetadata();

    this.isOpen = true;
    return this;
  }

  /**
   * Open the file (or constructor-supplied buffer) for reading.
   * Automatically initializes Zstd WASM when any block uses Zstd compression.
   */
  async open(): Promise<void> {
    if (this.isOpen) {
      return;
    }

    if (this.memBuf !== null) {
      await this.openBuffer(this.memBuf);
      return;
    }

    if (!this.path) {
      throw new Error('WShardReader.open() requires a file path or use openBuffer(data)');
    }

    const fsModuleName = 'fs';
    this.fsMod = (await import(/* @vite-ignore */ fsModuleName)) as unknown as NodeFsLike;
    const fd = this.fsMod.openSync(this.path, 'r');
    this.fd = fd;

    try {
      const stat = this.fsMod.fstatSync(fd);
      const fileSize = BigInt(stat.size);

      if (fileSize < BigInt(SHARD_HEADER_SIZE)) {
        throw new Error(
          `File too short for W-SHARD header: ${fileSize} < ${SHARD_HEADER_SIZE}`
        );
      }

      const headerBuf = allocBytes(SHARD_HEADER_SIZE);
      this.readExactFileBytes(fd, headerBuf, 0, SHARD_HEADER_SIZE, 0);
      this.header = parseHeader(headerBuf);
      this.validateHeaderAgainstFileSize(this.header, fileSize);
      this.compressionDefault = compressionFromByte(this.header.compressionDefault);

      const indexSize = this.header.entryCount * SHARD_INDEX_ENTRY_SIZE;
      const indexData = allocBytes(indexSize);
      if (indexSize > 0) {
        this.readExactFileBytes(fd, indexData, 0, indexSize, SHARD_HEADER_SIZE);
      }

      const stringTableOffset = Number(this.header.stringTableOffset);
      const stringTableSize = Number(this.header.dataSectionOffset - this.header.stringTableOffset);
      const stringTable = allocBytes(stringTableSize);
      if (stringTableSize > 0) {
        this.readExactFileBytes(fd, stringTable, 0, stringTableSize, stringTableOffset);
      }
      this.stringTable = stringTable;

      this.parseAndValidateIndex(indexData, stringTable, fileSize);
      await this.ensureZstdReady();
      await this.loadMetadata();

      this.isOpen = true;
    } catch (err) {
      this.fsMod.closeSync(fd);
      this.fd = null;
      throw err;
    }
  }

  private readExactFileBytes(
    fd: number,
    target: Uint8Array,
    offset: number,
    length: number,
    position: number
  ): void {
    let totalRead = 0;
    while (totalRead < length) {
      const n = this.fsMod!.readSync(
        fd,
        target,
        offset + totalRead,
        length - totalRead,
        position + totalRead
      );
      if (n <= 0) {
        throw new Error(
          `Unexpected EOF at offset ${position + totalRead} (wanted ${length} bytes, read ${totalRead})`
        );
      }
      totalRead += n;
    }
  }

  private validateHeaderAgainstFileSize(header: ShardHeader, fileSize: bigint): void {
    if (header.totalFileSize !== 0n && header.totalFileSize !== fileSize) {
      throw new Error(
        `Header totalFileSize (${header.totalFileSize}) != actual file size (${fileSize})`
      );
    }

    const indexEnd =
      BigInt(SHARD_HEADER_SIZE) + BigInt(header.entryCount) * BigInt(SHARD_INDEX_ENTRY_SIZE);
    if (indexEnd > fileSize) {
      throw new Error(`Index section end (${indexEnd}) exceeds file size (${fileSize})`);
    }
    if (header.stringTableOffset > fileSize) {
      throw new Error(
        `stringTableOffset (${header.stringTableOffset}) exceeds file size (${fileSize})`
      );
    }
    if (header.dataSectionOffset > fileSize) {
      throw new Error(
        `dataSectionOffset (${header.dataSectionOffset}) exceeds file size (${fileSize})`
      );
    }
    if (header.dataSectionOffset > MAX_SAFE_BIGINT) {
      throw new Error(`dataSectionOffset (${header.dataSectionOffset}) exceeds safe integer range`);
    }
  }

  private parseAndValidateIndex(
    indexData: Uint8Array,
    stringTable: Uint8Array,
    fileSize: bigint
  ): void {
    const header = this.header!;
    this.entries = [];
    this.entryByName.clear();

    const maxDecompBig = BigInt(MAX_DECOMPRESS_SIZE);
    const nonEmptySpans: Array<{ start: bigint; end: bigint; name: string }> = [];

    for (let i = 0; i < header.entryCount; i++) {
      const offset = i * SHARD_INDEX_ENTRY_SIZE;
      const entryBuf = indexData.subarray(offset, offset + SHARD_INDEX_ENTRY_SIZE);
      const entry = parseIndexEntry(entryBuf);

      // String table bounds & non-empty UTF-8 name validation
      if (entry.nameLen === 0) {
        throw new Error(`Index entry ${i} has empty block name (nameLen=0)`);
      }
      if (
        entry.nameOffset > stringTable.byteLength ||
        entry.nameLen > stringTable.byteLength - entry.nameOffset
      ) {
        throw new Error(
          `Index entry ${i} name range [${entry.nameOffset}, ${entry.nameOffset + entry.nameLen}) exceeds string table length ${stringTable.byteLength}`
        );
      }

      entry.name = decodeUtf8Strict(
        stringTable.subarray(entry.nameOffset, entry.nameOffset + entry.nameLen)
      );

      if (this.entryByName.has(entry.name)) {
        throw new Error(`Duplicate block name in index: "${entry.name}"`);
      }

      // Data section & EOF bounds checks (overflow-safe)
      if (entry.dataOffset < header.dataSectionOffset) {
        throw new Error(
          `Block "${entry.name}" dataOffset (${entry.dataOffset}) < dataSectionOffset (${header.dataSectionOffset})`
        );
      }
      if (
        entry.dataOffset > fileSize ||
        entry.diskSize > fileSize - entry.dataOffset
      ) {
        throw new Error(
          `Block "${entry.name}" range [${entry.dataOffset}, ${entry.dataOffset + entry.diskSize}) exceeds file size (${fileSize})`
        );
      }
      if (entry.dataOffset > MAX_SAFE_BIGINT) {
        throw new Error(`Block "${entry.name}" dataOffset exceeds safe integer range`);
      }

      // Validate compression flags & uncompressed size invariant
      const codec = resolveEntryCompression(entry, this.compressionDefault);
      if (codec === 'none' && entry.diskSize !== entry.origSize) {
        throw new Error(
          `Uncompressed block "${entry.name}" has diskSize (${entry.diskSize}) != origSize (${entry.origSize})`
        );
      }
      if (entry.contentType === CONTENT_TYPE_VIDEO && isCompressed(entry)) {
        throw new Error(
          `Video block "${entry.name}" must be stored uncompressed (ContentTypeVideo)`
        );
      }

      // Memory exhaustion guards (SECURITY.md): enforce MAX_DECOMPRESS_SIZE on compressed
      // blocks at index time, while allowing >1 GiB uncompressed blocks (e.g. ContentTypeVideo)
      // to open cleanly for seek-only GOP reads (full-block readBlock() remains capped).
      if (codec !== 'none') {
        if (entry.origSize > maxDecompBig) {
          throw new Error(
            `Block "${entry.name}" origSize (${entry.origSize}) exceeds MAX_DECOMPRESS_SIZE (${MAX_DECOMPRESS_SIZE})`
          );
        }
        if (entry.diskSize > maxDecompBig) {
          throw new Error(
            `Block "${entry.name}" diskSize (${entry.diskSize}) exceeds MAX_DECOMPRESS_SIZE (${MAX_DECOMPRESS_SIZE})`
          );
        }
      }

      if (entry.diskSize > 0n) {
        nonEmptySpans.push({
          start: entry.dataOffset,
          end: entry.dataOffset + entry.diskSize,
          name: entry.name,
        });
      }

      this.entries.push(entry);
      this.entryByName.set(entry.name, entry);
    }

    // Reject overlapping data blocks across the file
    nonEmptySpans.sort((a, b) => (a.start < b.start ? -1 : a.start > b.start ? 1 : 0));
    for (let k = 1; k < nonEmptySpans.length; k++) {
      const prev = nonEmptySpans[k - 1];
      const cur = nonEmptySpans[k];
      if (cur.start < prev.end) {
        throw new Error(
          `Overlapping block data ranges: "${prev.name}" [${prev.start}, ${prev.end}) overlaps "${cur.name}" [${cur.start}, ${cur.end})`
        );
      }
    }
  }

  private usesZstd(): boolean {
    if (this.header?.compressionDefault === COMPRESS_ZSTD) {
      return true;
    }
    for (const entry of this.entries) {
      if (resolveEntryCompression(entry, this.compressionDefault) === 'zstd') {
        return true;
      }
    }
    return false;
  }

  private async ensureZstdReady(): Promise<void> {
    if (!hasZstdSupport() && this.usesZstd()) {
      await initZstd();
    }
  }

  private async loadMetadata(): Promise<void> {
    // 1. Required: meta/wshard
    const wshardData = await this.readBlock(BLOCK_META_WSHARD);
    const wshardObj = parseJsonObject(wshardData, BLOCK_META_WSHARD);
    if (wshardObj.format !== 'W-SHARD') {
      throw new Error(
        `Invalid meta/wshard.format: ${String(wshardObj.format)} (expected "W-SHARD")`
      );
    }
    const schemaVer = wshardObj.version ?? wshardObj.wshard_version;
    if (schemaVer !== '0.1' && schemaVer !== '0.2') {
      throw new Error(
        `Unsupported W-SHARD metadata version: ${String(schemaVer)} (expected "0.1" or "0.2")`
      );
    }
    this._wshardMeta = wshardObj as unknown as WShardMeta;

    // 2. Required: meta/episode
    const episodeData = await this.readBlock(BLOCK_META_EPISODE);
    const epObj = parseJsonObject(episodeData, BLOCK_META_EPISODE);
    if (typeof epObj.episode_id !== 'string') {
      throw new Error('Invalid meta/episode: missing string episode_id');
    }
    const lengthT = validateSafeInteger(epObj.length_T, 'meta/episode.length_T');
    if (lengthT < 0) {
      throw new Error(`Invalid meta/episode.length_T: ${lengthT} < 0`);
    }
    validateOptionalString(epObj.env_id, 'meta/episode.env_id');
    validateOptionalString(epObj.source, 'meta/episode.source');
    validateOptionalString(epObj.action_space, 'meta/episode.action_space');
    if (epObj.timebase !== undefined) {
      if (!isPlainObject(epObj.timebase)) {
        throw new Error('Invalid meta/episode.timebase: expected object');
      }
      validateOptionalString(epObj.timebase.type, 'meta/episode.timebase.type', true);
      if (epObj.timebase.dt_ns !== undefined) {
        validateFinitePositiveNumber(epObj.timebase.dt_ns, 'meta/episode.timebase.dt_ns');
      }
      if (epObj.timebase.tick_hz !== undefined) {
        validateFinitePositiveNumber(epObj.timebase.tick_hz, 'meta/episode.timebase.tick_hz');
      }
      validateOptionalString(epObj.timebase.epoch_ns_str, 'meta/episode.timebase.epoch_ns_str');
    }
    this._episodeMeta = epObj as unknown as EpisodeMeta;

    // 3. Required: meta/channels + strict dtype & shape bounds validation
    const channelsData = await this.readBlock(BLOCK_META_CHANNELS);
    const chanObj = parseJsonObject(channelsData, BLOCK_META_CHANNELS);
    if (!Array.isArray(chanObj.channels)) {
      throw new Error('Invalid meta/channels: expected "channels" array');
    }
    this._channelsMeta = chanObj as unknown as ChannelsMeta;
    this.validateChannelsMeta(this._channelsMeta, lengthT);

    // 4. Optional: meta/models
    if (this.hasBlock(BLOCK_META_MODELS)) {
      const modelsData = await this.readBlock(BLOCK_META_MODELS);
      const modelsObj = parseJsonObject(modelsData, BLOCK_META_MODELS);
      this._modelsMeta = modelsObj as unknown as ModelsMeta;
    }

    // 5. Optional: meta/identity (computes sealed 64-hex episodeIdentity)
    if (this.hasBlock(BLOCK_META_IDENTITY)) {
      const identData = await this.readBlock(BLOCK_META_IDENTITY);
      this._identityMeta = parseIdentityMeta(identData);
      this._episodeIdentity = sha256Hex(identData);
    }

    // 6. Optional: meta/provenance
    if (this.hasBlock(BLOCK_META_PROVENANCE)) {
      const provData = await this.readBlock(BLOCK_META_PROVENANCE);
      this._provenanceMeta = parseProvenanceMeta(provData);
    }

    // 7. Optional: meta/overlay (ROBOTICS_V02_SPEC.md §3.1)
    if (this.hasBlock(BLOCK_META_OVERLAY)) {
      const overlayData = await this.readBlock(BLOCK_META_OVERLAY);
      this._overlayMeta = parseOverlayMeta(overlayData);
    }

    // 8. Optional: event/* tracks (ROBOTICS_V02_SPEC.md §2.3)
    this._events = {};
    const eventPrefix = `${NS_EVENT}/`;
    for (const entry of this.entries) {
      if (entry.name.startsWith(eventPrefix)) {
        const trackName = entry.name.slice(eventPrefix.length);
        const eventBytes = await this.readBlock(entry.name);
        this._events[trackName] = parseEventTrack(trackName, eventBytes);
      }
    }
  }

  private validateChannelsMeta(channelsMeta: ChannelsMeta, episodeLengthT: number): void {
    for (let i = 0; i < channelsMeta.channels.length; i++) {
      const ch = channelsMeta.channels[i];
      if (!isPlainObject(ch)) {
        throw new Error(`Invalid meta/channels.channels[${i}]: expected object`);
      }
      if (typeof ch.id !== 'string' || ch.id.length === 0) {
        throw new Error(`Invalid meta/channels.channels[${i}].id: expected non-empty string`);
      }

      // Validates against the 13 allowed W-SHARD dtypes
      const elemByteSize = dtypeSize(ch.dtype);

      if (!Array.isArray(ch.shape)) {
        throw new Error(`Invalid shape on channel "${ch.id}": expected array`);
      }

      let shapeProduct = 1;
      for (let d = 0; d < ch.shape.length; d++) {
        const dim = validateSafeInteger(ch.shape[d], `channel "${ch.id}" shape[${d}]`);
        if (dim <= 0) {
          throw new Error(`Invalid non-positive dimension ${dim} in channel "${ch.id}" shape`);
        }
        if (shapeProduct > Math.floor(MAX_DECOMPRESS_SIZE / dim)) {
          throw new Error(`Shape product overflow in channel "${ch.id}"`);
        }
        shapeProduct *= dim;
      }

      if (shapeProduct > Math.floor(MAX_DECOMPRESS_SIZE / elemByteSize)) {
        throw new Error(`Per-step byte size overflow in channel "${ch.id}"`);
      }
      const stepBytes = shapeProduct * elemByteSize;

      validateOptionalString(ch.signal_block, `channel "${ch.id}".signal_block`, true);
      validateOptionalString(ch.index_block, `channel "${ch.id}".index_block`, true);
      validateOptionalString(ch.time_block, `channel "${ch.id}".time_block`, true);
      validateOptionalString(ch.unit, `channel "${ch.id}".unit`);
      validateOptionalString(ch.description, `channel "${ch.id}".description`);
      validateOptionalString(ch.modality, `channel "${ch.id}".modality`, true);
      validateOptionalString(ch.content_type, `channel "${ch.id}".content_type`, true);

      let validatedChLength: number | undefined;
      if (ch.length !== undefined) {
        validatedChLength = validateSafeInteger(ch.length, `channel "${ch.id}".length`);
        if (validatedChLength < 0) {
          throw new Error(`Invalid negative length ${validatedChLength} on channel "${ch.id}"`);
        }
      }
      if (ch.sampling_rate_hz !== undefined) {
        validateFinitePositiveNumber(
          ch.sampling_rate_hz,
          `channel "${ch.id}".sampling_rate_hz`
        );
      }
      if (ch.video !== undefined) {
        if (!isPlainObject(ch.video)) {
          throw new Error(`Invalid video metadata on channel "${ch.id}": expected object`);
        }
        if (typeof ch.video.codec !== 'string' || !SUPPORTED_VIDEO_CODECS.has(ch.video.codec)) {
          throw new Error(
            `Invalid video.codec on channel "${ch.id}": expected "h264", "av1", or "mjpeg", got ${String(ch.video.codec)}`
          );
        }
        if (typeof ch.video.pix_fmt !== 'string' || ch.video.pix_fmt.length === 0) {
          throw new Error(
            `Invalid video.pix_fmt on channel "${ch.id}": expected non-empty string`
          );
        }
        const vw = validateSafeInteger(ch.video.width, `channel "${ch.id}".video.width`);
        const vh = validateSafeInteger(ch.video.height, `channel "${ch.id}".video.height`);
        const vgop = validateSafeInteger(ch.video.gop_size, `channel "${ch.id}".video.gop_size`);
        if (vw <= 0 || vh <= 0) {
          throw new Error(
            `Invalid video dimensions ${vw}x${vh} on channel "${ch.id}": must be positive`
          );
        }
        if (vgop <= 0) {
          throw new Error(
            `Invalid video.gop_size ${vgop} on channel "${ch.id}": must be positive`
          );
        }
        validateFinitePositiveNumber(ch.video.fps, `channel "${ch.id}".video.fps`);
        if (ch.video.codec_config_b64 !== undefined) {
          if (
            typeof ch.video.codec_config_b64 !== 'string' ||
            (ch.video.codec_config_b64.length > 0 &&
              (ch.video.codec_config_b64.length % 4 !== 0 ||
                !BASE64_STD_RE.test(ch.video.codec_config_b64)))
          ) {
            throw new Error(
              `Invalid video.codec_config_b64 on channel "${ch.id}": expected standard base64 string`
            );
          }
        }
      }

      const blkName =
        typeof ch.signal_block === 'string' && ch.signal_block.length > 0
          ? ch.signal_block
          : signalBlock(ch.id);
      const entry = this.entryByName.get(blkName);
      if (!entry) {
        continue;
      }

      const isVideo =
        ch.modality === 'video' ||
        ch.video !== undefined ||
        (typeof ch.content_type === 'string' && ch.content_type.startsWith('video/')) ||
        entry.contentType === CONTENT_TYPE_VIDEO;

      if (!isVideo) {
        const origBytes = Number(entry.origSize);
        if (origBytes % stepBytes !== 0) {
          throw new Error(
            `Channel "${ch.id}" (${blkName}) origSize ${origBytes} is not divisible by element step size ${stepBytes} (dtype=${ch.dtype}, shape=[${ch.shape.join(',')}])`
          );
        }

        const isObsOrAct = blkName.startsWith('signal/') || blkName.startsWith('action/');
        if (isObsOrAct && ch.time_block === undefined) {
          const expectedLen = validatedChLength ?? episodeLengthT;
          if (expectedLen > 0 && origBytes !== expectedLen * stepBytes) {
            throw new Error(
              `Channel "${ch.id}" (${blkName}) origSize ${origBytes} != expected ${expectedLen * stepBytes} (${expectedLen} * ${stepBytes})`
            );
          }
        }
      } else {
        if (
          isCompressed(entry) ||
          resolveEntryCompression(entry, this.compressionDefault) !== 'none' ||
          entry.diskSize !== entry.origSize
        ) {
          throw new Error(
            `Video block "${blkName}" must be stored uncompressed (Spec §1.1)`
          );
        }
      }
    }
  }

  // ============================================================
  // Header, Index & Metadata accessors
  // ============================================================

  get shardHeader(): ShardHeader | null {
    return this.header;
  }

  indexEntries(): ReadonlyArray<IndexEntry> {
    return this.entries;
  }

  getEntry(name: string): IndexEntry | null {
    return this.entryByName.get(name) ?? null;
  }

  get wshardMeta(): WShardMeta | null {
    return this._wshardMeta;
  }

  get episodeMeta(): EpisodeMeta | null {
    return this._episodeMeta;
  }

  get channelsMeta(): ChannelsMeta | null {
    return this._channelsMeta;
  }

  get modelsMeta(): ModelsMeta | null {
    return this._modelsMeta;
  }

  get identityMeta(): IdentityMeta | null {
    return this._identityMeta;
  }

  /**
   * Sealed 64-hex SHA-256 fingerprint of the `meta/identity` block (or null if unsealed).
   */
  get episodeIdentity(): string | null {
    return this._episodeIdentity;
  }

  get provenanceMeta(): ProvenanceMeta | null {
    return this._provenanceMeta;
  }

  get provenance(): ProvenanceMeta | null {
    return this._provenanceMeta;
  }

  get overlayMeta(): OverlayMeta | null {
    return this._overlayMeta;
  }

  get overlay(): OverlayMeta | null {
    return this._overlayMeta;
  }

  get events(): Readonly<Record<string, EventTrack>> {
    return this._events;
  }

  eventNames(): string[] {
    return Object.keys(this._events);
  }

  getEventTrack(name: string): EventTrack | null {
    return this._events[name] ?? null;
  }

  /**
   * Get the number of timesteps (`meta/episode.length_T`).
   */
  get lengthT(): number {
    return this._episodeMeta?.length_T ?? 0;
  }

  /**
   * Re-hash every block's uncompressed bytes against `meta/identity` (and optionally
   * check against an expected 64-hex identity), returning the verified 64-hex identity.
   */
  async verifyIdentity(expected?: string): Promise<string> {
    if (expected !== undefined) {
      const norm = expected.trim().toLowerCase();
      if (!HEX64_RE.test(norm)) {
        throw new Error(`Expected identity must be 64 hex characters, got "${expected}"`);
      }
      expected = norm;
    }

    if (!this.hasBlock(BLOCK_META_IDENTITY)) {
      throw new Error(`No ${BLOCK_META_IDENTITY} block present in shard`);
    }

    const identBytes = await this.readBlock(BLOCK_META_IDENTITY);
    const identMeta = parseIdentityMeta(identBytes);
    const expectedCanon = canonicalizeIdentityMeta(identMeta.entries);
    if (!bytesEqual(identBytes, expectedCanon)) {
      throw new Error('meta/identity is not canonical JSON');
    }

    const actualLeaves: Record<string, string> = {};

    for (const entry of this.entries) {
      if (entry.name === BLOCK_META_IDENTITY) continue;
      const raw = await this.readBlock(entry.name);
      actualLeaves[entry.name] = sha256Hex(raw);
    }

    const allNames = Array.from(
      new Set([...Object.keys(identMeta.entries), ...Object.keys(actualLeaves)])
    )
      .map((name) => ({ name, utf8: encodeUtf8(name) }))
      .sort((a, b) => compareUtf8Bytes(a.utf8, b.utf8))
      .map((x) => x.name);

    for (const name of allNames) {
      if (identMeta.entries[name] !== actualLeaves[name]) {
        throw new Error(
          `Identity mismatch at "${name}": committed ${identMeta.entries[name] ?? '<missing>'}, actual ${actualLeaves[name] ?? '<missing>'}`
        );
      }
    }

    const sealedHex = sha256Hex(identBytes);
    if (expected !== undefined && sealedHex !== expected) {
      throw new Error(
        `Episode identity is ${sealedHex}, expected ${expected}`
      );
    }
    return sealedHex;
  }

  /**
   * Materialize high-level `Episode` summary object (with optional `rewards`/`terminations`
   * set to `null` when absent, e.g. on derived/overlay shards).
   */
  async toEpisode(): Promise<Episode> {
    if (!this._wshardMeta || !this._episodeMeta || !this._channelsMeta) {
      throw new Error('Reader is not open; call await reader.open() first');
    }

    const rewards = this.hasBlock(BLOCK_REWARD) ? await this.getReward() : null;
    const terminations = this.hasBlock(BLOCK_DONE) ? await this.getDone() : null;
    const truncations = this.hasBlock(BLOCK_TRUNCATION) ? await this.getTruncation() : null;
    const ticks = this.hasBlock(BLOCK_TIME_TICKS) ? await this.getTimeTicks() : null;
    const timestampsNs = this.hasBlock(BLOCK_TIME_TIMESTAMPS_NS)
      ? await this.getTimeTimestampsNs()
      : null;

    return {
      id: this._episodeMeta.episode_id,
      envId: this._episodeMeta.env_id ?? '',
      lengthT: this._episodeMeta.length_T,
      wshardMeta: this._wshardMeta,
      episodeMeta: this._episodeMeta,
      channelsMeta: this._channelsMeta,
      modelsMeta: this._modelsMeta,
      identityMeta: this._identityMeta,
      episodeIdentity: this._episodeIdentity,
      provenance: this._provenanceMeta,
      overlay: this._overlayMeta,
      events: { ...this._events },
      rewards,
      terminations,
      truncations,
      ticks,
      timestampsNs,
    };
  }

  // ============================================================
  // Block listing
  // ============================================================

  blockNames(): string[] {
    return this.entries.map((e) => e.name);
  }

  hasBlock(name: string): boolean {
    return this.entryByName.has(name);
  }

  blockSize(name: string): number {
    const entry = this.entryByName.get(name);
    if (!entry) {
      throw new Error(`Block not found: ${name}`);
    }
    return Number(entry.origSize);
  }

  // ============================================================
  // Raw block & range reading
  // ============================================================

  private readRawSlice(offset: number, length: number): Buffer {
    if (this.memBuf !== null) {
      if (offset < 0 || length < 0 || offset + length > this.memBuf.byteLength) {
        throw new RangeError(
          `Slice [${offset}, ${offset + length}) out of buffer bounds (${this.memBuf.byteLength})`
        );
      }
      // Copy into isolated Buffer/Uint8Array so callers mutating output cannot corrupt backing store
      const out = allocBytes(length);
      out.set(this.memBuf.subarray(offset, offset + length));
      return out;
    }

    if (this.fd === null || this.fsMod === null) {
      throw new Error('WShardReader is not open');
    }

    const buf = allocBytes(length);
    if (length > 0) {
      this.readExactFileBytes(this.fd, buf, 0, length, offset);
    }
    return buf;
  }

  /**
   * Read a block's uncompressed bytes, decompressing and verifying CRC32C as needed.
   */
  async readBlock(name: string): Promise<Buffer> {
    const entry = this.entryByName.get(name);
    if (!entry) {
      throw new Error(`Block not found: ${name}`);
    }

    if (
      entry.origSize > BigInt(MAX_DECOMPRESS_SIZE) ||
      entry.diskSize > BigInt(MAX_DECOMPRESS_SIZE)
    ) {
      throw new Error(
        `Block "${name}" origSize ${entry.origSize} exceeds MAX_DECOMPRESS_SIZE (${MAX_DECOMPRESS_SIZE})`
      );
    }

    const diskSize = Number(entry.diskSize);
    const origSize = Number(entry.origSize);

    const rawData = this.readRawSlice(Number(entry.dataOffset), diskSize);
    const codec = resolveEntryCompression(entry, this.compressionDefault);

    let uncompressed: Buffer;
    if (codec !== 'none') {
      const decompressor = new Compressor(codec, 'default');
      uncompressed = await decompressor.decompressAsync(rawData, origSize);
    } else {
      uncompressed = rawData;
    }

    const hasChecksumsFlag =
      this.header !== null && (this.header.flags & SHARD_FLAG_HAS_CHECKSUMS) !== 0;
    if (hasChecksumsFlag || entry.checksum !== 0) {
      const actual = crc32C(uncompressed);
      if (actual !== entry.checksum) {
        throw new Error(
          `Checksum mismatch for ${name}: expected ${entry.checksum.toString(16)}, got ${actual.toString(16)}`
        );
      }
    }

    return uncompressed;
  }

  // ============================================================
  // Video index & GOP range accessors (ROBOTICS_V02_SPEC.md §1)
  // ============================================================

  /**
   * Parse and validate the `WVID` v1 video index for `channelID` (`index/<channelID>`),
   * cross-checking packet bounds against `signal/<channelID>`'s uncompressed length.
   */
  async getVideoIndex(channelID: string): Promise<VideoIndex> {
    const chDef = this.getChannelDef(channelID);
    const idxBlockName = chDef?.index_block ?? indexBlock(channelID);
    const sigBlockName = chDef?.signal_block ?? signalBlock(channelID);

    const idxBytes = await this.readBlock(idxBlockName);
    const sigEntry = this.entryByName.get(sigBlockName);
    const bitstreamLen = sigEntry ? sigEntry.origSize : undefined;

    return parseVideoIndex(idxBytes, bitstreamLen);
  }

  /**
   * Read a raw byte range `[byteOffset, byteOffset + byteLen)` directly from an
   * uncompressed `signal/<channelID>` video bitstream without reading the whole stream.
   */
  async getVideoPacketRange(
    channelID: string,
    byteOffset: number,
    byteLen: number
  ): Promise<Buffer> {
    if (!Number.isSafeInteger(byteOffset) || byteOffset < 0) {
      throw new RangeError(`Invalid byteOffset: ${byteOffset}`);
    }
    if (!Number.isSafeInteger(byteLen) || byteLen < 0) {
      throw new RangeError(`Invalid byteLen: ${byteLen}`);
    }

    const chDef = this.getChannelDef(channelID);
    const sigBlockName = chDef?.signal_block ?? signalBlock(channelID);
    const entry = this.entryByName.get(sigBlockName);
    if (!entry) {
      throw new Error(`Video signal block not found: ${sigBlockName}`);
    }
    if (isCompressed(entry)) {
      throw new Error(
        `Video signal block "${sigBlockName}" is compressed; seek-only packet range read requires uncompressed video`
      );
    }

    const totalLen = entry.origSize;
    const reqOff = BigInt(byteOffset);
    const reqLen = BigInt(byteLen);
    if (reqOff > totalLen || reqLen > totalLen - reqOff) {
      throw new RangeError(
        `Video range [${byteOffset}, ${byteOffset + byteLen}) exceeds "${sigBlockName}" size ${totalLen}`
      );
    }
    if (byteLen > MAX_DECOMPRESS_SIZE) {
      throw new Error(
        `Video range length ${byteLen} exceeds MAX_DECOMPRESS_SIZE (${MAX_DECOMPRESS_SIZE})`
      );
    }

    const absStart = entry.dataOffset + reqOff;
    if (absStart > MAX_SAFE_BIGINT) {
      throw new RangeError(`Video range offset ${absStart} exceeds safe integer range`);
    }

    return this.readRawSlice(Number(absStart), byteLen);
  }

  /**
   * Read only the minimal enclosing GOP byte span for `targetFrameIdx` and split it
   * into individual frame packets `[keyframeIdx .. targetFrameIdx]` ready for WebCodecs.
   */
  async getVideoGopPackets(
    channelID: string,
    targetFrameIdx: number
  ): Promise<{
    gop: EnclosingGop;
    packets: Array<{ entry: VideoFrameEntry; data: Uint8Array }>;
  }> {
    const idx = await this.getVideoIndex(channelID);
    const gop = idx.enclosingGop(targetFrameIdx);
    const spanBytes = await this.getVideoPacketRange(
      channelID,
      gop.byteOffset,
      gop.byteLen
    );

    const packets: Array<{ entry: VideoFrameEntry; data: Uint8Array }> = [];
    for (let j = gop.keyframeIdx; j <= targetFrameIdx; j++) {
      const rec = idx.entries[j];
      const relStart = rec.byteOffset - gop.byteOffset;
      const relEnd = relStart + rec.byteLen;
      packets.push({
        entry: rec,
        data: spanBytes.subarray(relStart, relEnd),
      });
    }

    return { gop, packets };
  }

  // ============================================================
  // Time accessors
  // ============================================================

  async getTimeTicks(): Promise<number[]> {
    const data = await this.readBlock(BLOCK_TIME_TICKS);
    return decodeInt32(data);
  }

  async getTimeTimestampsNs(): Promise<bigint[]> {
    const data = await this.readBlock(BLOCK_TIME_TIMESTAMPS_NS);
    return decodeInt64(data);
  }

  async getChannelTimestampsNs(channelID: string): Promise<bigint[] | null> {
    const chDef = this.getChannelDef(channelID);
    const timeBlk = chDef?.time_block ?? `time/signal/${channelID}`;
    if (!this.hasBlock(timeBlk)) {
      return null;
    }
    const data = await this.readBlock(timeBlk);
    return decodeInt64(data);
  }

  // ============================================================
  // Action accessors
  // ============================================================

  async getAction(name: string): Promise<Buffer> {
    return this.readBlock(actionBlock(name));
  }

  async getActionFloat32(name: string): Promise<number[]> {
    const data = await this.readBlock(actionBlock(name));
    return decodeFloat32(data);
  }

  async getActionFloat32_2D(name: string, D: number): Promise<number[][]> {
    const data = await this.readBlock(actionBlock(name));
    return decodeFloat32_2D(data, D);
  }

  // ============================================================
  // Control accessors (`reward` / `done` / `truncation`, plus optional variants)
  // ============================================================

  hasReward(): boolean {
    return this.hasBlock(BLOCK_REWARD);
  }

  hasDone(): boolean {
    return this.hasBlock(BLOCK_DONE);
  }

  hasTruncation(): boolean {
    return this.hasBlock(BLOCK_TRUNCATION);
  }

  async getReward(): Promise<number[]> {
    const data = await this.readBlock(BLOCK_REWARD);
    return decodeFloat32(data);
  }

  async getRewardOrNull(): Promise<number[] | null> {
    if (!this.hasBlock(BLOCK_REWARD)) {
      return null;
    }
    return this.getReward();
  }

  async getDone(): Promise<boolean[]> {
    const data = await this.readBlock(BLOCK_DONE);
    return decodeBool(data);
  }

  async getDoneOrNull(): Promise<boolean[] | null> {
    if (!this.hasBlock(BLOCK_DONE)) {
      return null;
    }
    return this.getDone();
  }

  async getTruncation(): Promise<boolean[]> {
    const data = await this.readBlock(BLOCK_TRUNCATION);
    return decodeBool(data);
  }

  async getTruncationOrNull(): Promise<boolean[] | null> {
    if (!this.hasBlock(BLOCK_TRUNCATION)) {
      return null;
    }
    return this.getTruncation();
  }

  // ============================================================
  // Signal accessors
  // ============================================================

  async getSignal(channelID: string): Promise<Buffer> {
    return this.readBlock(signalBlock(channelID));
  }

  async getSignalFloat32(channelID: string): Promise<number[]> {
    const data = await this.readBlock(signalBlock(channelID));
    return decodeFloat32(data);
  }

  async getSignalFloat32_2D(channelID: string, D: number): Promise<number[][]> {
    const data = await this.readBlock(signalBlock(channelID));
    return decodeFloat32_2D(data, D);
  }

  // ============================================================
  // Omen accessors
  // ============================================================

  async getOmen(channelID: string, modelID: string): Promise<Buffer> {
    return this.readBlock(omenBlock(channelID, modelID));
  }

  async getOmenFloat32(channelID: string, modelID: string): Promise<number[]> {
    const data = await this.readBlock(omenBlock(channelID, modelID));
    return decodeFloat32(data);
  }

  async getOmenFloat32_2D(channelID: string, modelID: string, D: number): Promise<number[][]> {
    const data = await this.readBlock(omenBlock(channelID, modelID));
    return decodeFloat32_2D(data, D);
  }

  // ============================================================
  // Uncertainty accessors
  // ============================================================

  async getUncert(channelID: string, modelID: string, uncertType: string): Promise<Buffer> {
    return this.readBlock(uncertBlock(channelID, modelID, uncertType));
  }

  async getUncertFloat32(
    channelID: string,
    modelID: string,
    uncertType: string
  ): Promise<number[]> {
    const data = await this.readBlock(uncertBlock(channelID, modelID, uncertType));
    return decodeFloat32(data);
  }

  // ============================================================
  // Multi-modal signal accessors
  // ============================================================

  async getMultiModalSignal(group: string, modality: Modality): Promise<Buffer> {
    return this.readBlock(multiModalSignalBlock(group, modality));
  }

  async getMultiModalSignalFloat32(group: string, modality: Modality): Promise<number[]> {
    const data = await this.readBlock(multiModalSignalBlock(group, modality));
    return decodeFloat32(data);
  }

  async getMultiModalSignalFloat32_2D(
    group: string,
    modality: Modality,
    D: number
  ): Promise<number[][]> {
    const data = await this.readBlock(multiModalSignalBlock(group, modality));
    return decodeFloat32_2D(data, D);
  }

  // ============================================================
  // Latent action accessors
  // ============================================================

  async getLatentAction(modelID: string): Promise<Buffer> {
    return this.readBlock(latentActionBlock(modelID));
  }

  async getLatentActionFloat32(modelID: string): Promise<number[]> {
    const data = await this.readBlock(latentActionBlock(modelID));
    return decodeFloat32(data);
  }

  async getLatentActionFloat32_2D(modelID: string, latentDim: number): Promise<number[][]> {
    const data = await this.readBlock(latentActionBlock(modelID));
    return decodeFloat32_2D(data, latentDim);
  }

  async getLatentActionCodebook(modelID: string): Promise<Buffer> {
    return this.readBlock(latentCodebookBlock(modelID));
  }

  async getLatentActionCodebookInt32(modelID: string): Promise<number[]> {
    const data = await this.readBlock(latentCodebookBlock(modelID));
    return decodeInt32(data);
  }

  // ============================================================
  // Residual accessors
  // ============================================================

  async getResidualSign2ndDiff(channelID: string): Promise<Buffer> {
    return this.readBlock(residualSign2ndDiffBlock(channelID));
  }

  /**
   * Unpack 1-D `sign2nddiff` residual bits to `Int8Array` (`1 -> +1`, `0 -> -1`),
   * matching Go `UnpackResidualBits` and Python `unpack_residual_bits` exactly.
   */
  async getResidualSign2ndDiffUnpacked(channelID: string): Promise<Int8Array> {
    const packed = await this.getResidualSign2ndDiff(channelID);
    return unpackResidualBits(packed, this.lengthT);
  }

  /**
   * Unpack multi-dimensional `sign2nddiff` residual bits (`[T][D]`) from either raw
   * `D * ceil(T/8)` layout or length-prefixed `cowrie_bitmask` segments.
   */
  async getResidualSign2ndDiffMultiDimUnpacked(
    channelID: string,
    D?: number
  ): Promise<Int8Array[]> {
    const packed = await this.getResidualSign2ndDiff(channelID);
    const resolvedD =
      D ??
      (() => {
        const ch = this.getChannelDef(channelID);
        if (!ch || ch.shape.length === 0) return 1;
        return ch.shape.reduce((acc, v) => acc * v, 1);
      })();
    return unpackMultiDimResidualBits(
      packed,
      this.lengthT,
      resolvedD,
      this._wshardMeta?.residual_encoding
    );
  }

  // ============================================================
  // Channel helpers
  // ============================================================

  getChannelDef(channelID: string): ChannelDef | null {
    if (!this._channelsMeta) {
      return null;
    }
    return this._channelsMeta.channels.find((ch) => ch.id === channelID) ?? null;
  }

  channelIDs(): string[] {
    if (!this._channelsMeta) {
      return [];
    }
    return this._channelsMeta.channels.map((ch) => ch.id);
  }

  // ============================================================
  // Cleanup
  // ============================================================

  async close(): Promise<void> {
    if (this.fd !== null && this.fsMod !== null) {
      this.fsMod.closeSync(this.fd);
      this.fd = null;
    }
    this.memBuf = null;
    this.isOpen = false;
  }
}

// ============================================================
// Residual unpacking (exact Go/Python parity: bit 1 -> +1, bit 0 -> -1)
// ============================================================

/**
 * Unpack LSB-first residual bits to `Int8Array` of length `T`.
 * Bit `1` maps to `+1`, bit `0` maps to `-1` at all indices `0..T-1`
 * (matching Go `UnpackResidualBits` and Python `unpack_residual_bits`).
 */
export function unpackResidualBits(packed: Uint8Array, T: number): Int8Array {
  if (!Number.isInteger(T) || T < 0) {
    throw new RangeError(`Invalid residual length T=${T}`);
  }
  const neededBytes = Math.ceil(T / 8);
  if (packed.byteLength < neededBytes) {
    throw new Error(
      `Residual buffer too short for T=${T}: got ${packed.byteLength} bytes, expected >= ${neededBytes}`
    );
  }

  const result = new Int8Array(T);
  for (let i = 0; i < T; i++) {
    const byteIdx = i >>> 3;
    const bitIdx = i & 7;
    const bit = (packed[byteIdx] >>> bitIdx) & 1;
    result[i] = bit === 1 ? 1 : -1;
  }
  return result;
}

/**
 * Unpack multi-dimensional `[T][D]` residual bits (supports both raw `D * ceil(T/8)`
 * layout and 4-byte length-prefixed `cowrie_bitmask` segments).
 */
export function unpackMultiDimResidualBits(
  packed: Uint8Array,
  T: number,
  D: number,
  encoding?: string
): Int8Array[] {
  if (!Number.isInteger(T) || T < 0 || !Number.isInteger(D) || D <= 0) {
    throw new RangeError(`Invalid multi-dim residual dimensions T=${T}, D=${D}`);
  }
  const bytesPerDim = Math.ceil(T / 8);
  const perDim = new Array<Int8Array>(D);

  // Detect 4-byte length-prefixed cowrie_bitmask layout (`D * (4 + bytesPerDim)`)
  const isLengthPrefixed =
    encoding === 'cowrie_bitmask' ||
    (packed.byteLength !== D * bytesPerDim && packed.byteLength === D * (4 + bytesPerDim));

  if (isLengthPrefixed) {
    const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
    let offset = 0;
    for (let d = 0; d < D; d++) {
      if (offset + 4 > packed.byteLength) {
        throw new Error('Truncated multi-dim residual segment header');
      }
      const segLen = view.getUint32(offset, true);
      offset += 4;
      if (segLen > packed.byteLength - offset) {
        throw new Error('Truncated multi-dim residual segment payload');
      }
      perDim[d] = unpackResidualBits(packed.subarray(offset, offset + segLen), T);
      offset += segLen;
    }
  } else {
    if (packed.byteLength < D * bytesPerDim) {
      throw new Error(
        `Multi-dim residual buffer too short: got ${packed.byteLength}, expected ${D * bytesPerDim}`
      );
    }
    for (let d = 0; d < D; d++) {
      const start = d * bytesPerDim;
      perDim[d] = unpackResidualBits(packed.subarray(start, start + bytesPerDim), T);
    }
  }

  // Transpose to [T][D]
  const rows = new Array<Int8Array>(T);
  for (let t = 0; t < T; t++) {
    const row = new Int8Array(D);
    for (let d = 0; d < D; d++) {
      row[d] = perDim[d][t];
    }
    rows[t] = row;
  }
  return rows;
}

export { toBufferView };
