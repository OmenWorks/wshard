/**
 * W-SHARD compression support.
 *
 * Supports zstd and LZ4 compression matching Go/Python implementations:
 * - Zstd: Uses @bokuweb/zstd-wasm (auto-initialized by WShardReader.open / openBuffer / decompressAsync)
 * - LZ4: Hardened native JavaScript/TypeScript block codec matching Go's pierrec/lz4/v4
 */

import {
  allocBytes,
  toBufferView,
  toUint8Array,
  CONTENT_TYPE_VIDEO,
  MAX_DECOMPRESS_SIZE,
} from './types.js';
import type { CompressionType, CompressionLevel } from './types.js';

// Zstd WASM module state
let zstdModule: {
  compress: (data: Uint8Array, level?: number) => Uint8Array;
  decompress: (data: Uint8Array) => Uint8Array;
} | null = null;
let zstdInitialized = false;
let zstdInitPromise: Promise<void> | null = null;

/**
 * Initialize the Zstd WASM module.
 * Idempotent and safe to call concurrently; also invoked automatically by
 * `WShardReader.open()`, `WShardReader.openBuffer()`, and `decompressBlockAsync()`.
 */
export async function initZstd(wasmPath?: string): Promise<void> {
  if (zstdInitialized && zstdModule !== null) {
    return;
  }
  if (zstdInitPromise) {
    return zstdInitPromise;
  }

  zstdInitPromise = (async () => {
    try {
      const zstd = await import('@bokuweb/zstd-wasm');
      if (wasmPath !== undefined) {
        await (zstd.init as (path?: string) => Promise<void>)(wasmPath);
      } else {
        await zstd.init();
      }
      zstdModule = {
        compress: zstd.compress,
        decompress: zstd.decompress,
      };
      zstdInitialized = true;
    } catch (e) {
      zstdInitPromise = null;
      throw new Error(`Failed to initialize @bokuweb/zstd-wasm: ${e}`);
    }
  })();

  return zstdInitPromise;
}

/**
 * Check if Zstd WASM support is currently initialized and available.
 */
export function hasZstdSupport(): boolean {
  return zstdModule !== null;
}

export const ZSTD_MAGIC = 0xfd2fb528;
const ZSTD_MAX_BLOCK_SIZE = 128 * 1024; // 128 KiB per RFC 8878 §3.1.1.2

/**
 * Parsed RFC 8878 §3.1.1.1 Zstandard frame header & validated single-frame layout.
 */
export interface ZstdFrameHeader {
  frameContentSize: bigint;
  singleSegment: boolean;
  contentChecksum: boolean;
  dictionaryId: number;
  windowSize: bigint;
  headerSize: number;
  frameByteLength: number;
}

/**
 * Strict RFC 8878 §3.1.1.1–3.1.1.2 Zstandard single-frame parser.
 *
 * Validates magic `0xFD2FB528` (LE), `Frame_Header_Descriptor` (reserved bit == 0,
 * `FCS_Field_Size`, `Single_Segment_Flag`, `Dictionary_ID_Flag`), requires explicit
 * `Frame_Content_Size <= MAX_DECOMPRESS_SIZE`, bounds `Window_Size <= MAX_DECOMPRESS_SIZE`,
 * and walks 3-byte block headers to reject truncated blocks, RLE/raw size overflows,
 * and concatenated multi-frame / trailing-garbage inputs BEFORE invoking WASM.
 */
export function parseZstdFrameHeader(input: Uint8Array): ZstdFrameHeader {
  const u8 = toUint8Array(input);
  const len = u8.byteLength;
  if (len < 5) {
    throw new Error(`Zstd frame: input too short (${len} bytes < 5)`);
  }

  const magic = readU32LE(u8, 0);
  if (magic !== ZSTD_MAGIC) {
    throw new Error(
      `Zstd frame: invalid magic 0x${magic.toString(16).padStart(8, '0')} (expected 0xfd2fb528)`
    );
  }

  const fhd = u8[4];
  if ((fhd & 0x08) !== 0) {
    throw new Error(
      `Zstd frame: reserved bit set in Frame_Header_Descriptor (0x${fhd.toString(16).padStart(2, '0')})`
    );
  }

  const fcsFlag = (fhd >>> 6) & 0x03;
  const singleSegment = ((fhd >>> 5) & 0x01) !== 0;
  const contentChecksum = ((fhd >>> 2) & 0x01) !== 0;
  const dictionaryIdFlag = fhd & 0x03;

  let pos = 5;
  let windowSize = 0n;

  if (!singleSegment) {
    if (pos >= len) {
      throw new Error('Zstd frame: truncated Window_Descriptor');
    }
    const wd = u8[pos++];
    const exponent = wd >>> 3;
    const mantissa = wd & 0x07;
    const windowBase = 1n << BigInt(10 + exponent);
    windowSize = windowBase + (windowBase >> 3n) * BigInt(mantissa);
    if (windowSize > BigInt(MAX_DECOMPRESS_SIZE)) {
      throw new Error(
        `Zstd frame: Window_Size (${windowSize}) exceeds MAX_DECOMPRESS_SIZE (${MAX_DECOMPRESS_SIZE})`
      );
    }
  }

  const didFieldSize =
    dictionaryIdFlag === 0
      ? 0
      : dictionaryIdFlag === 1
        ? 1
        : dictionaryIdFlag === 2
          ? 2
          : 4;
  if (pos + didFieldSize > len) {
    throw new Error('Zstd frame: truncated Dictionary_ID');
  }
  let dictionaryId = 0;
  if (didFieldSize === 1) {
    dictionaryId = u8[pos];
  } else if (didFieldSize === 2) {
    dictionaryId = u8[pos] | (u8[pos + 1] << 8);
  } else if (didFieldSize === 4) {
    dictionaryId = readU32LE(u8, pos);
  }
  pos += didFieldSize;

  const fcsFieldSize =
    fcsFlag === 0
      ? singleSegment
        ? 1
        : 0
      : fcsFlag === 1
        ? 2
        : fcsFlag === 2
          ? 4
          : 8;
  if (fcsFieldSize === 0) {
    throw new Error(
      'Zstd frame: missing Frame_Content_Size in header (unknown-size streaming frames are rejected)'
    );
  }
  if (pos + fcsFieldSize > len) {
    throw new Error('Zstd frame: truncated Frame_Content_Size');
  }

  let frameContentSize: bigint;
  if (fcsFieldSize === 1) {
    frameContentSize = BigInt(u8[pos]);
  } else if (fcsFieldSize === 2) {
    frameContentSize = BigInt(u8[pos] | (u8[pos + 1] << 8)) + 256n;
  } else if (fcsFieldSize === 4) {
    frameContentSize = BigInt(readU32LE(u8, pos));
  } else {
    frameContentSize = new DataView(u8.buffer, u8.byteOffset + pos, 8).getBigUint64(0, true);
  }
  pos += fcsFieldSize;

  if (singleSegment) {
    windowSize = frameContentSize;
  }

  if (frameContentSize > BigInt(MAX_DECOMPRESS_SIZE)) {
    throw new Error(
      `Zstd frame: Frame_Content_Size (${frameContentSize}) exceeds MAX_DECOMPRESS_SIZE (${MAX_DECOMPRESS_SIZE})`
    );
  }

  const headerSize = pos;

  // Walk RFC 8878 §3.1.1.2 3-byte block headers to verify exact single-frame termination
  let rawOrRleOutBytes = 0n;
  while (true) {
    if (pos + 3 > len) {
      throw new Error('Zstd frame: truncated block header');
    }
    const bh = u8[pos] | (u8[pos + 1] << 8) | (u8[pos + 2] << 16);
    pos += 3;

    const lastBlock = (bh & 0x01) !== 0;
    const blockType = (bh >>> 1) & 0x03;
    const blockSize = bh >>> 3;

    if (blockType === 3) {
      throw new Error('Zstd frame: invalid reserved block type 3');
    }
    if (blockSize > ZSTD_MAX_BLOCK_SIZE) {
      throw new Error(
        `Zstd frame: block size ${blockSize} exceeds 128 KiB maximum (${ZSTD_MAX_BLOCK_SIZE})`
      );
    }

    const diskPayloadBytes = blockType === 1 ? 1 : blockSize;
    if (pos + diskPayloadBytes > len) {
      throw new Error('Zstd frame: truncated block payload');
    }

    if (blockType === 0 || blockType === 1) {
      rawOrRleOutBytes += BigInt(blockSize);
      if (rawOrRleOutBytes > frameContentSize) {
        throw new Error(
          `Zstd frame: uncompressed block size (${rawOrRleOutBytes}) exceeds Frame_Content_Size (${frameContentSize})`
        );
      }
    }

    pos += diskPayloadBytes;
    if (lastBlock) {
      break;
    }
  }

  if (contentChecksum) {
    if (pos + 4 > len) {
      throw new Error('Zstd frame: truncated Content_Checksum');
    }
    pos += 4;
  }

  if (pos !== len) {
    throw new Error(
      `Zstd frame: concatenated multi-frame or trailing bytes after frame end (${pos} != ${len})`
    );
  }

  return {
    frameContentSize,
    singleSegment,
    contentChecksum,
    dictionaryId,
    windowSize,
    headerSize,
    frameByteLength: pos,
  };
}

function validateDecompressSize(origSize: number, codec: string): void {
  if (!Number.isInteger(origSize) || origSize < 0 || origSize > MAX_DECOMPRESS_SIZE) {
    throw new Error(
      `${codec} decompress: origSize ${origSize} out of bounds [0, ${MAX_DECOMPRESS_SIZE}]`
    );
  }
}

/**
 * Compressor handles block compression and decompression.
 */
export class Compressor {
  readonly type: CompressionType;
  readonly level: CompressionLevel;

  constructor(type: CompressionType, level: CompressionLevel = 'default') {
    this.type = type;
    this.level = level;
  }

  /**
   * Compress data synchronously.
   * For zstd, ensure `await initZstd()` has been called or use `compressAsync()`.
   */
  compress(data: Uint8Array): Buffer {
    if (this.type === 'none' || data.byteLength === 0) {
      return toBufferView(data);
    }

    switch (this.type) {
      case 'zstd':
        return this.compressZstd(data);
      case 'lz4':
        return this.compressLz4(data);
      default:
        return toBufferView(data);
    }
  }

  /**
   * Compress data asynchronously (auto-initializes zstd if needed).
   */
  async compressAsync(data: Uint8Array): Promise<Buffer> {
    if (this.type === 'none' || data.byteLength === 0) {
      return toBufferView(data);
    }

    if (this.type === 'zstd' && !hasZstdSupport()) {
      await initZstd();
    }

    return this.compress(data);
  }

  /**
   * Decompress data synchronously.
   * For zstd, ensure `await initZstd()` has been called or use `decompressAsync()`.
   */
  decompress(data: Uint8Array, origSize: number): Buffer {
    validateDecompressSize(origSize, this.type.toUpperCase());

    if (this.type === 'none') {
      return toBufferView(data);
    }
    if (origSize === 0 && data.byteLength === 0) {
      return allocBytes(0);
    }

    switch (this.type) {
      case 'zstd':
        return this.decompressZstd(data, origSize);
      case 'lz4':
        return this.decompressLz4(data, origSize);
      default:
        return toBufferView(data);
    }
  }

  /**
   * Decompress data asynchronously (auto-initializes zstd if needed).
   */
  async decompressAsync(data: Uint8Array, origSize: number): Promise<Buffer> {
    validateDecompressSize(origSize, this.type.toUpperCase());

    if (this.type === 'none') {
      return toBufferView(data);
    }
    if (origSize === 0 && data.byteLength === 0) {
      return allocBytes(0);
    }

    if (this.type === 'zstd' && !hasZstdSupport()) {
      await initZstd();
    }

    return this.decompress(data, origSize);
  }

  private compressZstd(data: Uint8Array): Buffer {
    if (!zstdModule) {
      throw new Error(
        'Zstd compression requested but @bokuweb/zstd-wasm not initialized. ' +
        'Call await initZstd() or use compressAsync().'
      );
    }
    const level = this.getZstdLevel();
    const u8 = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const compressed = zstdModule.compress(u8, level);
    const out = allocBytes(compressed.byteLength);
    out.set(compressed);
    return out;
  }

  private decompressZstd(data: Uint8Array, origSize: number): Buffer {
    if (!zstdModule) {
      throw new Error(
        'Zstd decompression requested before @bokuweb/zstd-wasm initialization. ' +
        'Call await initZstd() or use WShardReader.open() / decompressAsync().'
      );
    }

    if (data.byteLength === 0) {
      throw new Error(`Zstd decompress: empty input for expected origSize ${origSize}`);
    }

    const u8 = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const frameHeader = parseZstdFrameHeader(u8);
    if (frameHeader.frameContentSize !== BigInt(origSize)) {
      throw new Error(
        `Zstd frame content size mismatch: got ${frameHeader.frameContentSize}, expected ${origSize}`
      );
    }

    let decompressed: Uint8Array;
    try {
      decompressed = zstdModule.decompress(u8);
    } catch (e) {
      throw new Error(`Failed to decompress zstd data: ${e}`);
    }

    if (decompressed.byteLength !== origSize) {
      throw new Error(
        `Zstd decompressed size mismatch: got ${decompressed.byteLength}, expected ${origSize}`
      );
    }

    const out = allocBytes(decompressed.byteLength);
    out.set(decompressed);
    return out;
  }

  private compressLz4(data: Uint8Array): Buffer {
    return lz4CompressBlock(data);
  }

  private decompressLz4(data: Uint8Array, origSize: number): Buffer {
    return lz4DecompressBlock(data, origSize);
  }

  private getZstdLevel(): number {
    switch (this.level) {
      case 'fastest':
        return 1;
      case 'best':
        return 19;
      default:
        return 3;
    }
  }

  close(): void {
    // Stateless per-call codec
  }
}

/**
 * Standalone block compression.
 */
export function compressBlock(
  data: Uint8Array,
  type: CompressionType,
  level: CompressionLevel = 'default'
): Buffer {
  const c = new Compressor(type, level);
  try {
    return c.compress(data);
  } finally {
    c.close();
  }
}

/**
 * Standalone block compression (async, auto-initializes zstd).
 */
export async function compressBlockAsync(
  data: Uint8Array,
  type: CompressionType,
  level: CompressionLevel = 'default'
): Promise<Buffer> {
  const c = new Compressor(type, level);
  try {
    return await c.compressAsync(data);
  } finally {
    c.close();
  }
}

/**
 * Standalone block decompression.
 */
export function decompressBlock(
  data: Uint8Array,
  origSize: number,
  type: CompressionType
): Buffer {
  const c = new Compressor(type, 'default');
  try {
    return c.decompress(data, origSize);
  } finally {
    c.close();
  }
}

/**
 * Standalone block decompression (async, auto-initializes zstd).
 */
export async function decompressBlockAsync(
  data: Uint8Array,
  origSize: number,
  type: CompressionType
): Promise<Buffer> {
  const c = new Compressor(type, 'default');
  try {
    return await c.decompressAsync(data, origSize);
  } finally {
    c.close();
  }
}

/**
 * Check if block should be compressed.
 * Skips video bitstreams (`ContentTypeVideo`), `index/*` blocks, and tiny blocks (<64B).
 */
export function shouldCompress(
  blockName: string,
  data: Uint8Array,
  contentType = 0
): boolean {
  if (contentType === CONTENT_TYPE_VIDEO || blockName.startsWith('index/')) {
    return false;
  }
  if (data.byteLength < 64) {
    return false;
  }
  return true;
}

// ============================================================
// Hardened LZ4 Block Format Implementation
// ============================================================

const LZ4_MIN_MATCH = 4;
const LZ4_MIN_INPUT_SIZE = 16;
const LZ4_MFLIMIT = 12;
const LZ4_LAST_LITERALS = 8;
const LZ4_MAX_MATCH_DISTANCE = 65535;
const LZ4_HASH_LOG = 12;
const LZ4_HASH_SIZE = 1 << LZ4_HASH_LOG;

function readU32LE(data: Uint8Array, pos: number): number {
  return (
    (data[pos] |
      (data[pos + 1] << 8) |
      (data[pos + 2] << 16) |
      (data[pos + 3] << 24)) >>>
    0
  );
}

function lz4Hash(data: Uint8Array, pos: number): number {
  const v = readU32LE(data, pos);
  return (Math.imul(v, 2654435761) >>> (32 - LZ4_HASH_LOG)) & (LZ4_HASH_SIZE - 1);
}

function lz4StoreLiterals(src: Uint8Array): Buffer {
  const len = src.byteLength;
  const extBytes = len >= 15 ? Math.floor((len - 15) / 255) + 1 : 0;
  const out = allocBytes(1 + extBytes + len);

  let pos = 0;
  out[pos++] = Math.min(len, 15) << 4;
  if (len >= 15) {
    let remaining = len - 15;
    while (remaining >= 255) {
      out[pos++] = 255;
      remaining -= 255;
    }
    out[pos++] = remaining;
  }
  out.set(src, pos);
  return out;
}

/**
 * LZ4 block compression matching Go's pierrec/lz4/v4 and C lz4.block format.
 * Always emits a valid LZ4 block stream (using literal-only encoding when
 * input is incompressible) so `lz4DecompressBlock(lz4CompressBlock(x), x.length)`
 * roundtrips unconditionally.
 */
export function lz4CompressBlock(srcInput: Uint8Array): Buffer {
  const src = toUint8Array(srcInput);
  if (src.byteLength === 0) {
    return allocBytes(0);
  }

  if (src.byteLength < LZ4_MIN_INPUT_SIZE) {
    return lz4StoreLiterals(src);
  }

  const dst: number[] = [];
  const hashTable = new Int32Array(LZ4_HASH_SIZE).fill(-1);

  const searchLimit = src.byteLength - LZ4_MFLIMIT;
  const matchLimit = src.byteLength - LZ4_LAST_LITERALS;
  let srcPos = 0;
  let anchor = 0;

  while (srcPos <= searchLimit) {
    const h = lz4Hash(src, srcPos);
    const ref = hashTable[h];
    hashTable[h] = srcPos;

    if (
      ref >= 0 &&
      srcPos - ref <= LZ4_MAX_MATCH_DISTANCE &&
      readU32LE(src, ref) === readU32LE(src, srcPos)
    ) {
      const literalLen = srcPos - anchor;

      let matchLen = LZ4_MIN_MATCH;
      while (
        srcPos + matchLen < matchLimit &&
        src[ref + matchLen] === src[srcPos + matchLen]
      ) {
        matchLen++;
      }

      const token =
        (Math.min(literalLen, 15) << 4) | Math.min(matchLen - LZ4_MIN_MATCH, 15);
      dst.push(token);

      if (literalLen >= 15) {
        let remaining = literalLen - 15;
        while (remaining >= 255) {
          dst.push(255);
          remaining -= 255;
        }
        dst.push(remaining);
      }

      for (let i = anchor; i < srcPos; i++) {
        dst.push(src[i]);
      }

      const offset = srcPos - ref;
      dst.push(offset & 0xff);
      dst.push((offset >>> 8) & 0xff);

      if (matchLen - LZ4_MIN_MATCH >= 15) {
        let remaining = matchLen - LZ4_MIN_MATCH - 15;
        while (remaining >= 255) {
          dst.push(255);
          remaining -= 255;
        }
        dst.push(remaining);
      }

      srcPos += matchLen;
      anchor = srcPos;
    } else {
      srcPos++;
    }
  }

  if (anchor === 0) {
    return lz4StoreLiterals(src);
  }

  const literalLen = src.byteLength - anchor;
  if (literalLen > 0) {
    const token = Math.min(literalLen, 15) << 4;
    dst.push(token);

    if (literalLen >= 15) {
      let remaining = literalLen - 15;
      while (remaining >= 255) {
        dst.push(255);
        remaining -= 255;
      }
      dst.push(remaining);
    }

    for (let i = anchor; i < src.byteLength; i++) {
      dst.push(src[i]);
    }
  }

  const literalOnlyLen =
    1 + (src.byteLength >= 15 ? Math.floor((src.byteLength - 15) / 255) + 1 : 0) + src.byteLength;
  if (dst.length > literalOnlyLen) {
    return lz4StoreLiterals(src);
  }

  const out = allocBytes(dst.length);
  for (let i = 0; i < dst.length; i++) {
    out[i] = dst[i];
  }
  return out;
}

/**
 * Hardened LZ4 block decompression with strict bounds checks on every source read
 * and destination write/match-copy.
 */
export function lz4DecompressBlock(srcInput: Uint8Array, dstSize: number): Buffer {
  const src = toUint8Array(srcInput);

  if (!Number.isInteger(dstSize) || dstSize < 0 || dstSize > MAX_DECOMPRESS_SIZE) {
    throw new Error(
      `LZ4 decompress: dstSize ${dstSize} out of bounds [0, ${MAX_DECOMPRESS_SIZE}]`
    );
  }

  if (dstSize === 0) {
    if (src.byteLength === 0 || (src.byteLength === 1 && src[0] === 0)) {
      return allocBytes(0);
    }
    throw new Error(`LZ4: non-empty compressed stream (${src.byteLength}B) for dstSize 0`);
  }

  if (src.byteLength === 0) {
    throw new Error(`LZ4: empty input buffer for expected dstSize ${dstSize}`);
  }

  const srcLen = src.byteLength;
  let dst = allocBytes(Math.min(dstSize, Math.max(srcLen * 8, 65536)));
  const ensureDstCapacity = (needed: number): void => {
    if (needed <= dst.byteLength) {
      return;
    }
    let nextCap = dst.byteLength;
    while (nextCap < needed) {
      nextCap = Math.min(dstSize, nextCap * 2);
    }
    const grown = allocBytes(nextCap);
    grown.set(dst.subarray(0, dstPos), 0);
    dst = grown;
  };

  let srcPos = 0;
  let dstPos = 0;

  while (srcPos < srcLen) {
    const token = src[srcPos++];
    let literalLen = token >>> 4;
    const matchLenNib = token & 0x0f;

    // Literal length extension
    if (literalLen === 15) {
      let s = 255;
      while (s === 255) {
        if (srcPos >= srcLen) {
          throw new Error('LZ4: truncated literal length');
        }
        s = src[srcPos++];
        literalLen += s;
        if (literalLen > dstSize - dstPos) {
          throw new Error('LZ4: literal length overflows destination buffer');
        }
      }
    }

    // Strict bounds check on literal read & write
    if (literalLen > srcLen - srcPos) {
      throw new Error(
        `LZ4: literal length ${literalLen} exceeds remaining source bytes ${srcLen - srcPos}`
      );
    }
    if (literalLen > dstSize - dstPos) {
      throw new Error(
        `LZ4: literal copy (${literalLen}) overflows destination buffer (${dstSize - dstPos} remaining)`
      );
    }

    if (literalLen > 0) {
      ensureDstCapacity(dstPos + literalLen);
      dst.set(src.subarray(srcPos, srcPos + literalLen), dstPos);
      srcPos += literalLen;
      dstPos += literalLen;
    }

    // Last sequence ends immediately after literals (no offset or match)
    if (srcPos === srcLen) {
      break;
    }

    // Read 16-bit little-endian match offset
    if (srcPos + 2 > srcLen) {
      throw new Error('LZ4: truncated match offset');
    }
    const offset = src[srcPos] | (src[srcPos + 1] << 8);
    srcPos += 2;

    if (offset === 0 || offset > dstPos) {
      throw new Error(`LZ4: invalid match offset ${offset} at dstPos ${dstPos}`);
    }

    // Match length extension
    let actualMatchLen = matchLenNib + LZ4_MIN_MATCH;
    if (matchLenNib === 15) {
      let s = 255;
      while (s === 255) {
        if (srcPos >= srcLen) {
          throw new Error('LZ4: truncated match length');
        }
        s = src[srcPos++];
        actualMatchLen += s;
        if (actualMatchLen > dstSize - dstPos) {
          throw new Error('LZ4: match length overflows destination buffer');
        }
      }
    }

    if (actualMatchLen > dstSize - dstPos) {
      throw new Error(
        `LZ4: match copy (${actualMatchLen}) overflows destination buffer (${dstSize - dstPos} remaining)`
      );
    }

    ensureDstCapacity(dstPos + actualMatchLen);
    const matchPos = dstPos - offset;
    // Byte-by-byte copy preserves overlapping RLE match semantics (offset < actualMatchLen)
    for (let i = 0; i < actualMatchLen; i++) {
      dst[dstPos++] = dst[matchPos + i];
    }
  }

  if (dstPos !== dstSize) {
    throw new Error(
      `LZ4: decompressed size mismatch: produced ${dstPos} bytes, expected ${dstSize}`
    );
  }

  return dst;
}
