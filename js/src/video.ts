/**
 * W-SHARD Robotics v0.2 Keyframe-Indexed Video Index (`WVID` v1) parser, encoder,
 * and Enclosing-GOP random-access helpers.
 *
 * Normative reference: docs/ROBOTICS_V02_SPEC.md §1.3–1.4, §1.7, §1.10.
 * Zero Node-only dependencies — works directly in browser viewers and Node.js.
 */

export const VIDEO_INDEX_MAGIC = 'WVID';
export const VIDEO_INDEX_VERSION = 1;
export const VIDEO_INDEX_HEADER_SIZE = 16;
export const VIDEO_INDEX_RECORD_SIZE = 32;
export const VIDEO_FLAG_KEYFRAME = 0x00000001;
export const MAX_VIDEO_FRAMES = 1_000_000;
export const MAX_VIDEO_PACKET_BYTES = 64 * 1024 * 1024; // 64 MiB
export const MAX_VIDEO_PACKET_GAP_BYTES = 64;
export const MAX_VIDEO_GOP_BYTES = 256 * 1024 * 1024; // 256 MiB

const UINT64_MAX = 0xffffffffffffffffn;
const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

/**
 * Single 32-byte frame entry in a `WVID` v1 index.
 */
export interface VideoFrameEntry {
  frameIdx: number;
  flags: number;
  isKeyframe: boolean;
  ptsNs: bigint;
  byteOffset: number;
  byteOffsetBigInt: bigint;
  byteLen: number;
}

/**
 * Minimal enclosing GOP range needed to cold-decode `frameIdx`.
 */
export interface EnclosingGop {
  keyframeIdx: number;
  frameIdx: number;
  byteOffset: number;
  byteOffsetBigInt: bigint;
  byteLen: number;
  byteLenBigInt: bigint;
  packetCount: number;
}

/**
 * Coalesced GOP decode run for multi-frame random access (ROBOTICS_V02_SPEC.md §1.7).
 */
export interface GopRun {
  keyframeIdx: number;
  endFrameIdx: number;
  byteOffset: number;
  byteOffsetBigInt: bigint;
  byteLen: number;
  byteLenBigInt: bigint;
  targets: number[];
}

/**
 * Parsed `WVID` v1 video index.
 */
export interface VideoIndex {
  version: number;
  flags: number;
  frameCount: number;
  keyframeCount: number;
  keyframeIndices: number[];
  entries: VideoFrameEntry[];
  enclosingGop(frameIdx: number): EnclosingGop;
  minimalGopRuns(indices: readonly number[]): GopRun[];
}

/**
 * Input frame record for `encodeVideoIndex`.
 */
export interface VideoFrameInput {
  frameIdx?: number;
  flags?: number;
  isKeyframe?: boolean;
  ptsNs: bigint | number;
  byteOffset: bigint | number;
  byteLen: number;
}

function toSafeNumber(v: bigint, label: string): number {
  if (v > MAX_SAFE_BIGINT) {
    throw new Error(`WVID: ${label} ${v} exceeds Number.MAX_SAFE_INTEGER`);
  }
  return Number(v);
}

function normalizeBitstreamLen(bitstreamLen?: number | bigint): bigint | undefined {
  if (bitstreamLen === undefined) {
    return undefined;
  }
  if (typeof bitstreamLen === 'bigint') {
    if (bitstreamLen < 0n) {
      throw new Error(`WVID: bitstreamLen must be non-negative, got ${bitstreamLen}`);
    }
    return bitstreamLen;
  }
  if (!Number.isInteger(bitstreamLen) || bitstreamLen < 0) {
    throw new Error(`WVID: bitstreamLen must be a non-negative integer, got ${bitstreamLen}`);
  }
  return BigInt(bitstreamLen);
}

/**
 * Find the minimal enclosing GOP span `[rec[kf].byteOffset, rec[frameIdx].end)`
 * for `frameIdx` (ROBOTICS_V02_SPEC.md §1.7).
 */
export function enclosingGop(
  index: Pick<VideoIndex, 'entries' | 'keyframeIndices'>,
  frameIdx: number
): EnclosingGop {
  const { entries, keyframeIndices } = index;
  if (!Number.isInteger(frameIdx) || frameIdx < 0 || frameIdx >= entries.length) {
    throw new RangeError(
      `WVID: frameIdx ${frameIdx} out of range [0, ${entries.length})`
    );
  }

  // Binary search keyframeIndices for largest keyframe <= frameIdx
  let lo = 0;
  let hi = keyframeIndices.length - 1;
  let kfPos = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (keyframeIndices[mid] <= frameIdx) {
      kfPos = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }

  if (kfPos < 0) {
    throw new Error(`WVID: no preceding keyframe found for frameIdx ${frameIdx}`);
  }

  const keyframeIdx = keyframeIndices[kfPos];
  const startByte = entries[keyframeIdx].byteOffsetBigInt;
  const target = entries[frameIdx];
  const endByte = target.byteOffsetBigInt + BigInt(target.byteLen);
  if (endByte < startByte) {
    throw new Error(
      `WVID: GOP endByte (${endByte}) < startByte (${startByte}) for frameIdx ${frameIdx}`
    );
  }

  for (let k = keyframeIdx + 1; k <= frameIdx; k++) {
    const prev = entries[k - 1];
    const cur = entries[k];
    const prevEnd = prev.byteOffsetBigInt + BigInt(prev.byteLen);
    if (cur.byteOffsetBigInt < prevEnd) {
      throw new Error(
        `WVID: overlapping or non-monotonic byte_offset at record ${k}: ${cur.byteOffsetBigInt} < ${prevEnd}`
      );
    }
    const gapBytes = cur.byteOffsetBigInt - prevEnd;
    if (gapBytes > BigInt(MAX_VIDEO_PACKET_GAP_BYTES)) {
      throw new Error(
        `WVID: packet gap ${gapBytes} at record ${k} exceeds MAX_VIDEO_PACKET_GAP_BYTES (${MAX_VIDEO_PACKET_GAP_BYTES})`
      );
    }
  }

  const spanLen = endByte - startByte;
  if (spanLen > BigInt(MAX_VIDEO_GOP_BYTES)) {
    throw new Error(
      `WVID: GOP byteLen ${spanLen} exceeds MAX_VIDEO_GOP_BYTES (${MAX_VIDEO_GOP_BYTES})`
    );
  }

  return {
    keyframeIdx,
    frameIdx,
    byteOffset: toSafeNumber(startByte, 'GOP byteOffset'),
    byteOffsetBigInt: startByte,
    byteLen: toSafeNumber(spanLen, 'GOP byteLen'),
    byteLenBigInt: spanLen,
    packetCount: frameIdx - keyframeIdx + 1,
  };
}

/**
 * Group requested frame indices by nearest preceding keyframe into minimal
 * non-redundant GOP decode runs (ROBOTICS_V02_SPEC.md §1.7).
 */
export function minimalGopRuns(
  index: Pick<VideoIndex, 'entries' | 'keyframeIndices'>,
  indices: readonly number[]
): GopRun[] {
  if (indices.length === 0) {
    return [];
  }

  const byKf = new Map<number, Set<number>>();
  for (const q of indices) {
    const gop = enclosingGop(index, q);
    let set = byKf.get(gop.keyframeIdx);
    if (!set) {
      set = new Set<number>();
      byKf.set(gop.keyframeIdx, set);
    }
    set.add(q);
  }

  const sortedKfs = Array.from(byKf.keys()).sort((a, b) => a - b);
  const runs: GopRun[] = [];
  for (const kf of sortedKfs) {
    const targets = Array.from(byKf.get(kf)!).sort((a, b) => a - b);
    const endFrameIdx = targets[targets.length - 1];
    const gop = enclosingGop(index, endFrameIdx);
    runs.push({
      keyframeIdx: kf,
      endFrameIdx,
      byteOffset: gop.byteOffset,
      byteOffsetBigInt: gop.byteOffsetBigInt,
      byteLen: gop.byteLen,
      byteLenBigInt: gop.byteLenBigInt,
      targets,
    });
  }
  return runs;
}

/**
 * Parse and fail-closed validate a `WVID` v1 binary video index
 * per ROBOTICS_V02_SPEC.md §1.3–1.4 & §1.10.
 */
export function parseVideoIndex(
  bytes: Uint8Array | ArrayBuffer,
  bitstreamLen?: number | bigint
): VideoIndex {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const bsLen = normalizeBitstreamLen(bitstreamLen);

  if (u8.byteLength < VIDEO_INDEX_HEADER_SIZE) {
    throw new Error(
      `WVID: buffer too short (${u8.byteLength} < ${VIDEO_INDEX_HEADER_SIZE})`
    );
  }

  if (
    u8[0] !== 0x57 || // 'W'
    u8[1] !== 0x56 || // 'V'
    u8[2] !== 0x49 || // 'I'
    u8[3] !== 0x44    // 'D'
  ) {
    const hex = Array.from(u8.subarray(0, 4))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    throw new Error(`WVID: invalid magic 0x${hex} (expected "WVID")`);
  }

  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const version = view.getUint16(4, true);
  if (version !== VIDEO_INDEX_VERSION) {
    throw new Error(`WVID: unsupported version ${version} (expected ${VIDEO_INDEX_VERSION})`);
  }

  const entrySize = view.getUint16(6, true);
  if (entrySize !== VIDEO_INDEX_RECORD_SIZE) {
    throw new Error(
      `WVID: invalid entry_size ${entrySize} (expected ${VIDEO_INDEX_RECORD_SIZE})`
    );
  }

  const frameCount = view.getUint32(8, true);
  if (frameCount > MAX_VIDEO_FRAMES) {
    throw new Error(
      `WVID: frame_count ${frameCount} exceeds MAX_VIDEO_FRAMES (${MAX_VIDEO_FRAMES})`
    );
  }

  const headerFlags = view.getUint32(12, true);
  if (headerFlags !== 0) {
    throw new Error(`WVID: non-zero header flags 0x${headerFlags.toString(16)}`);
  }

  const expectedByteLen = VIDEO_INDEX_HEADER_SIZE + frameCount * VIDEO_INDEX_RECORD_SIZE;
  if (u8.byteLength !== expectedByteLen) {
    throw new Error(
      `WVID: buffer byteLength ${u8.byteLength} != expected ${expectedByteLen} (16 + 32 * ${frameCount})`
    );
  }

  const entries = new Array<VideoFrameEntry>(frameCount);
  const keyframeIndices: number[] = [];
  let prevPtsNs = 0n;
  let prevEndOffset = 0n;
  let currentGopStartOffset = 0n;

  for (let i = 0; i < frameCount; i++) {
    const base = VIDEO_INDEX_HEADER_SIZE + i * VIDEO_INDEX_RECORD_SIZE;
    const frameIdx = view.getUint32(base, true);
    const flags = view.getUint32(base + 4, true);
    const ptsNs = view.getBigInt64(base + 8, true);
    const byteOffsetBigInt = view.getBigUint64(base + 16, true);
    const byteLen = view.getUint32(base + 24, true);
    const reserved = view.getUint32(base + 28, true);

    if (frameIdx !== i) {
      throw new Error(`WVID: record ${i} frame_idx ${frameIdx} != ${i}`);
    }
    if ((flags & ~VIDEO_FLAG_KEYFRAME) !== 0) {
      throw new Error(
        `WVID: record ${i} has reserved flag bits set: 0x${flags.toString(16)}`
      );
    }
    if (reserved !== 0) {
      throw new Error(
        `WVID: record ${i} has non-zero reserved field: 0x${reserved.toString(16)}`
      );
    }
    if (byteLen > MAX_VIDEO_PACKET_BYTES) {
      throw new Error(
        `WVID: record ${i} byte_len ${byteLen} exceeds MAX_VIDEO_PACKET_BYTES (${MAX_VIDEO_PACKET_BYTES})`
      );
    }

    const isKeyframe = (flags & VIDEO_FLAG_KEYFRAME) !== 0;
    if (i === 0 && !isKeyframe) {
      throw new Error('WVID: frame 0 must be a keyframe (VIDEO_FLAG_KEYFRAME not set)');
    }

    const byteLenBig = BigInt(byteLen);
    if (byteOffsetBigInt > UINT64_MAX - byteLenBig) {
      throw new Error(`WVID: record ${i} byte_offset + byte_len overflows uint64`);
    }

    if (i === 0) {
      if (byteOffsetBigInt > BigInt(MAX_VIDEO_PACKET_GAP_BYTES)) {
        throw new Error(
          `WVID: initial byte_offset ${byteOffsetBigInt} at record 0 exceeds MAX_VIDEO_PACKET_GAP_BYTES (${MAX_VIDEO_PACKET_GAP_BYTES})`
        );
      }
    } else {
      if (ptsNs < prevPtsNs) {
        throw new Error(
          `WVID: non-monotonic pts_ns at record ${i}: ${ptsNs} < ${prevPtsNs}`
        );
      }
      if (byteOffsetBigInt < prevEndOffset) {
        throw new Error(
          `WVID: overlapping or non-monotonic byte_offset at record ${i}: ${byteOffsetBigInt} < ${prevEndOffset}`
        );
      }
      const gapBytes = byteOffsetBigInt - prevEndOffset;
      if (gapBytes > BigInt(MAX_VIDEO_PACKET_GAP_BYTES)) {
        throw new Error(
          `WVID: packet gap ${gapBytes} at record ${i} exceeds MAX_VIDEO_PACKET_GAP_BYTES (${MAX_VIDEO_PACKET_GAP_BYTES})`
        );
      }
    }

    if (isKeyframe) {
      currentGopStartOffset = byteOffsetBigInt;
    }

    const gopSpanBytes = byteOffsetBigInt + byteLenBig - currentGopStartOffset;
    if (gopSpanBytes > BigInt(MAX_VIDEO_GOP_BYTES)) {
      throw new Error(
        `WVID: GOP span ${gopSpanBytes} at record ${i} exceeds MAX_VIDEO_GOP_BYTES (${MAX_VIDEO_GOP_BYTES})`
      );
    }

    if (bsLen !== undefined) {
      if (byteOffsetBigInt > bsLen || byteLenBig > bsLen - byteOffsetBigInt) {
        throw new Error(
          `WVID: record ${i} packet [${byteOffsetBigInt}, ${byteOffsetBigInt + byteLenBig}) exceeds bitstream length ${bsLen}`
        );
      }
    }

    const byteOffset = toSafeNumber(byteOffsetBigInt, `record[${i}].byte_offset`);
    if (isKeyframe) {
      keyframeIndices.push(i);
    }

    entries[i] = {
      frameIdx,
      flags,
      isKeyframe,
      ptsNs,
      byteOffset,
      byteOffsetBigInt,
      byteLen,
    };

    prevPtsNs = ptsNs;
    prevEndOffset = byteOffsetBigInt + byteLenBig;
  }

  const indexObj: VideoIndex = {
    version,
    flags: headerFlags,
    frameCount,
    keyframeCount: keyframeIndices.length,
    keyframeIndices,
    entries,
    enclosingGop(targetFrameIdx: number): EnclosingGop {
      return enclosingGop(indexObj, targetFrameIdx);
    },
    minimalGopRuns(targetIndices: readonly number[]): GopRun[] {
      return minimalGopRuns(indexObj, targetIndices);
    },
  };

  return indexObj;
}

/**
 * Encode and validate a `WVID` v1 binary video index.
 */
export function encodeVideoIndex(
  records: readonly VideoFrameInput[],
  bitstreamLen?: number | bigint
): Uint8Array {
  if (records.length > MAX_VIDEO_FRAMES) {
    throw new Error(
      `WVID: frame count ${records.length} exceeds MAX_VIDEO_FRAMES (${MAX_VIDEO_FRAMES})`
    );
  }

  const totalBytes = VIDEO_INDEX_HEADER_SIZE + records.length * VIDEO_INDEX_RECORD_SIZE;
  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer);

  out[0] = 0x57; // 'W'
  out[1] = 0x56; // 'V'
  out[2] = 0x49; // 'I'
  out[3] = 0x44; // 'D'
  view.setUint16(4, VIDEO_INDEX_VERSION, true);
  view.setUint16(6, VIDEO_INDEX_RECORD_SIZE, true);
  view.setUint32(8, records.length, true);
  view.setUint32(12, 0, true);

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const base = VIDEO_INDEX_HEADER_SIZE + i * VIDEO_INDEX_RECORD_SIZE;
    const frameIdx = rec.frameIdx ?? i;
    const flags =
      rec.flags !== undefined
        ? rec.flags
        : rec.isKeyframe
          ? VIDEO_FLAG_KEYFRAME
          : 0;
    const ptsNs = typeof rec.ptsNs === 'bigint' ? rec.ptsNs : BigInt(rec.ptsNs);
    const byteOffset =
      typeof rec.byteOffset === 'bigint' ? rec.byteOffset : BigInt(rec.byteOffset);
    if (ptsNs < -0x8000000000000000n || ptsNs > 0x7fffffffffffffffn) {
      throw new Error(`WVID: record ${i} ptsNs out of int64 range`);
    }
    if (byteOffset < 0n || byteOffset > UINT64_MAX) {
      throw new Error(`WVID: record ${i} byteOffset out of uint64 range`);
    }
    if (!Number.isInteger(rec.byteLen) || rec.byteLen < 0 || rec.byteLen > 0xffffffff) {
      throw new Error(`WVID: record ${i} invalid byteLen ${rec.byteLen}`);
    }

    view.setUint32(base, frameIdx >>> 0, true);
    view.setUint32(base + 4, flags >>> 0, true);
    view.setBigInt64(base + 8, ptsNs, true);
    view.setBigUint64(base + 16, byteOffset, true);
    view.setUint32(base + 24, rec.byteLen >>> 0, true);
    view.setUint32(base + 28, 0, true);
  }

  // Fail-closed round-trip validation on encode
  parseVideoIndex(out, bitstreamLen);
  return out;
}
