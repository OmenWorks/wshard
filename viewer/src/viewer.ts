/**
 * W-SHARD Robotics v0.2 Synchronized Browser Episode Inspector UI.
 *
 * Uses `@wshard/core` via `./inspector.ts` for hardened Shard v2 parsing,
 * Zstd WASM & LZ4 decompression, SHA-256 `verifyIdentity()` validation,
 * WVID GOP-indexed video seeking, WebCodecs/MJPEG/RGB frame rendering,
 * multi-rate Canvas 2D telemetry plots (signal, action, reward/done/truncation,
 * omen + uncert confidence bands + sign2nddiff residual ticks), and event/* spans.
 */

import {
  inspectEpisodeBuffer,
  inspectEpisodeWithOverlays,
  peekIsOverlayShard,
  extractCameraRgbaFrame,
  inspectVideoFrameGop,
  getSnapshotAtStep,
  sortBlockInventory,
  resolveCausalSample,
  formatBytes,
  formatDurationNs,
  escapeHtml,
  CONTENT_TYPE_VIDEO,
  type InspectedEpisode,
  type InspectedCameraChannel,
  type InspectedPlotTrack,
  type ExtractedRgbaFrame,
  type InspectedVideoFrameGop,
  type BlockSortKey,
  type StepChannelReadout,
  type StepSnapshot,
  type AttachedOverlayReport,
  type OverlayBufferInput,
} from './inspector.js';

export { escapeHtml };

// ── Minimal WebCodecs Structural Interfaces (browser runtime feature-detected) ──

interface BrowserVideoFrame {
  readonly codedWidth: number;
  readonly codedHeight: number;
  readonly timestamp: number;
  close(): void;
}

interface BrowserVideoDecoderConfig {
  codec: string;
  codedWidth?: number;
  codedHeight?: number;
  description?: BufferSource;
}

interface BrowserVideoDecoderStatic {
  new (init: {
    output: (frame: BrowserVideoFrame) => void;
    error: (err: Error) => void;
  }): {
    configure(config: BrowserVideoDecoderConfig): void;
    decode(chunk: unknown): void;
    flush(): Promise<void>;
    close(): void;
    readonly state: string;
  };
  isConfigSupported(
    config: BrowserVideoDecoderConfig
  ): Promise<{ supported?: boolean }>;
}

interface BrowserEncodedVideoChunkStatic {
  new (init: {
    type: 'key' | 'delta';
    timestamp: number;
    data: BufferSource;
  }): unknown;
}

// ── Color Palettes ───────────────────────────────────────────────────────────

const SERIES_COLORS = [
  '#2563eb', // blue
  '#059669', // emerald
  '#d97706', // amber
  '#7c3aed', // violet
  '#db2777', // pink
  '#0891b2', // cyan
];

const EVENT_PALETTE: Array<{ bg: string; fg: string }> = [
  { bg: '#dbeafe', fg: '#1e3a8a' },
  { bg: '#dcfce7', fg: '#14532d' },
  { bg: '#fef3c7', fg: '#78350f' },
  { bg: '#fae8ff', fg: '#701a75' },
  { bg: '#e0e7ff', fg: '#312e81' },
  { bg: '#ffedd5', fg: '#7c2d12' },
];

function hashLabelColor(label: string): { bg: string; fg: string } {
  let h = 0;
  for (let i = 0; i < label.length; i++) {
    h = (h * 31 + label.charCodeAt(i)) >>> 0;
  }
  return EVENT_PALETTE[h % EVENT_PALETTE.length];
}

const esc = escapeHtml;

function fmtNum(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  const abs = Math.abs(v);
  if (abs === 0) return '0.000';
  if (abs >= 1000 || abs < 0.001) return v.toExponential(2);
  return v.toFixed(3);
}

// ── Viewer State ─────────────────────────────────────────────────────────────

let currentEp: InspectedEpisode | null = null;
let currentBaseInput: { name: string; bytes: Uint8Array } | null = null;
let attachedOverlayInputs: OverlayBufferInput[] = [];
let fileLoadToken = 0;
let currentStep = 0;
let selectedCameraId = '';
let blockSortKey: BlockSortKey = 'index';
let blockSortAsc = true;

// Active-GOP WebCodecs ImageBitmap cache (eliminates redundant GOP re-decodes during playback)
interface CachedWebCodecsGop {
  key: string;
  startFrameIdx: number;
  width: number;
  height: number;
  bitmaps: ImageBitmap[];
}
let activeGopBitmapCache: CachedWebCodecsGop | null = null;

// Per-mount AbortController for window drag listeners (prevents listener/DOM leaks across mounts)
let mountAbortController: AbortController | null = null;

function clearActiveGopBitmapCache(): void {
  if (!activeGopBitmapCache) return;
  for (const bmp of activeGopBitmapCache.bitmaps) {
    try {
      bmp.close();
    } catch {
      // Ignore already-closed ImageBitmap
    }
  }
  activeGopBitmapCache = null;
}

// Per-plot dimension filter: -1 means "All (up to first 4 dims)", >= 0 means single dim
const plotDimSelection = new Map<string, number>();

// Playback state
let isPlaying = false;
let rafId: number | null = null;
let lastFrameWallMs = 0;
let accumNs = 0;

// Async camera render token to discard stale out-of-order decodes while scrubbing
let cameraRenderToken = 0;

// Cached plot DOM elements for O(1) playhead redraws
interface PlotDomEntry {
  track: InspectedPlotTrack;
  canvas: HTMLCanvasElement;
  readoutEl: HTMLElement;
}
let plotDomEntries: PlotDomEntry[] = [];
let eventPlayheadEls: HTMLElement[] = [];
let eventSpanDomEntries: Array<{
  trackName: string;
  spanIndex: number;
  startNs: number;
  endNs: number;
  isPoint: boolean;
  el: HTMLElement;
}> = [];

function el<T extends HTMLElement = HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

// ── Cryptographic & Metadata Panel ───────────────────────────────────────────

function renderMetadataPanel(ep: InspectedEpisode): void {
  const { summary } = ep;
  const idInfo = summary.identity;

  const bannerClass =
    idInfo.status === 'VERIFIED'
      ? 'verified'
      : idInfo.status === 'TAMPERED'
        ? 'tampered'
        : 'unsealed';

  const statusBadgeText =
    idInfo.status === 'VERIFIED'
      ? `✓ IDENTITY VERIFIED (SHA-256 · ${idInfo.leafCount} leaves)`
      : idInfo.status === 'TAMPERED'
        ? '✕ IDENTITY TAMPERED / CHECKSUM MISMATCH'
        : idInfo.status === 'UNVERIFIED'
          ? '○ IDENTITY UNVERIFIED (verification skipped)'
          : '○ UNSEALED EPISODE (no meta/identity)';

  const hashLine =
    idInfo.status === 'VERIFIED' && idInfo.hex
      ? idInfo.hex
      : idInfo.status === 'TAMPERED'
        ? `${idInfo.error ?? 'Verification error'}${idInfo.claimedHex ? ` (claimed: ${idInfo.claimedHex})` : ''}`
        : idInfo.detail;

  const tb = summary.timebase;
  const hzStr =
    tb.tickHz !== null
      ? `${tb.tickHz} Hz`
      : tb.effectiveHz !== null
        ? `~${tb.effectiveHz} Hz`
        : '—';
  const dtStr = tb.dtNs !== null ? `${tb.dtNs.toLocaleString()} ns` : '—';

  let overlayHtml = '';
  if (summary.overlay) {
    const ov = summary.overlay;
    overlayHtml = `
      <div class="meta-box">
        <h3>Derived Overlay Link (meta/overlay) <span class="badge badge-warn">UNVERIFIED PARENT (standalone)</span></h3>
        <table class="kv-table"><tbody>
          <tr><th>schema</th><td class="mono">${esc(ov.schema)}</td></tr>
          <tr><th>overlay_kind</th><td><span class="badge badge-omen">${esc(ov.overlay_kind)}</span></td></tr>
          <tr><th>parent_episode_id</th><td class="mono">${esc(ov.parent_episode_id)}</td></tr>
          <tr><th>parent_identity</th><td class="mono" style="font-size:11px">${esc(ov.parent_identity)}</td></tr>
          <tr><th>allow_override</th><td class="mono">${ov.allow_override ? 'true' : 'false'}</td></tr>
        </tbody></table>
      </div>`;
  }

  let attachedOverlaysHtml = '';
  if (summary.attachedOverlays && summary.attachedOverlays.length > 0) {
    const badgeForStatus = (ov: AttachedOverlayReport): string => {
      switch (ov.linkStatus) {
        case 'LINK_VERIFIED':
          return ov.overriddenBlocks.length > 0
            ? '<span class="badge badge-verified">✓ LINK VERIFIED</span> <span class="badge badge-warn">OVERRIDDEN</span>'
            : '<span class="badge badge-verified">✓ LINK VERIFIED</span>';
        case 'BASE_UNSEALED':
          return '<span class="badge badge-warn">○ BASE UNSEALED</span>';
        case 'BASE_TAMPERED':
          return '<span class="badge badge-tampered">✕ BASE TAMPERED</span>';
        case 'OVERLAY_TAMPERED':
          return '<span class="badge badge-tampered">✕ OVERLAY TAMPERED</span>';
        case 'PARENT_MISMATCH':
          return '<span class="badge badge-tampered">✕ PARENT MISMATCH</span>';
        case 'LENGTH_MISMATCH':
          return '<span class="badge badge-tampered">✕ LENGTH MISMATCH</span>';
        case 'CONFLICT':
          return '<span class="badge badge-tampered">✕ BLOCK CONFLICT</span>';
        case 'MISSING_OVERLAY_META':
          return '<span class="badge badge-tampered">✕ MISSING meta/overlay</span>';
      }
    };
    const rowsHtml = summary.attachedOverlays
      .map(
        (ov) => `
          <tr>
            <td class="mono">${esc(ov.fileName)}</td>
            <td><span class="badge badge-omen">${esc(ov.overlayKind)}</span></td>
            <td>${badgeForStatus(ov)}</td>
            <td class="mono" style="font-size:11px">${esc(ov.detail)}</td>
          </tr>`
      )
      .join('');
    attachedOverlaysHtml = `
      <div class="meta-box" style="grid-column: 1 / -1;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px">
          <h3 style="margin:0">Attached Derived Overlays (${summary.attachedOverlays.length})</h3>
          <button id="btn-clear-overlays" class="btn" type="button">Clear Overlays</button>
        </div>
        <table class="kv-table">
          <thead><tr><th>File</th><th>Kind</th><th>Link Status</th><th>Verification Detail</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>`;
  }

  let provenanceHtml = '';
  if (summary.provenance) {
    const pr = summary.provenance;
    const srcPairs = Object.entries(pr.source ?? {})
      .map(([k, v]) => `<span class="badge">${esc(k)}=${esc(v)}</span>`)
      .join(' ');
    provenanceHtml = `
      <div class="meta-box">
        <h3>Run Provenance (meta/provenance)</h3>
        <table class="kv-table"><tbody>
          <tr><th>run_id</th><td class="mono">${esc(pr.run_id || '—')}</td></tr>
          <tr><th>epoch / seq</th><td class="mono">epoch ${pr.epoch} · seq ${pr.first_seq}..${pr.last_seq}</td></tr>
          ${pr.prev_identity ? `<tr><th>prev_identity</th><td class="mono" style="font-size:11px">${esc(pr.prev_identity)}</td></tr>` : ''}
          ${srcPairs ? `<tr><th>source</th><td style="display:flex;gap:4px;flex-wrap:wrap">${srcPairs}</td></tr>` : ''}
        </tbody></table>
      </div>`;
  }

  const section = el('meta-section');
  section.innerHTML = `
    <div class="card-header">
      <h2>Cryptographic Seal &amp; Episode Metadata</h2>
      <span class="badge">W-SHARD v${esc(summary.wshardVersion)}</span>
    </div>
    <div class="identity-banner ${bannerClass}">
      <div class="identity-status-title">${esc(statusBadgeText)}</div>
      <div class="identity-hash">${esc(hashLine)}</div>
    </div>
    <div class="meta-grid">
      <div class="meta-box">
        <h3>Episode &amp; Timebase</h3>
        <table class="kv-table"><tbody>
          <tr><th>episode_id</th><td class="mono">${esc(summary.episodeId)}</td></tr>
          <tr><th>env_id</th><td class="mono">${esc(summary.envId || '—')}</td></tr>
          <tr><th>version</th><td class="mono">${esc(summary.wshardVersion)} (${esc(summary.endianness)}-endian, edges=${esc(summary.residualEdges)})</td></tr>
          <tr><th>length_T</th><td class="mono">${summary.lengthT} timesteps (${formatDurationNs(ep.timeline.durationNs)})</td></tr>
          <tr><th>timebase</th><td class="mono">${esc(tb.type)} · ${esc(hzStr)} · dt=${esc(dtStr)}${ep.timeline.isMultiRate ? ' · <span class="badge badge-vid">multi-rate</span>' : ''}</td></tr>
          ${tb.epochNsStr ? `<tr><th>epoch_ns_str</th><td class="mono">${esc(tb.epochNsStr)}</td></tr>` : ''}
          ${summary.actionSpace ? `<tr><th>action_space</th><td class="mono">${esc(summary.actionSpace)}</td></tr>` : ''}
        </tbody></table>
      </div>
      <div class="meta-box">
        <h3>Shard v2 Container</h3>
        <table class="kv-table"><tbody>
          <tr><th>file size</th><td class="mono">${formatBytes(summary.fileSize)} (${summary.fileSize.toLocaleString()} B)</td></tr>
          <tr><th>blocks</th><td class="mono">${summary.totalBlocks} total (${summary.compressedBlocks} compressed)</td></tr>
          <tr><th>payload ratio</th><td class="mono">${formatBytes(summary.totalOrigBytes)} raw → ${formatBytes(summary.totalDiskBytes)} disk (${summary.overallCompressionRatio.toFixed(2)}×)</td></tr>
          <tr><th>default codec</th><td class="mono">${esc(summary.header.compressionDefault)} · align=${summary.header.alignment}B</td></tr>
          <tr><th>header flags</th><td class="mono">0x${summary.header.flags.toString(16).padStart(4, '0')} (${summary.header.hasChecksums ? 'CRC32C' : 'no-crc'}${summary.header.hasContentTypes ? ', ContentTypes' : ''})</td></tr>
        </tbody></table>
      </div>
      ${overlayHtml}
      ${provenanceHtml}
      ${attachedOverlaysHtml}
    </div>
  `;
  const clearBtn = document.getElementById('btn-clear-overlays');
  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      void clearAttachedOverlays();
    });
  }
  section.classList.remove('hidden');
}

// ── Block Inventory Table ────────────────────────────────────────────────────

function renderBlockInventory(ep: InspectedEpisode): void {
  const rows = sortBlockInventory(ep.blocks, blockSortKey, blockSortAsc);
  const cols: Array<{ key: BlockSortKey; label: string }> = [
    { key: 'index', label: '#' },
    { key: 'name', label: 'Block Name' },
    { key: 'namespace', label: 'Namespace' },
    { key: 'codec', label: 'Codec' },
    { key: 'contentTypeLabel', label: 'ContentType' },
    { key: 'dtype', label: 'DType' },
    { key: 'shape', label: 'Shape / Stream' },
    { key: 'diskSize', label: 'Compressed' },
    { key: 'origSize', label: 'Raw Size' },
    { key: 'compressionRatio', label: 'Ratio' },
  ];

  const arrow = (k: BlockSortKey) => (k === blockSortKey ? (blockSortAsc ? ' ▲' : ' ▼') : '');
  const thead =
    cols
      .map(
        (c) =>
          `<th data-sort="${c.key}" class="sortable">${esc(c.label)}${arrow(c.key)}</th>`
      )
      .join('') + '<th>CRC32C</th>';

  const tbody = rows
    .map((r) => {
      const codecBadge =
        r.codec === 'zstd'
          ? '<span class="badge badge-zstd">zstd</span>'
          : r.codec === 'lz4'
            ? '<span class="badge badge-lz4">lz4</span>'
            : '<span class="badge">none</span>';

      const ctBadge =
        r.contentTypeCode === CONTENT_TYPE_VIDEO
          ? `<span class="badge badge-vid">${esc(r.contentTypeLabel)}</span>`
          : `<span class="mono">${esc(r.contentTypeLabel)}</span>`;

      const ratioText =
        r.vsRawVideoRatio !== undefined
          ? `${r.compressionRatio.toFixed(2)}× <span class="badge badge-vid" title="Encoded bitstream vs raw RGB HWC">${r.vsRawVideoRatio.toFixed(1)}× vs RGB</span>`
          : `${r.compressionRatio.toFixed(2)}×`;

      return `<tr>
        <td class="mono ns-cell">${r.index}</td>
        <td class="mono name-cell">${esc(r.name)}</td>
        <td class="mono ns-cell">${esc(r.namespace)}</td>
        <td>${codecBadge}</td>
        <td>${ctBadge}</td>
        <td class="mono">${esc(r.dtype)}</td>
        <td class="mono">${esc(r.shape)}</td>
        <td class="mono">${formatBytes(r.diskSize)}</td>
        <td class="mono">${formatBytes(r.origSize)}</td>
        <td class="mono">${ratioText}</td>
        <td class="mono ns-cell">${esc(r.checksumHex)}</td>
      </tr>`;
    })
    .join('');

  const section = el('block-section');
  section.innerHTML = `
    <div class="card-header">
      <h2>Block Inventory <span class="count">(${rows.length} blocks)</span></h2>
      <span class="mono" style="color: var(--muted)">Click any column header to sort</span>
    </div>
    <div class="table-wrap">
      <table class="block-table">
        <thead><tr>${thead}</tr></thead>
        <tbody>${tbody}</tbody>
      </table>
    </div>
  `;

  section.querySelectorAll<HTMLElement>('th[data-sort]').forEach((th) => {
    th.addEventListener('click', () => {
      const k = th.dataset.sort as BlockSortKey;
      if (blockSortKey === k) {
        blockSortAsc = !blockSortAsc;
      } else {
        blockSortKey = k;
        blockSortAsc = true;
      }
      if (currentEp) renderBlockInventory(currentEp);
    });
  });

  section.classList.remove('hidden');
}

// ── Event / Subtask Swimlanes ────────────────────────────────────────────────

function stepFromFraction(ep: InspectedEpisode, frac: number): number {
  const clampedFrac = Math.max(0, Math.min(1, frac));
  if (ep.timeline.durationNs <= 0 || ep.timeline.totalSteps <= 1) {
    return Math.round(clampedFrac * Math.max(0, ep.timeline.totalSteps - 1));
  }
  const targetNs = clampedFrac * ep.timeline.durationNs;
  const resolved = resolveCausalSample(
    ep.timeline.stepRelNs,
    ep.timeline.totalSteps,
    targetNs,
    0,
    ep.timeline.totalSteps
  );
  return resolved.index ?? 0;
}

function attachScrubDrag(targetEl: HTMLElement, getFrac: (ev: MouseEvent) => number): void {
  let dragging = false;
  const signal = mountAbortController?.signal;
  const update = (ev: MouseEvent) => {
    if (!currentEp) return;
    pausePlayback();
    setPlayheadStep(stepFromFraction(currentEp, getFrac(ev)));
  };
  targetEl.addEventListener(
    'mousedown',
    (ev) => {
      dragging = true;
      update(ev);
    },
    signal ? { signal } : undefined
  );
  window.addEventListener(
    'mousemove',
    (ev) => {
      if (dragging) update(ev);
    },
    signal ? { signal } : undefined
  );
  window.addEventListener(
    'mouseup',
    () => {
      dragging = false;
    },
    signal ? { signal } : undefined
  );
}

function setupEventTracks(ep: InspectedEpisode): void {
  const section = el('events-section');
  const container = el('events-container');
  container.innerHTML = '';
  eventPlayheadEls = [];
  eventSpanDomEntries = [];

  if (ep.eventTracks.length === 0) {
    section.classList.add('hidden');
    return;
  }

  el('events-count').textContent = `(${ep.eventTracks.length})`;

  for (const track of ep.eventTracks) {
    const row = document.createElement('div');
    row.className = 'event-row';

    const labelEl = document.createElement('div');
    labelEl.className = 'event-track-label';
    labelEl.textContent = track.blockName;
    labelEl.title = track.blockName;

    const bar = document.createElement('div');
    bar.className = 'event-bar';

    for (const seg of track.spans) {
      const spanEl = document.createElement('div');
      spanEl.className = 'event-span';
      const col = hashLabelColor(seg.label);
      spanEl.style.background = col.bg;
      spanEl.style.color = col.fg;
      const leftPct = seg.startFrac * 100;
      const widthPct = Math.max(0.8, (seg.endFrac - seg.startFrac) * 100);
      spanEl.style.left = `${leftPct.toFixed(3)}%`;
      spanEl.style.width = `${widthPct.toFixed(3)}%`;
      spanEl.textContent = seg.label;
      const metaJson = Object.keys(seg.meta).length > 0 ? ` · meta=${JSON.stringify(seg.meta)}` : '';
      spanEl.title = `${seg.label} [${formatDurationNs(seg.startNs)} → ${formatDurationNs(seg.endNs)}]${metaJson}`;
      bar.appendChild(spanEl);

      eventSpanDomEntries.push({
        trackName: track.name,
        spanIndex: seg.index,
        startNs: seg.startNs,
        endNs: seg.endNs,
        isPoint: seg.isPoint,
        el: spanEl,
      });
    }

    const playhead = document.createElement('div');
    playhead.className = 'event-playhead';
    bar.appendChild(playhead);
    eventPlayheadEls.push(playhead);

    attachScrubDrag(bar, (ev) => {
      const rect = bar.getBoundingClientRect();
      return rect.width > 0 ? (ev.clientX - rect.left) / rect.width : 0;
    });

    row.appendChild(labelEl);
    row.appendChild(bar);
    container.appendChild(row);
  }

  section.classList.remove('hidden');
}

// ── Camera & Video Rendering (Raw RGB, Depth, MJPEG, WebCodecs H.264/AV1 + Fallback) ──

function setupCameraSection(ep: InspectedEpisode): void {
  const section = el('camera-section');
  const select = el<HTMLSelectElement>('camera-select');
  select.innerHTML = '';

  if (ep.cameras.length === 0) {
    selectedCameraId = '';
    section.classList.add('hidden');
    return;
  }

  el('camera-count').textContent = `(${ep.cameras.length})`;
  for (const cam of ep.cameras) {
    const opt = document.createElement('option');
    opt.value = cam.id;
    const kindTag =
      cam.kind === 'video'
        ? `${cam.videoSummary?.codec.toUpperCase() ?? 'VIDEO'} ${cam.width}×${cam.height}`
        : `${cam.kind.toUpperCase()} ${cam.width}×${cam.height}`;
    opt.textContent = `${cam.signalBlock} (${kindTag})`;
    select.appendChild(opt);
  }

  const prevSelected = selectedCameraId;
  selectedCameraId = ep.cameras.some((c) => c.id === prevSelected)
    ? prevSelected
    : ep.cameras[0].id;
  select.value = selectedCameraId;
  select.onchange = () => {
    selectedCameraId = select.value;
    clearActiveGopBitmapCache();
    if (currentEp) void renderCameraAtStep(currentEp, currentStep);
  };

  section.classList.remove('hidden');
}

async function tryDecodeVideoFrameWithWebCodecs(
  gopInfo: InspectedVideoFrameGop,
  canvas: HTMLCanvasElement,
  renderToken: number,
  loadToken: number
): Promise<{ decoded: boolean; reason?: string }> {
  const isStale = () => renderToken !== cameraRenderToken || loadToken !== fileLoadToken;
  const targetOffset =
    gopInfo.sourceFrameIdx !== null ? gopInfo.sourceFrameIdx - gopInfo.gop.keyframeIdx : -1;
  const cacheKey = `${loadToken}:${gopInfo.channelId}:${gopInfo.gop.keyframeIdx}`;

  // Reuse already-decoded ImageBitmap from the active GOP cache (0 decoder calls during playback)
  if (
    activeGopBitmapCache &&
    activeGopBitmapCache.key === cacheKey &&
    targetOffset >= 0 &&
    targetOffset < activeGopBitmapCache.bitmaps.length
  ) {
    if (isStale()) return { decoded: false, reason: 'stale render' };
    canvas.width = activeGopBitmapCache.width;
    canvas.height = activeGopBitmapCache.height;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(
        activeGopBitmapCache.bitmaps[targetOffset],
        0,
        0,
        canvas.width,
        canvas.height
      );
    }
    return { decoded: true };
  }

  const g = globalThis as unknown as {
    VideoDecoder?: BrowserVideoDecoderStatic;
    EncodedVideoChunk?: BrowserEncodedVideoChunkStatic;
    createImageBitmap?: (src: unknown) => Promise<ImageBitmap>;
  };
  if (!g.VideoDecoder || !g.EncodedVideoChunk) {
    return { decoded: false, reason: 'WebCodecs VideoDecoder API not available in this browser context' };
  }

  const VideoDecoderCtor = g.VideoDecoder;
  const EncodedVideoChunkCtor = g.EncodedVideoChunk;

  let chosenConfig: BrowserVideoDecoderConfig | null = null;
  for (const cand of gopInfo.webCodecsConfigs) {
    if (isStale()) return { decoded: false, reason: 'stale render' };
    try {
      const cfg: BrowserVideoDecoderConfig = {
        codec: cand.codec,
        codedWidth: cand.codedWidth,
        codedHeight: cand.codedHeight,
      };
      if (cand.description) {
        const descCopy = new Uint8Array(cand.description.byteLength);
        descCopy.set(cand.description);
        cfg.description = descCopy;
      }
      const sup = await VideoDecoderCtor.isConfigSupported(cfg);
      if (isStale()) return { decoded: false, reason: 'stale render' };
      if (sup.supported) {
        chosenConfig = cfg;
        break;
      }
    } catch {
      // Try next candidate
    }
  }

  if (!chosenConfig) {
    return { decoded: false, reason: `No supported WebCodecs config for ${gopInfo.codec}` };
  }

  const decodedFrames: BrowserVideoFrame[] = [];
  let decodeErr: Error | null = null;

  const decoder = new VideoDecoderCtor({
    output: (frame) => {
      decodedFrames.push(frame);
    },
    error: (err) => {
      decodeErr = err;
    },
  });

  try {
    decoder.configure(chosenConfig);
    for (const pkt of gopInfo.packets) {
      const chunkBytes = new Uint8Array(pkt.data.byteLength);
      chunkBytes.set(pkt.data);
      const chunk = new EncodedVideoChunkCtor({
        type: pkt.entry.isKeyframe ? 'key' : 'delta',
        timestamp: Number(pkt.entry.ptsNs / 1000n),
        data: chunkBytes,
      });
      decoder.decode(chunk);
    }
    await decoder.flush();
    if (isStale()) return { decoded: false, reason: 'stale render' };

    if (decodeErr || decodedFrames.length === 0) {
      return {
        decoded: false,
        reason: decodeErr ? (decodeErr as Error).message : 'Decoder produced 0 frames',
      };
    }

    const drawIdx =
      targetOffset >= 0 && targetOffset < decodedFrames.length
        ? targetOffset
        : decodedFrames.length - 1;
    const targetFrame = decodedFrames[drawIdx];
    const drawW = gopInfo.width || targetFrame.codedWidth || 320;
    const drawH = gopInfo.height || targetFrame.codedHeight || 240;
    canvas.width = drawW;
    canvas.height = drawH;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(targetFrame as unknown as CanvasImageSource, 0, 0, canvas.width, canvas.height);
    }

    // Cache full decoded GOP bitmaps when browser supports createImageBitmap
    if (typeof g.createImageBitmap === 'function' && decodedFrames.length <= 64) {
      const settled = await Promise.allSettled(decodedFrames.map((f) => g.createImageBitmap!(f)));
      const created: ImageBitmap[] = [];
      let allOk = true;
      for (const s of settled) {
        if (s.status === 'fulfilled') {
          created.push(s.value);
        } else {
          allOk = false;
        }
      }
      if (!allOk || isStale()) {
        for (const bmp of created) {
          try {
            bmp.close();
          } catch {
            // Ignore close error
          }
        }
      } else {
        clearActiveGopBitmapCache();
        activeGopBitmapCache = {
          key: cacheKey,
          startFrameIdx: gopInfo.gop.keyframeIdx,
          width: drawW,
          height: drawH,
          bitmaps: created,
        };
      }
    }
    return { decoded: true };
  } catch (err) {
    return { decoded: false, reason: err instanceof Error ? err.message : String(err) };
  } finally {
    for (const f of decodedFrames) {
      try {
        f.close();
      } catch {
        // Ignore already-closed frame
      }
    }
    try {
      if (decoder.state !== 'closed') decoder.close();
    } catch {
      // Ignore close error
    }
  }
}

function drawVideoPacketHudFallback(
  canvas: HTMLCanvasElement,
  gopInfo: InspectedVideoFrameGop,
  fallbackReason: string
): void {
  canvas.width = 420;
  canvas.height = 250;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Subtle grid lines
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  for (let x = 0; x < canvas.width; x += 28) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvas.height);
    ctx.stroke();
  }
  for (let y = 0; y < canvas.height; y += 28) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
  }

  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 13px ui-monospace, monospace';
  ctx.fillText(
    `WVID GOP PACKET INSPECTOR · ${gopInfo.codec.toUpperCase()} ${gopInfo.width}×${gopInfo.height}`,
    16,
    30
  );

  ctx.fillStyle = gopInfo.isKeyframe ? '#4ade80' : '#fbbf24';
  ctx.font = 'bold 12px ui-monospace, monospace';
  ctx.fillText(
    `Frame #${gopInfo.sourceFrameIdx} / ${gopInfo.frameCount - 1} [${gopInfo.isKeyframe ? 'IDR KEYFRAME' : 'DELTA P-FRAME'}]`,
    16,
    56
  );

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '11.5px ui-monospace, monospace';
  ctx.fillText(
    `Enclosing GOP : kf=#${gopInfo.gop.keyframeIdx} → #${gopInfo.gop.frameIdx} (${gopInfo.gop.packetCount} pkts)`,
    16,
    84
  );
  ctx.fillText(
    `GOP Byte Span : offset=${gopInfo.gop.byteOffset} B, len=${gopInfo.gop.byteLen} B`,
    16,
    106
  );
  ctx.fillText(
    `Target Packet : ${gopInfo.targetPacket.byteLength} B · PTS=${gopInfo.ptsNs.toString()} ns`,
    16,
    128
  );
  ctx.fillStyle = '#94a3b8';
  ctx.fillText(`Bytes [0..15] : ${gopInfo.packetHeaderHex || '(empty)'}`, 16, 152);

  // Visual GOP packet bar
  const barX = 16;
  const barY = 172;
  const barW = canvas.width - 32;
  const n = gopInfo.packets.length;
  const gap = 3;
  const cellW = Math.max(6, (barW - gap * (n - 1)) / Math.max(1, n));
  for (let i = 0; i < n; i++) {
    const p = gopInfo.packets[i];
    const isTarget = i === n - 1;
    ctx.fillStyle = p.entry.isKeyframe ? '#22c55e' : isTarget ? '#38bdf8' : '#475569';
    ctx.fillRect(barX + i * (cellW + gap), barY, cellW, 24);
  }

  ctx.fillStyle = '#64748b';
  ctx.font = '10.5px sans-serif';
  ctx.fillText(`Fallback HUD (${fallbackReason.slice(0, 62)})`, 16, 224);
}

async function renderCameraAtStep(ep: InspectedEpisode, stepIdx: number): Promise<void> {
  if (ep.cameras.length === 0 || !selectedCameraId) return;
  const cam = ep.cameras.find((c) => c.id === selectedCameraId) ?? ep.cameras[0];
  const token = ++cameraRenderToken;
  const canvas = el<HTMLCanvasElement>('camera-canvas');
  const telemetry = el('camera-telemetry');

  if (cam.kind === 'raw_rgb' || cam.kind === 'depth') {
    const frame = await extractCameraRgbaFrame(ep, cam.id, stepIdx);
    if (token !== cameraRenderToken) return;

    canvas.width = frame.width;
    canvas.height = frame.height;
    // Scale small tensors cleanly in viewport while preserving exact pixel buffer
    const scale = Math.max(1, Math.min(6, Math.floor(288 / Math.max(frame.width, frame.height))));
    canvas.style.width = `${frame.width * scale}px`;
    canvas.style.height = `${frame.height * scale}px`;

    const ctx = canvas.getContext('2d');
    if (ctx) {
      const clamped = new Uint8ClampedArray(frame.rgba.length);
      clamped.set(frame.rgba);
      const imgData = new ImageData(clamped, frame.width, frame.height);
      ctx.putImageData(imgData, 0, 0);
    }

    // Center pixel readout
    const cx = Math.floor(frame.width / 2);
    const cy = Math.floor(frame.height / 2);
    const pOff = (cy * frame.width + cx) * 4;
    const centerRgb = `rgb(${frame.rgba[pOff]}, ${frame.rgba[pOff + 1]}, ${frame.rgba[pOff + 2]})`;

    telemetry.innerHTML = `
      <h3>Tensor Camera Telemetry</h3>
      <table class="kv-table"><tbody>
        <tr><th>channel</th><td class="mono">${esc(cam.signalBlock)}</td></tr>
        <tr><th>modality</th><td><span class="badge">${esc(cam.kind)}</span> · <span class="mono">${esc(cam.dtype)}</span></td></tr>
        <tr><th>resolution</th><td class="mono">${esc(String(frame.width))} × ${esc(String(frame.height))} (${esc(String(cam.channels))} ch)</td></tr>
        <tr><th>frame index</th><td class="mono">${esc(frame.sourceFrameIdx === null ? '—' : String(frame.sourceFrameIdx))} / ${esc(String(Math.max(0, frame.frameCount - 1)))}${frame.valid ? '' : ' <span class="badge badge-trunc">pre-start</span>'}</td></tr>
        <tr><th>timestamp</th><td class="mono">${esc(formatDurationNs(frame.relNs))}</td></tr>
        <tr><th>center px</th><td class="mono">${esc(centerRgb)}</td></tr>
      </tbody></table>
    `;
    return;
  }

  // v0.2 ContentTypeVideo (`mjpeg`, `h264`, `av1`)
  const loadToken = fileLoadToken;
  const isMjpeg = (cam.videoSummary?.codec ?? '').toLowerCase() === 'mjpeg';
  const gopInfo = await inspectVideoFrameGop(ep, cam.id, stepIdx, { fullGop: !isMjpeg });
  if (token !== cameraRenderToken || loadToken !== fileLoadToken) return;

  canvas.style.width = '';
  canvas.style.height = '';

  const codecLower = gopInfo.codec.toLowerCase();
  let decodeModeLabel = '';

  if (!gopInfo.valid || gopInfo.sourceFrameIdx === null) {
    drawVideoPacketHudFallback(canvas, gopInfo, 'Pre-start (no causal frame yet)');
    decodeModeLabel = 'Pre-start (no causal frame)';
  } else if (codecLower === 'mjpeg' || codecLower === 'video/mjpeg') {
    try {
      const jpegCopy = new Uint8Array(gopInfo.targetPacket.byteLength);
      jpegCopy.set(gopInfo.targetPacket);
      const blob = new Blob([jpegCopy], { type: 'image/jpeg' });
      const bmp = await createImageBitmap(blob);
      if (token !== cameraRenderToken) {
        bmp.close();
        return;
      }
      canvas.width = gopInfo.width || bmp.width;
      canvas.height = gopInfo.height || bmp.height;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
      }
      bmp.close();
      decodeModeLabel = 'Browser ImageBitmap (MJPEG)';
    } catch (err) {
      drawVideoPacketHudFallback(
        canvas,
        gopInfo,
        err instanceof Error ? err.message : 'MJPEG decode fallback'
      );
      decodeModeLabel = 'WVID Packet Inspector Fallback';
    }
  } else {
    const wcRes = await tryDecodeVideoFrameWithWebCodecs(gopInfo, canvas, token, loadToken);
    if (token !== cameraRenderToken || loadToken !== fileLoadToken) return;
    if (wcRes.decoded) {
      decodeModeLabel = 'WebCodecs VideoDecoder (GOP Seek)';
    } else {
      drawVideoPacketHudFallback(canvas, gopInfo, wcRes.reason ?? 'WebCodecs unavailable');
      decodeModeLabel = 'WVID Packet Inspector Fallback';
    }
  }

  const vs = cam.videoSummary!;
  const curFrameLabel =
    gopInfo.sourceFrameIdx === null ? '— (pre-start)' : `#${gopInfo.sourceFrameIdx}`;
  telemetry.innerHTML = `
    <h3>v0.2 Video &amp; WVID GOP Telemetry</h3>
    <table class="kv-table"><tbody>
      <tr><th>channel</th><td class="mono">${esc(cam.signalBlock)} + ${esc(cam.indexBlock)}</td></tr>
      <tr><th>stream</th><td><span class="badge badge-vid">${esc(vs.codec.toUpperCase())}</span> · <span class="mono">${esc(String(vs.width))}×${esc(String(vs.height))} @ ${esc(String(vs.fps))} fps · ${esc(vs.pixFmt)}</span></td></tr>
      <tr><th>GOP &amp; index</th><td class="mono">gop_size=${esc(String(vs.gopSize))} · ${esc(String(vs.frameCount))} frames (${esc(String(vs.keyframeCount))} keyframes)</td></tr>
      <tr><th>vs raw RGB</th><td class="mono">${esc(formatBytes(vs.bitstreamBytes))} stream vs ${esc(formatBytes(vs.rawRgbEquivalentBytes))} RGB (${esc(vs.vsRgbCompressionRatio.toFixed(1))}×)</td></tr>
      <tr><th>current frame</th><td class="mono">${esc(curFrameLabel)} · PTS=${esc(gopInfo.ptsNs.toString())} ns ${!gopInfo.valid ? '<span class="badge badge-trunc">PRE-START</span>' : gopInfo.isKeyframe ? '<span class="badge badge-kf">KEYFRAME</span>' : '<span class="badge">DELTA</span>'}</td></tr>
      <tr><th>enclosing GOP</th><td class="mono">kf #${esc(String(gopInfo.gop.keyframeIdx))}..#${esc(String(gopInfo.gop.frameIdx))} (${esc(String(gopInfo.gop.packetCount))} pkts, +${esc(String(gopInfo.gop.byteOffset))}B, ${esc(formatBytes(gopInfo.gop.byteLen))})</td></tr>
      <tr><th>renderer</th><td class="mono">${esc(decodeModeLabel)}</td></tr>
    </tbody></table>
  `;
}

// ── Multi-Channel Synced Canvas 2D Time-Series Plots ─────────────────────────

function getPlotVisibleDims(track: InspectedPlotTrack): number[] {
  const sel = plotDimSelection.get(track.id) ?? -1;
  if (sel >= 0 && sel < track.dims) {
    return [sel];
  }
  const count = Math.min(4, track.dims);
  const out: number[] = [];
  for (let d = 0; d < count; d++) out.push(d);
  return out;
}

function setupPlotCards(ep: InspectedEpisode): void {
  const section = el('plots-section');
  const container = el('plots-container');
  container.innerHTML = '';
  plotDomEntries = [];
  plotDimSelection.clear();

  if (ep.plots.length === 0) {
    section.classList.add('hidden');
    return;
  }

  el('plots-count').textContent = `(${ep.plots.length} tracks)`;

  for (const track of ep.plots) {
    const card = document.createElement('div');
    card.className = 'plot-card';

    const header = document.createElement('div');
    header.className = 'plot-header';

    const titleGroup = document.createElement('div');
    titleGroup.className = 'plot-title-group';

    const laneBadge =
      track.lane === 'action'
        ? '<span class="badge badge-lz4">action</span>'
        : track.lane === 'omen'
          ? '<span class="badge badge-omen">omen</span>'
          : track.lane === 'control'
            ? '<span class="badge badge-kf">control</span>'
            : '<span class="badge badge-zstd">signal</span>';

    const shapeLabel =
      track.dims > 1 ? `${track.dtype}[${track.steps}, ${track.dims}]` : `${track.dtype}[${track.steps}]`;

    let overlaysTags = '';
    for (const om of track.omenOverlays) {
      overlaysTags += ` <span class="badge badge-omen" title="${esc(om.blockName)}">omen:${esc(om.modelId)}</span>`;
    }
    for (const un of track.uncertOverlays) {
      overlaysTags += ` <span class="badge" title="${esc(un.blockName)}">±${esc(un.uncertType)}</span>`;
    }
    if (track.residualOverlay) {
      overlaysTags += ` <span class="badge" title="${esc(track.residualOverlay.blockName)}">sign2nddiff</span>`;
    }
    if (track.cumulativeReward !== undefined) {
      overlaysTags += ` <span class="badge">∑r=${track.cumulativeReward.toFixed(2)}</span>`;
    }

    titleGroup.innerHTML = `${laneBadge} <strong class="mono">${esc(track.blockName)}</strong> <span class="mono ns-cell">${esc(shapeLabel)}</span>${overlaysTags}`;

    if (track.dims > 1) {
      const dimSel = document.createElement('select');
      dimSel.className = 'select-sm';
      const allOpt = document.createElement('option');
      allOpt.value = '-1';
      allOpt.textContent = track.dims <= 4 ? `All dims (0..${track.dims - 1})` : `Top 4 dims (0..3)`;
      dimSel.appendChild(allOpt);
      for (let d = 0; d < track.dims; d++) {
        const opt = document.createElement('option');
        opt.value = String(d);
        opt.textContent = `dim ${d}`;
        dimSel.appendChild(opt);
      }
      dimSel.onchange = () => {
        plotDimSelection.set(track.id, Number(dimSel.value));
        if (currentEp) drawAllPlotsAtStep(currentEp, currentStep);
      };
      titleGroup.appendChild(dimSel);
    }

    const readoutEl = document.createElement('div');
    readoutEl.className = 'plot-readout';

    header.appendChild(titleGroup);
    header.appendChild(readoutEl);

    const canvas = document.createElement('canvas');
    canvas.className = 'plot-canvas';

    attachScrubDrag(canvas, (ev) => {
      const rect = canvas.getBoundingClientRect();
      const padLeft = 48;
      const padRight = 10;
      const plotW = Math.max(1, rect.width - padLeft - padRight);
      return (ev.clientX - rect.left - padLeft) / plotW;
    });

    card.appendChild(header);
    card.appendChild(canvas);
    container.appendChild(card);

    plotDomEntries.push({ track, canvas, readoutEl });
  }

  section.classList.remove('hidden');
}

function drawSinglePlot(
  ep: InspectedEpisode,
  entry: PlotDomEntry,
  stepIdx: number,
  readout?: StepChannelReadout
): void {
  const { track, canvas, readoutEl } = entry;
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 720;
  const cssH = canvas.clientHeight || 118;
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const hasResStrip = track.residualOverlay !== null;
  const padLeft = 48;
  const padRight = 10;
  const padTop = 8;
  const padBottom = hasResStrip ? 20 : 10;
  const plotW = Math.max(10, cssW - padLeft - padRight);
  const plotH = Math.max(10, cssH - padTop - padBottom);

  const visibleDims = getPlotVisibleDims(track);

  // Compute y-bounds across visible dimensions (including omen ± uncert)
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const d of visibleDims) {
    for (let t = 0; t < track.steps; t++) {
      const v = track.values[t * track.dims + d];
      if (Number.isFinite(v)) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    for (const om of track.omenOverlays) {
      if (d >= om.dims) continue;
      const un = track.uncertOverlays.find((u) => u.modelId === om.modelId);
      for (let t = 0; t < om.steps; t++) {
        const ov = om.values[t * om.dims + d];
        if (!Number.isFinite(ov)) continue;
        let band = 0;
        if (un && t < un.steps) {
          const ud = un.dims === om.dims ? d : 0;
          const rawU = un.values[t * un.dims + ud];
          if (Number.isFinite(rawU) && rawU > 0) {
            band = un.uncertType === 'variance' ? Math.sqrt(rawU) : rawU;
          }
        }
        if (ov - band < yMin) yMin = ov - band;
        if (ov + band > yMax) yMax = ov + band;
      }
    }
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = -1;
    yMax = 1;
  }
  if (Math.abs(yMax - yMin) < 1e-9) {
    yMin -= 0.5;
    yMax += 0.5;
  } else {
    const pad = (yMax - yMin) * 0.06;
    yMin -= pad;
    yMax += pad;
  }

  const xForSample = (sampleIdx: number, count: number, sampleRelNs: Float64Array | null): number => {
    if (sampleRelNs && sampleRelNs.length === count && ep.timeline.durationNs > 0) {
      return padLeft + (sampleRelNs[sampleIdx] / ep.timeline.durationNs) * plotW;
    }
    return padLeft + (count > 1 ? (sampleIdx / (count - 1)) * plotW : 0);
  };
  const yForVal = (v: number): number => {
    const norm = (v - yMin) / (yMax - yMin);
    return padTop + (1 - norm) * plotH;
  };

  // Horizontal grid + Y-axis labels
  ctx.strokeStyle = '#f1f5f9';
  ctx.lineWidth = 1;
  for (const frac of [0, 0.5, 1]) {
    const y = padTop + frac * plotH;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(padLeft + plotW, y);
    ctx.stroke();
  }
  if (yMin < 0 && yMax > 0) {
    const y0 = yForVal(0);
    ctx.strokeStyle = '#e2e8f0';
    ctx.beginPath();
    ctx.moveTo(padLeft, y0);
    ctx.lineTo(padLeft + plotW, y0);
    ctx.stroke();
  }

  ctx.fillStyle = '#64748b';
  ctx.font = '10px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(fmtNum(yMax), padLeft - 5, padTop + 8);
  ctx.fillText(fmtNum(yMin), padLeft - 5, padTop + plotH);

  // 1. Shaded `uncert/*` confidence bands (`omen ± std`)
  for (const om of track.omenOverlays) {
    const un = track.uncertOverlays.find((u) => u.modelId === om.modelId);
    if (!un || om.steps === 0) continue;
    for (let di = 0; di < visibleDims.length; di++) {
      const d = visibleDims[di];
      if (d >= om.dims) continue;
      const color = SERIES_COLORS[di % SERIES_COLORS.length];
      ctx.fillStyle = `${color}24`;
      ctx.beginPath();
      for (let t = 0; t < om.steps; t++) {
        const x = xForSample(t, om.steps, om.sampleRelNs);
        const ov = om.values[t * om.dims + d];
        const uIdx = Math.min(un.steps - 1, t);
        const ud = un.dims === om.dims ? d : 0;
        const rawU = un.values[uIdx * un.dims + ud];
        const std = un.uncertType === 'variance' ? Math.sqrt(Math.max(0, rawU)) : Math.abs(rawU);
        const y = yForVal(ov + std);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let t = om.steps - 1; t >= 0; t--) {
        const x = xForSample(t, om.steps, om.sampleRelNs);
        const ov = om.values[t * om.dims + d];
        const uIdx = Math.min(un.steps - 1, t);
        const ud = un.dims === om.dims ? d : 0;
        const rawU = un.values[uIdx * un.dims + ud];
        const std = un.uncertType === 'variance' ? Math.sqrt(Math.max(0, rawU)) : Math.abs(rawU);
        ctx.lineTo(x, yForVal(ov - std));
      }
      ctx.closePath();
      ctx.fill();
    }
  }

  // 2. Ground-truth continuous curves (`signal/*`, `action/*`, `reward`)
  if (track.lane !== 'omen' && track.steps > 0) {
    for (let di = 0; di < visibleDims.length; di++) {
      const d = visibleDims[di];
      ctx.strokeStyle = SERIES_COLORS[di % SERIES_COLORS.length];
      ctx.lineWidth = 1.6;
      ctx.setLineDash([]);
      ctx.beginPath();
      let penDown = false;
      for (let t = 0; t < track.steps; t++) {
        const v = track.values[t * track.dims + d];
        if (!Number.isFinite(v)) {
          penDown = false;
          continue;
        }
        const x = xForSample(t, track.steps, track.sampleRelNs);
        const y = yForVal(v);
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }
  }

  // 3. Overlaid `omen/*` world-model prediction curves (dashed)
  for (const om of track.omenOverlays) {
    if (om.steps === 0) continue;
    for (let di = 0; di < visibleDims.length; di++) {
      const d = visibleDims[di];
      if (d >= om.dims) continue;
      ctx.strokeStyle =
        track.lane === 'omen' ? SERIES_COLORS[di % SERIES_COLORS.length] : '#7c3aed';
      ctx.lineWidth = 1.4;
      ctx.setLineDash(track.lane === 'omen' ? [] : [5, 3]);
      ctx.beginPath();
      let penDown = false;
      for (let t = 0; t < om.steps; t++) {
        const v = om.values[t * om.dims + d];
        if (!Number.isFinite(v)) {
          penDown = false;
          continue;
        }
        const x = xForSample(t, om.steps, om.sampleRelNs);
        const y = yForVal(v);
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // 4. `done` and `truncation` markers on Control track
  if (track.doneIndices && track.doneIndices.length > 0) {
    ctx.strokeStyle = '#dc2626';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 2]);
    for (const dIdx of track.doneIndices) {
      const x = xForSample(dIdx, track.steps, track.sampleRelNs);
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  if (track.truncationIndices && track.truncationIndices.length > 0) {
    ctx.strokeStyle = '#d97706';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([2, 2]);
    for (const tIdx of track.truncationIndices) {
      const x = xForSample(tIdx, track.steps, track.sampleRelNs);
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // 5. `residual/<id>/sign2nddiff` curvature ticks along bottom strip
  if (track.residualOverlay) {
    const res = track.residualOverlay;
    const focusDim = visibleDims[0] < res.dims ? visibleDims[0] : 0;
    const stripMidY = cssH - 8;
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padLeft, stripMidY);
    ctx.lineTo(padLeft + plotW, stripMidY);
    ctx.stroke();

    for (let t = 0; t < res.steps; t++) {
      const sign = res.signs[t * res.dims + focusDim];
      const x = xForSample(t, res.steps, null);
      ctx.strokeStyle = sign > 0 ? '#16a34a' : '#ea580c';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(x, stripMidY);
      ctx.lineTo(x, sign > 0 ? stripMidY - 5 : stripMidY + 5);
      ctx.stroke();
    }
  }

  // 6. Synchronized vertical playhead cursor
  const totalSteps = ep.timeline.totalSteps;
  const playheadFrac =
    ep.timeline.durationNs > 0
      ? ep.timeline.stepRelNs[stepIdx] / ep.timeline.durationNs
      : totalSteps > 1
        ? stepIdx / (totalSteps - 1)
        : 0;
  const playX = padLeft + Math.max(0, Math.min(1, playheadFrac)) * plotW;

  ctx.strokeStyle = '#dc2626';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(playX, 0);
  ctx.lineTo(playX, cssH);
  ctx.stroke();

  ctx.restore();

  // Live numeric readout at current playhead
  if (readout) {
    const valParts = visibleDims.map((d, di) => {
      const col = SERIES_COLORS[di % SERIES_COLORS.length];
      const val = readout.values[d];
      return `<span style="color:${col};font-weight:600">d${d}=${fmtNum(val)}</span>`;
    });

    let extraHtml = '';
    if (readout.omenValues && readout.omenValues.length > 0 && track.lane !== 'omen') {
      const om0 = readout.omenValues[0];
      const d0 = visibleDims[0];
      if (d0 < om0.values.length) {
        const bandStr =
          om0.stdBand && d0 < om0.stdBand.length ? `±${fmtNum(om0.stdBand[d0])}` : '';
        extraHtml += ` <span style="color:#7c3aed">ŷ${d0}=${fmtNum(om0.values[d0])}${bandStr}</span>`;
      }
    } else if (readout.omenValues && readout.omenValues.length > 0 && track.lane === 'omen') {
      const om0 = readout.omenValues[0];
      const d0 = visibleDims[0];
      if (om0.stdBand && d0 < om0.stdBand.length) {
        extraHtml += ` <span style="color:#64748b">±${fmtNum(om0.stdBand[d0])}</span>`;
      }
    }
    if (readout.residualSigns && readout.residualSigns.length > 0) {
      const rd = visibleDims[0] < readout.residualSigns.length ? visibleDims[0] : 0;
      const rs = readout.residualSigns[rd];
      extraHtml += ` <span class="badge">${rs > 0 ? 'Δ²:+1' : 'Δ²:-1'}</span>`;
    }
    if (readout.done) {
      extraHtml += ' <span class="badge badge-done">DONE</span>';
    }
    if (readout.truncated) {
      extraHtml += ' <span class="badge badge-trunc">TRUNC</span>';
    }

    readoutEl.innerHTML = `${valParts.join(' ')}${extraHtml}`;
  }
}

function drawAllPlotsAtStep(ep: InspectedEpisode, stepIdx: number): void {
  const snap = getSnapshotAtStep(ep, stepIdx);
  const readoutByTrack = new Map(snap.readouts.map((r) => [r.trackId, r]));
  for (const entry of plotDomEntries) {
    drawSinglePlot(ep, entry, stepIdx, readoutByTrack.get(entry.track.id));
  }
}

// ── Master Synchronized Playhead Update & Playback Loop ──────────────────────

function setPlayheadStep(stepIdx: number): void {
  if (!currentEp) return;
  const maxStep = Math.max(0, currentEp.timeline.totalSteps - 1);
  currentStep = Math.max(0, Math.min(maxStep, stepIdx));

  const slider = el<HTMLInputElement>('timeline-slider');
  slider.value = String(currentStep);

  const snap = getSnapshotAtStep(currentEp, currentStep);
  const readout = el('scrubber-readout');
  const rawTsPart =
    snap.rawTimestampNs !== null ? ` · ts=${snap.rawTimestampNs.toString()} ns` : '';
  readout.innerHTML = `
    <span><strong>t = ${snap.stepIdx}</strong> / ${maxStep}</span>
    <span>+${formatDurationNs(snap.relNs)}${esc(rawTsPart)}</span>
  `;

  // Active event badges in scrubber bar + swimlane highlights
  const liveEvBox = el('scrubber-events-live');
  if (snap.activeEvents.length > 0) {
    liveEvBox.innerHTML =
      `<span class="mono ns-cell">Active events:</span>` +
      snap.activeEvents
        .map(({ trackName, segment }) => {
          const col = hashLabelColor(segment.label);
          return `<span class="badge" style="background:${col.bg};color:${col.fg}">${esc(trackName)}: ${esc(segment.label)}</span>`;
        })
        .join('');
    liveEvBox.classList.remove('hidden');
  } else {
    liveEvBox.classList.add('hidden');
  }

  // Update event swimlane playhead cursors & active span highlights
  const playFrac =
    currentEp.timeline.durationNs > 0
      ? snap.relNs / currentEp.timeline.durationNs
      : maxStep > 0
        ? currentStep / maxStep
        : 0;
  const pctStr = `${(Math.max(0, Math.min(1, playFrac)) * 100).toFixed(3)}%`;
  for (const ph of eventPlayheadEls) {
    ph.style.left = pctStr;
  }
  for (const sp of eventSpanDomEntries) {
    const active = sp.isPoint
      ? snap.relNs === sp.startNs
      : snap.relNs >= sp.startNs && snap.relNs < sp.endNs;
    sp.el.classList.toggle('active', active);
  }

  // Redraw plots & camera synchronously
  const readoutByTrack = new Map(snap.readouts.map((r) => [r.trackId, r]));
  for (const entry of plotDomEntries) {
    drawSinglePlot(currentEp, entry, currentStep, readoutByTrack.get(entry.track.id));
  }
  void renderCameraAtStep(currentEp, currentStep);
}

function pausePlayback(): void {
  isPlaying = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  const btn = document.getElementById('btn-play');
  if (btn) btn.textContent = '▶ Play';
}

function startPlayback(): void {
  if (!currentEp || currentEp.timeline.totalSteps <= 1) return;
  if (currentStep >= currentEp.timeline.totalSteps - 1) {
    setPlayheadStep(0);
  }
  isPlaying = true;
  lastFrameWallMs = performance.now();
  accumNs = 0;
  el('btn-play').textContent = '⏸ Pause';

  const tick = (nowMs: number) => {
    if (!isPlaying || !currentEp) return;
    const dtMs = Math.min(100, Math.max(0, nowMs - lastFrameWallMs));
    lastFrameWallMs = nowMs;

    const speed = Number(el<HTMLSelectElement>('play-speed').value) || 1;
    const stepDtNs =
      currentEp.summary.timebase.dtNs ??
      (currentEp.timeline.totalSteps > 1 && currentEp.timeline.durationNs > 0
        ? currentEp.timeline.durationNs / (currentEp.timeline.totalSteps - 1)
        : 33_333_333);

    accumNs += dtMs * 1_000_000 * speed;
    if (accumNs >= stepDtNs) {
      const advance = Math.max(1, Math.floor(accumNs / stepDtNs));
      accumNs %= stepDtNs;
      const nextStep = currentStep + advance;
      if (nextStep >= currentEp.timeline.totalSteps - 1) {
        setPlayheadStep(currentEp.timeline.totalSteps - 1);
        pausePlayback();
        return;
      }
      setPlayheadStep(nextStep);
    }

    rafId = requestAnimationFrame(tick);
  };

  rafId = requestAnimationFrame(tick);
}

// ── File Loading & Initialization ────────────────────────────────────────────

function showError(msg: string): void {
  const box = el('error-box');
  box.textContent = msg;
  box.classList.remove('hidden');
}

function hideAllSections(): void {
  for (const id of [
    'error-box',
    'meta-section',
    'scrubber-section',
    'camera-section',
    'events-section',
    'plots-section',
    'block-section',
  ]) {
    el(id).classList.add('hidden');
  }
}

async function mountInspectedEpisode(
  inspected: InspectedEpisode,
  labelText: string,
  preserveState: boolean
): Promise<void> {
  const prevStep = preserveState ? currentStep : 0;
  if (mountAbortController) {
    mountAbortController.abort();
  }
  mountAbortController = new AbortController();
  clearActiveGopBitmapCache();
  if (currentEp) {
    await currentEp.close();
    currentEp = null;
  }

  currentEp = inspected;
  currentStep = Math.max(0, Math.min(inspected.timeline.totalSteps - 1, prevStep));
  if (!preserveState) {
    blockSortKey = 'index';
    blockSortAsc = true;
    selectedCameraId = '';
  }

  const zone = el('drop-zone');
  zone.classList.add('compact');
  el('drop-label').textContent = labelText;

  const slider = el<HTMLInputElement>('timeline-slider');
  slider.min = '0';
  slider.max = String(Math.max(0, inspected.timeline.totalSteps - 1));
  slider.value = String(currentStep);
  el('scrubber-section').classList.remove('hidden');

  renderMetadataPanel(inspected);
  setupCameraSection(inspected);
  setupEventTracks(inspected);
  setupPlotCards(inspected);
  renderBlockInventory(inspected);
  setPlayheadStep(currentStep);
}

async function clearAttachedOverlays(): Promise<void> {
  if (!currentBaseInput) return;
  const myToken = ++fileLoadToken;
  pausePlayback();
  attachedOverlayInputs = [];
  const inspected = await inspectEpisodeBuffer(currentBaseInput.bytes, { verifyIdentity: true });
  if (myToken !== fileLoadToken) {
    await inspected.close();
    return;
  }
  await mountInspectedEpisode(
    inspected,
    `${currentBaseInput.name} · ${formatBytes(currentBaseInput.bytes.byteLength)} · drop an overlay .wshard to attach, or a new base to switch`,
    true
  );
}

async function handleFiles(fileList: FileList | File[]): Promise<void> {
  const files = Array.from(fileList);
  if (files.length === 0) return;

  const myToken = ++fileLoadToken;
  pausePlayback();

  const zone = el('drop-zone');
  zone.classList.remove('drag-over');
  el('drop-label').textContent =
    files.length === 1
      ? `Inspecting ${files[0].name} (${formatBytes(files[0].size)})…`
      : `Inspecting ${files.length} files (${formatBytes(files.reduce((a, f) => a + f.size, 0))})…`;

  try {
    const loaded = await Promise.all(
      files.map(async (f) => {
        const bytes = new Uint8Array(await f.arrayBuffer());
        let isOverlay = false;
        let peekFailed = false;
        try {
          isOverlay = await peekIsOverlayShard(bytes);
        } catch {
          peekFailed = true;
        }
        return { name: f.name, bytes, isOverlay, peekFailed };
      })
    );
    if (myToken !== fileLoadToken) return;

    // If a corrupt/unparseable file was dropped alongside a valid base (or onto an
    // already-open base), route it as a candidate overlay so inspectEpisodeWithOverlays
    // renders an explicit OVERLAY_TAMPERED row rather than aborting the whole drop.
    const validBases = loaded.filter((item) => !item.isOverlay && !item.peekFailed);
    const baseFiles =
      validBases.length > 0 || currentBaseInput !== null
        ? validBases
        : loaded.filter((item) => !item.isOverlay);
    const overlayFiles =
      validBases.length > 0 || currentBaseInput !== null
        ? loaded.filter((item) => item.isOverlay || item.peekFailed)
        : loaded.filter((item) => item.isOverlay);

    if (baseFiles.length > 1) {
      throw new Error(
        `Dropped ${baseFiles.length} base .wshard episodes (${baseFiles.map((b) => b.name).join(', ')}). Drop 1 base episode plus 0 or more overlay .wshard files.`
      );
    }

    // Case A: Single or multiple overlays dropped while a base episode is already open -> attach live!
    if (baseFiles.length === 0 && overlayFiles.length > 0 && currentBaseInput !== null) {
      const nextOverlays: OverlayBufferInput[] = [
        ...attachedOverlayInputs,
        ...overlayFiles.map((o) => ({ name: o.name, data: o.bytes })),
      ];
      const inspected = await inspectEpisodeWithOverlays(currentBaseInput.bytes, nextOverlays);
      if (myToken !== fileLoadToken) {
        await inspected.close();
        return;
      }
      // Retain only verified overlay payloads in memory by exact index (drops duplicate/rejected buffers).
      const reports = inspected.summary.attachedOverlays ?? [];
      attachedOverlayInputs = nextOverlays.filter(
        (_o, idx) => reports[idx]?.linkStatus === 'LINK_VERIFIED'
      );
      el('error-box').classList.add('hidden');
      const totalOverlays = reports.length;
      await mountInspectedEpisode(
        inspected,
        `${currentBaseInput.name} + ${totalOverlays} overlay(s) · drop more overlays to attach, or a new base to switch`,
        true
      );
      return;
    }

    // Case B: Base + 1 or more overlays dropped together
    if (baseFiles.length === 1 && overlayFiles.length > 0) {
      hideAllSections();
      const base = baseFiles[0];
      const ovInputs: OverlayBufferInput[] = overlayFiles.map((o) => ({
        name: o.name,
        data: o.bytes,
      }));
      const inspected = await inspectEpisodeWithOverlays(base.bytes, ovInputs);
      if (myToken !== fileLoadToken) {
        await inspected.close();
        return;
      }
      currentBaseInput = { name: base.name, bytes: base.bytes };
      const reports = inspected.summary.attachedOverlays ?? [];
      attachedOverlayInputs = ovInputs.filter(
        (_o, idx) => reports[idx]?.linkStatus === 'LINK_VERIFIED'
      );
      await mountInspectedEpisode(
        inspected,
        `${base.name} + ${ovInputs.length} overlay(s) · drop more overlays to attach, or a new base to switch`,
        false
      );
      return;
    }

    // Case C: Single standalone file (either a base episode or standalone overlay)
    if (loaded.length > 1) {
      throw new Error(
        'Dropped multiple overlay files without a base episode. Drop a base .wshard alongside its overlay(s).'
      );
    }

    hideAllSections();
    const single = loaded[0];
    const inspected = await inspectEpisodeBuffer(single.bytes, { verifyIdentity: true });
    if (myToken !== fileLoadToken) {
      await inspected.close();
      return;
    }
    currentBaseInput = single.isOverlay ? null : { name: single.name, bytes: single.bytes };
    attachedOverlayInputs = [];
    const hint = single.isOverlay
      ? `${single.name} (standalone overlay) · drop its base .wshard + overlay together for live parent verification`
      : `${single.name} · ${formatBytes(single.bytes.byteLength)} · drop an overlay .wshard to attach, or a new base to switch`;
    await mountInspectedEpisode(inspected, hint, false);
  } catch (err) {
    if (myToken !== fileLoadToken) return;
    zone.classList.remove('compact');
    el('drop-label').textContent =
      'Drop a base .wshard (or base + overlay .wshard files together) — or click to browse';
    showError(err instanceof Error ? err.message : String(err));
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const zone = el('drop-zone');
  const input = el<HTMLInputElement>('file-input');

  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
      void handleFiles(e.dataTransfer.files);
    }
  });
  zone.addEventListener('click', () => input.click());
  input.addEventListener('change', () => {
    if (input.files && input.files.length > 0) {
      void handleFiles(input.files);
    }
    input.value = '';
  });

  el<HTMLInputElement>('timeline-slider').addEventListener('input', (e) => {
    pausePlayback();
    setPlayheadStep(Number((e.target as HTMLInputElement).value));
  });

  el('btn-first').addEventListener('click', () => {
    pausePlayback();
    setPlayheadStep(0);
  });
  el('btn-prev').addEventListener('click', () => {
    pausePlayback();
    setPlayheadStep(currentStep - 1);
  });
  el('btn-play').addEventListener('click', () => {
    if (isPlaying) pausePlayback();
    else startPlayback();
  });
  el('btn-next').addEventListener('click', () => {
    pausePlayback();
    setPlayheadStep(currentStep + 1);
  });
  el('btn-last').addEventListener('click', () => {
    if (!currentEp) return;
    pausePlayback();
    setPlayheadStep(currentEp.timeline.totalSteps - 1);
  });

  window.addEventListener('resize', () => {
    if (currentEp) drawAllPlotsAtStep(currentEp, currentStep);
  });

  document.addEventListener('keydown', (e) => {
    if (!currentEp) return;
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.code === 'Space') {
      e.preventDefault();
      if (isPlaying) pausePlayback();
      else startPlayback();
    } else if (e.code === 'ArrowLeft') {
      e.preventDefault();
      pausePlayback();
      setPlayheadStep(currentStep - 1);
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      pausePlayback();
      setPlayheadStep(currentStep + 1);
    } else if (e.code === 'Home') {
      e.preventDefault();
      pausePlayback();
      setPlayheadStep(0);
    } else if (e.code === 'End') {
      e.preventDefault();
      pausePlayback();
      setPlayheadStep(currentEp.timeline.totalSteps - 1);
    }
  });
});
