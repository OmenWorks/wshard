# W-SHARD Robotics v0.2 Episode Inspector (`viewer/`)

Client-side browser episode inspector for **W-SHARD v0.1 & Robotics v0.2** `.wshard` files and derived overlay shards, powered directly by hardened `@wshard/core`.

## Features

- **Hardened `@wshard/core` Parser & Decompression**: Opens uncompressed, LZ4-compressed, and Zstandard-compressed (`@bokuweb/zstd-wasm`) metadata and tensor blocks with full Shard v2 bounds & CRC32C checks (including all LeRobot/PushT zstd episodes).
- **Live Cryptographic Seal Verification**: Runs `verifyIdentity()` in the browser to validate every block's SHA-256 leaf digest and canonical `meta/identity` JSON (`VERIFIED` 64-hex vs `TAMPERED` vs `UNSEALED`), plus `meta/provenance` and `meta/overlay` parent-link inspection.
- **Synchronized Camera & GOP Video Inspector**:
  - Raw RGB (`u8[T,H,W,3]`) and Depth (`f32[T,H,W]`) tensor frames.
  - Robotics v0.2 `ContentTypeVideo` (`0x0008`) + `WVID` v1 keyframe index: MJPEG via `ImageBitmap`, H.264/AV1 via WebCodecs `VideoDecoder` feeding minimal enclosing GOP slices (`getVideoGopPackets`), and a `WVID` GOP/packet HUD fallback when WebCodecs is unavailable.
- **Synchronized Multi-Channel Plots & Event Swimlanes**:
  - Canvas 2D curves synced with the timeline scrubber across uniform (`time/ticks`) and multi-rate asynchronous (`time/<lane>/<ch>`) channels.
  - Continuous `signal/*`, `action/*`, `reward`, `done`/`truncation` markers, `omen/*` predictions overlaid on ground truth, `uncert/*` shaded confidence bands (`±std`), `residual/*/sign2nddiff` curvature ticks, and color-coded `event/*` (`wshard.event.v1`) subtask spans.

## Build & Test

```bash
cd viewer
npm install
npm run typecheck
npm run build
npm test
```

`npm run build` bundles `dist/viewer.js` (`--platform=browser --target=es2020`, zero Node builtins) alongside `dist/zstd.wasm` for static hosting (`npm run serve` → `http://localhost:5173`).
