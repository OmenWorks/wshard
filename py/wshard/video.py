"""
W-SHARD Pillar 1: Opaque Keyframe-Indexed Video Blocks (ContentTypeVideo = 0x0008).

Implements:
- ``encode_video_channel``: encode uint8[T, H, W, 3] RGB frames to H.264 (Annex-B,
  bf=0, repeat-headers=1), AV1 (low-delay OBU), or MJPEG (standalone JPEG frames)
  with a fixed-stride WVID v1 keyframe index.
- ``decode_video_frames``: decode arbitrary requested frame indices (preserving
  order and duplicates) by decoding ONLY the minimal enclosing GOP spans.
- ``read_video_frames``: seek-only GOP reader over local files or duck-typed
  ``RangeReader`` objects, reading ONLY header+index, ``meta/channels``,
  ``index/<cam>``, and the minimal enclosing GOP byte spans from ``signal/<cam>``.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .compress import BLOCK_FLAG_COMPRESSED
from .types import (
    Channel,
    DType,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_PACKET_BYTES,
    Modality,
    VIDEO_CODEC_CONTENT_TYPE,
    VIDEO_FLAG_KEYFRAME,
    VideoFrameEntry,
    VideoIndex,
    VideoMeta,
    _validate_timestamps_array,
)


def _import_av():
    try:
        import av  # type: ignore

        return av
    except ImportError as exc:
        raise ImportError(
            "PyAV ('av') is required for H.264/AV1 video encoding and decoding. "
            "Install with: pip install av"
        ) from exc


def _import_pil_image():
    try:
        from PIL import Image  # type: ignore

        return Image
    except ImportError as exc:
        raise ImportError(
            "Pillow ('PIL') is required for MJPEG video encoding and decoding. "
            "Install with: pip install Pillow"
        ) from exc


def _extract_h264_sps_pps(pkt_bytes: bytes) -> Optional[bytes]:
    """Extract Annex-B SPS (NAL type 7) and PPS (NAL type 8) NALUs from a packet.

    Uses C-accelerated ``bytes.find`` start-code scanning (100x+ faster than
    per-byte Python loops on HD keyframes).
    """
    n = len(pkt_bytes)
    starts: List[Tuple[int, int]] = []  # (start_code_pos, nalu_pos)
    pos = 0
    while pos < n - 3:
        idx = pkt_bytes.find(b"\x00\x00\x01", pos)
        if idx < 0:
            break
        if idx > 0 and pkt_bytes[idx - 1] == 0:
            sc_pos = idx - 1
        else:
            sc_pos = idx
        nalu_pos = idx + 3
        starts.append((sc_pos, nalu_pos))
        pos = nalu_pos

    if not starts:
        return None

    out = bytearray()
    for idx, (sc_pos, nalu_pos) in enumerate(starts):
        if nalu_pos >= n:
            continue
        nal_type = pkt_bytes[nalu_pos] & 0x1F
        end_pos = starts[idx + 1][0] if idx + 1 < len(starts) else n
        if nal_type in (7, 8):
            out.extend(pkt_bytes[sc_pos:end_pos])
    return bytes(out) if out else None


def _encode_mjpeg(
    frames: np.ndarray,
    crf: int,
    codec_options: Optional[Dict[str, str]],
) -> Tuple[List[Tuple[bool, bytes]], Optional[str]]:
    Image = _import_pil_image()
    quality = max(1, min(95, 108 - int(crf)))
    if codec_options and "quality" in codec_options:
        quality = int(codec_options["quality"])
    packets: List[Tuple[bool, bytes]] = []
    for i in range(frames.shape[0]):
        buf = io.BytesIO()
        img = Image.fromarray(frames[i], mode="RGB")
        img.save(buf, format="JPEG", quality=quality)
        packets.append((True, buf.getvalue()))
    return packets, None


def _encode_pyav(
    frames: np.ndarray,
    codec: str,
    fps: float,
    gop_size: int,
    crf: int,
    pix_fmt: str,
    codec_options: Optional[Dict[str, str]],
) -> Tuple[List[Tuple[bool, bytes]], Optional[str]]:
    av = _import_av()
    T, H, W, _ = frames.shape
    fps_frac = Fraction(fps).limit_denominator(10000)

    if codec == "h264":
        encoder_name = "libx264"
        if encoder_name not in av.codecs_available:
            raise RuntimeError("PyAV/FFmpeg libx264 encoder is not available")
        opts: Dict[str, str] = {
            "crf": str(crf),
            "preset": "veryfast",
            "x264-params": (
                f"repeat-headers=1:keyint={gop_size}:min-keyint={gop_size}:"
                "scenecut=0:bframes=0"
            ),
        }
        if codec_options:
            for k, v in codec_options.items():
                if k == "x264-params" and v:
                    opts["x264-params"] = opts["x264-params"] + ":" + str(v)
                else:
                    opts[str(k)] = str(v)
    elif codec == "av1":
        if "libsvtav1" in av.codecs_available:
            encoder_name = "libsvtav1"
            opts = {
                "crf": str(crf),
                "preset": "8",
                "svtav1-params": f"pred-struct=1:keyint={gop_size}:scd=0",
            }
            if codec_options:
                for k, v in codec_options.items():
                    if k == "svtav1-params" and v:
                        opts["svtav1-params"] = opts["svtav1-params"] + ":" + str(v)
                    else:
                        opts[str(k)] = str(v)
        elif "libaom-av1" in av.codecs_available:
            encoder_name = "libaom-av1"
            opts = {
                "crf": str(crf),
                "cpu-used": "6",
                "lag-in-frames": "0",
            }
            if codec_options:
                opts.update({str(k): str(v) for k, v in codec_options.items()})
        else:
            raise RuntimeError(
                "No AV1 encoder (libsvtav1 or libaom-av1) available in PyAV/FFmpeg"
            )
    else:
        raise ValueError(f"Unsupported PyAV codec: {codec!r}")

    ctx = av.CodecContext.create(encoder_name, "w")
    ctx.width = int(W)
    ctx.height = int(H)
    ctx.pix_fmt = pix_fmt
    ctx.time_base = Fraction(fps_frac.denominator, fps_frac.numerator)
    ctx.framerate = fps_frac
    ctx.gop_size = int(gop_size)
    if codec == "h264":
        ctx.max_b_frames = 0
    ctx.options = opts
    ctx.open()

    raw_packets: List[Tuple[bool, Optional[int], bytes]] = []
    for i in range(T):
        vf = av.VideoFrame.from_ndarray(
            np.ascontiguousarray(frames[i], dtype=np.uint8), format="rgb24"
        )
        vf.pts = i
        if i % gop_size == 0:
            vf.pict_type = av.video.frame.PictureType.I
        for pkt in ctx.encode(vf):
            raw_packets.append((bool(pkt.is_keyframe), pkt.pts, bytes(pkt)))
    for pkt in ctx.encode(None):
        raw_packets.append((bool(pkt.is_keyframe), pkt.pts, bytes(pkt)))

    if len(raw_packets) != T:
        raise RuntimeError(
            f"Encoder {encoder_name} produced {len(raw_packets)} packets for {T} frames"
        )

    # Verify decode order == presentation order (no B-frame reordering in v1)
    for i, (is_kf, pts, _) in enumerate(raw_packets):
        if pts is not None and pts != i:
            raise RuntimeError(
                f"Encoder {encoder_name} reordered packet {i} (pts={pts}); "
                "decode order must equal presentation order in WVID v1"
            )
        if i == 0 and not is_kf:
            raise RuntimeError(f"Encoder {encoder_name} packet 0 is not a keyframe")

    codec_config_b64: Optional[str] = None
    extradata = ctx.extradata
    if extradata:
        codec_config_b64 = base64.b64encode(bytes(extradata)).decode("ascii")
    elif codec == "h264" and raw_packets:
        sps_pps = _extract_h264_sps_pps(raw_packets[0][2])
        if sps_pps:
            codec_config_b64 = base64.b64encode(sps_pps).decode("ascii")

    packets = [(is_kf, payload) for is_kf, _, payload in raw_packets]
    return packets, codec_config_b64


def encode_video_channel(
    name: str,
    frames: np.ndarray,
    *,
    codec: str = "h264",
    fps: float = 30.0,
    gop_size: int = 30,
    crf: int = 23,
    pix_fmt: str = "yuv420p",
    timestamps_ns: Optional[np.ndarray] = None,
    codec_options: Optional[Dict[str, str]] = None,
) -> Channel:
    """Encode ``uint8[T, H, W, 3]`` RGB frames into a keyframe-indexed video ``Channel``.

    Args:
        name: Channel name (e.g. ``"cam_front"``).
        frames: RGB frames array of shape ``(T, H, W, 3)`` and dtype ``uint8``.
        codec: ``"h264"``, ``"av1"``, or ``"mjpeg"``.
        fps: Nominal frame rate (> 0, finite).
        gop_size: Keyframe interval (>= 1; forced to 1 for MJPEG).
        crf: Constant rate factor / quality parameter.
        pix_fmt: Encoded pixel format (default ``"yuv420p"``).
        timestamps_ns: Optional 1-D ``int64`` per-frame timestamps in nanoseconds.
            When provided, attached to ``ch.timestamps_ns`` and stored as ``pts_ns``.
        codec_options: Optional encoder-specific option overrides.

    Returns:
        ``Channel`` with ``is_video == True``, ``video: VideoMeta``,
        ``video_index: VideoIndex``, and 1-D ``uint8`` raw bitstream in ``data``.
    """
    if codec not in VIDEO_CODEC_CONTENT_TYPE:
        raise ValueError(
            f"Unsupported video codec {codec!r}; "
            f"expected one of {sorted(VIDEO_CODEC_CONTENT_TYPE)}"
        )
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if (
        not isinstance(gop_size, int)
        or isinstance(gop_size, bool)
        or gop_size < 1
    ):
        raise ValueError(f"gop_size must be an int >= 1, got {gop_size!r}")

    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[3] != 3 or arr.dtype != np.uint8:
        raise ValueError(
            f"frames must be uint8[T, H, W, 3], got shape={arr.shape}, dtype={arr.dtype}"
        )
    T, H, W, _ = arr.shape
    if H <= 0 or W <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {W}x{H}")
    if T > MAX_VIDEO_FRAMES:
        raise ValueError(
            f"Frame count {T} exceeds MAX_VIDEO_FRAMES ({MAX_VIDEO_FRAMES})"
        )

    if codec in ("h264", "av1") and "420" in pix_fmt:
        if (W % 2) != 0 or (H % 2) != 0:
            raise ValueError(
                f"Codec {codec!r} with pix_fmt {pix_fmt!r} requires even width "
                f"and height, got {W}x{H}"
            )

    ch_ts: Optional[np.ndarray] = None
    if timestamps_ns is not None:
        ts_arr = np.asarray(timestamps_ns)
        _validate_timestamps_array(f"Video channel '{name}'", ts_arr, T)
        pts_ns_arr = ts_arr.copy()
        ch_ts = ts_arr.copy()
    else:
        pts_ns_arr = np.round(
            np.arange(T, dtype=np.float64) * (1e9 / float(fps))
        ).astype(np.int64)

    effective_gop = 1 if codec == "mjpeg" else int(gop_size)

    if T == 0:
        bitstream = b""
        entries: List[VideoFrameEntry] = []
        codec_config_b64: Optional[str] = None
    else:
        if codec == "mjpeg":
            packets, codec_config_b64 = _encode_mjpeg(arr, crf, codec_options)
        else:
            packets, codec_config_b64 = _encode_pyav(
                arr, codec, float(fps), effective_gop, crf, pix_fmt, codec_options
            )

        bitstream_buf = bytearray()
        entries = []
        for i, (is_kf, payload) in enumerate(packets):
            if len(payload) > MAX_VIDEO_PACKET_BYTES:
                raise ValueError(
                    f"Encoded frame {i} size {len(payload)} exceeds "
                    f"MAX_VIDEO_PACKET_BYTES ({MAX_VIDEO_PACKET_BYTES})"
                )
            byte_offset = len(bitstream_buf)
            bitstream_buf.extend(payload)
            entries.append(
                VideoFrameEntry(
                    frame_idx=i,
                    flags=VIDEO_FLAG_KEYFRAME if is_kf else 0,
                    pts_ns=int(pts_ns_arr[i]),
                    byte_offset=byte_offset,
                    byte_len=len(payload),
                )
            )
        bitstream = bytes(bitstream_buf)

    video_index = VideoIndex(entries=entries)
    video_index.validate(bitstream_len=len(bitstream))

    video_meta = VideoMeta(
        codec=codec,
        pix_fmt=pix_fmt,
        width=int(W),
        height=int(H),
        gop_size=effective_gop,
        fps=float(fps),
        codec_config_b64=codec_config_b64,
    )

    return Channel(
        name=name,
        dtype=DType.UINT8,
        shape=[int(H), int(W), 3],
        data=np.frombuffer(bitstream, dtype=np.uint8).copy(),
        modality=Modality.VIDEO,
        content_type=VIDEO_CODEC_CONTENT_TYPE[codec],
        video=video_meta,
        video_index=video_index,
        timestamps_ns=ch_ts,
    )


# ============================================================
# Thread-Local, PID- & Epoch-Safe PyAV Decoder Pool (v0.3)
# ============================================================

_DECODER_POOL_MAX_PER_THREAD = 4
_DECODER_POOL_EPOCH_LOCK = threading.Lock()
_DECODER_POOL_EPOCH = 0
_DECODER_POOL_TLS = threading.local()
# Orphaned caches inherited across POSIX os.fork(): kept alive deliberately so
# Cython CodecContext.__dealloc__() never runs avcodec_free_context() on dead
# FFmpeg/libdav1d pthreads inside a forked child process (which deadlocks/SIGSEGVs).
_FORK_ORPHANED_DECODER_CACHES: List[Any] = []


def _resolve_decoder_threads(decoder_threads: Optional[int]) -> int:
    """Resolve bounded decoder thread count (default <= 4, overridable via env)."""
    if decoder_threads is not None:
        if not isinstance(decoder_threads, int) or isinstance(decoder_threads, bool) or decoder_threads < 1:
            raise ValueError(
                f"decoder_threads must be a positive int, got {decoder_threads!r}"
            )
        return decoder_threads
    env_val = os.environ.get("WSHARD_DECODER_THREADS")
    if env_val:
        try:
            parsed = int(env_val)
            if parsed >= 1:
                return parsed
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


def clear_video_decoder_pool() -> None:
    """Invalidate all thread-local cached PyAV video decoders & reformatters.

    Safe to call from any thread; drops the calling thread's cached contexts
    immediately (or orphans them safely if invoked in a forked child) and bumps
    the global pool epoch so other threads drop their stale contexts on next access.
    """
    global _DECODER_POOL_EPOCH
    pid = os.getpid()
    with _DECODER_POOL_EPOCH_LOCK:
        _DECODER_POOL_EPOCH += 1
    cache = getattr(_DECODER_POOL_TLS, "cache", None)
    reformatter = getattr(_DECODER_POOL_TLS, "reformatter", None)
    tls_pid = getattr(_DECODER_POOL_TLS, "pid", None)
    if tls_pid is not None and tls_pid != pid:
        if cache is not None and len(cache) > 0:
            _FORK_ORPHANED_DECODER_CACHES.append(cache)
        if reformatter is not None:
            _FORK_ORPHANED_DECODER_CACHES.append(reformatter)
        _DECODER_POOL_TLS.cache = OrderedDict()
        _DECODER_POOL_TLS.reformatter = None
    else:
        if cache is not None:
            cache.clear()
        _DECODER_POOL_TLS.reformatter = None
    _DECODER_POOL_TLS.epoch = _DECODER_POOL_EPOCH
    _DECODER_POOL_TLS.pid = pid


def _before_fork_clear_decoder_pool() -> None:
    """Release the forking thread's PyAV decoders & reformatter before POSIX os.fork()."""
    cache = getattr(_DECODER_POOL_TLS, "cache", None)
    tls_pid = getattr(_DECODER_POOL_TLS, "pid", None)
    if tls_pid == os.getpid():
        if cache is not None:
            cache.clear()
        _DECODER_POOL_TLS.reformatter = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork_clear_decoder_pool)


def _get_thread_decoder_cache() -> "OrderedDict[Tuple[Any, ...], Any]":
    """Return the calling thread's PID- and epoch-validated decoder LRU cache."""
    pid = os.getpid()
    epoch = _DECODER_POOL_EPOCH
    cache = getattr(_DECODER_POOL_TLS, "cache", None)
    reformatter = getattr(_DECODER_POOL_TLS, "reformatter", None)
    tls_pid = getattr(_DECODER_POOL_TLS, "pid", None)
    tls_epoch = getattr(_DECODER_POOL_TLS, "epoch", None)
    if cache is None or tls_pid != pid or tls_epoch != epoch:
        if tls_pid is not None and tls_pid != pid:
            # Inherited across os.fork(): never invoke __dealloc__() on dead
            # native FFmpeg/libdav1d/libswscale pthreads in the child process.
            if cache is not None and len(cache) > 0:
                _FORK_ORPHANED_DECODER_CACHES.append(cache)
            if reformatter is not None:
                _FORK_ORPHANED_DECODER_CACHES.append(reformatter)
        cache = OrderedDict()
        _DECODER_POOL_TLS.cache = cache
        _DECODER_POOL_TLS.reformatter = None
        _DECODER_POOL_TLS.pid = pid
        _DECODER_POOL_TLS.epoch = epoch
    return cache


def _get_thread_reformatter(av: Any) -> Any:
    """Return a PID- and epoch-safe thread-local PyAV VideoReformatter.

    PyAV's ``VideoFrame.to_ndarray(format="rgb24")`` uses a process-global
    ``VideoReformatter`` whose ``libswscale`` slice thread pool permanently
    deadlocks across POSIX ``os.fork()`` if any frame was reformatted in the
    parent process. Keeping a PID-bound thread-local ``VideoReformatter`` avoids
    both fork deadlocks and cross-thread contention.
    """
    _get_thread_decoder_cache()
    reformatter = getattr(_DECODER_POOL_TLS, "reformatter", None)
    if reformatter is None:
        reformatter = av.video.reformatter.VideoReformatter()
        _DECODER_POOL_TLS.reformatter = reformatter
    return reformatter


def _create_decoder_context(
    av: Any,
    dec_name: str,
    extradata: Optional[bytes],
    tc: int,
) -> Any:
    dctx = av.CodecContext.create(dec_name, "r")
    dctx.thread_count = tc
    if dec_name == "libdav1d":
        opts: Dict[str, str] = {"threads": str(tc)}
        if tc == 1:
            opts["max_frame_delay"] = "1"
        dctx.options = opts
    if extradata:
        dctx.extradata = extradata
    dctx.open()
    return dctx


def _run_pyav_decode_once(
    av: Any,
    dctx: Any,
    codec: str,
    dec_name: str,
    width: int,
    height: int,
    entries: Sequence[VideoFrameEntry],
    gop_view: memoryview,
    base_offset: int,
    kf_idx: int,
    end_idx: int,
    targets: Sequence[int],
) -> Dict[int, np.ndarray]:
    decoded: Dict[int, np.ndarray] = {}
    target_set = set(targets)
    need = len(target_set)
    out_idx = kf_idx
    reformatter = _get_thread_reformatter(av)

    def _frame_to_rgb24(frame: Any) -> np.ndarray:
        if getattr(frame.format, "name", None) == "rgb24":
            return frame.to_ndarray()
        return reformatter.reformat(frame, format="rgb24").to_ndarray()

    for j in range(kf_idx, end_idx + 1):
        rec = entries[j]
        rel_off = rec.byte_offset - base_offset
        pkt_slice = gop_view[rel_off : rel_off + rec.byte_len]
        if len(pkt_slice) == 0:
            raise ValueError(f"Empty {codec} packet at frame {j}")
        pkt = av.Packet(pkt_slice)
        pkt.pts = j
        for df in dctx.decode(pkt):
            if df.pts is not None and df.pts != out_idx:
                raise RuntimeError(
                    f"Decoder {dec_name} PTS mismatch: expected {out_idx}, got {df.pts} "
                    f"(B-frame reordering or dropped packet in GOP [{kf_idx}..{end_idx}])"
                )
            if out_idx in target_set:
                rgb = _frame_to_rgb24(df)
                if rgb.shape != (height, width, 3):
                    raise ValueError(
                        f"Decoded {codec} frame {out_idx} shape {rgb.shape} != "
                        f"expected {(height, width, 3)}"
                    )
                decoded[out_idx] = rgb
            out_idx += 1
        if len(decoded) == need:
            break

    if len(decoded) < need:
        for df in dctx.decode(None):
            if df.pts is not None and df.pts != out_idx:
                raise RuntimeError(
                    f"Decoder {dec_name} PTS mismatch during drain: expected {out_idx}, "
                    f"got {df.pts} in GOP [{kf_idx}..{end_idx}]"
                )
            if out_idx in target_set:
                rgb = _frame_to_rgb24(df)
                if rgb.shape != (height, width, 3):
                    raise ValueError(
                        f"Decoded {codec} frame {out_idx} shape {rgb.shape} != "
                        f"expected {(height, width, 3)}"
                    )
                decoded[out_idx] = rgb
            out_idx += 1

    missing = [t for t in targets if t not in decoded]
    if missing:
        raise RuntimeError(
            f"Decoder {dec_name} failed to produce frame(s) {missing} "
            f"for GOP [{kf_idx}..{end_idx}]"
        )
    return decoded


def _decode_gop_run(
    codec: str,
    width: int,
    height: int,
    entries: Sequence[VideoFrameEntry],
    gop_bytes: Union[bytes, bytearray, memoryview],
    kf_idx: int,
    end_idx: int,
    targets: Sequence[int],
    *,
    base_byte_offset: Optional[int] = None,
    pix_fmt: str = "yuv420p",
    codec_config_b64: Optional[str] = None,
    use_decoder_pool: bool = True,
    decoder_threads: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """Decode requested ``targets`` in ``[kf_idx, end_idx]`` from contiguous ``gop_bytes``."""
    base_offset = entries[kf_idx].byte_offset if base_byte_offset is None else base_byte_offset
    gop_view = memoryview(gop_bytes)

    if codec == "mjpeg":
        Image = _import_pil_image()
        decoded: Dict[int, np.ndarray] = {}
        for t in targets:
            rec = entries[t]
            rel_off = rec.byte_offset - base_offset
            pkt_slice = gop_view[rel_off : rel_off + rec.byte_len]
            with Image.open(io.BytesIO(pkt_slice)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            if rgb.shape != (height, width, 3):
                raise ValueError(
                    f"Decoded MJPEG frame {t} shape {rgb.shape} != expected {(height, width, 3)}"
                )
            decoded[t] = rgb
        return decoded

    av = _import_av()
    if codec == "h264":
        dec_name = "h264"
    elif codec == "av1":
        dec_name = "libdav1d" if "libdav1d" in av.codecs_available else "av1"
    else:
        raise ValueError(f"Unsupported video codec for decoding: {codec!r}")

    extradata: Optional[bytes] = None
    if codec_config_b64:
        try:
            extradata = base64.b64decode(codec_config_b64)
        except Exception as exc:
            raise ValueError(f"Invalid codec_config_b64: {exc}") from exc

    # On H.264 without out-of-band extradata, extract inline SPS/PPS from the
    # keyframe so a pooled decoder can NEVER silently inherit stale SPS/PPS
    # from a previous stream or accept a corrupt SPS-less IDR.
    inline_cfg: Optional[bytes] = None
    if codec == "h264" and extradata is None:
        kf_rec = entries[kf_idx]
        kf_rel = kf_rec.byte_offset - base_offset
        kf_pkt = bytes(gop_view[kf_rel : kf_rel + kf_rec.byte_len])
        inline_cfg = _extract_h264_sps_pps(kf_pkt)
        if inline_cfg is None:
            # No out-of-band extradata and no inline SPS/PPS: never use a pooled
            # decoder that could carry stale parameter sets from another stream.
            use_decoder_pool = False

    tc = _resolve_decoder_threads(decoder_threads)

    if not use_decoder_pool:
        dctx = _create_decoder_context(av, dec_name, extradata, tc)
        return _run_pyav_decode_once(
            av,
            dctx,
            codec,
            dec_name,
            width,
            height,
            entries,
            gop_view,
            base_offset,
            kf_idx,
            end_idx,
            targets,
        )

    # Pool key isolates color range (pix_fmt), codec params (extradata/SPS+PPS),
    # resolution, and thread count to prevent cross-stream pixel corruption.
    cfg_fingerprint = extradata if extradata is not None else (inline_cfg or b"")
    pool_key = (dec_name, width, height, pix_fmt, cfg_fingerprint, tc)
    cache = _get_thread_decoder_cache()
    dctx = cache.get(pool_key)
    reused = dctx is not None
    if reused:
        cache.move_to_end(pool_key)
        dctx.flush_buffers()
    else:
        dctx = _create_decoder_context(av, dec_name, extradata, tc)
        cache[pool_key] = dctx
        while len(cache) > _DECODER_POOL_MAX_PER_THREAD:
            # PyAV CodecContext has no .close(); dropping the reference releases it.
            cache.popitem(last=False)

    try:
        return _run_pyav_decode_once(
            av,
            dctx,
            codec,
            dec_name,
            width,
            height,
            entries,
            gop_view,
            base_offset,
            kf_idx,
            end_idx,
            targets,
        )
    except Exception:
        # Evict potentially dirty context; if it was reused, retry ONCE fresh.
        cache.pop(pool_key, None)
        if not reused:
            raise
        fresh = _create_decoder_context(av, dec_name, extradata, tc)
        result = _run_pyav_decode_once(
            av,
            fresh,
            codec,
            dec_name,
            width,
            height,
            entries,
            gop_view,
            base_offset,
            kf_idx,
            end_idx,
            targets,
        )
        cache[pool_key] = fresh
        while len(cache) > _DECODER_POOL_MAX_PER_THREAD:
            cache.popitem(last=False)
        return result


def decode_video_frames(
    channel: Channel,
    indices: Optional[Sequence[int]] = None,
    *,
    use_decoder_pool: bool = True,
    decoder_threads: Optional[int] = None,
) -> np.ndarray:
    """Decode requested frame indices (or all frames if None) -> ``uint8[K, H, W, 3]`` RGB.

    Decodes ONLY the minimal enclosing GOPs and preserves caller index order
    and duplicates. Also supports aligned video channels carrying
    ``aligned_frame_indices`` (filling invalid ``-1`` slots with zeros).
    """
    if not channel.is_video or channel.video is None or channel.video_index is None:
        raise ValueError(f"Channel '{channel.name}' is not a video channel")

    vmeta = channel.video
    vidx = channel.video_index
    H, W = vmeta.height, vmeta.width
    bitstream_arr = np.ascontiguousarray(channel.data, dtype=np.uint8)
    bitstream_mv = memoryview(bitstream_arr)
    vidx.validate(bitstream_len=len(bitstream_mv))

    # Aligned video channel path (aligned_frame_indices maps target slot -> raw frame idx or -1)
    if channel.aligned_frame_indices is not None:
        af = channel.aligned_frame_indices
        if indices is None:
            mapped = [int(x) for x in af]
        else:
            mapped = []
            for q in indices:
                if not isinstance(q, (int, np.integer)) or isinstance(q, bool):
                    raise ValueError(
                        f"Frame index must be an int, got {type(q).__name__}"
                    )
                qi = int(q)
                if qi < 0 or qi >= len(af):
                    raise IndexError(f"Aligned frame index {qi} out of range [0, {len(af)})")
                mapped.append(int(af[qi]))

        out = np.zeros((len(mapped), H, W, 3), dtype=np.uint8)
        valid_raw = [m for m in mapped if m >= 0]
        if not valid_raw:
            return out
        decoded_map: Dict[int, np.ndarray] = {}
        for kf_idx, end_idx, targets in vidx.minimal_gop_runs(valid_raw):
            start_byte = vidx.entries[kf_idx].byte_offset
            end_byte = (
                vidx.entries[end_idx].byte_offset + vidx.entries[end_idx].byte_len
            )
            gop_bytes = bitstream_mv[start_byte:end_byte]
            decoded_map.update(
                _decode_gop_run(
                    vmeta.codec,
                    W,
                    H,
                    vidx.entries,
                    gop_bytes,
                    kf_idx,
                    end_idx,
                    targets,
                    pix_fmt=vmeta.pix_fmt,
                    codec_config_b64=vmeta.codec_config_b64,
                    use_decoder_pool=use_decoder_pool,
                    decoder_threads=decoder_threads,
                )
            )
        for pos, m in enumerate(mapped):
            if m >= 0:
                out[pos] = decoded_map[m]
        return out

    # Standard video channel path
    if indices is None:
        req = list(range(len(vidx.entries)))
    else:
        req = []
        for q in indices:
            if not isinstance(q, (int, np.integer)) or isinstance(q, bool):
                raise ValueError(f"Frame index must be an int, got {type(q).__name__}")
            req.append(int(q))

    if not req:
        return np.empty((0, H, W, 3), dtype=np.uint8)

    runs = vidx.minimal_gop_runs(req)
    decoded_map = {}
    for kf_idx, end_idx, targets in runs:
        start_byte = vidx.entries[kf_idx].byte_offset
        end_byte = vidx.entries[end_idx].byte_offset + vidx.entries[end_idx].byte_len
        gop_bytes = bitstream_mv[start_byte:end_byte]
        decoded_map.update(
            _decode_gop_run(
                vmeta.codec,
                W,
                H,
                vidx.entries,
                gop_bytes,
                kf_idx,
                end_idx,
                targets,
                pix_fmt=vmeta.pix_fmt,
                codec_config_b64=vmeta.codec_config_b64,
                use_decoder_pool=use_decoder_pool,
                decoder_threads=decoder_threads,
            )
        )

    out = np.empty((len(req), H, W, 3), dtype=np.uint8)
    for pos, q in enumerate(req):
        out[pos] = decoded_map[q]
    return out


_STANDALONE_HEADER_PREFETCH_BYTES = 1 * 1024 * 1024  # 1 MiB cap for 1-RTT header+index+st
_STANDALONE_INITIAL_PROBE_BYTES = 4096


def read_video_frames(
    path_or_reader: Union[str, Path, Any],
    cam: str,
    indices: Sequence[int],
    *,
    verify_full_block: bool = False,
    coalesce_gap_bytes: int = 4096,
    use_decoder_pool: bool = True,
    decoder_threads: Optional[int] = None,
) -> np.ndarray:
    """Seek-only GOP reader for video channels stored in a W-SHARD file.

    Reads ONLY:
      1. 64-byte Shard v2 header + index + string table (coalesced)
      2. ``meta/channels`` + ``index/<cam>`` (range-coalesced & CRC32C verified)
      3. Minimal enclosing GOP byte ranges from ``signal/<cam>`` (NEVER reading
         the entire video block unless ``verify_full_block=True``).

    Accepts a local filesystem path OR any duck-typed ``RangeReader`` exposing
    ``.read_range(offset: int, length: int) -> bytes`` and ``.size() -> int``.
    """
    from .wpack import FileRangeReader, _coalesce_entries
    from .wshard import (
        HEADER_SIZE,
        INDEX_ENTRY_SIZE,
        _decode_block_payload,
        _parse_and_validate_entries,
        _parse_and_validate_header,
        _parse_video_meta,
    )

    if coalesce_gap_bytes < 0:
        raise ValueError(f"coalesce_gap_bytes must be >= 0, got {coalesce_gap_bytes}")

    owns_reader = False
    if isinstance(path_or_reader, (str, Path)):
        reader: Any = FileRangeReader(Path(path_or_reader).expanduser())
        owns_reader = True
    elif hasattr(path_or_reader, "read_range") and hasattr(path_or_reader, "size"):
        reader = path_or_reader
    else:
        raise TypeError(
            "path_or_reader must be a file path or a RangeReader with .read_range() and .size()"
        )

    def _read_exact_range(offset: int, length: int, label: str) -> bytes:
        buf = reader.read_range(offset, length)
        if not isinstance(buf, (bytes, bytearray, memoryview)):
            raise ValueError(
                f"RangeReader returned non-bytes ({type(buf).__name__}) for {label}"
            )
        if len(buf) != length:
            raise ValueError(
                f"Range read length mismatch for {label} at [{offset}, {offset + length}): "
                f"expected {length} bytes, got {len(buf)}"
            )
        return buf if isinstance(buf, bytes) else bytes(buf)

    from ._canonjson import _no_duplicate_keys, _reject_constant
    from .wpack import HttpRangeReader

    try:
        # On a cold HttpRangeReader (total size unknown), read the 64B header FIRST
        # so Content-Range populates total size with ZERO extra HEAD RTT (and never
        # fails 403 on presigned S3 GET-only URLs).
        if isinstance(reader, HttpRangeReader) and getattr(reader, "_total_size", None) is None:
            prefix = _read_exact_range(0, HEADER_SIZE, "header")
            file_size = int(reader.size())
            if file_size < HEADER_SIZE:
                raise ValueError(f"File too short for W-SHARD header: {file_size} bytes")
        else:
            file_size = int(reader.size())
            if file_size < HEADER_SIZE:
                raise ValueError(f"File too short for W-SHARD header: {file_size} bytes")
            # Coalesced Read #1: probe up to 4 KiB (covers header+index+string_table for
            # typical episodes in a single RTT without speculative multi-MB allocation).
            probe_len = min(file_size, _STANDALONE_INITIAL_PROBE_BYTES)
            prefix = _read_exact_range(0, probe_len, "header")
        hdr = _parse_and_validate_header(prefix[:HEADER_SIZE], file_size)

        index_size = hdr["entry_count"] * INDEX_ENTRY_SIZE
        idx_end = HEADER_SIZE + index_size
        st_off = hdr["string_table_offset"]
        ds_off = hdr["data_section_offset"]

        if ds_off <= len(prefix):
            index_data = prefix[HEADER_SIZE:idx_end]
            string_table = prefix[st_off:ds_off]
        elif ds_off <= _STANDALONE_HEADER_PREFETCH_BYTES:
            tail = _read_exact_range(len(prefix), ds_off - len(prefix), "index+string_table")
            full_prefix = prefix + tail
            index_data = full_prefix[HEADER_SIZE:idx_end]
            string_table = full_prefix[st_off:ds_off]
        else:
            index_data = _read_exact_range(HEADER_SIZE, index_size, "index")
            string_table = _read_exact_range(st_off, ds_off - st_off, "string_table")

        named_entries = _parse_and_validate_entries(
            index_data, string_table, hdr, file_size
        )
        entry_map = dict(named_entries)

        if "meta/channels" not in entry_map:
            raise ValueError("W-SHARD missing meta/channels block")
        cam_norm = cam[7:] if cam.startswith("signal/") else cam
        default_sig_name = f"signal/{cam_norm}"
        default_idx_name = f"index/{cam_norm}"

        comp_default = hdr["compression_default"]
        hdr_flags = hdr["flags"]

        # Speculatively coalesce meta/channels + default index/<cam> into 1 RTT when present.
        to_fetch: List[Tuple[str, Dict[str, Any]]] = [("meta/channels", entry_map["meta/channels"])]
        if default_idx_name in entry_map:
            to_fetch.append((default_idx_name, entry_map[default_idx_name]))

        fetched_raw: Dict[str, bytes] = {}
        empty_meta, meta_spans = _coalesce_entries(0, to_fetch, coalesce_gap_bytes)
        for bname, _ in empty_meta:
            fetched_raw[bname] = b""
        for span_s, span_e, items in meta_spans:
            span_buf = _read_exact_range(span_s, span_e - span_s, "video metadata")
            for bname, _bentry, item_s, item_e in items:
                fetched_raw[bname] = span_buf[item_s - span_s : item_e - span_s]

        mc_entry = entry_map["meta/channels"]
        mc_bytes = _decode_block_payload(
            fetched_raw["meta/channels"], mc_entry, "meta/channels", comp_default, hdr_flags
        )
        meta_channels = json.loads(
            mc_bytes.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
        ch_def = next(
            (
                c
                for c in meta_channels.get("channels", [])
                if c.get("id") in (cam, cam_norm)
                or c.get("signal_block") in (cam, default_sig_name)
            ),
            None,
        )
        if ch_def is None or "video" not in ch_def:
            raise ValueError(
                f"Channel {cam!r} is not declared as a video channel in meta/channels"
            )
        vmeta = _parse_video_meta(ch_def["video"])
        sig_name = ch_def.get("signal_block") or default_sig_name
        if sig_name not in entry_map:
            raise KeyError(f"Video signal block {sig_name!r} not found in W-SHARD")
        idx_name = ch_def.get("index_block", default_idx_name)
        if idx_name not in entry_map:
            raise ValueError(f"Video index block {idx_name!r} not found in W-SHARD")

        sig_entry = entry_map[sig_name]
        if sig_entry["flags"] & BLOCK_FLAG_COMPRESSED:
            raise ValueError(
                f"Video signal block {sig_name!r} must be stored uncompressed (NONE)"
            )
        sig_data_offset = int(sig_entry["data_offset"])
        sig_orig_size = int(sig_entry["orig_size"])
        if int(sig_entry["disk_size"]) != sig_orig_size:
            raise ValueError(
                f"Video signal block {sig_name!r} disk_size != orig_size"
            )

        # Decode & CRC32C-verify index/<cam> (using coalesced read or fallback fetch if custom name)
        idx_entry = entry_map[idx_name]
        idx_raw = fetched_raw.get(idx_name)
        if idx_raw is None:
            idx_raw = _read_exact_range(
                int(idx_entry["data_offset"]), int(idx_entry["disk_size"]), idx_name
            )
        idx_bytes = _decode_block_payload(
            idx_raw, idx_entry, idx_name, comp_default, hdr_flags
        )
        vidx = VideoIndex.from_bytes(idx_bytes, bitstream_len=sig_orig_size)

        req: List[int] = []
        for q in indices:
            if not isinstance(q, (int, np.integer)) or isinstance(q, bool):
                raise ValueError(f"Frame index must be an int, got {type(q).__name__}")
            req.append(int(q))

        H, W = vmeta.height, vmeta.width

        if verify_full_block:
            full_raw = _read_exact_range(sig_data_offset, sig_orig_size, sig_name)
            full_bitstream = _decode_block_payload(
                full_raw, sig_entry, sig_name, comp_default, hdr_flags
            )
            if not req:
                return np.empty((0, H, W, 3), dtype=np.uint8)
            runs = vidx.minimal_gop_runs(req)
            decoded_map: Dict[int, np.ndarray] = {}
            for kf_idx, end_idx, targets in runs:
                gop_start = vidx.entries[kf_idx].byte_offset
                gop_end = (
                    vidx.entries[end_idx].byte_offset + vidx.entries[end_idx].byte_len
                )
                gop_bytes = full_bitstream[gop_start:gop_end]
                decoded_map.update(
                    _decode_gop_run(
                        vmeta.codec,
                        W,
                        H,
                        vidx.entries,
                        gop_bytes,
                        kf_idx,
                        end_idx,
                        targets,
                        pix_fmt=vmeta.pix_fmt,
                        codec_config_b64=vmeta.codec_config_b64,
                        use_decoder_pool=use_decoder_pool,
                        decoder_threads=decoder_threads,
                    )
                )
        else:
            if not req:
                return np.empty((0, H, W, 3), dtype=np.uint8)
            runs = vidx.minimal_gop_runs(req)
            decoded_map = {}
            for kf_idx, end_idx, targets in runs:
                gop_start = vidx.entries[kf_idx].byte_offset
                gop_end = (
                    vidx.entries[end_idx].byte_offset + vidx.entries[end_idx].byte_len
                )
                gop_len = gop_end - gop_start
                gop_bytes = _read_exact_range(
                    sig_data_offset + gop_start,
                    gop_len,
                    f"{sig_name} GOP [{kf_idx}..{end_idx}]",
                )
                decoded_map.update(
                    _decode_gop_run(
                        vmeta.codec,
                        W,
                        H,
                        vidx.entries,
                        gop_bytes,
                        kf_idx,
                        end_idx,
                        targets,
                        pix_fmt=vmeta.pix_fmt,
                        codec_config_b64=vmeta.codec_config_b64,
                        use_decoder_pool=use_decoder_pool,
                        decoder_threads=decoder_threads,
                    )
                )

        out = np.empty((len(req), H, W, 3), dtype=np.uint8)
        for pos, q in enumerate(req):
            out[pos] = decoded_map[q]
        return out
    finally:
        if owns_reader:
            reader.close()


__all__ = [
    "VIDEO_INDEX_MAGIC",
    "VIDEO_INDEX_VERSION",
    "VIDEO_INDEX_HEADER_SIZE",
    "VIDEO_INDEX_RECORD_SIZE",
    "VIDEO_FLAG_KEYFRAME",
    "MAX_VIDEO_FRAMES",
    "MAX_VIDEO_PACKET_BYTES",
    "MAX_VIDEO_PACKET_GAP_BYTES",
    "MAX_VIDEO_GOP_BYTES",
    "VIDEO_CODEC_CONTENT_TYPE",
    "VideoMeta",
    "VideoFrameEntry",
    "VideoIndex",
    "encode_video_channel",
    "decode_video_frames",
    "read_video_frames",
    "clear_video_decoder_pool",
]
