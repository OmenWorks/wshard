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
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .compress import BLOCK_FLAG_COMPRESSED
from .types import (
    Channel,
    DType,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_GOP_BYTES,
    MAX_VIDEO_PACKET_BYTES,
    MAX_VIDEO_PACKET_GAP_BYTES,
    Modality,
    VIDEO_CODEC_CONTENT_TYPE,
    VIDEO_FLAG_KEYFRAME,
    VIDEO_INDEX_HEADER_SIZE,
    VIDEO_INDEX_MAGIC,
    VIDEO_INDEX_RECORD_SIZE,
    VIDEO_INDEX_VERSION,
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
    """Extract Annex-B SPS (NAL type 7) and PPS (NAL type 8) NALUs from a packet."""
    n = len(pkt_bytes)
    starts: List[Tuple[int, int]] = []  # (start_code_pos, nalu_pos)
    i = 0
    while i < n - 3:
        if pkt_bytes[i] == 0 and pkt_bytes[i + 1] == 0:
            if pkt_bytes[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            if i + 3 < n and pkt_bytes[i + 2] == 0 and pkt_bytes[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1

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


def _decode_gop_run(
    codec: str,
    width: int,
    height: int,
    entries: List[VideoFrameEntry],
    gop_bytes: bytes,
    kf_idx: int,
    end_idx: int,
    targets: List[int],
) -> Dict[int, np.ndarray]:
    """Decode requested ``targets`` in ``[kf_idx, end_idx]`` from contiguous ``gop_bytes``."""
    start_byte = entries[kf_idx].byte_offset
    decoded: Dict[int, np.ndarray] = {}

    if codec == "mjpeg":
        Image = _import_pil_image()
        for t in targets:
            rec = entries[t]
            rel_off = rec.byte_offset - start_byte
            pkt_bytes = gop_bytes[rel_off : rel_off + rec.byte_len]
            with Image.open(io.BytesIO(pkt_bytes)) as img:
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

    dctx = av.CodecContext.create(dec_name, "r")
    dctx.open()

    target_set = set(targets)
    out_idx = kf_idx

    for j in range(kf_idx, end_idx + 1):
        rec = entries[j]
        rel_off = rec.byte_offset - start_byte
        pkt_bytes = gop_bytes[rel_off : rel_off + rec.byte_len]
        pkt = av.Packet(pkt_bytes)
        pkt.pts = j
        for df in dctx.decode(pkt):
            if out_idx in target_set:
                rgb = df.to_ndarray(format="rgb24")
                if rgb.shape != (height, width, 3):
                    raise ValueError(
                        f"Decoded {codec} frame {out_idx} shape {rgb.shape} != "
                        f"expected {(height, width, 3)}"
                    )
                decoded[out_idx] = rgb
            out_idx += 1

    for df in dctx.decode(None):
        if out_idx in target_set:
            rgb = df.to_ndarray(format="rgb24")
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


def decode_video_frames(
    channel: Channel,
    indices: Optional[Sequence[int]] = None,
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
    bitstream = np.ascontiguousarray(channel.data, dtype=np.uint8).tobytes()
    vidx.validate(bitstream_len=len(bitstream))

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
            gop_bytes = bitstream[start_byte:end_byte]
            decoded_map.update(
                _decode_gop_run(
                    vmeta.codec, W, H, vidx.entries, gop_bytes, kf_idx, end_idx, targets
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
        gop_bytes = bitstream[start_byte:end_byte]
        decoded_map.update(
            _decode_gop_run(
                vmeta.codec, W, H, vidx.entries, gop_bytes, kf_idx, end_idx, targets
            )
        )

    out = np.empty((len(req), H, W, 3), dtype=np.uint8)
    for pos, q in enumerate(req):
        out[pos] = decoded_map[q]
    return out


class _LocalFileRangeAdapter:
    """Internal range adapter over a local open file handle."""

    def __init__(self, path: Union[str, Path]) -> None:
        self._fh = open(path, "rb")
        self._size = os.fstat(self._fh.fileno()).st_size

    def size(self) -> int:
        return self._size

    def read_range(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        self._fh.seek(offset)
        data = self._fh.read(length)
        if len(data) != length:
            raise ValueError(
                f"Short read at offset {offset}: expected {length} bytes, got {len(data)}"
            )
        return data

    def close(self) -> None:
        self._fh.close()


def read_video_frames(
    path_or_reader: Union[str, Path, Any],
    cam: str,
    indices: Sequence[int],
    *,
    verify_full_block: bool = False,
) -> np.ndarray:
    """Seek-only GOP reader for video channels stored in a W-SHARD file.

    Reads ONLY:
      1. 64-byte Shard v2 header + index + string table
      2. ``meta/channels`` (CRC32C verified)
      3. ``index/<cam>`` (CRC32C verified, bounds-checked against ``signal/<cam>``)
      4. Minimal enclosing GOP byte ranges from ``signal/<cam>`` (NEVER reading
         the entire video block unless ``verify_full_block=True``).

    Accepts a local filesystem path OR any duck-typed ``RangeReader`` exposing
    ``.read_range(offset: int, length: int) -> bytes`` and ``.size() -> int``.
    """
    from .wshard import (
        HEADER_SIZE,
        INDEX_ENTRY_SIZE,
        _decode_block_payload,
        _parse_and_validate_entries,
        _parse_and_validate_header,
        _parse_video_meta,
    )

    owns_reader = False
    if isinstance(path_or_reader, (str, Path)):
        reader: Any = _LocalFileRangeAdapter(path_or_reader)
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

    try:
        file_size = int(reader.size())
        header = _read_exact_range(0, HEADER_SIZE, "header")
        hdr = _parse_and_validate_header(header, file_size)

        index_size = hdr["entry_count"] * INDEX_ENTRY_SIZE
        index_data = _read_exact_range(HEADER_SIZE, index_size, "index")
        st_off = hdr["string_table_offset"]
        st_size = hdr["data_section_offset"] - st_off
        string_table = _read_exact_range(st_off, st_size, "string_table")

        named_entries = _parse_and_validate_entries(
            index_data, string_table, hdr, file_size
        )
        entry_map = dict(named_entries)

        if "meta/channels" not in entry_map:
            raise ValueError("W-SHARD missing meta/channels block")
        sig_name = f"signal/{cam}"
        if sig_name not in entry_map:
            raise KeyError(f"Video signal block {sig_name!r} not found in W-SHARD")

        comp_default = hdr["compression_default"]
        hdr_flags = hdr["flags"]

        # Read & CRC32C-verify meta/channels
        mc_entry = entry_map["meta/channels"]
        mc_raw = _read_exact_range(
            int(mc_entry["data_offset"]), int(mc_entry["disk_size"]), "meta/channels"
        )
        mc_bytes = _decode_block_payload(
            mc_raw, mc_entry, "meta/channels", comp_default, hdr_flags
        )
        meta_channels = json.loads(mc_bytes.decode("utf-8"))
        ch_def = next(
            (
                c
                for c in meta_channels.get("channels", [])
                if c.get("id") == cam or c.get("signal_block") == sig_name
            ),
            None,
        )
        if ch_def is None or "video" not in ch_def:
            raise ValueError(
                f"Channel {cam!r} is not declared as a video channel in meta/channels"
            )
        vmeta = _parse_video_meta(ch_def["video"])
        idx_name = ch_def.get("index_block", f"index/{cam}")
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

        # Read & CRC32C-verify index/<cam>
        idx_entry = entry_map[idx_name]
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
]
