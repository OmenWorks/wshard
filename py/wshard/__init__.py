"""
W-SHARD Python - World Episode Adapter for Python.

Supports bidirectional conversion between:
- W-SHARD: Native format with Signal/Omen/Residual lanes (v0.1 & Robotics v0.2)
- DreamerV3: NPZ files with episode data

Example:
    from wshard import Episode, load, save, convert

    # Load a DreamerV3 episode
    ep = load("episode.npz")

    # Save as W-SHARD
    save(ep, "episode.wshard")

    # Or convert directly
    convert("input.npz", "output.wshard")
"""

from .types import (
    Format,
    DType,
    Channel,
    Episode,
    Provenance,
    Residual,
    TimebaseSpec,
    TimebaseType,
    Modality,
    # Robotics v0.2 Pillar 1: Video types & constants
    VIDEO_INDEX_MAGIC,
    VIDEO_INDEX_VERSION,
    VIDEO_INDEX_HEADER_SIZE,
    VIDEO_INDEX_RECORD_SIZE,
    VIDEO_FLAG_KEYFRAME,
    MAX_VIDEO_FRAMES,
    MAX_VIDEO_PACKET_BYTES,
    MAX_VIDEO_PACKET_GAP_BYTES,
    MAX_VIDEO_GOP_BYTES,
    VideoMeta,
    VideoFrameEntry,
    VideoIndex,
    # Robotics v0.2 Pillar 2: Event tracks
    EventSegment,
    EventTrack,
    # Robotics v0.2 Pillar 3: Derived overlays
    OverlayMeta,
    OverlayLinkError,
    OverlayConflictError,
)
from .compress import (
    CompressionType,
    CompressionLevel,
    Compressor,
)
from .residual import (
    compute_sign2nd_diff,
    compute_sign2nd_diff_multidim,
    compute_error_residual,
    pack_residual_bits,
    unpack_residual_bits,
    pack_multidim_residual_bits,
    unpack_multidim_residual_bits,
    quantize_delta,
    dequantize_delta,
    reconstruct_from_omen_and_delta,
    # Length-prefixed packed bitmask helpers
    pack_residual_bitmask,
    unpack_residual_bitmask,
    pack_multidim_residual_bitmask,
    unpack_multidim_residual_bitmask,
)
from .streaming import WShardStreamWriter, ChannelDef as StreamChannelDef
from .chunked import (
    ChunkedEpisodeWriter,
    ChunkedEpisodeReader,
    ChunkManifest,
)
from .dreamer import load_dreamer, save_dreamer
from .video import (
    encode_video_channel,
    decode_video_frames,
    read_video_frames,
    clear_video_decoder_pool,
)
from .align import (
    align_episode,
    active_events,
)
from .wshard import (
    load_wshard,
    save_wshard,
    save_overlay,
    episode_identity,
    episode_provenance,
    verify_identity,
    # Constants
    WSHARD_VERSION,
    WSHARD_VERSION_V02,
    CONTENT_TYPE_TENSOR,
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_VIDEO,
    CONTENT_TYPE_BLOB,
    SHARD_FLAG_HAS_CONTENT_TYPES,
    CANONICAL_LANES,
    # Gap 5: VLA Multi-Modal
    add_multimodal_observation,
    get_multimodal_observations,
    # Gap 2: Latent Action Storage
    LATENT_ACTION_CHANNEL,
    LATENT_CODEBOOK_CHANNEL,
    set_latent_actions,
    get_latent_actions,
    get_latent_codebook,
)
from .convert import load, save, convert, detect_format
from .wpack import (
    SHARD_ROLE_WPACK,
    WPACK_SCHEMA,
    WPACK_ALIGNMENT,
    MAX_PACK_EPISODES,
    MAX_PACK_INDEX_BYTES,
    PACK_INDEX_BLOCK,
    PackEpisodeEntry,
    RangeReader,
    FileRangeReader,
    MmapRangeReader,
    HttpRangeReader,
    WPackWriter,
    pack_wshards,
    unpack_wpack,
    WPackReader,
)
from .aloha import aloha_hdf5_to_wshard
from .mcap_bridge import mcap_to_wshard
from .qa import (
    QA_REPORT_SCHEMA,
    QUARANTINE_SCHEMA,
    QA_CHECK_NAMES,
    QA_PROFILES,
    QAConfig,
    CheckResult,
    EpisodeQAReport,
    QAReport,
    run_qa,
    format_qa_json,
    format_qa_markdown,
    format_quarantine_json,
)

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("wshard")
except Exception:
    __version__ = "0.2.0"
__all__ = [
    # Types
    "Format",
    "DType",
    "Channel",
    "Episode",
    "Residual",
    "Provenance",
    "TimebaseSpec",
    "TimebaseType",
    "Modality",
    # Robotics v0.2 Pillar 1: Video
    "VIDEO_INDEX_MAGIC",
    "VIDEO_INDEX_VERSION",
    "VIDEO_INDEX_HEADER_SIZE",
    "VIDEO_INDEX_RECORD_SIZE",
    "VIDEO_FLAG_KEYFRAME",
    "MAX_VIDEO_FRAMES",
    "MAX_VIDEO_PACKET_BYTES",
    "MAX_VIDEO_PACKET_GAP_BYTES",
    "MAX_VIDEO_GOP_BYTES",
    "VideoMeta",
    "VideoFrameEntry",
    "VideoIndex",
    "encode_video_channel",
    "decode_video_frames",
    "read_video_frames",
    "clear_video_decoder_pool",
    # Robotics v0.2 Pillar 2: Multi-Rate & Events
    "EventSegment",
    "EventTrack",
    "align_episode",
    "active_events",
    # Robotics v0.2 Pillar 3: Overlays
    "OverlayMeta",
    "OverlayLinkError",
    "OverlayConflictError",
    "save_overlay",
    # Constants
    "WSHARD_VERSION",
    "WSHARD_VERSION_V02",
    "CONTENT_TYPE_TENSOR",
    "CONTENT_TYPE_JSON",
    "CONTENT_TYPE_VIDEO",
    "CONTENT_TYPE_BLOB",
    "SHARD_FLAG_HAS_CONTENT_TYPES",
    "CANONICAL_LANES",
    # Compression
    "CompressionType",
    "CompressionLevel",
    "Compressor",
    # Residuals
    "compute_sign2nd_diff",
    "compute_sign2nd_diff_multidim",
    "compute_error_residual",
    "pack_residual_bits",
    "unpack_residual_bits",
    "pack_multidim_residual_bits",
    "unpack_multidim_residual_bits",
    "quantize_delta",
    "dequantize_delta",
    "reconstruct_from_omen_and_delta",
    # Packed bitmask residual helpers
    "pack_residual_bitmask",
    "unpack_residual_bitmask",
    "pack_multidim_residual_bitmask",
    "unpack_multidim_residual_bitmask",
    # VLA Multi-Modal
    "add_multimodal_observation",
    "get_multimodal_observations",
    # Latent Action Storage
    "LATENT_ACTION_CHANNEL",
    "LATENT_CODEBOOK_CHANNEL",
    "set_latent_actions",
    "get_latent_actions",
    "get_latent_codebook",
    # Chunked Episodes
    "ChunkedEpisodeWriter",
    "ChunkedEpisodeReader",
    "ChunkManifest",
    # Streaming Append
    "WShardStreamWriter",
    "StreamChannelDef",
    # Functions
    "load",
    "save",
    "convert",
    "detect_format",
    "load_dreamer",
    "save_dreamer",
    "load_wshard",
    "save_wshard",
    "episode_identity",
    "episode_provenance",
    "verify_identity",
    # Robotics v0.2 Pillar 4: .wpack Bundles
    "SHARD_ROLE_WPACK",
    "WPACK_SCHEMA",
    "WPACK_ALIGNMENT",
    "MAX_PACK_EPISODES",
    "MAX_PACK_INDEX_BYTES",
    "PACK_INDEX_BLOCK",
    "PackEpisodeEntry",
    "RangeReader",
    "FileRangeReader",
    "MmapRangeReader",
    "HttpRangeReader",
    "WPackWriter",
    "pack_wshards",
    "unpack_wpack",
    "WPackReader",
    # Robotics v0.2 Pillar 5: QA Hygiene Suite
    "QA_REPORT_SCHEMA",
    "QUARANTINE_SCHEMA",
    "QA_CHECK_NAMES",
    "QA_PROFILES",
    "QAConfig",
    "CheckResult",
    "EpisodeQAReport",
    "QAReport",
    "run_qa",
    "format_qa_json",
    "format_qa_markdown",
    "format_quarantine_json",
    # Robotics v0.2 Pillar 5B: Ecosystem Bridges
    "aloha_hdf5_to_wshard",
    "mcap_to_wshard",
]
