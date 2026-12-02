"""
W-SHARD Pillar 2: Multi-Rate Asynchronous Timeline Alignment & Event Queries.

Implements:
- ``align_episode`` (exposed as ``Episode.align(...)``) with strict zero-future-leakage
  ``"causal_nearest"`` / ``"hold"``, causal-tie-break ``"nearest"``, and exact
  floating-point ``"linear"`` interpolation (with ``S[L] == t`` short-circuit and
  true ``bf16`` float unpacking).
- ``active_events`` (exposed as ``Episode.active_events(...)``) with automatic
  ``epoch_ns_str`` coordinate-frame normalization.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from .types import (
    Channel,
    DType,
    Episode,
    EventSegment,
    EventTrack,
    Provenance,
    TimebaseSpec,
    TimebaseType,
    VideoIndex,
)

_FLOAT_DTYPES = frozenset(
    {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64}
)
_VALID_POLICIES = frozenset({"causal_nearest", "hold", "nearest", "linear"})
_RATE_HZ_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*hz\s*$", re.IGNORECASE)


def _bf16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Decode bfloat16 (either ml_dtypes.bfloat16 or raw uint16 bits) to float32."""
    if arr.dtype == np.dtype(np.uint16):
        u32 = np.ascontiguousarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32)
    return arr.astype(np.float32)


def _f32_to_bf16(arr_f32: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Encode float32 to bfloat16 (either ml_dtypes.bfloat16 or raw uint16 with RNE rounding)."""
    if target_dtype == np.dtype(np.uint16):
        f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
        u32 = f32.view(np.uint32)
        is_nan = np.isnan(f32)
        rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bf16_u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
        if np.any(is_nan):
            bf16_u16 = np.where(is_nan, np.uint16(0x7FC0), bf16_u16)
        return bf16_u16
    return arr_f32.astype(target_dtype)


def _scalar_fill_for_channel(
    ch: Channel, fill_value: Optional[Union[float, int, bool]]
) -> Any:
    """Resolve the scalar fill value in ``ch.data.dtype`` for invalid aligned slots."""
    if ch.dtype == DType.BFLOAT16:
        val = float(fill_value) if fill_value is not None else float("nan")
        arr = _f32_to_bf16(np.array([val], dtype=np.float32), ch.data.dtype)
        return arr[0]
    if ch.dtype in _FLOAT_DTYPES:
        val = float(fill_value) if fill_value is not None else float("nan")
        return ch.data.dtype.type(val)
    if ch.dtype == DType.BOOL:
        val = bool(fill_value) if fill_value is not None else False
        return np.bool_(val)
    # Integer / unsigned integer dtypes
    val = int(fill_value) if fill_value is not None else 0
    return ch.data.dtype.type(val)


def _resolve_episode_timeline(ep: Episode) -> np.ndarray:
    """Resolve the episode-level nanosecond timeline."""
    if ep.timestamps_ns is not None:
        return np.asarray(ep.timestamps_ns, dtype=np.int64)
    if ep.length <= 0:
        return np.empty((0,), dtype=np.int64)
    tick_hz = ep.timebase.tick_hz if ep.timebase.tick_hz > 0 else 30.0
    return np.round(np.arange(ep.length, dtype=np.float64) * (1e9 / tick_hz)).astype(
        np.int64
    )


def _resolve_channel_timeline(ep: Episode, ch: Channel) -> np.ndarray:
    """Resolve source nanosecond timestamps for a channel (§2.4)."""
    if ch.timestamps_ns is not None:
        ts = np.asarray(ch.timestamps_ns, dtype=np.int64)
    elif (
        ch.is_video
        and ch.video_index is not None
        and ch.aligned_frame_indices is None
    ):
        ts = np.array([e.pts_ns for e in ch.video_index.entries], dtype=np.int64)
    else:
        ts = _resolve_episode_timeline(ep)

    if ts.ndim != 1:
        raise ValueError(f"Channel '{ch.name}' timeline must be 1-D")
    if len(ts) > 1 and bool(np.any(ts[1:] < ts[:-1])):
        raise ValueError(
            f"Channel '{ch.name}' timeline must be monotonic non-decreasing"
        )
    return ts


def _collect_episode_channels(
    ep: Episode, channels: Optional[Sequence[str]]
) -> List[Tuple[str, str, str, Channel]]:
    """Collect (lane_kind, key_info, full_block_name, ch) tuples filtered by ``channels``."""
    allowed = set(channels) if channels is not None else None

    def _keep(full_block: str, short_name: str) -> bool:
        if allowed is None:
            return True
        return full_block in allowed or short_name in allowed

    selected: List[Tuple[str, str, str, Channel]] = []
    for name, ch in ep.observations.items():
        fb = f"signal/{name}"
        if _keep(fb, name):
            selected.append(("observation", name, fb, ch))
    for name, ch in ep.actions.items():
        fb = f"action/{name}"
        if _keep(fb, name):
            selected.append(("action", name, fb, ch))
    if ep.rewards is not None and _keep("reward", "reward"):
        selected.append(("reward", "reward", "reward", ep.rewards))
    if ep.terminations is not None and _keep("done", "done"):
        selected.append(("done", "done", "done", ep.terminations))
    if ep.truncations is not None and _keep("truncation", "truncation"):
        selected.append(("truncation", "truncation", "truncation", ep.truncations))
    for ch_id, models in ep.omens.items():
        for model_id, ch in models.items():
            fb = f"omen/{ch_id}/{model_id}"
            if _keep(fb, ch_id):
                selected.append(("omen", f"{ch_id}\0{model_id}", fb, ch))
    for ch_id, models in ep.uncerts.items():
        for model_id, utypes in models.items():
            for utype, ch in utypes.items():
                fb = f"uncert/{ch_id}/{model_id}/{utype}"
                if _keep(fb, ch_id):
                    selected.append(
                        ("uncert", f"{ch_id}\0{model_id}\0{utype}", fb, ch)
                    )
    return selected


def _lookup_reference_channel(ep: Episode, ref: str) -> Channel:
    """Resolve a ``to`` channel specifier string to its ``Channel``."""
    if ref.startswith("signal/"):
        key = ref[7:]
        if key in ep.observations:
            return ep.observations[key]
    elif ref.startswith("action/"):
        key = ref[7:]
        if key in ep.actions:
            return ep.actions[key]
    elif ref == "reward" and ep.rewards is not None:
        return ep.rewards
    elif ref == "done" and ep.terminations is not None:
        return ep.terminations
    elif ref == "truncation" and ep.truncations is not None:
        return ep.truncations
    elif ref.startswith("omen/"):
        parts = ref[5:].split("/", 1)
        if len(parts) == 2 and parts[0] in ep.omens and parts[1] in ep.omens[parts[0]]:
            return ep.omens[parts[0]][parts[1]]
    elif ref.startswith("uncert/"):
        parts = ref[7:].split("/")
        if (
            len(parts) == 3
            and parts[0] in ep.uncerts
            and parts[1] in ep.uncerts[parts[0]]
            and parts[2] in ep.uncerts[parts[0]][parts[1]]
        ):
            return ep.uncerts[parts[0]][parts[1]][parts[2]]
    else:
        if ref in ep.observations:
            return ep.observations[ref]
        if ref in ep.actions:
            return ep.actions[ref]
    raise KeyError(f"Alignment target channel {ref!r} not found in episode")


def _resolve_target_grid(
    ep: Episode,
    to: Union[str, np.ndarray, Sequence[int]],
    selected: List[Tuple[str, str, str, Channel]],
) -> np.ndarray:
    """Resolve ``to`` into a validated 1-D monotonic non-decreasing ``int64`` grid."""
    if isinstance(to, str):
        if to == "episode":
            ts = _resolve_episode_timeline(ep)
            if len(ts) == 0:
                raise ValueError("Cannot align to 'episode': episode timeline is empty")
            return ts

        m = _RATE_HZ_RE.match(to)
        if m is not None:
            rate = float(m.group(1))
            if not math.isfinite(rate) or rate <= 0.0 or rate > 1e9:
                raise ValueError(
                    f"Alignment rate must satisfy 0 < rate <= 1e9 Hz, got {rate!r}"
                )
            dt = max(1, round(1e9 / rate))
            non_empty: List[np.ndarray] = []
            for _, _, _, ch in selected:
                ch_ts = _resolve_channel_timeline(ep, ch)
                if len(ch_ts) > 0:
                    non_empty.append(ch_ts)
            if not non_empty:
                ep_ts = _resolve_episode_timeline(ep)
                if len(ep_ts) > 0:
                    non_empty.append(ep_ts)
            if not non_empty:
                raise ValueError(
                    f"Cannot construct {to!r} grid: no non-empty selected channels"
                )
            t_start = min(int(s[0]) for s in non_empty)
            t_end = max(int(s[-1]) for s in non_empty)
            n_steps = (t_end - t_start) // dt + 1
            return t_start + np.arange(n_steps, dtype=np.int64) * np.int64(dt)

        ref_ch = _lookup_reference_channel(ep, to)
        ts = _resolve_channel_timeline(ep, ref_ch)
        if len(ts) == 0:
            raise ValueError(f"Alignment target channel {to!r} has an empty timeline")
        return ts.copy()

    # Array / Sequence[int]
    if isinstance(to, np.ndarray):
        if to.ndim != 1:
            raise ValueError(f"Target timestamps must be 1-D, got {to.ndim}-D")
        if not np.issubdtype(to.dtype, np.integer) or to.dtype == np.bool_:
            raise ValueError(
                f"Target timestamps must be integer dtype, got {to.dtype}"
            )
        ts = to.astype(np.int64, copy=True)
    else:
        raw_list = list(to)
        for v in raw_list:
            if not isinstance(v, (int, np.integer)) or isinstance(v, bool):
                raise ValueError(
                    f"Target timestamps must contain integers, got {type(v).__name__}"
                )
        ts = np.array(raw_list, dtype=np.int64)

    if len(ts) == 0:
        raise ValueError("Target timestamp grid must be non-empty")
    if len(ts) > 1 and bool(np.any(ts[1:] < ts[:-1])):
        raise ValueError("Target timestamp grid must be monotonic non-decreasing")
    return ts


def _resolve_policy_for_channel(
    policy: Union[str, Dict[str, str]],
    full_block: str,
    ch_name: str,
) -> str:
    if isinstance(policy, dict):
        p = (
            policy.get(full_block)
            or policy.get(ch_name)
            or policy.get("default", "causal_nearest")
        )
    else:
        p = policy
    if p not in _VALID_POLICIES:
        raise ValueError(
            f"Unknown alignment policy {p!r} for {full_block!r}; "
            f"expected one of {sorted(_VALID_POLICIES)}"
        )
    return p


def _align_indices_discrete(
    src_ts: np.ndarray,
    target_ts: np.ndarray,
    policy: str,
    max_gap_ns: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``(selected_indices[M], valid_mask[M])`` for causal_nearest/hold/nearest.

    Invalid slots have ``selected_indices == -1`` and ``valid_mask == False``.
    """
    N = len(src_ts)
    M = len(target_ts)
    if N == 0:
        return np.full(M, -1, dtype=np.int64), np.zeros(M, dtype=np.bool_)

    # L[m] = largest i in [0, N-1] with src_ts[i] <= target_ts[m], or -1 if target_ts[m] < src_ts[0].
    L = np.searchsorted(src_ts, target_ts, side="right").astype(np.int64) - 1

    if policy in ("causal_nearest", "hold"):
        valid = L >= 0
        if max_gap_ns is not None:
            safe_L = np.maximum(L, 0)
            # Only compare where valid (L >= 0 -> target_ts >= src_ts[L], gap >= 0)
            gap = np.zeros(M, dtype=np.int64)
            gap[valid] = target_ts[valid] - src_ts[safe_L[valid]]
            valid &= gap <= max_gap_ns
        idx = np.where(valid, L, -1).astype(np.int64)
        return idx, valid

    # policy == "nearest" (causal tie-break: dL == dR -> pick L)
    R = L + 1
    has_L = L >= 0
    has_R = R < N

    both = has_L & has_R
    only_L = has_L & ~has_R
    only_R = ~has_L & has_R

    best_idx = np.full(M, -1, dtype=np.int64)
    best_dist = np.zeros(M, dtype=np.int64)
    valid = has_L | has_R

    if np.any(only_L):
        best_idx[only_L] = L[only_L]
        best_dist[only_L] = target_ts[only_L] - src_ts[L[only_L]]

    if np.any(only_R):
        best_idx[only_R] = R[only_R]
        best_dist[only_R] = src_ts[R[only_R]] - target_ts[only_R]

    if np.any(both):
        L_b = L[both]
        R_b = R[both]
        T_b = target_ts[both]
        dL = T_b - src_ts[L_b]
        dR = src_ts[R_b] - T_b
        choose_L = dL <= dR  # Causal tie-break when dL == dR
        best_idx[both] = np.where(choose_L, L_b, R_b)
        best_dist[both] = np.where(choose_L, dL, dR)

    if max_gap_ns is not None:
        valid &= best_dist <= max_gap_ns

    idx = np.where(valid, best_idx, -1).astype(np.int64)
    return idx, valid


def _align_linear_tensor(
    ch: Channel,
    src_ts: np.ndarray,
    target_ts: np.ndarray,
    max_gap_ns: Optional[int],
    fill_value: Optional[Union[float, int, bool]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Align a floating-point tensor channel with exact linear interpolation (§2.4)."""
    if ch.is_video:
        raise ValueError(
            f"Linear alignment is not supported on video channel '{ch.name}'; "
            "pass a per-channel policy dict (e.g. {'default': 'causal_nearest'})"
        )
    if ch.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"Linear alignment requires a floating-point channel (f16/bf16/f32/f64), "
            f"got {ch.dtype.value!r} on channel '{ch.name}'"
        )

    N = len(src_ts)
    M = len(target_ts)
    out_shape = (M,) + tuple(ch.shape)
    fill_f64 = float(fill_value) if fill_value is not None else float("nan")

    if N == 0:
        valid = np.zeros(M, dtype=np.bool_)
        out_f64 = np.full(out_shape, fill_f64, dtype=np.float64)
        return _cast_linear_output(out_f64, ch), valid

    # Unpack source values to float64 (bf16 MUST be decoded via float32, never raw uint16!)
    if ch.dtype == DType.BFLOAT16:
        src_f64 = _bf16_to_f32(ch.data).astype(np.float64)
    else:
        src_f64 = ch.data.astype(np.float64)

    out_f64 = np.full(out_shape, fill_f64, dtype=np.float64)
    valid = np.zeros(M, dtype=np.bool_)

    L = np.searchsorted(src_ts, target_ts, side="right").astype(np.int64) - 1

    # 1. Short-circuit FIRST: exact timestamp match S[L] == t (handles t == S[N-1] and
    #    duplicates; always valid regardless of R or max_gap_ns).
    in_range_L = (L >= 0) & (L < N)
    exact = np.zeros(M, dtype=np.bool_)
    if np.any(in_range_L):
        exact_mask_sub = src_ts[L[in_range_L]] == target_ts[in_range_L]
        exact[in_range_L] = exact_mask_sub

    if np.any(exact):
        out_f64[exact] = src_f64[L[exact]]
        valid[exact] = True

    # 2. Strict interior S[L] < t < S[R]
    R = L + 1
    interior = (~exact) & (L >= 0) & (R < N)
    if np.any(interior):
        int_pos = np.flatnonzero(interior)
        L_int = L[int_pos]
        R_int = R[int_pos]
        span = src_ts[R_int] - src_ts[L_int]
        if max_gap_ns is not None:
            ok = span <= max_gap_ns
            int_pos = int_pos[ok]
            L_int = L_int[ok]
            R_int = R_int[ok]
            span = span[ok]

        if len(int_pos) > 0:
            alpha = (target_ts[int_pos] - src_ts[L_int]).astype(np.float64) / span.astype(
                np.float64
            )
            alpha_bc = alpha.reshape((-1,) + (1,) * (src_f64.ndim - 1))
            out_f64[int_pos] = (1.0 - alpha_bc) * src_f64[L_int] + alpha_bc * src_f64[R_int]
            valid[int_pos] = True

    return _cast_linear_output(out_f64, ch), valid


def _cast_linear_output(out_f64: np.ndarray, ch: Channel) -> np.ndarray:
    if ch.dtype == DType.BFLOAT16:
        return _f32_to_bf16(out_f64.astype(np.float32), ch.data.dtype)
    return out_f64.astype(ch.data.dtype)


def _align_single_channel(
    ep: Episode,
    ch: Channel,
    target_ts: np.ndarray,
    policy_str: str,
    max_gap_ns: Optional[int],
    fill_value: Optional[Union[float, int, bool]],
) -> Tuple[Channel, np.ndarray]:
    """Align one ``Channel`` onto ``target_ts``."""
    src_ts = _resolve_channel_timeline(ep, ch)
    M = len(target_ts)

    if policy_str == "linear":
        aligned_data, valid = _align_linear_tensor(
            ch, src_ts, target_ts, max_gap_ns, fill_value
        )
        new_ch = Channel(
            name=ch.name,
            dtype=ch.dtype,
            shape=ch.shape.copy(),
            data=aligned_data,
            semantics=ch.semantics,
            modality=ch.modality,
            sampling_rate_hz=ch.sampling_rate_hz,
            content_type=ch.content_type,
            timestamps_ns=None,
            valid_mask=valid,
        )
        return new_ch, valid

    # Discrete policies: causal_nearest, hold, nearest
    idx, valid = _align_indices_discrete(src_ts, target_ts, policy_str, max_gap_ns)

    if ch.is_video:
        # Compose with prior aligned_frame_indices when chaining ep.align(...).align(...)
        # so previously masked -1 entries are NEVER lost or leaked as frame 0.
        if ch.aligned_frame_indices is not None:
            prev_idx = np.asarray(ch.aligned_frame_indices, dtype=np.int64)
            if len(prev_idx) != len(src_ts):
                raise ValueError(
                    f"Video channel '{ch.name}' aligned_frame_indices length "
                    f"({len(prev_idx)}) != timeline length ({len(src_ts)})"
                )
            if len(prev_idx) == 0:
                idx = np.full(M, -1, dtype=np.int64)
            else:
                safe_pos = np.where(valid, idx, 0)
                mapped = prev_idx[safe_pos]
                idx = np.where(valid & (mapped >= 0), mapped, -1).astype(np.int64)
            valid = idx >= 0

        # Align frame-index mapping WITHOUT decoding video frames (§2.4)
        new_ch = Channel(
            name=ch.name,
            dtype=ch.dtype,
            shape=ch.shape.copy(),
            data=ch.data.copy(),
            semantics=ch.semantics,
            modality=ch.modality,
            sampling_rate_hz=ch.sampling_rate_hz,
            content_type=ch.content_type,
            video=ch.video,
            video_index=(
                VideoIndex(
                    entries=list(ch.video_index.entries),
                    version=ch.video_index.version,
                    flags=ch.video_index.flags,
                )
                if ch.video_index is not None
                else None
            ),
            timestamps_ns=None,
            valid_mask=valid,
            aligned_frame_indices=idx,
        )
        return new_ch, valid

    out_shape = (M,) + tuple(ch.shape)
    fill_scalar = _scalar_fill_for_channel(ch, fill_value)
    out_data = np.full(out_shape, fill_scalar, dtype=ch.data.dtype)
    if np.any(valid):
        out_data[valid] = ch.data[idx[valid]]

    new_ch = Channel(
        name=ch.name,
        dtype=ch.dtype,
        shape=ch.shape.copy(),
        data=out_data,
        semantics=ch.semantics,
        modality=ch.modality,
        sampling_rate_hz=ch.sampling_rate_hz,
        content_type=ch.content_type,
        timestamps_ns=None,
        valid_mask=valid,
    )
    return new_ch, valid


def align_episode(
    ep: Episode,
    to: Union[str, np.ndarray, Sequence[int]],
    policy: Union[
        Literal["causal_nearest", "nearest", "linear", "hold"], Dict[str, str]
    ] = "causal_nearest",
    max_gap_ns: Optional[int] = None,
    channels: Optional[Sequence[str]] = None,
    fill_value: Optional[Union[float, int, bool]] = None,
    return_masks: bool = False,
) -> Union[Episode, Tuple[Episode, Dict[str, np.ndarray]]]:
    """Align a multi-rate ``Episode`` onto a uniform target timestamp grid (§2.4)."""
    if max_gap_ns is not None:
        if (
            not isinstance(max_gap_ns, (int, np.integer))
            or isinstance(max_gap_ns, bool)
            or int(max_gap_ns) < 0
        ):
            raise ValueError(f"max_gap_ns must be a non-negative int, got {max_gap_ns!r}")
        max_gap_ns = int(max_gap_ns)

    selected = _collect_episode_channels(ep, channels)
    target_ts = _resolve_target_grid(ep, to, selected)
    M = len(target_ts)

    aligned_ep = Episode(
        id=ep.id,
        env_id=ep.env_id,
        length=M,
        timebase=TimebaseSpec(
            type=TimebaseType.TIMESTAMPS_NS,
            tick_hz=ep.timebase.tick_hz,
            epoch_ns=ep.timebase.epoch_ns,
            epoch_ns_str=ep.timebase.epoch_ns_str,
        ),
        timestamps_ns=target_ts.copy(),
        source_format=ep.source_format,
        metadata=copy.deepcopy(ep.metadata),
        overlay=ep.overlay,
        overlay_identities=list(ep.overlay_identities),
    )

    if ep.provenance is not None:
        aligned_ep.provenance = Provenance(
            run_id=ep.provenance.run_id,
            epoch=ep.provenance.epoch,
            first_seq=ep.provenance.first_seq,
            last_seq=ep.provenance.last_seq,
            start_state=ep.provenance.start_state,
            end_state=ep.provenance.end_state,
            prev_identity=ep.provenance.prev_identity,
            source=dict(ep.provenance.source),
        )

    # Preserve event tracks verbatim
    for tname, trk in ep.events.items():
        aligned_ep.events[tname] = EventTrack(
            name=trk.name,
            segments=[
                EventSegment(
                    start_ns=s.start_ns,
                    end_ns=s.end_ns,
                    label=s.label,
                    meta=copy.deepcopy(s.meta),
                )
                for s in trk.segments
            ],
        )

    masks: Dict[str, np.ndarray] = {}

    for lane_kind, key_info, full_block, ch in selected:
        short_name = key_info.split("\0", 1)[0]
        p_str = _resolve_policy_for_channel(policy, full_block, short_name)
        aligned_ch, mask = _align_single_channel(
            ep, ch, target_ts, p_str, max_gap_ns, fill_value
        )
        masks[full_block] = mask

        if lane_kind == "observation":
            aligned_ep.observations[key_info] = aligned_ch
        elif lane_kind == "action":
            aligned_ep.actions[key_info] = aligned_ch
        elif lane_kind == "reward":
            aligned_ep.rewards = aligned_ch
        elif lane_kind == "done":
            aligned_ep.terminations = aligned_ch
        elif lane_kind == "truncation":
            aligned_ep.truncations = aligned_ch
        elif lane_kind == "omen":
            ch_id, model_id = key_info.split("\0", 1)
            aligned_ep.omens.setdefault(ch_id, {})[model_id] = aligned_ch
        elif lane_kind == "uncert":
            ch_id, model_id, utype = key_info.split("\0", 2)
            aligned_ep.uncerts.setdefault(ch_id, {}).setdefault(model_id, {})[
                utype
            ] = aligned_ch

    if return_masks:
        return aligned_ep, masks
    return aligned_ep


def active_events(
    ep: Episode,
    track_name: str,
    timestamps_ns: Optional[Sequence[int]] = None,
) -> List[List[EventSegment]]:
    """Return active ``EventSegment``s at each query timestamp (§2.3).

    Interval semantics: half-open ``[start_ns, end_ns)``, except point events
    where ``start_ns == end_ns`` which match ``t == start_ns``.

    When ``ep.timebase.epoch_ns_str`` is set and query timestamps are absolute
    (``min(ts) >= epoch_ns // 2``), automatically subtracts ``int(epoch_ns_str)``
    before matching against episode-relative segment bounds.
    """
    if track_name not in ep.events:
        raise KeyError(f"Event track {track_name!r} not found in episode")
    track = ep.events[track_name]

    if timestamps_ns is None:
        ts_arr = _resolve_episode_timeline(ep)
    else:
        ts_arr = np.asarray(timestamps_ns, dtype=np.int64)
        if ts_arr.ndim != 1:
            raise ValueError(
                f"timestamps_ns must be 1-D, got {ts_arr.ndim}-D"
            )

    offset = 0
    if ep.timebase.epoch_ns_str and len(ts_arr) > 0:
        epoch_ns = int(ep.timebase.epoch_ns_str)
        if epoch_ns > 0 and int(np.min(ts_arr)) >= epoch_ns // 2:
            offset = epoch_ns

    result: List[List[EventSegment]] = []
    segs = track.segments
    for raw_t in ts_arr:
        t = int(raw_t) - offset
        active = [
            seg
            for seg in segs
            if (seg.start_ns == seg.end_ns and t == seg.start_ns)
            or (seg.start_ns <= t < seg.end_ns)
        ]
        result.append(active)
    return result


__all__ = [
    "align_episode",
    "active_events",
]
