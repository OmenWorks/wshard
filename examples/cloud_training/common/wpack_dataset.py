"""Fork-safe W-SHARD v0.2 `.wpack` PyTorch Dataset with seek-only WVID GOP telemetry.

Implements the locked contract in `common-api-contract.md`:
  - `ForkSafeWPackHandle`: lazily opens `WPackReader(pack_path, use_mmap=True)` keyed by
    `os.getpid()` so PyTorch `DataLoader(num_workers>0)` never shares mmaps across `fork()`,
    and tracks exact per-process GOP bytes requested vs full video block bytes avoided.
  - `WPackWindowDataset(torch.utils.data.Dataset)`: samples `(ep_id, t_idx)` windows from
    `.wpack` with explicit `lanes` filtering (e.g. `lanes=["signal", "time"]` for action-
    isolated VQ-LAM), optional causal `ep.align()`, seek-only `read_video_frames()`, and
    `.telemetry()`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from wshard import Episode, PackEpisodeEntry, WPackReader


class ForkSafeWPackHandle:
    """Per-PID lazy `WPackReader` wrapper safe across `os.fork()` with GOP byte telemetry."""

    def __init__(self, pack_path: Union[str, Path], *, use_mmap: bool = True) -> None:
        self.pack_path = Path(pack_path)
        self.use_mmap = bool(use_mmap)
        self._readers_by_pid: Dict[int, WPackReader] = {}
        self._video_block_sizes: Dict[Tuple[str, str], int] = {}

        # Per-process telemetry counters
        self.gop_bytes_read: int = 0
        self.full_video_bytes_total: int = 0
        self.full_video_bytes_avoided: int = 0
        self.seek_calls: int = 0
        self.load_episode_calls: int = 0

    def get_reader(self) -> WPackReader:
        pid = os.getpid()
        reader = self._readers_by_pid.get(pid)
        if reader is None:
            # Drop any reader objects inherited from parent PIDs without closing parent's fd
            if self._readers_by_pid:
                self._readers_by_pid.clear()
            reader = WPackReader(self.pack_path, use_mmap=self.use_mmap)
            self._readers_by_pid[pid] = reader
        return reader

    @property
    def pack_identity(self) -> str:
        return self.get_reader().pack_identity

    def episode_ids(self) -> List[str]:
        return self.get_reader().episode_ids()

    def get_entry(self, ep_id: str) -> PackEpisodeEntry:
        return self.get_reader().get_entry(ep_id)

    def _get_full_video_block_bytes(self, reader: WPackReader, ep_id: str, cam: str) -> int:
        key = (ep_id, cam)
        cached = self._video_block_sizes.get(key)
        if cached is not None:
            return cached
        meta = reader.get_entry(ep_id)
        try:
            _hdr, named = reader._parse_inner_header_and_entries(meta)
            target_name = f"signal/{cam}"
            size = 0
            for name, entry in named:
                if name == target_name:
                    size = int(entry["orig_size"])
                    break
            if size == 0:
                size = int(meta.size)
        except Exception:
            size = int(meta.size)
        self._video_block_sizes[key] = size
        return size

    def load_episode(
        self,
        ep_id: str,
        *,
        channels: Optional[List[str]] = None,
        lanes: Optional[List[str]] = None,
        verify_identity: bool = False,
    ) -> Episode:
        reader = self.get_reader()
        self.load_episode_calls += 1
        return reader.load_episode(
            ep_id,
            channels=channels,
            lanes=lanes,
            verify_identity=verify_identity,
        )

    def read_video_frames(
        self, ep_id: str, cam: str, frame_indices: Sequence[int]
    ) -> np.ndarray:
        """Seek-only WVID GOP frame read with exact GOP vs full-block byte telemetry."""
        reader = self.get_reader()
        full_bytes = self._get_full_video_block_bytes(reader, ep_id, cam)
        rr = reader.reader
        before = int(getattr(rr, "bytes_read", 0))
        frames = reader.read_video_frames(ep_id, cam, list(frame_indices))
        after = int(getattr(rr, "bytes_read", 0))
        delta = max(0, after - before)

        self.seek_calls += 1
        self.gop_bytes_read += delta
        self.full_video_bytes_total += full_bytes
        self.full_video_bytes_avoided += max(0, full_bytes - delta)
        return frames

    def telemetry(self) -> Dict[str, Any]:
        ratio = (
            float(self.gop_bytes_read) / float(self.full_video_bytes_total)
            if self.full_video_bytes_total > 0
            else 0.0
        )
        return {
            "pid": os.getpid(),
            "seek_calls": int(self.seek_calls),
            "load_episode_calls": int(self.load_episode_calls),
            "gop_bytes_read": int(self.gop_bytes_read),
            "full_video_bytes_total": int(self.full_video_bytes_total),
            "full_video_bytes_avoided": int(self.full_video_bytes_avoided),
            "byte_read_ratio": round(ratio, 6),
        }

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_readers_by_pid"] = {}
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._readers_by_pid = {}

    def close(self) -> None:
        pid = os.getpid()
        reader = self._readers_by_pid.pop(pid, None)
        if reader is not None:
            reader.close()


class WPackWindowDataset(Dataset):
    """PyTorch Dataset sampling `(ep_id, t_idx)` windows from `.wpack` with lane isolation & causal align."""

    def __init__(
        self,
        pack_path: Union[str, Path],
        *,
        episode_ids: Optional[Sequence[str]] = None,
        cams: Sequence[str] = (),
        state_channels: Sequence[str] = (),
        action_channel: Optional[str] = "ctrl",
        lanes: Optional[Sequence[str]] = None,
        obs_horizon: int = 1,
        pred_horizon: int = 1,
        stride: int = 1,
        align_to: Optional[str] = None,
        align_policy: Optional[Union[str, Dict[str, str]]] = None,
        use_mmap: bool = True,
        cache_episodes: bool = True,
        max_ep_cache: int = 64,
    ) -> None:
        super().__init__()
        self.pack_path = Path(pack_path)
        self.cams = tuple(str(c) for c in cams)
        self.state_channels = tuple(str(c) for c in state_channels)
        self.lanes: Optional[Tuple[str, ...]] = (
            tuple(str(l) for l in lanes) if lanes is not None else None
        )
        self.action_allowed = self.lanes is None or ("action" in self.lanes)
        self.action_channel = (
            str(action_channel) if (action_channel and self.action_allowed) else None
        )
        self.obs_horizon = max(1, int(obs_horizon))
        self.pred_horizon = max(1, int(pred_horizon))
        self.stride = max(1, int(stride))
        self.align_to = align_to
        self.align_policy = align_policy
        self.cache_episodes = bool(cache_episodes)
        self.max_ep_cache = max(1, int(max_ep_cache))

        # Fork-safe handle (NOT opened before fork!)
        self.handle = ForkSafeWPackHandle(self.pack_path, use_mmap=use_mmap)

        # Inspect episode index in a temporary reader and close immediately before any fork
        with WPackReader(self.pack_path, use_mmap=use_mmap) as tmp_reader:
            self.pack_identity = tmp_reader.pack_identity
            all_ids = tmp_reader.episode_ids()
            selected = (
                [eid for eid in episode_ids if eid in tmp_reader]
                if episode_ids is not None
                else all_ids
            )
            self.episode_ids: List[str] = list(selected)
            self.episode_lengths: Dict[str, int] = {}
            self.samples: List[Tuple[str, int]] = []
            min_len = self.obs_horizon + self.pred_horizon
            for eid in self.episode_ids:
                T = int(tmp_reader.get_entry(eid).length_T)
                self.episode_lengths[eid] = T
                if T < min_len:
                    continue
                # Valid window anchor t_idx: obs = [t - obs_horizon + 1 .. t],
                # pred = [t + 1 .. t + pred_horizon] (or t .. t + pred_horizon - 1)
                start_t = self.obs_horizon - 1
                end_t = T - self.pred_horizon
                for t in range(start_t, end_t + 1, self.stride):
                    self.samples.append((eid, t))

        # Per-process lightweight episode cache for numeric/time lanes (never video!)
        self._ep_cache_pid: int = -1
        self._ep_cache: Dict[str, Episode] = {}
        self._ep_cache_order: List[str] = []

    def _build_channel_filter(self) -> Optional[List[str]]:
        """Explicitly restrict load_episode to non-video numeric/action channels so video bitstreams stay seek-only."""
        ch_list: List[str] = []
        for s in self.state_channels:
            ch_list.append(s)
        if self.action_channel is not None:
            ch_list.append(self.action_channel)
        return ch_list if ch_list else None

    def _get_episode(self, ep_id: str) -> Episode:
        pid = os.getpid()
        if pid != self._ep_cache_pid:
            self._ep_cache.clear()
            self._ep_cache_order.clear()
            self._ep_cache_pid = pid

        if self.cache_episodes and ep_id in self._ep_cache:
            return self._ep_cache[ep_id]

        ch_filter = self._build_channel_filter()
        lanes_arg = list(self.lanes) if self.lanes is not None else None
        # If no numeric channels requested (e.g. pure video VQ-LAM), load time lane only!
        if ch_filter is None and self.cams:
            lanes_arg = ["time"]

        ep = self.handle.load_episode(
            ep_id,
            channels=ch_filter,
            lanes=lanes_arg,
            verify_identity=False,
        )

        if self.align_policy is not None and (ep.observations or ep.actions):
            target = self.align_to or "episode"
            # If align_to names an unloaded video channel (bare or signal/-prefixed), align to episode's hardware timeline
            if target in self.cams or (
                target.startswith("signal/") and target[7:] not in ep.observations
            ):
                target = "episode"
            ep = ep.align(to=target, policy=self.align_policy, fill_value=0.0)

        if self.cache_episodes:
            if len(self._ep_cache_order) >= self.max_ep_cache:
                evict = self._ep_cache_order.pop(0)
                self._ep_cache.pop(evict, None)
            self._ep_cache[ep_id] = ep
            self._ep_cache_order.append(ep_id)

        return ep

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_id, t_idx = self.samples[idx]
        T = self.episode_lengths[ep_id]

        obs_indices = list(range(t_idx - self.obs_horizon + 1, t_idx + 1))
        pred_indices = [min(T - 1, t_idx + k) for k in range(self.pred_horizon)]
        valid_mask = np.array(
            [(t_idx + k) < T for k in range(self.pred_horizon)], dtype=np.bool_
        )

        item: Dict[str, Any] = {
            "episode_id": ep_id,
            "t_idx": int(t_idx),
            "obs_indices": torch.tensor(obs_indices, dtype=torch.long),
            "pred_indices": torch.tensor(pred_indices, dtype=torch.long),
        }

        # Seek-only WVID GOP frame reads
        if self.cams:
            frames_out: Dict[str, torch.Tensor] = {}
            for cam in self.cams:
                arr_u8 = self.handle.read_video_frames(ep_id, cam, obs_indices)
                frames_out[cam] = torch.from_numpy(np.ascontiguousarray(arr_u8))
            item["frames"] = frames_out

        # Non-video channels (strictly respecting lanes isolation)
        if self.state_channels or self.action_channel is not None:
            ep = self._get_episode(ep_id)
            if self.state_channels:
                st_out: Dict[str, torch.Tensor] = {}
                for sc in self.state_channels:
                    if sc in ep.observations:
                        data = np.asarray(ep.observations[sc].data, dtype=np.float32)
                        st_out[sc] = torch.from_numpy(
                            np.ascontiguousarray(data[obs_indices])
                        )
                item["state"] = st_out

            if self.action_channel is not None and self.action_allowed:
                if self.action_channel in ep.actions:
                    act = np.asarray(
                        ep.actions[self.action_channel].data, dtype=np.float32
                    )
                    item["action"] = torch.from_numpy(
                        np.ascontiguousarray(act[pred_indices])
                    )
                    item["action_valid_mask"] = torch.from_numpy(valid_mask)

            if ep.timestamps_ns is not None and len(ep.timestamps_ns) >= T:
                item["timestamps_ns"] = torch.from_numpy(
                    np.ascontiguousarray(ep.timestamps_ns[obs_indices], dtype=np.int64)
                )

        return item

    def telemetry(self) -> Dict[str, Any]:
        t = self.handle.telemetry()
        t["pack_path"] = str(self.pack_path)
        t["pack_identity"] = self.pack_identity
        t["lanes"] = list(self.lanes) if self.lanes is not None else "all"
        t["action_allowed"] = bool(self.action_allowed)
        t["num_episodes"] = len(self.episode_ids)
        t["num_windows"] = len(self.samples)
        return t
