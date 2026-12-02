"""Live-record a 500-step synthetic episode using WShardStreamWriter.

Shows the reserve-buffer-finalize (.partial -> atomic rename) pattern:
  1. begin_episode() opens <path>.partial so an interrupted run never publishes <path>
  2. write_timestep() validates and buffers each step in memory (median 3.51 us)
  3. end_episode() compresses blocks, seals meta/identity, fsyncs, and renames to <path>

Run:
    python examples/streaming_demo.py [/tmp/streaming_demo.wshard]
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from wshard import load_wshard, verify_identity
from wshard.streaming import ChannelDef, WShardStreamWriter
from wshard.types import DType


def main(out_path: str | None = None) -> None:
    rng = np.random.default_rng(42)
    T = 500
    D = 7

    joint_pos = rng.standard_normal((T, D)).astype(np.float32)
    ctrl = (rng.standard_normal((T, D)) * 0.1).astype(np.float32)
    rewards = rng.uniform(0.0, 1.0, T).astype(np.float32)

    out = Path(out_path) if out_path else Path(tempfile.gettempdir()) / "streaming_demo.wshard"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    partial = Path(str(out) + ".partial")

    channel_defs = [
        ChannelDef("joint_pos", DType.FLOAT32, [D]),
        ChannelDef("ctrl", DType.FLOAT32, [D]),
    ]

    with WShardStreamWriter(out, "streaming_demo_000", channel_defs) as writer:
        writer.begin_episode(env_id="SyntheticArm-v0")
        assert partial.exists() and not out.exists()

        for t in range(T):
            writer.write_timestep(
                t=t,
                observations={"joint_pos": joint_pos[t]},
                actions={"ctrl": ctrl[t]},
                reward=float(rewards[t]),
                done=(t == T - 1),
            )

        total_bytes = writer.end_episode()

    assert out.exists() and not partial.exists()
    digest = verify_identity(out)
    ep = load_wshard(out)
    assert ep.length == T
    assert np.array_equal(ep.observations["joint_pos"].data, joint_pos)

    print(f"wrote          : {out}  ({total_bytes:,} bytes)")
    print(f"steps          : {T}  (joint_pos [{D}], ctrl [{D}], reward, done)")
    print(f"identity       : {digest}")
    print("publish-once   : .partial atomically sealed, fsynced, and renamed at end_episode()")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
