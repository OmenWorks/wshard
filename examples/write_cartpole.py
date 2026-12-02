"""Write, cryptographically verify, and selectively reload a CartPole .wshard episode.

Run:
    python examples/write_cartpole.py [/tmp/cartpole.wshard]

Produces a sealed episode of length 200 with:
  - signal/state  [200, 4] float32   cart & pole state
  - action/ctrl   [200, 1] int32     discrete left/right action
  - reward        [200]    float32
  - done          [200]    bool      terminal flag at final step
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from wshard import load_wshard, save_wshard, verify_identity
from wshard.types import Channel, DType, Episode


def main(out_path: str | None = None) -> None:
    rng = np.random.default_rng(0)
    T = 200

    state = rng.standard_normal((T, 4)).astype(np.float32)
    ctrl = rng.integers(0, 2, size=(T, 1), dtype=np.int32)
    reward = np.ones(T, dtype=np.float32)
    done = np.zeros(T, dtype=bool)
    done[-1] = True

    ep = Episode(id="cartpole_demo_000", length=T, env_id="CartPole-v1")
    ep.observations["state"] = Channel(name="state", dtype=DType.FLOAT32, shape=[4], data=state)
    ep.actions["ctrl"] = Channel(name="ctrl", dtype=DType.INT32, shape=[1], data=ctrl)
    ep.rewards = Channel(name="reward", dtype=DType.FLOAT32, shape=[], data=reward)
    ep.terminations = Channel(name="done", dtype=DType.BOOL, shape=[], data=done)

    target = Path(out_path) if out_path else Path(tempfile.gettempdir()) / "cartpole.wshard"
    target.parent.mkdir(parents=True, exist_ok=True)
    save_wshard(ep, target, compression="zstd")

    digest = verify_identity(target)
    ep_act = load_wshard(target, lanes=["action"], channels=["ctrl"])
    assert np.array_equal(ep_act.actions["ctrl"].data, ctrl)

    print(f"wrote      : {target}  ({target.stat().st_size:,} bytes, {T} steps)")
    print(f"identity   : {digest}")
    print(f"selective  : action/ctrl shape={ep_act.actions['ctrl'].data.shape} (observations skipped)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
