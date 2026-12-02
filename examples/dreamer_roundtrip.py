"""DreamerV3 NPZ <-> W-SHARD bidirectional round-trip demo.

Synthesizes a DreamerV3-style NPZ episode (`allow_pickle=False` safe), converts
it to a sealed `.wshard` file, verifies cryptographic `meta/identity`, exports
back to DreamerV3 NPZ, and asserts exact array preservation across all channels.

Run:
    python examples/dreamer_roundtrip.py [optional_output_dir]
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
from pathlib import Path

import numpy as np

from wshard import load_wshard, save_wshard, verify_identity
from wshard.dreamer import load_dreamer, save_dreamer


def _synth_npz(path: Path, T: int = 50) -> None:
    rng = np.random.default_rng(99)
    is_terminal = np.zeros(T, dtype=np.bool_)
    is_terminal[-1] = True
    is_first = np.zeros(T, dtype=np.bool_)
    is_first[0] = True
    np.savez(
        path,
        image=rng.integers(0, 256, size=(T, 64, 64, 3), dtype=np.uint8),
        action=rng.standard_normal((T, 6)).astype(np.float32),
        reward=rng.standard_normal(T).astype(np.float32),
        is_first=is_first,
        is_last=is_terminal.copy(),
        is_terminal=is_terminal,
    )


def _run_in_dir(base: Path) -> None:
    T = 50
    base.mkdir(parents=True, exist_ok=True)
    npz_in = base / "dreamer_fixture.npz"
    wshard_path = base / "dreamer.wshard"
    npz_out = base / "dreamer_exported.npz"

    _synth_npz(npz_in, T)
    ep = load_dreamer(npz_in)
    assert ep.length == T

    save_wshard(ep, wshard_path)
    digest = verify_identity(wshard_path)

    ep2 = load_wshard(wshard_path)
    assert ep2.length == ep.length
    for name in ep.observations:
        assert np.array_equal(ep.observations[name].data, ep2.observations[name].data)
    for name in ep.actions:
        assert ep.actions[name].shape == ep2.actions[name].shape
        assert np.array_equal(ep.actions[name].data, ep2.actions[name].data)
    assert np.array_equal(ep.rewards.data, ep2.rewards.data)
    assert np.array_equal(ep.terminations.data, ep2.terminations.data)

    save_dreamer(ep2, npz_out)
    ep3 = load_dreamer(npz_out)
    assert np.array_equal(ep.observations["image"].data, ep3.observations["image"].data)
    assert np.array_equal(ep.actions["action"].data, ep3.actions["action"].data)

    print(f"NPZ -> .wshard -> NPZ round-trip : OK ({T} steps)")
    print(f"  .wshard size                   : {wshard_path.stat().st_size:,} bytes")
    print(f"  verified identity              : {digest}")
    print(f"  image / action shapes          : {ep2.observations['image'].data.shape} / {ep2.actions['action'].data.shape}")


def main(out_dir: str | None = None) -> None:
    if out_dir is not None:
        _run_in_dir(Path(out_dir))
    else:
        with contextlib.ExitStack() as stack:
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="wshard_dreamer_")))
            _run_in_dir(tmp)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
