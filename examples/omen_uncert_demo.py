"""End-to-end world-model overlay demo across signal, omen, uncert, and residual lanes.

Demonstrates Robotics v0.2 zero-duplication derived overlays (`meta/overlay`):
  1. Write and seal a source episode (`source.wshard`) containing ground-truth `signal/joint_pos`.
  2. Write a derived overlay (`overlay.wshard`) via `save_overlay(...)` containing ONLY
     `omen/*`, `uncert/*`, and 1-bit `residual/*/sign2nddiff` — zero duplicated observations,
     cryptographically bound to `parent_identity`.
  3. Merge at load time via `load_wshard(..., overlays=[...], verify_links=True)` (fail-closed
     if either shard is tampered).

Run:
    python examples/omen_uncert_demo.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from wshard import (
    Channel,
    DType,
    Episode,
    Residual,
    compute_error_residual,
    load_wshard,
    pack_multidim_residual_bitmask,
    save_overlay,
    save_wshard,
    unpack_multidim_residual_bitmask,
    verify_identity,
)


def main() -> None:
    T, D, MODEL = 64, 4, "toy_wm_v1"

    with tempfile.TemporaryDirectory(prefix="wshard_overlay_demo_") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Sealed ground-truth source episode
        t = np.linspace(0, 4 * np.pi, T, dtype=np.float32)
        truth = np.stack([np.sin(t + i) for i in range(D)], axis=1)
        src = Episode(id="wave_001", length=T, env_id="WaveArm-v2")
        src.observations["joint_pos"] = Channel(
            name="joint_pos", dtype=DType.FLOAT32, shape=[D], data=truth
        )
        src.actions["ctrl"] = Channel(
            name="ctrl", dtype=DType.FLOAT32, shape=[D], data=np.zeros((T, D), dtype=np.float32)
        )
        src_path = tmp / "source.wshard"
        save_wshard(src, src_path)
        src_id = verify_identity(src_path)

        # 2. World model emits predictions, uncertainty variance, and 1-bit error-curvature residuals
        rng = np.random.default_rng(0)
        pred = truth + 0.05 * rng.standard_normal((T, D)).astype(np.float32)
        var = np.full((T, D), 0.05**2, dtype=np.float32)
        sgn = compute_error_residual(truth, pred)

        ov = Episode(id="wave_001", length=T)
        ov.omens["joint_pos"] = {
            MODEL: Channel(name="joint_pos", dtype=DType.FLOAT32, shape=[D], data=pred)
        }
        ov.uncerts["joint_pos"] = {
            MODEL: {
                "variance": Channel(
                    name="joint_pos", dtype=DType.FLOAT32, shape=[D], data=var
                )
            }
        }
        ov.residuals["joint_pos"] = Residual(
            channel_id="joint_pos",
            type="sign2nddiff",
            data=pack_multidim_residual_bitmask(sgn),
        )

        ov_path = tmp / "wave_001.overlay.wshard"
        ov_id = save_overlay(
            ov, ov_path, parent_path=src_path, overlay_kind="world_model"
        )

        # 3. Fail-closed merge (re-hashes both source and overlay against meta/identity)
        merged = load_wshard(
            src_path,
            overlays=[ov_path],
            lanes=["signal", "omen", "uncert", "residual"],
            verify_links=True,
        )
        back = unpack_multidim_residual_bitmask(merged.residuals["joint_pos"].data, T, D)
        assert np.array_equal(back[1:-1], sgn[1:-1])

        print(f"source identity   : {src_id[:16]}...  ({src_path.stat().st_size:,} B)")
        print(f"overlay identity  : {ov_id[:16]}...  ({ov_path.stat().st_size:,} B, 0 duplicated obs)")
        print(f"verify_links=True : PASS  (overlay_identities={len(merged.overlay_identities)})")
        print(f"omen              : {merged.omens['joint_pos'][MODEL].data.shape} f32")
        print(f"uncert            : {merged.uncerts['joint_pos'][MODEL]['variance'].data.shape} f32")
        print(
            f"residual          : {len(merged.residuals['joint_pos'].data)} B for {T * D} elems "
            f"(interior exact: {np.array_equal(back[1:-1], sgn[1:-1])})"
        )


if __name__ == "__main__":
    main()
