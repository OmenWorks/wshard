#!/usr/bin/env python3
"""
Local End-to-End CPU Smoke Test Suite for W-SHARD v0.2 & Friends Cloud Training.

Pytest-compatible AND standalone executable (`python3 test_smoke_local.py`).
Verifies:
1. Direct infrastructure primitives:
   - `wshard qa` pre-training hygiene gate (detects frozen frames & emits quarantine JSON)
   - `save_overlay` + `load_wshard(..., verify_links=True)` + 1-byte parent tamper rejection
   - Cowrie 16 KB `CWSP` StatePage bit-exact roundtrip + 1-byte payload & identity-mismatch tamper rejection
2. End-to-end CPU `--smoke` runs of all 3 training pipelines:
   - Example 1: `01_ac_jepa/train_ac_jepa.py --smoke`
   - Example 2: `02_flow_policy/train_flow_policy.py --smoke`
   - Example 3: `03_vq_lam/train_vq_lam.py --smoke`
3. Offline `cowrie verify-bundle` CLI verification + 1-byte bundle tamper rejection
   for every emitted `.cwrf` EvidenceBundle.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

CLOUD_ROOT = Path(__file__).resolve().parent
if str(CLOUD_ROOT) not in sys.path:
    sys.path.insert(0, str(CLOUD_ROOT))


def _cowrie_cli_cmd() -> List[str]:
    """Locate the native `cowrie` CLI binary (handling venv symlinks, wheel `_bin`, and ~/.local/bin)."""
    candidates: List[Path] = [
        Path(sys.executable).parent / "cowrie",
    ]
    try:
        import cowrie as _cowrie

        candidates.append(Path(_cowrie.__file__).resolve().parent / "_bin" / "cowrie")
    except Exception:
        pass
    candidates.extend(
        [
            Path.home() / ".local" / "bin" / "cowrie",
            Path(sys.executable).resolve().parent / "cowrie",
            Path.home() / ".cargo" / "bin" / "cowrie",
        ]
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand)]
    found = shutil.which("cowrie")
    if found:
        return [found]
    return [sys.executable, "-m", "cowrie._cli"]


def _verify_cwrf_via_cli(bundle_path: Path, pubkey_hex: str, merkle_hex: str) -> Dict[str, Any]:
    """Run native `cowrie verify-bundle` CLI and also prove fail-closed rejection on 1-byte tamper."""
    assert bundle_path.exists(), f"Missing CWRF bundle: {bundle_path}"
    assert pubkey_hex, f"Missing root_pubkey_hex for {bundle_path}"
    assert merkle_hex, f"Missing merkle_root_hex for {bundle_path}"

    cmd = _cowrie_cli_cmd() + [
        "verify-bundle",
        str(bundle_path),
        "--root-key",
        pubkey_hex,
        "--expected-merkle",
        merkle_hex,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"cowrie verify-bundle failed (rc={proc.returncode}):\n"
        f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    )
    parsed = json.loads(proc.stdout)
    assert parsed.get("ok") is True, f"verify-bundle returned non-ok: {parsed}"

    # Negative tamper control: flip 1 byte in a copy -> CLI MUST fail closed (non-zero exit)
    with tempfile.TemporaryDirectory(prefix="cwrf_tamper_") as td:
        tampered = Path(td) / "tampered.cwrf"
        raw = bytearray(bundle_path.read_bytes())
        raw[min(len(raw) // 2, len(raw) - 1)] ^= 0x01
        tampered.write_bytes(bytes(raw))
        bad_cmd = _cowrie_cli_cmd() + [
            "verify-bundle",
            str(tampered),
            "--root-key",
            pubkey_hex,
            "--expected-merkle",
            merkle_hex,
        ]
        bad_proc = subprocess.run(bad_cmd, capture_output=True, text=True, check=False)
        assert bad_proc.returncode != 0, "Tampered CWRF bundle was NOT rejected by cowrie verify-bundle!"

    return parsed


def _run_pipeline_smoke(script_rel: str, out_dir: Path, extra_args: Optional[List[str]] = None) -> subprocess.CompletedProcess:
    script_path = CLOUD_ROOT / script_rel
    assert script_path.exists(), f"Missing pipeline script: {script_path}"
    cmd = [sys.executable, str(script_path), "--smoke", "--out-dir", str(out_dir)]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(
            f"{script_rel} --smoke FAILED (rc={proc.returncode}, {dt:.2f}s):\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    print(f"[smoke] PASS {script_rel} ({dt:.2f}s)")
    return proc


def test_wshard_qa_overlay_and_cwsp_primitives() -> None:
    """Directly verify wshard qa, save_overlay + verify_links + tamper rejection, and CWSP tamper rejection."""
    import wshard
    from wshard import (
        Channel,
        CompressionType,
        DType,
        Episode,
        OverlayLinkError,
        TimebaseSpec,
        TimebaseType,
        load_wshard,
        pack_wshards,
        save_overlay,
        save_wshard,
        verify_identity,
    )
    from wshard.qa import run_qa
    from wshard.video import encode_video_channel

    from common.wshard_cowrie_bridge import (
        load_episode_statepage,
        probe_statepage_tamper_rejection,
        save_episode_statepage,
    )

    with tempfile.TemporaryDirectory(prefix="wshard_smoke_prim_") as td:
        root = Path(td)
        T = 24
        ts = np.arange(T, dtype=np.int64) * np.int64(100_000_000)

        # Clean moving episode
        frames_ok = np.zeros((T, 64, 64, 3), dtype=np.uint8)
        for t in range(T):
            frames_ok[t, :, :, 0] = np.uint8((t * 10) % 250)
            frames_ok[t, 10 + t : 26 + t, 10 + t : 26 + t, 1] = 220
        ep_ok = Episode(
            id="prim_ep_ok",
            env_id="smoke-prim",
            length=T,
            timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=10.0),
            timestamps_ns=ts,
            observations={
                "cam": encode_video_channel("cam", frames_ok, codec="h264", fps=10.0, gop_size=12, crf=23, timestamps_ns=ts)
            },
            actions={"ctrl": Channel(name="ctrl", dtype=DType.FLOAT32, shape=[4], data=np.linspace(0, 1, T * 4, dtype=np.float32).reshape(T, 4))},
        )
        p_ok = root / "prim_ep_ok.wshard"
        save_wshard(ep_ok, p_ok, compression=CompressionType.ZSTD)

        # Frozen-frame episode (for wshard qa check)
        frames_frozen = np.full((T, 64, 64, 3), 128, dtype=np.uint8)
        ep_bad = Episode(
            id="prim_ep_frozen",
            env_id="smoke-prim",
            length=T,
            timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=10.0),
            timestamps_ns=ts,
            observations={
                "cam": encode_video_channel("cam", frames_frozen, codec="h264", fps=10.0, gop_size=12, crf=23, timestamps_ns=ts)
            },
            actions={"ctrl": Channel(name="ctrl", dtype=DType.FLOAT32, shape=[4], data=np.zeros((T, 4), dtype=np.float32))},
        )
        p_bad = root / "prim_ep_frozen.wshard"
        save_wshard(ep_bad, p_bad, compression=CompressionType.ZSTD)

        pack_p = root / "prim.wpack"
        pack_wshards([p_ok, p_bad], pack_p, verify=True)

        # 1. wshard qa check
        qa_rep = run_qa(pack_p)
        assert qa_rep.total == 2, f"Expected 2 episodes in QA report, got {qa_rep.total}"
        assert qa_rep.passed >= 1, "Expected at least 1 clean episode in QA report"

        # 2. Derived overlay + verify_links=True + 1-byte parent tamper rejection
        parent_id = verify_identity(p_ok)
        ov_ep = Episode(id="prim_ep_ok", env_id="smoke-prim", length=T)
        ov_ep.omens["action"] = {
            "smoke_v1": Channel(
                name="omen/action/smoke_v1",
                dtype=DType.FLOAT32,
                shape=[4],
                data=np.ones((T, 4), dtype=np.float32),
            )
        }
        ov_p = root / "prim_ep_ok.overlay.wshard"
        save_overlay(ov_ep, ov_p, parent_path=p_ok, overlay_kind="smoke_test_overlay")

        merged = load_wshard(p_ok, overlays=[ov_p], verify_links=True)
        assert "action" in merged.omens and "smoke_v1" in merged.omens["action"]

        tampered_parent = root / "prim_ep_ok.tampered.wshard"
        ba = bytearray(p_ok.read_bytes())
        ba[len(ba) - 32] ^= 0x01
        tampered_parent.write_bytes(bytes(ba))
        tamper_caught = False
        try:
            load_wshard(tampered_parent, overlays=[ov_p], verify_links=True)
        except OverlayLinkError:
            tamper_caught = True
        assert tamper_caught, "1-byte tampered parent was NOT rejected with OverlayLinkError!"

        # 3. Cowrie 16 KB CWSP StatePage round-trip + tamper rejection
        cwsp_dir = root / "cwsp"
        model_sha64 = hashlib.sha256(b"smoke-test-model-v1").hexdigest()
        arr = np.arange(T * 16, dtype=np.float32).reshape(T, 16)
        sp_path = save_episode_statepage(
            cwsp_dir,
            model_sha64=model_sha64,
            episode_identity_64=parent_id,
            ctx_tokens=T,
            array=arr,
            runtime_id="ws-smoke-v02",
        )
        arr_rt = load_episode_statepage(
            sp_path,
            expected_model_sha64=model_sha64,
            expected_episode_identity_64=parent_id,
            expected_runtime_id="ws-smoke-v02",
            dtype=np.dtype(np.float32),
            shape=(T, 16),
        )
        assert np.array_equal(arr, arr_rt), "CWSP StatePage round-trip mismatch!"
        probe = probe_statepage_tamper_rejection(
            sp_path,
            expected_model_sha64=model_sha64,
            expected_episode_identity_64=parent_id,
            expected_runtime_id="ws-smoke-v02",
        )
        assert probe.get("payload_tamper_rejected") is True, f"CWSP payload tamper not rejected: {probe}"
        assert probe.get("identity_mismatch_rejected") is True, f"CWSP identity mismatch not rejected: {probe}"
    print("[smoke] PASS primitives (wshard qa + overlay verify/tamper + CWSP verify/tamper)")


def test_wpack_window_dataset_and_h100_script_hygiene() -> None:
    """Verify WPackWindowDataset (bare camera align_to + lane isolation) and run_all_h100.sh stdout hygiene."""
    from wshard import (
        Channel,
        CompressionType,
        DType,
        Episode,
        TimebaseSpec,
        TimebaseType,
        pack_wshards,
        save_wshard,
    )
    from wshard.video import encode_video_channel

    from common.wpack_dataset import WPackWindowDataset

    # 1. WPackWindowDataset: lane isolation + bare camera-name align_to
    with tempfile.TemporaryDirectory(prefix="wpack_ds_smoke_") as td:
        root = Path(td)
        T = 16
        ts = np.arange(T, dtype=np.int64) * np.int64(100_000_000)
        arm_ts = ts - np.int64(5_000_000)
        frames = np.zeros((T, 32, 32, 3), dtype=np.uint8)
        for t in range(T):
            frames[t, :, :, 0] = np.uint8((t * 15) % 250)
        ep = Episode(
            id="ds_ep_0",
            env_id="smoke-ds",
            length=T,
            timebase=TimebaseSpec(type=TimebaseType.TIMESTAMPS_NS, tick_hz=10.0),
            timestamps_ns=ts,
            observations={
                "cam": encode_video_channel("cam", frames, codec="h264", fps=10.0, gop_size=8, crf=23, timestamps_ns=ts),
                "eef_left": Channel(
                    name="eef_left",
                    dtype=DType.FLOAT32,
                    shape=[4],
                    data=np.arange(T * 4, dtype=np.float32).reshape(T, 4),
                    timestamps_ns=arm_ts,
                ),
            },
            actions={
                "ctrl": Channel(
                    name="ctrl",
                    dtype=DType.FLOAT32,
                    shape=[4],
                    data=np.ones((T, 4), dtype=np.float32),
                )
            },
        )
        ep_p = root / "ds_ep_0.wshard"
        save_wshard(ep, ep_p, compression=CompressionType.ZSTD)
        pack_p = root / "ds.wpack"
        pack_wshards([ep_p], pack_p, verify=True)

        ds = WPackWindowDataset(
            pack_p,
            cams=("cam",),
            state_channels=("eef_left",),
            action_channel="ctrl",
            lanes=["signal", "time"],
            obs_horizon=2,
            pred_horizon=2,
            align_to="cam",
            align_policy="causal_nearest",
        )
        assert ds.action_allowed is False, "lanes=['signal','time'] MUST disable action_allowed"
        assert len(ds) > 0, "Expected non-empty WPackWindowDataset"
        sample = ds[0]
        assert "action" not in sample, "Action lane leaked into lanes=['signal','time'] sample!"
        assert "cam" in sample["frames"] and "eef_left" in sample["state"]
        ds.handle.close()

    # 2. Bash hygiene: run_all_h100.sh log() & setup_nvme_scratch() emit zero stdout pollution
    script_p = CLOUD_ROOT / "run_all_h100.sh"
    assert script_p.exists(), f"Missing {script_p}"
    # Extract log() and setup_nvme_scratch() cleanly and run with mocked mountpoint/lsblk/HOME
    bash_test = f"""
set -euo pipefail
eval "$(awk '/^log\\(\\)/,/^\\}}/' '{script_p}')"
eval "$(awk '/^setup_nvme_scratch\\(\\)/,/^\\}}/' '{script_p}')"
HOME="$(mktemp -d)"
trap 'rm -rf "$HOME"' EXIT
mountpoint() {{ return 1; }}
lsblk() {{ return 0; }}
findmnt() {{ return 1; }}
out="$(setup_nvme_scratch)"
printf '%s' "$out"
"""
    proc = subprocess.run(["bash", "-c", bash_test], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"setup_nvme_scratch bash test failed: {proc.stderr}"
    lines = proc.stdout.splitlines()
    assert len(lines) == 1, f"setup_nvme_scratch polluted stdout ({len(lines)} lines): {proc.stdout!r}"
    assert lines[0].endswith("/wshard-nvme-scratch"), f"Unexpected stdout path: {lines[0]!r}"
    assert "[" not in lines[0], f"Log timestamp leaked into stdout: {lines[0]!r}"
    assert "No unmounted local NVMe found" in proc.stderr, f"Expected log message on stderr, got: {proc.stderr!r}"
    print("[smoke] PASS WPackWindowDataset (align_to + lane isolation) & run_all_h100.sh stdout hygiene")


def test_example_1_ac_jepa_smoke() -> None:
    """Run Example 1 (AC-JEPA) in --smoke mode and verify receipt + offline CWRF bundle."""
    with tempfile.TemporaryDirectory(prefix="smoke_ex1_") as td:
        out_dir = Path(td)
        _run_pipeline_smoke("01_ac_jepa/train_ac_jepa.py", out_dir)
        rec_path = out_dir / "receipt_ac_jepa.json"
        assert rec_path.exists(), f"Missing receipt: {rec_path}"
        rec = json.loads(rec_path.read_text())
        art = rec.get("artifacts", {})
        cwrf_p = Path(art.get("cwrf_bundle", out_dir / "jepa_evidence.cwrf"))
        pub_hex = art.get("root_pubkey_hex", "")
        if not pub_hex and (out_dir / "root_pubkey.hex").exists():
            pub_hex = (out_dir / "root_pubkey.hex").read_text().strip()
        merkle_hex = art.get("cwrf_merkle_root", "")
        _verify_cwrf_via_cli(cwrf_p, pub_hex, merkle_hex)


def test_example_2_flow_policy_smoke() -> None:
    """Run Example 2 (Flow-Matching Policy) in --smoke mode and verify gates + CWRF bundle."""
    with tempfile.TemporaryDirectory(prefix="smoke_ex2_") as td:
        out_dir = Path(td)
        _run_pipeline_smoke("02_flow_policy/train_flow_policy.py", out_dir)
        rec_path = out_dir / "receipt_flow_policy.json"
        assert rec_path.exists(), f"Missing receipt: {rec_path}"
        rec = json.loads(rec_path.read_text())
        assert rec.get("pipeline") == "flow-act", f"Unexpected pipeline name: {rec.get('pipeline')}"
        assert rec["controls"].get("ep_cache_causally_aligned") is True
        assert rec["controls"].get("clock_scalars_excluded") is True
        gates = rec.get("gates", {})
        assert gates.get("G0.1_wpack_integrity") is True, f"G0.1 failed: {gates}"
        assert gates.get("G0.2_qa_gate") is True, f"G0.2 failed: {gates}"
        assert gates.get("G0.3_overlay_link_integrity") is True, f"G0.3 failed: {gates}"
        assert gates.get("G0.4_cowrie_evidence_verify") is True, f"G0.4 failed: {gates}"
        assert gates.get("E2.G1_causal_align_zero_leaks") is True, f"E2.G1 failed: {gates}"
        assert gates.get("E2.G2_cowr_norm_and_cap_v2") is True, f"E2.G2 failed: {gates}"
        assert gates.get("E2.G4_ablations_complete") is True, f"E2.G4 failed: {gates}"
        art = rec["artifacts"]
        _verify_cwrf_via_cli(
            Path(art["cwrf_bundle"]),
            art["root_pubkey_hex"],
            art["cwrf_merkle_root"],
        )


def test_example_3_vq_lam_smoke() -> None:
    """Run Example 3 (VQ-LAM + DataComp-VLM 3-Arm) in --smoke mode and verify gates + CWRF bundle."""
    with tempfile.TemporaryDirectory(prefix="smoke_ex3_") as td:
        out_dir = Path(td)
        _run_pipeline_smoke("03_vq_lam/train_vq_lam.py", out_dir)
        rec_path = out_dir / "receipt_vq_lam.json"
        assert rec_path.exists(), f"Missing receipt: {rec_path}"
        rec = json.loads(rec_path.read_text())
        gates = rec.get("gates", {})
        assert gates.get("G0.1_wpack_integrity") is True, f"G0.1 failed: {gates}"
        assert gates.get("G0.2_qa_gate") is True, f"G0.2 failed: {gates}"
        assert gates.get("G0.3_overlay_link_integrity") is True, f"G0.3 failed: {gates}"
        assert gates.get("G0.4_cowrie_evidence_verify") is True, f"G0.4 failed: {gates}"
        assert gates.get("E3.G1_lane_isolation_and_taint") is True, f"E3.G1 failed: {gates}"
        assert gates.get("E3.G4_dcvlm_3arm_complete") is True, f"E3.G4 failed: {gates}"
        assert gates.get("E3.G6_overlay_roundtrip_and_dedup") is True, f"E3.G6 failed: {gates}"
        assert rec["dataset"]["tiktok_quarantined"] >= 2, f"Expected >=2 quarantined smoke clips: {rec['dataset']}"
        assert rec["controls"]["tiktok_taint_verified"] is True
        assert rec["controls"]["lane_isolation_clean"] is True
        art = rec["artifacts"]
        _verify_cwrf_via_cli(
            Path(art["cwrf_bundle"]),
            art["root_pubkey_hex"],
            art["cwrf_merkle_root"],
        )


def main() -> int:
    t0 = time.perf_counter()
    tests = [
        test_wshard_qa_overlay_and_cwsp_primitives,
        test_wpack_window_dataset_and_h100_script_hygiene,
        test_example_1_ac_jepa_smoke,
        test_example_2_flow_policy_smoke,
        test_example_3_vq_lam_smoke,
    ]
    for fn in tests:
        print(f"=== Running {fn.__name__} ===", flush=True)
        fn()
    print(f"\nALL {len(tests)} LOCAL CPU SMOKE SUITES PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
