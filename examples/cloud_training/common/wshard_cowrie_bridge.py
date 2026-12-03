"""Shared W-SHARD v0.2 + Cowrie v1.3.1 cryptographic ledger, StatePage cache, and stats bridge.

Implements the locked contract in `common-api-contract.md`:
  - `CowrieRunLedger`: canonical COWR config CID, append-only `.cwwal` run log,
    signed `COWRIE_CAP_V2` approvals, offline-verifiable 16 KB `CWRF` EvidenceBundle
    with both Python C-ABI and `cowrie verify-bundle` CLI checks + 1-byte tamper negative control.
  - `save_episode_statepage`, `load_episode_statepage`, `probe_statepage_tamper_rejection`:
    fail-closed 16 KB `CWSP` StatePages pinned to 64-hex `(model_sha64, episode_identity_64)`.
  - `get_instrument_metadata`: standardized hardware/software/prereg fingerprint.
  - `paired_bootstrap_ci`: deterministic paired bootstrap confidence intervals (default 90%).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import cowrie
from cowrie import evidence

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX68_RE = re.compile(r"^[0-9a-f]{68}$")


def _validate_hex64(label: str, value: str) -> str:
    s = str(value).strip().lower()
    if not _HEX64_RE.match(s):
        raise ValueError(
            f"{label} MUST be an exact 64-char lowercase SHA-256 hex string, got {value!r} (len={len(s)})"
        )
    return s


def _normalize_cid34(cid_hex: str) -> bytes:
    """Accept 68-hex multihash (`1220...`) or 64-hex SHA-256 and return 34-byte multihash."""
    s = str(cid_hex).strip().lower()
    if _HEX68_RE.match(s):
        return bytes.fromhex(s)
    if _HEX64_RE.match(s):
        return b"\x12\x20" + bytes.fromhex(s)
    raise ValueError(
        f"target_cid_hex must be 68-hex multihash or 64-hex SHA-256, got {cid_hex!r}"
    )


def json_sanitize(obj: Any) -> Any:
    """Recursively convert numpy/Path/non-finite values into canonical JSON-safe Python primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_sanitize(v) for v in obj]
    return str(obj)


def _find_cowrie_cli() -> Optional[str]:
    """Locate the native `cowrie` v1.3.1 CLI binary."""
    priority_candidates: List[Path] = [
        Path(sys.executable).parent / "cowrie",
    ]
    cowrie_file = getattr(cowrie, "__file__", None)
    if cowrie_file:
        priority_candidates.append(Path(cowrie_file).resolve().parent / "_bin" / "cowrie")
    priority_candidates.append(Path.home() / ".local" / "bin" / "cowrie")
    for p in priority_candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    found = shutil.which("cowrie")
    if found:
        return found

    fallback_candidates = [
        Path(sys.executable).resolve().parent / "cowrie",
        Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/cowrie-cargo-target")) / "release" / "cowrie",
        Path("/tmp/cowrie-v131-clean-bin/release/cowrie"),
        Path("/tmp/cowrie-tasks-cargo-target/release/cowrie"),
        Path("/tmp/cowrie-cargo-target/release/cowrie"),
        Path("/home/omen/cowrie/target/release/cowrie"),
        Path.home() / ".cargo" / "bin" / "cowrie",
    ]
    for p in fallback_candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def _default_prereg_path() -> Optional[Path]:
    here = Path(__file__).resolve()
    cand = here.parent.parent / "PREREGISTERED_TRAINING.md"
    return cand if cand.is_file() else None


def get_instrument_metadata(prereg_path: Optional[Path] = None) -> Dict[str, Any]:
    """Collect reproducible hardware, software, git, and preregistration metadata."""
    meta: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "glibc_version": platform.libc_ver()[1] or "unknown",
        "cowrie_version": getattr(cowrie, "__version__", "unknown"),
        "cowrie_has_shani": bool(cowrie.has_shani()) if hasattr(cowrie, "has_shani") else False,
    }

    try:
        import wshard

        meta["wshard_version"] = getattr(wshard, "__version__", "unknown")
    except Exception:
        meta["wshard_version"] = "unavailable"

    # Git SHA of repo containing this module (best effort)
    git_sha = "unknown"
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        git_sha = out.decode("utf-8").strip()
    except Exception:
        pass
    meta["git_sha"] = git_sha

    # PyTorch + CUDA + GPU info
    try:
        import torch

        meta["torch_version"] = str(torch.__version__)
        meta["cuda_version"] = str(torch.version.cuda) if torch.version.cuda else "none"
        meta["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            meta["gpu_name"] = str(props.name)
            meta["gpu_vram_gb"] = round(float(props.total_memory) / (1024**3), 2)
            meta["gpu_count"] = int(torch.cuda.device_count())
            meta["gpu_sm"] = f"sm_{props.major}{props.minor}"
        else:
            meta["gpu_name"] = "cpu-only"
            meta["gpu_vram_gb"] = 0.0
            meta["gpu_count"] = 0
            meta["gpu_sm"] = "none"
    except Exception:
        meta["torch_version"] = "unavailable"
        meta["cuda_version"] = "unavailable"
        meta["cuda_available"] = False
        meta["gpu_name"] = "cpu-only"
        meta["gpu_vram_gb"] = 0.0
        meta["gpu_count"] = 0
        meta["gpu_sm"] = "none"

    # NVIDIA driver version (best effort)
    driver_ver = "unknown"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        first = out.decode("utf-8").strip().splitlines()
        if first:
            driver_ver = first[0].strip()
    except Exception:
        pass
    meta["driver_version"] = driver_ver

    # Preregistration SHA-256
    p_path = Path(prereg_path) if prereg_path is not None else _default_prereg_path()
    if p_path is not None and p_path.is_file():
        meta["prereg_path"] = str(p_path)
        meta["prereg_sha256"] = hashlib.sha256(p_path.read_bytes()).hexdigest()
    else:
        meta["prereg_path"] = str(p_path) if p_path is not None else ""
        meta["prereg_sha256"] = ""

    return meta


class CowrieRunLedger:
    """Append-only Cowrie v1.3.1 cryptographic experiment ledger with offline CWRF sealing."""

    def __init__(
        self,
        run_dir: Union[str, Path],
        pipeline: str,
        config: Dict[str, Any],
        *,
        node_id: str = "cowrie-h100",
        tenant_id: str = "wshard-cloud-v02",
        extra_authority: int = 0x02,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = str(pipeline)
        self.node_id = str(node_id)
        self.tenant_id = str(tenant_id)
        self._start_ts = int(time.time())
        self._closed = False
        self._seq_count = 0
        self._approval_counter = 0

        # Deterministic-length ephemeral Ed25519 key hierarchy (root + run signing key)
        self._root_seed_32 = os.urandom(32)
        self._root_pubkey_32 = cowrie.ed25519_pubkey(self._root_seed_32)
        self._signer_seed_32 = os.urandom(32)
        self._signer_pubkey_32 = cowrie.ed25519_pubkey(self._signer_seed_32)
        self._signer_kid = f"kid-{self.pipeline}-{self._start_ts}"
        self.session_id = f"sess-{self.pipeline}-{self._start_ts}"

        # Canonical COWR config commitment
        self.config = json_sanitize(config)
        self.config_frame = cowrie.encode_json(
            self.config,
            authority=int(extra_authority),
            epistemic=cowrie.EPI_OBSERVED,
        )
        vf = cowrie.verify_frame(self.config_frame)
        self.config_cid_bytes: bytes = bytes(vf["cid"])
        self.config_cid_hex: str = self.config_cid_bytes.hex()
        self.config_alpha: str = cowrie.alpha_handle(self.config_cid_bytes)

        # Instrument metadata
        self.instrument = get_instrument_metadata()
        self._prereg_sha64 = (
            self.instrument["prereg_sha256"]
            if _HEX64_RE.match(str(self.instrument.get("prereg_sha256", "")))
            else hashlib.sha256(self.config_frame).hexdigest()
        )

        # Open fresh .cwwal in run_dir
        self.wal_path = self.run_dir / "run.cwwal"
        if self.wal_path.exists():
            self.wal_path.unlink()
        self._wal = cowrie.Wal(str(self.wal_path), recover_torn_tail=True)

        # Append initial run_init record
        self.init_cid_hex = self.log_event(
            "run_init",
            {
                "pipeline": self.pipeline,
                "config_cid": self.config_cid_hex,
                "config_alpha": self.config_alpha,
                "git_sha": self.instrument.get("git_sha", "unknown"),
                "hostname": self.instrument.get("hostname", "unknown"),
                "torch_version": self.instrument.get("torch_version", "unknown"),
                "gpu_name": self.instrument.get("gpu_name", "unknown"),
                "prereg_sha256": self.instrument.get("prereg_sha256", ""),
                "wshard_version": self.instrument.get("wshard_version", "unknown"),
                "cowrie_version": self.instrument.get("cowrie_version", "unknown"),
            },
            authority=int(extra_authority),
            epistemic=cowrie.EPI_OBSERVED,
        )

    def log_event(
        self,
        kind: str,
        payload: Dict[str, Any],
        *,
        authority: int = 0x02,
        epistemic: int = 0x01,
        taint: bool = False,
    ) -> str:
        """Append a canonical COWR frame to `run.cwwal` and return its 68-hex CID."""
        if self._closed:
            raise RuntimeError("CowrieRunLedger is already sealed/closed")
        auth_byte = int(authority) | (cowrie.BIT_TAINTED if taint else 0)
        record = {
            "event": str(kind),
            "pipeline": self.pipeline,
            "seq": self._seq_count,
            "ts_unix": int(time.time()),
            "payload": json_sanitize(payload),
        }
        frame = cowrie.encode_json(record, authority=auth_byte, epistemic=int(epistemic))
        _seq, cid_34 = self._wal.append_frame(frame, fsync=False)
        self._seq_count += 1
        return bytes(cid_34).hex()

    def make_cap_v2_approval(
        self,
        *,
        action: str,
        target_cid_hex: str,
        summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Create a signed `COWRIE_CAP_V2` approval record (`cowrie.approval.v1`)."""
        self._approval_counter += 1
        now = int(time.time())
        target_cid_34 = _normalize_cid34(target_cid_hex)
        clean_args = json_sanitize(summary)
        cap_action = str(action) if str(action) in cowrie.ACTION_CODES else "fs_write"
        tool_name = f"{self.pipeline}.{action}"
        token = cowrie.sign_capability_v2(
            self._signer_seed_32,
            target_cid_34,
            cap_action,
            tool_name,
            clean_args,
            self.node_id,
            self.session_id,
            issued_at_unix=now,
            expiry_unix=now + 120,
            nonce_16=os.urandom(16),
        )
        return {
            "approval_id": f"apr-{self.pipeline}-{self._approval_counter:03d}",
            "request_id": f"req-{self.pipeline}-{self._approval_counter:03d}",
            "decision": "allow",
            "mode": "auto",
            "approver_sub": f"verdict-gate@{self.tenant_id}",
            "policy_version_sha": self._prereg_sha64,
            "justification": f"Automated Verdict Gates v2 sign-off for {tool_name}",
            "decided_at": now,
            "kid": self._signer_kid,
            "token": token,
            "args": clean_args,
        }

    def seal_evidence_bundle(
        self,
        out_path: Union[str, Path],
        *,
        approvals: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Close `.cwwal`, pack 16 KB `CWRF` EvidenceBundle, verify via Python + CLI + 1-byte tamper probe."""
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        if not self._closed:
            self._wal.close()
            self._closed = True

        end_ts = max(int(time.time()), self._start_ts + 1)
        raw_wal = self.wal_path.read_bytes()
        if len(raw_wal) < 32:
            raise RuntimeError(f"WAL file {self.wal_path} is unexpectedly short ({len(raw_wal)} B)")
        head_hash_hex = raw_wal[-32:].hex()

        trust_bundle = evidence.sign_trust_bundle(
            self._root_seed_32,
            {
                "tenant_id": self.tenant_id,
                "revocation_epoch": 1,
                "issued_at": end_ts,
                "keys": [
                    {
                        "kid": self._signer_kid,
                        "pubkey": self._signer_pubkey_32.hex(),
                        "state": "active_sign",
                        "valid_from": self._start_ts - 60,
                        "valid_until": 0,
                        "revoked_at": 0,
                    }
                ],
                "revoked_sessions": [],
                "revoked_nodes": [],
            },
        )
        if not evidence.verify_trust_bundle(trust_bundle, self._root_pubkey_32):
            raise RuntimeError("Self-verification of signed TrustBundle failed")

        seg = evidence.encode_cwwal_segment_record(
            node_id=self.node_id,
            segment_index=0,
            base_seq=0,
            next_seq=self._seq_count,
            head_hash_hex=head_hash_hex,
            raw_wal_bytes=raw_wal,
        )

        approval_list = list(approvals) if approvals else []
        bundle_id = f"bndl-{self.pipeline}-{end_ts}"
        bundle_bytes = evidence.pack_evidence_bundle(
            bundle_id=bundle_id,
            tenant_id=self.tenant_id,
            time_range={"start": self._start_ts - 60, "end": end_ts + 60},
            trust_bundle=trust_bundle,
            cwwal_segments=[seg],
            approvals=approval_list,
            signer_seed_32=self._signer_seed_32,
            signer_kid=self._signer_kid,
            issued_at=end_ts,
            anchor_min_next_seq=self._seq_count,
            anchor_head_hash_hex=head_hash_hex,
        )

        out_p.write_bytes(bundle_bytes)
        root_pubkey_hex = self._root_pubkey_32.hex()
        pubkey_path = out_p.parent / "root_pubkey.hex"
        pubkey_path.write_text(root_pubkey_hex + "\n", encoding="utf-8")

        # 1. Offline verification via Python C-ABI
        merkle_root_bytes = cowrie.verify_shard(bundle_bytes)
        merkle_root_hex = bytes(merkle_root_bytes).hex()
        verify_py = evidence.verify_evidence_bundle(
            bundle_bytes,
            self._root_pubkey_32,
            expected_merkle_root=merkle_root_bytes,
        )
        if not verify_py.get("ok"):
            raise RuntimeError(f"Offline Python verify_evidence_bundle failed: {verify_py}")

        # 2. Offline verification via native `cowrie verify-bundle` CLI
        cowrie_bin = _find_cowrie_cli()
        verify_cli_ok = False
        verify_cli_output: Any = None
        if cowrie_bin is not None:
            proc = subprocess.run(
                [
                    cowrie_bin,
                    "verify-bundle",
                    str(out_p),
                    "--root-key",
                    root_pubkey_hex,
                    "--expected-merkle",
                    merkle_root_hex,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                try:
                    verify_cli_output = json.loads(proc.stdout)
                    verify_cli_ok = bool(verify_cli_output.get("ok", False))
                except json.JSONDecodeError:
                    verify_cli_ok = False
                    verify_cli_output = proc.stdout.strip()
            else:
                verify_cli_output = proc.stderr.strip() or proc.stdout.strip()

        # 3. 1-byte tamper negative control (fail-closed proof)
        tampered = bytearray(bundle_bytes)
        flip_idx = min(len(tampered) - 64, max(64, len(tampered) // 2))
        tampered[flip_idx] ^= 0x01
        tamper_py_rejected = False
        tamper_py_error = ""
        try:
            evidence.verify_evidence_bundle(
                bytes(tampered),
                self._root_pubkey_32,
                expected_merkle_root=merkle_root_bytes,
            )
        except Exception as exc:
            tamper_py_rejected = True
            tamper_py_error = str(exc)

        tamper_cli_rejected: Optional[bool] = None
        if cowrie_bin is not None:
            with tempfile.NamedTemporaryFile(
                dir=str(out_p.parent), prefix=".tamper_probe_", suffix=".cwrf", delete=False
            ) as tf:
                tf.write(tampered)
                tamper_path = Path(tf.name)
            try:
                tproc = subprocess.run(
                    [
                        cowrie_bin,
                        "verify-bundle",
                        str(tamper_path),
                        "--root-key",
                        root_pubkey_hex,
                        "--expected-merkle",
                        merkle_root_hex,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                tamper_cli_rejected = tproc.returncode != 0
            finally:
                tamper_path.unlink(missing_ok=True)

        tamper_rejected = bool(
            tamper_py_rejected and (tamper_cli_rejected is not False)
        )
        if not tamper_rejected:
            raise RuntimeError("1-byte tamper negative control failed to reject mutated CWRF bundle!")

        return {
            "bundle_path": str(out_p),
            "bundle_bytes": len(bundle_bytes),
            "root_pubkey_path": str(pubkey_path),
            "root_pubkey_hex": root_pubkey_hex,
            "merkle_root_hex": merkle_root_hex,
            "verify_python": verify_py,
            "verify_cli_ok": verify_cli_ok,
            "verify_cli_bin": cowrie_bin or "",
            "verify_cli_output": verify_cli_output,
            "tamper_rejected": tamper_rejected,
            "tamper_py_error": tamper_py_error,
            "tamper_cli_rejected": tamper_cli_rejected,
            "wal_records_verified": int(verify_py.get("wal_records_verified", 0)),
            "cap_v2_signatures_verified": int(verify_py.get("cap_v2_signatures_verified", 0)),
        }


def save_episode_statepage(
    cache_dir: Path,
    *,
    model_sha64: str,
    episode_identity_64: str,
    ctx_tokens: int,
    array: np.ndarray,
    runtime_id: str,
) -> Path:
    """Persist a contiguous tensor into a fail-closed 16 KB Cowrie `CWSP` StatePage (`durable=False`)."""
    m_sha = _validate_hex64("model_sha64", model_sha64)
    ep_sha = _validate_hex64("episode_identity_64", episode_identity_64)
    if not runtime_id or len(str(runtime_id)) > 16:
        raise ValueError(
            f"runtime_id must be 1..16 printable ASCII chars (CWSP header limit), got {runtime_id!r} (len={len(str(runtime_id))})"
        )

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    if os.environ.get("COWRIE_REFUSE_OVERLAYFS", "1") != "0":
        detect_fs = None
        try:
            from cowrie import profiles as _cowrie_profiles

            detect_fs = getattr(_cowrie_profiles, "detect_filesystem_type", None)
        except Exception:
            detect_fs = getattr(getattr(cowrie, "profiles", None), "detect_filesystem_type", None)
        if callable(detect_fs):
            fs_type = str(detect_fs(cdir)).strip().lower()
            if fs_type in ("overlay", "overlayfs"):
                raise RuntimeError(
                    f"Refusing to write Cowrie CWSP StatePage on {fs_type!r} filesystem ({cdir}); "
                    "use local NVMe/ext4/tmpfs or set COWRIE_REFUSE_OVERLAYFS=0"
                )
    out_path = cdir / f"{ep_sha}.state.cowrie"

    arr_c = np.ascontiguousarray(array)
    raw_bytes = arr_c.tobytes()
    cowrie.save_statepage(
        str(out_path),
        m_sha,
        ep_sha,
        int(ctx_tokens),
        raw_bytes,
        kv_quant=0,
        ssm_dtype=0,
        runtime_id=str(runtime_id),
        layout_ver=1,
        durable=False,
    )
    return out_path


def load_episode_statepage(
    path: Path,
    *,
    expected_model_sha64: str,
    expected_episode_identity_64: str,
    expected_runtime_id: str,
    dtype: np.dtype,
    shape: Tuple[int, ...],
) -> np.ndarray:
    """Zero-copy verified read of a 16 KB Cowrie `CWSP` StatePage into a NumPy array."""
    m_sha = _validate_hex64("expected_model_sha64", expected_model_sha64)
    ep_sha = _validate_hex64("expected_episode_identity_64", expected_episode_identity_64)
    if not expected_runtime_id or len(str(expected_runtime_id)) > 16:
        raise ValueError(
            f"expected_runtime_id must be 1..16 printable ASCII chars, got {expected_runtime_id!r}"
        )

    np_dt = np.dtype(dtype)
    expected_bytes = int(np.prod(shape)) * np_dt.itemsize
    with cowrie.MappedStatePageView(
        str(path),
        expected_model_sha=m_sha,
        expected_runtime_id=str(expected_runtime_id),
        verify_hash=True,
        expected_doc_cid=ep_sha,
    ) as view:
        if int(view.state_len) != expected_bytes:
            raise ValueError(
                f"StatePage {path} state_len={view.state_len} != expected {expected_bytes} "
                f"for shape={shape}, dtype={np_dt}"
            )
        arr = np.frombuffer(view.buffer, dtype=np_dt).reshape(shape).copy()
    return arr


def probe_statepage_tamper_rejection(
    path: Path,
    *,
    expected_model_sha64: str,
    expected_episode_identity_64: str,
    expected_runtime_id: str,
) -> Dict[str, Any]:
    """Fail-closed negative controls: 1-byte payload flip + episode_identity mismatch + model_sha mismatch."""
    p = Path(path)
    m_sha = _validate_hex64("expected_model_sha64", expected_model_sha64)
    ep_sha = _validate_hex64("expected_episode_identity_64", expected_episode_identity_64)

    raw = p.read_bytes()
    tampered = bytearray(raw)
    # Flip a byte inside the state payload region (after 16 KB header if file > 16 KB, else midpoint)
    flip_pos = 16384 + 17 if len(tampered) > 16400 else max(64, len(tampered) // 2)
    tampered[flip_pos] ^= 0xFF

    payload_tamper_rejected = False
    payload_error = ""
    with tempfile.NamedTemporaryFile(
        dir=str(p.parent), prefix=".cwsp_tamper_", suffix=".state.cowrie", delete=False
    ) as tf:
        tf.write(tampered)
        tmp_path = Path(tf.name)

    try:
        try:
            with cowrie.MappedStatePageView(
                str(tmp_path),
                expected_model_sha=m_sha,
                expected_runtime_id=str(expected_runtime_id),
                verify_hash=True,
                expected_doc_cid=ep_sha,
            ):
                pass
        except cowrie.CowrieError as exc:
            payload_tamper_rejected = True
            payload_error = str(exc)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Flip first nibble of expected_episode_identity_64
    wrong_ep = ("0" if ep_sha[0] != "0" else "1") + ep_sha[1:]
    identity_mismatch_rejected = False
    identity_error = ""
    try:
        with cowrie.MappedStatePageView(
            str(p),
            expected_model_sha=m_sha,
            expected_runtime_id=str(expected_runtime_id),
            verify_hash=True,
            expected_doc_cid=wrong_ep,
        ):
            pass
    except cowrie.CowrieError as exc:
        identity_mismatch_rejected = True
        identity_error = str(exc)

    # Flip first nibble of expected_model_sha64
    wrong_model = ("0" if m_sha[0] != "0" else "1") + m_sha[1:]
    model_mismatch_rejected = False
    model_error = ""
    try:
        with cowrie.MappedStatePageView(
            str(p),
            expected_model_sha=wrong_model,
            expected_runtime_id=str(expected_runtime_id),
            verify_hash=True,
            expected_doc_cid=ep_sha,
        ):
            pass
    except cowrie.CowrieError as exc:
        model_mismatch_rejected = True
        model_error = str(exc)

    return {
        "payload_tamper_rejected": payload_tamper_rejected,
        "identity_mismatch_rejected": identity_mismatch_rejected,
        "model_mismatch_rejected": model_mismatch_rejected,
        "payload_error": payload_error,
        "identity_error": identity_error,
        "model_error": model_error,
    }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_resamples: int = 10000,
    alpha: float = 0.10,
    seed: int = 42,
    mode: str = "diff",
) -> Dict[str, Any]:
    """Compute paired bootstrap confidence interval for `a - b` (`mode='diff'`) or `mean(a)/mean(b)` (`mode='ratio'`)."""
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    if xa.shape != xb.shape:
        raise ValueError(f"Paired arrays must have equal length, got {xa.shape} vs {xb.shape}")
    mask = np.isfinite(xa) & np.isfinite(xb)
    xa = xa[mask]
    xb = xb[mask]
    n = int(len(xa))
    if n == 0:
        raise ValueError("paired_bootstrap_ci received 0 finite paired samples")

    rng = np.random.default_rng(int(seed))
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    # Process in memory-bounded chunks so large N * 10000 never spikes RAM
    chunk = max(1, min(n_resamples, 2000))
    stats = np.empty(n_resamples, dtype=np.float64)
    medians = np.empty(n_resamples, dtype=np.float64)
    diff = xa - xb

    if mode == "diff":
        pos = 0
        while pos < n_resamples:
            k = min(chunk, n_resamples - pos)
            idx = rng.integers(0, n, size=(k, n))
            samples = diff[idx]
            stats[pos : pos + k] = samples.mean(axis=1)
            medians[pos : pos + k] = np.median(samples, axis=1)
            pos += k
        ci_lo, ci_hi = np.percentile(stats, [lo_q, hi_q])
        med_lo, med_hi = np.percentile(medians, [lo_q, hi_q])
        return {
            "mode": "diff",
            "n": n,
            "alpha": float(alpha),
            "ci_level": float(1.0 - alpha),
            "mean_a": float(xa.mean()),
            "mean_b": float(xb.mean()),
            "mean": float(diff.mean()),
            "median": float(np.median(diff)),
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "median_ci_lo": float(med_lo),
            "median_ci_hi": float(med_hi),
            "zero_excluded": bool(ci_lo > 0.0 or ci_hi < 0.0),
        }
    elif mode == "ratio":
        pos = 0
        while pos < n_resamples:
            k = min(chunk, n_resamples - pos)
            idx = rng.integers(0, n, size=(k, n))
            num = xa[idx].mean(axis=1)
            den = xb[idx].mean(axis=1)
            stats[pos : pos + k] = np.where(np.abs(den) > 1e-12, num / den, np.nan)
            pos += k
        finite_stats = stats[np.isfinite(stats)]
        if len(finite_stats) == 0:
            ci_lo, ci_hi = float("nan"), float("nan")
        else:
            ci_lo, ci_hi = np.percentile(finite_stats, [lo_q, hi_q])
        den_pt = float(xb.mean())
        pt_ratio = float(xa.mean() / den_pt) if abs(den_pt) > 1e-12 else float("nan")
        return {
            "mode": "ratio",
            "n": n,
            "alpha": float(alpha),
            "ci_level": float(1.0 - alpha),
            "mean_a": float(xa.mean()),
            "mean_b": float(xb.mean()),
            "mean": pt_ratio,
            "ratio": pt_ratio,
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "one_excluded": bool(
                math.isfinite(ci_lo) and math.isfinite(ci_hi) and (ci_lo > 1.0 or ci_hi < 1.0)
            ),
        }
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'diff' or 'ratio'")
