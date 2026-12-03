#!/usr/bin/env bash
# Idempotent, crash-resilient H100 cloud training orchestrator for W-SHARD v0.2 & Friends
# Target VM: cowrie-h100 (GCP a3-highgpu-1g, 1x NVIDIA H100 80GB HBM3, 26 vCPUs, 2x375GB local NVMe)
#
# Usage:
#   bash examples/cloud_training/run_all_h100.sh [--out-dir /mnt/nvme/wshard-cloud/run] [--force]
#
# Runs:
#   0. Local NVMe mount (/mnt/nvme RAID0 or single SSD; avoids /tmp overlayfs for Cowrie CWSP)
#   1. Dependency install & verification (wshard[robotics], cowrie-ai==1.3.1 w/ Ubuntu 22.04 Rust MSRV>=1.70 check)
#   2. 1 Hz background nvidia-smi telemetry -> $OUT_DIR/receipts/gpu_telemetry.csv
#   3. Download + Ingest + `wshard qa` for DROID, xvla-soft-fold, and Shofo TikTok
#   4. Example 1 (AC-JEPA), Example 2 (Flow-Matching Policy), Example 3 (VQ-LAM + DCVLM 3-Arm)
#   5. Offline `cowrie verify-bundle` verification & receipt consolidation -> $OUT_DIR/receipts/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

FORCE_RERUN=0
OUT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Tunable scale parameters (defaults match PREREGISTERED_TRAINING.md)
DROID_MAX_EPS="${DROID_MAX_EPS:-3000}"
XVLA_MAX_EPS="${XVLA_MAX_EPS:-500}"
TIKTOK_MAX_VIDS="${TIKTOK_MAX_VIDS:-2500}"
INGEST_WORKERS="${INGEST_WORKERS:-16}"
JEPA_EPOCHS="${JEPA_EPOCHS:-25}"
JEPA_BATCH="${JEPA_BATCH:-256}"
FLOW_STEPS="${FLOW_STEPS:-1500}"
FLOW_BATCH="${FLOW_BATCH:-64}"
FLOW_WORKERS="${FLOW_WORKERS:-8}"
LAM_STEPS="${LAM_STEPS:-2000}"
LAM_BATCH="${LAM_BATCH:-256}"
LAM_MAX_DROID_EPS="${LAM_MAX_DROID_EPS:-600}"
PERSIST_ROOT="${PERSIST_ROOT:-${HOME}/wshard-cloud}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --force)
      FORCE_RERUN=1
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Export PATH with ~/.local/bin, ~/.cargo/bin, and PYTHON_BIN's bin dir at top level
PYTHON_CMD_PATH="$(command -v "${PYTHON_BIN}" 2>/dev/null || echo "${PYTHON_BIN}")"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:$(dirname "${PYTHON_CMD_PATH}"):${PATH}"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" >&2
}

# ============================================================
# Stage 0: Detect & Mount Local NVMe Scratch SSD (/mnt/nvme)
# ============================================================
setup_nvme_scratch() {
  local mount_pt="/mnt/nvme"
  if mountpoint -q "$mount_pt" 2>/dev/null; then
    log "Local NVMe already mounted at $mount_pt"
    sudo chown -R "$(id -u):$(id -g)" "$mount_pt" >&2 2>&1 || true
    printf '%s\n' "$mount_pt"
    return 0
  fi

  # Discover unmounted local NVMe block devices (excluding root boot disk)
  local root_src root_pkname
  root_src="$(findmnt -n -o SOURCE / || true)"
  root_pkname="$(lsblk -no PKNAME "$root_src" 2>/dev/null | head -n1 || true)"

  local nvme_devs=()
  while IFS= read -r dev; do
    [[ -z "$dev" ]] && continue
    local base_name
    base_name="$(basename "$dev")"
    if [[ -n "$root_pkname" && "$base_name" == "$root_pkname" ]]; then
      continue
    fi
    # Skip if already mounted or partitioned
    if lsblk -no MOUNTPOINT "$dev" 2>/dev/null | grep -q '[^[:space:]]'; then
      continue
    fi
    nvme_devs+=("$dev")
  done < <(lsblk -dpno NAME,TYPE 2>/dev/null | awk '$2=="disk" && $1 ~ /nvme/ {print $1}')

  if [[ ${#nvme_devs[@]} -ge 2 ]] && ! command -v mdadm >/dev/null 2>&1; then
    log "Installing mdadm for local NVMe RAID0..."
    (sudo apt-get update -qq && sudo apt-get install -y -qq mdadm) >&2 2>&1 || true
  fi

  if [[ ${#nvme_devs[@]} -ge 2 ]] && command -v mdadm >/dev/null 2>&1; then
    log "Found ${#nvme_devs[@]} unmounted local NVMe SSDs (${nvme_devs[*]}): creating RAID0 /dev/md0 -> $mount_pt"
    sudo mkdir -p "$mount_pt" >&2
    if [[ ! -b /dev/md0 ]]; then
      sudo mdadm --create /dev/md0 --level=0 --raid-devices="${#nvme_devs[@]}" "${nvme_devs[@]}" --run >&2
    fi
    if ! sudo blkid /dev/md0 >/dev/null 2>&1; then
      sudo mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/md0 >&2
    fi
    sudo mount -o discard,defaults,noatime /dev/md0 "$mount_pt" >&2
    sudo chown -R "$(id -u):$(id -g)" "$mount_pt" >&2
    printf '%s\n' "$mount_pt"
    return 0
  elif [[ ${#nvme_devs[@]} -ge 1 ]]; then
    local dev="${nvme_devs[0]}"
    log "Found unmounted local NVMe SSD ($dev): formatting ext4 & mounting at $mount_pt"
    sudo mkdir -p "$mount_pt" >&2
    if ! sudo blkid "$dev" >/dev/null 2>&1; then
      sudo mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "$dev" >&2
    fi
    sudo mount -o discard,defaults,noatime "$dev" "$mount_pt" >&2
    sudo chown -R "$(id -u):$(id -g)" "$mount_pt" >&2
    printf '%s\n' "$mount_pt"
    return 0
  fi

  # Fallback: persistent home directory (NEVER /tmp overlayfs for Cowrie CWSP Profile C!)
  local fallback="${HOME}/wshard-nvme-scratch"
  mkdir -p "$fallback" >&2
  log "No unmounted local NVMe found; using persistent scratch dir: $fallback (avoiding /tmp overlayfs)"
  printf '%s\n' "$fallback"
}

SCRATCH_BASE="$(setup_nvme_scratch)"
SCRATCH_ROOT="${SCRATCH_BASE}/wshard-cloud"
mkdir -p "$SCRATCH_ROOT"/{cwsp,hf_cache,torch_cache,cargo_target}
mkdir -p "$PERSIST_ROOT"/{raw,wpacks,run_outputs}

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="${PERSIST_ROOT}/run_outputs"
fi
RECEIPTS_DIR="${OUT_DIR}/receipts"
mkdir -p "$OUT_DIR" "$RECEIPTS_DIR"

export HF_HOME="${SCRATCH_ROOT}/hf_cache"
export TORCH_HOME="${SCRATCH_ROOT}/torch_cache"
export CARGO_TARGET_DIR="${SCRATCH_ROOT}/cargo_target"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export TOKENIZERS_PARALLELISM="false"

TIMINGS_CSV="${RECEIPTS_DIR}/stage_timings.csv"
if [[ ! -f "$TIMINGS_CSV" ]]; then
  echo "stage,start_utc,end_utc,wall_sec,status" > "$TIMINGS_CSV"
fi

record_timing() {
  local stage="$1" start_iso="$2" end_iso="$3" wall="$4" status="$5"
  echo "${stage},${start_iso},${end_iso},${wall},${status}" >> "$TIMINGS_CSV"
}

run_stage() {
  local stage="$1"
  shift
  local start_iso start_s end_iso end_s wall rc
  start_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  start_s="$(date +%s)"
  log ">>> START STAGE: ${stage}"
  set +e
  ( set -euo pipefail; "$@" )
  rc=$?
  set -e
  end_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  end_s="$(date +%s)"
  wall=$((end_s - start_s))
  if [[ $rc -eq 0 ]]; then
    record_timing "$stage" "$start_iso" "$end_iso" "$wall" "OK"
    log "<<< END STAGE: ${stage} (OK, ${wall}s)"
  else
    record_timing "$stage" "$start_iso" "$end_iso" "$wall" "FAIL(${rc})"
    log "<<< END STAGE: ${stage} (FAIL rc=${rc}, ${wall}s)"
    return "$rc"
  fi
}

# ============================================================
# Stage 1: Install & Verify Dependencies (wshard + cowrie-ai==1.3.1)
# ============================================================
install_dependencies() {
  log "Python: $("${PYTHON_BIN}" --version)"
  if ! command -v cc >/dev/null 2>&1 || ! command -v mdadm >/dev/null 2>&1; then
    log "Installing build-essential and mdadm via apt-get..."
    sudo apt-get update -qq >&2 && sudo apt-get install -y -qq build-essential mdadm >&2
  fi
  "${PYTHON_BIN}" -m pip install --upgrade --quiet pip wheel setuptools

  # Install wshard[robotics] from repo
  log "Installing wshard[robotics] from ${REPO_ROOT}/py..."
  "${PYTHON_BIN}" -m pip install --no-cache-dir --quiet -e "${REPO_ROOT}/py[robotics]"

  # Install ML & data stack
  log "Installing timm, huggingface_hub, pyarrow, scipy, scikit-learn, av..."
  "${PYTHON_BIN}" -m pip install --no-cache-dir --quiet \
    timm huggingface_hub pyarrow scipy scikit-learn av zstandard xxhash

  # Install exact cowrie-ai==1.3.1 with Ubuntu 22.04 glibc < 2.39 & Rust MSRV >= 1.70 check
  if ! "${PYTHON_BIN}" -c "import cowrie; assert cowrie.__version__ == '1.3.1'" >/dev/null 2>&1; then
    log "Installing cowrie-ai==1.3.1..."
    if ! "${PYTHON_BIN}" -c "import platform, sys; v=tuple(map(int, platform.libc_ver()[1].split('.'))) if platform.libc_ver()[1] else (0,0); print('glibc:', v); sys.exit(0 if v >= (2,39) else 1)"; then
      export PATH="${HOME}/.cargo/bin:${PATH}"
      if ! command -v cargo >/dev/null 2>&1 || ! rustc --version | awk '{split($2,a,"."); exit !(a[1]>1 || (a[1]==1 && a[2]>=70))}'; then
        log "glibc < 2.39 and rustc < 1.70 (or missing): installing minimal rustup toolchain..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
        export PATH="${HOME}/.cargo/bin:${PATH}"
      fi
      log "Rust ready: $(rustc --version)"
    fi
    CARGO_TARGET_DIR="${SCRATCH_ROOT}/cargo_target" "${PYTHON_BIN}" -m pip install --no-cache-dir cowrie-ai==1.3.1
  fi

  # Smoke-verify cowrie + wshard + CUDA
  command -v cowrie >/dev/null 2>&1 && cowrie --version || true
  "${PYTHON_BIN}" -c "
import cowrie, wshard, torch, json
assert cowrie.__version__ == '1.3.1', f'Expected cowrie 1.3.1, got {cowrie.__version__}'
print('Verified:', json.dumps({
  'cowrie': cowrie.__version__,
  'shani': cowrie.has_shani(),
  'wshard': getattr(wshard, '__version__', '0.2.0'),
  'torch': torch.__version__,
  'cuda': torch.cuda.is_available(),
  'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
}))
"
}

run_stage "01_install_deps" install_dependencies

# ============================================================
# Background 1 Hz nvidia-smi Telemetry Sampler
# ============================================================
GPU_TELEM_PID=""
cleanup() {
  if [[ -n "$GPU_TELEM_PID" ]] && kill -0 "$GPU_TELEM_PID" 2>/dev/null; then
    kill "$GPU_TELEM_PID" 2>/dev/null || true
    wait "$GPU_TELEM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if command -v nvidia-smi >/dev/null 2>&1; then
  log "Starting 1 Hz nvidia-smi telemetry -> ${RECEIPTS_DIR}/gpu_telemetry.csv"
  nvidia-smi \
    --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.sm \
    --format=csv,nounits -l 1 > "${RECEIPTS_DIR}/gpu_telemetry.csv" &
  GPU_TELEM_PID=$!
fi

# ============================================================
# Stage 2: Download + Ingest + `wshard qa` (All 3 Corpora)
# Persistent storage ($PERSIST_ROOT) survives GCP SPOT preemption;
# ephemeral CWSP StatePages & Cargo target live on local NVMe ($SCRATCH_ROOT).
# ============================================================
DROID_DIR="${PERSIST_ROOT}/wpacks/droid"
XVLA_DIR="${PERSIST_ROOT}/wpacks/xvla_soft_fold"
TIKTOK_DIR="${PERSIST_ROOT}/wpacks/tiktok"
mkdir -p "$DROID_DIR" "$XVLA_DIR" "$TIKTOK_DIR"

ingest_droid() {
  if [[ -f "${DROID_DIR}/droid.wpack" && -f "${DROID_DIR}/ingest_receipt.json" && "$FORCE_RERUN" -eq 0 ]]; then
    log "Reusing existing ${DROID_DIR}/droid.wpack"
    return 0
  fi
  PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" -c "
import json
from pathlib import Path
from common.lerobot_v3_ingest import ingest_droid_slice
rec = ingest_droid_slice(
    Path('${PERSIST_ROOT}/raw/droid'),
    Path('${DROID_DIR}'),
    max_episodes=${DROID_MAX_EPS},
    cams=('exterior_1_left', 'wrist_left'),
    gop_size=30, crf=23, preset='veryfast', workers=${INGEST_WORKERS},
)
Path('${DROID_DIR}/ingest_receipt.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
print('DROID ingest OK:', rec.get('num_episodes'), 'eps ->', rec.get('pack_path'))
"
}

ingest_xvla() {
  if [[ -f "${XVLA_DIR}/xvla_soft_fold.wpack" && -f "${XVLA_DIR}/ingest_receipt.json" && "$FORCE_RERUN" -eq 0 ]]; then
    log "Reusing existing ${XVLA_DIR}/xvla_soft_fold.wpack"
    return 0
  fi
  PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" -c "
import json
from pathlib import Path
from common.lerobot_v3_ingest import ingest_xvla_soft_fold_slice
rec = ingest_xvla_soft_fold_slice(
    Path('${PERSIST_ROOT}/raw/xvla_soft_fold'),
    Path('${XVLA_DIR}'),
    max_episodes=${XVLA_MAX_EPS},
    cams=('cam_high', 'cam_left_wrist', 'cam_right_wrist'),
    gop_size=10, crf=23, preset='veryfast', workers=${INGEST_WORKERS},
)
Path('${XVLA_DIR}/ingest_receipt.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
print('XVLA ingest OK:', rec.get('num_episodes'), 'eps ->', rec.get('pack_path'))
"
}

ingest_tiktok() {
  if [[ -f "${TIKTOK_DIR}/tiktok.wpack" && -f "${TIKTOK_DIR}/ingest_receipt.json" && "$FORCE_RERUN" -eq 0 ]]; then
    log "Reusing existing ${TIKTOK_DIR}/tiktok.wpack"
    return 0
  fi
  PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" -c "
import json
from pathlib import Path
from common.lerobot_v3_ingest import ingest_tiktok_videos
rec = ingest_tiktok_videos(
    Path('${PERSIST_ROOT}/raw/tiktok'),
    Path('${TIKTOK_DIR}'),
    max_videos=${TIKTOK_MAX_VIDS},
    target_hw=(224, 224), target_fps=10.0, max_frames=150,
    gop_size=30, crf=23, preset='veryfast', workers=${INGEST_WORKERS},
)
Path('${TIKTOK_DIR}/ingest_receipt.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
print('TikTok ingest OK:', rec.get('num_episodes'), 'eps ->', rec.get('pack_path'))
"
}

run_stage "02a_ingest_droid" ingest_droid
run_stage "02b_ingest_xvla_soft_fold" ingest_xvla
run_stage "02c_ingest_tiktok" ingest_tiktok

# Helper to resolve cowrie CLI binary (handles venv symlinks, wheel _bin, and ~/.local/bin)
resolve_cowrie_bin() {
  local py_dir
  py_dir="$(dirname "${PYTHON_CMD_PATH}")"
  if [[ -x "${py_dir}/cowrie" ]]; then
    printf '%s\n' "${py_dir}/cowrie"
    return 0
  fi
  local pkg_bin
  pkg_bin="$("${PYTHON_BIN}" -c "import cowrie, pathlib; p=pathlib.Path(cowrie.__file__).resolve().parent/'_bin'/'cowrie'; print(p if p.is_file() else '')" 2>/dev/null || true)"
  if [[ -n "$pkg_bin" && -x "$pkg_bin" ]]; then
    printf '%s\n' "$pkg_bin"
    return 0
  fi
  if [[ -x "${HOME}/.local/bin/cowrie" ]]; then
    printf '%s\n' "${HOME}/.local/bin/cowrie"
    return 0
  fi
  if command -v cowrie >/dev/null 2>&1; then
    command -v cowrie
    return 0
  fi
  return 1
}

# Helper to verify CWRF bundle offline via native `cowrie verify-bundle` CLI
verify_cwrf_cli() {
  local bundle="$1"
  local pubkey="$2"
  local merkle="$3"
  local out_json="$4"
  local cowrie_bin
  cowrie_bin="$(resolve_cowrie_bin)" || {
    log "ERROR: native cowrie CLI binary not found!"
    return 1
  }
  log "Running offline CLI check: ${cowrie_bin} verify-bundle ${bundle}"
  "${cowrie_bin}" verify-bundle "$bundle" --root-key "$pubkey" --expected-merkle "$merkle" | tee "$out_json"
}

# ============================================================
# Stage 3: Example 1 — Action-Conditioned Visual JEPA (DROID)
# ============================================================
EX1_OUT="${OUT_DIR}/01_ac_jepa"
run_ex1() {
  if [[ -f "${EX1_OUT}/receipt_ac_jepa.json" && "$FORCE_RERUN" -eq 0 ]]; then
    log "Reusing existing ${EX1_OUT}/receipt_ac_jepa.json"
    return 0
  fi
  local extra_qa=()
  [[ -f "${DROID_DIR}/quarantine.json" ]] && extra_qa+=(--quarantine-json "${DROID_DIR}/quarantine.json")
  "${PYTHON_BIN}" "${SCRIPT_DIR}/01_ac_jepa/train_ac_jepa.py" \
    --pack-path "${DROID_DIR}/droid.wpack" \
    --out-dir "${EX1_OUT}" \
    --cwsp-dir "${SCRATCH_ROOT}/cwsp/ac_jepa" \
    --epochs "${JEPA_EPOCHS}" \
    --batch-size "${JEPA_BATCH}" \
    --device cuda \
    --bf16 \
    "${extra_qa[@]}"
}
run_stage "03_train_ac_jepa" run_ex1

# ============================================================
# Stage 4: Example 2 — Flow-Matching Action-Chunking Policy (XVLA)
# ============================================================
EX2_OUT="${OUT_DIR}/02_flow_policy"
run_ex2() {
  if [[ -f "${EX2_OUT}/receipt_flow_policy.json" && "$FORCE_RERUN" -eq 0 ]]; then
    log "Reusing existing ${EX2_OUT}/receipt_flow_policy.json"
    return 0
  fi
  local extra_qa=()
  [[ -f "${XVLA_DIR}/qa.json" ]] && extra_qa+=(--qa-json "${XVLA_DIR}/qa.json")
  [[ -f "${XVLA_DIR}/quarantine.json" ]] && extra_qa+=(--quarantine-json "${XVLA_DIR}/quarantine.json")
  "${PYTHON_BIN}" "${SCRIPT_DIR}/02_flow_policy/train_flow_policy.py" \
    --pack-path "${XVLA_DIR}/xvla_soft_fold.wpack" \
    --out-dir "${EX2_OUT}" \
    --steps "${FLOW_STEPS}" \
    --batch-size "${FLOW_BATCH}" \
    --chunk-horizon 16 \
    --device cuda \
    --bf16 \
    --num-workers "${FLOW_WORKERS}" \
    "${extra_qa[@]}"
}
run_stage "04_train_flow_policy" run_ex2

# ============================================================
# Stage 5: Example 3 — VQ-LAM + DataComp-VLM 3-Arm (TikTok + DROID)
# ============================================================
EX3_OUT="${OUT_DIR}/03_vq_lam"
run_ex3() {
  if [[ -f "${EX3_OUT}/receipt_vq_lam.json" && "$FORCE_RERUN" -eq 0 ]]; then
    log "Reusing existing ${EX3_OUT}/receipt_vq_lam.json"
    return 0
  fi
  local extra_qa=()
  [[ -f "${TIKTOK_DIR}/qa.json" ]] && extra_qa+=(--tiktok-qa-json "${TIKTOK_DIR}/qa.json")
  [[ -f "${TIKTOK_DIR}/quarantine.json" ]] && extra_qa+=(--tiktok-quarantine-json "${TIKTOK_DIR}/quarantine.json")
  [[ -f "${DROID_DIR}/quarantine.json" ]] && extra_qa+=(--droid-quarantine-json "${DROID_DIR}/quarantine.json")
  "${PYTHON_BIN}" "${SCRIPT_DIR}/03_vq_lam/train_vq_lam.py" \
    --tiktok-pack "${TIKTOK_DIR}/tiktok.wpack" \
    --droid-pack "${DROID_DIR}/droid.wpack" \
    --out-dir "${EX3_OUT}" \
    --statepage-dir "${SCRATCH_ROOT}/cwsp/vq_lam" \
    --steps "${LAM_STEPS}" \
    --batch-size "${LAM_BATCH}" \
    --num-codes 64 \
    --max-droid-eps "${LAM_MAX_DROID_EPS}" \
    --device cuda \
    --bf16 \
    "${extra_qa[@]}"
}
run_stage "05_train_vq_lam" run_ex3

# ============================================================
# Stage 6: Offline `cowrie verify-bundle` Audit & Receipt Collection
# ============================================================
collect_receipts() {
  mkdir -p "${RECEIPTS_DIR}"/{ingest,bundles,overlays_sample}

  # Copy ingest receipts & QA artifacts
  for d in droid xvla_soft_fold tiktok; do
    mkdir -p "${RECEIPTS_DIR}/ingest/${d}"
    for f in ingest_receipt.json qa.json quarantine.json qa.md; do
      [[ -f "${PERSIST_ROOT}/wpacks/${d}/${f}" ]] && cp -f "${PERSIST_ROOT}/wpacks/${d}/${f}" "${RECEIPTS_DIR}/ingest/${d}/"
    done
  done

  # Copy pipeline receipts, CWRF evidence bundles, pubkeys, and run fail-closed offline CLI verification
  for item in \
    "01_ac_jepa:receipt_ac_jepa.json:jepa_evidence.cwrf" \
    "02_flow_policy:receipt_flow_policy.json:flow_policy_evidence.cwrf" \
    "03_vq_lam:receipt_vq_lam.json:lam_evidence.cwrf"; do
    IFS=':' read -r sub rec_name cwrf_name <<< "$item"
    local src_dir="${OUT_DIR}/${sub}"
    if [[ ! -f "${src_dir}/${rec_name}" ]]; then
      log "ERROR: Missing receipt ${src_dir}/${rec_name}"
      return 1
    fi
    cp -f "${src_dir}/${rec_name}" "${RECEIPTS_DIR}/${rec_name}"

    if [[ ! -f "${src_dir}/${cwrf_name}" ]]; then
      log "ERROR: Missing CWRF bundle ${src_dir}/${cwrf_name}"
      return 1
    fi
    cp -f "${src_dir}/${cwrf_name}" "${RECEIPTS_DIR}/bundles/${cwrf_name}"
    [[ -f "${src_dir}/root_pubkey.hex" ]] && cp -f "${src_dir}/root_pubkey.hex" "${RECEIPTS_DIR}/bundles/${sub}_root_pubkey.hex"

    local merkle_hex pub_hex
    merkle_hex="$("${PYTHON_BIN}" -c "import json; r=json.load(open('${src_dir}/${rec_name}')); print(r.get('artifacts',{}).get('cwrf_merkle_root',''))")"
    pub_hex="$("${PYTHON_BIN}" -c "import json; r=json.load(open('${src_dir}/${rec_name}')); a=r.get('artifacts',{}); print(a.get('root_pubkey_hex') or a.get('cwrf_root_pubkey_hex',''))")"
    if [[ -z "$merkle_hex" || -z "$pub_hex" ]]; then
      log "ERROR: Missing cwrf_merkle_root or root_pubkey_hex for ${sub}"
      return 1
    fi
    verify_cwrf_cli "${src_dir}/${cwrf_name}" "$pub_hex" "$merkle_hex" "${RECEIPTS_DIR}/bundles/${sub}_verify_bundle.json" || return 1

    # Copy up to 2 sample derived overlays per pipeline for Browser Viewer inspection
    if [[ -d "${src_dir}/overlays" ]]; then
      mkdir -p "${RECEIPTS_DIR}/overlays_sample/${sub}"
      find "${src_dir}/overlays" -name "*.overlay.wshard" | head -n 2 | while read -r ovf; do
        cp -f "$ovf" "${RECEIPTS_DIR}/overlays_sample/${sub}/"
      done
    fi
  done

  log "All receipts consolidated and verified into: ${RECEIPTS_DIR}"
  ls -lh "${RECEIPTS_DIR}" "${RECEIPTS_DIR}/bundles"
}

run_stage "06_verify_and_collect_receipts" collect_receipts

log "ALL STAGES COMPLETE. Receipts ready at: ${RECEIPTS_DIR}"
log "REMINDER: Sync ${RECEIPTS_DIR} back to local repo and STOP cowrie-h100 immediately!"
