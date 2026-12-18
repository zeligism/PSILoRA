#!/bin/bash
set -euo pipefail

REPO_ROOT="/home/abdulla.almansoori/projects/OPLoRA"
cd "$REPO_ROOT"
mkdir -p logs

echo "Host: $(hostname)"
echo "Date: $(date -Is)"
echo "Initial SLURM CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi

# Initialize conda deterministically on non-login compute nodes and activate oplora.
if [ -f "/home/abdulla.almansoori/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "/home/abdulla.almansoori/miniconda3/etc/profile.d/conda.sh"
else
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate oplora

# Prefer compute-node fast Lustre HF cache for model weights when writable; fall back to $HOME.
if [ -d "/l/users/$USER" ] && [ -w "/l/users/$USER" ]; then
    export HF_HOME="/l/users/$USER/.cache/huggingface"
else
    export HF_HOME="$HOME/.cache/huggingface"
fi

# Isolate HF_DATASETS_CACHE to node-local /tmp per job to avoid cross-node NFS .arrow mmap SIGBUS.
LOCAL_DS_CACHE="/tmp/${USER}/hf_datasets_${SLURM_JOB_ID:-$$}"
mkdir -p "$LOCAL_DS_CACHE"
if [ -d "$HOME/.cache/huggingface/datasets/wikitext" ] && [ ! -d "$LOCAL_DS_CACHE/wikitext" ]; then
    cp -r "$HOME/.cache/huggingface/datasets/wikitext" "$LOCAL_DS_CACHE/" 2>/dev/null || true
fi
export HF_DATASETS_CACHE="$LOCAL_DS_CACHE"
trap 'rm -rf "$LOCAL_DS_CACHE"' EXIT

export DATA_DIR="data"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

verify_or_select_idle_gpus() {
    local needed="${1:-1}"
    local selected
    selected="$(python - "$needed" "${CUDA_VISIBLE_DEVICES:-}" <<'PY'
import subprocess
import sys
import time

needed = int(sys.argv[1])
assigned_raw = sys.argv[2].strip()
assigned = [int(x) for x in assigned_raw.split(",") if x.strip().isdigit()]

samples = []
for check_idx in range(3):
    if check_idx > 0:
        time.sleep(3.0)
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    snap = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            snap[int(parts[0])] = (float(parts[1]), float(parts[2]))
    samples.append(snap)

all_indices = sorted(samples[0].keys())
idle = [
    idx
    for idx in all_indices
    if all(s[idx][0] < 500.0 and s[idx][1] <= 5.0 for s in samples)
]

if len(assigned) == needed and all(idx in idle for idx in assigned):
    chosen = assigned
elif len(idle) >= needed:
    chosen = idle[:needed]
    sys.stderr.write(
        f"[WARN] Assigned GPUs {assigned} were not idle across 3 checks; "
        f"switching to verified idle GPU(s): {chosen}\n"
    )
else:
    sys.stderr.write(
        f"[ERROR] Needed {needed} idle GPU(s), but only {idle} were idle across 3 checks. "
        f"Snapshots: {samples}\n"
    )
    sys.exit(1)

print(",".join(str(x) for x in chosen))
PY
)"
    export CUDA_VISIBLE_DEVICES="$selected"
    echo "Verified idle CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
}
