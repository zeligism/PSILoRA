#!/bin/bash
set -euo pipefail

REPO_ROOT="/home/abdulla.almansoori/projects/OPLoRA"
cd "$REPO_ROOT"
mkdir -p logs output

DRY_RUN=0
SKIP_STEP2_4GPU_DIAG=0

for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=1
            ;;
        --skip-4gpu-diag)
            SKIP_STEP2_4GPU_DIAG=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: bash scripts/submit_rebuttal_todos.sh [--dry-run] [--skip-4gpu-diag]" >&2
            exit 2
            ;;
    esac
done

submit_job() {
    local label="$1"
    shift
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] $label: sbatch --parsable $*" >&2
        echo "DRY_${label}"
    else
        local jid
        jid="$(sbatch --parsable "$@")"
        echo "[SUBMITTED] $label -> JobID $jid (sbatch $*)" >&2
        echo "$jid"
    fi
}

# Note: cscc-gpu-p enforces QOSMaxJobsPerUserLimit=2 running and QOSMaxSubmitJobPerUserLimit=4 total.
# Bundling the 4-GPU Step B1 diagnostics + Step B2 Table 2 benchmark into one 4-GPU job keeps total
# submitted jobs at exactly 4, avoids queuing twice for a 4-GPU node, and runs both on identical GPUs.

# 1) Step B1: 1-GPU crossed diagnostics + trace summary + fast flags (~30-35 min, starts immediately)
JOB_1A="$(submit_job STEP1A slurm/rebuttal_step1a_1gpu_diag.sh)"

# 2) Part A: 1-GPU rank-crossover sweep seq=1024 + seq=256 (~35-45 min, runs in parallel on 2nd free GPU)
JOB_1B="$(submit_job STEP1B slurm/rebuttal_step1b_1gpu_rank_crossover.sh)"

# 3) Step B2.1: 1-GPU 1,000-step WikiText clipping loss gate (~35 min, starts as soon as 1a or 1b finishes)
JOB_4="$(submit_job STEP4 slurm/rebuttal_step4_1gpu_clip_loss_check.sh)"

# 4) Step B1 (4-GPU diag) + Step B2.2 (4-GPU 1,000-step Table 2): single 4-GPU allocation after STEP4
EXPORT_ARGS="ALL"
if [ "$SKIP_STEP2_4GPU_DIAG" -eq 1 ]; then
    EXPORT_ARGS="ALL,SKIP_4GPU_DIAG=1"
fi
JOB_4GPU="$(submit_job STEP_4GPU --export="$EXPORT_ARGS" --dependency="afterok:${JOB_4}" slurm/rebuttal_step4gpu_b1_and_b2.sh)"

cat <<EOF

Submitted Rebuttal TODO Pipeline (4 jobs, matching QOSMaxSubmitJobPerUserLimit=4):
  1. Step B1 (1-GPU diagnostics)          : $JOB_1A
  2. Part A  (1-GPU rank-crossover sweep) : $JOB_1B
  3. Step B2 (1-GPU 1k-step loss gate)    : $JOB_4
  4. Step B1+B2 (4-GPU diag + Table 2)    : $JOB_4GPU (afterok:$JOB_4)

Monitor with:
  squeue -u "\$USER"
  tail -f logs/rebuttal-*.out
  python scripts/collect_rebuttal_results.py
EOF
