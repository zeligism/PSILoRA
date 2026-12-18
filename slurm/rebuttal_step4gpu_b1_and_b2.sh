#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --exclude=gpu-51,gpu-56
#SBATCH --time=10:00:00
#SBATCH --job-name=rebuttal-4gpu-b1-and-b2
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Combined 4-GPU job to stay within cscc-gpu-qos QOSMaxSubmitJobPerUserLimit=4
# and avoid queuing twice for a 4-GPU node, while matching Step B1 & Step B2 on identical hardware.

# shellcheck disable=SC1091
source "/home/abdulla.almansoori/projects/OPLoRA/slurm/_rebuttal_common.sh"
verify_or_select_idle_gpus 4

if [ "${SKIP_4GPU_DIAG:-0}" != "1" ]; then
    echo "=== [Step B1.4] 4-GPU Collective Cost Microbenchmark ==="
    torchrun --standalone --nproc_per_node 4 \
        scripts/benchmark_f_psilora_ddp_costs.py \
        --warmup-steps 50 \
        --measured-steps 500 \
        --output-file output/rebuttal_f_psilora_ddp_costs/report.json

    echo "=== [Step B1.5] 4-GPU DDP Reference Diagnostics (unpacked all_reduce reference) ==="
    python scripts/benchmark_qwen_f_psilora_ddp_diagnostics.py \
        --output-root output/rebuttal_qwen_4gpu_diag \
        --num-gpus 4 \
        --warmup-steps 50 \
        --measured-steps 200 \
        --trace-steps 5 \
        --psilora-metric-comm-mode all_reduce

    python scripts/summarize_qwen_f_psilora_traces.py \
        --output-root output/rebuttal_qwen_4gpu_diag \
        --rank 0
fi

SELECTED_FILE="output/rebuttal_qwen_1gpu_clip_loss_check/selected_clip_mode.txt"
if [ -n "${CLIP_MODE:-}" ]; then
    EFFECTIVE_CLIP_MODE="$CLIP_MODE"
elif [ -f "$SELECTED_FILE" ]; then
    EFFECTIVE_CLIP_MODE="$(tr -d '[:space:]' < "$SELECTED_FILE")"
else
    EFFECTIVE_CLIP_MODE="lora_norm"
fi

OUT_ROOT="${OUT_ROOT:-output/rebuttal_qwen_resource_comparison_4gpu}"
echo "=== [Step B2.2] 4-GPU 1,000-Step Qwen Benchmark (packed DDP + clip_norm_mode=${EFFECTIVE_CLIP_MODE}) ==="

# Stage 1 (~1 hr): run LoRA+AdamW reference + all F-PSILoRA methods first so core Table 2 numbers land early.
python scripts/benchmark_qwen_resources.py \
    --output-root "$OUT_ROOT" \
    --methods lora_adamw f_psilora_rf0 f_psilora_rf0_no_grad f_psilora_rfr f_psilora_rfr_no_grad \
    --psilora-clip-norm-mode "$EFFECTIVE_CLIP_MODE" \
    --resource-accounting \
    --num-gpus 4 \
    --warmup-steps 50 \
    --measured-steps 1000 \
    --global-batch-size 32 \
    --per-device-train-batch-size 8 \
    --seed 0

# Stage 2 (~1.2 hr): run remaining Table 2 baselines on the same 4-GPU allocation (skips Stage 1 methods).
if [ "${CORE_ONLY:-0}" != "1" ]; then
    python scripts/benchmark_qwen_resources.py \
        --output-root "$OUT_ROOT" \
        --psilora-clip-norm-mode "$EFFECTIVE_CLIP_MODE" \
        --resource-accounting \
        --num-gpus 4 \
        --warmup-steps 50 \
        --measured-steps 1000 \
        --global-batch-size 32 \
        --per-device-train-batch-size 8 \
        --seed 0
fi

python scripts/collect_rebuttal_results.py
echo "=== Combined 4-GPU Step B1 + Step B2 Complete ==="
