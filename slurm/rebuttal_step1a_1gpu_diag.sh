#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-51,gpu-56
#SBATCH --time=04:00:00
#SBATCH --job-name=rebuttal-step1a-1gpu-diag
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# shellcheck disable=SC1091
source "/home/abdulla.almansoori/projects/OPLoRA/slurm/_rebuttal_common.sh"
verify_or_select_idle_gpus 1

echo "=== [Step B1.1] 1-GPU Crossed Diagnostic Matrix (200 measured steps, trace_steps=5) ==="
python scripts/benchmark_qwen_f_psilora_ddp_diagnostics.py \
    --output-root output/rebuttal_qwen_1gpu_diag \
    --cases \
        lora_adamw_reference \
        f_psilora_rf0_reference \
        f_psilora_rf0_no_clip \
        f_psilora_rf0_compiled_reference \
        f_psilora_rf0_compiled_no_clip \
        f_psilora_rfr_reference \
    --num-gpus 1 \
    --warmup-steps 50 \
    --measured-steps 200 \
    --trace-steps 5

echo "=== [Step B1.2] Summarizing 1-GPU Traces + clip_active ==="
python scripts/summarize_qwen_f_psilora_traces.py \
    --output-root output/rebuttal_qwen_1gpu_diag \
    --rank 0

echo "=== [Step B1.3] 1-GPU Single-Packet Clipping + no_grad Fast Flags ==="
python scripts/benchmark_qwen_resources.py \
    --output-root output/rebuttal_qwen_1gpu_fast_flags \
    --methods f_psilora_rf0_no_grad f_psilora_rf0_compiled_no_grad \
    --clip-norm-candidate vector_norm \
    --resource-accounting \
    --num-gpus 1 \
    --rank 8 \
    --block-size 1024 \
    --global-batch-size 32 \
    --per-device-train-batch-size 8 \
    --warmup-steps 50 \
    --measured-steps 200 \
    --seed 0

echo "=== Step 1a Complete ==="
