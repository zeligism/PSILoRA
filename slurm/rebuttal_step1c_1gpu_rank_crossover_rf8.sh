#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-06,gpu-51,gpu-56
#SBATCH --time=01:30:00
#SBATCH --job-name=rebuttal-step1c-1gpu-rf8-crossover
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# shellcheck disable=SC1091
source "/home/abdulla.almansoori/projects/OPLoRA/slurm/_rebuttal_common.sh"
verify_or_select_idle_gpus 1

echo "=== [Stage 1a] Fixed r_f=8 (bf16_output, matched to Part A): L=1024, r in {8,32,64,128} ==="
for r in 8 32 64 128; do
    python scripts/benchmark_qwen_resources.py \
        --output-root "output/rebuttal_rank_crossover_1gpu_rf8/b1_l1024_r${r}" \
        --model Qwen/Qwen2.5-1.5B \
        --methods f_psilora_rfr_no_grad \
        --resource-accounting \
        --num-gpus 1 \
        --rank "$r" \
        --metric-rank 8 \
        --precondition-frequency 5 \
        --target-modules q_proj,v_proj,up_proj,down_proj \
        --block-size 1024 \
        --global-batch-size 1 \
        --per-device-train-batch-size 1 \
        --warmup-steps 50 \
        --measured-steps 100 \
        --seed 0
done

echo "=== [Stage 1b] Fixed r_f=8 (bf16_output, matched to Part A): L=256, r in {8,32,64,128} ==="
for r in 8 32 64 128; do
    python scripts/benchmark_qwen_resources.py \
        --output-root "output/rebuttal_rank_crossover_1gpu_rf8/b1_l256_r${r}" \
        --model Qwen/Qwen2.5-1.5B \
        --methods f_psilora_rfr_no_grad \
        --resource-accounting \
        --num-gpus 1 \
        --rank "$r" \
        --metric-rank 8 \
        --precondition-frequency 5 \
        --target-modules up_proj,down_proj \
        --block-size 256 \
        --global-batch-size 1 \
        --per-device-train-batch-size 1 \
        --warmup-steps 50 \
        --measured-steps 100 \
        --seed 0
done

python scripts/collect_rebuttal_results.py

echo "=== [Stage 2a] Full Rank-Crossover Table with lora_norm + Fixed r_f=8: L=256, r in {8,32,64,128} ==="
for r in 8 32 64 128; do
    python scripts/benchmark_qwen_resources.py \
        --output-root "output/rebuttal_rank_crossover_1gpu_loranorm_rf8/b1_l256_r${r}" \
        --model Qwen/Qwen2.5-1.5B \
        --methods lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad \
        --psilora-clip-norm-mode lora_norm \
        --adamw-implementation adamw_torch_fused \
        --resource-accounting \
        --num-gpus 1 \
        --rank "$r" \
        --metric-rank 8 \
        --precondition-frequency 5 \
        --target-modules up_proj,down_proj \
        --block-size 256 \
        --global-batch-size 1 \
        --per-device-train-batch-size 1 \
        --warmup-steps 50 \
        --measured-steps 100 \
        --seed 0
done

echo "=== [Stage 2b] Full Rank-Crossover Table with lora_norm + Fixed r_f=8: L=1024, r in {8,32,64,128} ==="
for r in 8 32 64 128; do
    python scripts/benchmark_qwen_resources.py \
        --output-root "output/rebuttal_rank_crossover_1gpu_loranorm_rf8/b1_l1024_r${r}" \
        --model Qwen/Qwen2.5-1.5B \
        --methods lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad \
        --psilora-clip-norm-mode lora_norm \
        --adamw-implementation adamw_torch_fused \
        --resource-accounting \
        --num-gpus 1 \
        --rank "$r" \
        --metric-rank 8 \
        --precondition-frequency 5 \
        --target-modules q_proj,v_proj,up_proj,down_proj \
        --block-size 1024 \
        --global-batch-size 1 \
        --per-device-train-batch-size 1 \
        --warmup-steps 50 \
        --measured-steps 100 \
        --seed 0
done

python scripts/collect_rebuttal_results.py
echo "=== Step 1c (Fixed r_f=8 Rank-Crossover Sweep) Complete ==="
