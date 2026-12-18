#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-51,gpu-56
#SBATCH --time=04:00:00
#SBATCH --job-name=rebuttal-step1b-1gpu-rank-crossover
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# shellcheck disable=SC1091
source "/home/abdulla.almansoori/projects/OPLoRA/slurm/_rebuttal_common.sh"
verify_or_select_idle_gpus 1

echo "=== [Part A.1] 1-GPU Rank-Crossover Sweep: bs=1, seq=1024, r in {8,32,64,128} ==="
for r in 8 32 64 128; do
    python scripts/benchmark_qwen_resources.py \
        --output-root "output/rebuttal_rank_crossover_1gpu/b1_l1024_r${r}" \
        --model Qwen/Qwen2.5-1.5B \
        --methods lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad \
        --adamw-implementation adamw_torch_fused \
        --resource-accounting \
        --num-gpus 1 \
        --rank "$r" \
        --metric-rank "$r" \
        --precondition-frequency 5 \
        --target-modules q_proj,v_proj,up_proj,down_proj \
        --block-size 1024 \
        --global-batch-size 1 \
        --per-device-train-batch-size 1 \
        --warmup-steps 50 \
        --measured-steps 100 \
        --seed 0
done

if [ "${SKIP_SEQ256:-0}" != "1" ]; then
    echo "=== [Part A.2] 1-GPU Rank-Crossover Sweep: bs=1, seq=256, r in {8,32,64,128} ==="
    for r in 8 32 64 128; do
        python scripts/benchmark_qwen_resources.py \
            --output-root "output/rebuttal_rank_crossover_1gpu/b1_l256_r${r}" \
            --model Qwen/Qwen2.5-1.5B \
            --methods lora_adamw f_psilora_rf0_no_grad \
            --adamw-implementation adamw_torch_fused \
            --resource-accounting \
            --num-gpus 1 \
            --rank "$r" \
            --target-modules up_proj,down_proj \
            --block-size 256 \
            --global-batch-size 1 \
            --per-device-train-batch-size 1 \
            --warmup-steps 50 \
            --measured-steps 100 \
            --seed 0
    done
fi

python scripts/collect_rebuttal_results.py
echo "=== Part A Complete ==="
