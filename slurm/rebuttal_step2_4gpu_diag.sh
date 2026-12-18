#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --exclude=gpu-51,gpu-56
#SBATCH --time=04:00:00
#SBATCH --job-name=rebuttal-step2-4gpu-diag
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# shellcheck disable=SC1091
source "/home/abdulla.almansoori/projects/OPLoRA/slurm/_rebuttal_common.sh"
verify_or_select_idle_gpus 4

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

echo "=== Step 2 (4-GPU Diagnostics) Complete ==="
