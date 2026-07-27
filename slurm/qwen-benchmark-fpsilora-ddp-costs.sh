#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:4
#SBATCH --exclude=gpu-05,gpu-51,gpu-56
#SBATCH --time=24:00:00
#SBATCH --job-name=qwen-1.5b-benchmark-fpsilora-ddp-costs
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

mkdir -p logs
hostname
nvidia-smi

source activate oplora
DATA_DIR="data" HF_HOME="~/.cache/huggingface" HF_DATASETS_CACHE="~/.cache/huggingface/datasets/" \
    torchrun --standalone --nproc_per_node 4 \
        scripts/benchmark_f_psilora_ddp_costs.py \
        --warmup-steps 50 \
        --measured-steps 1000 \
        --output-file output/f_psilora_ddp_costs/report.json