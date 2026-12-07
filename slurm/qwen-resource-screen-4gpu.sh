#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:4
#SBATCH --exclude=gpu-05,gpu-51,gpu-56
#SBATCH --time=24:00:00
#SBATCH --job-name=qwen-1.5b-resource-screen-4gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

mkdir -p logs
hostname
nvidia-smi

# Four workload cells x three methods = 12 sequential torchrun invocations.
# --configs may select cells; --dry-run prints commands without creating outputs.
source activate oplora
DATA_DIR="data" HF_HOME="~/.cache/huggingface" HF_DATASETS_CACHE="~/.cache/huggingface/datasets/" \
    python scripts/benchmark_qwen_resource_screen.py "$@"