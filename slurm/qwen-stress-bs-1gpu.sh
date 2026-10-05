#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-05,gpu-51,gpu-56
#SBATCH --time=24:00:00
#SBATCH --job-name=qwen-1.5b-benchmark-1gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

mkdir -p logs
hostname
nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source activate oplora
BS=16
DATA_DIR="data" HF_HOME="~/.cache/huggingface" HF_DATASETS_CACHE="~/.cache/huggingface/datasets/" \
    python scripts/benchmark_qwen_resources.py \
        --output-root "output/qwen_resource_comparison_stress_bs${BS}" \
        --num-gpus 1 \
        --warmup-steps 50 \
        --measured-steps 50 \
        --global-batch-size "${BS}" \
        --per-device-train-batch-size "${BS}"