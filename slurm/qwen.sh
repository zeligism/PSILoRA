#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --job-name=qwen-1.5b-lora-compare
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

mkdir -p logs
hostname
nvidia-smi

source activate oplora
DATA_DIR="data" HF_HOME="~/.cache/huggingface" HF_DATASETS_CACHE="~/.cache/huggingface/datasets/" MAX_STEPS=1000 EVAL_STEPS=200 \
    bash scripts/run_compare_methods_wikitext_qwen_1_5b.sh