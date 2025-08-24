#!/usr/bin/env bash

set -euo pipefail

# Experiment configuration
TASK=linear
EXPERIMENT="compare_methods_linear_stochastic"
RUN_CMD="python -m src.run batch_size=10000"  # <--- batch size = full dataset
EXTRA_ARGS="$*"

# Baseline method arguments
LORA_ARGS="method=lora optimizer=sgd lr=0.002"
SVDLORA_ARGS="method=svdlora optimizer=sgd lr=0.1"
FULL_ARGS="method=full optimizer=sgd lr=0.1"
PRECOND_LORA_ARGS="method=lora optimizer=sgd_precond_lora lr=0.1"
OPLORA_1_ARGS="method=lora optimizer=oplora oplora_iters=1 lr=0.1"
OPLORA_2_ARGS="method=lora optimizer=oplora oplora_iters=2 lr=0.1"
OPLORA_8_ARGS="method=lora optimizer=oplora oplora_iters=8 lr=0.1"

# Loops
SEEDS=(0 1 2)
METHODS=(
  "${SVDLORA_ARGS}"
  "${LORA_ARGS}"
  "${FULL_ARGS}"
  "${PRECOND_LORA_ARGS}"
  "${OPLORA_1_ARGS}"
  "${OPLORA_2_ARGS}"
  "${OPLORA_8_ARGS}"
)

# Run experiments
for seed in "${SEEDS[@]}"; do
  for METHOD_ARGS in "${METHODS[@]}"; do
    echo "========================================"
    echo "Running seed=${seed} with method args: ${METHOD_ARGS}"
    CMD="${RUN_CMD} seed=${seed} experiment=${EXPERIMENT} task=${TASK} ${METHOD_ARGS} ${EXTRA_ARGS} continue_training=true"
    echo "+ ${CMD}"
    eval "${CMD}"
    echo "Finished seed=${seed} with method args: ${METHOD_ARGS}"
    echo "----------------------------------------"
  done
done