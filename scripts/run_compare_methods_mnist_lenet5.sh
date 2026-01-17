#!/usr/bin/env bash
# Train on MNIST dataset with LeNet-5
export CUDA_VISIBLE_DEVICES=3
set -euo pipefail

# Experiment configuration
TASK=mnist_lenet5
EXPERIMENT="compare_methods_mnist_lenet5"
RUN_CMD="python -m src.run"
EXTRA_ARGS="$*"

# Baseline method arguments
SVDLORA_ARGS="method=svdlora optimizer=sgd lr=0.01"
FULL_SGD_ARGS="method=full optimizer=sgd lr=0.05"
FULL_ADAM_ARGS="method=full optimizer=adamw lr=0.001"
LORA_SGD_ARGS="method=lora optimizer=sgd lr=0.01" #lr=0.002
LORA_ADAM_ARGS="method=lora optimizer=adamw lr=0.001"
PRECOND_LORA_SGD_ARGS="method=lora optimizer=sgd_precond_lora lr=0.01" #lr=0.02
PRECOND_LORA_ADAM_ARGS="method=lora optimizer=adamw_precond_lora lr=0.02"
OPLORA_1_ARGS="method=lora optimizer=oplora oplora_iters=1 lr=0.02"
OPLORA_2_ARGS="method=lora optimizer=oplora oplora_iters=2 lr=0.02"
OPLORA_8_ARGS="method=lora optimizer=oplora oplora_iters=8 lr=0.02"
OPLORA_PROJ_1_ARGS="method=lora optimizer=oplora_proj oplora_iters=1 lr=0.02"
OPLORA_PROJ_2_ARGS="method=lora optimizer=oplora_proj oplora_iters=2 lr=0.02"
OPLORA_PROJ_8_ARGS="method=lora optimizer=oplora_proj oplora_iters=8 lr=0.02"
SCALED_OPLORA_1_ARGS="method=lora optimizer=scaled_oplora oplora_iters=1"
SCALED_OPLORA_2_ARGS="method=lora optimizer=scaled_oplora oplora_iters=2"
SCALED_OPLORA_8_ARGS="method=lora optimizer=scaled_oplora oplora_iters=8"

# Loops
SEEDS=(0) #(0 1 2)
DAMPINGs=(10.0 1.0 0.5 0.2 0.1 0.05 0.01) #(1.0 0.1 0.01 0.001) #(10.0 1.0 0.1) # 10.0 
LRs=(0.5 0.2 0.1 0.05 0.02 0.01 0.005 0.001) #(0.5 0.2 0.1 0.05 0.02 0.01 0.005 0.001) #0.02 0.01(0.5 0.2 0.1 0.05 0.02 0.01 0.005) #(1.0 0.5 0.2 0.1 0.05 0.02) #   
METHODS=(
#  "${SVDLORA_ARGS}"
#  "${FULL_SGD_ARGS}"
#  "${FULL_ADAM_ARGS}"
#  "${LORA_SGD_ARGS}"
#  "${LORA_ADAM_ARGS}"
#  "${PRECOND_LORA_SGD_ARGS}"
#  "${PRECOND_LORA_ADAM_ARGS}"
#  "${OPLORA_1_ARGS}"
#  "${OPLORA_2_ARGS}"
#  "${OPLORA_8_ARGS}"
#  "${OPLORA_PROJ_1_ARGS}"
#  "${OPLORA_PROJ_2_ARGS}"
#  "${OPLORA_PROJ_8_ARGS}"
  "${SCALED_OPLORA_1_ARGS}"
  "${SCALED_OPLORA_2_ARGS}"
  "${SCALED_OPLORA_8_ARGS}"  
)

# Run experiments
#for seed in "${SEEDS[@]}"; do
#  for METHOD_ARGS in "${METHODS[@]}"; do
#    echo "========================================"
#    echo "Running seed=${seed} with method args: ${METHOD_ARGS}"
#    CMD="${RUN_CMD} seed=${seed} experiment=${EXPERIMENT} task=${TASK} ${METHOD_ARGS} ${EXTRA_ARGS} continue_training=true"
#    echo "+ ${CMD}"
#    eval "${CMD}"
#    echo "Finished seed=${seed} with method args: ${METHOD_ARGS}"
#    echo "----------------------------------------"
#  done
#done

for seed in "${SEEDS[@]}"; do
  for METHOD_ARGS in "${METHODS[@]}"; do
    for damping in "${DAMPINGs[@]}"; do
      for lr in "${LRs[@]}"; do
        echo "========================================"
        echo "Running seed=${seed} with method args: ${METHOD_ARGS}"
        CMD="${RUN_CMD} seed=${seed} experiment=${EXPERIMENT} task=${TASK} ${METHOD_ARGS} lr=${lr} oplora_damping=${damping} oplora_betas.0=0.0 oplora_betas.1=0.9 other_parameters_adam=false ${EXTRA_ARGS} continue_training=true" #   two_level_kfac=true       oplora_betas.0=0.0 oplora_betas.1=0.9
        echo "+ ${CMD}"
        eval "${CMD}"
        echo "Finished seed=${seed} with method args: ${METHOD_ARGS}"
        echo "----------------------------------------"
      done
    done
  done
done