#!/bin/bash

# Environment setup
export TOKENIZERS_PARALLELISM=false
# export CUDA_VISIBLE_DEVICES=0

# Experiment configuration
task=mnli
exp_name=roberta_sgd_lora_$task
lr=1e-2
momentum=0.9
output_dir="output/$exp_name/lr=${lr}_momentum=${momentum}"

# Execute command
python src/run_glue.py \
  --model_name_or_path roberta-base \
  --task_name $task \
  --target_modules "query, value" \
  --do_train \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 128 \
  --max_seq_length 128 \
  --eval_steps 500 \
  --save_steps 500 \
  --logging_steps 10 \
  --num_train_epochs 3 \
  --optim sgd \
  --learning_rate $lr \
  --momentum $momentum \
  --bf16 \
  --lr_scheduler_type "linear" \
  --use_lora \
  --lora_rank 8 \
  --lora_alpha 8 \
  --max_grad_norm 1.0 \
  --output_dir $output_dir \
  --logging_dir "${output_dir}/logs/" \
  --eval_strategy steps \
  --save_strategy steps \
  --report_to tensorboard \
  --overwrite_output_dir \
  --ignore_mismatched_sizes \
  --save_total_limit 1