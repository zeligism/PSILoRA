#!/bin/bash

# Environment setup
export TOKENIZERS_PARALLELISM=false

# Experiment configuration
task=mnli
exp_name=roberta_adamw_oplora_${task}
lr=5e-5
adam_beta1=0.5
adam_beta2=0.99
adam_epsilon=1e-5
output_dir="output/$exp_name/lr=${lr}_adam=${adam_beta1},${adam_beta2},${adam_epsilon}"

# OPLoRA
oplora_lookahead_lr=$lr
oplora_lookahead_iters=1
eps_in=1e-5
eps_out=1e-5
output_dir="${output_dir}_lookahead=${oplora_lookahead_iters}x${oplora_lookahead_lr}_eps=${eps_in},${eps_out}"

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
  --num_train_epochs 5 \
  --optim sgd \
  --learning_rate $lr \
  --adam_beta1 $adam_beta1 \
  --adam_beta2 $adam_beta2 \
  --adam_epsilon 1e-8 \
  --bf16 \
  --lr_scheduler_type "linear" \
  --use_lora \
  --lora_rank 8 \
  --lora_alpha 8 \
  --use_oplora \
  --oplora_eps_in $eps_in \
  --oplora_eps_out $eps_out \
  --oplora_lookahead_lr $oplora_lookahead_lr \
  --oplora_lookahead_iters $oplora_lookahead_iters \
  --oplora_lookahead_exact \
  --max_grad_norm 30.0 \
  --output_dir $output_dir \
  --logging_dir "${output_dir}/logs/" \
  --eval_strategy steps \
  --save_strategy steps \
  --report_to tensorboard \
  --overwrite_output_dir \
  --ignore_mismatched_sizes \
  --save_total_limit 1