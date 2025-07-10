#!/bin/bash

# Environment setup
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=2

# Experiment configuration
model=roberta
task=mnli    # mnli, mrpc, cola, rte, sts-b, etc.
optim=sgd  # 'sgd' or 'adam'
lora=oplora  # 'lora', 'oplora', or 'svd'
num_train_epochs=3

# Optim
lr=10e-3  # 1e-2 for sgd and 5e-5 for adam
momentum=0.9
adam_beta1=0.9
adam_beta2=0.99
adam_epsilon=1e-8
max_grad_norm=10.0
weight_decay=0.0

# LoRA
lora_rank=8
lora_alpha=8
oplora_lookahead_lr=8e-88
oplora_lookahead_iters=2
oplora_eps_in=1e-2
oplora_eps_out=1e-2
oplora_full_proj=true
oplora_corrected_proj=false
oplora_alternating=true
lora_nonzero_init_and_subtract=false

# XXX: temp override
# lora=svd
# optim=adam
# lr=5e-5
# max_grad_norm=1.0
# lora_nonzero_init_and_subtract=false

# Default command
cmd=(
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
    --num_train_epochs $num_train_epochs \
    --bf16 \
    --lr_scheduler_type "linear" \
    --use_lora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_alpha \
    --eval_strategy steps \
    --save_strategy steps \
    --report_to tensorboard \
    --overwrite_output_dir \
    --ignore_mismatched_sizes \
    --save_total_limit 1
)

# Add optim args
if [[ $optim == "sgd" ]]; then
  cmd+=(
    --optim sgd \
    --learning_rate $lr \
    --momentum $momentum \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="sgd(lr=${lr}_momentum=${momentum}_wd=${weight_decay}_clip=${max_grad_norm})"

elif [[ $optim == "adam" ]]; then
  cmd+=(
    --optim adamw_torch \
    --learning_rate $lr \
    --adam_beta1 $adam_beta1 \
    --adam_beta2 $adam_beta2 \
    --adam_epsilon $adam_epsilon \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="adam(lr=${lr}_betas=${adam_beta1},${adam_beta2}_eps=${adam_epsilon}_wd=${weight_decay}_clip=${max_grad_norm})"
fi

# Add LoRA args
if [[ $lora == "lora" ]]; then
  lora_id="lora(rank=${lora_rank}_alpha=${lora_alpha})"

elif [[ $lora == "svd" ]]; then
  lora_id="svd"
  cmd+=(--use_svd)

elif [[ $lora == "oplora" ]]; then
  cmd+=(
    --use_oplora
    --oplora_lookahead_lr $oplora_lookahead_lr \
    --oplora_lookahead_iters $oplora_lookahead_iters \
    --oplora_eps_in $oplora_eps_in \
    --oplora_eps_out $oplora_eps_out
  )
  [[ $oplora_full_proj == "true" ]] && cmd+=(--oplora_full_proj)
  [[ $oplora_corrected_proj == "true" ]] && cmd+=(--oplora_corrected_proj)
  [[ $oplora_alternating == "true" ]] && cmd+=(--oplora_alternating)
  # This is not readable because shell
  lora_id="oplora(rank=${lora_rank}_alpha=${lora_alpha}_lookahead=${oplora_lookahead_iters}x${oplora_lookahead_lr}_eps=${oplora_eps_in},${oplora_eps_out}_fullproj=${oplora_full_proj}_corrproj=${oplora_corrected_proj}_alternating=${oplora_alternating})"
fi

if [[ $lora_nonzero_init_and_subtract == "true" ]]; then
  cmd+=(--lora_nonzero_init_and_subtract)
  lora_id="randominit_${lora_id}"
fi

# Create output dir and add output dir args
exp_name="${model}_${task}_${optim}_${lora}"
run_id="${optim_id}_${lora_id}"
output_dir="output/${exp_name}/${run_id}"
cmd+=(--output_dir "${output_dir}" --logging_dir "${output_dir}/logs/")

# Execute command
echo "Running: $output_dir"
# echo "${cmd[@]}"
"${cmd[@]}"