#!/bin/bash
# Runs GPT-2 on WikiText
# Try to change only optim, lora, and lr.

# Environment setup
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

source "scripts/gpu_count.sh"
RUNNER=(torchrun --standalone --nproc_per_node "$(gpu_count)")

# Experiment configuration
model=gpt2
task=wikitext
optim=sgd  # sgd or adamw
lora=oplora_scaled  # lora, lora_one, lora_pro, oplora, oplora_proj, oplora_fista, oplora_scaled, precond_lora, svdlora, svdlora_fista, or full
num_train_epochs=3

# Optim
lr=1e-3  # SGD (~5e-3), AdamW (~1e-5)
momentum=0.9
adam_beta1=0.9
adam_beta2=0.999
adam_epsilon=1e-8
weight_decay=0.0
max_grad_norm=1.0

# LoRA
lora_rank=8
lora_one_init_batch_size=1
lora_one_init_iters=8
lora_one_gamma=128
# OPLoRA params
oplora_iters=0
oplora_lmbd=1e-2
# Scaled OPLoRA params
lr=2
oplora_damping=1e-8
oplora_beta1=0.9
oplora_beta2=0.99
oplora_kfac_metric=true
oplora_metric_power=0.5
lr_for_non_lora=1e-3

# SVDLoRA + AdamW
# optim=adamw
# lora=svdlora
# lr=1e-4

# PrecondLoRA + SGD
# optim=sgd
# lora=precond_lora
# lr=5.0001e-3

# Default command
# TODO: --gradient_accumulation_steps 8
cmd=(
  "${RUNNER[@]}" src/run_clm.py \
    --model_name_or_path $model \
    --dataset_name wikitext \
    --dataset_config_name wikitext-2-raw-v1 \
    --target_modules c_attn,c_proj \
    --do_train \
    --do_eval \
    --block_size 1024 \
    --per_device_train_batch_size 4 \
    --eval_steps 500 \
    --save_steps 500 \
    --logging_steps 10 \
    --num_train_epochs $num_train_epochs \
    --bf16 \
    --lr_scheduler_type "linear" \
    --warmup_ratio 0.03 \
    --eval_strategy steps \
    --save_strategy steps \
    --report_to tensorboard \
    --overwrite_output_dir \
    --save_total_limit 1
)


# ================ OPTIM ================
if [[ $optim == "sgd" ]]; then
  cmd+=(
    --optim sgd \
    --learning_rate $lr \
    --momentum $momentum \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="sgd(lr=${lr}_momentum=${momentum}_wd=${weight_decay}_clip=${max_grad_norm})"

elif [[ $optim == "adamw" ]]; then
  cmd+=(
    --optim adamw_torch \
    --learning_rate $lr \
    --adam_beta1 $adam_beta1 \
    --adam_beta2 $adam_beta2 \
    --adam_epsilon $adam_epsilon \
    --weight_decay $weight_decay \
    --max_grad_norm $max_grad_norm
  )
  optim_id="adamw(lr=${lr}_betas=${adam_beta1},${adam_beta2}_eps=${adam_epsilon}_wd=${weight_decay}_clip=${max_grad_norm})"
fi

# ================ LORA ================
if [[ $lora == "lora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer default \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="lora(rank=${lora_rank})"

elif [[ $lora == "lora_one" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer lora_one \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --lora_one_init_batch_size $lora_one_init_batch_size \
    --lora_one_init_iters $lora_one_init_iters \
    --lora_one_gamma $lora_one_gamma
  )
  lora_id="lora_one(rank=${lora_rank}_bsz=${lora_one_init_batch_size}_iters=${lora_one_init_iters}_gamma=${lora_one_gamma})"

elif [[ $lora == "lora_pro" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer lora_pro \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="lora_pro(rank=${lora_rank})"

elif [[ $lora == "svdlora" ]]; then
  cmd+=(
    --adapter_method svdlora \
    --adapter_optimizer default \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
  )
  lora_id="svdlora(rank=${lora_rank})"

elif [[ $lora == "svdlora_fista" ]]; then
  cmd+=(
    --adapter_method svdlora \
    --adapter_optimizer svdlora_fista \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank
  )
  lora_id="svdlora_fista(rank=${lora_rank})"

elif [[ $lora == "oplora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer oplora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --oplora_lookahead_iters $oplora_iters \
    --oplora_lmbd $oplora_lmbd
  )
  lora_id="oplora(rank=${lora_rank}_iters=${oplora_iters}_lmbd=${oplora_lmbd})"

elif [[ $lora == "oplora_proj" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer oplora_proj \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --oplora_lookahead_iters $oplora_iters \
    --oplora_lmbd $oplora_lmbd
  )
  lora_id="oplora_proj(rank=${lora_rank}_iters=${oplora_iters}_lmbd=${oplora_lmbd})"

elif [[ $lora == "oplora_fista" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer oplora_fista \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --oplora_lookahead_iters $oplora_iters \
    --oplora_lmbd $oplora_lmbd
  )
  lora_id="oplora_fista(rank=${lora_rank}_iters=${oplora_iters}_lmbd=${oplora_lmbd})"

elif [[ $lora == "oplora_scaled" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer oplora_scaled \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --oplora_lookahead_iters $oplora_iters \
    --oplora_lmbd $oplora_lmbd \
    --oplora_damping $oplora_damping \
    --oplora_beta1 $oplora_beta1 \
    --oplora_beta2 $oplora_beta2 \
    --oplora_metric_power $oplora_metric_power \
    --learning_rate_for_non_lora $lr_for_non_lora
  )
  if [[ $oplora_kfac_metric == "true" ]]; then
    cmd+=(--oplora_kfac_metric)
  fi
  lora_id="oplora_scaled(rank=${lora_rank}_iters=${oplora_iters}_lmbd=${oplora_lmbd}_damping=${oplora_damping}_beta1=${oplora_beta1}_beta2=${oplora_beta2}_metricpow=${oplora_metric_power}_kfac=${oplora_kfac_metric}_lr_non_lora=${lr_for_non_lora})"

elif [[ $lora == "precond_lora" ]]; then
  cmd+=(
    --adapter_method lora \
    --adapter_optimizer precond_lora \
    --lora_rank $lora_rank \
    --lora_alpha $lora_rank \
    --oplora_lmbd $oplora_lmbd
  )
  lora_id="precond_lora(rank=${lora_rank}_lmbd=${oplora_lmbd})"

elif [[ $lora == "full" ]]; then
  cmd+=(
    --adapter_method full \
    --adapter_optimizer default
  )
  lora_id=full

else
  echo "Unknown LoRA method: $lora"
  exit 1
fi

# Create output dir and add output dir args
exp_name="${model}_${task}_${optim}_${lora}"
method_id="${optim_id}_${lora_id}"
output_dir="output/${exp_name}/${method_id}"
cmd+=(--output_dir "${output_dir}" --logging_dir "${output_dir}/logs/")

# Quick skip if results already exist
if [[ -s "${output_dir}/all_results.json" ]]; then
  echo "Run already completed. Skipping: ${output_dir}"
  exit 0
fi

# Execute command
echo ""
echo "Running: $output_dir"
echo "+ ${cmd[@]}"
"${cmd[@]}"
