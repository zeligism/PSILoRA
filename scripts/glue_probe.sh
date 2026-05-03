
LR=0.20007

run_probe () {
  task="$1"
  method="$2"
  seed="${3:-0}"

  case "$task" in
    cola|stsb) epochs=20 ;;
    qnli|sst2|qqp|mnli) epochs=3 ;;
    *) echo "bad task: $task"; return 1 ;;
  esac

  common=(
    python src/run_glue.py
    --model_name_or_path roberta-base
    --target_modules "query, value"
    --do_train
    --per_device_train_batch_size 32
    --per_device_eval_batch_size 128
    --max_seq_length 128
    --eval_steps 500
    --logging_steps 10
    --bf16
    --lr_scheduler_type linear
    --warmup_ratio 0.00
    --eval_strategy steps
    --save_strategy no
    --load_best_model_at_end False
    --report_to tensorboard
    --ignore_mismatched_sizes
    --max_grad_norm 1.0
    --weight_decay 0.0
    --optim sgd
    --momentum 0.9
    --adapter_method lora
    --adapter_optimizer scaled_psilora
    --lora_rank 8
    --lora_alpha 8
    --psilora_lookahead_iters 0
    --psilora_prox_reg 1e-2
    --psilora_update_prox_reg 1e-5
    --psilora_momentum_prox_reg 1e-2
    --psilora_metric_prox_reg 1e-5
    --psilora_min_update_prox_reg 1e-8
    --psilora_min_momentum_prox_reg 1e-3
    --psilora_min_metric_prox_reg 1e-8
    --psilora_beta1 0.9
    --psilora_damping 1e-5
    --psilora_kfac_metric true
    --psilora_metric_power 0.5
    --learning_rate_for_non_lora 1e-4
    --task_name "$task"
    --num_train_epochs "$epochs"
    --learning_rate "$LR"
    --seed "$seed"
  )

  if [[ "$method" == "scaled_psilora_lite" ]]; then
    extra=(
      --psilora_beta2 0.99
      --psilora_metric_type diagonal
      --psilora_momentum_rank_multiplier 1e-10
    )
  else
    extra=(
      --psilora_beta2 0.95
      --psilora_metric_type lowrank
      --psilora_metric_rank_multiplier 1
      --psilora_momentum_rank_multiplier 1e-10
      --psilora_precondition_frequency 5
    )
  fi

  out="output/compare_methods_glue_roberta_momentum_fix_probe/seed=${seed},task=${task},method=${method},rank=8,lr=${LR}"
  if [[ -d "$out" ]]; then
    echo "skipping existing: $out"
    return
  fi
  mkdir -p "$out"
  echo "running: $out"
  "${common[@]}" --output_dir "$out" --logging_dir "$out/logs/" "${extra[@]}"
}


for task in stsb cola qnli; do
  run_probe "$task" scaled_psilora 0
done
