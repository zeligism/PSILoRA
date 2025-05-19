#!/bin/bash

# Environment setup
export TOKENIZERS_PARALLELISM=false
# export CUDA_VISIBLE_DEVICES=0

# Experiment configuration
task="mnli"
exp_name="sweep_roberta_sgd_oplora_${task}"
num_train_epochs=2
lr=1e-2
oplora_lookahead_lr=$lr
eps_out=1e-5
momentum_grid=("0" "0.5")
oplora_lookahead_iters_grid=("1" "2")
oplora_lookahead_full_proj_grid=("false" "true")
oplora_lookahead_proj_correction_grid=("false" "true")
eps_in_grid=("1e-2" "1e-5")


run_experiment() {
    local momentum=$1
    local oplora_lookahead_iters=$2
    local oplora_lookahead_full_proj=$3
    local oplora_lookahead_proj_correction=$4
    local eps_in=$5

    # Output dir
    output_dir="output/$exp_name/lr=${lr},${momentum}_lookahead=${oplora_lookahead_iters}x${oplora_lookahead_lr}"
    [[ $oplora_lookahead_full_proj == "true" ]] && output_dir+=",fullproj"
    [[ $oplora_lookahead_proj_correction == "true" ]] && output_dir+=",corrected"
    output_dir+="_eps=${eps_in},${eps_out}"

    echo "Running experiment: $output_dir"
    cmd=(
        python oplora/run_glue.py
        --model_name_or_path roberta-base
        --task_name "$task"
        --target_modules "query, value"
        --do_train
        --per_device_train_batch_size 32
        --per_device_eval_batch_size 128
        --max_seq_length 128
        --eval_steps 500
        --save_steps 500
        --logging_steps 10
        --num_train_epochs "$num_train_epochs"
        --optim sgd
        --learning_rate "$lr"
        --momentum "$momentum"
        --bf16
        --lr_scheduler_type "linear"
        --use_lora
        --lora_rank 8
        --lora_alpha 8
        --use_oplora
        --oplora_eps_in "$eps_in"
        --oplora_eps_out "$eps_out"
        --oplora_lookahead_lr "$oplora_lookahead_lr"
        --oplora_lookahead_iters "$oplora_lookahead_iters"
        --max_grad_norm 50.0
        --output_dir "$output_dir"
        --logging_dir "${output_dir}/logs/"
        --eval_strategy steps
        --save_strategy steps
        --report_to tensorboard
        --ignore_mismatched_sizes
        --save_total_limit 1
    )
    [[ $oplora_lookahead_full_proj == "true" ]] && cmd+=(--oplora_lookahead_full_proj)
    [[ $oplora_lookahead_proj_correction == "true" ]] && cmd+=(--oplora_lookahead_proj_correction)

    # Execute command
    echo "${cmd[@]}"
    "${cmd[@]}"
}


# Run all combinations
for momentum in "${momentum_grid[@]}"; do
    for oplora_lookahead_iters in "${oplora_lookahead_iters_grid[@]}"; do
        for oplora_lookahead_full_proj in "${oplora_lookahead_full_proj_grid[@]}"; do
            for oplora_lookahead_proj_correction in "${oplora_lookahead_proj_correction_grid[@]}"; do
                for eps_in in "${eps_in_grid[@]}"; do
                    run_experiment "$momentum" "$oplora_lookahead_iters" "$oplora_lookahead_full_proj" "$oplora_lookahead_proj_correction" "$eps_in"
                done
            done
        done
    done
done