output_dir="output/compare_methods_wikitext_gpt2"
# NOTE: file name should not include commas for lm_eval
model_dir="${output_dir}/seed=0,method=lora,rank=8,lr=5e-4"  # TODO: example
# Create shortcut file to pass for lm_eval with a comma-free name
ln -sf "$(realpath ${model_dir})" "${output_dir}/model_for_lm_eval"
model_dir="${output_dir}/model_for_lm_eval"

accelerate launch -m lm_eval --model hf \
  --model_args "pretrained=gpt2,peft=${model_dir}" \
  --tasks hellaswag,piqa,boolq,arc_challenge,winogrande \
  --batch_size auto \
  --limit 20 \
  --output_path "${model_dir}/lm_eval.json"
