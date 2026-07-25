# F-PSILoRA Speed Bottlenecks

## Scope

This analysis treats the `scaled_psilora` optimizer as the current F-PSILoRA implementation and focuses on its synchronous training-step hot path in `ScaledPSILoraOptimizer`.

## Measured evidence

A controlled CUDA toy profile used seed 1234, five warm-up steps, and 20 measured steps. The shared task configuration was `src/conf/task/linear.yaml`, with 1,600 input features, 128 output features, rank 8, and batch size 64. The profiles are stored under `output/profile_bottleneck_rebuttal/toy_direct/`.

The exact command was:

```bash
conda activate oplora
for method in lora psilora scaled_psilora; do
	case "$method" in
		lora) args="method=lora optimizer=sgd lr=0.01" ;;
		psilora) args="method=lora optimizer=psilora lr=0.05 psilora_iters=1" ;;
		scaled_psilora) args="method=lora optimizer=scaled_psilora lr=0.05 psilora_iters=1" ;;
	esac
	python -m src.run task=linear seed=1234 num_epochs=1 batch_size=64 test_batch_size=64 \
		continue_training=false save_model_every_epoch=false profile.enabled=true \
		profile.warmup_steps=5 profile.trace_steps=0 \
		profile.output_file="$PWD/output/profile_bottleneck_rebuttal/toy_direct/$method/profile.json" \
		profile.csv_output_file="$PWD/output/profile_bottleneck_rebuttal/toy_direct/$method/profile.csv" \
		profile.trace_dir="$PWD/output/profile_bottleneck_rebuttal/toy_direct/$method/trace" \
		hydra.run.dir="$PWD/output/profile_bottleneck_rebuttal/toy_direct/$method/hydra" \
		task.default_hyperparams.in_features=1600 task.default_hyperparams.out_features=128 \
		$args || exit 1
done
```

The complete resolved configurations and per-step records are saved beside each profile. Mean measured step times were:

| Method | Step time | Relative to LoRA |
|---|---:|---:|
| LoRA + SGD | 1.64 ms | 1.00x |
| PSI-LoRA | 3.48 ms | 2.12x |
| F-PSILoRA | 4.27 ms | 2.60x |

Within F-PSILoRA:

- Optimizer time was 2.27 ms, or 53.3% of total step time.
- Projection plus metric work was 2.06 ms, or 90.8% of optimizer time.
- Projection alone was 1.86 ms, or 90.0% of projection plus metric work.
- The projection solve took 1.03 ms and momentum recompression took 0.75 ms. Together they consumed 95.8% of projection time and 78.2% of optimizer time.
- Metric accumulation and transformation took 0.21 ms, or 10.0% of projection plus metric work, so it was not the main bottleneck in this run.

These measurements make repeated low-rank projection and recompression the primary bottleneck. The controlling path calls `scaled_low_rank_sum` to solve the metric-aware proximal update, `copy_update_and_maybe_shrink_` to apply it, and then `low_rank_sum` again to recompress the momentum factors. This work is performed once per adapted module on every optimizer step. In contrast, metric-factor refresh can be amortized with `precondition_frequency`, although diagonal statistics are still accumulated each step.

## Likely scaling bottlenecks

1. **Per-module projection solve.** `_apply_scaled_update` invokes `scaled_low_rank_sum` for every adapted module and step. This is the dominant measured region and scales with the number and dimensions of adapted projections.
2. **Momentum recompression.** With nonzero `beta1`, the same path invokes `low_rank_sum` after the parameter projection, adding another iterative low-rank factorization for every adapted module and step.
3. **Metric refresh at larger metric rank.** Low-rank metrics use two additional `low_rank_sum` calls per module on refresh steps. This was not dominant in the diagonal-metric toy profile, but its cost grows with metric rank and refresh frequency.
4. **Distributed metric communication.** Multi-device low-rank metric updates gather factor rows and reduce diagonal statistics. This is absent from the single-device profile and should be measured separately on the target distributed setup.

## Practical optimization priorities

1. Reduce or fuse the projection and momentum `low_rank_sum` work; this addresses the measured hot path directly.
2. Test less frequent preconditioner refreshes after projection work is reduced.
3. Profile communication separately under the intended multi-GPU configuration before changing collective behavior.

## Limitations

This is a small single-GPU toy workload. It identifies the local optimizer hot path over 20 measured steps, but it does not establish end-to-end Qwen2.5-1.5B or multi-GPU percentages. The target model and distributed configuration still require separate profiling before using these percentages in the rebuttal.