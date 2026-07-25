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

This original command inherited the default `psilora_betas=[0.9,0.999]`. Its
momentum recompression cost therefore does not apply to the rebuttal diagonal
configuration, which uses `beta1=0` and `beta2=0.99`.

## Diagonal zero-momentum follow-up

A follow-up profile used the same seed, task, shape, rank, batch size, five
warm-up steps, and 20 measured steps, but explicitly selected the rebuttal
settings. The F-PSILoRA command was:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=0 python -m src.run task=linear seed=1234 num_epochs=1 \
	 batch_size=64 test_batch_size=64 continue_training=false \
	 save_model_every_epoch=false profile.enabled=true profile.warmup_steps=5 \
	 profile.trace_steps=0 \
	 profile.output_file="$PWD/output/profile_scaled_hotpath/async_spd_gram_reuse/scaled_psilora/profile.json" \
	 profile.csv_output_file="$PWD/output/profile_scaled_hotpath/async_spd_gram_reuse/scaled_psilora/profile.csv" \
	 hydra.run.dir="$PWD/output/profile_scaled_hotpath/async_spd_gram_reuse/scaled_psilora/hydra" \
	 task.default_hyperparams.in_features=1600 \
	 task.default_hyperparams.out_features=128 method=lora \
	 optimizer=scaled_psilora lr=0.05 psilora_iters=1 \
	 psilora_betas='[0.0,0.99]' psilora_metric_type=diagonal
```

Three exact hot-path changes account for the speedup:

1. Omit the momentum factor from the projection when `beta1=0`; a zero
	coefficient still caused all contractions and metric solves in the generic
	factor loop.
2. Use a Cholesky solve without reading the CUDA `info` tensor on the host. The
	projection systems are PSD metric Grams with positive diagonal
	regularization, so checking `int(info)` forced two unnecessary host
	synchronizations per adapted module.
3. Reuse the first alternating-turn metric Gram and add ridge plus numerical
	jitter directly to the fresh rank-sized Gram, avoiding a duplicate GEMM and
	repeated identity allocations.

At the documented `(1600, 128)`, rank-8, batch-64 shape, synchronized kernel
microbenchmarks measured these stages:

| Projection implementation | Median time |
|---|---:|
| Three factors, including zero-coefficient momentum | 14.82 ms |
| Two factors with checked solves | 5.26 ms |
| Two factors with asynchronous SPD solves | 0.95 ms |
| Asynchronous solves with Gram reuse/direct ridge | 0.83 ms |

The server was shared and individual full-step records contained large
outliers, so the 20 measured records are summarized with both means and robust
statistics:

| Method or region | Mean | Median | Minimum |
|---|---:|---:|---:|
| LoRA full step | 4.18 ms | 4.60 ms | 2.26 ms |
| Optimized diagonal F-PSILoRA full step | 4.37 ms | 4.06 ms | 2.89 ms |
| Optimized F-PSILoRA optimizer | 1.40 ms | 1.24 ms | 1.01 ms |
| Optimized F-PSILoRA projection solve | 0.81 ms | 0.70 ms | 0.59 ms |
| Optimized F-PSILoRA metric work | 0.27 ms | 0.25 ms | 0.18 ms |

Mean full-step time is within 4.5% of LoRA in this toy profile. The lower-bound
measurements still show about a 28% full-step gap, so larger-model validation is
needed before claiming general parity.

### Optional compiled projection

The fixed diagonal, zero-momentum, two-factor projection can be enabled with
`psilora_compile_projection=true` in Hydra or
`--psilora_compile_projection` in Hugging Face runners. The implementation
uses `torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=True)` with
tensor-valued learning-rate and proximal scalars, so scheduler changes and
variable token counts do not force recompilation. It is restricted to
single-process CUDA, diagonal metrics, `beta1=0`, normal momentum mode, and zero
or one lookahead iteration; all other configurations retain the eager kernel.

On the same seed-1234 toy configuration, the compiled optimizer profile under
`output/profile_scaled_hotpath/compiled_projection/` measured:

| Region | Eager median | Compiled median | Reduction |
|---|---:|---:|---:|
| Projection solve | 0.700 ms | 0.271 ms | 61% |
| Optimizer | 1.241 ms | 0.829 ms | 33% |

The first eligible step took 18.4 seconds to compile on PyTorch 2.6.0 with an
RTX A6000. The option therefore defaults to false and is intended for long
training runs where that one-time cost is amortized. Compiling generic
`low_rank_sum` was not adopted: its checked `_solve` path reads the CUDA
Cholesky status on the host and causes a Dynamo graph break at `Tensor.item()`.

These measurements make repeated low-rank projection and recompression the primary bottleneck. The controlling path calls `scaled_low_rank_sum` to solve the metric-aware proximal update, `copy_update_and_maybe_shrink_` to apply it, and then `low_rank_sum` again to recompress the momentum factors. This work is performed once per adapted module on every optimizer step. In contrast, metric-factor refresh can be amortized with `precondition_frequency`, although diagonal statistics are still accumulated each step.

## Likely scaling bottlenecks

1. **Per-module projection solve.** `_apply_scaled_update` invokes `scaled_low_rank_sum` for every adapted module and step. This is the dominant measured region and scales with the number and dimensions of adapted projections.
2. **Momentum recompression.** With nonzero `beta1`, the same path invokes `low_rank_sum` after the parameter projection, adding another iterative low-rank factorization for every adapted module and step.
3. **Metric refresh at larger metric rank.** Low-rank metrics use two additional `low_rank_sum` calls per module on refresh steps. This was not dominant in the diagonal-metric toy profile, but its cost grows with metric rank and refresh frequency.
4. **Distributed metric communication.** Multi-device low-rank metric updates gather factor rows and reduce diagonal statistics. This is absent from the single-device profile and should be measured separately on the target distributed setup.

## Practical optimization priorities

1. Batch or fuse the remaining small per-module projection launches; after the
	zero-momentum fixes, projection has a roughly 0.6 ms clean-step floor in the
	toy profile.
2. Test less frequent preconditioner refreshes after projection work is reduced.
3. Profile communication separately under the intended multi-GPU configuration before changing collective behavior.

## Limitations

This is a small single-GPU toy workload. It identifies the local optimizer hot path over 20 measured steps, but it does not establish end-to-end Qwen2.5-1.5B or multi-GPU percentages. The GPU was shared and NVML was unavailable, so robust timing statistics are more meaningful than any single run's mean. The target model and distributed configuration still require separate profiling before using these percentages in the rebuttal.