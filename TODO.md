# TODO

Notes below are based on the current code layout in `src/`, `src/conf/`, and `scripts/`.

- [ ] Refactor the code, improve structure, etc.
  - Unify the two integration styles. The small Hydra trainer path already separates `method` and `optimizer`, while the HF paths in `src/run_glue.py`, `src/run_clm.py`, and `src/run_seq2seq_qa.py` still branch on many `use_*` booleans.
  - Reduce duplicated optimizer wiring across the three HF entry points. The OPLoRA / scaled OPLoRA / SVDLoRA setup blocks are nearly copy-pasted.
  - Replace the current flag matrix in [`src/oplora_training_args.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora_training_args.py) with a clearer method/optimizer configuration model and a single validation layer.
  - Move method-specific HF adapter wrapping into its own module instead of doing PEFT replacement inline inside each runner.
  - Split the very large [`src/oplora/optimizer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora/optimizer.py) file into smaller modules: shared hook/cache base, PSI/OPLoRA family, scaled variant, LoRA-Pro, Precond-LoRA, and experiments.
  - Promote `_test_optimizer.py` out of its current "scratchpad" role. Either delete dead experiments or move retained ones into supported optimizer modules with tests.
  - Clean up the "HACK"/"TODO"/"XXX" paths in the trainers. Current examples include `project_back()` being called manually in [`src/basic_trainer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/basic_trainer.py), "model instead of params" tricks for HF optimizers, and special-casing optimizer names by string.
  - Standardize naming for "LoRA module" detection and adapter weight access so we do not depend on `hasattr(module, "lora_A")` plus PEFT internals everywhere.
  - Add proper tests around optimizer equivalence, hook correctness, gradient accumulation, distributed behavior, and resume/checkpoint behavior.

- [ ] Redo SVDLoRA's implementation as an optimizer, not a method (no awkward callbacks). This means it should be `method=lora,optimizer=svdlora`, and make the base step (SGD or Adam) a base optimizer choice like the other optimizers.
  - The local non-HF path already treats SVDLoRA partly like an optimizer (`src/conf/optimizer/svdlora_*.yaml`, `src/_test_optimizer.py`), but the HF path still treats it as a custom PEFT layer plus `TrainerCallback`.
  - Remove the current callback-based step-end projection flow in [`src/svdlora_for_hf.py`](/home/abdulla.almansoori/projects/OPLoRA/src/svdlora_for_hf.py) and the corresponding callback registration in [`src/run_glue.py`](/home/abdulla.almansoori/projects/OPLoRA/src/run_glue.py), [`src/run_clm.py`](/home/abdulla.almansoori/projects/OPLoRA/src/run_clm.py), and [`src/run_seq2seq_qa.py`](/home/abdulla.almansoori/projects/OPLoRA/src/run_seq2seq_qa.py).
  - Make `method=lora` own the parameterization (`lora_A`, `lora_B` or an equivalent internal state), and let `optimizer=svdlora` own the projection/prox step.
  - Support both `sgd` and `adamw` style base steps so SVDLoRA is configured the same way as Precond-LoRA and LoRA-Pro on the HF path.
  - Preserve distributed correctness without layer-local broadcast callbacks. Right now `project_back()` performs a rank-0 SVD and broadcasts adapter tensors; that synchronization should move into optimizer logic if still needed.
  - Decide whether FISTA/APGD remain separate optimizers (`svdlora_fista`, `svdlora_apgd`) or become acceleration options on a single `svdlora` optimizer.
  - Remove the closure-heavy prototypes in [`src/_test_optimizer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/_test_optimizer.py) once the supported optimizer version lands.
  - After the migration, update comparison scripts so SVDLoRA is selected via `--use_lora` plus optimizer choice rather than a separate `--use_svdlora` method flag.

- [ ] Add a runtime/memory profiler and a script for testing each method.
  - There is currently only coarse `step_time` tracking in [`src/basic_trainer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/basic_trainer.py). There is no systematic memory accounting, kernel-level profiling, or per-method breakdown.
  - Add a lightweight profiler utility that can record at least:
    - wall-clock step time
    - forward/backward/optimizer time split
    - peak CUDA memory allocated/reserved
    - activation-cache size for hook-based optimizers
    - time spent in projection / metric update / low-rank solve code
  - Support both the toy Hydra path and the HF path so results are comparable across `src/run.py`, `src/run_glue.py`, `src/run_clm.py`, and `src/run_seq2seq_qa.py`.
  - Emit machine-readable artifacts, e.g. `profile.json`, `profile.csv`, and optionally a Chrome trace from `torch.profiler`.
  - Add one benchmark script that exercises each supported method with a consistent config and saves outputs in a uniform directory layout. The current scripts are task-specific and hand-encode method switches.
  - Start with a small, reproducible benchmark matrix: `full`, `lora`, `svdlora`, `precond_lora`, `psilora`, `psilora_proj`, `scaled_psilora`, plus any retained accelerated SVDLoRA variants.
  - Include warmup iterations and fixed seeds so runtime comparisons are not dominated by startup noise.
  - Make the benchmark script fail loudly when a method silently falls back to plain SGD/Adam because hooks or cached activations were missing.

- [ ] Rename OPLoRA to PSI-LoRA, `oplora` to `psilora`, etc. PSI stands for Proximal Subspace Iteration.
  - Rename the Python package directory [`src/oplora`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora) and the training-args module [`src/oplora_training_args.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora_training_args.py).
  - Rename optimizer classes and config names consistently: `OPLoraOptimizer` -> `PSILoraOptimizer`, `ScaledOPLoraOptimizer` -> `ScaledPSILoraOptimizer`, `oplora_proj` -> `psilora_proj`, etc.
  - Update Hydra config files under [`src/conf/optimizer`](/home/abdulla.almansoori/projects/OPLoRA/src/conf/optimizer) and any method/optimizer names embedded in sweep configs.
  - Update CLI flags and HF training argument field names. This is currently a wide surface area: `use_oplora`, `use_oplora_scaled`, `oplora_lmbd`, `oplora_lookahead_iters`, `oplora_metric_power`, and related help text.
  - Update shell scripts under [`scripts/`](/home/abdulla.almansoori/projects/OPLoRA/scripts) so experiment IDs, output paths, and method names all use the new naming.
  - Update notebook labels / legends / analysis code where "OPLoRA" or `oplora` still appears. Some notebooks already show "PSI-LoRA" labels while still reading `oplora` config fields, so there is already mixed naming.
  - Decide whether the repository root name `OPLoRA` should also change. If yes, plan the migration carefully because output directories, plots, and any external paths may assume the old name.
  - Consider a temporary compatibility layer: legacy config aliases and import shims for one transition period, then remove them once experiments/scripts are updated.

- [ ] Try to identify the biggest bottlenecks and improve the runtime performance and memory of PSI-LoRA / Scaled PSI-LoRA.
  - Likely bottleneck 1: hook-side activation caching in [`src/oplora/optimizer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora/optimizer.py). Every LoRA module stores flattened `input` and `grad_output` tensors via `clone().detach()`, which scales poorly in both memory and copy time.
  - Likely bottleneck 2: repeated cloning inside `low_rank_sum()` and `scaled_low_rank_sum()` in [`src/oplora/utils.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora/utils.py). These routines clone weights repeatedly per iteration and per alternating update.
  - Likely bottleneck 3: the SVD/projection path. `project_back()` in [`src/svdlora_for_hf.py`](/home/abdulla.almansoori/projects/OPLoRA/src/svdlora_for_hf.py) does a full SVD per adapted layer, per step, and then broadcasts the results in distributed mode.
  - Likely bottleneck 4: gradient clipping for hook-based optimizers. `clip_grads_()` currently builds `input @ input.T` and `grad_output @ grad_output.T`, which is quadratic in batch size and easy to blow up for long sequences / large microbatches.
  - Likely bottleneck 5: scaled PSI-LoRA metric updates. `compute_metrics_and_update()` performs EMA metric updates, optional distributed reductions, damping, power transforms, and additional low-rank solves; dense metrics also hit `eigh()` / matrix square roots on the hot path.
  - Likely bottleneck 6: frequent dtype promotion / demotion and state cloning (`to(torch.float32)`, `clone().detach()`, `copy_()`), especially in the scaled optimizer and the experimental momentum variants.
  - Profile first, then optimize in this order:
    - remove unnecessary activation copies and stale-cache duplication
    - reduce quadratic batch-size operations in clipping / metric code
    - cache or approximate repeated factorizations where accuracy allows
    - trim state size for scaled PSI-LoRA metrics and momentum buffers
    - fuse repeated small ops and avoid needless fp32 round-trips
  - Check whether hook registration itself is a measurable tax versus computing the needed low-rank statistics directly from LoRA gradients.
  - Revisit gradient accumulation. The current accumulation/compression path is marked experimental and may be adding memory traffic without a clear win.
  - Add an explicit profiling report for toy tasks and at least one HF workload before and after each optimization pass so speedups are measurable rather than anecdotal.
