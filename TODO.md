# TODO

Notes below are based on the current code layout in `src/`, `src/conf/`, and `scripts/`.

- [ ] Refactor the code, improve structure, etc.
  - [x] Unify the two integration styles. HF runners now use the same method/optimizer split (`adapter_method` + `adapter_optimizer`) used by the smaller Hydra path, instead of branching on legacy `use_*` booleans.
  - [x] Reduce duplicated optimizer wiring across the three HF entry points. Optimizer setup now flows through [`src/hf_optimizer_utils.py`](/home/abdulla.almansoori/projects/OPLoRA/src/hf_optimizer_utils.py).
  - [x] Replace the current flag matrix in [`src/oplora_training_args.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora_training_args.py) with a clearer method/optimizer configuration model and a single validation layer. (Implemented via `ResolvedAdapterConfig` + `resolve_adapter_config()`, consumed by HF adapter/optimizer utilities, and legacy `--use_*` CLI flags are now rejected with migration guidance.)
  - [x] Move method-specific HF adapter wrapping into its own module instead of doing PEFT replacement inline inside each runner. (Implemented in [`src/hf_adapter_utils.py`](/home/abdulla.almansoori/projects/OPLoRA/src/hf_adapter_utils.py).)
  - [x] Split the very large optimizer implementation into smaller modules under [`src/oplora/optimizers/`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora/optimizers): `base.py`, `common.py`, `oplora_family.py`, `scaled.py`, `lora_pro.py`, `preconditioned.py`, and `experimental.py`. (Hard-break migration: legacy `src.oplora.optimizer` / `oplora.optimizer` import paths are removed.)
  - Migration note: legacy HF CLI flags such as `--use_lora`, `--use_svdlora`, and `--use_oplora*` are removed. Use `--adapter_method` and `--adapter_optimizer` instead.
  - [x] Promote `_test_optimizer.py` out of its current "scratchpad" role. Removed `svdlora_apgd`/`svdlora_new`, retained `svdlora_fista` in `src/oplora/svdlora_optimizers.py`, and added pytest coverage for optimizer behavior + config wiring.
  - [x] Clean up the "HACK"/"TODO"/"XXX" paths in the trainers. Current examples include `project_back()` being called manually in [`src/basic_trainer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/basic_trainer.py), "model instead of params" tricks for HF optimizers, and special-casing optimizer names by string.
  - [x] Standardize naming for "LoRA module" detection and adapter weight access so we do not depend on `hasattr(module, "lora_A")` plus PEFT internals everywhere. (Implemented via `src/oplora/lora_access.py`, adopted by optimizer/LoRA-One/toy LoRA init.)
  - [x] Replace hardcoded top-of-file uppercase runtime knobs with explicit config/argument wiring where it improves maintainability. Runtime behavior flags in optimizers/scripts are now instance/CLI/config driven where useful (e.g. lambda scaling policy, scaled momentum mode, momentum-rank budget, LoRA-Pro epsilon, benchmark method/filter flags, and seq2seq overflow/no-answer behavior), while immutable schema/identifier constants remain hardcoded. (`inv_free`, the deprecated non-combined PSI-LoRA subspace path, and the HF clip-disable threshold are now simplified to always-on internal behavior.)
  - [x] Add proper tests around optimizer equivalence, hook correctness, gradient accumulation, distributed behavior, and resume/checkpoint behavior.
    - [x] optimizer equivalence (numerical parity checks across compatible formulations)
    - [x] hook correctness (activation/gradient cache lifecycle + fallback detection)
    - [x] gradient accumulation behavior (micro-batch accumulation vs larger batch update)
    - [x] distributed behavior (DDP/multi-process cache + reduction paths)
    - [x] resume/checkpoint behavior (resume-to-next-epoch and no-op resume stability)

- [ ] Add a runtime/memory profiler and a script for testing each method.
  - There is currently only coarse `step_time` tracking in [`src/basic_trainer.py`](/home/abdulla.almansoori/projects/OPLoRA/src/basic_trainer.py). There is no systematic memory accounting, kernel-level profiling, or per-method breakdown.
  - [x] Add a lightweight profiler utility that can record at least:
    - wall-clock step time
    - forward/backward/optimizer time split
    - peak CUDA memory allocated/reserved
    - activation-cache size for hook-based optimizers
    - time spent in projection / metric update / low-rank solve code
  - [x] Support both the toy Hydra path and the HF path so results are comparable across `src/run.py`, `src/run_glue.py`, `src/run_clm.py`, and `src/run_seq2seq_qa.py`.
  - [x] Emit machine-readable artifacts, e.g. `profile.json`, `profile.csv`, and optionally a Chrome trace from `torch.profiler`.
  - [x] Add one benchmark script that exercises each supported method with a consistent config and saves outputs in a uniform directory layout. The current scripts are task-specific and hand-encode method switches.
  - [x] Start with a small, reproducible benchmark matrix: `full`, `lora`, `svdlora`, `precond_lora`, `psilora`, `psilora_proj`, `scaled_psilora`, plus any retained accelerated SVDLoRA variants.
  - [x] Include warmup iterations and fixed seeds so runtime comparisons are not dominated by startup noise.
  - [x] Make the benchmark script fail loudly when a method silently falls back to plain SGD/Adam because hooks or cached activations were missing.
  - [ ] High-impact follow-up: extend [`src/runtime_profiler.py`](/home/abdulla.almansoori/projects/OPLoRA/src/runtime_profiler.py) schema with per-step phase timing fields (forward/backward/optimizer/projection+metric sections) instead of wall-time-only aggregation.

- [x] Rename OPLoRA to PSI-LoRA, `oplora` to `psilora`, etc. PSI stands for Proximal Subspace Iteration.
  - [x] Rename the Python package directory [`src/oplora`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora) and the training-args module [`src/oplora_training_args.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora_training_args.py).
  - [x] Rename optimizer classes and config names consistently: `OPLoraOptimizer` -> `PSILoraOptimizer`, `ScaledOPLoraOptimizer` -> `ScaledPSILoraOptimizer`, `oplora_proj` -> `psilora_proj`, etc.
  - [x] Update Hydra config files under [`src/conf/optimizer`](/home/abdulla.almansoori/projects/OPLoRA/src/conf/optimizer) and any method/optimizer names embedded in sweep configs.
  - [x] Update CLI flags and HF training argument field names. This is currently a wide surface area: `use_oplora`, `use_oplora_scaled`, `oplora_lmbd`, `oplora_lookahead_iters`, `oplora_metric_power`, and related help text.
  - [x] Update shell scripts under [`scripts/`](/home/abdulla.almansoori/projects/OPLoRA/scripts) so experiment IDs, output paths, and method names all use the new naming.
  - [x] Update notebook labels / legends / analysis code where "OPLoRA" or `oplora` still appears. Notebook display labels now use PSI-LoRA naming consistently, with an explicit legacy `oplora` alias branch kept only for backwards compatibility when parsing older run names.
  - [x] Decide whether the repository root name `OPLoRA` should also change. If yes, plan the migration carefully because output directories, plots, and any external paths may assume the old name.
  - [x] Consider a temporary compatibility layer: legacy config aliases and import shims for one transition period, then remove them once experiments/scripts are updated.

- [x] Add option for more efficient SVD (randomized SVD or Lanczos method) instead of naive SVD in SVDLoRA.
  - [x] Added configurable SVDLoRA projection backends (`full`, `randomized`, `lanczos`) with `U S^pow` / `V S^(1-pow)` factor split and fallback-to-full behavior in both HF and toy paths. The profile benchmark matrix now includes `svdlora_randomized` and `svdlora_lanczos` entries for direct PSI-LoRA baseline comparisons.

- [ ] Try to identify the biggest bottlenecks and improve the runtime performance and memory of PSI-LoRA / Scaled PSI-LoRA.
  - [x] Likely bottleneck 1: hook-side activation caching in [`src/oplora/optimizers/base.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora/optimizers/base.py). Removed eager `clone().detach()` from hook-cached activation/gradient factors and switched clipping to consume an explicit clip coefficient instead of mutating cached factors in place.
  - [x] Likely bottleneck 2: repeated cloning inside `low_rank_sum()` and `scaled_low_rank_sum()` in [`src/oplora/utils.py`](/home/abdulla.almansoori/projects/OPLoRA/src/oplora/utils.py). Reduced hot-path cloning by avoiding unnecessary lookahead tensor clones (including per-iteration clones only when `tol > 0`).
  - [x] Likely bottleneck 3: the SVD/projection path. `project_back()` in [`src/svdlora_for_hf.py`](/home/abdulla.almansoori/projects/OPLoRA/src/svdlora_for_hf.py) now supports configurable `full`/`randomized`/`lanczos` backends with fallback-to-full to avoid hard failures while reducing projection cost when approximate solvers are selected.
  - [x] Likely bottleneck 4: gradient clipping for hook-based optimizers. Replaced quadratic `input @ input.T` / `grad_output @ grad_output.T` clipping norm construction with the equivalent `grad_output.T @ input` formulation.
  - [x] Likely bottleneck 5: scaled PSI-LoRA metric updates. Optimized the production diagonal path in `compute_metrics_and_update()` by keeping EMA metric state in fp32, reusing transformed-metric work buffers, and removing avoidable dtype round-trips in `step()`.
  - [x] Likely bottleneck 6 (pass 1, production path): reduced dtype promotion/demotion and copy churn in `ScaledPSILoraOptimizer` (`scaled_momentum_mode=normal`, diagonal metrics) by adding reusable fp32 factor work buffers, enforcing fp32 persistent helper state (`metric`, `metric_work`, `momentum_factor`) on that path, and avoiding unnecessary fp32->param-dtype->fp32 round-trips via optional `output_dtype` in `low_rank_sum()` / `scaled_low_rank_sum()`.
  - Profile first, then optimize in this order:
    - remove unnecessary activation copies and stale-cache duplication
    - reduce quadratic batch-size operations in clipping / metric code
    - cache or approximate repeated factorizations where accuracy allows
    - trim state size for scaled PSI-LoRA metrics and momentum buffers
    - fuse repeated small ops and avoid needless fp32 round-trips
  - [ ] Check whether hook registration itself is a measurable tax versus computing the needed low-rank statistics directly from LoRA gradients.
  - [ ] Revisit gradient accumulation. The current accumulation/compression path is marked experimental and may be adding memory traffic without a clear win.
  - [x] Added an explicit before/after profiling report for this optimization pass (toy + HF GLUE, methods `psilora`/`scaled_psilora`) under `output/profile_benchmark/bottleneck6_before/` and `output/profile_benchmark/bottleneck6_after/`.
  - [ ] Add a distributed Shampoo-like async overlap implementation for PSI-LoRA preconditioner/stat work.
    - [ ] Add an explicit execution mode switch (keep current mode as default): `sync_shared_scratch` vs `async_layer_queue`.
    - [ ] Add a thin staging abstraction (e.g., `_stage_factors(...)`) so both modes share the same step/update logic.
    - [ ] Keep `sync_shared_scratch` as the low-memory baseline (global reusable scratch buffers).
    - [ ] In `async_layer_queue`, avoid shared scratch reuse and allocate per-layer/ring-buffer-owned staging slots so concurrent work is race-free.
    - [ ] Launch async work as soon as hook factors are available (layer-level overlap), using dedicated streams + CUDA events.
    - [ ] Overlap metric/stat compute + communication (`all_reduce` / `reduce_scatter`) in async mode; keep parameter writes serialized in `optimizer.step()` after waiting on events.
    - [ ] Add a configurable preconditioner refresh cadence (Shampoo-like idea) so expensive updates can run less frequently than every step.
    - [ ] Add correctness tests that compare `sync_shared_scratch` vs `async_layer_queue` on fixed seeds with bounded drift tolerances.
    - [ ] Add profiling comparisons for both modes: step time, overlap efficiency, fallback count, and peak memory.
    - [ ] Add clear mode-selection notes in docs:
      - use `sync_shared_scratch` when memory pressure is the primary constraint
      - use `async_layer_queue` when extra memory is acceptable and throughput/overlap is the primary goal

- [x] Rename `lmbd` to canonical `prox_reg` across training-args/config/HF wiring while keeping `lmbd` as a deprecated transition alias where needed.
- [ ] Try to resolve all `TODO` and `XXX` code.
- [ ] Remove legacy stuff.
- [x] Remove python2 stuff like `from __future__ import annotations`.
- [ ] Rename uppercase variables containing `OPLORA` to `PSILORA`. Similarly rename other variables such that they reflect the new variable names.
- [ ] Improve structure of code files and directories.
- [ ] Clean up code a bit, remove what's considered overkill, unnecessary, or production-grade code for a research paper. This includes tests. The main reason for this is to keep the repo relatively simple, correct, efficient, reproducible, and extensible by future researchers.
- [ ] If you see item, consider adding new high-impact items to this this file. If no high-impact items exist, the note that in your answer and in this file clearly and consider adding medium-impact items, and so on.
