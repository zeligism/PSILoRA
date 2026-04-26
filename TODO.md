# TODO

Notes below are based on the current code layout in `src/`, `src/conf/`, and `scripts/`.

- [x] Refactor the code, improve structure, etc.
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

- [x] Add a runtime/memory profiler and a script for testing each method.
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
  - [x] High-impact follow-up: extend [`src/runtime_profiler.py`](/home/abdulla.almansoori/projects/OPLoRA/src/runtime_profiler.py) schema with per-step phase timing fields (forward/backward/optimizer/projection+metric sections) instead of wall-time-only aggregation. (Implemented via explicit phase timers in toy/HF training paths, per-step phase fields in JSON/CSV outputs, and optimizer-side projection/metric timing metrics.)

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
    - [x] Added reproducible harness [`scripts/benchmark_hook_vs_lora_grad_stats.py`](/home/abdulla.almansoori/projects/OPLoRA/scripts/benchmark_hook_vs_lora_grad_stats.py) with JSON+Markdown outputs.
    - [x] CPU smoke artifact: `output/hook_vs_grad_stats/report_cpu_smoke.json`.
    - [ ] Required to close item: CUDA artifact + summary (`output/hook_vs_grad_stats/report_cuda.json` and `output/hook_vs_grad_stats/report.md`).
  - [x] Async follow-up: avoid materializing concatenated factor matrices for multi-packet steps by accumulating equivalent sufficient statistics directly from packets (keeps memory flatter and removes `torch.cat` overhead when gradient accumulation > 1). (Implemented via packet-factor list updates in async PSI-LoRA and scaled-async update/momentum paths.)
  - [x] Async follow-up: add a bounded multi-slot packet queue so hook-side packet staging can continue while `step()` consumes previous packets (true overlap of backward and optimizer-side projection). (Implemented with bounded per-module deques, overflow-drop accounting, and lock-safe queue draining.)
  - [x] Async follow-up: revisit `metric_comm_mode=reduce_scatter` support for `scaled_psilora_async` to reduce communication volume at larger world sizes. (Implemented reduce-scatter path with backend-safe fallback and enabled runtime validation path.)
  - [x] Added an explicit before/after profiling report for this optimization pass (toy + HF GLUE, methods `psilora`/`scaled_psilora`) under `output/profile_benchmark/bottleneck6_before/` and `output/profile_benchmark/bottleneck6_after/`.
  - [x] Replace async-in-scaled path with a separate async optimizer family.
    - Added `PSILoraAsyncOptimizer` and `ScaledPSILoraAsyncOptimizer` in `src/psilora/optimizers/async_family.py`.
    - Reverted `ScaledPSILoraOptimizer` to sync-only baseline (removed embedded async execution knobs/slots/tickets).
    - Added toy Hydra configs: `psilora_async.yaml` and `scaled_psilora_async.yaml`.
    - Updated benchmark matrix to run async variants on toy path and skip HF async variants for now.
  - [x] High-impact follow-up: HF/PEFT async integration for `psilora_async` and `scaled_psilora_async`, including strict single-active-adapter enforcement for PEFT adapter containers, async HF benchmark coverage, and fail-fast checks for unsupported `scaled_psilora_async` runtime modes.
  - [x] High-impact follow-up: implement true no-LoRA-autograd-grad path (custom autograd/module path) so async optimizers avoid computing LoRA parameter grads entirely. (Implemented via custom no-grad bridge modules on toy + HF/PEFT paths, async fail-fast enforcement when the path is requested, and opt-in runtime flag defaulting to `false`.)
  - [x] High-impact follow-up: benchmark/report sync vs async parity and throughput on multi-GPU runs. (Recorded `world_size=2` CUDA run under `output/async_ddp_benchmark/report_ws2_cuda.json`; `psilora_async` vs `psilora` passes strict parity and is `1.347x` faster, while `scaled_psilora_async` vs `scaled_psilora` currently misses parity threshold with `max_rel=5.960e-03`, `max_abs=1.982e-06` and runs at `0.591x` throughput.)
    - [x] Harden `scripts/benchmark_async_ddp.py` into a reproducible benchmark+report harness with strict parity gates (`parity_rel_threshold=1e-4`, `parity_abs_threshold=1e-6`), pair-level `pass` verdicts, top-level `status`/`parity_failed_pairs`, throughput speedup reporting, and non-zero exit on parity failure.
    - [x] Emit a Markdown summary report (`report.md`) alongside JSON output (default sibling to `--output-file`).
    - [x] Add focused unit tests in `tests/test_async_ddp_benchmark.py` for parser validation, parity metrics, threshold gating, status fields, and throughput report-only behavior.
    - [x] Document canonical DDP command + artifact paths in `README.md` under evaluation/profiling.
    - [x] Generate a CPU DDP smoke artifact via `torchrun --standalone --nproc_per_node 2 scripts/benchmark_async_ddp.py --device cpu --warmup-steps 1 --measured-steps 2 --batch-size 16 --in-features 64 --hidden-features 64 --out-features 64 --depth 3 --rank 4 --output-file output/async_ddp_benchmark/report_cpu_ddp_smoke.json`.
    - [x] Record a real multi-GPU CUDA run artifact in this repo environment (for example `output/async_ddp_benchmark/report_ws2_cuda.json`) and summarize key parity/throughput results before checking this item. (Captured at `output/async_ddp_benchmark/report_ws2_cuda.json` with companion `output/async_ddp_benchmark/report.md`.)
  - [ ] Throughput follow-up: run HF GLUE with true DDP (`torchrun`, one rank per GPU) and tune `dataloader_num_workers` to remove input-pipeline stalls; start at `4` workers per rank and sweep `2/4/8`, reporting `train_steps_per_second` for `scaled_psilora` vs `scaled_psilora_async` at fixed effective batch size.
    - [x] Added dedicated worker-sweep harness [`scripts/benchmark_hf_glue_ddp_workers.py`](/home/abdulla.almansoori/projects/OPLoRA/scripts/benchmark_hf_glue_ddp_workers.py) with fixed-effective-batch config, per-case fail-fast checks, and JSON+Markdown reports.
    - [ ] Required to close item: record GPU sweep artifacts (`output/hf_glue_ddp_workers/report_ws2_cuda.json` and `output/hf_glue_ddp_workers/report.md`) containing workers `2/4/8` for both `scaled_psilora` and `scaled_psilora_async`.
  - [x] Refactor follow-up: adopt base `_iter_layer_records(...)` helper in `psilora_family`/`psilora_proj` and other optimizers for consistent fallback/cache handling. (Implemented for `PSILoraOptimizer` + `PSILoraOptimizerProj` in `src/psilora/optimizers/psilora_family.py`.)

- [x] Remove most legacy adapter naming surfaces (`--use_*`, `oplora`, and `lmbd` aliases) from implementation/test/config paths; keep notebook-side handling only for historical result parsing.
- [x] Remove python2 stuff like `from __future__ import annotations`.
- [x] Rename uppercase variables containing `OPLORA` to `PSILORA`.
- [x] Rename all variables containing `lmbd` to appropriate `prox_reg` naming across implementation/config/tests/scripts.
- [x] Remove older `lmbd` legacy variables from implementation while keeping notebook processing for older results.
- [ ] Improve structure of code files and directories. Clean up argument handling and variable resolve. Keep the interface simple. Enforce harder standards on the user to reduce confusion. Try to resolve most `TODO` and `XXX` code. For the remaining ones, put them here as explicit items so I can later edit them and give more detailed instructions. Overall, clean up code a bit, remove what's considered overkill, unnecessary, or production-grade code for a research paper. This includes tests. The main reason for this is to keep the repo relatively simple, correct, efficient, reproducible, and extensible by future researchers.

- [x] Hard-break legacy naming migration (`lmbd`/`OPLORA` removal) across core code, HF wiring, configs, scripts, and tests.
- [x] Rename `lmbd` to canonical `prox_reg` in implementation interfaces (including optimizer signatures and runtime knobs) and remove transition aliases.
