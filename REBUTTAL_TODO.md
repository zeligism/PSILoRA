# Rebuttal TODO

- [x] Implement baseline: LoRA-One.
- [x] Implement baseline: DoRA.
- [x] Implement baseline: GaLore.

- [x] Create a script (or reuse and adapt an existing script) to run the above baselines on one representative setting. See `scripts/run_rebuttal_baselines_mnli.sh`:
  - MNLI at the fixed evaluation budget, or
  - WikiText at the 1,000-step tuning budget.

- [x] Identify and document the main speed bottleneck(s) in the current F-PSILoRA implementation. See `docs/f_psilora_speed_bottlenecks.md`.

- [x] Write a script to compare system-resources usage of all methods on the existing Qwen2.5-1.5B setup under strictly matched conditions. See `scripts/benchmark_qwen_resources.py`:
  - Identical hardware
  - Identical precision
  - Identical sequence length
  - Identical batch size
  - Identical gradient accumulation
  - Identical rank
  - Identical number of measured steps
  - At least 20 warm-up steps and 100 measured steps
  - Synchronize CUDA before timing
  - Reset peak-memory statistics immediately before the measured region
  - Report peak memory as the maximum across devices

- [x] Include the following methods in the resource trade-off comparison:
  - LoRA + AdamW
  - RPLoRA
  - LoRA-Pro
  - RSVDLoRA
  - F-PSILORA (r_f=0)
  - F-PSILORA (r_f=r)
  - LoRA-One
  - DoRA
  - GaLore

- [x] Create a notebook to visualize comparison results and produce a summary table with columns. See `notebooks/plot_qwen_resource_comparison.ipynb`:
  - Method
  - Validation loss
  - Peak allocated GPU memory
  - Peak reserved memory
  - Time/step
  - Tokens/s
  - Optimizer-state tensor size
  - Largest batch size that fits at fixed sequence length
