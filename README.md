# PSI-LoRA

Code for [Beyond SGD, Without SVD: Proximal Subspace Iteration LoRA with Diagonal Fractional K-FAC](https://arxiv.org/abs/2602.16456).

PSI-LoRA studies low-rank fine-tuning beyond standard LoRA optimizers. The repository includes LoRSum, a memory-efficient proximal subroutine for low-rank updates, and scaled PSI-LoRA, a preconditioned variant built around diagonal fractional K-FAC. The codebase covers synthetic tasks, CIFAR-100, GLUE, SQuAD v2, and WikiText-103 through a mix of lightweight Hydra experiments and Hugging Face training entrypoints.

## Installation

- Python `3.10+`
- Run commands from the repository root

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

Logs, checkpoints, and other run artifacts are written under `output/`.

### Toy Hydra experiment

This path is useful for synthetic and smaller controlled experiments driven by [`src/run.py`](src/run.py).

```bash
python -m src.run \
  task=linear \
  method=lora \
  optimizer=psilora \
  num_epochs=100 \
  lr=0.1 \
  momentum=0.75 \
  lora_rank=8 \
  psilora_iters=1
```

### GLUE with RoBERTa

Use [`scripts/run_roberta.sh`](scripts/run_roberta.sh) for a single GLUE run. Edit the variables near the top of the script, then launch it:

```bash
bash scripts/run_roberta.sh
```

For broader GLUE sweeps across methods and tasks, use [`scripts/run_compare_methods_glue_roberta.sh`](scripts/run_compare_methods_glue_roberta.sh).

### WikiText / GPT-2

Use [`scripts/run_gpt.sh`](scripts/run_gpt.sh) for a single causal language modeling run. Edit the script configuration and run:

```bash
bash scripts/run_gpt.sh
```

For broader WikiText-103 sweeps with GPT-2, use [`scripts/run_compare_methods_wikitext_gpt2.sh`](scripts/run_compare_methods_wikitext_gpt2.sh).

### SQuAD v2 / T5

Use [`scripts/run_t5.sh`](scripts/run_t5.sh) for sequence-to-sequence QA experiments. Edit the variables near the top of the script, then run:

```bash
bash scripts/run_t5.sh
```

For broader SQuAD v2 sweeps, use [`scripts/run_compare_methods_squadv2_t5.sh`](scripts/run_compare_methods_squadv2_t5.sh).

## Methods And Interfaces

### Supported training modes

- `full`
- `lora`
- `lora_one`
- `lora_pro`
- `precond_lora`
- `psilora`
- `psilora_proj`
- `psilora_fista`
- `scaled_psilora`
- `svdlora`
- `svdlora_fista`

### Hydra interface

The toy path uses Hydra overrides through [`src/run.py`](src/run.py):

```text
method=<...> optimizer=<...>
```

Examples include:

- `method=full optimizer=sgd`
- `method=lora optimizer=psilora`
- `method=lora optimizer=scaled_psilora`
- `method=svdlora optimizer=adamw`

### Hugging Face interface

The Hugging Face runners use the canonical split between adapter structure and adapter optimizer:

```text
--adapter_method {full,lora,svdlora}
--adapter_optimizer {default,lora_one,lora_pro,precond_lora,psilora,psilora_proj,psilora_fista,scaled_psilora,svdlora_fista}
```

Adapter runs require `--target_modules`. The repository uses:

- RoBERTa: `query,value`
- GPT-2: `c_attn,c_proj`
- T5: `q,v`

Relevant entrypoints:

- [`src/run_glue.py`](src/run_glue.py)
- [`src/run_clm.py`](src/run_clm.py)
- [`src/run_seq2seq_qa.py`](src/run_seq2seq_qa.py)

## Repository Structure

- [`src`](src): training entrypoints, adapter wiring, optimizer implementations, runtime profiling helpers, and Hydra configs
- [`scripts`](scripts): reproducible launchers, sweep scripts, profiling utilities, and evaluation helpers
- [`tests`](tests): optimizer equivalence, Hugging Face wiring, distributed behavior, and profiling harness coverage
- `notebooks/`: analysis and plotting notebooks

## Evaluation And Profiling

For the 12-run Qwen2.5-1.5B hardware screen (adapter ranks 8/64, sequence lengths
1024/256, four GPUs and fixed low-rank metric rank 4), see
[the launch, measurement and reporting guide](docs/qwen_resource_screen.md).
Its separate report notebooks do not aggregate workloads using the historical
notebook's hardcoded batch/rank settings.

Use [`scripts/run_profile_benchmark.py`](scripts/run_profile_benchmark.py) to profile toy and HF GLUE runs across methods.

```bash
python scripts/run_profile_benchmark.py --dry-run
```

The harness now also emits `report.md` (in addition to `profile.json` and `profile.csv`) and supports before/after deltas:

```bash
conda run -n oplora python scripts/run_profile_benchmark.py \
  --methods psilora,scaled_psilora \
  --seed 1234 \
  --warmup-steps 0 \
  --measured-steps 1 \
  --output-root output/profile_benchmark/bottleneck6_before

conda run -n oplora python scripts/run_profile_benchmark.py \
  --methods psilora,scaled_psilora \
  --seed 1234 \
  --warmup-steps 0 \
  --measured-steps 1 \
  --baseline-root output/profile_benchmark/bottleneck6_before \
  --output-root output/profile_benchmark/bottleneck6_after
```

Use [`scripts/benchmark_async_ddp.py`](scripts/benchmark_async_ddp.py) for sync-vs-async parity and throughput benchmarking under DDP:

```bash
torchrun --standalone --nproc_per_node 2 scripts/benchmark_async_ddp.py \
  --device cuda \
  --output-file output/async_ddp_benchmark/report_ws2_cuda.json
```

Outputs:

- JSON report: `output/async_ddp_benchmark/report_ws2_cuda.json`
- Markdown summary: `output/async_ddp_benchmark/report.md` (default sibling to `--output-file`)

Parity defaults are strict (`--parity-rel-threshold 1e-4`, `--parity-abs-threshold 1e-6`). The benchmark exits non-zero only when parity exceeds thresholds (`status=failed_parity` and non-empty `parity_failed_pairs`). Throughput fields (for example `async_vs_sync_speedup`) are always report-only and never gate pass/fail.

For HF cases, cache env paths are validated before execution (`HF_HOME`, `HF_DATASETS_CACHE`, `TRANSFORMERS_CACHE`). If a configured path is not writable, the harness fails fast with a clear diagnostic instead of overriding your environment.

Use [`scripts/benchmark_hook_vs_lora_grad_stats.py`](scripts/benchmark_hook_vs_lora_grad_stats.py) to measure hook-factor collection overhead against direct LoRA-grad stats:

```bash
python scripts/benchmark_hook_vs_lora_grad_stats.py \
  --device cpu \
  --output-file output/hook_vs_grad_stats/report_cpu_smoke.json

python scripts/benchmark_hook_vs_lora_grad_stats.py \
  --device cuda \
  --output-file output/hook_vs_grad_stats/report_cuda.json
```

Outputs:

- JSON report: `output/hook_vs_grad_stats/report_*.json`
- Markdown summary: `output/hook_vs_grad_stats/report.md` (default sibling to `--output-file`)

Use [`scripts/benchmark_hf_glue_ddp_workers.py`](scripts/benchmark_hf_glue_ddp_workers.py) for true-DDP HF GLUE throughput sweeps across dataloader worker counts:

```bash
python scripts/benchmark_hf_glue_ddp_workers.py \
  --task-name mnli \
  --methods scaled_psilora,scaled_psilora_async \
  --workers 2,4,8 \
  --nproc-per-node 2 \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 1 \
  --max-steps 50 \
  --output-file output/hf_glue_ddp_workers/report_ws2_cuda.json
```

Outputs:

- JSON report: `output/hf_glue_ddp_workers/report_ws2_cuda.json`
- Markdown summary: `output/hf_glue_ddp_workers/report.md` (default sibling to `--output-file`)

Use [`scripts/run_lm_eval.sh`](scripts/run_lm_eval.sh) to evaluate saved GPT-2 checkpoints or adapters with `lm_eval`.

```bash
bash scripts/run_lm_eval.sh output/compare_methods_wikitext_gpt2/seed=0,method=lora,rank=8,lr=2e-3
```

## Citation

If you use this repository, cite the paper:

```bibtex
@article{almansoori2026beyond,
  title={Beyond SGD, Without SVD: Proximal Subspace Iteration LoRA with Diagonal Fractional K-FAC},
  author={Almansoori, Abdulla Jasem and Ivanova, Maria and Veprikov, Andrey and Beznosikov, Aleksandr and Horvath, Samuel and Takac, Martin},
  journal={arXiv preprint arXiv:2602.16456},
  year={2026},
  url={https://arxiv.org/abs/2602.16456}
}
```
