# Qwen efficiency crossover experiments

## Four-GPU batch/context ablation (2026-10-07)

Requested hardware-only screen fixes adapter rank and metric rank to **128**,
with `up_proj,down_proj`, alpha 128, Qwen2.5-1.5B snapshot
`8faed761d45a263340a0528343f099c05c9a4323`, WikiText-103 raw v1, BF16 base/FP32
adapters, gradient checkpointing, and accumulation 1. Seed 0; 50 profiler
warmup plus 100 measured updates (150 training updates). Low-rank refresh 5,
original clipping, no compilation or experimental transforms. F implementations
omit ordinary adapter gradients; AdamW is fused. Default method-specific rates
remain unchanged: AdamW 5e-4, F 0.2. This is not a convergence experiment.

Use the same four initially unused A6000 GPUs 0,2,3,4 for every case, sequentially.
The crossed cells are device batch 1/8 and context 256/1024, with global sequence
batch 4/32. Do not token-match by increasing accumulation: that changes retained
factor geometry. Compare quality only within a cell, since token budgets and
evaluation context differ between cells. Keep failed/OOM cases visible.

The raw low-rank factor budget at r_f=r is comparable to AdamW moments, but
complete registered state additionally includes transformed-metric descriptors
and cached tensors. Report direct tensor state and additional nested state
separately, with storage deduplication; the direct partition is not strictly
raw metric factors only. Final state/scratch snapshots are not CUDA peaks.

The initial `output/qwen_batch_context_rf128_20261007/` attempts all failed with
NCCL timeouts and contain no usable memory measurements. A standalone four-rank
scalar all-reduce on GPUs 0,2,3,4 reproduced timeouts/incorrect results; this is
not a model or F-specific failure. Setting **NCCL_P2P_DISABLE=1** passed scalar
and 75,235,328-element FP32 all-reduces, checking every value via min/max on all
ranks. The large-buffer check took about 0.19-0.20 s including checks. The exact
underlying driver/hardware cause is not established. All retries use the same
non-P2P transport, recorded in configs; do not compare their runtime to earlier
default-transport runs. Preserve the initial failures separately.

Retry output root: `output/qwen_batch_context_rf128_20261007_nop2p/`. Exact per-case commands,
seed, workload and GPU assignment are written in `<cell>/<method>/run_config.json`.
Base revision: `882e7d7007c9379d5dc7b96992a22fee0d516923`, with working-tree
benchmark/reporting changes. No production optimizer math or notebook edits.

Exact launch protocol:

```bash
conda activate oplora
export CUDA_VISIBLE_DEVICES=0,2,3,4 NCCL_P2P_DISABLE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for batch in 1 8; do
  for length in 256 1024; do
    for method in lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad; do
      python scripts/benchmark_qwen_resources.py \
        --output-root output/qwen_batch_context_rf128_20261007_nop2p/b${batch}_l${length} \
        --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
        --methods "$method" --adamw-implementation adamw_torch_fused --resource-accounting \
        --num-gpus 4 --ddp-timeout 180 --rank 128 --metric-rank 128 \
        --precondition-frequency 5 --target-modules up_proj,down_proj \
        --block-size "$length" --global-batch-size "$((4 * batch))" \
        --per-device-train-batch-size "$batch" --warmup-steps 50 --measured-steps 100 \
        --seed 0 --preprocessing-num-workers 8
    done
  done
done
```

Primary endpoint: warmup-inclusive peak allocated memory, maximum per device
over all four ranks, and signed saving against each cell's AdamW baseline.
Also report measured-window/reserved peaks, direct/nested/full registered
state, exclusive scratch, and within-cell validation loss. Isolate batch and
context effects in percentage points and report their interaction. Do not
replace rank-128 metric results with the earlier fixed-metric-rank-8 pilot.

### Observed direct and retained state

The completed batch-1/context-256 cell verifies the comparable direct-state
budget requested by the user. Values below are final rank-0 snapshots, not
peaks; memory comparisons use worst-device allocator peaks separately.

| Method | Direct tensor state MiB | Additional nested state MiB | Full registered state MiB | Exclusive scratch MiB |
| --- | ---: | ---: | ---: | ---: |
| Fused AdamW | 574.000 | 0.000 | 574.000 | 0.000 |
| Diagonal F, no adapter gradients | 6.727 | 0.000 | 6.727 | 17.500 |
| Low-rank F, r_f=r=128, no adapter gradients | 578.484 | 599.320 | 1177.805 | 0.000 |

Thus the low-rank direct budget is approximately the same as AdamW, but the
current implementation retains transformed-metric descriptor caches. Zero
registered low-rank scratch does not imply zero temporary/hook memory.

Low-rank at batch 8/context 256 failed after 34 completed updates with
`torch.linalg.solve: The solver failed because the input matrix is singular`
on all four ranks. The traceback locates it in raw metric ALS refresh:
`distributed_low_rank_metric_sum -> _solve`, called by
`_update_lowrank_metric_factor_lorsum`. Preserve it as a numerical failure,
not an OOM or a zero-memory observation. No learning-rate, damping or rank
change was made to repair that cell. The final batch-8/context-1024 cell
completed unchanged. In total, 11/12 requested cases completed; none OOMed.

### Complete measured table

Values are maximum **per-device** PyTorch allocator peaks over all four ranks,
not summed or NVML process memory. Including-warmup allocated peak is the
primary endpoint; measured allocated/reserved peaks exclude the first 50
updates. Training peaks exclude final validation. All successful cases have
four validated profiles/snapshots, 100 measured updates, and final evaluation.
N/A is retained for the numerical failure, not replaced with a partial peak.

| Device batch | Context | Method | Including-warmup allocated GiB | Measured allocated GiB | Measured reserved GiB | Validation loss |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 256 | Fused AdamW | 4.542636 | 4.542636 | 6.566406 | 2.438453 |
| 1 | 256 | Diagonal F, no adapter gradients | 3.793255 | 3.793255 | 4.287109 | 2.454480 |
| 1 | 256 | Low-rank F, r_f=r, no adapter gradients | 4.919796 | 4.919796 | 5.566406 | 2.460229 |
| 1 | 1024 | Fused AdamW | 5.843929 | 5.843929 | 8.589844 | 2.210959 |
| 1 | 1024 | Diagonal F, no adapter gradients | 5.650093 | 5.650093 | 6.830078 | 2.226631 |
| 1 | 1024 | Low-rank F, r_f=r, no adapter gradients | 6.736473 | 6.736106 | 7.593750 | 2.215649 |
| 8 | 256 | Fused AdamW | 7.671648 | 7.671648 | 10.625000 | 2.396855 |
| 8 | 256 | Diagonal F, no adapter gradients | 8.095182 | 8.095182 | 10.267578 | 2.421586 |
| 8 | 256 | Low-rank F, r_f=r, numerical failure | N/A | N/A | N/A | N/A |
| 8 | 1024 | Fused AdamW | 18.627502 | 18.627502 | 23.333984 | 2.182599 |
| 8 | 1024 | Diagonal F, no adapter gradients | 22.824230 | 22.824230 | 30.767578 | 2.205498 |
| 8 | 1024 | Low-rank F, r_f=r, no adapter gradients | 23.424160 | 23.424160 | 26.894531 | 2.191207 |

Signed percentage savings against each cell's AdamW including-warmup peak:

| Device batch | Context | Diagonal saving | Low-rank saving |
| ---: | ---: | ---: | ---: |
| 1 | 256 | +16.50% | -8.30% |
| 1 | 1024 | +3.32% | -15.27% |
| 8 | 256 | -5.52% | N/A |
| 8 | 1024 | -22.53% | -25.75% |

Full registered state is constant across successful cells: AdamW 574.000 MiB,
diagonal 6.727 MiB, low-rank 1177.805 MiB/device. Diagonal exclusive registered
scratch grows with local tokens: **17.5/70/140/560 MiB** for
(batch,context)=(1,256)/(1,1024)/(8,256)/(8,1024). This documents a real
workspace contribution; it is not an exclusive attribution of peak memory.
Low-rank registered scratch remains zero, while unregistered temporaries and
hook factors still contribute to its peak.

Low-rank context growth at batch 1 changes savings by **-6.970 percentage
points**; batch growth at context 1024 changes savings by **-10.477 points**.
Its complete interaction cannot be calculated because batch 8/context 256
failed. Do not impute that entry or substitute r_f=8.

These are seed-0, 150-update hardware results, not calibrated or repeated
paper-quality convergence evidence. Compare validation only within each
cell; different contexts and token budgets are different quality workloads.
Neither BF16 nor checkpointing was varied, so this grid does not identify
either as the cause of the numerical failure.

Combined report:
`output/qwen_batch_context_rf128_20261007_nop2p/peak_memory_summary.json`.
It preserves all 12 configs and N/A rows; completed cases retain all rank peaks.
Generate it with:

```bash
conda activate oplora && python scripts/benchmark_qwen_resources.py \
  --summarize-peak-memory --allow-incomplete \
  --output-root output/qwen_batch_context_rf128_20261007_nop2p
```

Strict mode still rejects incomplete cases; the opt-in mode does not suppress
missing-snapshot or measured-step mismatch checks for completed cases. All 55
focused benchmark/reporting and HF callback tests pass. Production optimizer
math and the user notebooks are unchanged.

### Completed diagonal allocation contrasts

Warmup-inclusive maximum allocated GiB/device across four ranks; positive
percentages mean less memory than the cell's fused AdamW baseline. All four
diagonal cases completed 150 updates and evaluation.

| Device batch | Context | AdamW GiB | Diagonal F GiB | Diagonal saving |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 4.542636 | 3.793255 | +16.50% |
| 1 | 1024 | 5.843929 | 5.650093 | +3.32% |
| 8 | 256 | 7.671648 | 8.095182 | -5.52% |
| 8 | 1024 | 18.627502 | 22.824230 | -22.53% |

Increasing batch 1 to 8 changes the saving by -22.017 percentage points at
context 256 and -25.847 points at context 1024. Increasing context 256 to 1024
changes the saving by -13.180 points at batch 1 and -17.009 points at batch 8.
Average batch/context effects are **-23.932/-15.094 percentage points**;
the difference-in-differences interaction is **-3.829 points**. These contrasts
use different fold changes (8x batch versus 4x context), one seed, and the fixed
rank/target configuration; they do not establish general per-unit sensitivities
or isolate the effect sizes of rank/targets themselves.

At the small cell, diagonal F saves 0.749381 GiB. At the large cell, it uses
4.196728 GiB more than AdamW. Thus the effect is not only denominator dilution:
the signed absolute difference reverses as well. The fixed optimizer-state
advantage is insufficient to predict training peak memory. Do not attribute
the entire difference to a particular buffer without phase-level allocation
measurements.

## Peak-memory confirmation on this server (2026-10-06)

Requested follow-up prioritizes measured peak CUDA allocation, not runtime.
Qwen2.5-1.5B is available locally at snapshot
`8faed761d45a263340a0528343f099c05c9a4323` under
`/home/abdulla.almansoori/data/.cache/huggingface/hub/`.
Code base revision: `882e7d7007c9379d5dc7b96992a22fee0d516923`, with the existing
working-tree benchmark/reporting changes. No production optimizer math changes.

Common configuration: seed 0, WikiText-103 raw v1, `up_proj,down_proj`, adapter
rank 128 and alpha 128, BF16 base/FP32 adapters, checkpointing, context 256,
device sequence batch 1, accumulation 1, 250 updates (50 timing warmup plus
200 measured). F methods use no ordinary adapter autograd gradients, original
`bf16_output` clipping, beta1 0; low-rank uses metric rank 8, refresh 5.
AdamW is fused, LR 5e-4; F default LR 0.2. No experimental norm reduction,
descriptor batching, shared-input reuse or projection compilation is enabled.
This is an untuned hardware benchmark, not a convergence comparison.

### Completed single-GPU result

Physical A6000 GPU 4 was unused at launch. Peak values are PyTorch allocated
memory, not NVML usage or reserved memory. Including-warmup allocated peaks
equal the measured peaks in all three cases. Evaluation is excluded from peaks.

| Method | Peak allocated GiB | Saving vs AdamW | Registered state MiB | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| Fused LoRA+AdamW | 4.263339 | reference | 574.000 | 2.464763 |
| Diagonal F, no adapter gradients | 3.793255 | 11.026% | 6.727 | 2.484059 |
| Low-rank F, no adapter gradients | 3.855206 | 9.573% | 87.507 | 6.452756 |

Diagonal also has 17.5 MiB exclusive reusable scratch. Low-rank has no tensors
in that scratch registry; this does not mean its temporary or hook memory is
zero. State and scratch values are final storage-deduplicated snapshots, not
peaks, and do not include parameters, gradients or hook factors.

The low-rank default LR is unstable over 250 updates here. A disclosed follow-up
at LR **0.05**, with identical geometry/rank/cadence/seed, preserves the exact
3.855206 GiB peak but ends at validation loss **2.828032**, still worse than
AdamW. Do not present the low-rank memory reduction as a quality-preserving win
at either rate. Diagonal's close short-run loss likewise does not prove matched
convergence or matched-quality memory superiority.

Artifacts under `output/qwen_peak_memory_benchmark_20261006/`:
`mlp_r128_l256_ws1_seed0/` and `mlp_r128_l256_ws1_lr005_seed0/`.
Each contains `peak_memory_summary.json`; per-method directories contain exact
seed/config/command in `run_config.json`, logs, trainer results, synchronized
profiles and final `resource_snapshot.rank0.json`.

Exact single-GPU command:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python scripts/benchmark_qwen_resources.py \
  --output-root output/qwen_peak_memory_benchmark_20261006/mlp_r128_l256_ws1_seed0 \
  --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
  --methods lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad \
  --adamw-implementation adamw_torch_fused --resource-accounting \
  --num-gpus 1 --rank 128 --metric-rank 8 --precondition-frequency 5 \
  --target-modules up_proj,down_proj --block-size 256 \
  --global-batch-size 1 --per-device-train-batch-size 1 \
  --warmup-steps 50 --measured-steps 200 --seed 0 --preprocessing-num-workers 8
```

For the lower-LR confirmation, only select `f_psilora_rfr_no_grad`, add
`--learning-rate f_psilora_rfr_no_grad 0.05` and use the `ws1_lr005` output root.
The recorded command is authoritative.

The first two-GPU attempt used physical GPUs 0,1 after repeated checks showed
no compute processes. Low-rank completed, but the following diagonal run stalled
for over nine minutes at the pre-model dataset-cache/distributed boundary.
Only our workers were stopped. Keep `mlp_r128_l256_ws2_seed0/` as an interrupted
attempt, not a complete comparison; its logs alone do not establish a GPU fault.

The retry uses physical GPUs **1,4**, again verified unused, a fresh output root
`mlp_r128_l256_ws2_gpus14_seed0/`, and explicit `--ddp-timeout 180`. All memory-
relevant geometry is unchanged. It preserves local batch/tokens, so global
sequence batch is 2 rather than 1. Compare quality within each GPU count: the
two-GPU run processes twice the training tokens.

Exact two-GPU retry command:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1,4 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python scripts/benchmark_qwen_resources.py \
  --output-root output/qwen_peak_memory_benchmark_20261006/mlp_r128_l256_ws2_gpus14_seed0 \
  --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
  --methods lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad \
  --adamw-implementation adamw_torch_fused --resource-accounting \
  --num-gpus 2 --ddp-timeout 180 --rank 128 --metric-rank 8 --precondition-frequency 5 \
  --target-modules up_proj,down_proj --block-size 256 \
  --global-batch-size 2 --per-device-train-batch-size 1 \
  --warmup-steps 50 --measured-steps 200 --seed 0 --preprocessing-num-workers 8
```

Use `--summarize-peak-memory --output-root <completed-root>` to produce a report.
It requires complete profiles/snapshots and matching measured-step counts,
reports the maximum per-device allocated peak across ranks (not their sum), and
keeps all per-rank values plus including-warmup peaks. It does not hide bootstrap
allocation spikes or conflate final state snapshots with peak memory.

The fresh retry completed all three methods on physical GPUs 1/4. Every case
has two completed profiles/snapshots, 200 measured updates after 50 warmup
updates, and final evaluation. Both ranks have identical peaks; the headline
is the maximum per-device value, not a sum. Including-warmup peaks equal the
measured peaks for all three methods.

| Two-GPU method | Peak allocated GiB/device | Reduction vs AdamW | Registered state MiB/device | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| LoRA + fused AdamW | 4.542636 | baseline | 574.000 | 2.447389 |
| Diagonal F, no adapter gradients | 3.793255 | 16.50% | 6.727 | 2.453575 |
| Low-rank F, no adapter gradients, LR 0.2 | 3.855206 | 15.13% | 87.507 | 3.140948 |

AdamW's allocated peak increased by 286 MiB relative to the one-GPU cell;
the two F peaks were unchanged. Allocator-reserved peaks were 6.566406,
4.287109, and 4.199219 GiB/device, respectively. Registered state excludes
parameters, gradients, hook caches, and temporary allocations; it is not
peak memory. Diagonal F additionally registered 17.5 MiB of exclusive scratch.
Zero registered low-rank scratch does not mean zero temporary/hook memory.

Quality comparisons are within each GPU-count cell, since the two-GPU run
processes twice as many training tokens at the same update count. The diagonal
loss is close to AdamW in this seed, but this is not a convergence certification.
Low-rank loss remains substantially worse; together with the disclosed one-GPU
LR 0.05 follow-up, these results support a peak-memory advantage, not a
quality-preserving low-rank configuration.

The validated report is
`output/qwen_peak_memory_benchmark_20261006/mlp_r128_l256_ws2_gpus14_seed0/peak_memory_summary.json`.
Generate it with:

```bash
conda activate oplora && python scripts/benchmark_qwen_resources.py \
  --summarize-peak-memory \
  --output-root output/qwen_peak_memory_benchmark_20261006/mlp_r128_l256_ws2_gpus14_seed0
```

## Revised recommendation after the resource screen (2026-10-06)

The original crossed Q/V screen below is retained as the historical design,
not the next recommended run. Its rank-64, metric-rank-4 state saving was only
about 55 MiB per GPU; base weights, activations and retained factors dominated
whole-model peaks. Low-rank ran 2.09-2.30 times slower than AdamW. Shortening
context did not remove fixed optimizer costs. Do not repeat that screen with
even shorter contexts or promise that an increased batch will improve memory.

### Concrete local finding: widen the adapted layers, not the model

Keep Qwen2.5-1.5B pretrained weights unchanged. Target `up_proj,down_proj`, two
standard MLP adapters per layer: still 56 modules, but dimension sum rises from
136,192 for Q/V to 587,776. This increases absolute state savings without
increasing the number of per-module optimizer calls. It also increases dense
clipping arithmetic, so it is a memory regime, not a predicted runtime win.

One completed full-training pilot used physical A6000 GPU 1, seed 0, adapter
rank 128, metric rank 8, refresh 5, length 256, device/global sequence batch 1,
accumulation 1, BF16 base, FP32 adapters, checkpointing and alpha/r=1. Each case
ran 120 updates: 20 timing warmup plus 100 measured. Full validation, test unused.

| Method | Step ms | Peak allocated GiB | Validation loss |
| --- | ---: | ---: | ---: |
| LoRA + AdamW (unfused) | 219.600 | 4.29349 | 2.47393 |
| Diagonal F, no adapter gradients | 317.778 | 3.79325 | 2.49270 |
| Low-rank F, no adapter gradients | 378.058 | 3.85521 | 2.56192 |
| Low-rank F, ordinary adapter gradients | 437.170 | 3.92958 | 2.56464 |

This is an actual 11.7% / 10.2% peak reduction for diagonal / low-rank F, but
both are slower and have worse short-run loss with untuned defaults. It is
not a convergence or time-to-quality win. The no-gradient low-rank pair saved
59.1 ms/update in this run; execution order and shared-server noise still need
controls before attributing that whole difference to redundant gradients.

A seed-1 reverse-order repeat completed with final full-state accounting and
fused AdamW. AdamW measured 239.6 ms / 4.26334 GiB; diagonal no-gradient F
322.2 ms / 3.79325 GiB; low-rank no-gradient F 439.8 ms / 3.85521 GiB.
Peak savings reproduce (11.0% / 9.6%). The no-gradient runtime saving does not:
ordinary-gradient low-rank measured 390.0 ms, with continuous synchronized-window
timing 430.4 ms versus 441.3 ms for no-gradient. Do not claim a reproducible
59 ms optimization. No-gradient still removes unused gradient storage/work.
Final registered low-rank state measured **87.507 MiB**. Compiled no-gradient
diagonal F measured 329.9 ms, slower than uncompiled 322.2 ms; keep compilation
out of this recommendation. Artifacts: `mlp_r128_l256_ws1_seed1/` below the same
pilot root. All headline methods still have an unfavorable runtime tradeoff.

Estimated registered state at this geometry: AdamW 574.0 MiB, diagonal F
6.727 MiB, low-rank F about 87.50 MiB including descriptor caches. The old
direct-tensor counter reports only 40.359 MiB for low-rank: do not publish that
as complete state. `estimate_resource_terms` reproduces the earlier screen's
state figures and additionally reports a hook-factor upper bound. Neither
the state formulas nor that upper bound predict CUDA peak.

Artifacts: `output/qwen_screen_design_pilot/mlp_r128_l256_ws1_seed0/`.
Every method directory contains its seed/config/exact command in `run_config.json`,
the synchronized `profile.json`, logs and final trainer results. The pinned
checkpoint is `8faed761d45a263340a0528343f099c05c9a4323`.

### Recommended allocation of the remote run

Prioritize a **single-GPU memory frontier**, a common PEFT deployment. The
current compiled diagonal projection is single-process only; removing DDP is
a disclosed workload choice, not a multi-GPU speed claim. Use the same idle
physical GPU for all comparators. Freeze targets to `up_proj,down_proj` and
context to 256 for every cell, rather than changing the quality task.

| Cell | Adapter rank | Local sequence batch | Accumulation | Purpose |
| --- | ---: | ---: | ---: | --- |
| A | 64 | 1 | 1 | Lower-rank crossover control |
| B | 128 | 1 | 1 | Primary, locally verified memory regime |
| C | 128 | 4 | 1 | Amortization control; hook memory may erase the benefit |

Use three explicitly labeled implementations per cell: fused LoRA+AdamW,
diagonal F with no adapter autograd gradients, and low-rank F with no adapter
autograd gradients, fixed metric rank 8 and refresh 5. Use compiled diagonal
only after a separate workload-specific speed gate; the local pilot did not
show a speed benefit. Keep ordinary-gradient F results
as an implementation control, not the main optimized implementation.
Do not silently enable the clipping probe or shared-input metric probe.

If constrained to one cell, choose **B**, repeat seeds 0/1 with reversed method
order, and spend the rest of the budget on equal-budget LR calibration and
longer validation. Do not spend the only opportunity on an untested larger
checkpoint, rank 256, or a broad grid. Cell C has four times the token budget
per update; compare quality within each cell, not after equal steps across B/C.

Before headline runs, calibrate two rates per method on the same training
tokens/validation split: AdamW `2e-4,5e-4`; diagonal F `0.05,0.2`; low-rank F
`0.05,0.2`. These are prospective candidates, not validated best rates. Select
by validation loss, never test loss, and record all tried rates. Freeze the
selected rate for each method/cell before the repeated headline runs. A short
screen without this calibration must be labeled hardware-only.

Primary endpoints: postwarmup and including-warmup CUDA peak allocated, full
registered tensor-storage snapshot including cached descriptors, exclusive
scratch, and state/scratch union. Secondary: tokens/s, synchronized step time,
continuous synchronized-window time, validation loss/perplexity and the
runtime penalty per GiB saved. A fitting-batch or time-to-quality claim needs
a measured batch boundary or longer matched-token learning curves, respectively.

Example primary-cell command, **after** calibrating the rates and replacing
the GPU/model path with the remote server's actual resources:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  python scripts/benchmark_qwen_resources.py \
  --output-root output/qwen_resource_screen_v2/mlp_r128_b1_seed0 \
  --model Qwen/Qwen2.5-1.5B \
  --methods lora_adamw f_psilora_rf0_no_grad f_psilora_rfr_no_grad \
  --adamw-implementation adamw_torch_fused --resource-accounting \
  --num-gpus 1 --rank 128 --metric-rank 8 --precondition-frequency 5 \
  --target-modules up_proj,down_proj --block-size 256 \
  --global-batch-size 1 --per-device-train-batch-size 1 \
  --warmup-steps 50 --measured-steps 200 --seed 0 \
  --learning-rate lora_adamw 5e-4 \
  --learning-rate f_psilora_rf0_no_grad 0.2 \
  --learning-rate f_psilora_rfr_no_grad 0.2
```

The rates shown are starting defaults, not calibration results. Repeat seed 1
with reversed method order and a fresh output root; record GPU topology/software
and code revision. `--resource-accounting` writes one final
`resource_snapshot.rank0.json`, outside the timing window. It includes an
actual storage-deduplicated state/scratch union and a timer spanning the same
synchronized measured updates, including between-step host work. It is not a
profiler-disabled throughput measurement, and its final storage values are not
sampled maxima. Standard per-step direct-state metrics remain shallow. Recursive
accounting is intentionally not repeated inside every timed update.

### Runtime findings and next implementation targets

The earlier four-GPU production host windows located low-rank excess in ALS
refresh (+61 ms amortized), transformed descriptors (+24 ms), and every-step
projection (+42 ms). These are unsynchronized call windows, not exclusive CUDA
kernel times. Independent instrumented intervals support these regions but
have a large observer effect; see the detailed runtime document.

In the new single-GPU no-gradient low-rank pilot, host counters measured
projection 60.9 ms, clipping 26.1 ms, raw ALS 21.5 ms, descriptor refresh 20.7 ms
per update. Diagonal measured projection 37.9 ms and clipping 26.2 ms.
These are useful controlling code paths, not an additive wall-time attribution.

The clipping path reconstructs each BF16 dense gradient, then creates a full
FP32 copy and a full FP32 squared tensor. A benchmark-only single-packet
`vector_norm` candidate uses row-wise FP32 norm reductions on the same rounded
BF16 GEMM output, avoiding both full FP32 temporaries. Numerical scale checks
and 20-update clipped trajectories for both metric types pass; multiple packets
retain the original path. It is not a sampled-gradient or
changed clipping-threshold recipe. Production optimizer math is untouched.

An isolated A6000 CUDA-event check of 28 up/down pairs, N=256, reversed order,
three warmup calls/shape and ten measured blocks/order found reference
26.015/25.731 ms versus row-norm 7.941/7.954 ms. Temporary peak fell from
105.002 to 26.318 MiB; GPU norm relative error was 1.19e-7 on both shapes.
Seed 1; configuration exactly as the primary pilot. This is a clipping-only
saving of about 18 ms, not a full-step speedup. The full training commands and
configurations are in the artifact directories below; numerical regression
command is `python -m pytest -q tests/test_qwen_resource_benchmark.py -k norm`
after `conda activate oplora`.

Exact isolated check (no training data; scope and seed are explicit):

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 python - <<'PY'
import sys, statistics, torch
sys.path.insert(0, "scripts")
from src.psilora.optimizers.base import LoRAFactorBatch
from benchmark_lowrank_inverse_cache import install_single_packet_norm_probe
torch.manual_seed(1)
batches = [LoRAFactorBatch([torch.randn(256, inside, device="cuda", dtype=torch.bfloat16)],
              [torch.randn(256, outside, device="cuda", dtype=torch.bfloat16)])
       for inside, outside in ((1536, 8960), (8960, 1536))]
reference = LoRAFactorBatch.grad_norm_square
install_single_packet_norm_probe()
candidate = LoRAFactorBatch.grad_norm_square
for name, operation in (("reference", reference), ("row_norm", candidate),
            ("row_norm_repeat", candidate), ("reference_repeat", reference)):
  for unused in range(3):
    for batch in batches:
      operation(batch, clip_norm_mode="bf16_output", return_tensor=True)
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()
  baseline = torch.cuda.memory_allocated()
  durations = []
  for unused in range(10):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for layer in range(28):
      for batch in batches:
        operation(batch, clip_norm_mode="bf16_output", return_tensor=True)
    end.record()
    end.synchronize()
    durations.append(start.elapsed_time(end))
  print(name, "CUDA ms", statistics.median(durations), "temporary MiB",
      (torch.cuda.max_memory_allocated() - baseline) / 2**20)
PY
```

The first `vector_norm_seed1/` attempt was **inactive**: it patched
`src.psilora.optimizers.base`, whereas HF used the distinct
`psilora.optimizers.base` class. Keep these artifacts but exclude them from
candidate comparisons. The corrected entry resolves the actual optimizer's
base class and records optimized/fallback call counts. Every corrected measured
update confirmed 56 optimized calls and zero fallbacks.

| Seed-1 low-rank F, no gradients | Step ms | Clipping host ms | Validation loss |
| --- | ---: | ---: | ---: |
| Fresh unchanged reference | 423.442 | 35.193 | 2.565174 |
| Active row-norm candidate | 351.393 | 11.579 | 2.635509 |

The candidate **fails the low-rank quality gate**: perplexity is about 7.3%
worse in this short run despite tight norm/trajectory unit checks. Do not
attribute all 72 ms wall-time change to clipping, and do not adopt this candidate
in the one-shot screen. The same candidate's diagonal pilot measured 317.441 ms,
clipping 13.261 ms and loss 2.496218, versus earlier reference 322.173 ms,
clipping 26.140 ms and loss 2.504653. Both whole-model peaks stayed unchanged.
Small reduction-order changes are not bitwise equivalence; the exact source of
the low-rank trajectory sensitivity has not been diagnosed. Retain original
clipping until a safer implementation passes actual training quality.
Artifacts: `vector_norm_fixed_seed1/` and `reference_repeat_seed1/` below the
pilot root; seed/rank/rates/cadence and exact commands are recorded per case.

Other measured fixed-recipe improvements remain modest: shared Q/V input
metrics recovered 20-28 ms/update at r=k=8 on four GPUs. The MLP targets here
do not share inputs, so do not assume that benefit transfers. Compressing
metric Grams and grouping independent projection halves remain unmeasured
opportunities, not part of the resource-screen recommendation.

## Objective

Find a useful workload regime where F-PSILoRA reduces optimizer state, measured
CUDA peak allocated memory, or time to a matched quality target. This is a
prospective plan, **not a claim that these configurations already outperform
LoRA+AdamW**. Change the workload for every comparator identically and retain
the original rank-8, sequence-1024 result as an anchor.

The highest-priority axis is **adapter rank versus locally retained tokens**,
not pretrained model width. Use diagonal F first, then a small fixed curvature
rank rather than automatically growing metric rank with adapter rank.

## Why these knobs

Let $S=m+n$, adapter rank $r$, metric rank $k$, and retained factor rows $N$.
For the resource recipe's FP32 adapters/state and minimum rank-one momentum:

- AdamW moments: approximately $2rS$ FP32 elements.
- Current diagonal F state: $3S$ elements.
- Current additive low-rank F state including full-rank descriptor caches:
  approximately $(7+4k)S+4k^2+4k$ elements.
- Input/output factor storage and staging grow with $NS$, not just $rS$.
- Projection work contains $NrS$, $r^2S$, and rank-sized solve terms; higher
  $r$ is **not** a free runtime win.
- Effective dense-gradient clipping additionally scales with $Nmn$.

These are state/complexity estimates, not an exact peak-memory model. Parameter
and gradient storage, saved model activations, factor aliasing, reusable scratch
and CUDA allocator behavior also matter. The hook path caps retained rows at
16384; tests should avoid depending on that cap to appear more efficient.

With gradient accumulation $a$, local sequence batch $b$, and length $L$,
the nominal retained row budget is $N=abL$. Shortening $L$ while increasing
$b$ or $a$ to preserve the same token batch can leave $N$ unchanged and erase
the main optimizer-factor memory benefit. Therefore first measure the crossover
with $b=1,a=1$ and explicitly disclose that global tokens per update vary with
$L$.

At $r=64$, diagonal core state is about 97.7% smaller than AdamW moments. With
$k=4$, the leading cached low-rank state term is $23S$, versus AdamW's $128S$,
about 82% smaller before the small $k^2$ term. At $r=8,k=4$ the low-rank term
exceeds AdamW: this control is valuable, not an unfavorable result to omit.

## Stage 1: crossed rank/sequence screen

Use the same Qwen2.5-1.5B checkpoint, WikiText-103, BF16 base execution,
FP32 adapters, `q_proj,v_proj`, and four explicitly selected idle GPUs.

| Adapter rank | Sequence length | Device batch | Accumulation | Global sequence batch | Tokens/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 1024 | 1 | 1 | 4 | 4096 |
| 8 | 256 | 1 | 1 | 4 | 1024 |
| 64 | 1024 | 1 | 1 | 4 | 4096 |
| 64 | 256 | 1 | 1 | 4 | 1024 |

Run three methods in every cell:

1. LoRA+AdamW.
2. Diagonal F-PSILoRA.
3. Low-rank F-PSILoRA with **fixed $k=4$**, refresh every five steps.

This is 12 runs at one seed. Use seed 0, 50 profiler warmup steps and 200
measured steps for screening. The existing launcher preserves its current
learning rates as starting points, but these must be tuned at the new ranks
with equal tuning budgets before drawing quality or time-to-quality claims.
PEFT scaling remains `alpha/r=1` for every adapter rank.

Exact executable screen command, after checking the selected GPUs are idle:

```bash
conda activate oplora
for rank in 8 64; do
  for length in 256 1024; do
    CUDA_VISIBLE_DEVICES=1,2,3,4 python scripts/benchmark_qwen_resources.py \
      --methods lora_adamw f_psilora_rf0 f_psilora_rfr \
      --rank "$rank" --metric-rank 4 --precondition-frequency 5 \
      --block-size "$length" --num-gpus 4 \
      --per-device-train-batch-size 1 --global-batch-size 4 \
      --warmup-steps 50 --measured-steps 200 --seed 0 \
      --output-root "output/qwen_efficiency_regimes/qv_r${rank}_l${length}_k4_ws4_seed0" \
      || break 2
  done
done
```

Add `--dry-run` to inspect commands without launching training. Each launched
method writes its resolved command and token budgets to `run_config.json`.
The launcher refuses to reuse a recorded case directory with a different
command. Legacy completed artifacts without this file cannot be verified;
use new output roots rather than relying on their completion markers.

The historical `f_psilora_rfr` method identifier is retained for compatibility,
but **with `--metric-rank 4` its actual label must be $r_f=4$, not $r_f=r$**.
The configuration artifact is authoritative.

## Stage 2: refine the promising cell

If higher-rank/shorter-context cases improve the measured frontier:

- Add rank 32 at length 256 to find a less expensive projection regime.
- Add rank 64 at length 128 to test a more state-dominated workload.
- Compare fixed $k=4$ and $k=8$, with diagonal as the zero-correction control.
- Compare refresh cadence 5 and 10; accept 10 only if quality remains useful.
- Repeat reference and no-LoRA-autograd variants, clearly labeled. The launcher
  supports `f_psilora_rf0_no_grad` and `f_psilora_rfr_no_grad`.
- Repeat with all seven standard attention/MLP targets on **every method**:
  `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`.

Adapting attention plus MLP is a common, useful richer-PEFT workload. It increases
absolute AdamW state savings, but also increases factor retention, clipping work
and per-module launches; a peak-memory or runtime win is still an experiment,
not a consequence of counting optimizer state.

The strongest candidate for a **visible peak-memory crossover** is rank 64,
length 128, device batch 1, accumulation 1, all seven targets, diagonal F.
The less aggressive first candidate is rank 32/64, length 256, Q/V only.
The no-gradient implementation variant is also worth measuring because it
avoids unused adapter-gradient work, but it does not remove hook factor storage.

Additional launcher controls (all preserve defaults when omitted):

- `--metric-rank K`: independent absolute low-rank metric budget; converted to
  the training runner's `K / adapter_rank` multiplier. It affects low-rank F
  only. Select the diagonal method for zero correction rank.
- `--precondition-frequency F`: low-rank metric refresh interval.
- `--target-modules CSV`: matched adapter targets for all compared methods.
- `--no-gradient-checkpointing`: an optional **matched** checkpointing ablation;
  default remains enabled. Do not disable it only for one method.

Keep first-moment settings, clipping definition, BF16 clipping implementation,
and method-specific recipe choices disclosed. The built-in compiled diagonal
projection is single-process only; its presence in a multi-GPU command does not
establish compiled DDP speedup. Use competitive AdamW implementations when
making broad speed claims, not only an unnecessarily slow baseline.

## Stage 3: pretrained width/model-size generalization

Repeat a promising configuration on Qwen2.5-3B, then 7B if resources allow,
using `--model`. Never change `hidden_size` on the 1.5B checkpoint and present
the result as the same pretrained model. A wider synthetic model is a separate
mechanism benchmark, not a pretrained quality comparison.

Width alone scales both the main state saving and factor overhead with $S$;
it does not improve their leading ratio. Larger models also increase frozen
weight memory and dense clipping cost. Their large forward/backward cost can
make optimizer overhead appear relatively smaller without making the optimizer
itself faster. Treat checkpoint size as generalization, not the first advantage
knob.

## Fair comparisons and measurement gates

1. **Compare methods within a cell.** Same checkpoint, rank, sequence length,
   targets, device/global batch, precision, checkpointing and data split.
2. **Do not compare validation losses across different context lengths as though
   they were identical tasks.** Use a common evaluation context/data for quality
   comparisons across cells. The resource launcher currently evaluates at its
   training block size; its final losses are valid within-cell only.
3. **Separate hardware screening from convergence.** A 250-step screen has a
   different token budget at length 256 versus 1024. For quality experiments,
   match total training tokens by running more updates at the shorter context,
   rather than silently increasing accumulation. Retune LR/schedules with equal
   budgets and evaluate promising cells across seeds 0/1/2.
4. **Report tokens/s and useful quality per GPU-hour**, not only seconds/step.
   Shorter sequences process fewer tokens per update. Randomize/alternate method
   execution order in repeated timing trials and record software/GPU topology.
5. **Measure peak allocated memory and fitting batch directly.** Include cold
   initialization/training peak as well as postwarmup steady-state peak. The
   current profiler resets peak statistics at the warmup boundary, so its
   headline memory does not include low-rank eigenseeding spikes. An OOM before
   warmup still counts as failure to fit.
6. **Fix optimizer-state accounting before publishing the state column.** The
   current HF counter sees only direct tensors in per-parameter state and misses
   tensors inside cached low-rank descriptors. Use recursive, storage-deduplicated
   accounting and separate persistent mathematical state, cached descriptors,
   and scratch/retained factors. This plan does not change that counter.
7. **Do not use the current notebook unchanged for these runs.** It hardcodes
   rank 8, length 1024 and device batch 8, and labels `f_psilora_rfr` as $r_f=r$.
   It needs metadata-driven aggregation before mixed-regime plotting. The
   notebook is intentionally left unmodified here.

## Scope of this change

The launcher controls, per-case configuration recording and safeguards have
focused regression coverage. No new Qwen training sweep has been launched, no
pretrained model has been changed, and no new crossover result is claimed.
Existing resource defaults and historical experiment launchers remain unchanged.