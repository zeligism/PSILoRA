# F-PSILoRA Runtime and Peak-Memory Plan

## Scope

Primary target workload:

- Qwen2.5-1.5B
- one GPU
- bf16 model execution
- sequence length 1,024
- global batch 32, per-device batch 8, gradient accumulation 4
- LoRA rank 8 on `q_proj,v_proj`
- 50 warm-up and 1,000 measured optimizer steps

The four-GPU DDP workload remains a secondary validation target. Single-GPU
results show that distributed communication is not the root cause of the
runtime gap.

Preserve the current update numerics unless a later section explicitly marks a
change as numerically non-identical. Runtime has slightly higher priority than
peak allocated memory. Peak reserved memory is secondary because retaining
blocks in PyTorch's CUDA allocator avoids allocation overhead.

## Run the diagnostics

Run the local crossed matrix first. It separates clipping from projection
compilation while keeping model, data, batch, and optimizer settings matched.

```bash
conda activate oplora

CUDA_VISIBLE_DEVICES=0 python \
  scripts/benchmark_qwen_f_psilora_ddp_diagnostics.py \
  --output-root output/qwen_f_psilora_single_gpu_diagnostics \
  --cases \
    lora_adamw_reference \
    f_psilora_rf0_reference \
    f_psilora_rf0_no_clip \
    f_psilora_rf0_compiled_reference \
    f_psilora_rf0_compiled_no_clip \
    f_psilora_rfr_reference \
  --num-gpus 1 \
  --warmup-steps 50 \
  --measured-steps 1000 \
  --trace-steps 5

python scripts/summarize_qwen_f_psilora_traces.py \
  --output-root output/qwen_f_psilora_single_gpu_diagnostics \
  --rank 0
```

The manifest records clipping time, coefficient, total norm, and active rate
from the slowest profile. The crossed cases answer four separate questions:

- eager minus eager-no-clip: total clipping cost;
- eager minus compiled: projection compilation benefit;
- compiled minus compiled-no-clip: clipping cost after projection optimization;
- compiled-no-clip minus LoRA+AdamW: remaining hook, staging, metric, projection,
  and backward overhead.

Use the following only after the local path is understood and optimized:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  scripts/benchmark_f_psilora_ddp_costs.py \
  --warmup-steps 50 \
  --measured-steps 1000 \
  --output-file output/f_psilora_ddp_costs/report.json

CUDA_VISIBLE_DEVICES=0,1,2,3 python \
  scripts/benchmark_qwen_f_psilora_ddp_diagnostics.py \
  --num-gpus 4 \
  --warmup-steps 50 \
  --measured-steps 1000 \
  --trace-steps 5

python scripts/summarize_qwen_f_psilora_traces.py \
  --output-root output/qwen_f_psilora_ddp_diagnostics \
  --rank 0
```

The first command measures:

- 224 current-size fragmented all-reduces versus two or one packed reductions;
- exact clipping geometry with 56 `.item()` synchronizations versus one host transfer;
- the size and unoverlapped time of the ordinary LoRA DDP gradient bucket.

The second command runs:

- LoRA+AdamW reference;
- diagonal F-PSILoRA reference;
- diagonal F-PSILoRA with only its custom clipping disabled;
- low-rank F-PSILoRA reference.

It writes `output/qwen_f_psilora_ddp_diagnostics/manifest.json`, per-rank runtime
profiles, and five-step CUDA traces. The existing profiler's wall time and
memory values are valid, but its forward/backward/optimizer subdivisions use
unsynchronized CPU timers. Use the CUDA traces for phase attribution.

Run the full-model matrix three times if the slowest-rank mean differs by more
than 2% between two initial runs. Keep the seed, GPU set, clock policy, and
software environment fixed.

## Measured single-GPU result

The one-GPU comparison shows approximately:

| Case | Mean step | Relative to LoRA+AdamW |
|---|---:|---:|
| LoRA+AdamW | 0.69 s | 1.00x |
| Diagonal F-PSILoRA, eager | 0.81 s | 1.17x |
| Diagonal F-PSILoRA, compiled | 0.77 s | 1.11x |
| Low-rank F-PSILoRA | 0.87 s | 1.26x |

This falsifies DDP as the primary explanation. Compiling the projection recovers
only about 40 ms. The remaining local costs sit outside the compiled function:

1. Exact clipping forms 56 implicit dense gradients in fp32. With accumulation
  4, factor batches can retain up to 16,384 rows per module.
2. Hooks retain activation and grad-output factors until `optimizer.step()`.
3. Each module stages bf16 factors to fp32 and computes diagonal metric
  statistics before projection.
4. Projection is dispatched independently for 56 modules; compilation covers
  the two-factor solve but not the surrounding Python/staging/stat path.
5. Standard autograd still computes LoRA parameter gradients even though the
  optimizer update consumes hook factors instead.
6. The low-rank metric additionally refreshes and recompresses metric factors.

The crossed diagnostic matrix is required before assigning milliseconds to
items 1-5 on one GPU. The four-GPU clipping trace strongly predicts clipping is
large, but it is not a substitute for the matched local measurement.

### One-GPU trace decomposition at global batch 8

A completed five-step trace window used per-device/global batch 8 and therefore
gradient accumulation 1. The six-case launcher stopped before the compiled
cases completed, but the LoRA, eager diagonal, and eager no-clipping trace
windows are complete and comparable:

| Per-step summed CUDA work | LoRA+AdamW | F-PSILoRA no clip | F-PSILoRA reference |
|---|---:|---:|---:|
| All kernels | 623.29 ms | 672.10 ms | 752.66 ms |
| GEMM kernels | 318.45 ms | 339.45 ms | 411.72 ms |

This decomposes the eager diagonal CUDA-work gap as follows:

- reference minus LoRA: 129.37 ms/step;
- clipping: 80.56 ms/step, including 72.27 ms GEMM and 8.29 ms other kernels;
- no-clipping residual versus LoRA: 48.81 ms/step, including 21.00 ms GEMM and
  27.81 ms other kernels.

Clipping therefore explains about 62% of the observed local CUDA-work delta.
This is stronger evidence than the DDP run because no collectives or peer waits
are present. Summed CUDA work is still not identical to wall time, and the
no-clipping training run did not finalize, so do not infer final loss or
1,000-step mean time from this trace.

The next decisive cases are compiled diagonal with clipping and compiled
diagonal without clipping. Their interaction need not equal the sum of the
separate eager clipping and compilation gains. Run those cases before choosing
between widening the compiled path and lower-level staging/stat optimizations.

## Measured four-GPU result

The first completed run used the target configuration, seed 0 for the full
model and seed 1234 for the cost microbenchmark. One of the four GPUs was also
running another job. Therefore the wall-time and NCCL measurements below are
provisional: one delayed rank stalls DDP peers, and peer waiting time can appear
inside NCCL kernel durations. The trace summarizer itself is CPU-only and does
not use the GPUs.

| Case | Mean step | Tokens/s | Peak allocated |
|---|---:|---:|---:|
| LoRA+AdamW | 647.55 ms | 50,603 | 17.53 GiB |
| Diagonal F-PSILoRA | 847.61 ms | 38,659 | 18.27 GiB |
| Diagonal F-PSILoRA, no clipping | 778.29 ms | 42,102 | 18.27 GiB |
| Low-rank F-PSILoRA | 1,049.46 ms | 31,224 | 18.19 GiB |

The diagonal F-PSILoRA gap to LoRA+AdamW is 200.06 ms/step. Disabling custom
clipping recovers 69.32 ms, or 34.6% of that gap, and improves the diagonal
method by 8.9%. This clipping conclusion is supported independently by a stable
72.3 ms/step reference-minus-no-clip GEMM delta on every rank. Treat the
remaining 130.74 ms gap as contaminated until the reference cases are rerun on
four otherwise-idle GPUs.

The clipping microbenchmark changes the diagnosis:

- current 56-module clipping: 82.46 ms median;
- identical dense-gradient GEMMs with one host transfer: 79.90 ms median;
- synchronization-only opportunity: about 2.56 ms;
- the remaining clipping cost is the 56 fp32 dense-gradient GEMMs required by
  the current exact full-gradient clipping definition.

Collective measurements:

- 224 fragmented reductions: 21.23 ms median;
- two packed phase reductions, including packing: 4.96 ms;
- one packed step reduction: 4.90 ms;
- packing demonstrates a 16.27 ms upper-bound opportunity, but it changes NCCL
  message sizes and can change floating-point reduction order;
- one versus two packed collectives differs by only 0.06 ms, so a whole-step
  packed buffer is not justified by runtime.

The collective microbenchmark also shared the busy GPU, so rerun it on idle
GPUs before using 16.27 ms as an implementation target. The launch-count result
and tensor geometry remain valid; the absolute times do not.

The ordinary LoRA gradient bucket all-reduce is only 0.13 ms median. Removing
LoRA autograd gradients may still save backward GEMMs and memory, but its DDP
communication is not an important part of the measured wall-time gap.

Peak allocated memory for diagonal F-PSILoRA is 761 MiB above LoRA+AdamW. The
no-clipping case has the same peak, so clipping is a runtime issue rather than
the source of the peak-memory gap. The low-rank result being about 77 MiB below
the diagonal result also shows that these run-wide maxima do not isolate
optimizer-state size; phase-specific memory measurements remain necessary.

## Decision gates

1. Run the one-GPU crossed matrix and inspect `clip_active`, `clip_coef`, and
  `clip_total_norm`. Do not infer clipping activity from timing alone.
2. If clipping is inactive on every measured step, treat no-clipping as an
  explicit recipe candidate and verify loss/quality across seeds. It is not a
  general exact optimizer replacement because a future step could clip.
3. If clipping is active, retain it for the exact-numerics path. One host
  transfer removes only synchronization overhead; the 56 dense-gradient GEMMs
  remain.
4. Use compiled-no-clip minus LoRA+AdamW to quantify the local overhead not
  explained by clipping or eager projection. Attribute it with the single-GPU
  CUDA trace before modifying the optimizer.
5. If surrounding per-module work dominates, widen the specialized diagonal
  path to include staging, metric-stat calculation, metric transform, and
  projection orchestration while preserving operation order.
6. Measure exact Q/V input reuse and no-LoRA-autograd independently. Keep each
  only if it improves wall time and preserves outputs, input gradients, factors,
  clipping, and updates.
7. Reduce retained-factor and staging lifetimes for peak memory, then remeasure
  runtime. Handle DDP collectives only after the local path is competitive.

## Optimization order

### 1. Decompose clipping and projection locally

Run the one-GPU crossed matrix and compare:

- eager, eager-no-clip, compiled, and compiled-no-clip wall time;
- clipping active rate and coefficient;
- summed GEMM time and count;
- top CUDA kernels and CPU operators;
- peak allocated memory.

Summed kernel durations may overlap and are not wall time. Use them to identify
work classes, then validate any implementation with the 1,000-step wall-time
benchmark.

### 2. Widen the specialized diagonal local path

The current compiled function covers only the two-factor diagonal projection.
It does not cover factor preparation, diagonal-stat computation, metric EMA and
transform, or per-module orchestration.

- Build a single specialized local function for diagonal metric, `beta1=0`,
  normal momentum, and zero/one lookahead iteration.
- Preserve the exact current contraction and update order.
- Keep dynamic tensor-valued learning-rate and proximal scalars.
- Avoid graph breaks and repeated Python dispatch around 56 module updates.
- Benchmark eager, current compiled, and widened compiled variants separately.

Do not fold clipping into this function until its policy is resolved because
clipping requires a global norm across all modules.

### 3. Reuse identical Q/V input work

Within each transformer layer, `q_proj` and `v_proj` normally consume the same
hidden-state tensor. F-PSILoRA currently prepares that input and computes its
diagonal statistic separately for both adapters.

- Detect shared storage, shape, stride, dtype, and packet boundaries.
- Stage the input once and reuse the exact fp32 view for Q and V projection.
- Compute the input diagonal statistic once, then apply the same value to both
  separately owned metric states in the current module order.
- Fall back to the existing path whenever identity checks fail.

This is an exact local optimization only if the staged values and state updates
match bitwise. It may also reduce temporary allocation, but does not remove the
retained hook-factor storage.

Validation:

- Verify Q/V input packet identity on Qwen with checkpointing enabled.
- Compare metric state and final parameters bitwise against the current path.
- Measure the isolated wall-time change.

### 4. Eliminate unused LoRA weight gradients

The hook factors are authoritative for F-PSILoRA, but standard autograd still
computes gradients for LoRA A and B. Reuse the existing no-grad LoRA module and
autograd bridge behind an explicit synchronous option.

Implemented as `--psilora_no_lora_autograd_grads true` for synchronous
`scaled_psilora`. The option freezes LoRA A/B only from autograd, preserves the
bridge needed for backward hooks and input gradients, and continues to update
LoRA parameters from captured factors in the optimizer. The default remains
`false`.

This is a local backward-compute and memory optimization even on one GPU. Rank
8 makes the arithmetic relatively small, so keep it only after an isolated
benchmark confirms value.

Only the dedicated Qwen resource benchmark enables it, as the separate
`f_psilora_rf0_no_grad` and `f_psilora_rfr_no_grad` methods. Historical GLUE
and WikiText launchers retain the reference path. Compare each no-grad variant
with its matching reference using seed 0 and the benchmark configuration above:

```bash
python scripts/benchmark_qwen_resources.py \
  --methods f_psilora_rf0 f_psilora_rf0_no_grad \
            f_psilora_rfr f_psilora_rfr_no_grad \
  --seed 0 --warmup-steps 50 --measured-steps 1000
```

Validation:

- Forward outputs and input gradients match the ordinary synchronous path.
- Captured factors, clipping telemetry, and final parameter updates match.
- LoRA A/B gradients remain absent and no fallback update is used.
- The broader optimizer/HF/benchmark/distributed suite passes 204 tests,
  including direct diagonal and low-rank no-grad hook-update coverage.

End-to-end Qwen runtime and peak-memory gains remain unmeasured; retain this as
an experimental benchmark variant until that comparison completes.

### 5. Reduce retained-factor and staging memory

Make the two global fp32 factor workspaces step-scoped while allowing the CUDA
caching allocator to retain their blocks.

- Pack factor chunks directly into fp32 workspace slices in row order.
- Avoid intermediate `torch.cat` tensors when accumulation has multiple packets.
- Clear each drained factor batch immediately after staging.
- Remove `_input_work_fp32` and `_grad_output_work_fp32` references in a
  `finally` block after each optimizer step.
- Do not call `torch.cuda.empty_cache()`.

For 16,384 rows and width 1,536, releasing the two largest workspaces removes up
to 192 MiB of live allocation between steps. The larger target is hook-retained
factor storage: accumulation 4 can retain two 8,192-row packets for each adapted
module under the 16,384-row cap. Add phase-specific allocated-memory probes to
separate retained factors from optimizer staging and projection temporaries.

Validation:

- Keep factor values and final updates bitwise equal.
- Assert that staging keys are absent after `step()`.
- Record separate backward and optimizer peak allocated memory, not only the
  run-wide maximum.

### 6. Improve low-rank metric gathering

Replace padded tensor lists plus `torch.cat` with `all_gather_into_tensor` into
one rank-ordered contiguous destination when row counts are equal. Add a
preallocated exact-copy fallback for unequal row counts.

This preserves gathered row order while avoiding simultaneous padded-list and
concatenated allocations. It should reduce both refresh-step allocation and
Python/NCCL launch overhead.

### 7. Optimize DDP after the local path

Only after single-GPU attribution and optimization:

- pipeline same-shaped metric and projected-factor reductions with
  `async_op=True`;
- add a distributed specialized diagonal projection around the existing
  collective boundaries;
- treat packed reductions as a separate numerical variant because changed NCCL
  message sizes can change reduction order.

## Later numerical changes

Only consider these after the exact path above is measured:

- disabling full-gradient clipping or replacing it with parameter/factor
  clipping, which exposes the largest measured single runtime gain at 69.32
  ms/step;
- coalescing unrelated statistic or projection tensors into fewer all-reduces;
- hook-side per-microbatch sufficient statistics;
- less frequent diagonal-stat updates;
- lower-precision metric or staging state;
- changed contraction or reduction grouping.

One-sync clipping preserves the current dense-gradient GEMMs and saves only
about 2.56 ms. Recovering most of the 69.32 ms clipping cost requires changing
or disabling the clipping computation. First record clip coefficients and
compare training stability/quality under an explicit no-clipping recipe.

The `bf16_output` clipping mode is the fast local alternative. It computes each
implicit dense-gradient product with BF16 output, promotes each product to FP32,
and accumulates all module and non-LoRA norm squares as device scalars. One
device-to-host scalar read produces the per-device clipping coefficient; no
gradient-norm collective is issued. In Hugging Face runs this mode sets the
Trainer's `max_grad_norm` to zero so Accelerate does not calculate or reduce a
second norm. The optimizer retains the requested clipping threshold and exports
its manual device-local value as both `grad_norm` and `local_grad_norm`.

This is a numerical and clipping-policy variant rather than the exact FP32
reference: BF16 changes the implicit-gradient product, and different ranks may
use different clipping coefficients when their local batches have different
norms. Keep `fp32` for strict reference comparisons.

Packed all-reduces use different message sizes, which can select a different
NCCL reduction algorithm and change floating-point summation. Benchmark them as
an explicitly separate numerical variant rather than silently replacing the
reference path.

## Acceptance targets

After steps 1-4:

- compiled diagonal F-PSILoRA should be within 5-10% of LoRA+AdamW on one GPU,
  or every remaining local gap must be attributed by a CUDA trace;
- no new host synchronization should occur per adapted module;
- outputs, input gradients, clipping, parameters, and optimizer state must
  remain consistent.

After steps 3-6:

- peak allocated memory must decrease without increasing median wall time by
  more than 2%;
- report allocated and reserved memory separately;
- retain cached allocator blocks unless an OOM-recovery path explicitly needs
  to release them.