# F-PSILoRA Runtime and Peak-Memory Plan

## Scope

Target workload:

- Qwen2.5-1.5B
- four GPUs with DDP
- bf16 model execution
- sequence length 1,024
- global batch 32, per-device batch 8, gradient accumulation 1
- LoRA rank 8 on `q_proj,v_proj`
- 50 warm-up and 1,000 measured optimizer steps

Preserve the current update numerics unless a later section explicitly marks a
change as numerically non-identical. Runtime has slightly higher priority than
peak allocated memory. Peak reserved memory is secondary because retaining
blocks in PyTorch's CUDA allocator avoids allocation overhead.

## Run the diagnostics

Use the same four otherwise-idle GPUs for both commands.

```bash
conda activate oplora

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

## Measured four-GPU results

The first completed run used the target configuration, seed 0 for the full
model and seed 1234 for the cost microbenchmark.

| Case | Mean step | Tokens/s | Peak allocated |
|---|---:|---:|---:|
| LoRA+AdamW | 647.55 ms | 50,603 | 17.53 GiB |
| Diagonal F-PSILoRA | 847.61 ms | 38,659 | 18.27 GiB |
| Diagonal F-PSILoRA, no clipping | 778.29 ms | 42,102 | 18.27 GiB |
| Low-rank F-PSILoRA | 1,049.46 ms | 31,224 | 18.19 GiB |

The diagonal F-PSILoRA gap to LoRA+AdamW is 200.06 ms/step. Disabling custom
clipping recovers 69.32 ms, or 34.6% of that gap, and improves the diagonal
method by 8.9%.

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

The ordinary LoRA gradient bucket all-reduce is only 0.13 ms median. Removing
LoRA autograd gradients may still save backward GEMMs and memory, but its DDP
communication is not an important part of the measured wall-time gap.

Peak allocated memory for diagonal F-PSILoRA is 761 MiB above LoRA+AdamW. The
no-clipping case has the same peak, so clipping is a runtime issue rather than
the source of the peak-memory gap. The low-rank result being about 77 MiB below
the diagonal result also shows that these run-wide maxima do not isolate
optimizer-state size; phase-specific memory measurements remain necessary.

## Revised decision gates

1. Summarize the existing CUDA traces before changing projection code. Attribute
  the 130.74 ms no-clipping gap to CUDA GEMMs, NCCL, CPU launch gaps, and other
  kernels.
2. If eager projection is at least 10% of step time, implement the distributed
  specialized diagonal projection before lower-value cleanup.
3. If NCCL kernels or communication-induced gaps occupy at least 10 ms/step,
  pipeline the existing same-shaped reductions. Treat 16.27 ms as the upper
  bound from fully packed communication, not as an expected exact-path gain.
4. Record the actual F-PSILoRA clip coefficient during representative training.
  If it remains exactly 1.0, benchmark an explicitly configured no-clipping
  recipe; do not silently remove clipping from the reference optimizer.
5. Port the no-LoRA-autograd bridge only if the trace attributes meaningful
  backward time to LoRA gradient formation, or as part of the peak-memory
  work.
6. Treat low-rank metric gathering separately. Its refresh-step behavior should
  not drive changes to the diagonal path.

## Optimization order

### 1. Attribute the remaining no-clipping gap

Run `summarize_qwen_f_psilora_traces.py` on the existing rank-0 traces. Compare
LoRA+AdamW, diagonal reference, and diagonal no-clipping cases using:

- summed CUDA kernel time;
- GEMM kernel time and count;
- NCCL kernel time and count;
- top CPU operators and visible launch gaps;
- identical five-step trace windows and the same rank.

Summed kernel durations may overlap and are not wall time. Use them to identify
work classes, then validate any implementation with the 1,000-step wall-time
benchmark.

### 2. Add distributed specialized diagonal projection

The compiled diagonal implementation is currently disabled whenever a process
group exists because it omits distributed reductions.

- Split each alternating turn into a compiled local contraction/solve region
  around the existing all-reduce.
- Keep the same two reduced projected-factor tensors per module.
- Compile dynamic tensor-valued learning-rate and proximal scalars as in the
  single-GPU implementation.
- Preserve local contraction ordering and collective tensor shapes.

Do this first if the trace confirms that eager projection is the largest
remaining exact-path cost.

### 3. Pipeline existing collectives without changing their shapes

Preserve the current 224 tensor reductions and their ordering initially. Use
`async_op=True` and defer waits until each reduced tensor is consumed.

- Launch metric-stat reductions while staging or calculating later modules.
- Pipeline first-turn projected-factor reductions across a bounded wave of
  modules, wait, solve, then do the same for the second turn.
- Keep a small wave size so communication overlap does not create a large
  temporary-memory regression.

This retains current elementwise collective shapes and is safer numerically
than coalescing tensors. Measure wave sizes 2, 4, and 8; select the smallest one
within 2% of the best runtime. The fully packed microbenchmark indicates only
an upper bound: 16.27 ms/step.

Validation:

- Compare reduced tensors and final parameters with the synchronous path.
- Report peak allocated memory for each wave size.
- Confirm from the CUDA trace that NCCL kernels overlap useful local work.

### 4. Reduce live staging memory

Make the two global fp32 factor workspaces step-scoped while allowing the CUDA
caching allocator to retain their blocks.

- Pack factor chunks directly into fp32 workspace slices in row order.
- Avoid intermediate `torch.cat` tensors when accumulation has multiple packets.
- Clear each drained factor batch immediately after staging.
- Remove `_input_work_fp32` and `_grad_output_work_fp32` references in a
  `finally` block after each optimizer step.
- Do not call `torch.cuda.empty_cache()`.

For 16,384 rows and width 1,536, releasing the two largest workspaces removes up
to 192 MiB of live allocation between steps. With this four-GPU benchmark's
single 8,192-row packet, the corresponding maximum pair is 96 MiB. This cannot
by itself explain the measured 761 MiB peak gap, so add phase-specific allocated
memory probes before claiming the full benefit.

Validation:

- Keep factor values and final updates bitwise equal.
- Assert that staging keys are absent after `step()`.
- Record separate backward and optimizer peak allocated memory, not only the
  run-wide maximum.

### 5. Eliminate unused LoRA autograd gradients

The hook factors are authoritative for F-PSILoRA, but synchronous F-PSILoRA
still computes LoRA parameter gradients and lets DDP reduce them.

- Reuse the existing no-grad LoRA module and autograd bridge currently used by
  the async family.
- Add an explicit synchronous optimizer option rather than changing all runs at
  once.
- Preserve input-gradient propagation through the adapter and leave non-LoRA
  gradients unchanged.

This should reduce backward compute, LoRA `.grad` storage, and DDP bucket
pressure. The measured all-reduce saving is only about 0.13 ms, so prioritize
this after projection/communication work unless the CUDA trace shows meaningful
LoRA-gradient GEMMs on the critical path.

Validation:

- Compare forward outputs, input gradients, hook factors, clipping values, and
  final LoRA parameters against the ordinary autograd path.
- Require no fallback updates and exact four-rank parameter parity.
- Measure both wall time and peak allocated memory.

### 6. Improve low-rank metric gathering

Replace padded tensor lists plus `torch.cat` with `all_gather_into_tensor` into
one rank-ordered contiguous destination when row counts are equal. Add a
preallocated exact-copy fallback for unequal row counts.

This preserves gathered row order while avoiding simultaneous padded-list and
concatenated allocations. It should reduce both refresh-step allocation and
Python/NCCL launch overhead.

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

Packed all-reduces use different message sizes, which can select a different
NCCL reduction algorithm and change floating-point summation. Benchmark them as
an explicitly separate numerical variant rather than silently replacing the
reference path.

## Acceptance targets

After steps 1-4:

- diagonal F-PSILoRA should be within 10% of LoRA+AdamW wall time, or every
  remaining gap must be attributed by a CUDA trace;
- no new host synchronization should occur per adapted module;
- no unused LoRA gradient all-reduce should remain;
- rank parameters and optimizer state must remain consistent.

After steps 2, 5, and 6:

- peak allocated memory must decrease without increasing median wall time by
  more than 2%;
- report allocated and reserved memory separately;
- retain cached allocator blocks unless an OOM-recovery path explicitly needs
  to release them.