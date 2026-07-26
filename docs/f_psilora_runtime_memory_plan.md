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

## Decision gates

1. If the no-clipping Qwen case recovers at least 3% or 20 ms/step, optimize
   clipping first.
2. If fragmented reductions cost at least 20 ms/step more than packing in the
   collective microbenchmark, prioritize communication overlap immediately
   after clipping.
3. If CUDA traces show LoRA gradient GEMMs or DDP reduction kernels on the
   critical path, port the no-LoRA-autograd bridge before projection work.
4. If eager local projection remains at least 10% of wall time after those
   changes, add the distributed specialized diagonal projection path.
5. Treat low-rank metric gathering separately. Its full-factor gathers occur
   only on refresh steps and should not drive changes to the diagonal path.

## Optimization order

### 1. Remove clipping synchronization and duplication

This is the first implementation target because it is exact and affects every
F-PSILoRA step.

- Keep each module's current fp32 dense-gradient GEMM unchanged.
- Store each scalar norm tensor on GPU.
- Transfer all 56 scalar values to the host once, then sum Python floats in the
  same module order as today.
- Set Hugging Face's internal clipping threshold to `0.0` after the optimizer
  receives the requested threshold. The current `1e10` workaround still asks
  Trainer to calculate the ordinary gradient norm.

Validation:

- The clip coefficient and post-step parameters must be bitwise equal to the
  current implementation for fixed CPU and single-GPU fixtures.
- Four-rank parameters must remain equal across ranks.
- Re-run the Qwen reference and no-clipping diagnostic. Their gap should become
  negligible after the reference path is optimized.

### 2. Eliminate unused LoRA autograd gradients

The hook factors are authoritative for F-PSILoRA, but synchronous F-PSILoRA
still computes LoRA parameter gradients and lets DDP reduce them.

- Reuse the existing no-grad LoRA module and autograd bridge currently used by
  the async family.
- Add an explicit synchronous optimizer option rather than changing all runs at
  once.
- Preserve input-gradient propagation through the adapter and leave non-LoRA
  gradients unchanged.

This should reduce backward compute, DDP traffic, LoRA `.grad` storage, and DDP
bucket pressure simultaneously.

Validation:

- Compare forward outputs, input gradients, hook factors, clipping values, and
  final LoRA parameters against the ordinary autograd path.
- Require no fallback updates and exact four-rank parameter parity.
- Measure both wall time and peak allocated memory.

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
within 2% of the best runtime.

Validation:

- Compare reduced tensors and final parameters with the synchronous path.
- Report peak allocated memory for each wave size.
- Confirm from the CUDA trace that NCCL kernels overlap useful local work.

### 4. Add distributed specialized diagonal projection

The compiled diagonal implementation is currently disabled whenever a process
group exists because it omits distributed reductions.

- Split each alternating turn into a compiled local contraction/solve region
  around the existing all-reduce.
- Keep the same two reduced projected-factor tensors per module.
- Compile dynamic tensor-valued learning-rate and proximal scalars as in the
  single-GPU implementation.

Do this after communication overlap so compilation targets the remaining local
critical path rather than hiding the actual bottleneck.

### 5. Reduce live staging memory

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
single 8,192-row packet, the corresponding maximum pair is 96 MiB.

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

## Later numerical changes

Only consider these after the exact path above is measured:

- coalescing unrelated statistic or projection tensors into fewer all-reduces;
- hook-side per-microbatch sufficient statistics;
- less frequent diagonal-stat updates;
- lower-precision metric or staging state;
- changed contraction or reduction grouping.

Packed all-reduces are likely the largest remaining distributed runtime win,
but their different message sizes can select a different NCCL reduction
algorithm and change floating-point summation. Benchmark them as an explicitly
separate numerical variant rather than silently replacing the reference path.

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