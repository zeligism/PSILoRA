# Async PSI-LoRA Path (Vanilla + Scaled)

This document describes the new async optimizer family:

- `PSILoraAsyncOptimizer`
- `ScaledPSILoraAsyncOptimizer`

Both are implemented in `src/psilora/optimizers/async_family.py`.

## Scope and Intent

- Async work is isolated in separate optimizer classes.
- `ScaledPSILoraOptimizer` remains a sync-only baseline.
- First-pass async support targets toy tensor-style `LoRALinear` modules only.
- HF/PEFT async paths are intentionally unsupported for now and fail fast.

## Backward-to-Step Packet Lifecycle

1. Forward hook caches the input activations per LoRA module key.
2. Backward hook receives `grad_output` and immediately consumes the cached input.
3. The async optimizer builds a per-layer packet:
   - staged `input` (fp32)
   - staged `grad_output` (fp32)
   - gradient-norm contribution scalar (`||grad_output^T @ input||_F^2`)
   - for scaled async: diagonal metric stats and optional async all-reduce handles
4. Packets are queued per module key in optimizer state.
5. `optimizer.step()` drains queued packets (waits CUDA events + comm handles), computes clipping, then applies updates.

No persistent `grad_output` cache is kept in `self.grad_outputs` on async optimizers.

## LoRA Grad Handling

Async optimizers treat LoRA `.grad` as non-authoritative:

- hook-side packets are the source of truth for LoRA updates
- hook path clears `lora_A.grad` and `lora_B.grad`
- `step()` never reads LoRA `.grad`

This preserves normal backward graph construction while preventing reliance on LoRA autograd gradients.

## Clipping Flow

- Packet creation computes per-layer norm contributions.
- `step()` aggregates those contributions plus non-LoRA parameter grad norms.
- A global clip coefficient is computed exactly once per step.
- Non-LoRA grads are scaled in-place.
- LoRA packet factors are scaled at apply time (on input factors) before update math.

This keeps clipping independent of LoRA `.grad`.

## What Is Distributed vs Local

Current distributed async scope is metric/stat communication only:

- For `ScaledPSILoraAsyncOptimizer` (diagonal metric path), packet metric stats may run async `all_reduce`.
- Parameter writes remain local and serialized in `step()`.
- There is no parameter/state sharding in this implementation.

## Comparison to Distributed Shampoo

Similarities:

- hook-time producer pattern for overlap
- dedicated CUDA stream/event coordination
- async comm/stat path with step-time drain/apply

Differences:

- no parameter/state sharding in v1
- distribution is limited to metric/stat reductions, not full optimizer state partitioning
- PSI-LoRA update model is low-rank factor based, not full Shampoo tensor preconditioners

## Current Unsupported Matrix (Fail Fast)

`ScaledPSILoraAsyncOptimizer` currently requires:

- `metric_type=diagonal`
- `scaled_momentum_mode=normal`
- `kfac_metric=True`
- `metric_comm_mode != reduce_scatter`

HF/PEFT async optimizer selection currently raises `NotImplementedError`.
