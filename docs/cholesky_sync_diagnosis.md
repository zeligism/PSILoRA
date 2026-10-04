# Cholesky synchronization diagnosis

## Finding

Reproduced with PyTorch 2.6.0+cu124 / CUDA 12.4 on otherwise-idle RTX A6000
GPUs 1 and 2, using NCCL. `cholesky_ex(check_errors=False)` itself did **not**
synchronize with the current default CUDA linear-algebra backend. Neither did
the already-unchecked diagonal F-PSILoRA projection. The same unchecked solver
also remained asynchronous immediately after an NCCL all-reduce.

The low-rank metric path does synchronize: generic `low_rank_sum` used
`int(info)` after every alternating Cholesky solve. It also created each
numerical-jitter identity on CPU and copied it to CUDA synchronously. The
cached additive Woodbury factorization has a further checked status read.
These costs are not exclusive to multi-GPU execution; a host read can also
wait for preceding NCCL work in a distributed run.

This is therefore a real source of serialization in low-rank metrics and
nonzero-momentum recompression, **not** evidence that `cholesky_ex` causes the
diagonal, zero-momentum DDP slowdown.

## Safe change

CUDA `low_rank_sum` now enqueues the same alternating solves, creates jitter
identities directly on-device, and transfers the combined status vector once
after the complete recompression. Successful results are bitwise identical.
If any solve fails, it replays the original checked implementation, including
the original LU fallback and exceptions. CPU execution retains the original
checked implementation. The public function signature is unchanged.

One host synchronization per recompression deliberately remains. Discarding
statuses altogether is unsafe: an FP32 Gram from nearly dependent factors can
fail Cholesky even with positive ridge. An anisotropic positive diagonal floor
can similarly cause Woodbury Cholesky failure. An initially tested fully
device-side fallback preserved results but slowed the benchmark because it
computed extra LU solves on every successful update; it was not adopted.
Woodbury's existing safety check remains unchanged. Optional `tol > 0`
early-stop checks also retain their original host reads.

## Reproducible measurements

Synthetic configuration: seed 1234, four adapters, input/output dimensions
1536/256, rank 8, 128 local factor rows, diagonal or low-rank K-FAC metrics,
betas `(0, 0.99)`, learning rate 0.01, ridge 0.01, damping 0.001, clipping
disabled, 20 warm-up and 100 measured steps per trial. Three trials alternate
reference/fixed order. This is an optimizer workload, not full-model Qwen
training or Qwen's 8192-row factor geometry.

Exact two-GPU command:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1,2 OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=2 \
  scripts/benchmark_cholesky_sync.py --seed 1234 --modules 4 --rows 128 \
  --in-features 1536 --out-features 256 --metrics lowrank --repeats 3 \
  --warmup-steps 20 --measured-steps 100 \
  --output-file output/cholesky_sync/two_gpu_final.json
```

The JSON report is the configuration artifact and includes the software,
device, seed, per-rank timings, and profiler counts. Successful tensor parameter
and optimizer-state parity is checked byte-for-byte after every trial.

| Per rank, four-module step | Checked reference | Fixed |
|---|---:|---:|
| Host tensor scalar reads | 72 | 64 |
| CUDA stream synchronization calls | 120 | 96 |

Median-of-trial medians were 46.68 -> 46.84 ms on rank 0 and
46.66 -> 47.01 ms on rank 1. Individual paired deltas varied in sign. Thus the
trace proves fewer synchronization calls, but this run does **not** demonstrate
an end-to-end speedup or establish synchronization as the dominant runtime
cause. Do not extrapolate a Qwen training speedup from it. Remaining spectral,
row-count, Woodbury, and optional clipping checks still synchronize.

Single-GPU comparison uses the same script without `torchrun`. Adding
`--metrics diagonal lowrank` includes the unaffected diagonal control. The
benchmark primes the profiler before measurements to avoid first-activation
drift in that control. Warm-up/measured counts, dimensions, iterations, and
all outputs are explicitly recorded rather than inferred from notebook data.

Regression coverage in `tests/test_cholesky_sync.py` checks exact ordinary and
BF16-factor parity, one status read over multiple alternating iterations,
no synchronization within unchecked `cholesky_ex`, ill-conditioned checked
replay, and preservation of the general checked solver fallback.

Final validation: 139 CUDA, optimizer-equivalence, hook/fallback, distributed,
and adjacent optimizer tests passed using `CUDA_VISIBLE_DEVICES=1` and
`OMP_NUM_THREADS=1`; `git diff --check` and editor diagnostics were clean.