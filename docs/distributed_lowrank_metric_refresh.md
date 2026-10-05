# Distributed low-rank F-PSILoRA metric refresh

## Implementation

Distributed steady-state low-rank metric refresh now contracts each rank's
local data before communicating. Single-device refresh and the original
rank-ordered initialization are unchanged. No optimizer recipe, metric rank,
refresh frequency, precision, clipping definition, or compression objective
has been changed.

Implementation:

- `src/psilora/utils.py`: `distributed_low_rank_metric_sum()`.
- `src/psilora/optimizers/scaled.py`: `_update_lowrank_metric_factor_lorsum()`.
- `tests/test_distributed_metric_contractions.py`: gathered-reference parity,
  communication, empty/unequal factors, fallback, and short training checks.
- `scripts/benchmark_lowrank_metric_refresh.py`: distributed refresh benchmark.

This is independent of the Cholesky synchronization work on the other branch.
Both paths still call the existing checked `_solve()`, including its original
Cholesky jitter and unjittered LU fallback.

## Equivalent alternating solves

For world size $W$, each rank supplies

$$
F_p=\sqrt{a_p}\,X_p\,W^{-1/2}.
$$

The previous path gathered the rank-ordered concatenation
$F=\operatorname{cat}(F_0,\ldots,F_{W-1})$ and applied LoRSum to

$$
H=\beta_2 B_0 A_0+F^\top F.
$$

With replicated old factors $A_0,B_0$, the two data-dependent terms are

$$
(B_t^\top F^\top)F
=\sum_p(B_t^\top F_p^\top)F_p,
$$

$$
F^\top(FA_{t+1}^\top)
=\sum_pF_p^\top(F_pA_{t+1}^\top).
$$

These are SUM-reduced, not mean-reduced: the factors already contain
$W^{-1/2}$. Each rank then adds its replicated old-metric and proximal terms
locally and performs the original regularized solve. The original old factors
remain the anchors through every alternating sweep. Metric refresh still
performs `max(1, lookahead_iters)` sweeps and re-ties the result as
$C=(A+B^\top)/2$.

Unequal row counts retain the previous equal-rank average of rank-normalized
statistics, not a new global-token average. Empty local factors participate
with zero contractions. No dense covariance or locally truncated substitute
is introduced. Floating-point grouping differs, so this is algebraic—not
bitwise—equivalence.

### Bootstrap and collective ordering

A scalar MAX reduction coordinates whether any rank's factor is zero. If so,
all ranks gather the original factors and use the original seed; ordinary
replicated-state initialization is identical. Globally empty factors return
an empty tensor instead of attempting `torch.cat([])`.

If an inconsistent restored state has one zero rank and another nonzero rank,
all ranks now reseed together rather than branching differently. This recovery
behavior is outside the replicated-state equivalence invariant. Otherwise all
ranks must retain matching old metric factors, ridge, and sweep count.

Initialized steady-state refresh uses one scalar MAX and two rank-sized SUM
reductions per alternating sweep, with no row-count or raw-factor gathers.
The scalar check still synchronizes with the host; this change does not claim
to eliminate all synchronization.

For rank 8 and dimension 1536:

| Logical tensor/storage | FP32 size |
| --- | ---: |
| Original 8192-row local factor payload | 48 MiB |
| Four-rank concatenated factor | 192 MiB |
| New contraction per alternating turn | 48 KiB |
| Two contractions per one-sweep refresh | 96 KiB |
| Seed coordination flag | 4 bytes |

These are tensor payloads/storage, not network wire-traffic estimates. Initial
eigenseeding still gathers full factors and can still determine the training
run's peak memory; only steady-state refresh avoids those allocations.

## Numerical validation

Focused suite: **114 passed**, including the existing optimizer equivalence,
distributed behavior, and hook-fallback suites. New coverage includes:

- FP32/BF16 local arithmetic exactly matching generic LoRSum;
- two actual Gloo ranks, unequal rows and empty local contributions;
- FP64 algebra checks with $10^{-11}$ tolerance and FP32 checks with
  `rtol=3e-5, atol=3e-6`;
- beta endpoints, one to three sweeps, no full-factor gather during initialized
  ALS, and exactly two rank-sized data reductions per sweep;
- original initial seed, repeated zero state, zero statistic coefficient,
  empty-rank bootstrap, coordinated reseeding, and exact transpose mirrors;
- forced checked-solver fallback;
- 12-step low-rank optimizer comparisons against the original gathered method,
  with mean/sum loss, clipping on/off, zero/two projection lookahead iterations,
  fractional metric power, and refresh frequency 2/5;
- full-width CUDA arithmetic at rank 8, dimension 1536, and 8192/8198 local
  rows, including dependent alternating turns. These emulate reduction on one
  idle GPU; they are not multi-GPU NCCL tests.

Across both Gloo ranks, the maximum raw factor difference was
$1.75\times10^{-6}$. The maximum parameter difference across the short training
checks was $1.59\times10^{-5}$, and maximum relative post-step loss difference
was $3.05\times10^{-7}$. Training seeds were 31/75; arithmetic seed was 1234.
More ill-conditioned examples can amplify rounding differences. This does not
establish full-task convergence parity.

Validation command (conda environment `oplora`, only physical GPU 7 used):

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m pytest -q \
  tests/test_distributed_metric_contractions.py tests/test_optimizer_equivalence.py \
  tests/test_optimizer_distributed_behavior.py tests/test_optimizer_hook_fallback.py \
  --basetemp=output/metric_contractions/regression
```

## Measured CPU/Gloo refresh benchmark

Two ranks on a shared server, one intra-op CPU thread per rank, PyTorch
2.6.0+cu124, seed 1234, rank 8, 8192 rows/rank, beta2 0.95, per-rank statistic
weight `0.05 / rows`, ridge $10^{-6}$, one alternating sweep. Two warmup and
five measured samples per trial, three trials with alternating method order.
Each sample restores identical nonzero old factors outside the timed region.
Reported time is the slowest rank per sample.

Configuration and results artifact:
`output/metric_contractions/cpu_gloo_qwen_shapes.json`.

| Dimension | Gathered median | Contracted median | Refresh speedup |
| --- | ---: | ---: | ---: |
| 1536 | 517.55 ms | 111.23 ms | 4.65x |
| 256 | 86.50 ms | 13.09 ms | 6.61x |

Maximum factor difference was $5.97\times10^{-8}$ across these geometries.
This measures **CPU/Gloo steady-state metric refresh only**, excluding initial
eigenseeding, diagonal updates, clipping, projection, and forward/backward.
It must not be interpreted as NCCL or end-to-end Qwen training speedup.

Exact command:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/benchmark_lowrank_metric_refresh.py \
  --backend gloo --dimensions 1536 256 --rows 8192 --rank 8 --sweeps 1 \
  --seed 1234 --warmup 2 --steps 5 --trials 3 \
  --output output/metric_contractions/cpu_gloo_qwen_shapes.json
```

A small, unequal-row smoke benchmark (17/23 rows, dimension 64, rank 8, two
sweeps, seed 1234) measured 3.46 ms gathered versus 5.60 ms contracted. Here the
extra reductions dominate the small payload, so the change is not a universal
speedup. Artifact: `output/metric_contractions/cpu_gloo_unequal_rows.json`.
Exact command:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/benchmark_lowrank_metric_refresh.py \
  --backend gloo --dimensions 64 --rows 17 --row-stride 6 --rank 8 --sweeps 2 \
  --seed 1234 --warmup 1 --steps 2 --trials 2 \
  --output output/metric_contractions/cpu_gloo_unequal_rows.json
```

## Previous hardware constraint

Only GPU 7 was unallocated during the initial validation. GPUs 5/6 became low-utilization
but still held another user's processes, so they were not used. No idle-pair
NCCL timing, CUDA distributed peak-memory result, or full Qwen training run is
claimed for those initial results. The benchmark supports `--backend nccl`, records peak extra CUDA
allocated memory, and needs at least two genuinely idle devices. Use the same
seed and geometry above before interpreting GPU runtime gains.

## Actual multi-GPU NCCL validation (2026-10-05)

GPUs 1–4 subsequently became unallocated. Repeated `nvidia-smi` checks found
18 MiB/device, 0% utilization and no compute processes on these devices. GPUs
0/5/6 still held other users' processes and were not used. The selected cards
were NVIDIA RTX A6000; software was PyTorch 2.6.0+cu124. The server remained
shared, not globally isolated.

Topology: GPUs 1/2 are linked through one PCIe bridge (`PIX`); the four-card
set 1/2/3/4 also crosses multiple bridges (`PXB`). No NVLink was reported.
The two- and four-card scaling results therefore include this topology change.

### Steady-state one-sweep refresh

Same configuration as the CPU Qwen-shape experiment: seed 1234, rank 8,
8192 rows/rank, beta2 0.95, statistic coefficient `0.05 / rows`, and ridge
$10^{-6}$. Each method had five warmup samples and 20 measured samples per
trial, with four alternating-order trials: 80 measured samples per method and
dimension. Times are medians of the slowest rank per sample.

| GPUs | Dimension | Gathered | Contracted | Refresh speedup | Extra peak allocated, old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 (1/2) | 1536 | 16.59 ms | 1.47 ms | 11.26x | 288 → 96 MiB |
| 2 (1/2) | 256 | 3.78 ms | 1.31 ms | 2.89x | 48 → 16 MiB |
| 4 (1/2/3/4) | 1536 | 82.60 ms | 1.84 ms | 45.01x | 480 → 96 MiB |
| 4 (1/2/3/4) | 256 | 15.45 ms | 1.74 ms | 8.85x | 80 → 16 MiB |

Maximum factor difference across the one-sweep benchmarks was
$5.97\times10^{-8}$. Peak memory is the maximum extra **allocated** CUDA
memory during steady-state refresh on any rank, not reserved memory or full
training peak. Unchanged initialization still gathers full factors.

Configuration/result artifacts:

- `output/metric_contractions/nccl_ws2_qwen_shapes.json`
- `output/metric_contractions/nccl_ws4_qwen_shapes.json`

Exact commands:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1,2 OMP_NUM_THREADS=1 \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 scripts/benchmark_lowrank_metric_refresh.py \
  --backend nccl --dimensions 1536 256 --rows 8192 --rank 8 --sweeps 1 \
  --seed 1234 --warmup 5 --steps 20 --trials 4 \
  --output output/metric_contractions/nccl_ws2_qwen_shapes.json

CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 scripts/benchmark_lowrank_metric_refresh.py \
  --backend nccl --dimensions 1536 256 --rows 8192 --rank 8 --sweeps 1 \
  --seed 1234 --warmup 5 --steps 20 --trials 4 \
  --output output/metric_contractions/nccl_ws4_qwen_shapes.json
```

### Unequal-row, two-sweep stress case

Four GPUs, seed 42, 8192/8256/8320/8384 rows and two ALS sweeps. Other settings,
warmup and measured sample counts were unchanged.

| Dimension | Gathered | Contracted | Refresh speedup |
| --- | ---: | ---: | ---: |
| 1536 | 85.91 ms | 2.66 ms | 32.33x |
| 256 | 16.17 ms | 2.29 ms | 7.06x |

Maximum factor absolute difference was $5.97\times10^{-8}$; maximum factor
relative-norm difference was $1.11\times10^{-7}$. Artifact:
`output/metric_contractions/nccl_ws4_unequal_two_sweeps.json`.

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 scripts/benchmark_lowrank_metric_refresh.py \
  --backend nccl --dimensions 1536 256 --rows 8192 --row-stride 64 --rank 8 \
  --sweeps 2 --seed 42 --warmup 5 --steps 20 --trials 4 \
  --output output/metric_contractions/nccl_ws4_unequal_two_sweeps.json
```

### Actual NCCL regression and short optimizer trajectories

The regression workers now support real CUDA tensors and NCCL, not only Gloo
or mocked reductions. NCCL tests are opt-in with `PSILORA_TEST_NCCL=1`, require
explicitly selected idle devices, and exercise both two and four ranks.

**14 focused tests passed**, including the existing local/Gloo/CUDA tests and
both actual NCCL cases. Those NCCL cases check FP64/FP32 arithmetic, unequal
and empty local contributions, beta endpoints, one to three sweeps,
initialization/reseeding, no raw-factor gathers in initialized ALS, exact rank
replication, and four 12-step optimizer trajectories. Training seeds are
31/75; arithmetic seed is 1234. All paths still use the original solver.

Maximum deviations from the original gathered reference across all ranks:

| NCCL ranks | Raw arithmetic factor absolute error | Training parameter absolute error | Relative post-step loss error |
| --- | ---: | ---: | ---: |
| 2 | $2.98\times10^{-8}$ | $3.80\times10^{-5}$ | $4.69\times10^{-7}$ |
| 4 | $1.49\times10^{-8}$ | $2.67\times10^{-5}$ | $1.81\times10^{-6}$ |

Training parameter deviations can exceed the single-refresh errors because
conditioning and multiple steps amplify changed FP32 reduction grouping.
The trajectories passed the existing close checks and relative loss bound
$10^{-5}$. Saved rank artifacts are under
`output/metric_contractions/nccl_regression/`.

Exact regression command:

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1,2,3,4 PSILORA_TEST_NCCL=1 OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m pytest -q \
  tests/test_distributed_metric_contractions.py \
  --basetemp=output/metric_contractions/nccl_regression
```

### Interpretation and remaining work

The **multi-GPU steady-state refresh speedup is now measured**, including the
coordination scalar, checked solver and final state copy. The large four-GPU
gain is consistent with eliminating raw-factor gathering across PCIe bridges
and redundant global contractions.

These results still exclude initial eigenseeding, transformed-preconditioner
construction, diagonal EMA updates, clipping, projection, model forward/backward
and DDP parameter-gradient reduction. They are not end-to-end Qwen throughput
or full-task convergence measurements. The optimizer implementation and recipe
were not changed during this NCCL validation; only test coverage was extended.