# Low-rank runtime: CUDA and NCCL probes

## Fixed-recipe code reduction: shared input metrics (2026-10-06)

Close inspection found real duplicated metric work, not just overhead inside a
required solve: Q and V in each attention layer receive the same input tensor,
but the optimizer updates, recompresses and transforms its input covariance twice.
For low-rank K-FAC, the input statistic coefficient is `(1-beta2)/token_count`,
independent of output width. At identical initial metric state, both modules have
the same input diagonal EMA, ALS factor trajectory and transformed descriptor.
Output metrics and parameter projections remain distinct.

The benchmark-only `SharedInputMetricTrainingProbe` eliminates that duplication.
It verifies persistent input storage/shape/stride/dtype and adapter shape, then
checks initial raw metric equality. A small distributed fingerprint reduction
ensures every rank agrees on which modules may skip metric collectives. Canonical
input metrics are computed with the original routines; raw state is copied into
independent sibling buffers and immutable transformed descriptors are reused.
The FP32 input conversion is reused as well. No rank, refresh cadence, damping,
solver fallback, beta or learning rate is changed.

In Qwen's Q/V setup, every measured update on every rank confirms **28 shared
input sides**: metric-side ALS updates and descriptor builds drop from 112 to
84 per refresh (25% fewer sides, including 28 width-1536 sides). This logically
removes 280 ALS matrix multiplies, 84 refresh collectives, 84 seed/solve scalar
reads, 56 ALS Cholesky calls, 28 eigendecompositions, 28 descriptor Cholesky calls
and 112 descriptor scalar reads per refresh. These operation counts follow from
the previously verified per-side trace; a new trace was deliberately not enabled
for the runtime comparison because of the established observer effect.

### Completed Qwen comparison

| Seed | Reference step (s) | Reuse step (s) | Saved (ms/update) | Reduction | Reference perplexity | Reuse perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.52868667 | 1.50820158 | 20.485 | 1.340% | 9.26071889 | 9.26054225 |
| 1 | 1.56615576 | 1.53779428 | 28.361 | 1.811% | 9.25305172 | 9.25243403 |

Mean paired saving is **24.423 ms/update**, without timing instrumentation beyond
the production runtime profiler. Validation loss deltas are `-1.90735e-5` and
`-6.67572e-5`; relative perplexity changes are `-0.001907%` and `-0.006675%`.
Neither result establishes a quality improvement or long-run convergence
equivalence; the short pilot shows no observed degradation. One run per
variant/seed on a shared server gives no formal timing confidence interval.
Reference ran first at seed 0; reuse ran first at seed 1. All 16 rank profiles
have 100 measured updates. No metrics are skipped during timing warmup.

Peak allocation is 18.191607 GiB reference versus 18.188190 GiB reuse in both
pairs, a small 3.5 MiB difference, not a substantial memory improvement. The probe
retains FP32 canonical inputs until the step ends; another configuration can have
a different optimizer-phase peak despite unchanged whole-step peaks here.

Protocol: pinned Qwen snapshot `8faed761d45a263340a0528343f099c05c9a4323`,
WikiText-103 raw, four A6000 GPUs physical 1-4, BF16/checkpointing, Q/V, r=k=8,
cadence 5, power 0.5, damping `1e-5`, beta1 0, beta2 0.95, LR 0.2, length 1024,
global batch 32, device batch 8, accumulation 1, 130 updates per run (30 timing
warmup + 100 measured), seeds 0/1. Full validation evaluation, test unused.
Artifacts: `output/shared_input_training_ws4/training_summary.json` and
`seed{0,1}/{reference,shared_inputs}/f_psilora_rfr/` below that root, with exact
`run_config.json` commands, logs, trainer results and four rank profiles each.
An initial candidate startup failed on tensor membership comparison before any
updates; its logs are preserved at `seed0/shared_inputs_failed_identity/` and
excluded. The fix uses parameter identity and has a two-group regression.

### Guards and limits

- Reuse is benchmark-only and opt-in via `--metric-transform shared_inputs`.
  Production optimizer source/defaults and the user's notebook are unchanged.
- Reuse is disabled after differing inputs cause differing metric histories.
  Optimizer checkpoint loading invalidates eligibility and rechecks raw state.
  Manual external state mutation without loading is not supported by the probe.
- Canonical descriptor refresh failure delegates sibling descriptor handling
  back to the original per-module fallback; it must not force a stale canonical
  descriptor on a sibling that would refresh successfully.
- Only single-packet factor batches are eligible. Multi-packet `tensors()` creates
  temporary concatenations, whose allocator addresses are unsafe alias keys.
  Accumulation-2 fallback, input divergence/rejoin, checkpoint reload and forced
  refresh failure pass bitwise parameter/raw-state parity in the CPU/CUDA tests.
- The standard factor iterator pops hook batches. Capture and process it once;
  iterating again causes fallback SGD and can make zero-state equality look like
  a false success. Tests now require genuinely initialized nonzero metric state.
- Raw state buffers remain separate. The immutable descriptor may be shared;
  later diverging inputs can safely return to independent updates.

Exact launch for both orders (after checking GPU occupancy):

```bash
conda activate oplora
for seed in 0 1; do
  if [[ "$seed" == "0" ]]; then
    variants=(reference shared_inputs)
  else
    variants=(shared_inputs reference)
  fi
  for variant in "${variants[@]}"; do
    CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      python scripts/benchmark_qwen_resources.py \
      --output-root "output/shared_input_training_ws4/seed${seed}/${variant}" \
      --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
      --methods f_psilora_rfr --metric-transform "$variant" --num-gpus 4 \
      --rank 8 --metric-rank 8 --precondition-frequency 5 --block-size 1024 \
      --global-batch-size 32 --per-device-train-batch-size 8 \
      --warmup-steps 30 --measured-steps 100 --seed "$seed" --preprocessing-num-workers 8
  done
done
python scripts/benchmark_qwen_resources.py --summarize-training \
  --output-root output/shared_input_training_ws4
```

### Next code-level targets, not measured savings

1. **Compute metric Grams in compressed form.** `scaled_low_rank_sum` currently
   forms a wide metric-scaled LoRA factor, then immediately contracts it to an
   r-by-r Gram. For additive `M=D^p+V.T @ Lambda^p @ V` and row factor R,
  set `projected = R @ V.T`, with `diag_power` and `eigenvalue_power` the
  diagonals of `D^p` and `Lambda^p`. Then
  `R @ M @ R.T = (R * diag_power) @ R.T + (projected * eigenvalue_power) @ projected.T`.
   This avoids reconstructing the width-by-r low-rank correction just to discard
   it in a Gram. Start with beta1=0, lookahead=0/input-first, where scaled factors
   are used only for these Grams. It changes FP32 grouping: stress projection,
   trajectories and actual quality must pass before adoption. No speedup measured.
2. **Schedule independent projection half-updates together.** At the default
   lookahead=0 and input-first order, both updates use the old A/B factors. Their
   raw-gradient contractions can be computed before the reductions and evaluated
   in grouped phases, reducing every-step dispatch/collective launches. This is
   not valid unchanged for alternating/lookahead updates or arbitrary output-first
   order. Keep separate checked solves and test packed reduction roundoff/peak
   staging memory. Earlier packed *metric ALS* probes did not save reliable time;
   they are not evidence that this different every-step path will win.
3. **Reuse the initial ALS Gram.** In `distributed_low_rank_metric_sum`, the first
   half uses `next_out is weight_out`; `next_out.T @ weight_out` and
   `next_out.T @ next_out` are the same product. Compute once before adding ridge,
   preserving the current expression order and successful/fallback jitter policy.
   This is a smaller local opportunity, not a claim of tens of milliseconds.

The measured input-reuse and earlier batched-descriptor savings are **not additive
by assumption**: they overlap on descriptor work. Measure a combined candidate
before claiming a combined speedup. The current result removes genuine duplicate
work at fixed recipe, but does not eliminate the full low-rank-versus-diagonal gap.

## Full-training attribution and observer control (2026-10-06)

The previously completed HF profiles lacked optimizer subphase counters because
`HFProfilerCallback` looked for `get_runtime_metrics` on the Accelerate wrapper,
not its inner optimizer. The callback now unwraps consistently with the existing
state-byte reader; direct/wrapped regression tests pass. This fixes reporting,
not optimizer arithmetic. Existing host timers remain **unsynchronized host
windows**, not CUDA-exclusive execution time.

Five new full-Qwen/WikiText-103 runs completed: three instrumented baselines
(AdamW, diagonal F, low-rank F), then two production-path F controls without
events or traces. Each used physical GPUs 1-4, seed 0, the pinned checkpoint
below, BF16/checkpointing, Q/V, adapter rank 8, low-rank metric rank 8,
length 1024, global batch 32, device batch 8, accumulation 1, 30 warmup and
100 measured updates. The existing recipes are unchanged, including diagonal
beta2 0.99 versus low-rank beta2 0.95 and low-rank cadence 5. This diagnoses
recipe runtime; it is not a metric-only quality comparison. Main optimizer math
is unchanged and the user's separate Cholesky branch is not merged here.

Analysis uses the same updates 35-129 in every run: **95 updates**, excluding
the five traced updates 30-34. Each instrumented rank has one forward/backward/
optimizer interval and 56 staging/projection calls per update; low-rank has
19 refresh updates with 112 raw-factor calls each. CUDA events are resolved
at the existing step-end synchronization, never after each operation. Stream
intervals include dispatch gaps and NCCL waiting. Nested intervals must not be
added to their parents. Traces contain mirrored GPU annotation ranges: use only
`cat=user_annotation` for CPU containment, and only `cat=kernel` for kernel sums.

| Run | AdamW (ms/update) | Diagonal F | Low-rank F | Low-rank minus diagonal |
| --- | ---: | ---: | ---: | ---: |
| Events/ranges, traced updates excluded | 1327.77 | 1540.39 | 1650.53 | 110.14 |
| Production controls, no events/traces | not repeated | 1438.50 | 1580.05 | **141.55** |

These are slowest-rank mean full-step times. The observer effect is substantial:
instrumentation adds 101.89 ms to diagonal and 70.48 ms to low-rank, shrinking
the apparent gap by 31.41 ms. Therefore **do not claim the instrumented phase
split exactly decomposes the uninstrumented 141.55 ms gap**. One run per variant
on a shared server cannot separate all instrumentation effects from run noise.
The old chart's exact revision/configuration is still unverified.

### Where the extra work runs

The restored production counters attribute the extra **optimizer host window**
as follows, averaging matched rank means over the same 95-update window:

| Host window | Low-rank minus diagonal (ms/update) |
| --- | ---: |
| Raw-factor refresh, amortized over cadence | 60.99 |
| Parameter projection | 42.28 |
| Transformed descriptors | 23.81 |
| Raw diagonal statistics | 3.42 |
| Clipping | 0.14 |
| Other optimizer dispatch/staging | -0.93 |
| **Whole optimizer invocation** | **129.71** |

Whole-step rank-mean difference is 141.32 ms. Forward/backward host windows
change by -2.44 ms combined, and the residual outside these three host windows
increases by 14.05 ms: net **11.62 ms outside the optimizer window**. That
residual includes pending CUDA completion and step-boundary work; it has **not**
been assigned to a single operation. Host subphases may absorb preceding GPU
work when they synchronize, so these are call-window costs, not kernel costs.

The independent event split locates the same three large regions: raw-factor
refresh +43.94 ms, descriptor transforms +27.87 ms, projection +48.44 ms, other
optimizer work +1.77 ms, giving +122.02 ms optimizer stream elapsed. The
rank-averaged full-step difference is +110.87 ms, with -11.15 ms elsewhere.
Projection includes inverse application +17.29 ms and metric multiplication
+12.05 ms; those are **nested**, not extra additions. Collectives redistribute
waiting across ranks: raw-statistics-exclusive deltas range -10.12 to +18.92 ms,
whereas raw-factor deltas are stable at +43.71 to +44.19 ms. The summary preserves
all rank phase records rather than pretending the slowest rank's split is unique.

CPU-only trace containment on rank 0 verifies the actual extra operations over
five updates (four ordinary and one refresh):

| Region | Extra matrix multiplies | Extra scalar reads | Extra collectives | Extra Cholesky | Extra eigh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw-factor ALS refresh | 1120 | 336 | 336 | 224 | 0 |
| Descriptor transforms | 336 | 448 | 0 | 112 | 112 |
| Metric inverse application | 1120 | 0 | 0 | 0 | 0 |
| Metric multiplication | 1120 | 0 | 0 | 0 | 0 |
| **Total** | **3696** | **784** | **336** | **336** | **112** |

Both F methods have the same 560 projection collectives, 560 raw-diagonal
collectives and 560 proximal projection Cholesky calls in this window. Those
shared calls cannot explain the low-rank-specific excess by count alone.
Raw-factor CPU stream synchronization totals 46.81 ms in the traced refresh;
descriptors 4.68 ms. These waits include queued work and are **not** estimates
of time recovered by deleting status checks. There is no evidence that
`cholesky_ex` alone accounts for the gap.

**Conclusion:** the major extra work is identified in the full training path:
periodic raw ALS and descriptor construction, plus repeated low-rank inverse/
multiply corrections during every projection. Reducing rank or refresh frequency
changes the recipe; fixed-recipe work should target these operations and their
dispatch/check/collective scheduling. No unmeasured optimization is promised.
The already completed batched-descriptor pilot recovered 22.6-29.7 ms; it cannot
remove the separate ALS and every-step projection costs.

Artifacts: `output/qwen_runtime_attribution_ws4/attribution_summary.json`,
three case directories with configs/logs/results/four rank profiles/five-update
traces, and `output/qwen_runtime_control_ws4/{f_psilora_rf0,f_psilora_rfr}/` with
the two production controls. All 20 rank profiles and five evaluations completed.
The notebook is unchanged. Exact launch commands (after checking GPU occupancy):

```bash
conda activate oplora
CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python scripts/benchmark_qwen_resources.py \
  --output-root output/qwen_runtime_attribution_ws4 \
  --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
  --methods lora_adamw f_psilora_rf0 f_psilora_rfr --num-gpus 4 \
  --rank 8 --metric-rank 8 --precondition-frequency 5 --block-size 1024 \
  --global-batch-size 32 --per-device-train-batch-size 8 \
  --warmup-steps 30 --measured-steps 100 --seed 0 --preprocessing-num-workers 8 \
  --cuda-attribution --trace-steps 5
CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python scripts/benchmark_qwen_resources.py \
  --output-root output/qwen_runtime_control_ws4 \
  --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
  --methods f_psilora_rf0 f_psilora_rfr --num-gpus 4 \
  --rank 8 --metric-rank 8 --precondition-frequency 5 --block-size 1024 \
  --global-batch-size 32 --per-device-train-batch-size 8 \
  --warmup-steps 30 --measured-steps 100 --seed 0 --preprocessing-num-workers 8
python scripts/benchmark_qwen_resources.py --summarize-attribution \
  --output-root output/qwen_runtime_attribution_ws4
```

## Real-training pilot results (2026-10-06)

All four Qwen/WikiText-103 runs completed and evaluated. At unchanged rank,
cadence, damping and training budget, batched transforms reduced measured
full-step time by **22.56-29.66 ms (1.46-1.91%)**. Final validation perplexity
changed by only **+0.00031% / +0.00644%**, well inside the predeclared 0.5%
pilot tolerance. There is no observed meaningful quality penalty in this pilot,
but two 250-update trajectories do not establish long-run equivalence.

| Seed | Variant | Slowest-rank mean step (s) | Validation loss | Validation perplexity | Peak allocation (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Reference | 1.551816 | 2.20833373 | 9.10053980 | 18.191607 |
| 0 | Batched transforms | 1.522158 | 2.20833683 | 9.10056801 | 18.191577 |
| 1 | Reference | 1.549117 | 2.20770764 | 9.09484385 | 18.191607 |
| 1 | Batched transforms | 1.526554 | 2.20777202 | 9.09542934 | 18.191577 |

Saved per-step time is 29.657 ms at seed 0 and 22.564 ms at seed 1, averaging
26.110 ms across the two paired differences. Relative throughput gains are
1.95% and 1.48%. All four rank means are consistent within each run; every rank
recorded 200 measured steps. These are real full-step measurements including
forward/backward, clipping, raw statistics/ALS, transforms and parameter updates,
not the earlier synthetic projection-region extrapolation. The longer absolute
step time relative to the user's older chart means these runs cannot be used as
an exact decomposition of that chart.

Peak allocated memory differs by only -32 KiB in both pairs, not a meaningful
memory saving. Reserved peaks were 21.7715 GiB for reference and 21.7637 GiB
for batching. The whole-training peak is dominated by other phases in this
configuration; this does not imply zero extra instantaneous staging/storage cost
or guarantee unchanged peak memory for another model or batch regime. The
existing shallow optimizer-state counter is not a complete transformed-state
accounting and is not used for an optimizer-state saving claim.

Average training losses were 2.24163111 / 2.24161269 (reference/batched) at seed
0 and 2.23236366 / 2.23240909 at seed 1. Validation loss changes were
`3.09944e-6` and `6.43730e-5`. Neither recipe was retuned. The runs used full
validation evaluation; there was no test-set-based selection.

**Decision:** this is a modest, worthwhile **opt-in** systems improvement when
a roughly 1.5-2% speedup matters. It does not remove the whole low-rank overhead,
and the earlier synthetic small-diagonal gate still fails for the fully batched
path. Keep the implementation benchmark-only pending longer matched training
and numerical-stability coverage; do not silently enable it by default. The
observed runtime-versus-quality tradeoff is favorable in this tested regime,
not established universally. Reversed variant order across seeds reduces one
order effect, but there is only one training run per variant/seed and no formal
confidence interval for shared-server timing noise.

Artifacts: `output/batched_transform_training_ws4/training_summary.json` plus
the four per-run configs, logs, trainer results and rank profiles described
below. Focused training/launcher/optimizer/distributed regressions passed:
**127 passed, 2 skipped**. All benchmark workers exited and released GPUs 1-4;
production optimizer source and the user's notebook edits were left unchanged.

## Real-training pilot protocol (2026-10-06)

The follow-up uses the actual Qwen2.5-1.5B model and WikiText-103, not fixed
synthetic factors. The experimental subclass batches transformed descriptors
on refresh steps and retains production raw statistics, metric-factor ALS,
clipping, inverse application and parameter projection. Production optimizer
source and defaults are unchanged. It stages independent adapter updates before
the grouped transform, so peak memory and any staging cost must be measured.

- Pinned checkpoint: `Qwen/Qwen2.5-1.5B`, revision
  `8faed761d45a263340a0528343f099c05c9a4323`, loaded from its local HF snapshot.
- Dataset: `wikitext`, `wikitext-103-raw-v1`; raw split fingerprints:
  train `f697edc678db8d0f`, validation `31da63fa48ff7015`, test `def9448efb80c1ee`.
  Final evaluation uses the entire tokenized validation split; test is unused.
- Seeds 0 and 1; reference then batched at seed 0, batched then reference at seed 1.
- Four RTX A6000 GPUs, physical 1-4; BF16 base, gradient checkpointing, Q/V targets.
- Adapter and metric ranks 8, refresh cadence 5, power 0.5, damping `1e-5`,
  beta1 0, beta2 0.95, LR 0.2, linear scheduler/warmup ratio 0.03.
- Sequence length 1024, global batch 32, device batch 8, accumulation 1.
- 250 optimizer updates per run: 50 timing warmup and 200 measured updates,
  8,192,000 global training tokens. No parameter or metric updates are skipped
  for timing warmup. Preprocessing uses eight workers identically across runs.
- Timing: existing runtime profiler, slowest rank's mean measured full-step time.
  Memory: largest per-rank measured CUDA allocation peak, excluding initialization.
- Quality: final validation cross-entropy/perplexity, and logged training losses.
  A relative perplexity increase of at most 0.5% is a predeclared **pilot**
  criterion, not a full-task or long-run convergence guarantee.

Each run records `run_config.json`, all rank profiles, trainer results and logs
under `output/batched_transform_training_ws4/seed{0,1}/{reference,batched_transform}/f_psilora_rfr/`.
`training_summary.json` at that root checks matching recipe fields and reports
time, throughput, loss/perplexity and peak-memory differences. Summary generation
is supported by `--summarize-training` on the existing Qwen resource launcher.
Incomplete runs do not enter the summary.

An initial reference attempt on GPUs 0-3 remained at startup after preprocessing,
with all ranks spinning and only about 0.5 GiB allocated per GPU. It was stopped;
its logs are preserved under `output/batched_transform_training/seed0/reference/`.
A tiny initialized-metric NCCL check succeeded on GPUs 1-4 before restarting.
This startup delay is not an optimizer or steady-state timing result.

Exact paired launch (after `conda activate oplora` and checking device occupancy):

```bash
run_training_pilots() {
  for seed in 0 1; do
    if [[ "$seed" == "0" ]]; then
      variants=(reference batched_transform)
    else
      variants=(batched_transform reference)
    fi
    for variant in "${variants[@]}"; do
      CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
        python scripts/benchmark_qwen_resources.py \
        --output-root "output/batched_transform_training_ws4/seed${seed}/${variant}" \
        --model /home/abdulla.almansoori/data/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323 \
        --methods f_psilora_rfr --metric-transform "$variant" --num-gpus 4 \
        --rank 8 --metric-rank 8 --precondition-frequency 5 \
        --warmup-steps 50 --measured-steps 200 --seed "$seed" \
        --preprocessing-num-workers 8 || return
    done
  done
  python scripts/benchmark_qwen_resources.py --summarize-training \
    --output-root output/batched_transform_training_ws4
}
run_training_pilots
```

## Fixed-cadence diagnosis (2026-10-06)

The extra runtime is not explained solely by applying a rank-eight correction.
Separate actual four-GPU measurements at the same Q/V geometry isolate two
substantial refresh regions and a smaller every-step projection penalty:

| Region | Seed 1234 (ms) | Seed 42 (ms) | Frequency | Step-equivalent cost |
| --- | ---: | ---: | --- | --- |
| Raw metric-factor ALS, all 112 sides | 225.61 | 227.23 | Every 5 steps | 45.12 / 45.45 ms |
| Reference descriptor construction | 138.15 | 123.53 | Every 5 steps | 27.63 / 24.71 ms |
| Low-rank projection | 92.45 | 101.77 | Every step | Same as region time |
| Diagonal projection control | 72.88 | 76.55 | Every step | Same as region time |
| Projection difference | 19.57 | 25.22 | Every step | Same as region time |
| Raw diagonal statistics | 43.17 | 42.66 | Every step | Common work, not all low-rank overhead |

The scale of these regions is consistent with much of the chart's roughly
110-120 ms low-rank/diagonal gap. **They are not an exact additive attribution
of that chart:** they are separate synthetic runs, with shared-server timing
variability, and no raw full-Qwen trace from the chart was available. Projection
controls use identical factors, rank, coefficient and ridge but remove the
low-rank metric correction; they are a diagnostic ablation, not a quality-matched
alternative optimizer. Clipping, hook traffic, FP32 staging, parameter copies and
forward/backward remain outside the probe. Chart revision/configuration is also
unverified; these measurements use the current production source on main, not
an assumed version of the separate Cholesky-fix branch.

Phase artifacts are `output/inverse_cache/phases_nccl_ws4_qwen_seed1234.json`
and `output/inverse_cache/phases_nccl_ws4_qwen_seed42.json`. Descriptor times
above come from the batched-transform comparison artifacts. All runs use
28 Q + 28 V adapters, widths 1536/1536 and 1536/256, adapter/metric rank 8,
8192 local rows, additive power 0.5 and no TF32. Phase measurements use beta2
0.95, one metric ALS sweep, metric ridge `1e-6`, initially nonzero replicated
states, five warmup iterations, 20 measured iterations and four alternating-order
trials. Raw state evolves within each phase. Descriptor comparisons use the
earlier 10/50/four-trial schedule. Samples use the slowest of four NCCL ranks;
reported central values are medians of trial means. GPUs 1-4 were idle when
selected; other occupied GPUs were not used.

### What the traces establish

Reference descriptor construction launches 112 eigensolves and 112 Cholesky
factorizations per refresh. It also performs 448 scalar extractions and 224
dynamic `nonzero` operations. Grouping the 84 width-1536 and 28 width-256
descriptors reduces these to two eigensolves, two Cholesky calls, four scalar
extractions and no `nonzero`. The one-GPU trace's actual CUDA kernel count falls
from 6636 to 104. This is evidence of avoidable dispatch/synchronization overhead,
not just a complexity argument about the low-rank metric.

Raw refresh separately executes 1120 matrix multiplications, 224 checked
Cholesky solves, 336 scalar extractions and 336 collectives: 112 integer seed
checks plus 224 floating-point contractions. Packing contractions removes most
collectives but leaves the matrix/solver work intact and requires a second
factor-scaling pass in this memory-bounded prototype. The trace's scaling device
time increases from about 27 to 53 ms. Collective kernels include waiting for
other ranks, and profiling perturbs scheduling, so their summed durations must
not be treated as unprofiled training cost. No timing claim uses the short
profile runs.

Raw trace artifact: `output/inverse_cache/raw_profile_nccl_ws4_qwen_seed1234.json`.
The collector exports Chrome traces beside each profile artifact and sums only
events with category `kernel`, excluding overlapping user annotations.

### Fixed-recipe implementation experiments

| Candidate | Seed 1234 | Seed 42 | Decision |
| --- | ---: | ---: | --- |
| Fully batched descriptors, saved per projection-plus-refresh step | 31.27 ms | 21.74 ms | Promising cost target, fails stressed projection gate |
| Deferred checks + batched elementwise work, saved per step | -1.72 ms | 2.45 ms | Numerical gate passes; wall-time benefit not reliable |
| Packed raw contractions, saved per refresh | 0.47 ms | -0.57 ms | No dependable gain; stressed projection gate fails |
| Async original-sized contractions, saved per refresh | -6.02 ms | 8.46 ms | Numerical gate passes; no dependable gain |

Fully batched descriptor construction falls from 138.15 to 11.16 ms at seed
1234 and 123.53 to 10.06 ms at seed 42. Ordinary projections are unchanged
mathematically. All eight paired amortized trials improve, but the full V
projection at raw diagonal floor `1e-5` fails the unchanged `rtol=3e-4,
atol=3e-6` gate: 21/12288 elements, greatest failing absolute difference
`6.84e-5`. Retaining unbatched products, eigensolves and Cholesky calls passes
that same gate but substantially reduces the gain. Its descriptor-only saving
is 59.07/45.38 ms per refresh; noisy ordinary-step timing offsets those gains
in the combined region. Neither variant is enabled in production.

Packing raw contractions changes floating-point reduction grouping despite
retaining the same per-metric matrix products and checked solves. Normal-floor
factor and full projection gates pass on every rank, but the small-floor
projection fails at 34/12288 elements, greatest failing absolute difference
`8.39e-5`. The async original-sized variant passes this stress gate. Passing a
normal-floor gate, small norm error or short trajectory is not a convergence
guarantee. Per-descriptor inverse diagnostics also do not substitute for the
multi-descriptor projection gate.

Synthetic amortized peak allocation is 132.68 MiB for reference descriptors,
152.24 MiB for full batching and 147.03 MiB for deferred checks. Batched views
retain their backing arrays; zero additional inverse-cache bytes does not mean
zero batching memory cost. Raw-phase peak memory is not reported. No full-model
memory claim follows from this probe.

**Recommendation:** prioritize cross-adapter batching of descriptor construction
and the complete ALS compute/solve sequence at fixed rank/cadence, not merely
collective packing or asynchronous reductions. Descriptor batching has a measured
benefit, but numerical conditioning must be addressed before adoption. The
current experiments establish no production-ready, quality-preserving change
that removes the whole chart gap. Evaluate real trained metric scales and
full-model trajectories; do not relax tolerances or silently change damping.

Artifacts use stems `batched_nccl_ws4_qwen_seed{1234,42}`,
`deferred_nccl_ws4_qwen_seed{1234,42}`,
`packed_phases_nccl_ws4_qwen_seed{1234,42}` and
`async_phases_nccl_ws4_qwen_seed{1234,42}`, all under `output/inverse_cache/`.
Failed artifacts `batched_cuda_qwen_small_floor_seed1234.json` and
`packed_phases_nccl_ws4_small_floor_seed1234.json` deliberately contain no timings.
Passing stress artifacts are `deferred_cuda_qwen_small_floor_seed1234.json`
and `async_phases_nccl_ws4_small_floor_seed1234.json`. Focused regressions:
**99 passed, 2 skipped**; actual four-rank parity gates were run separately.

### Reproduce the diagnosis

Activate `oplora` and confirm GPUs 1-4 are unoccupied before these commands.
Descriptor comparison launches follow. The original seed-1234 deferred-check
run additionally used `--profile-transforms`; each artifact records its exact
worker command and profiler setting. For that original command, add that flag
to the deferred-check invocation below at seed 1234 only.

```bash
conda activate oplora
for seed in 1234 42; do
  CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
    /home/abdulla.almansoori/miniconda3/envs/oplora/bin/torchrun \
    --standalone --nproc_per_node=4 scripts/benchmark_lowrank_inverse_cache.py \
    --candidate batched_transform --warmup 10 --steps 50 --trials 4 --seed "$seed" \
    --output "output/inverse_cache/batched_nccl_ws4_qwen_seed${seed}.json"
  CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
    /home/abdulla.almansoori/miniconda3/envs/oplora/bin/torchrun \
    --standalone --nproc_per_node=4 scripts/benchmark_lowrank_inverse_cache.py \
    --candidate deferred_checks --warmup 10 --steps 50 --trials 4 --seed "$seed" \
    --output "output/inverse_cache/deferred_nccl_ws4_qwen_seed${seed}.json"
done
```

Exact raw-refresh comparison launches (omit `--async-reductions` and use the
`packed_phases` output stem for the measured packed variant):

```bash
for seed in 1234 42; do
  CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
    /home/abdulla.almansoori/miniconda3/envs/oplora/bin/torchrun \
    --standalone --nproc_per_node=4 scripts/benchmark_lowrank_inverse_cache.py \
    --candidate deferred_checks --diagnostics-only --async-reductions \
    --warmup 5 --steps 20 --trials 4 --seed "$seed" \
    --output "output/inverse_cache/async_phases_nccl_ws4_qwen_seed${seed}.json"
done
```

The original phase-only artifacts predate the packed control; current diagnostic
mode additionally gates and times that control. Exact final trace launch:

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/torchrun \
  --standalone --nproc_per_node=4 scripts/benchmark_lowrank_inverse_cache.py \
  --candidate deferred_checks --diagnostics-only --profile-transforms \
  --warmup 0 --steps 5 --trials 1 --seed 1234 \
  --output output/inverse_cache/raw_profile_nccl_ws4_qwen_seed1234.json
```

## Inverse-cache decision

The candidate saves approximately **7–10.5 ms per synthetic 56-adapter step**
on one GPU and **4.3–14.4 ms on four GPUs**, including descriptor reconstruction
every five steps. Timing variability is substantial; one paired four-GPU trial
regressed. This is a modest local optimization, **not evidence that it removes
the full 110–120 ms Qwen gap**. Keep it benchmark-only: the small-diagonal
projection stress gate failed again on 2026-10-06, and neither full-model timing
nor full-task convergence has been established.

Production optimizer source is unchanged. The experiment is isolated in
`scripts/benchmark_lowrank_inverse_cache.py`; numerical/trajectory regressions
are in `tests/test_lowrank_inverse_cache_probe.py`.

## Candidate algebra

For the additive metric power, write the existing transformed metric as

$$
M=D_p+V^T\Lambda_p V,
\quad E=D_p^{-1},
\quad K=\Lambda_p^{-1}+VEV^T.
$$

The production successful-Cholesky branch uses
$L L^T=K+10^{-6}I$ and evaluates the inverse correction with a new
`cholesky_solve` on each application. At descriptor construction, the probe
instead computes

$$
B=VE,\qquad T=(LL^T)^{-1}B.
$$

Then inverse application to row matrix $R$ becomes

$$
RE-(RB^T)T.
$$

This preserves the production Cholesky jitter and is algebraically equivalent
to that successful branch. It changes FP32 operation grouping, so it is **not
bitwise equivalent**. If the checked Cholesky status fails, the probe delegates
to the original inverse application and checked fallback unchanged. Power-zero,
empty spectral correction, whitened mode, and forward metric multiplication also
retain the original path.

Two Woodbury solves per adapter update are eliminated; the two proximal
parameter-projection solves remain. For 56 adapters, this removes 112
Woodbury calls per ordinary step but adds 112 wider-RHS solves per refresh.
The additional two thin caches occupy **8.3125 MiB** across the tested geometry.

## Single-GPU Setup

- Date: 2026-10-06; PyTorch 2.6.0+cu124, CUDA 12.4, conda `oplora`.
- One NVIDIA RTX A6000, physical GPU 1. GPUs 1–4 had 18 MiB allocated and no
  compute processes at both availability checks; only GPU 1 was used.
- Synthetic 28-layer Q/V geometry: 28 adapters with input/output widths
  1536/1536, and 28 with widths 1536/256.
- Adapter rank 8, metric rank 8, 8192 local factor rows.
- FP32 inputs, factors, weights and metric operations; TF32 disabled.
- Non-alternating production `scaled_low_rank_sum` (`num_iters=0`), gradient
  coefficient -0.2, projection ridge `1e-5`.
- Additive metric power 0.5, constant raw diagonal floor 0.3, factor scale 0.1.
  These are synthetic conditioned metrics, not descriptors sampled from a
  trained Qwen checkpoint.
- Seeds 1234 and 42; 10 warmup steps, 50 measured steps per method per trial,
  four trials with alternating reference/candidate order. Complete five-step
  refresh cycles are measured. CUDA is synchronized at step boundaries.
- Adapter weights/metrics are distinct, but synthetic activation/gradient
  factors are shared between adapters of the same shape to reduce input storage.
  Weights and raw factors do not evolve during timing.

The amortized scope rebuilds both transformed metrics every fifth step and runs
all 56 production projections every step. It **excludes** forward/backward,
clipping, factor staging, raw metric statistics, metric-factor ALS and its
communication, initial eigenseeding, and parameter copies. No NCCL process group
was initialized in these measured runs. These are not whole optimizer or Qwen
training measurements.

## Single-GPU Results

Times below are the **median of four trial mean wall times**, in milliseconds,
for all 56 adapters. The mean, not per-step median, is used to include refresh
spikes at their correct frequency.

| Scope | Seed | Reference | Cached inverse | Saved |
| --- | ---: | ---: | ---: | ---: |
| Inverse application only | 1234 | 18.51 | 6.47 | 12.05 |
| Descriptor construction only | 1234 | 111.72 | 122.98 | -11.25 |
| Cached projection only | 1234 | 59.29 | 47.44 | 11.85 |
| Projection + construction every 5 steps | 1234 | 82.64 | 72.15 | **10.49** |
| Inverse application only | 42 | 21.85 | 7.54 | 14.31 |
| Descriptor construction only | 42 | 107.94 | 119.06 | -11.12 |
| Cached projection only | 42 | 57.76 | 46.32 | 11.44 |
| Projection + construction every 5 steps | 42 | 93.76 | 86.60 | **7.16** |

The targeted amortized region improved approximately **12.7%** at seed 1234
and **7.6%** at seed 42. Relative to a roughly 0.86–0.87 s Qwen step, these
absolute savings would be only about 0.8–1.2% *if they transferred unchanged*;
that extrapolation is not a measured training gain.

Seed 42 had substantial shared-server timing variability. Its reference trial
means were 98.51/94.21/93.32/79.22 ms; candidate means were
89.54/94.86/83.67/77.51 ms. One paired trial regressed slightly. Seed 1234 was
more stable: reference 84.02/81.56/81.10/83.73 ms and candidate
72.74/72.06/71.98/72.24 ms. Do not interpret the seed-to-seed timing difference
as an optimization-performance difference or promise a fixed saving.

Artifacts:

- `output/inverse_cache/cuda_qwen_seed1234.json`
- `output/inverse_cache/cuda_qwen_seed42.json`
- `output/inverse_cache/cuda_qwen_small_floor_seed1234.json` (failed gate;
  deliberately no timings)

## Four-GPU Follow-up

Physical GPUs 1–4 were checked twice: 18 MiB allocated on each, 0% utilization,
and no compute processes. Other occupied GPUs were not used. Both runs used
four actual NCCL ranks on the same RTX A6000 server, the same synthetic geometry,
raw diagonal floor 0.3, and seeds 1234/42. They retained 10 warmup steps, 50
measured steps per method per trial, four alternating-order trials, and complete
five-step refresh cycles. The production projection's two distributed mean
reductions per adapter are included. Each sample reports the slowest rank.

| Scope | Seed | Reference (ms) | Cached inverse (ms) | Saved (ms) |
| --- | ---: | ---: | ---: | ---: |
| Inverse application only | 1234 | 25.63 | 11.46 | 14.17 |
| Descriptor construction only | 1234 | 119.36 | 139.21 | -19.85 |
| Cached projection only | 1234 | 98.26 | 87.99 | 10.26 |
| Projection + construction every 5 steps | 1234 | 141.03 | 126.64 | **14.40** |
| Inverse application only | 42 | 22.33 | 7.74 | 14.59 |
| Descriptor construction only | 42 | 119.97 | 149.05 | -29.09 |
| Cached projection only | 42 | 97.21 | 89.84 | 7.36 |
| Projection + construction every 5 steps | 42 | 115.74 | 111.41 | **4.33** |

As above, these are medians of trial means, not medians of individual steps.
The targeted amortized region improved 10.2% and 3.7%, respectively. Differences
between isolated scopes are not an additive decomposition of total wall time;
they are separate timed runs with different variability.

Paired amortized savings by trial were 11.85/10.36/23.95/14.61 ms at seed 1234,
and 1.87/10.68/**-7.74**/18.13 ms at seed 42. This does not support a guaranteed
fixed saving. For seed 1234, ordinary-step means were 106.51 -> 87.56 ms and
refresh-step means 279.88 -> 279.73 ms. For seed 42, ordinary steps were
89.70 -> 79.72 ms, while refresh steps increased 227.74 -> 238.97 ms. Moving
the wider-RHS solve to refresh has a measurable cost.

Synthetic peak allocated memory increased from 132.68 to 140.99 MiB per device,
exactly **8.3125 MiB** for the added thin caches. This is not full-training peak.
Rank-zero recorded normal-floor Q/V projection errors were at most
$2.98\times10^{-8}$ absolute and $6.05\times10^{-9}$ norm-relative across both
seeds; the preset projection assertion ran on every rank. Recorded inverse
stress diagnostics still include one elementwise tolerance failure per run.
Normal-floor success must not be represented as passing all numerical gates.

Artifacts:

- `output/inverse_cache/nccl_ws4_qwen_seed1234.json`
- `output/inverse_cache/nccl_ws4_qwen_seed42.json`

This remains a projection/descriptor microbenchmark. It does not time raw
metric-factor ALS, metric statistics, clipping, factor staging, full-model
forward/backward, or parameter copies. No production optimizer change or
full-task quality claim follows from these measurements.

## Numerical evidence and limits

- Each CUDA run checked 24 inverse cases: widths 64/256/1536, powers 0.5/1,
  regular/small-floor/dependent/zero factors. Maximum norm-relative difference
  was approximately $7.4\times10^{-8}$.
- Each run nevertheless had one individual inverse element outside the strict
  `rtol=1e-4, atol=1e-5` check. These failures are recorded, not omitted. Small
  diagonal floors amplify cancellation; a tiny global norm error does not
  prove uniform elementwise accuracy.
- Normal-floor Q/V full projections passed `rtol=3e-4, atol=3e-6`, with maximum
  absolute difference $2.98\times10^{-8}$ and norm-relative difference roughly
  $10^{-8}$.
- With raw diagonal floor `1e-5`, the full-width V-adapter projection failed that
  preset gate at **one of 12288 elements**: absolute difference
  $1.09\times10^{-5}$ and relative difference $7.66\times10^{-4}$ at that
  element. The benchmark aborted before timing this configuration. A separate
  exploratory variant preserving the original diagonal scaling order also
  failed the same gate; it was not added to the benchmark or production code.
- Four 30-step trajectories (CPU/CUDA, refresh interval 1/5, seed 31) passed
  parameter/output tolerances and relative loss tolerance `1e-5`. These are
  short numeric checks, not full-task convergence proof.
- Forced Cholesky-status failure retains exact reference fallback parity.
- Candidate plus existing optimizer equivalence suite: **74 passed**.
- The same 74 tests passed again after the NCCL follow-up. The small-diagonal
  projection gate was separately rerun and reproduced the same failure, without
  relaxing tolerances. Its artifact is
  `output/inverse_cache/cuda_qwen_small_floor_seed1234_recheck.json`, with
  `status="numerical_gate_failed"` and no timings.

## Reproduce

Verify that physical GPU 1 is still free before running. Exact measured commands:

```bash
conda activate oplora
for seed in 1234 42; do
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 \
    /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python \
    scripts/benchmark_lowrank_inverse_cache.py \
    --warmup 10 --steps 50 --trials 4 --seed "$seed" \
    --output "output/inverse_cache/cuda_qwen_seed${seed}.json"
done
```

Exact four-GPU commands, after confirming GPUs 1–4 are still unoccupied:

```bash
conda activate oplora
for seed in 1234 42; do
  CUDA_VISIBLE_DEVICES=1,2,3,4 OMP_NUM_THREADS=1 \
    /home/abdulla.almansoori/miniconda3/envs/oplora/bin/torchrun \
    --standalone --nproc_per_node=4 \
    scripts/benchmark_lowrank_inverse_cache.py \
    --warmup 10 --steps 50 --trials 4 --seed "$seed" \
    --output "output/inverse_cache/nccl_ws4_qwen_seed${seed}.json" \
    || break
done
```

The numerical stress command is expected to fail the preset projection gate:

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python \
  scripts/benchmark_lowrank_inverse_cache.py \
  --diag-floor 1e-5 --warmup 10 --steps 50 --trials 4 --seed 1234 \
  --output output/inverse_cache/cuda_qwen_small_floor_seed1234.json
```

Regression command:

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 \
  /home/abdulla.almansoori/miniconda3/envs/oplora/bin/python -m pytest -q \
  tests/test_lowrank_inverse_cache_probe.py tests/test_optimizer_equivalence.py
```

## Earlier inverse-cache next action

The cache is a measured, modest speed candidate—not an unconditional production
change. Validate against real Qwen descriptor scales and longer trajectories,
then decide whether to expose an opt-in path with an appropriate safe fallback.
For a larger speed reduction, investigate batched descriptor construction and
metric refresh scheduling: the probe shows about 108–112 ms to rebuild 112
reference descriptors, or roughly 22 ms amortized at frequency five, even before
raw metric-factor ALS. The four-GPU descriptor-only region was about 119–120 ms,
roughly 24 ms amortized at frequency five. That gives a useful next profiling
target, **not a demonstrated batching speedup** or proof that it explains the
remaining gap. Do not revisit unvalidated unchecked Cholesky shortcuts.

The fixed-cadence follow-up above supersedes this earlier prospective batching
recommendation with measured results and numerical limitations.