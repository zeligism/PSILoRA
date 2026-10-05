# Qwen efficiency crossover experiments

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