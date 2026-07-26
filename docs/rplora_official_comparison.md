# Riemannian Preconditioned LoRA comparison

This note compares this repository's `precond_lora` optimizer with the official
implementation from
[`pilancilab/Riemannian_Preconditioned_LoRA`](https://github.com/pilancilab/Riemannian_Preconditioned_LoRA)
for the paper *Riemannian Preconditioned LoRA for Fine-Tuning Foundation
Models* (arXiv:2402.02347).

## Update equivalence

For a LoRA update `B @ A`, both implementations precondition each raw factor
gradient using the opposite factor's regularized Gram matrix:

```text
grad_A <- solve(B.T @ B + lambda I, grad_A)
grad_B <- solve(A @ A.T + lambda I, grad_B.T).T
```

The local implementation now matches the official behavior in the details that
affect optimization:

- It uses the configured regularization exactly, without adding hidden jitter.
- If a Gram solve fails, it retains the original gradient (identity fallback).
- AdamW preconditions raw gradients before updating first and second moments.
- The official plain `AdamW` and preconditioned `AdamWr` paths both use
  `correct_bias=False`. This is a shared legacy optimizer choice, not part of
  the Riemannian preconditioner. We retain it to reproduce `AdamWr` without
  introducing a difference between the official AdamW comparison arms.
- Global gradient clipping is applied before Riemannian preconditioning. Hugging
  Face Trainer clipping is disabled for the custom optimizer to avoid clipping
  twice.
- Adam epsilon is forwarded from the training arguments.

Targeted tests compare the local updates numerically with explicit official
scaled-GD and scaled-AdamW equations.

## Why the earlier result differed

The previous experiment named `precond_lora` used SGD with momentum `0.9`,
learning rate `2e-3`, and regularization `1e-2`. This differs from the official
Mistral MNLI scaled-AdamW configuration. Gradient clipping was also effectively
absent in the previous custom-optimizer wiring. The new comparison retains a
momentum-SGD variant because momentum is part of the local SGD protocol, while
labeling AdamW and SGD results separately.

The reported official MNLI recipe is not directly comparable with the local
RoBERTa MNLI experiment:

| Setting | Official MNLI recipe | Local rebuttal protocol |
|---|---|---|
| Model | Mistral-7B, 4-bit NF4 | RoBERTa-base |
| LoRA rank / alpha | 16 / 16 | 8 / 8 by default |
| LoRA dropout | 0.05 | repository default |
| Target modules | `q`, `k`, `v`, `o`, gate projections | query and value |
| Batch size | 8 | 32 by default |
| Epochs | 5 | 3 by default |
| Weight decay | 0.01 | 0.0 |
| Scaled AdamW LR / regularization | `3e-5` / `1e-6` | `2e-4` / `1e-6` by default |

Consequently, matching the preconditioner does not imply that the official
accuracy should transfer across model, quantization, adapter placement, rank,
and training budget. Learning rate and regularization should be tuned under the
local protocol before comparing final accuracy.

## Reproducing the local comparison

Run both RPLoRA optimizer variants under the same RoBERTa protocol as the
rebuttal baselines:

```bash
conda activate oplora
METHODS="rplora_adamw rplora_sgd" SEEDS="0 1 2" \
  bash scripts/run_rebuttal_baselines_mnli.sh
```

Use the official Mistral MNLI scaled-AdamW learning rate as a reference point:

```bash
conda activate oplora
METHODS=rplora_adamw RPLORA_ADAMW_LR=3e-5 RPLORA_ADAMW_REG=1e-6 \
  bash scripts/run_rebuttal_baselines_mnli.sh
```

The default local AdamW comparison uses LoRA's `2e-4` learning rate. This is a
fair anchor, but it is not guaranteed to be optimal because Riemannian
preconditioning changes the direction and scale seen by Adam's moments. Run a
single-seed coarse sweep before launching all seeds:

```bash
conda activate oplora
bash scripts/run_tune_rplora_mnli.sh
```

The default sweep tests AdamW learning rates `3e-5`, `1e-4`, and `2e-4`, and
momentum-SGD learning rates `1e-3`, `2e-3`, and `5e-3`. Override these through
`RPLORA_ADAMW_LRS`, `RPLORA_SGD_LRS`, and `RPLORA_SGD_MOMENTUM`.

To isolate the impact of gradient clipping, run the same selected configuration
once with clipping `1.0` (the default) and once with clipping disabled:

```bash
conda activate oplora
EXPERIMENT=ablate_rplora_clipped METHODS=rplora_adamw SEEDS=0 \
  bash scripts/run_rebuttal_baselines_mnli.sh
EXPERIMENT=ablate_rplora_unclipped METHODS=rplora_adamw SEEDS=0 \
  bash scripts/run_rebuttal_baselines_mnli.sh --max_grad_norm 0.0
```

## Preconditioner fallback metrics

RPLoRA runs add three cumulative fields to normal Trainer logs, TensorBoard,
and the final saved training metrics:

- `rplora_precondition_attempts`: number of factor-system solves attempted.
- `rplora_euclidean_fallbacks`: number of failed solves for which the raw
  Euclidean gradient was retained.
- `rplora_euclidean_fallback_rate`: fallbacks divided by attempts.

Each LoRA module normally contributes two attempts per optimizer step, one for
each factor. Missing factor gradients do not count as attempts. The counters are
process-local and start when the optimizer is constructed; resuming from a
checkpoint starts a new counting interval.

The Qwen resource benchmark uses the latter learning rate and regularization to
identify the method unambiguously as scaled-AdamW RPLoRA. That recipe is a
resource measurement configuration, not a claim that Mistral's task-specific
hyperparameters are optimal for Qwen/WikiText.