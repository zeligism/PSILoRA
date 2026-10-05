# Scaled PSI-LoRA Low-Rank Metric

This document explains the current `metric_type=lowrank` implementation for
sync `ScaledPSILoraOptimizer`. The implementation is designed to sit between
the stable diagonal metric and the expensive dense metric:

- keep the data-dependent diagonal scale that makes the diagonal path stable;
- add a low-rank PSD correction for coupled curvature directions;
- avoid materializing dense metric matrices in the hot update path;
- support fractional `metric_power` values used by scaled PSI-LoRA.

Async scaled PSI-LoRA remains diagonal-only.

## High-Level Model

For each LoRA factor side, scaled PSI-LoRA maintains a K-FAC-style raw metric.
For the input side, the dense target statistic is approximately:

```text
M_in,t = beta2 * M_in,t-1 + alpha_in * X_t.T @ X_t
```

For the output-gradient side:

```text
M_out,t = beta2 * M_out,t-1 + alpha_out * G_t.T @ G_t
```

The exact dense path stores `M_t` as a dense matrix. The diagonal path stores
only `diag(M_t)`. The low-rank path stores:

```text
diag_ema_t ~= diag(M_t)
C_t.T @ C_t ~= low-rank PSD correction to M_t
```

The effective raw low-rank metric used by the preconditioner is:

```text
M_eff,t = D_t + C_t.T @ C_t
D_t     = damping * I + lowrank_diag_scale * diag(diag_ema_t)
```

The default `lowrank_diag_scale` is `1.0`, so dropped low-rank
directions fall back to the same data-dependent scale as the diagonal metric
plus damping. Setting it to `0.0` is a damping-only ablation.

## Mathematical Formulation

Consider one K-FAC side of one LoRA module. Let:

```text
F_t in R^{b x d}
```

be the cached factor on step `t`: the input activations for the input-side
metric, or the output gradients for the output-side metric. The dense raw
metric target is:

```math
M_t = \beta_2 M_{t-1} + a_t F_t^\top F_t
```

where `a_t` includes the `(1 - beta2)` EMA weight and the side-specific K-FAC
normalization. In the current code:

```math
a_{\text{in}} = \frac{1 - \beta_2}{b}
```

and:

```math
a_{\text{out}} =
\begin{cases}
(1 - \beta_2)b, & \text{for mean loss reduction}, \\
\frac{1 - \beta_2}{b}, & \text{for sum loss reduction}.
\end{cases}
```

If gradient clipping is active, the cached input factor has already been scaled
by the clipping coefficient before these metric statistics are updated.

The exact diagonal statistic is:

```math
m_t = \operatorname{diag}(M_t)
    = \beta_2 m_{t-1} + a_t \operatorname{diag}(F_t^\top F_t)
```

or componentwise:

```math
m_{t,j} = \beta_2 m_{t-1,j} + a_t \sum_{i=1}^{b} F_{t,i,j}^2.
```

The low-rank correction stores a row factor:

```math
C_t \in R^{k \times d}
```

with fixed rank budget `k`. Define the scaled current factor:

```math
R_t = \sqrt{a_t} F_t.
```

Then:

```math
R_t^\top R_t = a_t F_t^\top F_t.
```

The ideal low-rank correction target is:

```math
H_t = \beta_2 C_{t-1}^\top C_{t-1} + R_t^\top R_t.
```

LoRSum approximately factorizes this target with two factors:

```math
B_t A_t \approx H_t,
```

where:

```math
A_t \in R^{k \times d}, \qquad B_t \in R^{d \times k}.
```

To keep the correction PSD-like, the implementation does not use the general
product `B_t A_t` directly. It re-ties the factors:

```math
C_t = \frac{1}{2}\left(A_t + B_t^\top\right),
```

and uses:

```math
\widehat{H}_t = C_t^\top C_t.
```

The effective raw low-rank metric is:

```math
\widetilde{M}_t = D_t + C_t^\top C_t,
```

where:

```math
D_t = \lambda I + s \operatorname{diag}(m_t).
```

Here:

```text
lambda = damping
s      = lowrank_diag_scale
```

With the default `s = 1`, uncaptured directions use the diagonal EMA scale.
With `s = 0`, uncaptured directions use damping only.

For `metric_power = p`, the optional whitened descriptor uses the
diagonal-whitened correction:

```math
Z_t = C_t D_t^{-1/2}
```

and applies:

```math
P_t = D_t^{p/2} \left(I + Z_t^\top Z_t\right)^p D_t^{p/2}.
```

For `p = 1`, this is exactly:

```math
P_t = D_t + C_t^\top C_t = \widetilde{M}_t.
```

For fractional `p`, this is a diagonal-whitened low-rank approximation available
through `DiagLowRankMetricPower`.

If:

```math
Z_t^\top Z_t = V^\top \operatorname{diag}(\mu) V,
```

then right multiplication of a row block `X` by the transformed metric is:

```math
X P_t
= \left[
    \left(X D_t^{p/2}\right)
    \left(I + V^\top \operatorname{diag}\left((1 + \mu)^p - 1\right) V\right)
  \right] D_t^{p/2}.
```

The inverse product used by `scaled_low_rank_sum()` is:

```math
X P_t^{-1}
= \left[
    \left(X D_t^{-p/2}\right)
    \left(I + V^\top \operatorname{diag}\left((1 + \mu)^{-p} - 1\right) V\right)
  \right] D_t^{-p/2}.
```

This is how dense metric materialization is avoided.

The default non-whitened mode uses an additive approximation. If:

```math
C_t^\top C_t = V^\top \operatorname{diag}(\sigma) V,
```

then:

```math
P_{t,\text{add}} = D_t^p + V^\top \operatorname{diag}(\sigma^p) V.
```

This is exact for `p = 1` and for the diagonal-only case `C = 0`, but it is
also an approximation for general fractional powers. Its inverse is applied
with Woodbury:

```math
P_{t,\text{add}}^{-1}
= D_t^{-p}
  - D_t^{-p} V^\top
    \left(\operatorname{diag}(\sigma^{-p}) + V D_t^{-p} V^\top\right)^{-1}
    V D_t^{-p}.
```

## Important Interpretation

`C_t.T @ C_t` should be interpreted as a low-rank PSD approximation to the EMA
K-FAC metric, not as an EMA of matrix square roots.

The current batch factor is scaled as:

```text
R_t = sqrt(alpha) * X_t
```

so:

```text
R_t.T @ R_t = alpha * X_t.T @ X_t
```

The low-rank update then tries to approximate:

```text
beta2 * C_t-1.T @ C_t-1 + R_t.T @ R_t
```

with a fixed-rank factor. In other words, the EMA is over the raw K-FAC
statistic, and `C_t` is a square-root factor of the low-rank approximation to
that statistic.

## State Variables

For a low-rank metric side, optimizer state contains:

```text
metric_diag : fp32 vector, exact diagonal EMA statistic
metric_A    : fp32 row factor C with shape (metric_rank, dimension)
metric_B    : fp32 compatibility mirror, always metric_A.T
```

`metric_A` is authoritative. `metric_B` is maintained for compatibility with
the existing low-rank factor APIs and tests.

`metric_rank` is derived from the LoRA rank and `metric_rank_multiplier`.

## Diagonal EMA

The diagonal EMA is updated every optimizer step, even when low-rank correction
refresh is skipped by `precondition_frequency`:

```text
diag_ema_t = beta2 * diag_ema_t-1 + alpha * row_sum(F_t ** 2)
```

where `F_t` is the current cached input factor or grad-output factor. In
distributed runs, the diagonal vector is averaged across ranks with an
in-place mean reduce.

The diagonal EMA is not required for PSD-ness. PSD-ness already follows from
`C.T @ C` plus positive damping. The diagonal EMA is included because a
low-rank factor has a large nullspace. Without the diagonal floor, directions
not captured by `C` fall back to `damping` only, which can be far too small for
GLUE settings such as `damping=1e-5` and `metric_power=0.5`.

## LoRSum Low-Rank Correction

The low-rank correction is refreshed only on amortized preconditioning steps:

```text
perform_amortized = step matches precondition_frequency schedule
```

When a refresh happens, the current batch factor is scaled:

```text
current = sqrt(alpha) * F_t
```

The LoRSum call receives two products:

```text
metric_B @ metric_A     ~= C_t-1.T @ C_t-1
current.T @ current     = current K-FAC contribution
```

with coefficients:

```text
[beta2, 1.0]
```

So the target product is:

```text
beta2 * metric_B @ metric_A + current.T @ current
```

LoRSum returns two factors `next_A`, `next_B` that approximate this product.
To keep the correction PSD-like, the implementation re-ties the factors:

```text
C_t = 0.5 * (next_A + next_B.T)
metric_A = C_t
metric_B = C_t.T
```

The effective correction is then always:

```text
C_t.T @ C_t
```

This symmetrization is deliberate. A general LoRSum factorization can represent
an indefinite product. The low-rank metric path instead needs a stable PSD-like
metric correction.

## Zero-Initialization Seed

The low-rank correction starts at zero because the diagonal EMA already carries
the initial baseline. However, LoRSum is an alternating least-squares style
update, and an exactly zero factor is a fixed point. If both previous factors
are zero, a naive LoRSum update can leave the correction exactly zero forever.

To avoid that, the first non-empty low-rank refresh seeds `metric_A` directly
from the current scaled K-FAC factor:

```text
metric_A <- current
```

when the current factor has no more rows than the rank budget. If it has more
rows than the budget, the seed uses a small row-Gram eigendecomposition to keep
the top rows of a square-root factor. This seed is only used to leave the zero
fixed point; subsequent refreshes use LoRSum from the nonzero factor.

In distributed runs, initialization still gathers the rank-ordered scaled
current factors. Subsequent refreshes SUM-reduce the two local rank-sized data
contractions per alternating sweep instead of gathering token-level factors.
The existing world-size scaling, EMA/proximal terms, checked solves and
PSD re-tying are unchanged. See
[distributed metric refresh](distributed_lowrank_metric_refresh.md) for the
equations, collective ordering, numerical tests and bounded timing results.

## Effective Metric Power

Scaled PSI-LoRA does not use the raw metric directly. It uses:

```text
M_eff ** metric_power
```

and inverse products with that transformed metric inside
`scaled_low_rank_sum()`.

For low-rank metrics, this is represented by `DiagLowRankMetricPower`. The
optional `lowrank_power_mode=whitened` mode uses:

```text
M_eff = D + C.T @ C
Z     = C @ D^(-1/2)
```

The descriptor applies:

```text
D^(p/2) @ (I + Z.T @ Z)^p @ D^(p/2)
```

where `p = metric_power`.

This representation is:

- exact for `p = 1.0`;
- exact for the diagonal-only case `C = 0`;
- efficient because the expensive spectral operation is on the small row Gram
  of `Z`, not on a dense `dimension x dimension` matrix;
- an approximation to the dense matrix fractional power for general
  fractional `p` when `D` and `C.T @ C` do not commute.

The descriptor also exposes inverse-metric products, so the update path does
not need to materialize dense matrices.

The default `lowrank_power_mode=additive` mode skips whitening and uses:

```text
D^p + (C.T @ C)^p
```

with Woodbury inverse products. This tests whether the coupling between the
diagonal floor and the low-rank correction in the whitened descriptor is too
strong for a given run. The small Woodbury middle matrix is Cholesky-factored
when the descriptor is built and reused for inverse products during the update.
The cached factor uses the same `1e-6` ridge as the shared `_solve()` helper to
avoid turning the cache into a separate numerical ablation.

## Distributed Behavior

For distributed training, each rank computes its local current factor. Before
the LoRSum correction update, the implementation scales local rows by:

```text
1 / sqrt(world_size)
```

and gathers padded current rows from all ranks. The gathered factor therefore
represents the average contribution:

```text
(1 / world_size) * sum_rank current_rank.T @ current_rank
```

Equivalently, if rank `r` has scaled local factor `R_t^{(r)}` and there are
`W` ranks, the gathered factor is:

```math
\bar{R}_t =
\frac{1}{\sqrt{W}}
\begin{bmatrix}
R_t^{(1)} \\
R_t^{(2)} \\
\vdots \\
R_t^{(W)}
\end{bmatrix}.
```

Therefore:

```math
\bar{R}_t^\top \bar{R}_t
= \frac{1}{W} \sum_{r=1}^{W} \left(R_t^{(r)}\right)^\top R_t^{(r)}.
```

The diagonal EMA uses an explicit distributed mean reduce. After this point,
every rank runs the same low-rank update and should keep identical metric
state.

## Public Knobs

`metric_type=lowrank`

Enables the low-rank metric for sync `ScaledPSILoraOptimizer`. It requires
`kfac_metric=True`.

`metric_rank_multiplier`

Controls the row budget of `metric_A`. Higher values allow the correction to
capture more coupled directions but increase LoRSum and descriptor cost.

`metric_power`

Controls the power applied to the metric before preconditioning. Common values
are `1.0`, `0.5`, and `0.25`.

`damping`

Adds a positive scalar floor to every direction. For low-rank metrics with
`metric_power > 0`, damping must be positive.

`lowrank_diag_scale` / `--psilora_lowrank_diag_scale`

Controls how much of the exact diagonal EMA is included in the effective raw
metric:

```text
D = damping * I + lowrank_diag_scale * diag(diag_ema)
```

Recommended default is `1.0`. Setting `0.0` is a useful ablation, but it makes
uncaptured directions damping-only and can be unstable with small damping.

`lowrank_power_mode` / `--psilora_lowrank_power_mode`

Controls how fractional powers of the diagonal-plus-low-rank metric are
approximated:

```text
whitened: D^(p/2) (I + Z.T @ Z)^p D^(p/2), Z = C D^(-1/2)
additive: D^p + (C.T @ C)^p
```

The default is `additive`. `whitened` remains available as an ablation; it is
often slightly faster, but it couples the diagonal floor and low-rank correction
through `D^(-1/2)`.

`precondition_frequency`

Controls how often the expensive low-rank correction and transformed metric are
refreshed. The diagonal EMA still updates every step.

## Relation To Dense And Diagonal Metrics

Dense metric:

```text
M_dense = EMA(full K-FAC statistic)
metric = (M_dense + damping * I) ** metric_power
```

Diagonal metric:

```text
M_diag = EMA(diag K-FAC statistic)
metric = (M_diag + damping) ** metric_power
```

Low-rank metric:

```text
M_lowrank = damping * I
          + lowrank_diag_scale * diag(M_diag)
          + C.T @ C

metric ~= M_lowrank ** metric_power
```

With `lowrank_diag_scale=1.0`, the low-rank path is best viewed as:

```text
diagonal metric baseline + low-rank PSD correction
```

It is not intended to exactly match the dense metric unless the rank budget,
the LoRSum solve, and the fractional-power approximation are all sufficiently
accurate.

## Caveats

- The low-rank correction is approximate. Symmetrizing `next_A` and `next_B`
  preserves PSD-like behavior but changes the exact LoRSum product.
- Fractional powers are approximate for general diagonal-plus-low-rank
  matrices. Both `whitened` and `additive` modes are approximations when
  `0 < metric_power < 1`.
- Reducing `lowrank_diag_scale` weakens the most reliable part of the
  preconditioner. If accuracy collapses when using `0.5` or `0.0`, that is
  evidence that uncaptured directions need the diagonal floor under the current
  training settings.
- The low-rank path is implemented for sync scaled PSI-LoRA only. Async scaled
  PSI-LoRA validates that the metric type remains diagonal.

## Considered Approaches

### Approach A: Low-Rank EMA, Dense Preconditioner

Keep low-rank EMA factors but materialize `metric_B @ metric_A + damping * I`
before calling `scaled_low_rank_sum()`.

Rejected: this keeps dense memory/runtime behavior during preconditioning and
does not fit the goal of avoiding dense matrices in the hot update path.

### Approach B: Full Metric Then Truncate

Update the exact dense K-FAC metric, then project it back to low rank through
an eigendecomposition or SVD.

Rejected: this defeats the point of low-rank metrics by building dense matrices
at every refresh.

### Approach C: Spectral PSD Low-Rank Plus Damping

Represent the raw metric as `C.T @ C`, update it by stacking the previous EMA
factor and current K-FAC factor, then truncate with an SVD-like spectral
compression. Use `(C.T @ C + damping * I) ** metric_power`.

Removed after GLUE probes: it was slow and dropped directions fell back only to
damping, which was too weak for the observed settings.

### Approach D: General LoRSum Product

Use LoRSum directly and keep `metric_B @ metric_A` as the metric correction
without forcing `metric_B = metric_A.T`.

Rejected for the default path: it is fast but can produce an indefinite metric
correction, which is a poor fit for stable preconditioning.

### Approach E: LoRSum PSD Factor Plus Diagonal Floor

Maintain the exact diagonal EMA and a low-rank PSD-like correction. Use LoRSum
to refresh the correction, re-tie the factors with `C = 0.5 * (A + B.T)`, and
build the effective metric as:

```text
damping * I + lowrank_diag_scale * diag_ema + C.T @ C
```

Chosen: it preserves the stable diagonal fallback, adds coupled low-rank
curvature, avoids dense materialization in the update path, and remains cheap
enough for GLUE-scale experiments.
