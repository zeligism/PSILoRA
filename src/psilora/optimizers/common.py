import logging
import warnings

import torch

from ..utils import (
    gram_quartic_shrinkage_,
    scalar_quartic_shrinkage_,
    sqrtm_newton_schulz,
)


logger = logging.getLogger(__name__)
logger.level = logging.DEBUG

PSILORA_MODULE_KEY = "_psilora_key"


def resolve_rank_budget(
    *,
    base_rank: int,
    rank_multiplier: float,
    min_rank: int = 1,
) -> int:
    if rank_multiplier <= 0:
        raise ValueError(f"rank_multiplier must be > 0, got {rank_multiplier}.")

    resolved = int(round(base_rank * rank_multiplier))
    if resolved < min_rank:
        return min_rank
    return resolved


def _apply_matrix_metric_power(metric: torch.Tensor, power: float) -> torch.Tensor:
    if power == 1.0:
        return metric
    if power == 0.5:
        return sqrtm_newton_schulz(metric)
    metric_sym = 0.5 * (metric + metric.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(metric_sym)
    eigenvalues = eigenvalues.clamp_min(1e-12).pow(power)
    return (eigenvectors * eigenvalues.unsqueeze(0)) @ eigenvectors.T


def copy_update_and_maybe_shrink_(
    weight_in,
    weight_out,
    weight_in_t,
    weight_out_t,
    metric_in=None,
    metric_out=None,
    shrinkage_type="none",
    shrinkage_kwargs=None,
):
    # TODO: this function's design is ugly, need to pretty it up
    if shrinkage_kwargs is None:
        shrinkage_kwargs = {}
    metrics = None
    if metric_in is not None and metric_out is not None:
        metrics = (metric_in, metric_out)
    if shrinkage_type == "none":
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)
        return 1
    elif shrinkage_type == "scalar":
        return scalar_quartic_shrinkage_(
            (weight_in, weight_out),
            (weight_in_t, weight_out_t),
            metrics=metrics,
            **shrinkage_kwargs,
        )
    elif shrinkage_type == "gram":
        return gram_quartic_shrinkage_(
            (weight_in, weight_out),
            (weight_in_t, weight_out_t),
            metrics=metrics,
            **shrinkage_kwargs,
        )
    else:
        raise ValueError(f"Unknown update type: {shrinkage_type}")


def resolve_prox_reg(
    *,
    prox_reg: float | None,
    lmbd: float | None,
    default: float,
    owner: str,
) -> float:
    if prox_reg is None and lmbd is None:
        return float(default)
    if prox_reg is None:
        warnings.warn(
            f"`{owner}` received deprecated `lmbd`; use `prox_reg` instead.",
            category=DeprecationWarning,
            stacklevel=3,
        )
        return float(lmbd)
    if lmbd is not None:
        warnings.warn(
            f"`{owner}` received both `prox_reg` and deprecated `lmbd`; using `prox_reg`.",
            category=DeprecationWarning,
            stacklevel=3,
        )
    return float(prox_reg)
