import logging

import torch

from ..utils import (
    gram_quartic_shrinkage_,
    scalar_quartic_shrinkage_,
    sqrtm_newton_schulz,
)


logger = logging.getLogger(__name__)
logger.level = logging.DEBUG

COMBINED_SUBSPACE_ITERATION = True
RANK_MULTIPLIER = 1.0
USE_MOMENTUM_RESIDUAL = False
INV_FREE = True
LR_LMBD = True
SCALED_OPLORA_LOG_FREQ = 250
SCALED_OPLORA_MOMENTUM_MODE = "normal"  # "normal", "fista", "naive"
PSILORA_MODULE_KEY = "_oplora_key"
OPLORA_MODULE_KEY = PSILORA_MODULE_KEY
LORA_PRO_EPS = 1e-8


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
    shrinkage_kwargs={},
):
    # TODO: this function's design is ugly, need to pretty it up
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
