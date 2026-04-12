from __future__ import annotations

import torch

from src.models import LoRALinear
from src.psilora.optimizers import (
    PSILORA_MODULE_KEY,
    PSILoraOptimizer,
    PSILoraOptimizerProj,
    ScaledPSILoraOptimizer,
)
from src.psilora.utils import low_rank_sum


def _clone_lora_linear(model: LoRALinear) -> LoRALinear:
    clone = LoRALinear(
        in_features=model.in_features,
        out_features=model.out_features,
        rank=model.rank,
        bias=False,
    )
    clone.load_state_dict(model.state_dict())
    return clone


def _legacy_clip_coef(input: torch.Tensor, grad_output: torch.Tensor, max_grad_norm: float) -> float:
    norm_sq = torch.sum((input @ input.T) * (grad_output @ grad_output.T)).item()
    return min(max_grad_norm / (norm_sq ** 0.5 + 1e-6), 1.0)


def test_psilora_step_matches_explicit_low_rank_sum_update() -> None:
    torch.manual_seed(13)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.07,
        lookahead_iters=2,
        lmbd=0.03,
        momentum=0.0,
        dampening=0.0,
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()
    weight_in_before = model.lora_A.detach().clone()
    weight_out_before = model.lora_B.detach().clone()

    lr = optimizer.param_groups[0]["lr"]
    dampening = optimizer.param_groups[0]["dampening"]
    expected_in, expected_out = low_rank_sum(
        factors=(
            (weight_in_before, weight_out_before),
            (cached_input.to(weight_in_before.dtype), cached_grad_output.T.to(weight_in_before.dtype)),
        ),
        coefficients=(1.0, -lr * (1.0 - dampening)),
        num_iters=optimizer.defaults["lookahead_iters"],
        lmbd=lr * optimizer.defaults["lmbd"],
        inv_free=True,
    )

    optimizer.step()

    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-6, rtol=0.0)
    assert optimizer.fallback_step_count == 0


def test_psilora_step_matches_expected_update_with_gradient_clipping() -> None:
    torch.manual_seed(131)
    max_grad_norm = 0.05
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.07,
        lookahead_iters=2,
        lmbd=0.03,
        momentum=0.0,
        dampening=0.0,
        max_grad_norm=max_grad_norm,
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()
    weight_in_before = model.lora_A.detach().clone()
    weight_out_before = model.lora_B.detach().clone()

    lr = optimizer.param_groups[0]["lr"]
    dampening = optimizer.param_groups[0]["dampening"]
    clip_coef = _legacy_clip_coef(cached_input, cached_grad_output, max_grad_norm=max_grad_norm)
    assert clip_coef < 1.0

    expected_in, expected_out = low_rank_sum(
        factors=(
            (weight_in_before, weight_out_before),
            (cached_input.to(weight_in_before.dtype), cached_grad_output.T.to(weight_in_before.dtype)),
        ),
        coefficients=(1.0, -lr * (1.0 - dampening) * clip_coef),
        num_iters=optimizer.defaults["lookahead_iters"],
        lmbd=lr * optimizer.defaults["lmbd"],
        inv_free=True,
    )

    optimizer.step()

    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-6, rtol=0.0)


def test_low_rank_sum_does_not_mutate_input_factors() -> None:
    torch.manual_seed(2026)
    weight_in = torch.randn(3, 6)
    weight_out = torch.randn(5, 3)
    grad_factor_in = torch.randn(4, 6)
    grad_factor_out = torch.randn(5, 4)

    before = (
        weight_in.clone(),
        weight_out.clone(),
        grad_factor_in.clone(),
        grad_factor_out.clone(),
    )

    low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=(1.0, -0.1),
        num_iters=2,
        lmbd=1e-2,
        inv_free=True,
    )

    assert torch.allclose(weight_in, before[0], atol=0.0, rtol=0.0)
    assert torch.allclose(weight_out, before[1], atol=0.0, rtol=0.0)
    assert torch.allclose(grad_factor_in, before[2], atol=0.0, rtol=0.0)
    assert torch.allclose(grad_factor_out, before[3], atol=0.0, rtol=0.0)


def test_scaled_psilora_metric_update_uses_clipped_factors() -> None:
    torch.manual_seed(314)
    max_grad_norm = 0.05
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        lmbd=1e-2,
        betas=(0.0, 0.0),
        damping=0.0,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=1.0,
        loss_reduction="mean",
        max_grad_norm=max_grad_norm,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()
    clip_coef = _legacy_clip_coef(cached_input, cached_grad_output, max_grad_norm=max_grad_norm)
    assert clip_coef < 1.0

    batch_size = cached_input.shape[0]
    expected_metric_in = cached_input.square().sum(dim=0).mul(clip_coef ** 2 / batch_size)
    expected_metric_out = cached_grad_output.square().sum(dim=0).mul(batch_size)

    optimizer.step()

    metric_in = optimizer.state[model.lora_A]["metric"]
    metric_out = optimizer.state[model.lora_B]["metric"]
    assert torch.allclose(metric_in, expected_metric_in.to(metric_in.dtype), atol=1e-6, rtol=0.0)
    assert torch.allclose(metric_out, expected_metric_out.to(metric_out.dtype), atol=1e-6, rtol=0.0)


def test_psilora_and_psilora_proj_match_when_momentum_is_disabled() -> None:
    torch.manual_seed(29)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_psilora = _clone_lora_linear(baseline)
    model_proj = _clone_lora_linear(baseline)

    optimizer_psilora = PSILoraOptimizer(
        model_psilora.parameters(),
        model_context=model_psilora,
        lr=0.05,
        lookahead_iters=3,
        lmbd=0.02,
        momentum=0.0,
        dampening=0.0,
    )
    optimizer_proj = PSILoraOptimizerProj(
        model_proj.parameters(),
        model_context=model_proj,
        lr=0.05,
        lookahead_iters=3,
        lmbd=0.02,
        momentum=0.0,
        dampening=0.0,
    )

    generator = torch.Generator().manual_seed(97)
    for _ in range(4):
        inputs = torch.randn(8, 6, generator=generator)
        targets = torch.randn(8, 5, generator=generator)

        optimizer_psilora.zero_grad(set_to_none=True)
        optimizer_proj.zero_grad(set_to_none=True)

        loss_psilora = torch.nn.functional.mse_loss(model_psilora(inputs), targets, reduction="mean")
        loss_proj = torch.nn.functional.mse_loss(model_proj(inputs), targets, reduction="mean")
        loss_psilora.backward()
        loss_proj.backward()

        optimizer_psilora.step()
        optimizer_proj.step()

    assert torch.allclose(model_psilora.lora_A, model_proj.lora_A, atol=1e-6, rtol=0.0)
    assert torch.allclose(model_psilora.lora_B, model_proj.lora_B, atol=1e-6, rtol=0.0)
    assert optimizer_psilora.fallback_step_count == 0
    assert optimizer_proj.fallback_step_count == 0
