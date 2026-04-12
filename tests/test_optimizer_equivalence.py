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


def test_scaled_psilora_diagonal_metric_state_stays_raw_and_returns_transformed_workspace() -> None:
    torch.manual_seed(101)
    beta2 = 0.3
    damping = 0.2
    metric_power = 0.5
    init_metric_scale = 1.7

    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        lmbd=1e-2,
        betas=(0.0, beta2),
        damping=damping,
        metric_type="diagonal",
        init_metric_scale=init_metric_scale,
        kfac_metric=True,
        metric_power=metric_power,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone().to(torch.float32)

    raw_metric_in_before = optimizer.state[model.lora_A]["metric"].detach().clone()
    raw_metric_out_before = optimizer.state[model.lora_B]["metric"].detach().clone()

    transformed_metric_in, transformed_metric_out = optimizer.compute_metrics_and_update(
        model.lora_A, model.lora_B, cached_input, cached_grad_output
    )

    batch_size = cached_input.shape[0]
    expected_raw_metric_in = raw_metric_in_before.mul(beta2).add(
        cached_input.square().sum(dim=0), alpha=(1.0 - beta2) / batch_size
    )
    expected_raw_metric_out = raw_metric_out_before.mul(beta2).add(
        cached_grad_output.square().sum(dim=0), alpha=(1.0 - beta2) * batch_size
    )
    expected_transformed_metric_in = expected_raw_metric_in.add(damping).pow(metric_power)
    expected_transformed_metric_out = expected_raw_metric_out.add(damping).pow(metric_power)

    raw_metric_in = optimizer.state[model.lora_A]["metric"]
    raw_metric_out = optimizer.state[model.lora_B]["metric"]
    assert raw_metric_in.dtype == torch.float32
    assert raw_metric_out.dtype == torch.float32
    assert torch.allclose(raw_metric_in, expected_raw_metric_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(raw_metric_out, expected_raw_metric_out, atol=1e-6, rtol=0.0)
    assert torch.allclose(transformed_metric_in, expected_transformed_metric_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(transformed_metric_out, expected_transformed_metric_out, atol=1e-6, rtol=0.0)

    metric_in_workspace = optimizer.state[model.lora_A]["metric_work"]
    metric_out_workspace = optimizer.state[model.lora_B]["metric_work"]
    assert transformed_metric_in.data_ptr() == metric_in_workspace.data_ptr()
    assert transformed_metric_out.data_ptr() == metric_out_workspace.data_ptr()


def test_scaled_psilora_diagonal_metric_workspace_is_reused_across_updates() -> None:
    torch.manual_seed(2026)

    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        lmbd=1e-2,
        betas=(0.0, 0.5),
        damping=0.1,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone().to(torch.float32)

    transformed_metric_in_1, transformed_metric_out_1 = optimizer.compute_metrics_and_update(
        model.lora_A, model.lora_B, cached_input, cached_grad_output
    )
    in_ptr_1 = transformed_metric_in_1.data_ptr()
    out_ptr_1 = transformed_metric_out_1.data_ptr()

    transformed_metric_in_2, transformed_metric_out_2 = optimizer.compute_metrics_and_update(
        model.lora_A, model.lora_B, cached_input * 0.75, cached_grad_output * 1.25
    )
    in_ptr_2 = transformed_metric_in_2.data_ptr()
    out_ptr_2 = transformed_metric_out_2.data_ptr()

    assert in_ptr_1 == in_ptr_2
    assert out_ptr_1 == out_ptr_2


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


def test_psilora_momentum_rank_multiplier_controls_momentum_buffer_rank() -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=0,
        lmbd=1e-2,
        momentum=0.0,
        momentum_rank_multiplier=4.0,
    )

    expected_rank = max(1, round(model.lora_A.shape[0] * 4.0))
    momentum_in = optimizer.state[model.lora_A]["momentum_factor"]
    momentum_out = optimizer.state[model.lora_B]["momentum_factor"]
    assert momentum_in.shape[0] == expected_rank
    assert momentum_out.shape[1] == expected_rank


def test_scaled_psilora_momentum_rank_multiplier_controls_momentum_buffer_rank() -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=3, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        lmbd=1e-2,
        betas=(0.9, 0.99),
        damping=0.1,
        metric_type="diagonal",
        momentum_rank_multiplier=2.0,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    expected_rank = max(1, round(model.lora_A.shape[0] * 2.0))
    momentum_in = optimizer.state[model.lora_A]["momentum_factor"]
    momentum_out = optimizer.state[model.lora_B]["momentum_factor"]
    assert momentum_in.shape[0] == expected_rank
    assert momentum_out.shape[1] == expected_rank


def test_scaled_psilora_metric_rank_multiplier_controls_lowrank_metric_rank() -> None:
    model = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        lmbd=1e-2,
        betas=(0.9, 0.99),
        damping=0.1,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=1.0,
        momentum_rank_multiplier=1.0,
        metric_rank_multiplier=2.0,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    expected_metric_rank = max(1, round(model.lora_A.shape[0] * 2.0))
    metric_in = optimizer.state[model.lora_A]["metric_A"]
    metric_out = optimizer.state[model.lora_B]["metric_A"]
    assert metric_in.shape[0] == expected_metric_rank
    assert metric_out.shape[0] == expected_metric_rank
