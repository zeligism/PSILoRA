from __future__ import annotations

import torch

from src.models import LoRALinear
from src.oplora.optimizers import OPLORA_MODULE_KEY, OPLoraOptimizer, OPLoraOptimizerProj
from src.oplora.utils import low_rank_sum


def _clone_lora_linear(model: LoRALinear) -> LoRALinear:
    clone = LoRALinear(
        in_features=model.in_features,
        out_features=model.out_features,
        rank=model.rank,
        bias=False,
    )
    clone.load_state_dict(model.state_dict())
    return clone


def test_oplora_step_matches_explicit_low_rank_sum_update() -> None:
    torch.manual_seed(13)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = OPLoraOptimizer(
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

    module_key = getattr(model, OPLORA_MODULE_KEY)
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


def test_oplora_and_oplora_proj_match_when_momentum_is_disabled() -> None:
    torch.manual_seed(29)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_oplora = _clone_lora_linear(baseline)
    model_proj = _clone_lora_linear(baseline)

    optimizer_oplora = OPLoraOptimizer(
        model_oplora.parameters(),
        model_context=model_oplora,
        lr=0.05,
        lookahead_iters=3,
        lmbd=0.02,
        momentum=0.0,
        dampening=0.0,
    )
    optimizer_proj = OPLoraOptimizerProj(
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

        optimizer_oplora.zero_grad(set_to_none=True)
        optimizer_proj.zero_grad(set_to_none=True)

        loss_oplora = torch.nn.functional.mse_loss(model_oplora(inputs), targets, reduction="mean")
        loss_proj = torch.nn.functional.mse_loss(model_proj(inputs), targets, reduction="mean")
        loss_oplora.backward()
        loss_proj.backward()

        optimizer_oplora.step()
        optimizer_proj.step()

    assert torch.allclose(model_oplora.lora_A, model_proj.lora_A, atol=1e-6, rtol=0.0)
    assert torch.allclose(model_oplora.lora_B, model_proj.lora_B, atol=1e-6, rtol=0.0)
    assert optimizer_oplora.fallback_step_count == 0
    assert optimizer_proj.fallback_step_count == 0
