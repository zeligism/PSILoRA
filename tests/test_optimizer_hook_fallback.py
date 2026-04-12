from __future__ import annotations

import pytest
import torch

from src.models import LoRALinear
from src.psilora.optimizers import AdamWWithLoRAPro, PSILORA_MODULE_KEY, PSILoraOptimizer


def _build_optimizer() -> tuple[LoRALinear, PSILoraOptimizer, str]:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        lmbd=0.0,
        momentum=0.0,
    )
    module_key = getattr(model, PSILORA_MODULE_KEY)
    return model, optimizer, module_key


def test_lora_hook_cache_populated_then_cleared_on_step() -> None:
    model, optimizer, module_key = _build_optimizer()

    inputs = torch.randn(5, 4)
    loss = model(inputs).pow(2).mean()
    loss.backward()

    assert module_key in optimizer.inputs
    assert module_key in optimizer.grad_outputs
    assert optimizer.inputs[module_key].shape == (5, 4)
    assert optimizer.grad_outputs[module_key].shape == (5, 3)
    assert optimizer.is_stale_grad_outputs[module_key] is False

    optimizer.step()

    assert module_key not in optimizer.inputs
    assert module_key not in optimizer.grad_outputs
    assert optimizer.is_stale_grad_outputs[module_key] is True
    assert optimizer.fallback_step_count == 0


def test_fallback_step_counter_increments_when_cache_is_missing() -> None:
    model, optimizer, module_key = _build_optimizer()

    # First perform one regular step so the hook caches are consumed.
    loss = model(torch.randn(4, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert module_key not in optimizer.inputs
    assert module_key not in optimizer.grad_outputs

    # Trigger fallback by providing LoRA grads without corresponding hook caches.
    model.lora_A.grad = torch.ones_like(model.lora_A)
    model.lora_B.grad = torch.ones_like(model.lora_B)
    before = optimizer.fallback_step_count
    optimizer.step()

    assert optimizer.fallback_step_count == before + 1


def test_clip_grads_does_not_mutate_cached_lora_factors() -> None:
    model, optimizer, module_key = _build_optimizer()

    loss = model(torch.randn(6, 4)).pow(2).mean()
    loss.backward()

    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()

    clip_coef = optimizer.clip_grads_(max_grad_norm=0.05)

    assert 0.0 < clip_coef <= 1.0
    assert torch.allclose(optimizer.inputs[module_key], cached_input, atol=0.0, rtol=0.0)
    assert torch.allclose(optimizer.grad_outputs[module_key], cached_grad_output, atol=0.0, rtol=0.0)


def test_clip_grads_supports_mixed_cached_factor_dtypes() -> None:
    model, optimizer, module_key = _build_optimizer()

    optimizer.inputs[module_key] = torch.randn(5, 4, dtype=torch.float32)
    optimizer.grad_outputs[module_key] = torch.randn(5, 3, dtype=torch.bfloat16)

    clip_coef = optimizer.clip_grads_(max_grad_norm=0.05)
    assert 0.0 < clip_coef <= 1.0


def test_lora_pro_adamw_fallback_step_counter_increments_on_missing_grads() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = AdamWWithLoRAPro(model.parameters(), model_context=model, lr=0.01, weight_decay=0.0)

    assert optimizer.fallback_step_count == 0
    optimizer.step()
    assert optimizer.fallback_step_count == 1


def test_params_first_constructor_with_model_context_is_supported() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        lmbd=0.0,
        momentum=0.0,
    )

    loss = model(torch.randn(4, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert isinstance(optimizer, PSILoraOptimizer)


def test_from_model_constructor_is_supported() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraOptimizer.from_model(
        model,
        lr=0.1,
        lookahead_iters=0,
        lmbd=0.0,
        momentum=0.0,
    )

    assert isinstance(optimizer, PSILoraOptimizer)


def test_missing_model_context_raises_clear_error() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with pytest.raises(TypeError):
        PSILoraOptimizer(
            model.parameters(),
            lr=0.1,
            lookahead_iters=0,
            lmbd=0.0,
            momentum=0.0,
        )
