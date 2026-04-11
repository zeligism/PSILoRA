from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from hf_optimizer_utils import HF_INTERNAL_GRAD_CLIP_DISABLED, build_hf_optimizer_cls_and_kwargs
from oplora_training_args import is_sgd_optimizer, resolve_adapter_config
from oplora.optimizers import (
    AdamWWithLoRAPro,
    PSILoraOptimizer,
    SGDWithPreconditionedLora,
    ScaledPSILoraOptimizer,
)


def _make_training_args(**overrides):
    defaults = dict(
        optim="sgd",
        learning_rate=1e-3,
        momentum=0.9,
        weight_decay=0.0,
        max_grad_norm=1.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        adapter_method="full",
        adapter_optimizer="default",
        psilora_lmbd=1e-2,
        psilora_lookahead_iters=1,
        psilora_damping=1e-1,
        psilora_beta1=0.9,
        psilora_beta2=0.999,
        psilora_kfac_metric=False,
        psilora_metric_power=0.5,
        learning_rate_for_non_lora=5e-5,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_is_sgd_optimizer_helper_handles_plain_and_suffixed_names() -> None:
    assert is_sgd_optimizer("sgd")
    assert is_sgd_optimizer("sgd_custom")
    assert not is_sgd_optimizer("adamw_torch")


@pytest.mark.parametrize(
    ("overrides", "expected_method", "expected_optimizer_mode"),
    [
        ({"adapter_method": "lora"}, "lora", "default"),
        ({"adapter_method": "lora", "adapter_optimizer": "lora_pro"}, "lora", "lora_pro"),
        ({"adapter_method": "lora", "adapter_optimizer": "precond_lora"}, "lora", "precond_lora"),
        ({"adapter_method": "lora", "adapter_optimizer": "scaled_psilora"}, "lora", "psilora"),
    ],
)
def test_resolve_adapter_config_exposes_method_and_optimizer_mode(
    overrides: dict, expected_method: str, expected_optimizer_mode: str
) -> None:
    args = _make_training_args(**overrides)

    adapter_config = resolve_adapter_config(args)

    assert adapter_config.method == expected_method
    assert adapter_config.optimizer_mode == expected_optimizer_mode


def test_default_sgd_path_keeps_standard_kwargs() -> None:
    args = _make_training_args()
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is torch.optim.SGD
    assert "params" not in optimizer_kwargs
    assert "model_context" not in optimizer_kwargs
    assert "model" not in optimizer_kwargs


def test_default_non_sgd_path_uses_transformers_default_optimizer() -> None:
    args = _make_training_args(optim="adamw_torch")
    model = torch.nn.Linear(4, 3)

    optimizer_cls_and_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls_and_kwargs is None


def test_oplora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="psilora", optim="sgd")
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is PSILoraOptimizer
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == HF_INTERNAL_GRAD_CLIP_DISABLED


def test_scaled_oplora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is ScaledPSILoraOptimizer
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == HF_INTERNAL_GRAD_CLIP_DISABLED


def test_legacy_scaled_oplora_alias_still_maps_to_scaled_psilora() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="oplora_scaled",
        optim="sgd",
    )
    model = torch.nn.Linear(4, 3)
    optimizer_cls, _ = build_hf_optimizer_cls_and_kwargs(args, model)
    assert optimizer_cls is ScaledPSILoraOptimizer


def test_lora_pro_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="lora_pro",
        optim="adamw_torch",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is AdamWWithLoRAPro
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == HF_INTERNAL_GRAD_CLIP_DISABLED


def test_precond_lora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="precond_lora",
        optim="sgd",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is SGDWithPreconditionedLora
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == HF_INTERNAL_GRAD_CLIP_DISABLED
