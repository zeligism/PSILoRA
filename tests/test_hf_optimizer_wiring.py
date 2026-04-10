from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from hf_optimizer_utils import HF_INTERNAL_GRAD_CLIP_DISABLED, build_hf_optimizer_cls_and_kwargs
from oplora_training_args import is_sgd_optimizer, resolve_adapter_config
from oplora.optimizer import (
    AdamWWithLoRAPro,
    OPLoraOptimizer,
    SGDWithPreconditionedLora,
    ScaledOPLoraOptimizer,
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
        use_lora=False,
        use_lora_one=False,
        use_lora_pro=False,
        use_precond_lora=False,
        use_svdlora=False,
        use_svdlora_fista=False,
        use_oplora=False,
        use_oplora_proj=False,
        use_oplora_fista=False,
        use_oplora_scaled=False,
        oplora_lmbd=1e-2,
        oplora_lookahead_iters=1,
        oplora_damping=1e-1,
        oplora_beta1=0.9,
        oplora_beta2=0.999,
        oplora_kfac_metric=False,
        oplora_metric_power=0.5,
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
        ({"use_lora": True}, "lora", "default"),
        ({"use_lora": True, "use_lora_pro": True}, "lora_pro", "lora_pro"),
        ({"use_lora": True, "use_precond_lora": True}, "precond_lora", "precond_lora"),
        ({"use_oplora": True, "use_oplora_scaled": True}, "oplora_scaled", "oplora"),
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
    args = _make_training_args(use_lora=True, use_oplora=True, optim="sgd")
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is OPLoraOptimizer
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == HF_INTERNAL_GRAD_CLIP_DISABLED


def test_scaled_oplora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        use_lora=True,
        use_oplora=True,
        use_oplora_scaled=True,
        optim="sgd",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is ScaledOPLoraOptimizer
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == HF_INTERNAL_GRAD_CLIP_DISABLED


def test_lora_pro_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        use_lora=True,
        use_lora_pro=True,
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
        use_lora=True,
        use_precond_lora=True,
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
