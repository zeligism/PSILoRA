import logging

from oplora.optimizer import (
    AdamWWithLoRAPro,
    AdamWWithPreconditionedLora,
    OPLoraOptimizer,
    OPLoraOptimizerFISTA,
    OPLoraOptimizerProj,
    SGDWithLoRAPro,
    SGDWithPreconditionedLora,
    ScaledOPLoraOptimizer,
)
from oplora_training_args import get_adapter_method, is_sgd_optimizer


HF_INTERNAL_GRAD_CLIP_DISABLED = 1e10


def build_hf_optimizer_cls_and_kwargs(training_args, model, log: logging.Logger | None = None):
    optimizer_cls_and_kwargs = _build_default_optimizer_cls_and_kwargs(training_args)
    method = get_adapter_method(training_args)

    if method == "lora_pro":
        if log is not None:
            log.info("-----> Using LoRA-Pro")
        optimizer_cls_and_kwargs = _build_lora_pro_optimizer(training_args, model)
        training_args.max_grad_norm = HF_INTERNAL_GRAD_CLIP_DISABLED
    elif method == "precond_lora":
        optimizer_cls_and_kwargs = _build_precond_lora_optimizer(training_args, model)
        training_args.max_grad_norm = HF_INTERNAL_GRAD_CLIP_DISABLED
    elif method in {"oplora", "oplora_proj", "oplora_fista", "oplora_scaled"}:
        optimizer_cls_and_kwargs = _build_oplora_optimizer(training_args, model, method)
        training_args.max_grad_norm = HF_INTERNAL_GRAD_CLIP_DISABLED

    return optimizer_cls_and_kwargs


def _build_default_optimizer_cls_and_kwargs(training_args):
    if not is_sgd_optimizer(training_args.optim):
        return None

    from torch.optim import SGD

    return (
        SGD,
        {
            "lr": training_args.learning_rate,
            "momentum": training_args.momentum,
        },
    )


def _build_lora_pro_optimizer(training_args, model):
    if training_args.optim.startswith("sgd"):
        return (
            SGDWithLoRAPro,
            {
                "params": model.parameters(),
                "model_context": model,
                "lr": training_args.learning_rate,
                "momentum": training_args.momentum,
                "weight_decay": training_args.weight_decay,
                "max_grad_norm": training_args.max_grad_norm,
            },
        )

    return (
        AdamWWithLoRAPro,
        {
            "params": model.parameters(),
            "model_context": model,
            "lr": training_args.learning_rate,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "eps": training_args.adam_epsilon,
            "weight_decay": training_args.weight_decay,
            "max_grad_norm": training_args.max_grad_norm,
        },
    )


def _build_precond_lora_optimizer(training_args, model):
    if training_args.optim.startswith("sgd"):
        return (
            SGDWithPreconditionedLora,
            {
                "params": model.parameters(),
                "model_context": model,
                "lr": training_args.learning_rate,
                "lmbd": training_args.oplora_lmbd,
                "momentum": training_args.momentum,
                "max_grad_norm": training_args.max_grad_norm,
            },
        )

    return (
        AdamWWithPreconditionedLora,
        {
            "params": model.parameters(),
            "model_context": model,
            "lr": training_args.learning_rate,
            "lmbd": training_args.oplora_lmbd,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "weight_decay": training_args.weight_decay,
            "max_grad_norm": training_args.max_grad_norm,
        },
    )


def _build_oplora_optimizer(training_args, model, method: str):
    optimizer_cls = {
        "oplora": OPLoraOptimizer,
        "oplora_proj": OPLoraOptimizerProj,
        "oplora_fista": OPLoraOptimizerFISTA,
        "oplora_scaled": ScaledOPLoraOptimizer,
    }[method]

    optimizer_kwargs = {
        "params": model.parameters(),
        "model_context": model,
        "lr": training_args.learning_rate,
        "lookahead_iters": training_args.oplora_lookahead_iters,
        "lmbd": training_args.oplora_lmbd,
        "momentum": training_args.momentum,
        "max_grad_norm": training_args.max_grad_norm,
    }

    if optimizer_cls == OPLoraOptimizer:
        optimizer_kwargs["sgd_args_for_other_parameters"] = {
            "lr": training_args.learning_rate_for_non_lora,
            "momentum": training_args.momentum,
        }

    if method == "oplora_scaled":
        optimizer_kwargs.pop("momentum")
        optimizer_kwargs.update(
            {
                "damping": training_args.oplora_damping,
                "betas": (training_args.oplora_beta1, training_args.oplora_beta2),
                "metric_type": "diagonal",
                "kfac_metric": training_args.oplora_kfac_metric,
                "metric_power": training_args.oplora_metric_power,
                "loss_reduction": "mean",
                "adam_args_for_other_parameters": {
                    "lr": training_args.learning_rate_for_non_lora,
                    "weight_decay": training_args.weight_decay,
                },
                "quartic_kernel": "none",
            }
        )

    return optimizer_cls, optimizer_kwargs
