import torch
import torch.nn as nn

from ..utils import precond_lora_grad_
from .base import PSILoraOptimizerBase
from .common import PSILORA_MODULE_KEY, resolve_prox_reg


# ================================================================
# ================ Preconditioned LoRA Optimizers ================
# ================================================================


class SGDWithPreconditionedLora(PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        prox_reg: float | None = None,
        lmbd: float | None = None,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        max_grad_norm: float = 0.0,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            lmbd=lmbd,
            default=1e-2,
            owner=self.__class__.__name__,
        )

        defaults = dict(
            lr=lr,
            prox_reg=resolved_prox_reg,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
        )
        super().__init__(params, defaults, model_context=model_context)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        dampening = group["dampening"]
        weight_decay = group["weight_decay"]

        # PSI-LoRA + momentum step
        for name, module in self.lora_modules.items():
            # Clear gradients
            key = getattr(module, PSILORA_MODULE_KEY, name)
            self.inputs.pop(key, None)
            self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            # Precondition then step
            weight_in, weight_out = self.get_lora_weights(module)
            precond_lora_grad_(weight_in, weight_out, lmbd=group["prox_reg"])
            self.sgd_step_(weight_in, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)
            self.sgd_step_(weight_out, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)

        return loss


class AdamWWithPreconditionedLora(PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        prox_reg: float | None = None,
        lmbd: float | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-4,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            lmbd=lmbd,
            default=1e-2,
            owner=self.__class__.__name__,
        )

        defaults = dict(
            lr=lr,
            prox_reg=resolved_prox_reg,
            betas=betas,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults, model_context=model_context)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        betas = group["betas"]
        weight_decay = group["weight_decay"]

        # PSI-LoRA + momentum step
        for name, module in self.lora_modules.items():
            weight_in, weight_out = self.get_lora_weights(module)
            precond_lora_grad_(weight_in, weight_out, lmbd=group["prox_reg"])
            self.adam_step_(weight_in, lr, betas=betas, weight_decay=weight_decay)
            self.adam_step_(weight_out, lr, betas=betas, weight_decay=weight_decay)

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.adam_step_(param, lr, betas=betas, weight_decay=weight_decay)

        return loss
