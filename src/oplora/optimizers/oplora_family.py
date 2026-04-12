import torch
import torch.nn as nn

from ..utils import _solve, low_rank_sum, safe_inv
from .base import PSILoraOptimizerBase
from .common import (
    COMBINED_SUBSPACE_ITERATION,
    INV_FREE,
    LR_LMBD,
    PSILORA_MODULE_KEY,
    RANK_MULTIPLIER,
    USE_MOMENTUM_RESIDUAL,
    copy_update_and_maybe_shrink_,
    logger,
)


# ================================================================
# ====================== OPLoRA Optimizers ======================
# ================================================================


class PSILoraOptimizer(PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        lmbd: float = 1e-2,
        lmbd_momentum: float | None = None,  # TODO: remove this?
        momentum: float = 0.0,
        dampening: float = 0.0,  # TODO: might not be necessary
        use_momentum_residual: bool = USE_MOMENTUM_RESIDUAL,
        rank_multiplier: float = RANK_MULTIPLIER,
        start_turn: str = "in",
        max_grad_norm: float = 0.0,
        sgd_args_for_other_parameters: dict = {},
        quartic_kernel: str = "none",  # "none", "scalar_quartic", "gram_quartic"
    ) -> None:
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert lmbd >= 0.0

        defaults = dict(
            lr=lr,
            base_lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            lmbd_momentum=lmbd if lmbd_momentum is None else lmbd_momentum,
            momentum=momentum,
            dampening=dampening,
            use_momentum_residual=use_momentum_residual,
            rank_multiplier=rank_multiplier,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
            quartic_kernel=quartic_kernel,
        )
        super().__init__(params, defaults, model_context=model_context)
        sgd_args_for_other_parameters.setdefault("lr", lr)
        sgd_args_for_other_parameters.setdefault("momentum", momentum)
        sgd_args_for_other_parameters.setdefault("dampening", dampening)
        sgd_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.sgd_args_for_other_parameters = sgd_args_for_other_parameters

    def _init_buffers(self, weight_in, weight_out):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        if "momentum_factor" in pstate_in and "momentum_factor" in pstate_out:
            return

        # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
        momentum_rank = round(weight_in.shape[0] * self.defaults["rank_multiplier"])
        pstate_in["momentum_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in)
        pstate_out["momentum_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)

        if self.defaults["use_momentum_residual"]:
            res_rank = weight_out.shape[0]
            pstate_in["momentum_residual_factor"] = torch.randn(res_rank, weight_in.shape[1]).to(weight_in)
            pstate_out["momentum_residual_factor"] = torch.zeros(weight_out.shape[0], res_rank).to(weight_out)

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
        max_grad_norm = group["max_grad_norm"]
        clip_coef = 1.0

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm)

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            # Get (and clear out) input and grad_output
            key = getattr(module, PSILORA_MODULE_KEY, name)
            input = self.inputs.pop(key, None)
            grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            weight_in, weight_out = self.get_lora_weights(module)

            if input is None or grad_output is None:
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue
            
            input = input.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_output = grad_output.to(device=weight_in.device, dtype=weight_in.dtype)

            # Step
            if COMBINED_SUBSPACE_ITERATION:
                self.subspace_iteration_step_combined(
                    weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening, grad_scale=clip_coef
                )
            else:
                self.subspace_iteration_step(
                    weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening, grad_scale=clip_coef
                )

            # Update momentum
            self.update_lowrank_momentum(
                weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening, grad_scale=clip_coef
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, **self.sgd_args_for_other_parameters)

        return loss

    def subspace_iteration_step(self, weight_in, weight_out, input, grad_output, lr, momentum=0.0, dampening=0.0, grad_scale=1.0):
        raise DeprecationWarning("subspace_iteration_step is deprecated")
        # Preconditioned low-rank gradient descent
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
            ),
            coefficients=(1.0, -lr * (1 - dampening) * grad_scale),
            num_iters=self.defaults["lookahead_iters"],
            lmbd=lr * self.defaults["lmbd"],
            inv_free=INV_FREE,
        )
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)

        # Preconditioned low-rank momentum
        if momentum > 0.0:
            buf_factor_in = self.state[weight_in]["momentum_factor"]
            buf_factor_out = self.state[weight_out]["momentum_factor"]
            rank = weight_in.shape[0]
            eye = torch.eye(rank).mul(lr * self.defaults["lmbd"]).to(weight_in_t)
            precond_in = safe_inv(weight_out_t.T @ weight_out_t + eye) @ weight_out_t.T
            precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T + eye)
            weight_in.sub_(
                (precond_in @ buf_factor_out) @ buf_factor_in,
                alpha=lr * momentum
            )
            weight_out.sub_(
                buf_factor_out @ (buf_factor_in @ precond_out),
                alpha=lr * momentum
            )

    def subspace_iteration_step_combined(self, weight_in, weight_out, input, grad_output, lr, momentum=0.0, dampening=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]

        # M = grad_output.T @ input + momentum * (buf_factor_out @ buf_factor_in)
        # U, Vt = naive_orthogonalize(M)

        # Preconditioned low-rank momentum
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
                (buf_factor_in, buf_factor_out),  # buf = buf_factor_in @ buf_factor_out
                # (Vt, U),
            ),
            coefficients=(1.0, -lr * (1 - dampening) * grad_scale, -lr * momentum),
            # coefficients=(1.0, -lr),
            num_iters=self.defaults["lookahead_iters"],
            lmbd=lr * self.defaults["lmbd"],
            inv_free=INV_FREE,
        )

        copy_update_and_maybe_shrink_(
            weight_in, weight_out, weight_in_t, weight_out_t, self.defaults["quartic_kernel"]
        )

        # # XXX: DEBUG
        # G = grad_output.T @ input
        # M = G.add(buf_factor_out @ buf_factor_in, alpha=momentum)
        # U, S, Vt = torch.linalg.svd((weight_out @ weight_in).sub(M, alpha=lr))
        # r = weight_in.shape[0]
        # weight_in.copy_(torch.diag(S[:r]) @ Vt[:r, :])
        # weight_out.copy_(U[:, :r])

    def update_lowrank_momentum(self, weight_in, weight_out, input, grad_output, lr, momentum, dampening=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]

        if not self.defaults["use_momentum_residual"]:
            # low_rank_momentum <- alpha * low_rank_momentum + grad_weight
            buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                factors=[
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                ],
                coefficients=[momentum, (1.0 - dampening) * grad_scale],
                num_iters=self.defaults["lookahead_iters"],
                lmbd=lr * self.defaults["lmbd_momentum"],
                inv_free=INV_FREE,
            )
            buf_factor_in.copy_(buf_factor_in_next)
            buf_factor_out.copy_(buf_factor_out_next)

            # # XXX: DEBUG
            # M = (grad_output.T @ input).add(buf_factor_out @ buf_factor_in, alpha=momentum)
            # # U, S, Vt = torch.linalg.svd(M)
            # # r = buf_factor_in.shape[0]
            # # buf_factor_in.copy_(torch.diag(S[:r] ** 0.5) @ Vt[:r, :])
            # # buf_factor_out.copy_(U[:, :r] @ torch.diag(S[:r] ** 0.5))
            # pstate_in["momentum_factor"] = M
            # pstate_out["momentum_factor"] = torch.eye(M.shape[0]).to(M)

        else:
            res_factor_in = pstate_in["momentum_residual_factor"]
            res_factor_out = pstate_out["momentum_residual_factor"]
            # low_rank_momentum <- alpha * low_rank_momentum + grad_weight + residual
            buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                factors=[
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (res_factor_in, res_factor_out)
                ],
                coefficients=[momentum, (1.0 - dampening) * grad_scale, 1.0],
                num_iters=self.defaults["lookahead_iters"],
                lmbd=lr * self.defaults["lmbd_momentum"],
                inv_free=INV_FREE,
            )
            # residual <- residual + alpha * low_rank_momentum + grad_weight - low_rank_momentum_next
            res_factor_in_next, res_factor_out_next = low_rank_sum(
                factors=[
                    (res_factor_in, res_factor_out),
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (buf_factor_in_next, buf_factor_out_next),
                ],
                coefficients=(1.0, momentum, grad_scale, -1.0),
                num_iters=self.defaults["lookahead_iters"],
                lmbd=lr * self.defaults["lmbd_momentum"],
                inv_free=INV_FREE,
            )
            buf_factor_in.copy_(buf_factor_in_next)
            buf_factor_out.copy_(buf_factor_out_next)
            res_factor_in.copy_(res_factor_in_next)
            res_factor_out.copy_(res_factor_out_next)


class PSILoraOptimizerProj(PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        lmbd: float = 1e-2,
        lmbd_momentum: float | None = None,
        momentum: float = 0.0,
        dampening: float = 0.0,
        start_turn: str = "in",
        max_grad_norm: float = 0.0,
        sgd_args_for_other_parameters: dict = {},
    ) -> None:
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert lmbd >= 0.0
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            lmbd_momentum=lmbd_momentum or lmbd,
            momentum=momentum,
            dampening=dampening,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
        )
        super().__init__(params, defaults, model_context=model_context)
        sgd_args_for_other_parameters.setdefault("lr", lr)
        sgd_args_for_other_parameters.setdefault("momentum", momentum)
        sgd_args_for_other_parameters.setdefault("dampening", dampening)
        sgd_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.sgd_args_for_other_parameters = sgd_args_for_other_parameters

    def _init_buffers(self, weight_in, weight_out):
        return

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
        max_grad_norm = group["max_grad_norm"]
        clip_coef = 1.0

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm)

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            input = self.inputs.pop(key, None)
            grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            weight_in, weight_out = self.get_lora_weights(module)

            if input is None or grad_output is None:
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue

            input = input.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_output = grad_output.to(device=weight_in.device, dtype=weight_in.dtype)

            # Preconditioned low-rank gradient descent
            weight_in_t, weight_out_t = low_rank_sum(
                factors=(
                    (weight_in, weight_out),  # weight = weight_out @ weight_in
                    (input, grad_output.T),  # grad_weight = grad_output^T @ input
                ),
                coefficients=(1.0, -lr * (1 - dampening) * clip_coef),
                num_iters=self.defaults["lookahead_iters"],
                lmbd=lr * self.defaults["lmbd"] if LR_LMBD else self.defaults["lmbd"],
                inv_free=INV_FREE,
            )
            weight_in.copy_(weight_in_t)
            weight_out.copy_(weight_out_t)

            self.proj_momentum_and_apply(
                weight_in, weight_out, input, grad_output, lr, momentum, dampening=dampening, grad_scale=clip_coef
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, **self.sgd_args_for_other_parameters)

        return loss

    def proj_momentum_and_apply(self, weight_in, weight_out, input, grad_output, lr, momentum, dampening=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        # Compute preconditioned gradients
        lmbd = lr * self.defaults["lmbd"] if LR_LMBD else self.defaults["lmbd"]
        eye = torch.eye(weight_in.shape[0]).mul(lmbd).to(weight_in)
        precond_in = _solve(weight_out.T @ weight_out + eye, weight_out.T, inv_free=INV_FREE)
        precond_out = _solve(weight_in @ weight_in.T + eye, weight_in, inv_free=INV_FREE).T
        grad_weight_in = (precond_in @ grad_output.T) @ input
        grad_weight_out = grad_output.T @ (input @ precond_out)
        if grad_scale != 1.0:
            grad_weight_in = grad_weight_in.mul(grad_scale)
            grad_weight_out = grad_weight_out.mul(grad_scale)

        if "prev" not in pstate_in and "prev" not in pstate_out:
            pstate_in["momentum_buffer"] = grad_weight_in.clone().detach()
            pstate_out["momentum_buffer"] = grad_weight_out.clone().detach()
            pstate_in["prev"] = weight_in.clone().detach()
            pstate_out["prev"] = weight_out.clone().detach()
            return

        # Project momentum
        buf_in, buf_out = pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]
        prev_in, prev_out = pstate_in["prev"], pstate_out["prev"]
        proj_buf_in = (precond_in @ prev_out) @ buf_in
        proj_buf_out = buf_out @ (prev_in @ precond_out)
        buf_in.copy_(
            proj_buf_in.mul(momentum).add_(grad_weight_in, alpha=1.0 - dampening)
        )
        buf_out.copy_(
            proj_buf_out.mul(momentum).add_(grad_weight_out, alpha=1.0 - dampening)
        )
        pstate_in["prev"] = weight_in.clone().detach()
        pstate_out["prev"] = weight_out.clone().detach()

        # Apply
        weight_in.sub_(proj_buf_in, alpha=lr * momentum)
        weight_out.sub_(proj_buf_out, alpha=lr * momentum)


OPLoraOptimizer = PSILoraOptimizer
OPLoraOptimizerProj = PSILoraOptimizerProj
