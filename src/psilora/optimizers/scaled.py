import torch
import torch.distributed as dist
import torch.nn as nn

from ..utils import distributed_mean_reduce_, low_rank_sum, safe_inv, scaled_low_rank_sum
from .base import PSILoraOptimizerBase
from .common import (
    PSILORA_MODULE_KEY,
    _apply_matrix_metric_power,
    copy_update_and_maybe_shrink_,
    logger,
    resolve_rank_budget,
)


# ================================================================
# =================== Scaled PSI-LoRA Optimizers ===================
# ================================================================


class ScaledPSILoraOptimizer(PSILoraOptimizerBase):
    METRIC_TYPES = ("dense", "diagonal", "lowrank")

    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        lmbd: float = 0.01,
        betas: float = (0.9, 0.999),
        damping: float = 0.1,
        max_grad_norm: float = 0.0,
        metric_type: str = "lowrank",
        init_metric_scale: float = 1.0,
        kfac_metric: bool = True,
        metric_power: float = 1.0,
        loss_reduction: str = "mean",
        rank_multiplier: float = 1.0,
        scale_lmbd_with_lr: bool = True,
        scaled_momentum_mode: str = "normal",
        start_precondition_step: int = 0,
        adam_args_for_other_parameters: dict = {},
        quartic_kernel: str = "none",
        quartic_kernel_kwargs: dict = {},
        beta2_warmup: bool = False,
    ) -> None:
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert lmbd >= 0.0
        assert metric_type in self.METRIC_TYPES
        assert 0.0 <= metric_power <= 1.0
        assert scaled_momentum_mode in {"normal", "fista", "naive"}
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            betas=betas,
            damping=damping,
            max_grad_norm=max_grad_norm,
            metric_type=metric_type,
            init_metric_scale=init_metric_scale,
            kfac_metric=kfac_metric,
            metric_power=metric_power,
            loss_reduction=loss_reduction,
            rank_multiplier=rank_multiplier,
            scale_lmbd_with_lr=scale_lmbd_with_lr,
            scaled_momentum_mode=scaled_momentum_mode,
            start_precondition_step=start_precondition_step,
            quartic_kernel=quartic_kernel,
            quartic_kernel_kwargs=quartic_kernel_kwargs,
            beta2_warmup=beta2_warmup,
        )
        super().__init__(params, defaults, model_context=model_context)
        # adam's scale is different, don't rely on the same lr for kfac scale
        adam_args_for_other_parameters.setdefault("lr", 1e-3)
        adam_args_for_other_parameters.setdefault("betas", (0.9, 0.999))
        adam_args_for_other_parameters.setdefault("eps", 1e-8)
        adam_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.adam_args_for_other_parameters = adam_args_for_other_parameters

    def _init_buffers(self, weight_in, weight_out):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        group = self.param_groups[0]

        if "metric" in pstate_in and "metric" in pstate_out:
            return

        init_scale = group["init_metric_scale"]
        if group["metric_type"] == "dense":
            pstate_in["metric"] = torch.eye(weight_in.shape[1]).to(weight_in).mul(init_scale)
            pstate_out["metric"] = torch.eye(weight_out.shape[0]).to(weight_out).mul(init_scale)
        elif group["metric_type"] == "diagonal":
            metric_in = torch.ones(weight_in.shape[1], device=weight_in.device, dtype=torch.float32).mul_(init_scale)
            metric_out = torch.ones(weight_out.shape[0], device=weight_out.device, dtype=torch.float32).mul_(init_scale)
            pstate_in["metric"] = metric_in
            pstate_out["metric"] = metric_out
            # Reusable transformed-metric buffers: avoid per-step temporary allocations.
            pstate_in["metric_work"] = torch.empty_like(metric_in)
            pstate_out["metric_work"] = torch.empty_like(metric_out)
        elif group["metric_type"] == "lowrank":
            metric_rank = min(1, round(weight_in.shape[0] * self.defaults["rank_multiplier"]))
            if True:
                pstate_in["metric_A"] = torch.randn(metric_rank, weight_in.shape[1]).to(weight_in)
                pstate_in["metric_B"] = pstate_in["metric_A"].T.clone().detach().mul(init_scale / metric_rank)
                pstate_out["metric_A"] = torch.randn(metric_rank, weight_out.shape[0]).to(weight_out)
                pstate_out["metric_B"] = pstate_out["metric_A"].T.clone().detach().mul(init_scale / metric_rank)
            else:
                # TODO: remove
                pstate_in["metric_A"] = torch.randn(metric_rank, weight_in.shape[1]).to(weight_in)
                Q, _ = torch.qr(pstate_in["metric_A"].T)
                pstate_in["metric_B"] = Q.mul(init_scale / metric_rank)
                pstate_out["metric_A"] = torch.randn(metric_rank, weight_out.shape[0]).to(weight_out)
                Q, _ = torch.qr(pstate_out["metric_A"].T)
                pstate_out["metric_B"] = Q.mul(init_scale / metric_rank)
        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

        momentum_buffer_rank = resolve_rank_budget(
            base_rank=weight_in.shape[0],
            rank_multiplier=self.defaults["rank_multiplier"],
        )
        pstate_in["momentum_factor"] = torch.randn(momentum_buffer_rank, weight_in.shape[1]).to(weight_in)
        pstate_out["momentum_factor"] = torch.zeros(weight_out.shape[0], momentum_buffer_rank).to(weight_out)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        group["step"] = group.get("step", 0) + 1
        max_grad_norm = group["max_grad_norm"]
        clip_coef = 1.0

        # TODO: removing debug info later

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm, dont_clip=False, use_metric=False, use_lora_norm=False)
            # XXX: experimental
            # self.defaults["quartic_kernel"] = "scalar"
            # self.defaults["quartic_kernel_kwargs"] = {
            #     "sigma": 0.001,
            #     "alpha": 0.0002,
            # }

        # PSI-LoRA
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            input = self.inputs.pop(key, None)
            grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            weight_in, weight_out = self.get_lora_weights(module)

            if input is None or grad_output is None:
                if weight_in.grad is None or weight_out.grad is None:
                    continue
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue

            input = input.to(device=weight_in.device)
            grad_output = grad_output.to(device=weight_in.device)
            if input.dtype != torch.float32:
                input = input.to(dtype=torch.float32)
            if grad_output.dtype != torch.float32:
                grad_output = grad_output.to(dtype=torch.float32)
            input = input if clip_coef == 1.0 else input.mul(clip_coef)
            lr_step = group["lr"]

            metric_in, metric_out = self.compute_metrics_and_update(
                weight_in, weight_out, input, grad_output
            )

            # TODO: remove precomputed inverses
            if isinstance(metric_in, tuple):
                metric_in, metric_in_inv = metric_in
                metric_out, metric_out_inv = metric_out
                precomputed_metric_inverses = (metric_in_inv, metric_out_inv)
            else:
                precomputed_metric_inverses = None

            # TODO: remove, not used
            if group["step"] < group["start_precondition_step"]:
                self.adam_step_(weight_in, lr_step, betas=(beta1, beta2))
                self.adam_step_(weight_out, lr_step, betas=(beta1, beta2))
                if group["step"] == group["start_precondition_step"] - 1:
                    pass  # TODO: delete stats?
                continue

            # How to compute lmbd? Make it scaled with lr
            lmbd = group["lr"] * self.defaults["lmbd"] if self.defaults["scale_lmbd_with_lr"] else self.defaults["lmbd"]
            lmbd = max(lmbd, 1e-5)  # don't make it go too small

            if group["scaled_momentum_mode"] == "fista":
                pstate_in = self.state[weight_in]
                pstate_out = self.state[weight_out]
                if "prev" not in pstate_in and "prev" not in pstate_out:
                    pstate_in["prev"] = weight_in.clone().detach()
                    pstate_out["prev"] = weight_out.clone().detach()

                weight_in_proj, weight_out_proj = scaled_low_rank_sum(
                    factors=[
                        (weight_in, weight_out),  # weight = weight_out @ weight_in
                        (input, grad_output.T),  # grad_weight = grad_output^T @ input
                    ],
                    coefficients=[1.0, -lr_step],
                    metrics=(metric_in, metric_out),
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=lmbd,
                )

                weight_in_heavyball, weight_out_heavyball = low_rank_sum(
                    factors=(
                        (weight_in_proj, weight_out_proj),
                        (pstate_in["prev"], pstate_out["prev"]),
                    ),
                    coefficients=(1.0 + beta1, -beta1),
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=lmbd,
                )

                pstate_in["prev"] = weight_in_proj.clone().detach()
                pstate_out["prev"] = weight_out_proj.clone().detach()
                weight_in.copy_(weight_in_heavyball)
                weight_out.copy_(weight_out_heavyball)
            elif group["scaled_momentum_mode"] == "naive":
                if "momentum_buffer" not in self.state[weight_in]:
                    self.state[weight_in]["momentum_buffer"] = torch.zeros_like(weight_in)
                    self.state[weight_out]["momentum_buffer"] = torch.zeros_like(weight_out)
                buf_in = self.state[weight_in]["momentum_buffer"]
                buf_out = self.state[weight_out]["momentum_buffer"]
                weight_in_proj, weight_out_proj, grad_in, grad_out = scaled_low_rank_sum(
                    factors=[
                        (weight_in, weight_out),  # weight = weight_out @ weight_in
                        (input, grad_output.T),  # grad_weight = grad_output^T @ input
                    ],
                    coefficients=[1.0, -lr_step],
                    # metrics=(metric_in, metric_out),
                    metrics=(torch.ones_like(metric_in), torch.ones_like(metric_out)),
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=lmbd,
                    alternating=True,
                    return_grads=True,
                )

                aaa = 0.0
                buf_in.mul_(beta1).add_(grad_in)
                buf_out.mul_(beta1).add_(grad_out)
                buf_in.mul_(beta1).add_(grad_in + aaa * weight_in.sub(weight_in_proj))
                buf_out.mul_(beta1).add_(grad_out + aaa * weight_out.sub(weight_out_proj))
                # weight_in.sub_(weight_in.sub(weight_in_proj), alpha=aaa)
                # weight_out.sub_(weight_out.sub(weight_out_proj), alpha=aaa)
                weight_in.sub_(buf_in, alpha=lr_step)
                weight_out.sub_(buf_out, alpha=lr_step)

                # Update low-rank momentum, if any
                # if beta1 > 0.0:
                #     self.update_lowrank_exp_avg(weight_in, weight_out, input, grad_output)
            else:
                # Scaled PSI-LoRA step
                buf_factor_in = self.state[weight_in]["momentum_factor"]
                buf_factor_out = self.state[weight_out]["momentum_factor"]
                weight_in_t, weight_out_t = scaled_low_rank_sum(
                    factors=[
                        (weight_in, weight_out),  # weight = weight_out @ weight_in
                        (input, grad_output.T),  # grad_weight = grad_output^T @ input
                        (buf_factor_in, buf_factor_out),
                    ],
                    coefficients=[1.0, -lr_step * (1.0 - beta1), -lr_step * beta1],
                    metrics=(metric_in, metric_out),
                    # precomputed_metric_inverses=precomputed_metric_inverses,
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=lmbd,
                )

                shrink = copy_update_and_maybe_shrink_(
                    weight_in, weight_out, weight_in_t, weight_out_t,
                    metric_in=metric_in, metric_out=metric_out,
                    shrinkage_type=self.defaults["quartic_kernel"],
                    shrinkage_kwargs=self.defaults.get("quartic_kernel_kwargs", {}),
                )

                # Update low-rank momentum, if any
                if beta1 > 0.0:
                    self.update_lowrank_exp_avg(weight_in, weight_out, input, grad_output)

        for name, param in self.other_parameters.items():
            adam_args_for_other_parameters = self.adam_args_for_other_parameters.copy()
            lr = adam_args_for_other_parameters.pop("lr", 1e-3)
            sched =  group["lr"] / self.defaults["lr"]
            self.adam_step_(param, lr=sched * lr, **adam_args_for_other_parameters)

        return loss


    def compute_metrics_and_update(
            self,
            weight_in: torch.Tensor,
            weight_out: torch.Tensor,
            input: torch.Tensor,
            grad_output: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:

        group = self.param_groups[0]
        _, beta2 = group["betas"]
        if group["beta2_warmup"]:
            beta2 = min(beta2, 1 - 1 / (group["step"] + 1))
        batch_size = input.shape[0]
        avg_factor = 1.0 / batch_size if group["loss_reduction"] == "sum" else batch_size

        if group["metric_type"] == "dense":
            metric_in = self.state[weight_in]["metric"]
            metric_out = self.state[weight_out]["metric"]

            # Compute EMA of K-FAC or Shampoo preconditioners
            if group["kfac_metric"]:
                input_avg_factor = 1.0 / batch_size
                GtG = input.T @ input
                GGt = grad_output.T @ grad_output
            else:
                input_avg_factor = avg_factor
                GtG = input.T @ (grad_output @ grad_output.T) @ input
                GGt = grad_output.T @ (input @ input.T) @ grad_output
            metric_in.mul_(beta2).add_(GtG, alpha=(1.0 - beta2) * input_avg_factor)
            metric_out.mul_(beta2).add_(GGt, alpha=(1.0 - beta2) * avg_factor)
            if dist.is_initialized():
                distributed_mean_reduce_(metric_in)
                distributed_mean_reduce_(metric_out)

            # Adding a damping term to the metrics is important
            eye_in = torch.eye(metric_in.shape[0]).to(metric_in)
            eye_out = torch.eye(metric_out.shape[0]).to(metric_out)
            metric_in = metric_in.add(eye_in, alpha=group["damping"])
            metric_out = metric_out.add(eye_out, alpha=group["damping"])
            metric_power = group["metric_power"]
            metric_in = _apply_matrix_metric_power(metric_in, metric_power)
            metric_out = _apply_matrix_metric_power(metric_out, metric_power)

            return metric_in, metric_out

        elif group["metric_type"] == "diagonal":
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            metric_in = pstate_in["metric"]
            metric_out = pstate_out["metric"]
            if metric_in.dtype != torch.float32 or metric_in.device != weight_in.device:
                metric_in = metric_in.to(device=weight_in.device, dtype=torch.float32)
                pstate_in["metric"] = metric_in
            if metric_out.dtype != torch.float32 or metric_out.device != weight_out.device:
                metric_out = metric_out.to(device=weight_out.device, dtype=torch.float32)
                pstate_out["metric"] = metric_out

            metric_in_work = pstate_in.get("metric_work")
            metric_out_work = pstate_out.get("metric_work")
            if (
                metric_in_work is None
                or metric_in_work.shape != metric_in.shape
                or metric_in_work.dtype != metric_in.dtype
                or metric_in_work.device != metric_in.device
            ):
                metric_in_work = torch.empty_like(metric_in)
                pstate_in["metric_work"] = metric_in_work
            if (
                metric_out_work is None
                or metric_out_work.shape != metric_out.shape
                or metric_out_work.dtype != metric_out.dtype
                or metric_out_work.device != metric_out.device
            ):
                metric_out_work = torch.empty_like(metric_out)
                pstate_out["metric_work"] = metric_out_work

            # Diagonal metric: just use the diagonal of the outer product
            if group["kfac_metric"]:
                input_avg_factor = 1.0 / batch_size
                GtG = input.square().sum(0)
                GGt = grad_output.square().sum(0)
            else:
                input_avg_factor = avg_factor
                GtG = (input * ((grad_output @ grad_output.T) @ input)).sum(dim=0)
                GGt = (grad_output * ((input @ input.T) @ grad_output)).sum(dim=0)
            metric_in.mul_(beta2).add_(GtG, alpha=(1.0 - beta2) * input_avg_factor)
            metric_out.mul_(beta2).add_(GGt, alpha=(1.0 - beta2) * avg_factor)
            if dist.is_initialized():
                distributed_mean_reduce_(metric_in)
                distributed_mean_reduce_(metric_out)

            metric_power = group["metric_power"]
            metric_in_work.copy_(metric_in).add_(group["damping"])
            metric_out_work.copy_(metric_out).add_(group["damping"])
            if metric_power == 0.5:
                metric_in_work.sqrt_()
                metric_out_work.sqrt_()
            elif metric_power != 1.0:
                metric_in_work.pow_(metric_power)
                metric_out_work.pow_(metric_power)

            return metric_in_work, metric_out_work

        elif group["metric_type"] == "lowrank":
            # Low-rank metric: use a low-rank approximation of the K-FAC metric
            assert group["kfac_metric"], "Low-rank metric only supports K-FAC metric"
            assert group["metric_power"] == 1.0, "Low-rank metric does not support metric_power"

            metric_in_A, metric_in_B = self.state[weight_in]["metric_A"], self.state[weight_in]["metric_B"]
            metric_out_A, metric_out_B = self.state[weight_out]["metric_A"], self.state[weight_out]["metric_B"]

            # XXX: work in progress:
            try:
                metric_in_A_next, metric_in_B_next = low_rank_sum(
                    factors=[
                        (metric_in_A, metric_in_B),
                        (input / (batch_size ** 0.5), input.T / (batch_size ** 0.5)),
                    ],
                    coefficients=[beta2, (1 - beta2)],
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=group["lr"] * self.defaults["lmbd"] if self.defaults["scale_lmbd_with_lr"] else self.defaults["lmbd"],
                )
                metric_out_A_next, metric_out_B_next = low_rank_sum(
                    factors=[
                        (metric_out_A, metric_out_B),
                        (grad_output * avg_factor ** 0.5, grad_output.T * avg_factor ** 0.5),
                    ],
                    coefficients=[beta2, (1 - beta2)],
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=group["lr"] * self.defaults["lmbd"] if self.defaults["scale_lmbd_with_lr"] else self.defaults["lmbd"],
                )

            except:
                print("Error in low-rank metric update:")
                print(metric_in_A.norm(), metric_in_A.trace())
                print(metric_in_B.norm(), metric_in_B.trace())
                print("A", (metric_in_B @ metric_in_A).norm(), (metric_in_B @ metric_in_A).trace())
                print(metric_out_A.norm(), metric_out_A.trace())
                print(metric_out_B.norm(), metric_out_B.trace())
                print("B", (metric_out_B @ metric_out_A).norm(), (metric_out_B @ metric_out_A).trace())
                raise

            metric_in_A.copy_(metric_in_A_next)
            metric_in_B.copy_(metric_in_B_next)
            metric_out_A.copy_(metric_out_A_next)
            metric_out_B.copy_(metric_out_B_next)

            metric_in = metric_in_B @ metric_in_A
            metric_out = metric_out_B @ metric_out_A

            # Adding a damping term to the metrics is important
            eye_in = torch.eye(metric_in.shape[0]).mul(group["damping"]).to(metric_in)
            eye_out = torch.eye(metric_out.shape[0]).mul(group["damping"]).to(metric_out)
            metric_in = metric_in.add(eye_in)
            metric_out = metric_out.add(eye_out)

            # Woodbury -> (U V^T + lmbd I)^-1 = lmbd^-1 (I - U (lmbd I + V^T U)^-1 V^T)
            def metric_inv_from_sqrt(U, Vt: torch.Tensor) -> torch.Tensor:
                inner = Vt @ U
                inner.add_(torch.eye(inner.shape[0]).to(inner).mul(group["damping"]))
                full_inv = torch.eye(U.shape[0]).to(U)
                full_inv.sub_(U @ safe_inv(inner) @ Vt)
                full_inv.mul_(1.0 / group["damping"])
                return full_inv

            metric_in_inv = metric_inv_from_sqrt(metric_in_B, metric_in_A)
            metric_out_inv = metric_inv_from_sqrt(metric_out_B, metric_out_A)

            INVERTED = False  # XXX
            if INVERTED:
                return (metric_in, metric_in_inv), (metric_out, metric_out_inv)
            else:
                return metric_in, metric_out

        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

    def update_lowrank_exp_avg(
            self,
            weight_in,
            weight_out,
            input,
            grad_output
        ):

        buf_factor_in = self.state[weight_in]["momentum_factor"]
        buf_factor_out = self.state[weight_out]["momentum_factor"]
        group = self.param_groups[0]
        beta1, _ = group["betas"]

        buf_factor_in_next, buf_factor_out_next = low_rank_sum(
            factors=[
                (buf_factor_in, buf_factor_out),
                (input, grad_output.T),
            ],
            coefficients=[beta1, 1 - beta1],
            num_iters=group["lookahead_iters"],
            lmbd=group["lr"] * self.defaults["lmbd"] if self.defaults["scale_lmbd_with_lr"] else self.defaults["lmbd"],
        )
        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)
