import torch
import torch.distributed as dist
import torch.nn as nn
import warnings

from ..utils import distributed_mean_reduce_, low_rank_sum, scaled_low_rank_sum
from .base import PSILoraOptimizerBase
from .common import (
    PSILORA_MODULE_KEY,
    _apply_matrix_metric_power,
    copy_update_and_maybe_shrink_,
    logger,
    resolve_prox_reg,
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
        prox_reg: float | None = None,
        lmbd: float | None = None,
        betas: float = (0.9, 0.999),
        damping: float = 0.1,
        max_grad_norm: float = 0.0,
        metric_type: str = "lowrank",
        init_metric_scale: float = 1.0,
        kfac_metric: bool = True,
        metric_power: float = 1.0,
        loss_reduction: str = "mean",
        momentum_rank_multiplier: float | None = None,
        metric_rank_multiplier: float | None = None,
        rank_multiplier: float = 1.0,
        scale_lmbd_with_lr: bool = True,
        scaled_momentum_mode: str = "normal",
        adam_args_for_other_parameters: dict | None = None,
        quartic_kernel: str = "none",
        quartic_kernel_kwargs: dict | None = None,
        beta2_warmup: bool = False,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            lmbd=lmbd,
            default=1e-2,
            owner=self.__class__.__name__,
        )
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert resolved_prox_reg >= 0.0
        assert metric_type in self.METRIC_TYPES
        assert 0.0 <= metric_power <= 1.0
        assert scaled_momentum_mode in {"normal", "fista", "naive"}
        if scaled_momentum_mode == "naive":
            warnings.warn(
                "Scaled PSI-LoRA `scaled_momentum_mode=naive` is deprecated and may be removed in a future release.",
                category=DeprecationWarning,
                stacklevel=2,
            )
        resolved_momentum_rank_multiplier = (
            rank_multiplier
            if momentum_rank_multiplier is None
            else momentum_rank_multiplier
        )
        resolved_metric_rank_multiplier = (
            rank_multiplier
            if metric_rank_multiplier is None
            else metric_rank_multiplier
        )
        assert resolved_momentum_rank_multiplier > 0.0
        assert resolved_metric_rank_multiplier > 0.0
        if adam_args_for_other_parameters is None:
            adam_args_for_other_parameters = {}
        else:
            adam_args_for_other_parameters = dict(adam_args_for_other_parameters)
        if quartic_kernel_kwargs is None:
            quartic_kernel_kwargs = {}
        else:
            quartic_kernel_kwargs = dict(quartic_kernel_kwargs)
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=resolved_prox_reg,
            betas=betas,
            damping=damping,
            max_grad_norm=max_grad_norm,
            metric_type=metric_type,
            init_metric_scale=init_metric_scale,
            kfac_metric=kfac_metric,
            metric_power=metric_power,
            loss_reduction=loss_reduction,
            rank_multiplier=rank_multiplier,
            momentum_rank_multiplier=resolved_momentum_rank_multiplier,
            metric_rank_multiplier=resolved_metric_rank_multiplier,
            scale_lmbd_with_lr=scale_lmbd_with_lr,
            scaled_momentum_mode=scaled_momentum_mode,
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
        # Reusable fp32 scratch for factor staging in the production path.
        # Keep this global (not per-module state) to reduce peak optimizer-state memory.
        self._input_work_fp32: torch.Tensor | None = None
        self._grad_output_work_fp32: torch.Tensor | None = None

    @staticmethod
    def _uses_production_fp32_path(group: dict) -> bool:
        return (
            group["metric_type"] == "diagonal"
            and group["scaled_momentum_mode"] == "normal"
        )

    @staticmethod
    def _ensure_state_tensor(
        pstate: dict,
        key: str,
        *,
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tensor = pstate.get(key)
        if (
            tensor is None
            or tensor.shape != shape
            or tensor.device != device
            or tensor.dtype != dtype
        ):
            tensor = torch.empty(shape, device=device, dtype=dtype)
            pstate[key] = tensor
        return tensor

    def _prepare_factor_work_buffer(
        self,
        *,
        source: torch.Tensor,
        target_device: torch.device,
        buffer_name: str,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if source.device != target_device:
            source = source.to(device=target_device)
        work_flat = getattr(self, buffer_name, None)
        if (
            work_flat is None
            or work_flat.device != target_device
            or work_flat.dtype != torch.float32
            or work_flat.numel() < source.numel()
        ):
            work_flat = torch.empty(
                source.numel(),
                device=target_device,
                dtype=torch.float32,
            )
            setattr(self, buffer_name, work_flat)
        work = work_flat[: source.numel()].view_as(source)
        work.copy_(source)
        if scale != 1.0:
            work.mul_(scale)
        return work

    def _ensure_production_fp32_state(self, weight_in, weight_out) -> None:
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

        self._ensure_state_tensor(
            pstate_in,
            "metric_work",
            shape=tuple(metric_in.shape),
            device=metric_in.device,
            dtype=metric_in.dtype,
        )
        self._ensure_state_tensor(
            pstate_out,
            "metric_work",
            shape=tuple(metric_out.shape),
            device=metric_out.device,
            dtype=metric_out.dtype,
        )

        momentum_in = pstate_in.get("momentum_factor")
        if momentum_in is not None and (
            momentum_in.dtype != torch.float32 or momentum_in.device != weight_in.device
        ):
            pstate_in["momentum_factor"] = momentum_in.to(
                device=weight_in.device,
                dtype=torch.float32,
            )
        momentum_out = pstate_out.get("momentum_factor")
        if momentum_out is not None and (
            momentum_out.dtype != torch.float32 or momentum_out.device != weight_out.device
        ):
            pstate_out["momentum_factor"] = momentum_out.to(
                device=weight_out.device,
                dtype=torch.float32,
            )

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
            metric_rank = resolve_rank_budget(
                base_rank=weight_in.shape[0],
                rank_multiplier=group["metric_rank_multiplier"],
            )
            pstate_in["metric_A"] = torch.randn(metric_rank, weight_in.shape[1]).to(weight_in)
            pstate_in["metric_B"] = pstate_in["metric_A"].T.clone().detach().mul(init_scale / metric_rank)
            pstate_out["metric_A"] = torch.randn(metric_rank, weight_out.shape[0]).to(weight_out)
            pstate_out["metric_B"] = pstate_out["metric_A"].T.clone().detach().mul(init_scale / metric_rank)
        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

        momentum_buffer_rank = resolve_rank_budget(
            base_rank=weight_in.shape[0],
            rank_multiplier=group["momentum_rank_multiplier"],
        )
        momentum_dtype = (
            torch.float32
            if self._uses_production_fp32_path(group)
            else weight_in.dtype
        )
        pstate_in["momentum_factor"] = torch.randn(
            momentum_buffer_rank,
            weight_in.shape[1],
            device=weight_in.device,
            dtype=momentum_dtype,
        )
        pstate_out["momentum_factor"] = torch.zeros(
            weight_out.shape[0],
            momentum_buffer_rank,
            device=weight_out.device,
            dtype=momentum_dtype,
        )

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

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm, use_metric=False, use_lora_norm=False)

        # PSI-LoRA
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            input = self.inputs.pop(key, None)
            grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            weight_in, weight_out = self.get_lora_weights(module)
            pstate_in = self.state[weight_in]
            use_production_fp32_path = self._uses_production_fp32_path(group)

            if input is None or grad_output is None:
                if weight_in.grad is None or weight_out.grad is None:
                    continue
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue

            if use_production_fp32_path:
                self._ensure_production_fp32_state(weight_in, weight_out)
                input = self._prepare_factor_work_buffer(
                    source=input,
                    target_device=weight_in.device,
                    buffer_name="_input_work_fp32",
                    scale=clip_coef,
                )
                grad_output = self._prepare_factor_work_buffer(
                    source=grad_output,
                    target_device=weight_in.device,
                    buffer_name="_grad_output_work_fp32",
                )
            else:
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

            prox_reg = (
                group["lr"] * self.defaults["prox_reg"]
                if self.defaults["scale_lmbd_with_lr"]
                else self.defaults["prox_reg"]
            )
            prox_reg = max(prox_reg, 1e-5)  # TODO: Make this clearer and configurable from CLI.

            if group["scaled_momentum_mode"] == "fista":
                pstate_out = self.state[weight_out]
                prev_initialized = bool(pstate_in.get("prev_initialized", False))
                prev_in = self._ensure_state_tensor(
                    pstate_in,
                    "prev",
                    shape=tuple(weight_in.shape),
                    device=weight_in.device,
                    dtype=weight_in.dtype,
                )
                prev_out = self._ensure_state_tensor(
                    pstate_out,
                    "prev",
                    shape=tuple(weight_out.shape),
                    device=weight_out.device,
                    dtype=weight_out.dtype,
                )
                if not prev_initialized:
                    prev_in.copy_(weight_in)
                    prev_out.copy_(weight_out)
                    pstate_in["prev_initialized"] = True

                weight_in_proj, weight_out_proj = scaled_low_rank_sum(
                    factors=[
                        (weight_in, weight_out),  # weight = weight_out @ weight_in
                        (input, grad_output.T),  # grad_weight = grad_output^T @ input
                    ],
                    coefficients=[1.0, -lr_step],
                    metrics=(metric_in, metric_out),
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=prox_reg,
                )

                weight_in_heavyball, weight_out_heavyball = low_rank_sum(
                    factors=(
                        (weight_in_proj, weight_out_proj),
                        (prev_in, prev_out),
                    ),
                    coefficients=(1.0 + beta1, -beta1),
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=prox_reg,
                )

                prev_in.copy_(weight_in_proj)
                prev_out.copy_(weight_out_proj)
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
                    lmbd=prox_reg,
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
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=prox_reg,
                )

                copy_update_and_maybe_shrink_(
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
            metric_in_work = self._ensure_state_tensor(
                pstate_in,
                "metric_work",
                shape=tuple(metric_in.shape),
                device=metric_in.device,
                dtype=metric_in.dtype,
            )
            metric_out_work = self._ensure_state_tensor(
                pstate_out,
                "metric_work",
                shape=tuple(metric_out.shape),
                device=metric_out.device,
                dtype=metric_out.dtype,
            )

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

            try:
                metric_in_A_next, metric_in_B_next = low_rank_sum(
                    factors=[
                        (metric_in_A, metric_in_B),
                        (input / (batch_size ** 0.5), input.T / (batch_size ** 0.5)),
                    ],
                    coefficients=[beta2, (1 - beta2)],
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=(
                        group["lr"] * self.defaults["prox_reg"]
                        if self.defaults["scale_lmbd_with_lr"]
                        else self.defaults["prox_reg"]
                    ),
                )
                metric_out_A_next, metric_out_B_next = low_rank_sum(
                    factors=[
                        (metric_out_A, metric_out_B),
                        (grad_output * avg_factor ** 0.5, grad_output.T * avg_factor ** 0.5),
                    ],
                    coefficients=[beta2, (1 - beta2)],
                    num_iters=self.defaults["lookahead_iters"],
                    lmbd=(
                        group["lr"] * self.defaults["prox_reg"]
                        if self.defaults["scale_lmbd_with_lr"]
                        else self.defaults["prox_reg"]
                    ),
                )

            except Exception:
                logger.exception(
                    "Low-rank metric update failed. "
                    "metric_in_A=%s metric_in_B=%s metric_out_A=%s metric_out_B=%s",
                    tuple(metric_in_A.shape),
                    tuple(metric_in_B.shape),
                    tuple(metric_out_A.shape),
                    tuple(metric_out_B.shape),
                )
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
            lmbd=(
                group["lr"] * self.defaults["prox_reg"]
                if self.defaults["scale_lmbd_with_lr"]
                else self.defaults["prox_reg"]
            ),
            output_dtype=torch.float32 if self._uses_production_fp32_path(group) else None,
        )
        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)
