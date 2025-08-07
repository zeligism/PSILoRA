import logging
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim

from .utils import safe_inv, low_rank_sum

logger = logging.getLogger(__name__)
logger.level = logging.DEBUG


# TODO: handle bias
class OPLoraOptimizer(optim.Optimizer):
    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 0,
        lmbd: float | tuple[float, float] = 1e-2,
        momentum: float = 0.0,
        use_momentum_residual: bool = False,
        start_turn: str = "in",
    ) -> None:
        self.model = model
        lmbd_in, lmbd_out = (lmbd, lmbd) if isinstance(lmbd, float) else lmbd
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd_in=lmbd_in,
            lmbd_out=lmbd_out,
            momentum=momentum,
            use_momentum_residual=use_momentum_residual,
            start_turn=start_turn,
        )
        super().__init__(self.model.parameters(), defaults)

        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert lmbd >= 0.0 or (isinstance(lmbd, tuple) and len(lmbd) == 2 and all(x >= 0.0 for x in lmbd))

        self.lora_modules = {}
        self.inputs = {}
        self.grad_outputs = {}
        self.is_stale_inputs = defaultdict(lambda: True)
        self.is_stale_grad_outputs = defaultdict(lambda: True)
        self.steps = 0

        self._init_model()

    # XXX: This is a hack to identify LoRA modules.
    @staticmethod
    def _is_lora_module(module):
        return hasattr(module, 'lora_A') and hasattr(module, 'lora_B')

    @staticmethod
    def get_weights(module):
        assert OPLoraOptimizer._is_lora_module(module), "Module is not a LoRA module"
        weight_in = getattr(module.lora_A, "weight", module.lora_A)
        weight_out = getattr(module.lora_B, "weight", module.lora_B)
        return weight_in, weight_out

    def _save_input(self, module, input):
        if self.is_stale_inputs[module] and torch.is_grad_enabled():
            self.inputs[module] = input[0].clone().detach()
            self.is_stale_inputs[module] = False

    def _save_grad_output(self, module, grad_input, grad_output):
        # NOTE: torch.is_grad_enabled() is False inside backward hooks
        if self.is_stale_grad_outputs[module]:
            self.grad_outputs[module] = grad_output[0].clone().detach()
            self.is_stale_grad_outputs[module] = False

    def _init_model(self):
        for name, module in self.model.named_modules():
            name = "self" + (f".{name}" if name != "" else "")
            if OPLoraOptimizer._is_lora_module(module):
                logger.info(f"Found LoRA module: {name}")
                # Register hooks to save inputs and gradients
                self.lora_modules[name] = module
                module.register_forward_pre_hook(self._save_input)
                module.register_full_backward_hook(self._save_grad_output)
            else:
                logger.info(f"Skipping non-LoRA module: {name}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]

        for name, module in self.lora_modules.items():
            if self.steps == 0:
                self._init_lowrank_momentum_buffers(module)

            # Get the inputs and gradients for the module
            input = self.inputs.get(module, None)
            grad_output = self.grad_outputs.get(module, None)
            self.is_stale_inputs[module] = True
            self.is_stale_grad_outputs[module] = True
            momentum = group.get("momentum", 0.0)

            if input is None or grad_output is None:
                logger.warning(f"Running vanilla SGD step on {name} since one of inputs or gradients are missing.")
                self.sgd_step(module, group["lr"])
            else:
                self.subspace_iteration_step_combined(module, group["lr"], momentum=momentum)
                # self.subspace_iteration_step(module, group["lr"], momentum=momentum)
                self.update_lowrank_momentum(module, momentum)

        return loss

    def sgd_step(self, module, lr):
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        weight_in.sub_(weight_in.grad, alpha=lr)
        weight_out.sub_(weight_out.grad, alpha=lr)

    def subspace_iteration_step(self, module, lr, momentum=0.0):
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        input = self.inputs[module]
        grad_output = self.grad_outputs[module]
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        rank = weight_in.shape[0]

        # Preconditioned low-rank gradient descent
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
            ),
            coefficients=(1.0, -lr),
            num_iters=self.defaults["lookahead_iters"],
            lmbd_in=self.defaults["lmbd_in"],
            lmbd_out=self.defaults["lmbd_out"],
        )
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)

        if momentum > 0.0:
            # Preconditioned low-rank momentum
            # TODO: Add with previous low_rank_sum?
            if (buf_factor_in := pstate_in.get("momentum_factor", None)) is not None \
                    and (buf_factor_out := pstate_out.get("momentum_factor", None)) is not None:
                eye_in = torch.eye(rank).mul(lr * self.defaults["lmbd_in"]).to(weight_in_t)
                eye_out = torch.eye(rank).mul(lr * self.defaults["lmbd_out"]).to(weight_out_t)
                precond_in = safe_inv(weight_out_t.T @ weight_out_t + eye_in) @ weight_out_t.T
                precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T + eye_out)
                weight_in.sub_(
                    (precond_in @ buf_factor_out) @ buf_factor_in,
                    alpha=lr * self.defaults["momentum"]
                )
                weight_out.sub_(
                    buf_factor_out @ (buf_factor_in @ precond_out),
                    alpha=lr * self.defaults["momentum"]
                )

    def subspace_iteration_step_combined(self, module, lr, momentum=0.0):
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        input = self.inputs[module]
        grad_output = self.grad_outputs[module]
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        # Preconditioned low-rank momentum
        if (buf_factor_in := pstate_in.get("momentum_factor", None)) is not None \
                and (buf_factor_out := pstate_out.get("momentum_factor", None)) is not None:
            weight_in_t, weight_out_t = low_rank_sum(
                factors=(
                    (weight_in, weight_out),  # weight = weight_out @ weight_in
                    (input, grad_output.T),  # grad_weight = grad_output^T @ input
                    (buf_factor_in, buf_factor_out),  # buf = buf_factor_in @ buf_factor_out
                ),
                coefficients=(1.0, -lr, -lr * momentum),
                num_iters=self.defaults["lookahead_iters"],
                lmbd_in=self.defaults["lmbd_in"],
                lmbd_out=self.defaults["lmbd_out"],
            )
            weight_in.copy_(weight_in_t)
            weight_out.copy_(weight_out_t)

    def _init_lowrank_momentum_buffers(self, module):
        # Initialize buffers for momentum and other states
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        momentum_rank = weight_in.shape[0]
        res_rank = weight_out.shape[0]
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
        if "momentum_factor" in pstate_in and "momentum_factor" in pstate_out:
            return

        pstate_in["momentum_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in).mul(momentum_rank ** -0.5)
        pstate_out["momentum_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)
        if self.defaults["use_momentum_residual"]:
            pstate_in["momentum_residual_factor"] = torch.randn(res_rank, weight_in.shape[1]).to(weight_in).mul(res_rank ** -0.5)
            pstate_out["momentum_residual_factor"] = torch.zeros(weight_out.shape[0], res_rank).to(weight_out)

    def update_lowrank_momentum(self, module, momentum):
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        input = self.inputs[module]
        grad_output = self.grad_outputs[module]
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]

        # low_rank_momentum <- alpha * low_rank_momentum + grad_weight + residual
        factors = [
            (buf_factor_in, buf_factor_out),
            (input, grad_output.T),
        ]
        coefficients = [momentum, 1.0]

        if self.defaults["use_momentum_residual"]:
            res_factor_in = pstate_in["momentum_residual_factor"]
            res_factor_out = pstate_out["momentum_residual_factor"]
            factors.append((res_factor_in, res_factor_out))
            coefficients.append(1.0)

        buf_factor_in_next, buf_factor_out_next = low_rank_sum(
            factors=factors,
            coefficients=coefficients,
            num_iters=self.defaults["lookahead_iters"],
            lmbd_in=self.defaults["lmbd_in"],
            lmbd_out=self.defaults["lmbd_out"],
        )

        # residual feedback
        if self.defaults["use_momentum_residual"]:
            # residual <- residual + alpha * low_rank_momentum + grad_weight - low_rank_momentum_next
            res_factor_in_next, res_factor_out_next = low_rank_sum(
                factors=[
                    (res_factor_in, res_factor_out),
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (buf_factor_in_next, buf_factor_out_next),
                ],
                coefficients=(1.0, momentum, 1.0, -1.0),
                num_iters=self.defaults["lookahead_iters"],
                lmbd_in=self.defaults["lmbd_in"],
                lmbd_out=self.defaults["lmbd_out"],
            )
            res_factor_in.copy_(res_factor_in_next)
            res_factor_out.copy_(res_factor_out_next)

        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)