import logging
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim

from .utils import safe_inv, low_rank_sum

logger = logging.getLogger(__name__)
logger.level = logging.DEBUG

COMBINED_SUBSPACE_ITERATION = True
MOMENTUM_RANK_MULTIPLIER = 1.0


# TODO: handle bias
class OPLoraOptimizer(optim.Optimizer):
    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 0,
        lmbd: float = 1e-2,
        lmbd_momentum: float | None = None,
        momentum: float = 0.0,
        use_momentum_residual: bool = False,
        momentum_rank_multiplier: float = MOMENTUM_RANK_MULTIPLIER,
        start_turn: str = "in",
    ) -> None:
        self.model = model
        if lmbd_momentum is None:
            lmbd_momentum = lmbd
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            lmbd=lmbd,
            lmbd_momentum=lmbd_momentum,
            momentum=momentum,
            use_momentum_residual=use_momentum_residual,
            momentum_rank_multiplier=momentum_rank_multiplier,
            start_turn=start_turn,
        )
        super().__init__(self.model.parameters(), defaults)
        # sanity checks
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert lmbd >= 0.0
        self.lora_modules = {}
        self.other_parameters = {}
        self.inputs = {}
        self.grad_outputs = {}
        self.is_stale_grad_outputs = defaultdict(lambda: True)
        self._init()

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
        """
        Save the input to the module for later use in the optimizer step.
        Whenever an input is passed in grad mode, we save it and mark the grad output as stale.
        """
        if torch.is_grad_enabled():
            self.inputs[module] = input[0].clone().detach()
            self.is_stale_grad_outputs[module] = True

    def _save_grad_output(self, module, grad_input, grad_output):
        """
        Save the gradient output to the module for later use in the optimizer step.
        grad_output becomes stale when a new input is saved.
        """
        if self.is_stale_grad_outputs[module]:
            self.grad_outputs[module] = grad_output[0].clone().detach()
            self.is_stale_grad_outputs[module] = False

    def _init(self):
        other_parameters_set = set(self.model.parameters())
        for name, module in self.model.named_modules():
            name = "self" + (f".{name}" if name != "" else "")
            if OPLoraOptimizer._is_lora_module(module):
                logger.info(f"Found LoRA module: {name}")
                # Register hooks to save inputs and gradients
                self.lora_modules[name] = module
                module.register_forward_pre_hook(self._save_input)
                module.register_full_backward_hook(self._save_grad_output)
                # Remove from other parameters
                other_parameters_set -= set(OPLoraOptimizer.get_weights(module))
                self._init_lowrank_momentum_buffers(module)
            else:
                logger.info(f"Skipping non-LoRA module: {name}")

        for name, param in self.model.named_parameters():
            if param in other_parameters_set:
                self.other_parameters[name] = param

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        momentum = group.get("momentum", 0.0)
        lr = group["lr"]

        # OPLoRA + momentum step
        for name, module in self.lora_modules.items():
            # Get the inputs and gradients for the module
            input = self.inputs.get(module, None)
            grad_output = self.grad_outputs.get(module, None)

            if input is None or grad_output is None:
                logger.warning(f"Running vanilla SGD step on {name} since one of inputs or gradients are missing.")
                self.vanilla_step(module, lr)
            else:
                if COMBINED_SUBSPACE_ITERATION:
                    self.subspace_iteration_step_combined(module, lr, momentum=momentum)
                else:
                    self.subspace_iteration_step(module, lr, momentum=momentum)
                self.update_lowrank_momentum(module, momentum)

        # SGD + momentum step for other parameters
        dampening = 0.0
        for name, param in self.other_parameters.items():
            pstate = self.state[param]
            if param.grad is None:
                continue
            if "momentum_buffer" not in pstate:
                pstate["momentum_buffer"] = param.grad.clone().detach()
            else:
                pstate["momentum_buffer"].mul_(momentum).add_(param.grad, alpha=1.0 - dampening)
            param.sub_(pstate["momentum_buffer"], alpha=lr)

        return loss

    def vanilla_step(self, module, lr):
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
        pstate_in["prev"] = weight_in.clone().detach()
        pstate_out["prev"] = weight_out.clone().detach()

        # Preconditioned low-rank gradient descent
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
            ),
            coefficients=(1.0, -lr),
            num_iters=self.defaults["lookahead_iters"],
            lmbd=self.defaults["lmbd"],
        )
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)

        if momentum > 0.0:
            # Preconditioned low-rank momentum
            if (buf_factor_in := pstate_in.get("momentum_factor", None)) is not None \
                    and (buf_factor_out := pstate_out.get("momentum_factor", None)) is not None:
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

    def subspace_iteration_step_combined(self, module, lr, momentum=0.0):
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        input = self.inputs[module]
        grad_output = self.grad_outputs[module]
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]
        pstate_in["prev"] = weight_in.clone().detach()
        pstate_out["prev"] = weight_out.clone().detach()

        # Preconditioned low-rank momentum
        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
                (buf_factor_in, buf_factor_out),  # buf = buf_factor_in @ buf_factor_out
            ),
            coefficients=(1.0, -lr, -lr * momentum),
            num_iters=self.defaults["lookahead_iters"],
            lmbd=self.defaults["lmbd"],
        )
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)

    def _init_lowrank_momentum_buffers(self, module):
        # Initialize buffers for momentum and other states
        weight_in, weight_out = OPLoraOptimizer.get_weights(module)
        momentum_rank = round(weight_in.shape[0] * self.defaults["momentum_rank_multiplier"])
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
            lmbd=self.defaults["lmbd_momentum"],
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
                lmbd=self.defaults["lmbd_momentum"],
            )
            res_factor_in.copy_(res_factor_in_next)
            res_factor_out.copy_(res_factor_out_next)

        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)