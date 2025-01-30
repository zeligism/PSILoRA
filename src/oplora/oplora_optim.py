# 
# OPLoRA: Optimally-precondition LoRA (or OverPowered LoRA, if you want).
# Use it as:
#   >>> GlobalOPLoRAConfig.lookahead_lr = my_lr
#   >>> peft_config = ...
#   >>> peft_config._register_custom_module({nn.Linear: OptimalLoRALinear})
#
import torch
import torch.nn as nn
from dataclasses import dataclass
from peft.tuners.lora import Linear


OPLORA_DTYPE = torch.float64


@dataclass
class GlobalOPLoRAConfig:
    """
    NOTE: User should at least override `lookahead_lr` in their training script.
    """
    eps_in = 1e-5
    eps_out = 1e-5
    lookahead_lr = 0.1
    lookahead_iters = 5
    lookahead_exact = False


class OPLoRAOptimizer(torch.optim.Optimizer):
    def __init__(self, params, defaults):
        defaults.setdefault('eps_in', GlobalOPLoRAConfig.eps_in)
        defaults.setdefault('eps_out', GlobalOPLoRAConfig.eps_out)
        defaults.setdefault('lookahead_lr', GlobalOPLoRAConfig.lookahead_lr)
        defaults.setdefault('lookahead_iters', GlobalOPLoRAConfig.lookahead_iters)
        defaults.setdefault('lookahead_exact', GlobalOPLoRAConfig.lookahead_exact)
        super().__init__(params, defaults)

    def step(self, closure = None) -> None:
        step_val = super().step(closure)
        return step_val


class OPLoRAFunction(torch.autograd.Function):
    """
    This function does a regular LoRA forward pass, but has a special backward.
    The backward automatically precondition the LoRA gradients such that their dynamics
    scale similarly to the gradient the merged layer.
    This method iteratively refine the preconditioner by alternating (lookahead) steps,
    where lookahead_iters=0 just uses the normal preconditioner without lookaheads.
    """
    @staticmethod
    def forward(inputs, weight_in, weight_out, bias, eps_in, eps_out, lookahead_lr, lookahead_iters, lookahead_exact):
        input_shape = inputs.shape
        inputs = inputs.view(-1, input_shape[-1])
        output = (inputs @ weight_in.T) @ weight_out.T
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        output = output.view(*input_shape[:-1], -1)
        return output

    @staticmethod
    def setup_context(ctx, args, output):
        inputs, weight_in, weight_out, bias, \
            eps_in, eps_out, lookahead_lr, lookahead_iters, lookahead_exact = args
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inputs, weight_in, weight_out, bias)
        ctx.eps_in, ctx.eps_out = eps_in, eps_out
        ctx.lookahead_lr, ctx.lookahead_iters, ctx.lookahead_exact = lookahead_lr, lookahead_iters, lookahead_exact

    @torch.autograd.function.once_differentiable
    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return 9 * (None,)  # TODO: get num of args of forward programmatically

        inputs, weight_in, weight_out, bias = ctx.saved_tensors
        grad_input = grad_weight_in = grad_weight_out = grad_bias = None

        inputs_shape, inputs_dtype = inputs.shape, inputs.dtype
        grad_output_shape, grad_output_dtype = grad_output.shape, grad_output.dtype
        weight_in_dtype = weight_in.dtype
        weight_out_dtype = weight_out.dtype

        inputs = inputs.view(-1, inputs_shape[-1])
        grad_output = grad_output.view(-1, grad_output_shape[-1])

        if OPLORA_DTYPE:
            # Ue higher precision for more accurate preconditioning
            inputs = inputs.to(OPLORA_DTYPE)
            grad_output = grad_output.to(OPLORA_DTYPE)
            weight_in = weight_in.to(OPLORA_DTYPE)
            weight_out = weight_out.to(OPLORA_DTYPE)
        else:
            # Use parameters precision
            param_dtype = weight_in_dtype
            inputs = inputs.to(param_dtype)
            grad_output = grad_output.to(param_dtype)

        if ctx.needs_input_grad[0]:
            grad_input = (grad_output.to(weight_out) @ weight_out) @ weight_in
            grad_input = grad_input.view(*inputs_shape[:-1], -1).to(grad_output_dtype)
        # grad_weight = grad_output.T @ inputs  # we explicitly compute all instances of grad_weight to reduce memory
        if ctx.needs_input_grad[1]:
            grad_weight_in = (grad_output @ weight_out).T @ inputs
        if ctx.needs_input_grad[2]:
            grad_weight_out = grad_output.T @ (inputs @ weight_in.T)
        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # TODO
        # ctx.eps_in = ctx.eps_out = (grad_output @ grad_output.T @ inputs @ inputs.T).trace().sqrt().item()  # XXX

        # iterative preconditioning
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
            eps_eye_in = torch.eye(weight_in.shape[0]).mul(ctx.eps_in).to(weight_in)
            eps_eye_out = torch.eye(weight_in.shape[0]).mul(ctx.eps_out).to(weight_in)
            weight_in_t = weight_in
            weight_out_t = weight_out
            for _ in range(ctx.lookahead_iters + 1):
                precond_in = torch.linalg.inv(weight_out_t.T @ weight_out_t + eps_eye_in) @ weight_out_t.T
                precond_out = weight_in_t.T @ torch.linalg.inv(weight_in_t @ weight_in_t.T + eps_eye_out)
                grad_weight_in = (precond_in @ grad_output.T) @ inputs
                grad_weight_out = grad_output.T @ (inputs @ precond_out)
                if ctx.lookahead_exact:
                    weight_in_t = ((precond_in @ weight_out) @ weight_in).sub(grad_weight_in, alpha=ctx.lookahead_lr)
                    weight_out_t = (weight_out @ (weight_in @ precond_out)).sub(grad_weight_out, alpha=ctx.lookahead_lr)
                else:
                    weight_in_t = weight_in.sub(grad_weight_in, alpha=ctx.lookahead_lr)
                    weight_out_t = weight_out.sub(grad_weight_out, alpha=ctx.lookahead_lr)

        # Return to original dtypes
        weight_in = weight_in.to(weight_in_dtype)
        weight_out = weight_out.to(weight_out_dtype)
        inputs = inputs.to(inputs_dtype)
        grad_output = grad_output.to(grad_output_dtype)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None, None, None, None, None


