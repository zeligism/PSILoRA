# 
# OPLoRA: Optimally-preconditioned LoRA (or OverPowered LoRA, if you want).
# Use it as:
#   >>> GlobalOPLoRAConfig.lookahead_lr = my_lr
#   >>> peft_config = ...
#   >>> peft_config._register_custom_module({nn.Linear: OptimalLoRALinear})
#
import torch
import torch.nn as nn
from dataclasses import dataclass
from peft.tuners.lora import Linear
from oplora.optim_steps import sgd_step
from functools import partial


OPLORA_DTYPE = torch.float32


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
    lookahead_corrected_proj = False
    lookahead_alternating = False
    lookahead_step = partial(sgd_step)  # fn(param, grad, lr) -> next_param


def configure_oplora(peft_config, **oplora_args):
    GlobalOPLoRAConfig.eps_in = oplora_args.get("eps_in", GlobalOPLoRAConfig.eps_in)
    GlobalOPLoRAConfig.eps_out = oplora_args.get("eps_out", GlobalOPLoRAConfig.eps_out)
    GlobalOPLoRAConfig.lookahead_lr = oplora_args.get("lookahead_lr", GlobalOPLoRAConfig.lookahead_lr)
    GlobalOPLoRAConfig.lookahead_iters = oplora_args.get("lookahead_iters", GlobalOPLoRAConfig.lookahead_iters)
    GlobalOPLoRAConfig.lookahead_exact = oplora_args.get("lookahead_exact", GlobalOPLoRAConfig.lookahead_exact)
    GlobalOPLoRAConfig.lookahead_corrected_proj = oplora_args.get("lookahead_corrected_proj", GlobalOPLoRAConfig.lookahead_corrected_proj)
    GlobalOPLoRAConfig.lookahead_alternating = oplora_args.get("lookahead_alternating", GlobalOPLoRAConfig.lookahead_alternating)
    GlobalOPLoRAConfig.lookahead_step = oplora_args.get("lookahead_step", GlobalOPLoRAConfig.lookahead_step)
    peft_config._register_custom_module({nn.Linear: OPLoRALinear})


def configure_oplora_lookahead_step(optim_step, **optim_step_args):
    GlobalOPLoRAConfig.lookahead_step = partial(optim_step, **optim_step_args)


def safe_inv(M, eps=1e-10):
    I = torch.eye(M.shape[0]).to(M)
    try:
        return torch.linalg.inv(M.add(I.mul(eps)))
    except torch._C._LinAlgError:
        return I.mul(1. / eps)

class OPLoRAFunction(torch.autograd.Function):
    """
    This function does a regular LoRA forward pass, but has a special backward.
    The backward automatically precondition the LoRA gradients such that their dynamics
    scale similarly to the gradient the merged layer.
    This method iteratively refine the preconditioner by alternating (lookahead) steps,
    where lookahead_iters=0 just uses the normal preconditioner without lookaheads.
    """
    @staticmethod
    def forward(inputs, weight_in, weight_out, bias,
                eps_in, eps_out, lookahead_lr, lookahead_iters,
                lookahead_exact, lookahead_corrected_proj, lookahead_alternating, lookahead_step):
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
            eps_in, eps_out, lookahead_lr, lookahead_iters, \
            lookahead_exact, lookahead_corrected_proj, lookahead_alternating, lookahead_step = args
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inputs, weight_in, weight_out, bias)
        ctx.eps_in, ctx.eps_out = eps_in, eps_out
        ctx.lookahead_lr, ctx.lookahead_iters, ctx.lookahead_exact, ctx.lookahead_corrected_proj, ctx.lookahead_alternating, ctx.lookahead_step =\
            lookahead_lr, lookahead_iters, lookahead_exact, lookahead_corrected_proj, lookahead_alternating, lookahead_step

    @torch.autograd.function.once_differentiable
    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return 12 * (None,)  # TODO: get num of args of forward programmatically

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
        # grad_weight = grad_output.T @ inputs  # XXX: we explicitly recompute all instances of grad_weight to reduce memory
        if ctx.needs_input_grad[1]:
            grad_weight_in = (grad_output @ weight_out).T @ inputs
        if ctx.needs_input_grad[2]:
            grad_weight_out = grad_output.T @ (inputs @ weight_in.T)
        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # iterative refinement of preconditioners
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
            weight_in_0 = weight_in.clone()
            weight_out_0 = weight_out.clone()
            weight_in_t = weight_in
            weight_out_t = weight_out
            for _ in range(ctx.lookahead_iters + 1):
                if ctx.lookahead_alternating:
                    # ---------- Weight in ---------- #
                    precond_in = safe_inv(weight_out_t.T @ weight_out_t, eps=ctx.eps_in) @ weight_out_t.T
                    grad_weight_in = (precond_in @ grad_output.T) @ inputs
                    if ctx.lookahead_corrected_proj:
                        precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T, eps=ctx.eps_out)
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                    if ctx.lookahead_exact:
                        # grad_weight_in += weight_in.sub((precond_in @ weight_out) @ weight_in).div(ctx.lookahead_lr)
                        weight_in.copy_((precond_in @ weight_out_0) @ weight_in_0)
                    weight_in_t = ctx.lookahead_step(weight_in, grad_weight_in, lr=ctx.lookahead_lr)
                    # ---------- Weight out ---------- #
                    precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T, eps=ctx.eps_out)
                    grad_weight_out = grad_output.T @ (inputs @ precond_out)
                    if ctx.lookahead_corrected_proj:
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    if ctx.lookahead_exact:
                        # grad_weight_out += weight_out.sub(weight_out @ (weight_in @ precond_out)).div(ctx.lookahead_lr)
                        weight_out.copy_(weight_out_0 @ (weight_in_0 @ precond_out))
                    weight_out_t = ctx.lookahead_step(weight_out, grad_weight_out, lr=ctx.lookahead_lr)
                else:
                    # Estimate preconditioned grads of LoRA layers
                    precond_in = safe_inv(weight_out_t.T @ weight_out_t, eps=ctx.eps_in) @ weight_out_t.T
                    precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T, eps=ctx.eps_out)
                    grad_weight_in = (precond_in @ grad_output.T) @ inputs
                    grad_weight_out = grad_output.T @ (inputs @ precond_out)
                    if ctx.lookahead_corrected_proj:
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    # Lookahead next iterate based on current grad to refine the preconditioners
                    if ctx.lookahead_exact:
                        # grad_weight_in += weight_in.sub((precond_in @ weight_out) @ weight_in).div(ctx.lookahead_lr)
                        # grad_weight_out += weight_out.sub(weight_out @ (weight_in @ precond_out)).div(ctx.lookahead_lr)
                          # XXX
                        proj_in = safe_inv(weight_out_t.T @ weight_out_t, eps=1e-5) @ (weight_out_t.T @ weight_out_0)
                        proj_out = (weight_in_0 @ weight_in_t.T) @ safe_inv(weight_in_t @ weight_in_t.T, eps=1e-5)
                        weight_in.copy_(proj_in @ weight_in_0)
                        weight_out.copy_(weight_out_0 @ proj_out)
                    weight_in_t = ctx.lookahead_step(weight_in, grad_weight_in, lr=ctx.lookahead_lr)
                    weight_out_t = ctx.lookahead_step(weight_out, grad_weight_out, lr=ctx.lookahead_lr)

        # Return to original dtypes
        weight_in = weight_in.to(weight_in_dtype)
        weight_out = weight_out.to(weight_out_dtype)
        inputs = inputs.to(inputs_dtype)
        grad_output = grad_output.to(grad_output_dtype)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None, None, None, None, None, None, None, None


# Define the above as a python function with defaults
def linear_oplora(
        input,
        weight_in,
        weight_out,
        bias=None,
        eps_in=GlobalOPLoRAConfig.eps_in,
        eps_out=GlobalOPLoRAConfig.eps_out,
        lookahead_lr=GlobalOPLoRAConfig.lookahead_lr,
        lookahead_iters=GlobalOPLoRAConfig.lookahead_iters,
        lookahead_exact=GlobalOPLoRAConfig.lookahead_exact,
        lookahead_corrected_proj=GlobalOPLoRAConfig.lookahead_corrected_proj,
        lookahead_alternating=GlobalOPLoRAConfig.lookahead_alternating,
        lookahead_step=GlobalOPLoRAConfig.lookahead_step,
        ):
    return OPLoRAFunction.apply(
        input,
        weight_in,
        weight_out,
        bias,
        eps_in,
        eps_out,
        lookahead_lr,
        lookahead_iters,
        lookahead_exact,
        lookahead_corrected_proj,
        lookahead_alternating,
        lookahead_step
    )


class OPLoRALinear(Linear, nn.Module):
    """
    Mostly a reimplementation of peft.tuners.lora.LoRALinear.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eps_in = kwargs.get('eps_in', GlobalOPLoRAConfig.eps_in)
        self.eps_out = kwargs.get('eps_out', GlobalOPLoRAConfig.eps_out)
        self.lookahead_lr = kwargs.get('lookahead_lr', GlobalOPLoRAConfig.lookahead_lr)
        self.lookahead_iters = kwargs.get('lookahead_iters', GlobalOPLoRAConfig.lookahead_iters)
        self.lookahead_exact = kwargs.get('lookahead_exact', GlobalOPLoRAConfig.lookahead_exact)
        self.lookahead_corrected_proj = kwargs.get('lookahead_corrected_proj', GlobalOPLoRAConfig.lookahead_corrected_proj)
        self.lookaehad_alternating = kwargs.get('lookaehad_alternating', GlobalOPLoRAConfig.lookaehad_alternating)
        # self.lookahead_step = kwargs.get('lookahead_step', GlobalOPLoRAConfig.lookahead_step)

    def forward(self, x, *args, **kwargs):
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif adapter_names is not None:
            result = self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            torch_result_dtype = result.dtype
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A.keys():
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(lora_A.weight.dtype)

                if not self.use_dora[active_adapter]:
                    # --- Here, we use our OPLoRA function --- #
                    # result = result + lora_B(lora_A(dropout(x))) * scaling
                    result = result + linear_oplora(
                        x,
                        lora_A.weight,
                        lora_B.weight,
                        bias=None,
                        eps_in=self.eps_in,
                        eps_out=self.eps_out,
                        lookahead_lr=self.lookahead_lr,
                        lookahead_iters=self.lookahead_iters,
                        lookahead_exact=self.lookahead_exact,
                        lookahead_corrected_proj=self.lookahead_corrected_proj,
                        lookaehad_alternating=self.lookaehad_alternating,
                        lookahead_step=GlobalOPLoRAConfig.lookahead_step  # XXX
                    )
                    # ------------------------------------ #
                else:
                    if isinstance(dropout, nn.Identity) or not self.training:
                        base_result = result
                    else:
                        x = dropout(x)
                        base_result = None

                    result = result + self.lora_magnitude_vector[active_adapter](
                        x,
                        lora_A=lora_A,
                        lora_B=lora_B,
                        scaling=scaling,
                        base_layer=self.get_base_layer(),
                        base_result=base_result,
                    )

            result = result.to(torch_result_dtype)

        return result
