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


def configure_oplora(peft_config, **oplora_args):
    GlobalOPLoRAConfig.eps_in = oplora_args.get("eps_in", GlobalOPLoRAConfig.eps_in)
    GlobalOPLoRAConfig.eps_out = oplora_args.get("eps_out", GlobalOPLoRAConfig.eps_out)
    GlobalOPLoRAConfig.lookahead_lr = oplora_args.get("lookahead_lr", GlobalOPLoRAConfig.lookahead_lr)
    GlobalOPLoRAConfig.lookahead_iters = oplora_args.get("lookahead_iters", GlobalOPLoRAConfig.lookahead_iters)
    GlobalOPLoRAConfig.lookahead_exact = oplora_args.get("lookahead_exact", GlobalOPLoRAConfig.lookahead_exact)
    peft_config._register_custom_module({nn.Linear: OPLoRALinear})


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


class OPLoRAFunction(torch.autograd.Function):
    """
    This function does a regular LoRA forward pass, but has a special backward.
    The backward automatically precondition the LoRA gradients such that their dynamics
    scale similarly to the gradient the merged layer.
    This method iteratively refine the preconditioner by alternating (lookahead) steps,
    where lookahead_iters=0 just uses the normal preconditioner without lookaheads.
    """
    @staticmethod
    def forward(input, weight_in, weight_out, bias, eps_in, eps_out, lookahead_lr, lookahead_iters, lookahead_exact):
        input_shape = input.shape
        input = input.view(-1, input_shape[-1])
        output = (input @ weight_in.T) @ weight_out.T
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        output = output.view(*input_shape[:-1], -1)
        return output

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight_in, weight_out, bias, \
            eps_in, eps_out, lookahead_lr, lookahead_iters, lookahead_exact = inputs
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(input, weight_in, weight_out, bias)
        ctx.eps_in, ctx.eps_out = eps_in, eps_out
        ctx.lookahead_lr, ctx.lookahead_iters, ctx.lookahead_exact = lookahead_lr, lookahead_iters, lookahead_exact

    @torch.autograd.function.once_differentiable
    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return 9 * (None,)  # TODO: get num of args of forward programmatically

        input, weight_in, weight_out, bias = ctx.saved_tensors
        grad_input = grad_weight_in = grad_weight_out = grad_bias = None

        param_dtype = weight_in.dtype
        grad_output_shape, grad_output_dtype = grad_output.shape, grad_output.dtype
        input_shape, input_dtype = input.shape, input.dtype

        grad_output = grad_output.view(-1, grad_output_shape[-1]).to(param_dtype)
        input = input.view(-1, input_shape[-1]).to(param_dtype)

        if ctx.needs_input_grad[0]:
            grad_input = (grad_output.to(weight_out) @ weight_out) @ weight_in
            grad_input = grad_input.view(*input_shape[:-1], -1).to(grad_output_dtype)
        # grad_weight = grad_output.T @ input  # we explicitly compute all instances of grad_weight to reduce memory
        if ctx.needs_input_grad[1]:
            grad_weight_in = (grad_output @ weight_out).T @ input
        if ctx.needs_input_grad[2]:
            grad_weight_out = grad_output.T @ (input @ weight_in.T)
        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # iterative preconditioning
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
            eps_eye_in = torch.eye(weight_in.shape[0]).mul(ctx.eps_in).to(weight_in)
            eps_eye_out = torch.eye(weight_in.shape[0]).mul(ctx.eps_out).to(weight_in)
            weight_in_t = weight_in
            weight_out_t = weight_out
            for _ in range(ctx.lookahead_iters + 1):
                precond_in = torch.linalg.inv(weight_out_t.T @ weight_out_t + eps_eye_in) @ weight_out_t.T
                precond_out = weight_in_t.T @ torch.linalg.inv(weight_in_t @ weight_in_t.T + eps_eye_out)
                grad_weight_in = (precond_in @ grad_output.T) @ input
                grad_weight_out = grad_output.T @ (input @ precond_out)
                if ctx.lookahead_exact:
                    weight_in_t = ((precond_in @ weight_out) @ weight_in).sub(grad_weight_in, alpha=ctx.lookahead_lr)
                    weight_out_t = (weight_out @ (weight_in @ precond_out)).sub(grad_weight_out, alpha=ctx.lookahead_lr)
                else:
                    weight_in_t = weight_in.sub(grad_weight_in, alpha=ctx.lookahead_lr)
                    weight_out_t = weight_out.sub(grad_weight_out, alpha=ctx.lookahead_lr)

        # TODO: is this needed?
        input = input.to(input_dtype)
        grad_output = grad_output.to(grad_output_dtype)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None, None, None, None, None


# Define the above as a python function with defaults
def linear_oplora(
        input,
        weight_in,
        weight_out,
        bias=None,
        eps_in=1e-5,
        eps_out=1e-5,
        lookahead_lr=1.0,
        lookahead_iters=5,
        lookahead_exact=False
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
        lookahead_exact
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
                        lookahead_exact=self.lookahead_exact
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
