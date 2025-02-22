import torch
from oplora import OPLoRAConfig
from oplora.utils import safe_inv

OPLORA_DTYPE = torch.float32


class OPLoRALinearFunction(torch.autograd.Function):
    """
    This function does a regular LoRA forward pass, but has a special backward.
    The backward automatically precondition the LoRA gradients such that their dynamics
    scale similarly to the gradient the merged layer.
    This method iteratively refine the preconditioner by alternating (lookahead) steps,
    where lookahead_iters=0 just uses the normal preconditioner without lookaheads.
    """
    @staticmethod
    def forward(inputs, weight_in, weight_out, bias, oplora_config):
        input_shape = inputs.shape
        inputs = inputs.view(-1, input_shape[-1])
        output = (inputs @ weight_in.T) @ weight_out.T
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
        output = output.view(*input_shape[:-1], -1)
        return output

    @staticmethod
    def setup_context(ctx, args, output):
        inputs, weight_in, weight_out, bias, oplora_config = args
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(inputs, weight_in, weight_out, bias)
        ctx.oplora_config = oplora_config

    @torch.autograd.function.once_differentiable
    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return 5 * (None,)  # TODO: get num of args of forward programmatically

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
            oplora_cfg = ctx.oplora_config
            for _ in range(oplora_cfg.lookahead_iters + 1):
                if oplora_cfg.alternating:
                    # ---------- Weight in ---------- #
                    precond_in = safe_inv(weight_out_t.T @ weight_out_t, eps=oplora_cfg.eps_in) @ weight_out_t.T
                    grad_weight_in = (precond_in @ grad_output.T) @ inputs
                    if oplora_cfg.corrected_proj:
                        precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T, eps=oplora_cfg.eps_out)
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                    if oplora_cfg.full_proj:
                        # grad_weight_in += weight_in.sub((precond_in @ weight_out) @ weight_in).div(oplora_cfg.lookahead_lr)
                        weight_in.copy_((precond_in @ weight_out_0) @ weight_in_0)
                    weight_in_t = oplora_cfg.step_fn(weight_in, grad_weight_in, lr=oplora_cfg.lookahead_lr)
                    # ---------- Weight out ---------- #
                    precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T, eps=oplora_cfg.eps_out)
                    grad_weight_out = grad_output.T @ (inputs @ precond_out)
                    if oplora_cfg.corrected_proj:
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    if oplora_cfg.full_proj:
                        # grad_weight_out += weight_out.sub(weight_out @ (weight_in @ precond_out)).div(oplora_cfg.lookahead_lr)
                        weight_out.copy_(weight_out_0 @ (weight_in_0 @ precond_out))
                    weight_out_t = oplora_cfg.step_fn(weight_out, grad_weight_out, lr=oplora_cfg.lookahead_lr)
                else:
                    # Estimate preconditioned grads of LoRA layers
                    precond_in = safe_inv(weight_out_t.T @ weight_out_t, eps=oplora_cfg.eps_in) @ weight_out_t.T
                    precond_out = weight_in_t.T @ safe_inv(weight_in_t @ weight_in_t.T, eps=oplora_cfg.eps_out)
                    grad_weight_in = (precond_in @ grad_output.T) @ inputs
                    grad_weight_out = grad_output.T @ (inputs @ precond_out)
                    if oplora_cfg.corrected_proj:
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    # Lookahead next iterate based on current grad to refine the preconditioners
                    if oplora_cfg.full_proj:
                        # grad_weight_in += weight_in.sub((precond_in @ weight_out) @ weight_in).div(oplora_cfg.lookahead_lr)
                        # grad_weight_out += weight_out.sub(weight_out @ (weight_in @ precond_out)).div(oplora_cfg.lookahead_lr)
                          # XXX
                        proj_in = safe_inv(weight_out_t.T @ weight_out_t, eps=1e-5) @ (weight_out_t.T @ weight_out_0)
                        proj_out = (weight_in_0 @ weight_in_t.T) @ safe_inv(weight_in_t @ weight_in_t.T, eps=1e-5)
                        weight_in.copy_(proj_in @ weight_in_0)
                        weight_out.copy_(weight_out_0 @ proj_out)
                    weight_in_t = oplora_cfg.step_fn(weight_in, grad_weight_in, lr=oplora_cfg.lookahead_lr)
                    weight_out_t = oplora_cfg.step_fn(weight_out, grad_weight_out, lr=oplora_cfg.lookahead_lr)

        # Return to original dtypes
        weight_in = weight_in.to(weight_in_dtype)
        weight_out = weight_out.to(weight_out_dtype)
        inputs = inputs.to(inputs_dtype)
        grad_output = grad_output.to(grad_output_dtype)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None


def oplora_linear(input, weight_in, weight_out, bias=None, oplora_config=OPLoRAConfig()):
    return OPLoRALinearFunction.apply(input, weight_in, weight_out, bias, oplora_config)
