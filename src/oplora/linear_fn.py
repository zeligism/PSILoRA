import torch
from oplora import OPLoRAConfig, OPLORA_DTYPE
from oplora.utils import safe_inv

MOMENTUM_PROJ = False  # does not seem to be necessary in practice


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
        # if ctx.needs_input_grad[1]:
        #     grad_weight_in = (grad_output @ weight_out).T @ inputs
        # if ctx.needs_input_grad[2]:
        #     grad_weight_out = grad_output.T @ (inputs @ weight_in.T)
        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # iterative refinement of preconditioners
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
            grad_weight_in = grad_weight_out = None
            weight_in_t = weight_in
            weight_in_wd = weight_in
            weight_out_t = weight_out
            weight_out_wd = weight_out
            eye = torch.eye(weight_in.shape[0]).to(weight_in)
            oplora_cfg = ctx.oplora_config
            # Let W = UV^T
            # lr_W := lookahead_lr is equivalent to full matrix lr training
            # eps_in/eps_V is equivalent to lr_W / lr_V, where lr_V is the lr of V steps (and similarly for U).
            # Setting eps_V = lr_W is the most aggressive since lr_V are implicitly equal to 1.
            # When eps_V is very large, then it can be understood that lr_W^-1 = weight_decay,
            # so that eps_V = weight_decay * lr_V for a first-order approximation (exact expression in paper).

            # TODO: fix step_fn name and signature? (it returns an improved version of the gradient based on the optimizer)
            # TODO: set oplora_cfg.lookahead_lr = actual lr
            # TODO: try decreasing eps with lr, so that eps = wd * lr

            for _ in range(oplora_cfg.lookahead_iters + 1):
                if oplora_cfg.alternating:
                    # ---------- Weight in ---------- #
                    scale_out = safe_inv(weight_out_t.T @ weight_out_t + eye.mul(oplora_cfg.eps_out))
                    precond_in = scale_out @ weight_out_t.T
                    precond_grad_output_T = precond_in @ grad_output.T
                    grad_weight_in = precond_grad_output_T @ inputs
                    if oplora_cfg.corrected_proj and grad_weight_out is not None:
                        # Note 'precond_input' is defined before 'grad_weight_out'
                        grad_weight_in_out = precond_grad_output_T @ precond_input
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                    if oplora_cfg.full_proj:
                        crosscov_out = weight_out_t.T @ weight_out + eye.mul(oplora_cfg.eps_in)
                        weight_in_wd = (scale_out @ crosscov_out) @ weight_in
                    step_weight_in = oplora_cfg.step_fn(weight_in, grad_weight_in, ("in", precond_in, weight_out))
                    weight_in_t = weight_in_wd.sub(step_weight_in, alpha=oplora_cfg.lookahead_lr)
                    # ---------- Weight out ---------- #
                    scale_in = safe_inv(weight_in_t @ weight_in_t.T + eye.mul(oplora_cfg.eps_out))
                    precond_out = weight_in_t.T @ scale_in
                    precond_input = inputs @ precond_out
                    grad_weight_out = grad_output.T @ precond_input
                    if oplora_cfg.corrected_proj:
                        grad_weight_in_out = precond_grad_output_T @ precond_input
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    if oplora_cfg.full_proj:
                        crosscov_in = weight_in @ weight_in_t.T + eye.mul(oplora_cfg.eps_out)
                        weight_out_wd = weight_out @ (crosscov_in @ scale_in)
                    step_weight_out = oplora_cfg.step_fn(weight_out, grad_weight_out, ("out", precond_out, weight_in))
                    weight_out_t = weight_out_wd.sub(step_weight_out, alpha=oplora_cfg.lookahead_lr)
                else:
                    # Estimate preconditioned grads of LoRA layers
                    scale_in = safe_inv(weight_in_t @ weight_in_t.T + eye.mul(oplora_cfg.eps_out))
                    scale_out = safe_inv(weight_out_t.T @ weight_out_t + eye.mul(oplora_cfg.eps_out))
                    precond_in = scale_out @ weight_out_t.T
                    precond_out = weight_in_t.T @ scale_in
                    grad_weight_in = (precond_in @ grad_output.T) @ inputs
                    grad_weight_out = grad_output.T @ (inputs @ precond_out)
                    if oplora_cfg.corrected_proj:
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    if oplora_cfg.full_proj:
                        crosscov_in = weight_in @ weight_in_t.T + eye.mul(oplora_cfg.eps_out)
                        crosscov_out = weight_out_t.T @ weight_out + eye.mul(oplora_cfg.eps_in)
                        weight_in_wd = (scale_out @ crosscov_out) @ weight_in
                        weight_out_wd = weight_out @ (crosscov_in @ scale_in)
                    # Lookahead next iterate based on current grad to refine the preconditioners
                    step_weight_in = oplora_cfg.step_fn(weight_in, grad_weight_in, ("in", precond_in, weight_out))
                    weight_in_t = weight_in_wd.sub(step_weight_in, alpha=oplora_cfg.lookahead_lr)
                    step_weight_out = oplora_cfg.step_fn(weight_out, grad_weight_out, ("out", precond_out, weight_in))
                    weight_out_t = weight_out_wd.sub(step_weight_out, alpha=oplora_cfg.lookahead_lr)

        # Apply proj to momentum buffer (in place)
        if MOMENTUM_PROJ:
            oplora_cfg.step_fn(weight_out, grad_weight_out, ("in", precond_in, weight_out), save_proj_momentum=True)
            oplora_cfg.step_fn(weight_out, grad_weight_out, ("out", precond_out, weight_in), save_proj_momentum=True)

        # Apply full_proj / weight decay to weights (in place)
        if oplora_cfg.full_proj:
            # XXX: it's a really bad idea to edit weights in place inside a backward function, but this is a temporary hack
            weight_in.copy_(weight_in_wd)
            weight_out.copy_(weight_out_wd)

        # The following is a reference implementation for inverse-free weight decay
        # if INVERSE_FREE_WD and oplora_cfg.eps_in >= 1 and oplora_cfg.eps_out >= 1:
        #     decay_in = (weight_out_t.T @ weight_out_t.sub(weight_out)) @ weight_in
        #     decay_out = weight_out @ (weight_in_t.sub(weight_in) @ weight_in_t.T)
        #     weight_in_wd = weight_in.sub(decay_in, alpha=1. / oplora_cfg.eps_in)
        #     weight_out_wd = weight_out.sub(decay_out, alpha=1. / oplora_cfg.eps_out)

        # Return to original dtypes
        weight_in = weight_in.to(weight_in_dtype)
        weight_out = weight_out.to(weight_out_dtype)
        inputs = inputs.to(inputs_dtype)
        grad_output = grad_output.to(grad_output_dtype)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None


def oplora_linear(input, weight_in, weight_out, bias=None, oplora_config=OPLoRAConfig()):
    return OPLoRALinearFunction.apply(input, weight_in, weight_out, bias, oplora_config)
