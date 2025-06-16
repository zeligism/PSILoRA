import torch
from . import OPLoRAConfig, OPLORA_DTYPE
from .utils import safe_inv, symmetric_matrix_inv, symmetric_matrix_sqrt, symmetric_matrix_inv_sqrt

MOMENTUM_PROJ = True  # Theoretically speaking, True is correct
# DEBUG_MODE = "full_momentum"
DEBUG_MODE = "svd"
# DEBUG_MODE = "test2"
# DEBUG_MODE = None

ALPHA = 0.75  # if not None, set momentum to 1e-8

# The following is a reference implementation for inverse-free weight decay
# if INVERSE_FREE_WD and oplora_cfg.eps_in >= 1 and oplora_cfg.eps_out >= 1:
#     decay_in = (weight_out_t.T @ weight_out_t.sub(weight_out)) @ weight_in
#     decay_out = weight_out @ (weight_in_t.sub(weight_in) @ weight_in_t.T)
#     weight_in_wd = weight_in.sub(decay_in, alpha=1. / oplora_cfg.eps_in)
#     weight_out_wd = weight_out.sub(decay_out, alpha=1. / oplora_cfg.eps_out)


class OPLoRALinearFunction(torch.autograd.Function):
    """
    This function does a regular LoRA forward pass, but has a special backward.
    The backward automatically precondition the LoRA gradients such that their dynamics
    scale similarly to the gradient the merged layer.
    This method iteratively refine the preconditioner by alternating (lookahead) steps,
    where lookahead_iters=0 just uses the normal preconditioner without lookaheads.

    Let W = UV^T
    lr_W is the full matrix lr.
    eps_in, or eps_V, is equivalent to lr_W / lr_V, where lr_V is the lr of V (and similarly for U).
    Setting eps_V^-1 = lr_V is the most aggressive since lr_W is implicitly equal to 1.
    When eps_V is very large (lr_V is small), then it can be understood that lr_W^-1 = weight_decay,
    so eps_V^-1 = weight_decay * lr_V for a first-order approximation (exact expression in paper).

    Grad equations for reference:
    >> grad_weight = grad_output.T @ inputs
    >> grad_weight_in = (grad_output @ weight_out).T @ inputs
    >> grad_weight_out = grad_output.T @ (inputs @ weight_in.T)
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
            # Use higher precision for more accurate preconditioning
            inputs = inputs.to(OPLORA_DTYPE)
            grad_output = grad_output.to(OPLORA_DTYPE)
            weight_in = weight_in.to(OPLORA_DTYPE)
            weight_out = weight_out.to(OPLORA_DTYPE)
        else:
            # Use parameters precision
            param_dtype = weight_in_dtype
            inputs = inputs.to(param_dtype)
            grad_output = grad_output.to(param_dtype)

        # ===== Grads ===== #
        # iterative refinement of preconditioners
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
            grad_weight_in = grad_weight_out = None
            weight_in_t = weight_in
            weight_in_wd = weight_in
            weight_out_t = weight_out
            weight_out_wd = weight_out
            eye = torch.eye(weight_in.shape[0]).to(weight_in)
            oplora_cfg: OPLoRAConfig = ctx.oplora_config

            pstate = oplora_cfg.state_getter(weight_in)
            # lr = oplora_cfg.lookahead_lr
            lr = pstate["effective_lr"]  # XXX: which lr to use?
            lr_wd_in = oplora_cfg.eps_in * lr
            lr_wd_out = oplora_cfg.eps_out * lr
            alpha = pstate.get("momentum", 0.0)

            # XXX
            if ALPHA is not None:
                alpha = ALPHA
            # XXX

            # XXX: GRAD CLIP
            # Full grad is grad_output.T @ inputs, which implies that
            # || Full grad ||_F^2 = Tr(grad_output @ grad_output.T @ inputs @ inputs.T) = || ... ||_F
            # So we could clip the full grad indirectly by scaling the grads wrt the full grad's norm as follows:
            # (in most cases, batch_size < dim)
            # max_grad_norm = pstate["max_grad_norm"]
            # max_grad_norm = 10.0
            # # gradnorm = torch.trace((grad_output @ grad_output.T) @ (inputs @ inputs.T)).sqrt()
            # gradnorm = grad_output.norm() * inputs.norm()  # upper bound, but exact for batch_size = 1
            # clipping_scale = min(1.0, max_grad_norm / gradnorm)
            clipping_scale = 1.0  # XXX

            if DEBUG_MODE == "full_momentum":
                grad_weight = grad_output.T @ inputs
                if "full_momentum_buffer" not in pstate:
                    pstate["full_momentum_buffer"] = torch.zeros_like(grad_weight)
                pstate["full_momentum_buffer"].mul_(alpha).add_(grad_weight)
                other_pstate = oplora_cfg.state_getter(weight_out)
                other_pstate["full_momentum_buffer"] = pstate["full_momentum_buffer"]

            if DEBUG_MODE == "svd":
                offset = 0
                r = 24
                grad_weight = grad_output.T @ inputs
                if "full_momentum_buffer" not in pstate:
                    pstate["full_momentum_buffer"] = torch.zeros_like(grad_weight)
                pstate["full_momentum_buffer"].mul_(alpha).add_(grad_weight)
                U, S, Vt = torch.linalg.svd(pstate["full_momentum_buffer"])
                pstate["full_momentum_buffer"] = U[:, offset:r] @ torch.diag(S[offset:r]) @ Vt[offset:r, :]
                other_pstate = oplora_cfg.state_getter(weight_out)
                other_pstate["full_momentum_buffer"] = pstate["full_momentum_buffer"]

            if DEBUG_MODE == "test1":
                if "my_iters" not in pstate:
                    pstate["my_iters"] = 0
                if "inputs_buffer" not in pstate:
                    pstate["inputs_buffer"] = torch.zeros_like(inputs.mean(0))
                if "grad_output_buffer" not in pstate:
                    pstate["grad_output_buffer"] = torch.zeros_like(grad_output.mean(0))
                pstate["inputs_buffer"].mul_(alpha).add_(inputs.mean(0))
                pstate["grad_output_buffer"].mul_(alpha).add_(grad_output.mean(0))

                inputs_buffer = pstate["inputs_buffer"]#.mul(1 - alpha ** pstate["my_iters"]).div(1 - alpha)
                grad_output_buffer = pstate["grad_output_buffer"]#.mul(1 - alpha ** pstate["my_iters"]).div(1 - alpha)
                # pstate["my_iters"] += 1

                pstate["full_momentum_buffer"] = \
                    (grad_output - grad_output_buffer.view(1, -1)).T @ (inputs - inputs_buffer.view(1, -1)) \
                    + torch.outer(grad_output.sum(0), inputs_buffer) \
                    + torch.outer(grad_output_buffer, inputs.sum(0)) \
                    - torch.outer(grad_output_buffer, inputs_buffer).mul(inputs.size(0))
                other_pstate = oplora_cfg.state_getter(weight_out)
                other_pstate["full_momentum_buffer"] = pstate["full_momentum_buffer"]

                pstate["full_momentum_buffer"] = \
                    (grad_output - grad_output_buffer.view(1, -1)).T @ (inputs - inputs_buffer.view(1, -1)) \
                    + torch.outer(grad_output.sum(0), inputs_buffer) \
                    + torch.outer(grad_output_buffer, inputs.sum(0)) \
                    - torch.outer(grad_output_buffer, inputs_buffer).mul(inputs.size(0))
                other_pstate = oplora_cfg.state_getter(weight_out)
                other_pstate["full_momentum_buffer"] = pstate["full_momentum_buffer"]

            if DEBUG_MODE == "gauss_proj":
                rank = weight_in.size(0)
                proj_dim = rank * 2 ** 11
                with_svd = False
                pow = -0.5
                shape_in = (proj_dim, weight_in.size(1))
                shape_out = (weight_out.size(0), proj_dim)

                if "proj_out" not in pstate:
                    pstate["proj_out"] = torch.randn(*shape_out).to(weight_out).mul(proj_dim ** pow)
                    if with_svd:
                        pstate["proj_out"], _, _ = torch.linalg.svd(pstate["proj_out"])
                if "proj_in" not in pstate:
                    pstate["proj_in"] = torch.randn(*shape_in).to(weight_in).mul(proj_dim ** pow)
                    if with_svd:
                        _, _, pstate["proj_in"] = torch.linalg.svd(pstate["proj_in"])
                grad_weight_proj_out = (pstate["proj_out"].T @ grad_output.T) @ inputs
                grad_weight_proj_in = grad_output.T @ (inputs @ pstate["proj_in"].T)
                if "momentum_buffer_proj_out" not in pstate:
                    pstate["momentum_buffer_proj_out"] = torch.zeros_like(grad_weight_proj_out)
                if "momentum_buffer_proj_in" not in pstate:
                    pstate["momentum_buffer_proj_in"] = torch.zeros_like(grad_weight_proj_in)
                pstate["momentum_buffer_proj_out"].mul_(alpha).add_(grad_weight_proj_out)
                pstate["momentum_buffer_proj_in"].mul_(alpha).add_(grad_weight_proj_in)

                other_pstate = oplora_cfg.state_getter(weight_out)
                if "proj_out" not in other_pstate:
                    other_pstate["proj_out"] = torch.randn(*shape_out).to(weight_out).mul(proj_dim ** pow)
                    if with_svd:
                        pstate["proj_out"], _, _ = torch.linalg.svd(pstate["proj_out"])
                if "proj_in" not in other_pstate:
                    other_pstate["proj_in"] = torch.randn(*shape_in).to(weight_in).mul(proj_dim ** pow)
                    if with_svd:
                        _, _, pstate["proj_in"] = torch.linalg.svd(pstate["proj_in"])
                grad_weight_proj_out = (other_pstate["proj_out"].T @ grad_output.T) @ inputs
                grad_weight_proj_in = grad_output.T @ (inputs @ other_pstate["proj_in"].T)
                if "momentum_buffer_proj_out" not in other_pstate:
                    other_pstate["momentum_buffer_proj_out"] = torch.zeros_like(grad_weight_proj_out)
                if "momentum_buffer_proj_in" not in other_pstate:
                    other_pstate["momentum_buffer_proj_in"] = torch.zeros_like(grad_weight_proj_in)
                other_pstate["momentum_buffer_proj_out"].mul_(alpha).add_(grad_weight_proj_out)
                other_pstate["momentum_buffer_proj_in"].mul_(alpha).add_(grad_weight_proj_in)

            # TODO: experimenting with (K-FAC) preconditioning
            # if DEBUG_MODE == "kfac":
            #     beta = 0.99
            #     D_in = inputs.T @ inputs / inputs.size(0)
            #     D_out = grad_output.T @ grad_output * grad_output.size(0)
            #     if "D_in" not in pstate:
            #         pstate["D_in"] = torch.eye(D_in.size(0)).to(D_in)
            #         pstate["D_out"] = torch.eye(D_out.size(0)).to(D_out)
            #     pstate["D_in"].mul_(beta).add_(D_in)
            #     pstate["D_out"].mul_(beta).add_(D_out)
            #     D_in = pstate["D_in"]
            #     D_out = pstate["D_out"]
            #     D_in_inv = safe_inv(D_in + torch.eye(D_in.size(0)).to(D_in).mul(lr_wd_in))
            #     D_out_inv = safe_inv(D_out + torch.eye(D_out.size(0)).to(D_out).mul(lr_wd_out))

            for i in range(oplora_cfg.lookahead_iters + 1):
                if oplora_cfg.alternating:
                    # ---------- Weight in ---------- #
                    scale_out = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lr_wd_in))
                    precond_in = scale_out @ weight_out_t.T
                    precond_grad_output_T = precond_in @ grad_output.T
                    grad_weight_in = precond_grad_output_T @ inputs * clipping_scale
                    if oplora_cfg.corrected_proj and grad_weight_out is not None:
                        # Note 'precond_input' is defined before 'grad_weight_out'
                        grad_weight_in_out = precond_grad_output_T @ precond_input
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                    if oplora_cfg.full_proj:
                        crosscov_out = (weight_out_t.T @ weight_out) + eye.mul(lr_wd_in)
                        weight_in_wd = (scale_out @ crosscov_out) @ weight_in
                    # TODO: fix step_fn name and signature? (it now returns an improved version of the gradient based on the optimizer)
                    step_weight_in = oplora_cfg.step_fn(weight_in, grad_weight_in, ("in", precond_in, weight_out_t), momentum=alpha)
                    weight_in_t = weight_in_wd.sub(step_weight_in, alpha=lr)
                    # ---------- Weight out ---------- #
                    scale_in = safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lr_wd_out))
                    precond_out = weight_in_t.T @ scale_in
                    precond_input = inputs @ precond_out
                    grad_weight_out = grad_output.T @ precond_input * clipping_scale
                    if oplora_cfg.corrected_proj:
                        grad_weight_in_out = precond_grad_output_T @ precond_input
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    if oplora_cfg.full_proj:
                        crosscov_in = (weight_in @ weight_in_t.T) + eye.mul(lr_wd_out)
                        weight_out_wd = weight_out @ (crosscov_in @ scale_in)
                    step_weight_out = oplora_cfg.step_fn(weight_out, grad_weight_out, ("out", precond_out, weight_in_t), momentum=alpha)
                    weight_out_t = weight_out_wd.sub(step_weight_out, alpha=lr)
                else:
                    # TODO: need to be updated to match alternating implementation above
                    # Estimate preconditioned grads of LoRA layers
                    scale_in = safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lr_wd_in))
                    scale_out = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lr_wd_out))
                    precond_in = scale_out @ weight_out_t.T
                    precond_out = weight_in_t.T @ scale_in
                    grad_weight_in = (precond_in @ grad_output.T) @ inputs
                    grad_weight_out = grad_output.T @ (inputs @ precond_out)
                    if oplora_cfg.corrected_proj:
                        grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
                        grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
                        grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out
                    if oplora_cfg.full_proj:
                        crosscov_in = (weight_in @ weight_in_t.T) + eye.mul(lr_wd_out)
                        crosscov_out = (weight_out_t.T @ weight_out) + eye.mul(lr_wd_in)
                        weight_in_wd = (scale_out @ crosscov_out) @ weight_in
                        weight_out_wd = weight_out @ (crosscov_in @ scale_in)
                    # Lookahead next iterate based on current grad to refine the preconditioners
                    step_weight_in = oplora_cfg.step_fn(weight_in, grad_weight_in, ("in", precond_in, weight_out_t), momentum=alpha)
                    weight_in_t = weight_in_wd.sub(step_weight_in, alpha=lr)
                    step_weight_out = oplora_cfg.step_fn(weight_out, grad_weight_out, ("out", precond_out, weight_in_t), momentum=alpha)
                    weight_out_t = weight_out_wd.sub(step_weight_out, alpha=lr)

        if ctx.needs_input_grad[0]:
            # TODO: _t?
            # grad_input = (grad_output @ weight_out_t) @ weight_in_t
            grad_input = (grad_output @ weight_out) @ weight_in
            grad_input = grad_input.view(*inputs_shape[:-1], -1).to(grad_output_dtype)

        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # Apply proj to momentum buffer (in place)
        if MOMENTUM_PROJ:
            # XXX: hacky way to update buffer with `save_proj_momentum` (see .utils)
            buf_in = oplora_cfg.step_fn(weight_in, grad_weight_in, ("in", precond_in, weight_out_t), save_proj_momentum=True, momentum=alpha)
            buf_out = oplora_cfg.step_fn(weight_out, grad_weight_out, ("out", precond_out, weight_in_t), save_proj_momentum=True, momentum=alpha)
            if ALPHA is not None:
                grad_weight_in = buf_in
                grad_weight_out = buf_out

        # Apply full_proj / weight decay to weights (in place)
        # XXX: it's a really bad idea to edit weights in place inside a backward function, but this is a temporary hack
        if oplora_cfg.full_proj:
            weight_in.copy_(weight_in_wd)
            weight_out.copy_(weight_out_wd)

        if DEBUG_MODE == "test2":
            pstate["prev"] = (weight_in.clone(), weight_out.clone())
            other_pstate = oplora_cfg.state_getter(weight_out)
            other_pstate["prev"] = pstate["prev"]

        # # Return to original dtypes
        # weight_in = weight_in.to(weight_in_dtype)
        # weight_out = weight_out.to(weight_out_dtype)
        # inputs = inputs.to(inputs_dtype)
        # grad_output = grad_output.to(grad_output_dtype)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None


def oplora_linear(input, weight_in, weight_out, bias=None, oplora_config=OPLoRAConfig()):
    return OPLoRALinearFunction.apply(input, weight_in, weight_out, bias, oplora_config)
