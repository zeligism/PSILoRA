import torch
from . import OPLoRAConfig, OPLORA_DTYPE
from .utils import safe_inv

MOMENTUM_PROJ = True  # Theoretically speaking, True is correct
DEBUG_MODE = None
# DEBUG_MODE = "svd"

ALPHA = 0.9
# OPLORA_DTYPE = None

# ALPHA = 0.8
# python -m src.run_simple dataset=linear model=linear num_epochs=20 identifier=hello optimizer=sgd lr=0.1 momentum=1e-8 method=oplora_8

# The following is a reference implementation for inverse-free weight decay
# if INVERSE_FREE_WD and oplora_cfg.eps_in >= 1 and oplora_cfg.eps_out >= 1:
#     decay_in = (weight_out_t.T @ weight_out_t.sub(weight_out)) @ weight_in
#     decay_out = weight_out @ (weight_in_t.sub(weight_in) @ weight_in_t.T)
#     weight_in_wd = weight_in.sub(decay_in, alpha=1. / oplora_cfg.eps_in)
#     weight_out_wd = weight_out.sub(decay_out, alpha=1. / oplora_cfg.eps_out)


def subspace_iteration(
    *args,
    is_alternating=True,
    **kwargs
    ) -> tuple[torch.Tensor]:
    if is_alternating:
        return subspace_iteration_alt(*args, **kwargs)
    else:
        return subspace_iteration_sim(*args, **kwargs)


@torch.no_grad()
def subspace_iteration_alt(
    weight_in,
    weight_out,
    inputs,
    grad_output,
    lr,
    momentum=0.0,
    num_iters=0,
    lmbd=None,
    lmbd_in=None,
    lmbd_out=None,
    clip_scale=1.0,
    weight_decay_projection=True,
    joint_space_correction=False,
    ) -> tuple[torch.Tensor]:
    # Handle choice of weight decay param
    assert (
        lmbd is not None or (lmbd_in is not None and lmbd_out is not None)
    ), "either lmbd or (lmbd_in, lmbd_out) must be given."
    if lmbd_in is None or lmbd_out is None:
        lmbd_in = lmbd
        lmbd_out = lmbd

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in_t = weight_in
    weight_out_t = weight_out

    # We will apply weight decay projection to the _initial_ weights
    weight_in_wd = weight_in
    weight_out_wd = weight_out

    grad_weight_in = None
    grad_weight_out = None
    eye = torch.eye(weight_in.shape[0]).to(weight_in)  # I_r

    for i in range(num_iters + 1):
        # ---------- Weight in ---------- #
        scale_out = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lr * lmbd_in))
        precond_in = scale_out @ weight_out_t.T
        precond_grad_output_T = precond_in @ grad_output.T
        grad_weight_in = precond_grad_output_T @ inputs

        if weight_decay_projection:
            crosscov_out = (weight_out_t.T @ weight_out) + eye.mul(lr * lmbd_in)
            weight_in_wd = (scale_out @ crosscov_out) @ weight_in

        if joint_space_correction and grad_weight_out is not None:
            # NOTE: 'precond_input' must be defined before 'grad_weight_out' (see below)
            grad_weight_in_out = precond_grad_output_T @ precond_input
            grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t

        weight_in_t = weight_in_wd.sub(grad_weight_in, alpha=lr * clip_scale)

        # ---------- Weight out ---------- #
        scale_in = safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lr * lmbd_out))
        precond_out = weight_in_t.T @ scale_in
        precond_input = inputs @ precond_out
        grad_weight_out = grad_output.T @ precond_input

        if joint_space_correction:
            grad_weight_in_out = precond_grad_output_T @ precond_input
            grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out

        if weight_decay_projection:
            crosscov_in = (weight_in @ weight_in_t.T) + eye.mul(lr * lmbd_out)
            weight_out_wd = weight_out @ (crosscov_in @ scale_in)

        weight_out_t = weight_out_wd.sub(grad_weight_out, alpha=lr * clip_scale)
    
    return precond_in, precond_out, weight_in_wd, weight_out_wd, grad_weight_in, grad_weight_out


@torch.no_grad()
def subspace_iteration_sim(
    weight_in,
    weight_out,
    inputs,
    grad_output,
    lr,
    momentum=0.0,
    num_iters=0,
    lmbd=None,
    lmbd_in=None,
    lmbd_out=None,
    clip_scale=1.0,
    weight_decay_projection=True,
    joint_space_correction=False,
    ) -> tuple[torch.Tensor]:
    # Handle choice of weight decay param
    assert (
        lmbd is not None or (lmbd_in is not None and lmbd_out is not None)
    ), "either lmbd or (lmbd_in, lmbd_out) must be given."
    if lmbd_in is None or lmbd_out is None:
        lmbd_in = lmbd
        lmbd_out = lmbd

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in_t = weight_in
    weight_out_t = weight_out

    # We will apply weight decay projection to the _initial_ weights
    weight_in_wd = weight_in
    weight_out_wd = weight_out

    grad_weight_in = None
    grad_weight_out = None
    eye = torch.eye(weight_in.shape[0]).to(weight_in)  # I_r

    for i in range(num_iters + 1):
        # Estimate preconditioned grads of LoRA layers
        scale_in = safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lr * lmbd_in))
        scale_out = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lr * lmbd_out))
        precond_in = scale_out @ weight_out_t.T
        precond_out = weight_in_t.T @ scale_in
        grad_weight_in = (precond_in @ grad_output.T) @ inputs
        grad_weight_out = grad_output.T @ (inputs @ precond_out)

        if weight_decay_projection:
            crosscov_in = (weight_in @ weight_in_t.T) + eye.mul(lr * lmbd_out)
            crosscov_out = (weight_out_t.T @ weight_out) + eye.mul(lr * lmbd_in)
            weight_in_wd = (scale_out @ crosscov_out) @ weight_in
            weight_out_wd = weight_out @ (crosscov_in @ scale_in)

        if joint_space_correction:
            grad_weight_in_out = (precond_in @ grad_output.T) @ (inputs @ precond_out)
            grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t
            grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out

        # Lookahead next iterate based on current grad to refine the preconditioners
        weight_in_t = weight_in_wd.sub(grad_weight_in, alpha=lr * clip_scale)
        weight_out_t = weight_out_wd.sub(grad_weight_out, alpha=lr * clip_scale)

    return precond_in, precond_out, weight_in_wd, weight_out_wd, grad_weight_in, grad_weight_out


class OPLoRALinearFunction(torch.autograd.Function):
    """
    This function does a regular LoRA forward pass, but has a special backward.
    The backward preconditions the LoRA gradients and calculates low-rank momentum.
    This method iteratively refines the preconditioner by alternating (lookahead) steps,
    with lookahead_iters=0 using the regular preconditioner without lookaheads.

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
            return 5 * (None,)

        inputs, weight_in, weight_out, bias = ctx.saved_tensors
        grad_input = grad_weight_in = grad_weight_out = grad_bias = None
        inputs_shape = inputs.shape
        grad_output_shape = grad_output.shape
        grad_output_dtype = grad_output.dtype
        inputs = inputs.view(-1, inputs_shape[-1])
        grad_output = grad_output.view(-1, grad_output_shape[-1])

        # TODO: is this necessary?
        if OPLORA_DTYPE:
            inputs = inputs.to(OPLORA_DTYPE)
            grad_output = grad_output.to(OPLORA_DTYPE)
            weight_in = weight_in.to(OPLORA_DTYPE)
            weight_out = weight_out.to(OPLORA_DTYPE)
        else:
            inputs = inputs.to(weight_in.dtype)
            grad_output = grad_output.to(weight_in.dtype)

        oplora_cfg: OPLoRAConfig = ctx.oplora_config
        pstate = oplora_cfg.state_getter(weight_in)
        lr = pstate["effective_lr"]  # * oplora_cfg.get("lookahead_lr_ratio", 1.0)  XXX
        alpha = pstate.get("momentum", 0.0)

        max_grad_norm = pstate["max_grad_norm"]
        gradnorm = grad_output.norm() * inputs.norm()  # upper bound, but exact for batch_size = 1
        clip_scale = min(1.0, max_grad_norm / gradnorm)

        # clip_scale = pstate.get("clipping_scale", 1.0)

        if ALPHA is not None:
            alpha = ALPHA  # XXX

        subspace_iteration_kwargs = {
            "num_iters": oplora_cfg.lookahead_iters,
            # "lmbd_in": oplora_cfg.eps_in * 0.01,
            # "lmbd_out": oplora_cfg.eps_out * 0.01,
            "lmbd_in": oplora_cfg.eps_in,
            "lmbd_out": oplora_cfg.eps_out,
            "clip_scale": clip_scale,
            "weight_decay_projection": oplora_cfg.full_proj,
            "joint_space_correction": oplora_cfg.corrected_proj,
            "is_alternating": oplora_cfg.alternating,
        }
        mom_subspace_iteration_kwargs = {
            "num_iters": oplora_cfg.lookahead_iters,
            # "lmbd_in": oplora_cfg.eps_in * 0.01,
            # "lmbd_out": oplora_cfg.eps_out * 0.01,
            "lmbd_in": oplora_cfg.eps_in,
            "lmbd_out": oplora_cfg.eps_out,
            "clip_scale": clip_scale,
            "weight_decay_projection": oplora_cfg.full_proj,
            "joint_space_correction": oplora_cfg.corrected_proj,
            "is_alternating": oplora_cfg.alternating,
        }


        # ============================== Grads ============================== #
        # iterative refinement of preconditioners
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:

            # grad_weight = grad_output.T @ inputs
            lora_rank = weight_in.shape[0]
            momentum_rank = round(lora_rank * 1)

            # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
            if "momentum_buffer_in" not in pstate:
                pstate["momentum_buffer_in"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in)
            if "momentum_buffer_out" not in pstate:
                pstate["momentum_buffer_out"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)
            buf_in = pstate["momentum_buffer_in"]
            buf_out = pstate["momentum_buffer_out"]

            # Get preconditioned gradients from: low_rank_weight - lr * grad_weight
            (
                precond_in, precond_out, weight_in_wd, weight_out_wd, grad_weight_in, grad_weight_out
            ) = subspace_iteration(
                weight_in,
                weight_out,
                inputs,
                grad_output,
                lr,
                **subspace_iteration_kwargs
            )

            # Get preconditioned momentum
            precond_buf_in = (precond_in @ buf_out) @ buf_in
            precond_buf_out = buf_out @ (buf_in @ precond_out)
            if ALPHA is not None:
                grad_weight_in.add_(precond_buf_in.mul(alpha))
                grad_weight_out.add_(precond_buf_out.mul(alpha))

            # Estimate momentum update from: alpha * low_rank_momentum + grad_weight
            (
                _, _, momentum_in_wd, momentum_out_wd, momentum_delta_in, momentum_delta_out
            ) = subspace_iteration(
                buf_in * alpha,
                buf_out,
                inputs,
                grad_output,
                -1.0,
                **mom_subspace_iteration_kwargs
            )
            buf_in.copy_(momentum_in_wd.add(momentum_delta_in))
            buf_out.copy_(momentum_out_wd.add(momentum_delta_out))

            # XXX
            if DEBUG_MODE == "svd":
                U, S, Vt = torch.linalg.svd((buf_out @ buf_in).mul(alpha).add(grad_output.T @ inputs))
                buf_in.copy_(torch.diag(S[:momentum_rank]).sqrt() @ Vt[:momentum_rank, :])
                buf_out.copy_(U[:, :momentum_rank] @ torch.diag(S[:momentum_rank]).sqrt())

        if ctx.needs_input_grad[0]:
            grad_input = (grad_output @ weight_out) @ weight_in
            grad_input = grad_input.view(*inputs_shape[:-1], -1).to(grad_output_dtype)

        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # Apply full_proj / weight decay to weights (in place)
        if subspace_iteration_kwargs["weight_decay_projection"]:
            weight_in.copy_(weight_in_wd)
            weight_out.copy_(weight_out_wd)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None


def oplora_linear(input, weight_in, weight_out, bias=None, oplora_config=OPLoRAConfig()):
    return OPLoRALinearFunction.apply(input, weight_in, weight_out, bias, oplora_config)
