# Example:
# python -m src.run_simple dataset=linear model=linear num_epochs=20 identifier=hello optimizer=sgd lr=0.2 momentum=0.75 method=oplora_8
# python -m src.run_simple dataset=mnist model=lenet5 num_epochs=20 identifier=hello optimizer=sgd lr=0.01 momentum=0.9 method=oplora_2
# python -m src.run_simple dataset=cifar10 model=lenet5 num_epochs=20 identifier=hello optimizer=sgd lr=0.01 momentum=0.9 method=oplora_2

# The following is a reference implementation for inverse-free weight decay
# if INVERSE_FREE_WD and oplora_cfg.eps_in >= 1 and oplora_cfg.eps_out >= 1:
#     decay_in = (weight_out_t.T @ weight_out_t.sub(weight_out)) @ weight_in
#     decay_out = weight_out @ (weight_in_t.sub(weight_in) @ weight_in_t.T)
#     weight_in_wd = weight_in.sub(decay_in, alpha=1. / oplora_cfg.eps_in)
#     weight_out_wd = weight_out.sub(decay_out, alpha=1. / oplora_cfg.eps_out)

import torch
from . import OPLoRAConfig, OPLORA_DTYPE
from .utils import safe_inv

DEBUG_MODE = None
# DEBUG_MODE = "svd"
# OPLORA_DTYPE = None

SUBSPACE_MOMENTUM = True
MOMENTUM_RANK_MULT = 1

DEBUG = False


def redistribute_scale_L(L, R, eps=1e-10, inplace=False):
    eye = torch.eye(L.shape[1]).to(L).mul(eps)

    # Compute scale
    scale = L.T @ L
    scale_sqrt = torch.linalg.cholesky(scale.add(eye))
    scale_sqrt_inv = torch.linalg.inv(scale_sqrt)

    # Rescale L and R
    L_rescaled = L @ scale_sqrt_inv
    R_rescaled = R @ scale_sqrt.T
    if inplace:
        L.copy_(L_rescaled)
        R.copy_(R_rescaled)

    return L_rescaled, R_rescaled


def redistribute_scale(L, R, eps=1e-10, inplace=False):
    eye = torch.eye(L.shape[1]).to(L).mul(eps)

    # Compute scale
    scale = 0.5 * (L.T @ L + R.T @ R)
    scale_sqrt = torch.linalg.cholesky(scale.add(eye))
    scale_sqrt_inv = torch.linalg.inv(scale_sqrt)

    # Rescale L and R
    L_rescaled = L @ scale_sqrt_inv
    R_rescaled = R @ scale_sqrt_inv
    if inplace:
        L.copy_(L_rescaled)
        R.copy_(R_rescaled)

    return L_rescaled, R_rescaled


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
def low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float] | None = None,
    start_turn="in",
    num_iters=0,
    lmbd=None,
    lmbd_in=None,
    lmbd_out=None,
    ) -> tuple[torch.Tensor]:
    # Handle choice of weight decay param
    assert (
        lmbd is not None or (lmbd_in is not None and lmbd_out is not None)
    ), "either lmbd or (lmbd_in, lmbd_out) should be given."
    if lmbd_in is None or lmbd_out is None:
        lmbd_in = lmbd
        lmbd_out = lmbd
    
    num_factors = len(factors)
    assert num_factors >= 2, "factors must be a list of at least two tuples (weight_in, weight_out)"

    if coefficients is None:
        coefficients = [1.0] * num_factors
    assert len(coefficients) == num_factors, "coefficients must match the number of factors"

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    weight_in_t, weight_out_t = factors[0]
    rank = weight_in_t.shape[0]
    eye = torch.eye(rank).to(weight_in_t)

    for i in range(2 * (num_iters + 1)):
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            scale_out = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lmbd_in))
            proj_weight_in = weight_in.mul(lmbd_in)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                proj_weight_in.add_(coeff * (weight_out_t.T @ factor_out) @ factor_in)
            weight_in_t = scale_out @ proj_weight_in
            del proj_weight_in

        else:
            # ---------- Weight out ---------- #
            scale_in = safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lmbd_out))
            proj_weight_out = weight_out.mul(lmbd_in)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                proj_weight_out.add_(coeff * factor_out @ (factor_in @ weight_in_t.T))
            weight_out_t = proj_weight_out @ scale_in
            del proj_weight_out

    return weight_in_t, weight_out_t

@torch.no_grad()
def low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float] | None = None,
    start_turn="in",
    num_iters=0,
    lmbd=None,
    lmbd_in=None,
    lmbd_out=None,
    ) -> tuple[torch.Tensor]:
    # Handle choice of weight decay param
    assert (
        lmbd is not None or (lmbd_in is not None and lmbd_out is not None)
    ), "either lmbd or (lmbd_in, lmbd_out) should be given."
    if lmbd_in is None or lmbd_out is None:
        lmbd_in = lmbd
        lmbd_out = lmbd
    
    num_factors = len(factors)
    assert num_factors >= 2, "factors must be a list of at least two tuples (weight_in, weight_out)"

    if coefficients is None:
        coefficients = [1.0] * num_factors
    assert len(coefficients) == num_factors, "coefficients must match the number of factors"

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    weight_in_t, weight_out_t = factors[0]
    rank = weight_in_t.shape[0]
    eye = torch.eye(rank).to(weight_in_t)

    for i in range(2 * (num_iters + 1)):
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            scale_out = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lmbd_in))
            proj_weight_in = weight_in.mul(lmbd_in)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                proj_weight_in.add_(coeff * (weight_out_t.T @ factor_out) @ factor_in)
            weight_in_t = scale_out @ proj_weight_in
            del proj_weight_in

        else:
            # ---------- Weight out ---------- #
            scale_in = safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lmbd_out))
            proj_weight_out = weight_out.mul(lmbd_in)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                proj_weight_out.add_(coeff * factor_out @ (factor_in @ weight_in_t.T))
            weight_out_t = proj_weight_out @ scale_in
            del proj_weight_out

    return weight_in_t, weight_out_t


@torch.no_grad()
def subspace_iteration_alt(
    weight_in,
    weight_out,
    inputs,
    grad_output,
    D_in,
    D_out,
    lr=1.0,
    mul_decay=1.0,
    is_proximal_reg=True,
    start_turn="in",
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
    ), "either lmbd or (lmbd_in, lmbd_out) should be given."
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

    def _debug(*args, prefix=""):
        max_norm = 1e+8
        norms = [x.norm().item() if isinstance(x, torch.Tensor) else x for x in args]
        means = [x.mean().item() if isinstance(x, torch.Tensor) else x for x in args]
        maxs = [x.abs().max().item() if isinstance(x, torch.Tensor) else x for x in args]
        if any(norm > max_norm for norm in norms):
            print(prefix, norms)
            print(prefix, means)
            print(prefix, maxs)
            if "q" == input("Very large norm detected, press enter to continue..."):
                exit(1)

    for i in range(2*(num_iters + 1)):
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            scale_out = safe_inv((weight_out_t.T @ D_out @ weight_out_t) + eye.mul(lr * lmbd_in))
            precond_in = scale_out @ weight_out_t.T
            precond_grad_output_T = precond_in @ grad_output.T
            grad_weight_in = precond_grad_output_T @ inputs
            grad_weight_in = grad_weight_in @ safe_inv(D_in + eye.mul(1e-8))

            if weight_decay_projection:
                crosscov_out = (weight_out_t.T @ D_out @ weight_out.mul(mul_decay))
                if is_proximal_reg:
                    crosscov_out.add_(eye.mul(lr * lmbd_in))
                weight_in_wd = (scale_out @ crosscov_out) @ weight_in

            if joint_space_correction and grad_weight_out is not None:
                grad_weight_in_out = precond_grad_output_T @ precond_input
                grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t

            weight_in_t = weight_in_wd.sub(grad_weight_in, alpha=lr * clip_scale)

            if DEBUG:
                _debug(scale_out, precond_in, precond_grad_output_T, grad_weight_in, crosscov_out, weight_in_wd, weight_in_t,
                    prefix=f"{i}: in" + " (mom)" if mul_decay != 1.0 else "")
        else:
            # ---------- Weight out ---------- #
            scale_in = safe_inv((weight_in_t @ D_in @ weight_in_t.T) + eye.mul(lr * lmbd_out))
            precond_out = weight_in_t.T @ scale_in
            precond_input = inputs @ precond_out
            grad_weight_out = grad_output.T @ precond_input
            grad_weight_out = safe_inv(D_out + eye.mul(1e-8)) @ grad_weight_out

            if weight_decay_projection:
                crosscov_in = (weight_in.mul(mul_decay) @ D_in @ weight_in_t.T)
                if is_proximal_reg:
                    crosscov_in.add_(eye.mul(lr * lmbd_in))
                weight_out_wd = weight_out @ (crosscov_in @ scale_in)

            if joint_space_correction and grad_weight_in is not None:
                grad_weight_in_out = precond_grad_output_T @ precond_input
                grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out

            weight_out_t = weight_out_wd.sub(grad_weight_out, alpha=lr * clip_scale)

            if DEBUG:
                _debug(scale_in, precond_out, precond_input, grad_weight_out, crosscov_in, weight_out_wd, weight_out_t,
                    prefix=f"{i}: out" + " (mom)" if mul_decay != 1.0 else "")
    
    return precond_in, precond_out, weight_in_wd, weight_out_wd, grad_weight_in, grad_weight_out


@torch.no_grad()
def subspace_iteration_sim(
    weight_in,
    weight_out,
    inputs,
    grad_output,
    lr,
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

        if OPLORA_DTYPE:
            inputs = inputs.to(OPLORA_DTYPE)
            grad_output = grad_output.to(OPLORA_DTYPE)
            weight_in = weight_in.to(OPLORA_DTYPE)
            weight_out = weight_out.to(OPLORA_DTYPE)
        else:
            inputs = inputs.to(weight_in.dtype)
            grad_output = grad_output.to(weight_in.dtype)

        oplora_cfg: OPLoRAConfig = ctx.oplora_config
        pstate_in = oplora_cfg.state_getter(weight_in)
        pstate_out = pstate = oplora_cfg.state_getter(weight_out)
        pstate = pstate_in
        lr = pstate["effective_lr"]  # * oplora_cfg.get("lookahead_lr_ratio", 1.0)  XXX
        alpha = pstate.get("momentum", 0.0)

        max_grad_norm = pstate.get("max_grad_norm", float("inf"))
        gradnorm = grad_output.norm() * inputs.norm()  # upper bound, exact for batch_size = 1
        clip_scale = min(1.0, max_grad_norm / gradnorm)
        # clip_scale = pstate.get("clipping_scale", 1.0)

        subspace_iteration_kwargs = {
            "num_iters": oplora_cfg.lookahead_iters,
            "lmbd_in": oplora_cfg.eps_in,
            "lmbd_out": oplora_cfg.eps_out,
            "clip_scale": clip_scale,
            "weight_decay_projection": oplora_cfg.full_proj,
            "joint_space_correction": oplora_cfg.corrected_proj,
            "is_alternating": oplora_cfg.alternating,
            "start_turn": "in",
        }


        # ============================== Grads ============================== #
        # iterative refinement of preconditioners
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:

            # grad_weight = grad_output.T @ inputs
            batch_size = inputs.shape[0]
            lora_rank = weight_in.shape[0]
            momentum_rank = round(lora_rank * MOMENTUM_RANK_MULT)
            kfac_rank = round(lora_rank * 1.0)
            kfac_alpha = 0.9
            low_rank_sum_lmbd = 1e-4

            if "inputs_buffer_factor" not in pstate_in or "inputs_buffer_factor" not in pstate_out:
                pstate_in["inputs_buffer_factor"] = torch.randn(kfac_rank, weight_in.shape[1]).to(weight_in).mul(momentum_rank ** -0.5)
                pstate_out["inputs_buffer_factor"] = torch.zeros(weight_out.shape[0], kfac_rank).to(weight_out)
            if "grad_output_buffer_factor" not in pstate_in or "grad_output_buffer_factor" not in pstate_out:
                pstate_in["grad_output_buffer_factor"] = torch.randn(kfac_rank, weight_in.shape[1]).to(weight_in).mul(momentum_rank ** -0.5)
                pstate_out["grad_output_buffer_factor"] = torch.zeros(weight_out.shape[0], kfac_rank).to(weight_out)

            # XXX
            pstate_in["inputs_buffer_factor"], pstate_out["inputs_buffer_factor"] = low_rank_sum(
                factors=[
                    (pstate_in["inputs_buffer_factor"], pstate_out["inputs_buffer_factor"]),
                    (inputs.T, inputs),
                ],
                coefficients=[
                    kfac_alpha,
                    (1.0 - kfac_alpha) / batch_size,
                ],
                num_iters=oplora_cfg.lookahead_iters,
                lmbd=low_rank_sum_lmbd,
            )
            pstate_in["grad_output_buffer_factor"], pstate_out["grad_output_buffer_factor"] = low_rank_sum(
                factors=[
                    (pstate_in["grad_output_buffer_factor"], pstate_out["grad_output_buffer_factor"]),
                    (grad_output.T, grad_output),
                ],
                coefficients=[
                    kfac_alpha,
                    (1.0 - kfac_alpha) * batch_size,
                ],
                num_iters=oplora_cfg.lookahead_iters,
                lmbd=low_rank_sum_lmbd,
            )

            # Get preconditioned gradients from: low_rank_weight - lr * grad_weight
            (
                precond_in, precond_out, weight_in_wd, weight_out_wd, grad_weight_in, grad_weight_out
            ) = subspace_iteration(
                weight_in,
                weight_out,
                inputs,
                grad_output,
                pstate_out["inputs_buffer_factor"] @ pstate_in["inputs_buffer_factor"],
                pstate_in["grad_output_buffer_factor"] @ pstate_out["grad_output_buffer_factor"],
                lr,  # lr affects lmbd, so can't multiply by clip_scale here
                **subspace_iteration_kwargs
            )

            buf_in = pstate_in.get("momentum_buffer", None)
            buf_out = pstate_out.get("momentum_buffer", None)
            has_momentum = buf_in is not None and buf_out is not None

            # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
            if "momentum_buffer_factor" not in pstate_in or "momentum_buffer_factor" not in pstate_out:
                pstate_in["momentum_buffer_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in).mul(momentum_rank ** -0.5)
                pstate_out["momentum_buffer_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)
                pstate_in["momentum_residual_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in).mul(momentum_rank ** -0.5)
                pstate_out["momentum_residual_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)
                # pstate_in["momentum_buffer_factor"] = torch.zeros(momentum_rank, weight_in.shape[1]).to(weight_in)
                # pstate_out["momentum_buffer_factor"] = torch.randn(weight_out.shape[0], momentum_rank).to(weight_out).mul(weight_out.shape[0] ** -0.5)
            buf_factor_in = pstate_in["momentum_buffer_factor"]
            buf_factor_out = pstate_out["momentum_buffer_factor"]
            res_factor_in = pstate_in["momentum_residual_factor"]
            res_factor_out = pstate_out["momentum_residual_factor"]

            if SUBSPACE_MOMENTUM and has_momentum:
                if DEBUG_MODE == "svd":
                    U, S, Vt = torch.linalg.svd((buf_factor_out @ buf_factor_in).mul(alpha).add(grad_output.T @ inputs))
                    buf_factor_in.copy_(torch.diag(S[:momentum_rank]).sqrt() @ Vt[:momentum_rank, :])
                    buf_factor_out.copy_(U[:, :momentum_rank] @ torch.diag(S[:momentum_rank]).sqrt())
                else:
                    # Get preconditioned low-rank momentum
                    precond_buf_in = (precond_in @ buf_factor_out) @ buf_factor_in
                    precond_buf_out = buf_factor_out @ (buf_factor_in @ precond_out)
                    buf_in.copy_(precond_buf_in)
                    buf_out.copy_(precond_buf_out)

                    dampening = 0.0

                    # low_rank_momentum <- alpha * low_rank_momentum + grad_weight + residual
                    buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                        factors=[
                            (buf_factor_in, buf_factor_out),
                            (inputs, grad_output.T),
                            (res_factor_in, res_factor_out),
                        ],
                        coefficients=[
                            alpha,
                            (1.0 - dampening) * clip_scale,
                            1.0,
                        ],
                        num_iters=oplora_cfg.lookahead_iters,
                        lmbd=low_rank_sum_lmbd,
                    )

                    # residual <- residual + alpha * low_rank_momentum + grad_weight - low_rank_momentum_next
                    res_factor_in_next, res_factor_out_next = low_rank_sum(
                        factors=[
                            (res_factor_in, res_factor_out),
                            (buf_factor_in, buf_factor_out),
                            (inputs, grad_output.T),
                            (buf_factor_in_next, buf_factor_out_next),
                        ],
                        coefficients=[
                            1.0,
                            alpha,
                            (1.0 - dampening) * clip_scale,
                            -1.0,
                        ],
                        num_iters=oplora_cfg.lookahead_iters,
                        lmbd=low_rank_sum_lmbd,
                    )

                    # Update momentum and residuals
                    buf_factor_in.copy_(buf_factor_in_next)
                    buf_factor_out.copy_(buf_factor_out_next)
                    res_factor_in.copy_(res_factor_in_next)
                    res_factor_out.copy_(res_factor_out_next)

            elif has_momentum:
                # Project momentum
                if "prev" in pstate_in and "prev" in pstate_out:
                    prev_in, prev_out = pstate_in["prev"], pstate_out["prev"]
                    proj_buf_in = (precond_in @ prev_out) @ buf_in
                    proj_buf_out = buf_out @ (prev_in @ precond_out)
                    buf_in.copy_(proj_buf_in)
                    buf_out.copy_(proj_buf_out)
                pstate_in["prev"] = weight_in.clone().detach()
                pstate_out["prev"] = weight_out.clone().detach()

        if ctx.needs_input_grad[0]:
            grad_input = (grad_output @ weight_out) @ weight_in
            grad_input = grad_input.view(*inputs_shape[:-1], -1).to(grad_output_dtype)

        if bias is not None and ctx.needs_input_grad[3]:
            grad_bias = grad_output.sum(0)

        # TODO: differentiate between oplora_0 and preconditioned lora
        # Apply full_proj / weight decay to weights (in place)
        if oplora_cfg.full_proj:
            weight_in.copy_(weight_in_wd)
            weight_out.copy_(weight_out_wd)

        return grad_input, grad_weight_in, grad_weight_out, grad_bias, None


def oplora_linear(input, weight_in, weight_out, bias=None, oplora_config=OPLoRAConfig()):
    return OPLoRALinearFunction.apply(input, weight_in, weight_out, bias, oplora_config)
