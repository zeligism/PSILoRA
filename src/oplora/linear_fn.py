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
from .utils import safe_inv, subspace_iteration, low_rank_sum

DEBUG_MODE = None
# DEBUG_MODE = "svd"
# OPLORA_DTYPE = None

SUBSPACE_MOMENTUM = True
MOMENTUM_RANK_MULT = 1

DEBUG = False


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
        pstate["t"] = pstate.get("t", 0) + 1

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

        # grad_weight = grad_output.T @ inputs
        batch_size = inputs.shape[0]
        lora_rank = weight_in.shape[0]
        momentum_rank = round(lora_rank * 1.0)
        res_rank = round(lora_rank * 1.0)
        kfac_rank = round(lora_rank * 1.0)
        kfac_alpha = 1.0
        low_rank_sum_lmbd = 1e-5
        use_momentum_residual = False

        # ============================== Grads ============================== #
        # iterative refinement of preconditioners
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:

            # if "inputs_buffer_factor" not in pstate_in or "inputs_buffer_factor" not in pstate_out:
            #     pstate_in["inputs_buffer_factor"] = torch.randn(kfac_rank, inputs.shape[1]).to(weight_in).mul(kfac_rank ** -0.5)
            #     pstate_out["inputs_buffer_factor"] = torch.zeros(inputs.shape[1], kfac_rank).to(weight_out)
            # if "grad_output_buffer_factor" not in pstate_in or "grad_output_buffer_factor" not in pstate_out:
            #     pstate_in["grad_output_buffer_factor"] = torch.randn(kfac_rank, grad_output.shape[1]).to(weight_in).mul(kfac_rank ** -0.5)
            #     pstate_out["grad_output_buffer_factor"] = torch.zeros(grad_output.shape[1], kfac_rank).to(weight_out)

            # XXX: low-rank KFAC block
            # pstate_in["inputs_buffer_factor"], pstate_out["inputs_buffer_factor"] = low_rank_sum(
            #     factors=[
            #         (pstate_in["inputs_buffer_factor"], pstate_out["inputs_buffer_factor"]),
            #         (inputs, inputs.T),
            #     ],
            #     coefficients=[
            #         kfac_alpha,
            #         (1.0 - kfac_alpha),
            #     ],
            #     num_iters=oplora_cfg.lookahead_iters,
            #     lmbd=1e-3,
            # )
            # pstate_in["grad_output_buffer_factor"], pstate_out["grad_output_buffer_factor"] = low_rank_sum(
            #     factors=[
            #         (pstate_in["grad_output_buffer_factor"], pstate_out["grad_output_buffer_factor"]),
            #         (grad_output, grad_output.T),
            #     ],
            #     coefficients=[
            #         kfac_alpha,
            #         (1.0 - kfac_alpha),
            #     ],
            #     num_iters=oplora_cfg.lookahead_iters,
            #     lmbd=1e-3,
            # )

            # XXX: KFAC block
            if "inputs2" not in pstate_in:
                pstate_in["inputs2"] = torch.eye(inputs.shape[1]).to(inputs).mul(1.0)
            if "grad_output2" not in pstate_out:
                pstate_out["grad_output2"] = torch.eye(grad_output.shape[1]).to(grad_output).mul(1.0)
            input_sq = inputs @ inputs.T * batch_size / inputs.shape[1]
            grad_output_sq = grad_output @ grad_output.T * batch_size / grad_output.shape[1]
            pstate_in["inputs2"].mul_(kfac_alpha).add_(
                inputs.T @ grad_output_sq @ inputs * (1 - kfac_alpha)
            )
            pstate_out["grad_output2"].mul_(kfac_alpha).add_(
                grad_output.T @ input_sq @ grad_output * (1 - kfac_alpha)
            )
            # pstate_in["inputs2"].mul_(kfac_alpha).add_(
            #     inputs.T @ inputs * (1 - kfac_alpha) / batch_size
            # )
            # pstate_out["grad_output2"].mul_(kfac_alpha).add_(
            #     grad_output.T @ grad_output * (1 - kfac_alpha) * batch_size
            # )

            # Get preconditioned gradients from: low_rank_weight - lr * grad_weight
            (
                precond_in, precond_out, weight_in_wd, weight_out_wd, grad_weight_in, grad_weight_out
            ) = subspace_iteration(
                weight_in,
                weight_out,
                inputs,
                grad_output,
                pstate_in["inputs2"],
                pstate_out["grad_output2"],
                lr,  # lr affects lmbd, so can't multiply by clip_scale here
                **subspace_iteration_kwargs
            )

            # # XXX: Low rank block
            # (
            #     weight_in_t, weight_out_t
            # ) = low_rank_sum(
            #     factors=[
            #         (weight_in, weight_out),
            #         (inputs, grad_output.T)
            #     ],
            #     coefficients=[
            #         1,
            #         -lr,
            #     ],
            #     num_iters=oplora_cfg.lookahead_iters,
            #     lmbd=oplora_cfg.eps_in,
            # )
            # weight_in_wd, weight_out_wd = weight_in, weight_out
            # grad_weight_in, grad_weight_out = weight_in.sub(weight_in_t).div(lr), weight_out.sub(weight_out_t).div(lr)
            # eye = torch.eye(weight_in.shape[0]).to(weight_in)
            # precond_in = safe_inv((weight_out_t.T @ weight_out_t) + eye.mul(lr * oplora_cfg.eps_in)) @ weight_out_t.T
            # precond_out = weight_in_t.T @ safe_inv((weight_in_t @ weight_in_t.T) + eye.mul(lr * oplora_cfg.eps_out))

            # Init momentum
            buf_in = pstate_in.get("momentum_buffer", None)
            buf_out = pstate_out.get("momentum_buffer", None)
            has_momentum = buf_in is not None and buf_out is not None and alpha > 0
            if has_momentum:
                # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
                if "momentum_buffer_factor" not in pstate_in or "momentum_buffer_factor" not in pstate_out:
                    pstate_in["momentum_buffer_factor"] = torch.randn(momentum_rank, weight_in.shape[1]).to(weight_in).mul(momentum_rank ** -0.5)
                    pstate_out["momentum_buffer_factor"] = torch.zeros(weight_out.shape[0], momentum_rank).to(weight_out)
                buf_factor_in = pstate_in["momentum_buffer_factor"]
                buf_factor_out = pstate_out["momentum_buffer_factor"]
                if use_momentum_residual:
                    if "momentum_residual_factor" not in pstate_in or "momentum_residual_factor" not in pstate_out:
                        pstate_in["momentum_residual_factor"] = torch.randn(res_rank, weight_in.shape[1]).to(weight_in).mul(res_rank ** -0.5)
                        pstate_out["momentum_residual_factor"] = torch.zeros(weight_out.shape[0], res_rank).to(weight_out)
                    res_factor_in = pstate_in["momentum_residual_factor"]
                    res_factor_out = pstate_out["momentum_residual_factor"]

                if SUBSPACE_MOMENTUM:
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
                            ] + ([(res_factor_in, res_factor_out)] if use_momentum_residual else []),
                            coefficients=[
                                alpha,
                                (1.0 - dampening) * clip_scale,
                            ] + ([1.0] if use_momentum_residual else []),
                            # initial_estimate=(buf_in, buf_out),
                            num_iters=oplora_cfg.lookahead_iters,
                            lmbd=low_rank_sum_lmbd,
                        )

                        if use_momentum_residual:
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
                            res_factor_in.copy_(res_factor_in_next)
                            res_factor_out.copy_(res_factor_out_next)

                        buf_factor_in.copy_(buf_factor_in_next)
                        buf_factor_out.copy_(buf_factor_out_next)

                else:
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
