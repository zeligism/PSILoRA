import torch
from math import sqrt

print_once = set()


def get_momentum(pstate, precond_stuff=None, save_proj_momentum=False, momentum_key="momentum_buffer"):
    buf = pstate[momentum_key]
    if precond_stuff is None:
        return buf

    which, precond, param_opp = precond_stuff

    # Project momentum on the subspace of the opposite layer
    if "prev_opp" in pstate:
        prev_opp = pstate["prev_opp"]
        if which == "in":
            buf = (precond @ prev_opp) @ buf  # i.e., precond_in @ prev_out @ buf_in
        elif which == "out":
            buf = buf @ (prev_opp @ precond)  # i.e., buf_out @ prev_in @ precond_out
        else:
            raise NotImplementedError(which)
    else:
        pstate["prev_opp"] = param_opp.clone()

    # SAVE MOMENTUM TO BUFFER (DO THIS ONCE PER BACKWARD)
    if save_proj_momentum:
        pstate["prev_opp"].copy_(param_opp)
        pstate[momentum_key].copy_(buf)

    return buf


def sgd_step(param, grad, lr, precond_stuff, **kwargs):
    return grad


def sgd_momentum_step(param, grad, precond_stuff, save_proj_momentum=False, momentum=0.9, dampening=0.0, state_getter=lambda _: {}):
    pstate = state_getter(param)
    if "momentum_buffer" not in pstate or pstate["momentum_buffer"] is None or momentum == 0.0:
        return grad

    # GRADIENT CLIPPING FOR LLMS IS VERY IMPORTANT
    if "clipping_scale" in pstate:
        grad = grad.mul(pstate["clipping_scale"])

    buf = get_momentum(pstate, precond_stuff=precond_stuff, save_proj_momentum=save_proj_momentum)

    # Apply momentum to CLIPPED grad
    buf = buf.mul(momentum).add(grad, alpha=1 - dampening)  # get step for this param

    return buf


def adam_step(param, grad, precond_stuff, save_proj_momentum=False, betas=(0.9, 0.999), eps=1e-8, state_getter=lambda _: {}):
    pstate = state_getter(param)
    if pstate is None or "exp_avg" not in pstate or pstate["exp_avg"] is None:
        return grad

    # GRADIENT CLIPPING FOR LLMS IS VERY IMPORTANT
    if "clipping_scale" in pstate:
        grad = grad.mul(pstate["clipping_scale"])

    exp_avg = get_momentum(pstate, precond_stuff=precond_stuff, save_proj_momentum=save_proj_momentum, momentum_key="exp_avg")
    exp_avg_sq = pstate["exp_avg_sq"]
    step = pstate["step"]

    exp_avg = exp_avg.mul(betas[0]).add(grad, alpha=1 - betas[0])
    exp_avg_sq = exp_avg_sq.mul(betas[1]).add(grad.square(), alpha=1 - betas[1])
    bias_corr = sqrt(1 - betas[1] ** step) / (1 - betas[0] ** step)
    step = exp_avg.mul(bias_corr).div(exp_avg_sq.sqrt().add(eps))

    return step


def safe_inv(matrix):
    try:
        return torch.linalg.inv(matrix)
    except torch._C._LinAlgError:
        warning_msg = "Error inverting matrix!!!"
        global print_once
        if warning_msg not in print_once:
            print(warning_msg)
            print_once.add(warning_msg)
        # resort to identity when inverse fails
        return torch.eye(matrix.shape[0]).to(matrix)


def symmetric_matrix_pow(matrix, p, tol=1e-10):
    eigs, vecs = torch.linalg.eigh(matrix)
    # we assume that `vecs` is symmetric and eigs >= 0
    eigs[eigs <= tol].zero_()
    eigs[eigs > tol] = eigs[eigs > tol].pow(p)
    return vecs @ torch.diag(eigs) @ vecs.T


def symmetric_matrix_inv(matrix, tol=1e-10):
    return symmetric_matrix_pow(matrix, -1., tol=tol)


def symmetric_matrix_sqrt(matrix, tol=1e-10):
    return symmetric_matrix_pow(matrix, 0.5, tol=tol)


def symmetric_matrix_inv_sqrt(matrix, tol=1e-10):
    return symmetric_matrix_pow(matrix, -0.5, tol=tol)
