import torch
from math import sqrt

print_once = set()


def _get_momentum(pstate, precond_stuff=None, param=None, save_proj_momentum=False, momentum_key="momentum_buffer"):
    buf = pstate[momentum_key]
    if precond_stuff is None:
        return buf

    which, precond, param_opp = precond_stuff

    # Project momentum on the subspace of the opposite layer
    interp = 0.0
    if "prev_opp" in pstate:
        prev_opp = pstate["prev_opp"]
        if which == "in":
            if "full_momentum_buffer" in pstate:
                buf1 = (precond @ prev_opp) @ buf
                buf2 = precond @ pstate["full_momentum_buffer"]
                buf = interp * buf1 + (1 - interp) * buf2
            elif "momentum_buffer_proj_out" in pstate:
                buf1 = (precond @ prev_opp) @ buf
                buf2 = (precond @ pstate["proj_out"]) @ pstate["momentum_buffer_proj_out"]
                buf = interp * buf1 + (1 - interp) * buf2
            elif "prev" in pstate:
                weight_in_prev, weight_out_prev = pstate["prev"]
                weight_in, weight_out = param, param_opp
                buf = (precond @ weight_out) @ weight_in - (precond @ weight_out_prev) @ weight_in_prev
            else:
                buf = (precond @ prev_opp) @ buf  # i.e., precond_in @ prev_out @ buf_in
        elif which == "out":
            if "full_momentum_buffer" in pstate:
                buf1 = buf @ (prev_opp @ precond)
                buf2 = pstate["full_momentum_buffer"] @ precond
                buf = interp * buf1 + (1 - interp) * buf2
            elif "momentum_buffer_proj_in" in pstate:
                buf1 = buf @ (prev_opp @ precond)
                buf2 = pstate["momentum_buffer_proj_in"] @ (pstate["proj_in"] @ precond)
                buf = interp * buf1 + (1 - interp) * buf2
            elif "prev" in pstate:
                weight_in_prev, weight_out_prev = pstate["prev"]
                weight_in, weight_out = param_opp, param
                buf = weight_out @ (weight_in @ precond) - weight_out_prev @ (weight_in_prev @ precond)
            else:
                buf = buf @ (prev_opp @ precond)  # i.e., buf_out @ prev_in @ precond_out
        else:
            raise NotImplementedError(which)
    elif save_proj_momentum:
        pstate["prev_opp"] = param_opp.clone()

    # SAVE MOMENTUM TO BUFFER (DO THIS ONCE PER BACKWARD)
    if save_proj_momentum:
        pstate["prev_opp"].copy_(param_opp)
        pstate[momentum_key].copy_(buf)

    return buf


def _get_momentum_proj(pstate, precond_stuff=None, save_proj_momentum=False, momentum_key="momentum_buffer"):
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
    elif save_proj_momentum:
        pstate["prev_opp"] = param_opp.clone()

    # SAVE MOMENTUM TO BUFFER (DO THIS ONCE PER BACKWARD)
    if save_proj_momentum:
        pstate["prev_opp"].copy_(param_opp)
        pstate[momentum_key].copy_(buf)

    return buf


def _get_momentum2(pstate, precond_stuff=None, save_proj_momentum=False, momentum_key="momentum_buffer"):
    buf = pstate[momentum_key]
    if precond_stuff is None:
        return buf

    which, precond, param_opp = precond_stuff
    alpha = 0.7  # ???

    if "prev_opp" not in pstate:
        if save_proj_momentum:
            pstate["prev_opp"] = param_opp.clone()
            pstate["prev_prev_opp"] = torch.zeros_like(param_opp)
            pstate["prev_prev_buf"] = torch.zeros_like(buf)
        return buf
    
    # P[t-1,t] = V[t-1]^T V[t] (V[t]^T V[t])^-1
    # prev_grad = g[t-1]
    # prev_buf = m[t-1]
    # prev_prev_buf = m[t-2]
    # param_opp = V[t]
    # prev_opp = V[t-1]
    # prev_prev_opp = V[t-1]
    # m[t] := g[t] + a * g[t-1] P[t,t+1] + a^2 * m[t-2] P[t-1,t+1]

    prev_buf = buf
    prev_prev_buf = pstate["prev_prev_buf"]
    prev_opp = pstate["prev_opp"]
    prev_prev_opp = pstate["prev_prev_opp"]
    prev_grad = pstate["prev_grad"]

    # Project momentum on the subspace of the opposite layer
    if which == "in":
        buf = (precond @ prev_opp) @ prev_grad + alpha * (precond @ prev_prev_opp) @ prev_prev_buf
    elif which == "out":
        buf = prev_grad @ (prev_opp @ precond) + alpha * prev_prev_buf @ (prev_prev_opp @ precond)
    else:
        raise NotImplementedError(which)

    # SAVE MOMENTUM TO BUFFER (DO THIS ONCE PER BACKWARD)
    if save_proj_momentum:
        pstate["prev_prev_buf"] = prev_buf.clone()
        pstate["prev_prev_opp"] = prev_opp.clone()
        pstate["prev_opp"] = param_opp.clone()
        pstate[momentum_key].copy_(buf)

    return buf


def _get_momentumK(grad, pstate, precond_stuff=None, save_proj_momentum=False, momentum_key="momentum_buffer"):
    buf = pstate[momentum_key]
    if precond_stuff is None:
        return buf

    alpha = 0.7
    max_prev = 10

    which, precond, param_opp = precond_stuff

    if "prev" not in pstate:
        if save_proj_momentum:
            pstate["prev"] = [{
                "grad": grad.clone(),
                "buf": torch.ones_like(buf).mul(1e5),
                "opp": param_opp.clone()
            }]
        return buf

    pstate["prev"][0]["buf"].copy_(pstate[momentum_key])

    buf = torch.zeros_like(buf)
    for i in range(len(pstate["prev"])):
        prev_opp = pstate["prev"][i]["opp"]
        prev_grad = pstate["prev"][i]["grad"]
        if i == (len(pstate["prev"]) - 1):
            prev_grad = pstate["prev"][i]["buf"]
        if which == "in":
            buf += (alpha ** i) * (precond @ prev_opp) @ prev_grad
        elif which == "out":
            buf += (alpha ** i) * prev_grad @ (prev_opp @ precond)
        else:
            raise NotImplementedError(which)

    if save_proj_momentum:
        pstate["prev"].insert(0, {
            "grad": grad.clone(),
            "buf": torch.ones_like(buf).mul(1e5),
            "opp": param_opp.clone()
        })
        pstate["prev"] = pstate["prev"][:max_prev]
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

    buf = _get_momentum(pstate, param=param, precond_stuff=precond_stuff, save_proj_momentum=save_proj_momentum)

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

    exp_avg = _get_momentum(pstate, precond_stuff=precond_stuff, save_proj_momentum=save_proj_momentum, momentum_key="exp_avg")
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
