import torch
from math import sqrt


def sgd_step(param, grad, lr, weight_decay=0.0):
    param = param.sub(grad, alpha=lr)
    if weight_decay > 0:
        param = param.sub(param, alpha=lr * weight_decay)
    return param


def _sgd_momentum_step(param, grad, lr, momentum=0.9, dampening=0.0, weight_decay=0.0, state_getter=lambda _: {}):
    pstate = state_getter(param)
    if "momentum_buffer" not in pstate or pstate["momentum_buffer"] is None or momentum == 0.0:
        return sgd_step(param, grad, lr, weight_decay=weight_decay)

    # momentum = 0.0  # XXX
    # if "my_steps" not in pstate:
    #     pstate["my_steps"] = 0
    # pstate["my_steps"] += 1
    # if pstate["my_steps"] < 1000:
    #     return param
    grad = grad.div(grad.norm().add(1e-6))

    buf = pstate["momentum_buffer"]
    buf = buf.mul(momentum).add(grad, alpha=1 - dampening)
    param = param.sub(buf, alpha=lr)
    if weight_decay > 0:
        param = param.sub(param, alpha=lr * weight_decay)
    return param


# TODO: FIX
def sgd_momentum_step(param, grad, precond_stuff, save_proj_momentum=False, momentum=0.9, dampening=0.0, weight_decay=0.0, state_getter=lambda _: {}):
    pstate = state_getter(param)
    if "momentum_buffer" not in pstate or pstate["momentum_buffer"] is None or momentum == 0.0:
        return grad

    buf = pstate["momentum_buffer"]

    # Apply projection to momentum
    which, precond, param_opp = precond_stuff
    if "prev_opp" in pstate:
        prev_opp = pstate["prev_opp"]
        if which == "in":
            buf = precond @ prev_opp @ buf  # i.e., precond_in @ prev_out @ buf_in
        elif which == "out":
            buf = buf @ prev_opp @ precond  # i.e., buf_out @ prev_in @ precond_out
        else:
            raise NotImplementedError(which)

    if save_proj_momentum:
        pstate["momentum_buffer"].copy_(buf)
        pstate["prev"] = param_opp.clone()

    buf = buf.mul(momentum).add(grad, alpha=1 - dampening)  # get step for this param

    # VERY IMPORTANT!
    if "scale_due_to_clipping" in pstate:
        buf = buf.mul(pstate["scale_due_to_clipping"])
    else:
        max_grad_norm = pstate.get("max_grad_norm", 1.0)
        # buf = buf.mul(min(max_grad_norm, max_grad_norm / buf.norm()))
        grad_norm = buf.norm()
        if grad_norm > max_grad_norm:
            buf = buf.mul(max_grad_norm / grad_norm)

    return buf


def adamw_step(param, grad, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, state_getter=lambda _: {}):
    pstate = state_getter(param)
    if pstate is None or "exp_avg" not in pstate or pstate["exp_avg"] is None:
        return sgd_step(param, grad, lr, weight_decay=weight_decay)

    betas = (0.0, betas[1])  # XXX
    exp_avg, exp_avg_sq, step = pstate["exp_avg"], pstate["exp_avg_sq"], pstate["step"]
    exp_avg = exp_avg.mul(betas[0]).add(grad, alpha=1 - betas[0])
    exp_avg_sq = exp_avg_sq.mul(betas[1]).add(grad.square(), alpha=1 - betas[1])
    lr_unbiased = lr * sqrt(1 - betas[1] ** step) / (1 - betas[0] ** step)
    param = param.addcdiv(exp_avg, exp_avg_sq.sqrt().add(eps), value=-lr_unbiased)
    if weight_decay > 0:
        param = param.sub(param, alpha=lr * weight_decay)
    return param


def safe_inv(matrix):
    try:
        return torch.linalg.inv(matrix)
    except torch._C._LinAlgError:
        # resort to identity when inverse fails
        return torch.eye(matrix.shape[0]).to(matrix)
