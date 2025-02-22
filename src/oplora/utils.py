import torch
from math import sqrt


def sgd_step(param, grad, lr, weight_decay=0.0):
    param = param.sub(grad, alpha=lr)
    if weight_decay > 0:
        param = param.sub(param, alpha=lr * weight_decay)
    return param


def sgd_momentum_step(param, grad, lr, momentum=0.9, dampening=0.0, weight_decay=0.0, state_getter=lambda _: {}):
    pstate = state_getter(param)
    if "momentum_buffer" not in pstate or pstate["momentum_buffer"] is None or momentum == 0.0:
        return sgd_step(param, grad, lr, weight_decay=weight_decay)

    momentum = 0.0  # XXX
    buf = pstate["momentum_buffer"]
    buf = buf.mul(momentum).add(grad, alpha=1 - dampening)
    param = param.sub(buf, alpha=lr)
    if weight_decay > 0:
        param = param.sub(param, alpha=lr * weight_decay)
    return param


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


def safe_inv(M, eps=1e-10):
    I = torch.eye(M.shape[0]).to(M)
    try:
        return torch.linalg.inv(M.add(I.mul(eps)))
    except torch._C._LinAlgError:
        return I.mul(1. / eps)
