from math import sqrt


def sgd_step(param, grad, lr, weight_decay=0):
    param = param.sub(grad, alpha=lr)
    if weight_decay > 0:
        param = param.sub(param, alpha=lr * weight_decay)
    return param


def sgd_momentum_step(param, grad, lr, momentum=0.9, weight_decay=0, state=None):
    if state is None or state["exp_avg"] is None:
        return sgd_step(param, grad, lr, weight_decay=weight_decay)
    else:
        # TODO check name
        exp_avg = state["exp_avg"]
        exp_avg = exp_avg.add(grad, alpha=1 - momentum)
        param = param.sub(exp_avg, alpha=lr)
        if weight_decay > 0:
            param = param.sub(param, alpha=lr * weight_decay)
        return param


def adamw_step(param, grad, lr, betas=(0.9, 0.999), weight_decay=0, eps=1e-8, state=None):
    if state is None or state["exp_avg"] is None:
        return param.sub(grad, alpha=lr)
    else:
        exp_avg, exp_avg_sq, step = state["exp_avg"], state["exp_avg_sq"], state["step"]
        exp_avg = exp_avg.mul(betas[0]).add(grad, alpha=1 - betas[0])
        exp_avg_sq = exp_avg_sq.mul(betas[1]).add(grad.square(), alpha=1 - betas[1])
        lr_unbiased = lr * sqrt(1 - betas[1] ** step) / (1 - betas[0] ** step)
        denom = exp_avg_sq.sqrt().add(eps)
        param = param.addcdiv(exp_avg, denom, value=-lr_unbiased)
        if weight_decay > 0:
            param = param.sub(param, alpha=lr * weight_decay)
        return param
