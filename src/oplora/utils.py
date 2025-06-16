import torch

printed_once = set()


def sgd_step(*args, **kwargs):
    raise NotImplementedError


def sgd_momentum_step(*args, **kwargs):
    raise NotImplementedError


def adam_step(*args, **kwargs):
    raise NotImplementedError


def safe_inv(matrix):
    try:
        return torch.linalg.inv(matrix)
    except torch._C._LinAlgError:
        global printed_once
        from logging import warning
        warning_msg = hash("Error inverting matrix!!!")
        if warning_msg not in printed_once:
            warning(warning_msg)
            printed_once.add(warning_msg)
        # resort to identity when inverse fails
        return torch.eye(matrix.shape[0]).to(matrix)
