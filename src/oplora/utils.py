import torch

DEBUG = False
printed_once = set()


def sgd_step(*args, **kwargs):
    raise NotImplementedError


def sgd_momentum_step(*args, **kwargs):
    raise NotImplementedError


def adam_step(*args, **kwargs):
    raise NotImplementedError


def safe_inv(matrix, eps=1e-8):
    # matrix = matrix + torch.eye(matrix.shape[0]).to(matrix).mul(eps)
    # return torch.linalg.inv(matrix)
    try:
        matrix_inv = torch.linalg.inv(matrix)
    except torch._C._LinAlgError:
        global printed_once
        from logging import warning
        warning_msg = "Error inverting matrix!!!"
        if warning_msg not in printed_once:
            warning(warning_msg)
            printed_once.add(warning_msg)
        # resort to identity when inverse fails
        matrix_inv = torch.eye(matrix.shape[0]).to(matrix)

    return matrix_inv


def subspace_iteration(
    *args,
    is_alternating=True,
    **kwargs
    ) -> tuple[torch.Tensor]:
    if is_alternating:
        return subspace_iteration_alt(*args, **kwargs)
    else:
        return subspace_iteration_sim(*args, **kwargs)


def subspace_iteration_alt(
    weight_in,
    weight_out,
    inputs,
    grad_output,
    D_in,
    D_out,
    lr=1.0,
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

    # We will apply weight decay projection to the _initial_ weights
    weight_in_wd = weight_in
    weight_out_wd = weight_out

    # Pay extra attention to the _t suffix, these are the lookahead weights / estimate solutions
    weight_in_t = weight_in
    weight_out_t = weight_out

    grad_weight_in = None
    grad_weight_out = None
    eye = torch.eye(weight_in.shape[0]).to(weight_in)  # I_r

    # print(D_in.shape)
    # print(D_out.shape)
    # print(weight_in.shape)
    # print(weight_out.shape)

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
        # print(i)
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            scale_out = safe_inv((weight_out_t.T @ D_out @ weight_out_t + eye.mul(lr * lmbd_in)))
            precond_in = scale_out @ weight_out_t.T
            precond_grad_output_T = precond_in @ grad_output.T
            grad_weight_in = precond_grad_output_T @ inputs
            D_in_inv = safe_inv((D_in + torch.eye(D_in.shape[0]).to(D_in).mul(lr * lmbd_in)))
            grad_weight_in = grad_weight_in @ D_in_inv

            if weight_decay_projection:
                crosscov_out = (weight_out_t.T @ D_out @ weight_out + eye.mul(lr * lmbd_in))
                weight_in_wd = (scale_out @ crosscov_out) @ weight_in

            if joint_space_correction and grad_weight_out is not None:
                grad_weight_in_out = precond_grad_output_T @ precond_input
                grad_weight_in -= 0.5 * grad_weight_in_out @ weight_in_t

            weight_in_t = weight_in_wd.sub(grad_weight_in, alpha=lr * clip_scale)

            if DEBUG:
                _debug(scale_out, precond_in, precond_grad_output_T, grad_weight_in, crosscov_out, weight_in_wd, weight_in_t)
        else:
            # ---------- Weight out ---------- #
            scale_in = safe_inv((weight_in_t @ D_in @ weight_in_t.T + eye.mul(lr * lmbd_out)))
            precond_out = weight_in_t.T @ scale_in
            precond_input = inputs @ precond_out
            grad_weight_out = grad_output.T @ precond_input
            D_out_inv = safe_inv((D_out + torch.eye(D_out.shape[0]).to(D_out).mul(lr * lmbd_out)))
            grad_weight_out = D_out_inv @ grad_weight_out

            if weight_decay_projection:
                crosscov_in = (weight_in @ D_in @ weight_in_t.T + eye.mul(lr * lmbd_out))
                weight_out_wd = weight_out @ (crosscov_in @ scale_in)

            if joint_space_correction and grad_weight_in is not None:
                grad_weight_in_out = precond_grad_output_T @ precond_input
                grad_weight_out -= 0.5 * weight_out_t @ grad_weight_in_out

            weight_out_t = weight_out_wd.sub(grad_weight_out, alpha=lr * clip_scale)

            if DEBUG:
                _debug(scale_in, precond_out, precond_input, grad_weight_out, crosscov_in, weight_out_wd, weight_out_t)
    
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


def _spd_solve(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # Try Cholesky with jitter; fall back to solve, then pinv.
    n = A.shape[-1]
    I = torch.eye(n, dtype=A.dtype, device=A.device)
    for k in range(3):
        try:
            L, info = torch.linalg.cholesky_ex(A + (eps * (10**k)) * I)
            if int(info) == 0:
                return torch.cholesky_solve(B, L)
        except RuntimeError:
            pass
    # Fallbacks if not SPD enough
    try:
        return torch.linalg.solve(A, B)
    except RuntimeError:
        return torch.linalg.pinv(A) @ B


# def _solve(A, B, inv_free=True):
#     if inv_free:
#         return _spd_solve(A, B)
#     else:
#         return torch.linalg.inv(A) @ B


def _solve(A: torch.Tensor, B: torch.Tensor, inv_free: bool) -> torch.Tensor:
    if inv_free:
        n = A.shape[-1]
        I = torch.eye(n, dtype=A.dtype, device=A.device)
        L, info = torch.linalg.cholesky_ex(A + I.mul(1e-6))
        if int(info) == 0:
            return torch.cholesky_solve(B, L)
        # Fallback
        return torch.linalg.solve(A, B)

    return torch.linalg.inv(A) @ B


def _solve_sqrt(A: torch.Tensor, B: torch.Tensor, inv_free: bool) -> torch.Tensor:
    return _solve(sqrtm_newton_schulz(A), B, inv_free=inv_free)


@torch.jit.script
def low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    start_turn: str = "in",
    num_iters: int = 0,
    lmbd: float = 0.0,
    lmbd_in: float = 0.0,  # TODO: remove
    lmbd_out: float = 0.0,  # TODO: remove
    tol: float = 0.0,  # TODO: test
    mix: float = 0.0,  # TODO: remove
    inv_free: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:

    # Handle choice of weight decay param
    lmbd_in = max(lmbd_in, lmbd)
    lmbd_out = max(lmbd_out, lmbd)

    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    weight_in_t, weight_out_t = weight_in.clone(), weight_out.clone()
    eye_r = torch.eye(weight_in_t.shape[0]).to(weight_in_t)

    for i in range(int(2 * (num_iters + 1))):
        prev_in  = weight_in_t.clone()
        prev_out = weight_out_t.clone()

        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            proj_weight_in = weight_in.mul(lmbd_in)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                proj_weight_in.add_((weight_out_t.T @ factor_out) @ factor_in, alpha=coeff)
            weight_in_sol = _solve(weight_out_t.T @ weight_out_t + eye_r.mul(lmbd_in), proj_weight_in, inv_free=inv_free)
            weight_in_t = mix * weight_in_t + (1.0 - mix) * weight_in_sol

        else:
            # ---------- Weight out ---------- #
            proj_weight_out = weight_out.mul(lmbd_out)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                proj_weight_out.add_(factor_out @ (factor_in @ weight_in_t.T), alpha=coeff)
            weight_out_sol = _solve(weight_in_t @ weight_in_t.T + eye_r.mul(lmbd_out), proj_weight_out.T, inv_free=inv_free).T
            weight_out_t = mix * weight_out_t + (1.0 - mix) * weight_out_sol

        # ---- Early stop ----
        if tol > 0:
            rel_change = max(
                (weight_in_t - prev_in).norm()  / (prev_in.norm() + 1e-12),
                (weight_out_t - prev_out).norm() / (prev_out.norm() + 1e-12),
            )
            if rel_change < tol:
                break

    return weight_in_t, weight_out_t


# @torch.jit.script
def sqrtm_newton_schulz(A: torch.Tensor, num_iters: int = 6, eps: float = 1e-6) -> torch.Tensor:
    """
    Fast matrix square-root via Newton–Schulz iteration.
    Args
    ----
    A : (..., n, n)  Symmetric positive-definite (SPD) or at least
                     with eigenvalues in the open right-half plane.
    num_iters : int  Number of NS iterations (5-8 is usually enough).
    eps : float      Jitter added to the diagonal when A is close to
                     singular to keep things stable.

    Returns
    -------
    (..., n, n)  Matrix square-root of A.
    """

    # Add a tiny ridge if the input might be poorly conditioned
    if eps > 0:
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        A = A + eps * eye

    # Frobenius-norm scaling (Higham 1986) – improves convergence
    normA = A.flatten(-2).norm(p=2, dim=-1)  # (...,)
    Y = A / normA[..., None, None].add(eps)      # (..., n, n)
    I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    I = I.expand_as(Y)
    Z = I.clone()

    for _ in range(num_iters):
        # Newton–Schulz transform
        T = 0.5 * (3.0 * I - Z @ Y)   # (..., n, n)
        Y = Y @ T                     # (..., n, n)
        Z = T @ Z                     # (..., n, n)

    return Y * torch.sqrt(normA)[..., None, None]   # rescale


# @torch.jit.script
def sqrtm_spd(A: torch.Tensor,
              num_iters: int = 6,
              eps: float = 1e-5) -> torch.Tensor:
    """
    Newton-Schulz √ with built-in guards against tiny / bad inputs.
    Returns I when ‖A‖_F is essentially zero.
    """
    n = A.shape[-1]
    I = torch.eye(n, dtype=A.dtype, device=A.device)

    # 1. Symmetrise – tolerates the usual fp noise
    A = 0.5 * (A + A.mT)

    # 2. Ensure there is *some* energy to scale by
    frob = A.flatten(-2).norm(dim=-1)          # (...)
    small = frob < 10 * eps
    frob = torch.where(small, torch.ones_like(frob), frob)

    # 3. Normal Newton–Schulz
    Y = A / frob[..., None, None] + eps * I
    Z = I.expand_as(Y)
    for _ in range(num_iters):
        T = 0.5 * (3. * I - Z @ Y)
        Y = Y @ T
        Z = T @ Z

    Y = Y * torch.sqrt(frob)[..., None, None]

    # 4. For the truly zero matrices just hand back I
    if small.any():
        Y = torch.where(small[..., None, None], I, Y)

    return Y


# @torch.jit.script
# def scaled_low_rank_sum(
#     factors: list[tuple[torch.Tensor, torch.Tensor]],
#     coefficients: list[float],
#     metrics: tuple[torch.Tensor, torch.Tensor],
#     start_turn: str = "in",
#     num_iters: int = 0,
#     lmbd: float = 0.0,
#     lmbd_in: float = 0.0,  # TODO: remove
#     lmbd_out: float = 0.0,  # TODO: remove
#     tol: float = 0.0,  # TODO: test
#     mix: float = 0.0,  # TODO: remove
#     inv_free: bool = True,
# ) -> tuple[torch.Tensor, torch.Tensor]:

#     # Handle choice of weight decay param
#     lmbd_in = max(lmbd_in, lmbd)
#     lmbd_out = max(lmbd_out, lmbd)

#     assert len(factors) >= 2, "factors must be a list of at least two tuples"
#     assert len(factors) == len(coefficients), "coefficients must match the number of factors"

#     # Pay extra attention to the _t suffix, these are the lookahead weights
#     weight_in, weight_out = factors[0]
#     weight_in_t, weight_out_t = weight_in.clone(), weight_out.clone()
#     eye_r = torch.eye(weight_in_t.shape[0]).to(weight_in_t)
#     metric_in, metric_out = metrics

#     for i in range(int(2 * (num_iters + 1))):
#         prev_in  = weight_in_t.clone()
#         prev_out = weight_out_t.clone()

#         if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
#             # ---------- Weight in ---------- #
#             pivot = weight_in.mul(lmbd_in) + (weight_out_t.T @ weight_out) @ weight_in.mul(coefficients[0])
#             delta = pivot.clone().zero_()
#             for coeff, (factor_in, factor_out) in zip(coefficients[1:], factors[1:]):
#                 delta.add_(coeff * (weight_out_t.T @ factor_out) @ factor_in)
#             delta = _solve(metric_in, delta.T, inv_free=inv_free).T
#             sol = _solve(weight_out_t.T @ metric_out @ weight_out_t + eye_r.mul(lmbd_in), pivot.add(delta), inv_free=inv_free)
#             weight_in_t = mix * weight_in_t + (1.0 - mix) * sol

#         else:
#             # ---------- Weight out ---------- #
#             pivot = weight_out.mul(lmbd_out) + weight_out.mul(coefficients[0]) @ (weight_in @ weight_in_t.T)
#             delta = pivot.clone().zero_()
#             for coeff, (factor_in, factor_out) in zip(coefficients[1:], factors[1:]):
#                 delta.add_(coeff * factor_out @ (factor_in @ weight_in_t.T))
#             delta = _solve(metric_out, delta, inv_free=inv_free)
#             sol = _solve(weight_in_t @ metric_in @ weight_in_t.T + eye_r.mul(lmbd_out), pivot.add(delta).T, inv_free=inv_free).T
#             weight_out_t = mix * weight_out_t + (1.0 - mix) * sol

#         # ---- Early stop ----
#         if tol > 0:
#             rel_change = max(
#                 (weight_in_t - prev_in).norm()  / (prev_in.norm() + 1e-12),
#                 (weight_out_t - prev_out).norm() / (prev_out.norm() + 1e-12),
#             )
#             if rel_change < tol:
#                 break

#     return weight_in_t, weight_out_t


@torch.jit.script
def scaled_low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    metrics: tuple[torch.Tensor, torch.Tensor],
    start_turn: str = "in",
    num_iters: int = 0,
    lmbd: float = 0.0,
    lmbd_in: float = 0.0,  # TODO: remove
    lmbd_out: float = 0.0,  # TODO: remove
    tol: float = 0.0,  # TODO: test
    mix: float = 0.0,  # TODO: remove
    inv_free: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:

    # Handle choice of weight decay param
    lmbd_in = max(lmbd_in, lmbd)
    lmbd_out = max(lmbd_out, lmbd)

    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    # input, grad_output_T = factors[1]
    # _, lr = coefficients
    weight_in_t, weight_out_t = weight_in.clone(), weight_out.clone()
    eye_r = torch.eye(weight_in_t.shape[0]).to(weight_in_t)
    metric_in, metric_out = metrics

    # # grad = grad_output_T @ input
    # pinput = _solve(metric_in, input.T, inv_free=inv_free).T
    # pgrad_output_T = _solve(metric_out, grad_output_T, inv_free=inv_free)
    pfactors = [
        (
            _solve(metric_in, factor_in.T, inv_free=inv_free).T,
            _solve(metric_out, factor_out, inv_free=inv_free),
        )
        for factor_in, factor_out in factors[1:]
    ]

    for i in range(int(2 * (num_iters + 1))):
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            pivot = weight_in.mul(lmbd_in) + (weight_out_t.T @ metric_out @ weight_out) @ weight_in
            for coeff, (factor_in, factor_out), (pfactor_in, pfactor_out) in zip(coefficients[1:], factors[1:], pfactors):
                pivot.add_(
                    (weight_out_t.T @ factor_out) @ pfactor_in,
                    alpha=coeff
                )
            weight_in_t = _solve(
                weight_out_t.T @ metric_out @ weight_out_t + eye_r.mul(lmbd_in),
                # pivot.add((weight_out_t.T @ grad_output_T) @ pinput, alpha=lr),
                pivot,
                inv_free=inv_free
            )

        else:
            # ---------- Weight out ---------- #
            pivot = weight_out.mul(lmbd_out) + weight_out @ (weight_in @ metric_in @ weight_in_t.T)
            for coeff, (factor_in, factor_out), (pfactor_in, pfactor_out) in zip(coefficients[1:], factors[1:], pfactors):
                pivot.add_(
                    pfactor_out @ (factor_in @ weight_in_t.T),
                    alpha=coeff
                )
            weight_out_t = _solve(
                weight_in_t @ metric_in @ weight_in_t.T + eye_r.mul(lmbd_out),
                # pivot.add(pgrad_output_T @ (input @ weight_in_t.T), alpha=lr).T,
                pivot.T,
                inv_free=inv_free
            ).T

    return weight_in_t, weight_out_t


def naive_orthogonalize(G) -> torch.Tensor:
    U, S, Vt = torch.linalg.svd(G, full_matrices=False)
    return U, Vt