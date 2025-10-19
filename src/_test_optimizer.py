import torch


class SVDLoRAFISTA(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, **kwargs):
        defaults = dict(lr=lr, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure):
        loss = None
        assert closure is not None, "Closure must be provided for this optimizer."
        closure = torch.enable_grad()(closure)

        # Save last iterate after projection, run heavy-ball momentum (a la FISTA)
        for group in self.param_groups:
            t_k = group.get("t_k", 1.0)
            group["t_k"] = (1 + (1 + 4 * t_k * t_k) ** 0.5) / 2
            alpha = (t_k - 1) / group["t_k"]
            # alpha = 0.9  # XXX
            for p in group['params']:
                if "prev" not in self.state[p]: 
                    self.state[p]["prev"] = p.data.clone()
                delta = p.data - self.state[p]["prev"]  # x_{k} - x_{k-1}
                self.state[p]["prev"] = p.data.clone()  # save x_{k}
                p.add_(delta, alpha=alpha)  # y_{k} = x_{k} + alpha_{k-1} * (x_{k} - x_{k-1})

        loss, project_back = closure()

        # Solve SVDLoRA subproblem: x_k = P(y_k)
        for group in self.param_groups:
            group["momentum"] = 0.0
            momentum = group.get("momentum", 0.0)
            for p in group['params']:
                if p.grad is None:
                    continue
                self.state[p]["meow"] = p.data.clone()
                if "momentum_buffer" not in self.state[p]:
                    buf = self.state[p]["momentum_buffer"] = torch.clone(p.grad).detach()

                if momentum > 0:
                    buf = self.state[p]["momentum_buffer"]
                    p.sub_(buf, alpha=group['lr'])
                else:
                    p.sub_(p.grad, alpha=group['lr'])

        project_back()

        # # Update momentum buffer after projection
        # for group in self.param_groups:
        #     if (momentum := group.get("momentum", 0.0)) == 0.0:
        #         continue
        #     for p in group['params']:
        #         if p.grad is None:
        #             continue
        #         # delta = (self.state[p]["meow"] - p.data) / group['lr']
        #         delta = p.grad
        #         buf = self.state[p]["momentum_buffer"]
        #         buf.mul_(momentum).add_(delta.mul(1 - momentum))

        return loss


class SVDLoRAAPGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, **kwargs):
        defaults = dict(lr=lr, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure):
        loss = None
        assert closure is not None, "Closure must be provided for this optimizer."
        closure = torch.enable_grad()(closure)

        # Lookahead
        for group in self.param_groups:
            group["alpha"] = 0.9
            alpha = group.get("alpha", 1.0)
            for p in group['params']:
                param_step = self.state[p].get("param_step", p.data.clone())
                self.state[p]["prev"] = p.data.clone()  # save x_{k}
                p.add_(param_step - p.data, alpha=alpha)  # y_{k} = x_{k} + alpha_{k} * (z_{k} - x_{k})

        loss, project_back = closure()

        # Solve SVDLoRA subproblem: x_k = P(y_k)
        for group in self.param_groups:
            alpha = group.get("alpha", 1.0)
            for p in group['params']:
                if "param_step" not in self.state[p]:
                    self.state[p]["param_step"] = p.data.clone()
                if p.grad is None:
                    continue
                param_step = self.state[p]["param_step"]
                param_step.sub_(p.grad, alpha=group['lr'] / alpha)  # z_{k+1} = z_{k} - lr * grad(y_{k})

        project_back()

        for group in self.param_groups:
            alpha = group.get("alpha", 1.0)
            # group["alpha"] = alpha * ((alpha ** 2 + 4) ** 0.5 - alpha) / 2
            for p in group['params']:
                prev = self.state[p]["prev"]
                param_step = self.state[p]["param_step"]
                p.copy_(prev).add_(param_step - prev, alpha=alpha)  # x_{k+1} = x_{k} + alpha_{k} * (z_{k+1} - x_{k})

        project_back()

        return loss


# ===========================================================================================

from src.oplora.optimizer import OPLoraOptimizerBase


@torch.no_grad()
def _orthogonal_complement(G, U, V):
    """
    G_perp = G - U(U^T G) - (G V) V^T + U(U^T G V) V^T
    """
    G_perp = G.clone()
    G_perp -= U @ (U.T @ G)
    G_perp -= (G @ V) @ V.T
    G_perp += U @ (U.T @ G @ V) @ V.T
    return G_perp


@torch.no_grad()
def _orth(A):
    """Orthonormalize columns of A (thin QR)."""
    if A.numel() == 0:
        return A
    Q, _ = torch.linalg.qr(A, mode='reduced')
    return Q


@torch.no_grad()
def _top_svd(A, r: int):
    U, S, Vt = torch.linalg.svd(A, full_matrices=False)
    return U[:, :r].contiguous(), S[:r].contiguous(), Vt[:r, :].T.contiguous()


@torch.no_grad()
def ht_update(
    U,
    S,
    V,
    G,
    lr,
    r,
    M = None,
    union_take: int = None,
    ):
    m, n = G.shape
    union_take = r if union_take is None else min(union_take, m, n)

    # Thin QR
    Uq, Ru = torch.linalg.qr(U, mode='reduced')
    Vq, Rv = torch.linalg.qr(V, mode='reduced')
    # Push into small core (r x r)
    Uc, Sc, Vct = torch.linalg.svd(Ru @ torch.diag(S) @ Rv.T, full_matrices=False)
    U = Uq @ Uc
    V = Vq @ Vct.T
    S = Sc

    # Proxy
    full_step = (U @ torch.diag(S) @ V.T) - lr * G
    if M is not None:
        full_step -= lr * M

    # Find new directions from the orthogonal complement of current subspace
    G_perp = _orthogonal_complement(G, U, V)
    Ug, _, Vg = _top_svd(G_perp, union_take)

    # Optionally add momentum directions too (orthogonal part)
    U_union = torch.cat([U, Ug], dim=1)
    V_union = torch.cat([V, Vg], dim=1)
    if M is not None:
        M_perp = _orthogonal_complement(M, U, V)
        Um, _, Vm = _top_svd(M_perp, union_take)
        U_union = torch.cat([U_union, Um], dim=1)
        V_union = torch.cat([V_union, Vm], dim=1)

    # Active subspace bases
    U_union, V_union = _orth(U_union), _orth(V_union)

    # Debias
    full_step_core = U_union.T @ full_step @ V_union

    # Hard-threshold back to rank r
    Uc, Sc, Vtc = torch.linalg.svd(full_step_core, full_matrices=False)
    k = min(r, Sc.numel())
    U_new = U_union @ Uc[:, :k]
    S_new = Sc[:k].contiguous()
    V_new = V_union @ Vtc[:k, :].T

    # Enforce deterministic signs
    # sgn = torch.sign(torch.clamp(V_new[0:1, :], min=-1, max=1))
    # sgn[sgn == 0] = 1
    # U_new = U_new * sgn
    # V_new = V_new * sgn

    return U_new.contiguous(), S_new.contiguous(), V_new.contiguous()


@torch.no_grad()
def acc_iht_exact_support_step(U, S, Vt, G, lr: float, r: int, M=None, r_mult: int = 2):
    # Project gradient to complement of current support:
    V = Vt.T
    G_perp = _orthogonal_complement(G, U, V)
    Ug, _, Vgt = torch.linalg.svd(G_perp, full_matrices=False)
    Ug = Ug[:, :r*r_mult].contiguous()
    Vg = Vgt.T[:, :r*r_mult].contiguous()
    # Union span and orthonormalize
    Uf = _orth(torch.cat([U, Ug], dim=1))
    Vf = _orth(torch.cat([V, Vg], dim=1))
    if M is not None:
        M_perp = _orthogonal_complement(M, U, V)
        Um, _, Vmt = torch.linalg.svd(M_perp, full_matrices=False)
        Um = Um[:, :r*r_mult].contiguous()
        Vm = Vmt.T[:, :r*r_mult].contiguous()
        Uf = _orth(torch.cat([Uf, Um], dim=1))
        Vf = _orth(torch.cat([Vf, Vm], dim=1))
    
    # ---- Step 5: Restricted gradient step on 𝒯_i ----
    # GG = Uf @ (Uf.T @ G @ Vf) @ Vf.T
    GG = (Uf @ (Uf.T @ G) + (G @ Vf) @ Vf.T) / 2
    next = U @ torch.diag(S) @ Vt - lr * GG

    U_next, S_next, Vt_next = torch.linalg.svd(next, full_matrices=False)
    U_next, S_next, Vt_next = U_next[:, :r], S_next[:r], Vt_next[:r, :]

    return U_next, S_next, Vt_next


class SVDLoraNewOptimizer(OPLoraOptimizerBase):
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        lr: float = 1e-3,
        momentum: float = 0.0,
        rank: int = 1,
        fista_acceleration: bool = False,
        **kwargs,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            rank=rank,
            fista_acceleration=fista_acceleration,
        )
        super().__init__(model, defaults)

    @torch.no_grad()
    def step(self, closure):
        loss = None
        assert closure is not None, "Closure must be provided for this optimizer."
        closure = torch.enable_grad()(closure)

        # Init
        for group in self.param_groups:
            r = group["rank"]
            group["step"] = group.get("step", 0) + 1
            group["momentum"] = 0.0  # XXX
            # TODO: WHY DOES THIS CONVERGE???
            GOLD = True
            group.setdefault("freq", 1.0)
            # python -m src.run batch_size=64 momentum=0.75 method=full optimizer=svdlora_new lr=0.04 seed=2 experiment=test_linear_accel task=linear identifier=svdlora_new trainer._target_=src.basic_trainer.TrainerWithClosure num_epochs=200
            for p in group['params']:
                pstate = self.state[p]
                if 'U' not in pstate:
                    U, S, Vt = torch.linalg.svd(p.data, full_matrices=False)
                    pstate['U'], pstate['S'], pstate['Vt'] = U[:, :r], S[:r], Vt[:r, :]
                    p.copy_(U[:, :r] @ torch.diag(S[:r]) @ Vt[:r, :])
                if 'M' not in pstate:
                    pstate['M'] = torch.zeros_like(p.data)

        # Save last iterate after projection, run heavy-ball momentum (a la FISTA)
        for group in self.param_groups:
            is_accum = group["step"] % group["freq"] != 0
            if not group.get("fista_acceleration", False) or is_accum:
                continue
            t_k = group.get("t_k", 1.0)
            group["t_k"] = (1 + (1 + 4 * t_k * t_k) ** 0.5) / 2
            alpha = (t_k - 1) / group["t_k"]
            # alpha = 0.9  # XXX
            for p in group['params']:
                if "prev" not in self.state[p]: 
                    self.state[p]["prev"] = p.data.clone()
                delta = p.data - self.state[p]["prev"]  # x_{k} - x_{k-1}
                self.state[p]["prev"] = p.data.clone()  # save x_{k}
                p.add_(delta, alpha=alpha)  # y_{k} = x_{k} + alpha_{k-1} * (x_{k} - x_{k-1})

        loss, _ = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group["momentum"]
            r = group["rank"]
            for p in group['params']:
                pstate = self.state[p]
                if p.grad is None:
                    continue

                M = pstate['M']

                GOLD = True

                # if GOLD:
                #     # This works
                #     if momentum > 0:
                #         M.mul_(momentum).add_(p.grad)
                #         p_next = p.sub(M, alpha=lr)
                #     else:
                #         p_next = p.sub(p.grad, alpha=lr)
                #     U, S, Vt = torch.linalg.svd(p_next, full_matrices=False)
                #     if group["step"] % group["freq"] == 0:
                #         U, S, Vt = U[:, :r], S[:r], Vt[:r, :]
                if GOLD:
                    self.state[p]["accumG"] = self.state[p].get("accumG", torch.zeros_like(p.grad)).add(p.grad)
                    if group["step"] % group["freq"] == 0:
                        avgG = self.state[p]["accumG"] / group["freq"]
                        if momentum > 0:
                            M.mul_(momentum).add_(avgG)
                            p_next = p.sub(M, alpha=lr)
                        else:
                            p_next = p.sub(avgG, alpha=lr)
                        U, S, Vt = torch.linalg.svd(p_next, full_matrices=False)
                        U, S, Vt = U[:, :r], S[:r], Vt[:r, :]
                        self.state[p]["accumG"].zero_()
                    else:
                        U, S, Vt = torch.linalg.svd(p, full_matrices=False)
                else:
                    U, S, Vt = torch.linalg.svd(p, full_matrices=False)
                    if momentum > 0:
                        U, S, Vt = acc_iht_exact_support_step(U, S, Vt, p.grad, lr, r, M=M.mul(momentum))
                        M.mul_(momentum).add_(p.grad)
                    else:
                        U, S, Vt = acc_iht_exact_support_step(U, S, Vt, p.grad, lr, r)

                p.copy_(U @ torch.diag(S) @ Vt)

        return loss