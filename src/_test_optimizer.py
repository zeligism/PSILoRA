import torch


class SVDExtragradientSGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, **kwargs):
        defaults = dict(lr=lr, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure):
        loss = None
        assert closure is not None, "Closure must be provided for this optimizer."
        closure = torch.enable_grad()(closure)

        loss, project_back = closure()

        # for group in self.param_groups:
        #     momentum = group["momentum"] if "momentum" in group else 1.0
        #     for p in group['params']:
        #         self.state[p]["prev"] = p.data.clone()
        #         if p.grad is None:
        #             continue
                # if "momentum_buffer" not in self.state[p]:
                #     self.state[p]["momentum_buffer"] = p.grad.clone().detach()
                # buf = self.state[p]["momentum_buffer"]
                # buf.mul_(momentum).add_(p.grad, alpha=momentum)
        #         p.sub_(buf, alpha=group['lr'])

        # project_back()

        # Solve SVDLoRA subproblem: x_k = P(y_k)
        for group in self.param_groups:
            momentum = group.get("momentum", 0.0)
            for p in group['params']:
                if p.grad is None:
                    continue
                if "momentum_buffer" not in self.state[p]:
                    self.state[p]["momentum_buffer"] = p.grad.clone().detach()
                buf = self.state[p]["momentum_buffer"]
                buf.mul_(momentum).add_(p.grad, alpha=momentum)
                # buf = p.grad
                p.sub_(buf, alpha=group['lr'])
        project_back()

        # Save last iterate after projection, run heavy-ball momentum (a la FISTA)
        for group in self.param_groups:
            t_k = group.get("t_k", 1.0)
            group["t_k"] = (1 + (1 + 4 * t_k ** 2) ** 0.5) / 2
            alpha = (t_k - 1) / group["t_k"]
            alpha = 0.0  # XXX
            for p in group['params']:
                if p.grad is None:
                    continue
                if "prev" not in self.state[p]:
                    self.state[p]["prev"] = p.data.clone()
                delta = p.data - self.state[p]["prev"]  # x_{k+1} - x_k
                self.state[p]["prev"] = p.data.clone()  # save x_{k+1}
                p.add_(delta, alpha=alpha)  # y_{k+1} = x_{k+1} + alpha_k * (x_{k+1} - x_k)

        return loss