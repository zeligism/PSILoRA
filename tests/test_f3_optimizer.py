import pytest
import torch
import torch.nn as nn

from src.models import LoRALinear
from src.psilora.optimizers import F3PSILoraOptimizer


def _reference_f3_first_step(
    model: LoRALinear,
    batches: list[torch.Tensor],
    *,
    lr: float,
    prox_reg: float,
    beta2: float,
    damping: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = model.weight.detach().to(dtype=torch.float32)
    weight_in = model.lora_A.detach().to(dtype=torch.float32).clone()
    weight_out = model.lora_B.detach().to(dtype=torch.float32).clone()
    metric_in = torch.ones(weight_in.shape[1], dtype=torch.float32)
    metric_out = torch.ones(weight_out.shape[0], dtype=torch.float32)
    metric_in_work = metric_in.add(damping).sqrt()
    metric_out_work = metric_out.add(damping).sqrt()

    grad_in = torch.zeros_like(weight_in)
    grad_out = torch.zeros_like(weight_out)
    input_stat = torch.zeros_like(metric_in)
    output_stat = torch.zeros_like(metric_out)
    batch_size = 0
    for batch in batches:
        x = batch.to(dtype=torch.float32)
        y = x @ weight.T + x @ weight_in.T @ weight_out.T
        grad_output = 2.0 * y / y.numel()
        grad_in.add_(((grad_output @ weight_out).T @ x) / metric_in_work.view(1, -1))
        grad_out.add_((grad_output.T @ (x @ weight_in.T)) / metric_out_work.view(-1, 1))
        input_stat.add_(x.square().sum(dim=0))
        output_stat.add_(grad_output.square().sum(dim=0))
        batch_size += int(x.shape[0])

    rank = weight_in.shape[0]
    eye = torch.eye(rank, dtype=torch.float32)
    prox = max(lr * prox_reg, 1e-5)
    scaled_weight_out = metric_out_work.view(-1, 1) * weight_out
    gram_out = weight_out.T @ scaled_weight_out
    pivot_in = gram_out @ weight_in
    pivot_in.add_(weight_in, alpha=prox)
    pivot_in.add_(grad_in, alpha=-lr)
    next_in = torch.linalg.solve(gram_out + eye * prox, pivot_in)

    scaled_weight_in = weight_in * metric_in_work.view(1, -1)
    gram_in = weight_in @ scaled_weight_in.T
    pivot_out = weight_out @ gram_in
    pivot_out.add_(weight_out, alpha=prox)
    pivot_out.add_(grad_out, alpha=-lr)
    next_out = torch.linalg.solve(gram_in + eye * prox, pivot_out.T).T

    next_metric_in = metric_in.mul(beta2).add(input_stat, alpha=(1.0 - beta2) / float(batch_size))
    next_metric_out = metric_out.mul(beta2).add(output_stat, alpha=(1.0 - beta2) * float(batch_size))
    return next_in, next_out, next_metric_in, next_metric_out


def test_f3_psilora_grad_accumulation_matches_lagged_reference() -> None:
    torch.manual_seed(7)
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with torch.no_grad():
        model.lora_B.normal_(mean=0.0, std=0.1)
    batches = [torch.randn(5, 4), torch.randn(3, 4)]
    lr = 0.05
    prox_reg = 1e-2
    beta2 = 0.9
    damping = 1e-4
    expected_in, expected_out, expected_metric_in, expected_metric_out = _reference_f3_first_step(
        model,
        batches,
        lr=lr,
        prox_reg=prox_reg,
        beta2=beta2,
        damping=damping,
    )

    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=lr,
        prox_reg=prox_reg,
        betas=(0.0, beta2),
        damping=damping,
        max_grad_norm=0.0,
    )
    for batch in batches:
        loss = model(batch).pow(2).mean()
        loss.backward()
    optimizer.step()

    assert torch.allclose(model.lora_A, expected_in, atol=1e-5, rtol=1e-5)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(optimizer.state[model.lora_A]["metric"], expected_metric_in, atol=1e-6, rtol=1e-6)
    assert torch.allclose(optimizer.state[model.lora_B]["metric"], expected_metric_out, atol=1e-6, rtol=1e-6)


def test_f3_psilora_interface_does_not_accept_fixed_path_args() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with pytest.raises(TypeError):
        F3PSILoraOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            lookahead_iters=0,
        )
    with pytest.raises(TypeError):
        F3PSILoraOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            metric_power=0.5,
        )


def test_f3_psilora_updates_non_lora_parameters_with_auxiliary_adam() -> None:
    torch.manual_seed(11)
    model = nn.Sequential(
        LoRALinear(in_features=4, out_features=3, rank=2, bias=False),
        nn.Linear(3, 1, bias=False),
    )
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        prox_reg=1e-2,
        betas=(0.0, 0.9),
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-2, "weight_decay": 0.0},
    )
    head = model[1]
    before = head.weight.detach().clone()

    loss = model(torch.randn(6, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert not torch.allclose(head.weight, before)
    assert "exp_avg" in optimizer.state[head.weight]


def test_f3_psilora_no_param_grad_path_disables_lora_param_grads() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        no_lora_autograd_grads=True,
    )

    assert model.lora_A.requires_grad is False
    assert model.lora_B.requires_grad is False

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()

    assert optimizer._f3_accumulators
    optimizer.step()
    assert model.lora_A.grad is None
    assert model.lora_B.grad is None
