import logging
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def _iter_lora_modules(model):
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "r"):
            yield name, module


def _get_base_weight(module):
    base_layer = module.get_base_layer() if hasattr(module, "get_base_layer") else module.base_layer
    return base_layer.weight


def _to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, Mapping):
        return {k: _to_device(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [_to_device(v, device) for v in value]
    return value


@torch.no_grad()
def _broadcast_module_params(module, src=0):
    if not (dist.is_available() and dist.is_initialized()):
        return
    for parameter in module.parameters(recurse=False):
        dist.broadcast(parameter.data, src=src)
    for buffer in module.buffers(recurse=False):
        dist.broadcast(buffer.data, src=src)


@torch.no_grad()
def _broadcast_lora_params(lora_modules, src=0):
    if not (dist.is_available() and dist.is_initialized()):
        return
    for _, module in lora_modules:
        adapter_names = sorted(set(module.lora_A.keys()) & set(module.lora_B.keys()))
        for adapter_name in adapter_names:
            _broadcast_module_params(module.lora_A[adapter_name], src=src)
            _broadcast_module_params(module.lora_B[adapter_name], src=src)


def _logical_weight_grad(module):
    grad = _get_base_weight(module).grad
    if grad is None:
        raise RuntimeError("LoRA-One expected a gradient on the wrapped base weight, but none was found.")
    if getattr(module, "fan_in_fan_out", False):
        grad = grad.T
    return grad


@torch.no_grad()
def _initialize_module_from_gradient(module, logical_grad, gamma):
    if gamma <= 0:
        raise ValueError(f"LoRA-One requires `gamma > 0`, got {gamma}.")

    neg_grad = -logical_grad.to(dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(neg_grad, full_matrices=False)
    adapter_names = sorted(set(module.lora_A.keys()) & set(module.lora_B.keys()))

    for adapter_name in adapter_names:
        rank = module.r[adapter_name]
        rank = min(rank, U.shape[1], Vh.shape[0])

        lora_a = module.lora_A[adapter_name].weight
        lora_b = module.lora_B[adapter_name].weight
        lora_a.zero_()
        lora_b.zero_()

        if rank == 0:
            continue

        sigma = torch.sqrt(S[:rank].clamp_min(0.0) / gamma)
        init_b = U[:, :rank] * sigma.unsqueeze(0)
        init_a = sigma.unsqueeze(1) * Vh[:rank, :]

        lora_b[:, :rank].copy_(init_b.to(device=lora_b.device, dtype=lora_b.dtype))
        lora_a[:rank, :].copy_(init_a.to(device=lora_a.device, dtype=lora_a.dtype))

        if getattr(module.lora_B[adapter_name], "bias", None) is not None:
            module.lora_B[adapter_name].bias.zero_()


def initialize_lora_one(model, train_dataset, data_collator, training_args, log=None):
    if not training_args.use_lora_one:
        return

    log = log or logger
    if train_dataset is None:
        raise ValueError("LoRA-One initialization requires a training dataset.")

    lora_modules = list(_iter_lora_modules(model))
    if not lora_modules:
        raise ValueError("LoRA-One requested but no LoRA modules were found on the model.")

    model.to(training_args.device)

    original_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    was_training = model.training

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    for _, module in lora_modules:
        _get_base_weight(module).requires_grad_(True)
        for adapter_name in module.lora_A.keys():
            module.lora_A[adapter_name].weight.requires_grad_(False)
        for adapter_name in module.lora_B.keys():
            module.lora_B[adapter_name].weight.requires_grad_(False)
            if getattr(module.lora_B[adapter_name], "bias", None) is not None:
                module.lora_B[adapter_name].bias.requires_grad_(False)

    model.zero_grad(set_to_none=True)
    model.train()

    try:
        dataloader = DataLoader(
            train_dataset,
            batch_size=training_args.lora_one_init_batch_size,
            shuffle=False,
            collate_fn=data_collator,
        )

        accumulated_grads = {}
        num_batches = 0

        for batch in dataloader:
            batch = _to_device(batch, training_args.device)
            outputs = model(**batch)
            loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
            loss.backward()

            for name, module in lora_modules:
                logical_grad = _logical_weight_grad(module).detach().to(dtype=torch.float32)
                if name not in accumulated_grads:
                    accumulated_grads[name] = torch.zeros_like(logical_grad, dtype=torch.float32)
                accumulated_grads[name].add_(logical_grad)

            model.zero_grad(set_to_none=True)
            num_batches += 1
            if num_batches >= training_args.lora_one_init_iters:
                break

        if num_batches == 0:
            raise ValueError("LoRA-One could not read any training batches for initialization.")

        initialized_modules = 0
        for name, module in lora_modules:
            avg_grad = accumulated_grads[name] / num_batches
            _initialize_module_from_gradient(module, avg_grad, training_args.lora_one_gamma)
            initialized_modules += 1

        _broadcast_lora_params(lora_modules, src=0)
        model.zero_grad(set_to_none=True)

        if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
            log.info(
                "Initialized %d LoRA modules with LoRA-One using batch_size=%d, iters=%d, gamma=%s",
                initialized_modules,
                training_args.lora_one_init_batch_size,
                num_batches,
                training_args.lora_one_gamma,
            )
    finally:
        model.zero_grad(set_to_none=True)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(original_requires_grad[name])
        if not was_training:
            model.eval()
