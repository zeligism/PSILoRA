from collections import defaultdict
from dataclasses import dataclass
import time

import torch
import torch.distributed as dist

from ..lora_access import list_adapter_names, resolve_adapter_name
from .common import PSILORA_MODULE_KEY
from .psilora_family import PSILoraOptimizer
from .scaled import ScaledPSILoraOptimizer


@dataclass
class _AsyncFactorPacket:
    input: torch.Tensor
    grad_output: torch.Tensor
    grad_norm_sq: torch.Tensor | float
    batch_size: int
    event: torch.cuda.Event | None = None
    metric_input_stat: torch.Tensor | None = None
    metric_output_stat: torch.Tensor | None = None
    comm_handles: tuple[object, ...] = ()


class _AsyncLoRABase:
    def _init_async_runtime(self, *, use_cuda_worker_stream: bool, no_lora_autograd_grads: bool) -> None:
        self._async_packets: dict[str, list[_AsyncFactorPacket]] = defaultdict(list)
        self._async_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._use_cuda_worker_stream = bool(use_cuda_worker_stream)
        self._no_lora_autograd_grads = bool(no_lora_autograd_grads)
        self._pinned_adapter_by_key: dict[str, str | None] = {}
        self._pin_module_adapters()
        self._lora_grad_cleanup_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._configure_lora_autograd_path()

    @staticmethod
    def _clear_lora_grad_after_accum(param: torch.nn.Parameter) -> None:
        param.grad = None

    @staticmethod
    def _iter_active_adapter_names(module) -> list[str]:
        active_adapters = getattr(module, "active_adapters", None)
        if active_adapters is None:
            return []
        if isinstance(active_adapters, str):
            return [active_adapters]
        return list(active_adapters)

    @classmethod
    def _resolve_single_active_adapter_or_raise(
        cls,
        *,
        module,
        module_name: str,
    ) -> str | None:
        adapter_names = list_adapter_names(module)
        if not adapter_names:
            return None

        active_known_adapters = list(
            dict.fromkeys(name for name in cls._iter_active_adapter_names(module) if name in adapter_names)
        )
        if len(active_known_adapters) > 1:
            raise NotImplementedError(
                f"{cls.__name__} currently supports one active adapter per module. "
                f"Module '{module_name}' has multiple active adapters: {active_known_adapters}."
            )
        adapter_name = resolve_adapter_name(module)
        if adapter_name is None:
            raise RuntimeError(f"Failed to resolve active adapter for module '{module_name}'.")
        return adapter_name

    def _pin_module_adapters(self) -> None:
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            self._pinned_adapter_by_key[key] = self._resolve_single_active_adapter_or_raise(
                module=module,
                module_name=name,
            )

    def _get_pinned_adapter_name(self, *, module, module_name: str) -> str | None:
        key = getattr(module, PSILORA_MODULE_KEY, module_name)
        if key not in self._pinned_adapter_by_key:
            self._pinned_adapter_by_key[key] = self._resolve_single_active_adapter_or_raise(
                module=module,
                module_name=module_name,
            )
        expected_adapter = self._pinned_adapter_by_key[key]
        resolved_adapter = self._resolve_single_active_adapter_or_raise(
            module=module,
            module_name=module_name,
        )
        if resolved_adapter != expected_adapter:
            raise RuntimeError(
                f"{self.__class__.__name__} detected adapter switch for module '{module_name}'. "
                f"Expected adapter '{expected_adapter}', but got '{resolved_adapter}'. "
                "Recreate the optimizer after changing active adapters."
            )
        return expected_adapter

    def _get_pinned_lora_weights(self, *, module, module_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        adapter_name = self._get_pinned_adapter_name(module=module, module_name=module_name)
        return self.get_lora_weights(module, adapter_name=adapter_name)

    def _configure_lora_autograd_path(self) -> None:
        for name, module in self.lora_modules.items():
            weight_in, weight_out = self._get_pinned_lora_weights(module=module, module_name=name)
            if self._no_lora_autograd_grads:
                enable_bridge = getattr(module, "enable_no_lora_autograd_bridge", None)
                clear_bridge_grad = getattr(module, "clear_no_lora_autograd_bridge_grad", None)
                if not callable(enable_bridge) or not callable(clear_bridge_grad):
                    raise RuntimeError(
                        f"{self.__class__.__name__} with `no_lora_autograd_grads=True` requires custom no-grad LoRA modules. "
                        f"Module '{name}' ({module.__class__.__name__}) is missing "
                        "`enable_no_lora_autograd_bridge`/`clear_no_lora_autograd_bridge_grad`."
                    )
                weight_in.requires_grad_(False)
                weight_out.requires_grad_(False)
                self._disable_lora_bias_grads(module)
                enable_bridge(True)
                continue

            enable_bridge = getattr(module, "enable_no_lora_autograd_bridge", None)
            if callable(enable_bridge):
                enable_bridge(False)

            if hasattr(weight_in, "register_post_accumulate_grad_hook"):
                self._lora_grad_cleanup_handles.append(
                    weight_in.register_post_accumulate_grad_hook(self._clear_lora_grad_after_accum)
                )
            if hasattr(weight_out, "register_post_accumulate_grad_hook"):
                self._lora_grad_cleanup_handles.append(
                    weight_out.register_post_accumulate_grad_hook(self._clear_lora_grad_after_accum)
                )

    @staticmethod
    def _disable_lora_bias_grads(module) -> None:
        lora_B = getattr(module, "lora_B", None)
        if lora_B is None:
            return
        if isinstance(lora_B, torch.Tensor):
            return
        if isinstance(lora_B, dict):
            lora_B_modules = list(lora_B.values())
        elif hasattr(lora_B, "values") and not torch.is_tensor(lora_B):
            lora_B_modules = list(lora_B.values())
        elif isinstance(lora_B, torch.nn.Module):
            lora_B_modules = [lora_B]
        else:
            lora_B_modules = []
        for lora_B_module in lora_B_modules:
            bias = getattr(lora_B_module, "bias", None)
            if bias is not None:
                bias.requires_grad_(False)

    def _clear_autograd_proxy_grads(self) -> None:
        if not self._no_lora_autograd_grads:
            return
        for module in self.lora_modules.values():
            clear_fn = getattr(module, "clear_no_lora_autograd_bridge_grad", None)
            if callable(clear_fn):
                clear_fn()

    def _get_worker_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        if not self._use_cuda_worker_stream:
            return None
        if device.type != "cuda":
            return None
        if not torch.cuda.is_available():
            return None
        stream = self._async_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._async_streams[device] = stream
        return stream

    def _finalize_packet(self, packet: _AsyncFactorPacket, *, device: torch.device) -> None:
        if packet.event is not None and device.type == "cuda":
            torch.cuda.current_stream(device=device).wait_event(packet.event)
        for handle in packet.comm_handles:
            handle.wait()

    @torch.no_grad()
    def _save_grad_output(self, module, grad_input, grad_output):
        del grad_input
        key = self._get_module_key(module)
        grad_output_tensor = grad_output[0]
        grad_output_tensor = grad_output_tensor.detach().reshape(-1, grad_output_tensor.shape[-1])
        if not grad_output_tensor.is_contiguous():
            grad_output_tensor = grad_output_tensor.contiguous()

        with self._hook_lock:
            input_tensor = self.inputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

        if input_tensor is None:
            return

        packet = self._build_async_packet(module=module, key=key, input_tensor=input_tensor, grad_output_tensor=grad_output_tensor)
        with self._hook_lock:
            self._async_packets[key].append(packet)
        weight_in, weight_out = self._get_pinned_lora_weights(module=module, module_name=key)
        weight_in.grad = None
        weight_out.grad = None

    def _build_async_packet(self, *, module, key: str, input_tensor: torch.Tensor, grad_output_tensor: torch.Tensor) -> _AsyncFactorPacket:
        raise NotImplementedError


class PSILoraAsyncOptimizer(_AsyncLoRABase, PSILoraOptimizer):
    def __init__(
        self,
        params,
        *,
        model_context,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        prox_reg: float | None = None,
        prox_reg_momentum: float | None = None,
        momentum: float = 0.0,
        dampening: float = 0.0,
        use_momentum_residual: bool = False,
        momentum_rank_multiplier: float | None = None,
        rank_multiplier: float = 1.0,
        scale_prox_reg_with_lr: bool = True,
        start_turn: str = "in",
        max_grad_norm: float = 0.0,
        sgd_args_for_other_parameters: dict | None = None,
        quartic_kernel: str = "none",
        use_cuda_worker_stream: bool = True,
        no_lora_autograd_grads: bool = False,
    ) -> None:
        super().__init__(
            params,
            model_context=model_context,
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=prox_reg,
            prox_reg_momentum=prox_reg_momentum,
            momentum=momentum,
            dampening=dampening,
            use_momentum_residual=use_momentum_residual,
            momentum_rank_multiplier=momentum_rank_multiplier,
            rank_multiplier=rank_multiplier,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
            sgd_args_for_other_parameters=sgd_args_for_other_parameters,
            quartic_kernel=quartic_kernel,
        )
        self._init_async_runtime(
            use_cuda_worker_stream=use_cuda_worker_stream,
            no_lora_autograd_grads=no_lora_autograd_grads,
        )

    def _build_async_packet(self, *, module, key: str, input_tensor: torch.Tensor, grad_output_tensor: torch.Tensor) -> _AsyncFactorPacket:
        del key
        weight_in, _ = self._get_pinned_lora_weights(module=module, module_name=self._get_module_key(module))
        target_device = weight_in.device
        stream = self._get_worker_stream(target_device)

        if stream is None:
            input_work = input_tensor.to(device=target_device, dtype=torch.float32)
            grad_output_work = grad_output_tensor.to(device=target_device, dtype=torch.float32)
            grad_norm_sq = (grad_output_work.T @ input_work).square().sum()
            return _AsyncFactorPacket(
                input=input_work,
                grad_output=grad_output_work,
                grad_norm_sq=grad_norm_sq,
                batch_size=int(input_work.shape[0]),
            )

        event = torch.cuda.Event()
        stream.wait_stream(torch.cuda.current_stream(device=target_device))
        with torch.cuda.stream(stream):
            # Always stage dedicated copies on the worker stream to avoid aliasing
            # source hook tensors and to keep stream ordering explicit.
            input_work = input_tensor.to(device=target_device, dtype=torch.float32, copy=True)
            grad_output_work = grad_output_tensor.to(device=target_device, dtype=torch.float32, copy=True)
            grad_norm_sq = (grad_output_work.T @ input_work).square().sum()
            # Keep source hook tensors alive until worker-stream copies finish.
            if input_tensor.device.type == "cuda":
                input_tensor.record_stream(stream)
            if grad_output_tensor.device.type == "cuda":
                grad_output_tensor.record_stream(stream)
            event.record(stream)
        return _AsyncFactorPacket(
            input=input_work,
            grad_output=grad_output_work,
            grad_norm_sq=grad_norm_sq,
            batch_size=int(input_work.shape[0]),
            event=event,
        )

    def _compute_clip_coef_from_packets(self, *, max_grad_norm: float, packets_by_key: dict[str, list[_AsyncFactorPacket]]) -> float:
        total_norm_sq = 0.0
        for packets in packets_by_key.values():
            for packet in packets:
                if torch.is_tensor(packet.grad_norm_sq):
                    total_norm_sq += float(packet.grad_norm_sq.item())
                else:
                    total_norm_sq += float(packet.grad_norm_sq)

        for _, param in self.other_parameters.items():
            if param.grad is not None:
                total_norm_sq += float(param.grad.square().sum().item())

        total_norm = total_norm_sq ** 0.5
        clip_coef = max_grad_norm / (total_norm + 1e-6)
        return min(clip_coef, 1.0)

    def _gather_ready_packets(self) -> dict[str, list[_AsyncFactorPacket]]:
        packets_by_key: dict[str, list[_AsyncFactorPacket]] = {}
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            packets = self._async_packets.pop(key, [])
            if not packets:
                continue
            weight_in, _ = self._get_pinned_lora_weights(module=module, module_name=name)
            for packet in packets:
                self._finalize_packet(packet, device=weight_in.device)
            packets_by_key[key] = packets
        return packets_by_key

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._clear_autograd_proxy_grads()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        dampening = group["dampening"]
        max_grad_norm = group["max_grad_norm"]

        packets_by_key = self._gather_ready_packets()

        clip_coef = 1.0
        if max_grad_norm > 0.0:
            clip_coef = self._compute_clip_coef_from_packets(max_grad_norm=max_grad_norm, packets_by_key=packets_by_key)
            for _, param in self.other_parameters.items():
                if param.grad is not None:
                    param.grad.mul_(clip_coef)

        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            packets = packets_by_key.get(key)
            if not packets:
                continue

            input_tensor = torch.cat([packet.input for packet in packets], dim=0)
            grad_output_tensor = torch.cat([packet.grad_output for packet in packets], dim=0)

            weight_in, weight_out = self._get_pinned_lora_weights(module=module, module_name=name)
            input_factor = input_tensor.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_output_factor = grad_output_tensor.to(device=weight_in.device, dtype=weight_in.dtype)
            if clip_coef != 1.0:
                input_factor = input_factor.mul(clip_coef)

            self._init_buffers(weight_in, weight_out)
            self.subspace_iteration_step(
                weight_in,
                weight_out,
                input_factor,
                grad_output_factor,
                lr,
                momentum=momentum,
                dampening=dampening,
                grad_scale=1.0,
            )
            self.update_lowrank_momentum(
                weight_in,
                weight_out,
                input_factor,
                grad_output_factor,
                lr,
                momentum=momentum,
                dampening=dampening,
                grad_scale=1.0,
            )

        for _, param in self.other_parameters.items():
            self.sgd_step_(param, **self.sgd_args_for_other_parameters)

        self._clear_autograd_proxy_grads()

        return loss


class ScaledPSILoraAsyncOptimizer(_AsyncLoRABase, ScaledPSILoraOptimizer):
    def __init__(
        self,
        params,
        *,
        model_context,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        prox_reg: float | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        damping: float = 0.1,
        max_grad_norm: float = 0.0,
        metric_type: str = "diagonal",
        init_metric_scale: float = 1.0,
        kfac_metric: bool = True,
        metric_power: float = 1.0,
        loss_reduction: str = "mean",
        momentum_rank_multiplier: float | None = None,
        metric_rank_multiplier: float | None = None,
        rank_multiplier: float = 1.0,
        scale_prox_reg_with_lr: bool = True,
        scaled_momentum_mode: str = "normal",
        adam_args_for_other_parameters: dict | None = None,
        quartic_kernel: str = "none",
        quartic_kernel_kwargs: dict | None = None,
        beta2_warmup: bool = False,
        precondition_frequency: int = 1,
        start_preconditioning_step: int = -1,
        metric_comm_mode: str = "auto",
        num_tolerated_failed_metric_refreshes: int = 3,
        use_cuda_worker_stream: bool = True,
        no_lora_autograd_grads: bool = False,
    ) -> None:
        super().__init__(
            params,
            model_context=model_context,
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=prox_reg,
            betas=betas,
            damping=damping,
            max_grad_norm=max_grad_norm,
            metric_type=metric_type,
            init_metric_scale=init_metric_scale,
            kfac_metric=kfac_metric,
            metric_power=metric_power,
            loss_reduction=loss_reduction,
            momentum_rank_multiplier=momentum_rank_multiplier,
            metric_rank_multiplier=metric_rank_multiplier,
            rank_multiplier=rank_multiplier,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            scaled_momentum_mode=scaled_momentum_mode,
            adam_args_for_other_parameters=adam_args_for_other_parameters,
            quartic_kernel=quartic_kernel,
            quartic_kernel_kwargs=quartic_kernel_kwargs,
            beta2_warmup=beta2_warmup,
            precondition_frequency=precondition_frequency,
            start_preconditioning_step=start_preconditioning_step,
            metric_comm_mode=metric_comm_mode,
            num_tolerated_failed_metric_refreshes=num_tolerated_failed_metric_refreshes,
        )
        self._validate_async_supported_config()
        self._init_async_runtime(
            use_cuda_worker_stream=use_cuda_worker_stream,
            no_lora_autograd_grads=no_lora_autograd_grads,
        )

    def _validate_async_supported_config(self) -> None:
        group = self.param_groups[0]
        if group["metric_type"] != "diagonal":
            raise NotImplementedError("ScaledPSILoraAsyncOptimizer currently supports only `metric_type=diagonal`.")
        if group["scaled_momentum_mode"] != "normal":
            raise NotImplementedError("ScaledPSILoraAsyncOptimizer currently supports only `scaled_momentum_mode=normal`.")
        if not bool(group["kfac_metric"]):
            raise NotImplementedError("ScaledPSILoraAsyncOptimizer currently supports only `kfac_metric=True`.")
        if group.get("metric_comm_mode") == "reduce_scatter":
            raise NotImplementedError(
                "ScaledPSILoraAsyncOptimizer does not support `metric_comm_mode=reduce_scatter` yet."
            )

    def _build_async_packet(self, *, module, key: str, input_tensor: torch.Tensor, grad_output_tensor: torch.Tensor) -> _AsyncFactorPacket:
        del key
        weight_in, _ = self._get_pinned_lora_weights(module=module, module_name=self._get_module_key(module))
        target_device = weight_in.device
        comm_mode = self.param_groups[0].get("metric_comm_mode", "auto")
        stream = self._get_worker_stream(target_device)

        if stream is None:
            input_work = input_tensor.to(device=target_device, dtype=torch.float32)
            grad_output_work = grad_output_tensor.to(device=target_device, dtype=torch.float32)
            grad_norm_sq = (grad_output_work.T @ input_work).square().sum()
            metric_input_stat = input_work.square().sum(dim=0)
            metric_output_stat = grad_output_work.square().sum(dim=0)
            comm_handles: list[object] = []
            if dist.is_initialized() and comm_mode in {"auto", "all_reduce"}:
                comm_handles.append(dist.all_reduce(metric_input_stat, op=dist.ReduceOp.SUM, async_op=True))
                comm_handles.append(dist.all_reduce(metric_output_stat, op=dist.ReduceOp.SUM, async_op=True))
            return _AsyncFactorPacket(
                input=input_work,
                grad_output=grad_output_work,
                grad_norm_sq=grad_norm_sq,
                batch_size=int(input_work.shape[0]),
                metric_input_stat=metric_input_stat,
                metric_output_stat=metric_output_stat,
                comm_handles=tuple(comm_handles),
            )

        event = torch.cuda.Event()
        stream.wait_stream(torch.cuda.current_stream(device=target_device))
        with torch.cuda.stream(stream):
            # Always stage dedicated copies on the worker stream to avoid aliasing
            # source hook tensors and to keep stream ordering explicit.
            input_work = input_tensor.to(device=target_device, dtype=torch.float32, copy=True)
            grad_output_work = grad_output_tensor.to(device=target_device, dtype=torch.float32, copy=True)
            grad_norm_sq = (grad_output_work.T @ input_work).square().sum()
            metric_input_stat = input_work.square().sum(dim=0)
            metric_output_stat = grad_output_work.square().sum(dim=0)
            comm_handles: list[object] = []
            if dist.is_initialized() and comm_mode in {"auto", "all_reduce"}:
                comm_handles.append(dist.all_reduce(metric_input_stat, op=dist.ReduceOp.SUM, async_op=True))
                comm_handles.append(dist.all_reduce(metric_output_stat, op=dist.ReduceOp.SUM, async_op=True))
            # Keep source hook tensors alive until worker-stream copies finish.
            if input_tensor.device.type == "cuda":
                input_tensor.record_stream(stream)
            if grad_output_tensor.device.type == "cuda":
                grad_output_tensor.record_stream(stream)
            event.record(stream)
        return _AsyncFactorPacket(
            input=input_work,
            grad_output=grad_output_work,
            grad_norm_sq=grad_norm_sq,
            batch_size=int(input_work.shape[0]),
            metric_input_stat=metric_input_stat,
            metric_output_stat=metric_output_stat,
            comm_handles=tuple(comm_handles),
            event=event,
        )

    def _gather_ready_packets(self) -> dict[str, list[_AsyncFactorPacket]]:
        packets_by_key: dict[str, list[_AsyncFactorPacket]] = {}
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            packets = self._async_packets.pop(key, [])
            if not packets:
                continue
            weight_in, _ = self._get_pinned_lora_weights(module=module, module_name=name)
            for packet in packets:
                self._finalize_packet(packet, device=weight_in.device)
            packets_by_key[key] = packets
        return packets_by_key

    def _compute_clip_coef_from_packets(self, *, max_grad_norm: float, packets_by_key: dict[str, list[_AsyncFactorPacket]]) -> float:
        total_norm_sq = 0.0
        for packets in packets_by_key.values():
            for packet in packets:
                if torch.is_tensor(packet.grad_norm_sq):
                    total_norm_sq += float(packet.grad_norm_sq.item())
                else:
                    total_norm_sq += float(packet.grad_norm_sq)

        for _, param in self.other_parameters.items():
            if param.grad is not None:
                total_norm_sq += float(param.grad.square().sum().item())

        total_norm = total_norm_sq ** 0.5
        clip_coef = max_grad_norm / (total_norm + 1e-6)
        return min(clip_coef, 1.0)

    def _apply_diagonal_metric_packet(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        packets: list[_AsyncFactorPacket],
        step_val: int,
        clip_coef: float,
    ) -> None:
        group = self.param_groups[0]
        _, beta2 = group["betas"]
        if group["beta2_warmup"]:
            beta2 = min(beta2, 1 - 1 / (step_val + 1))

        input_stat = torch.zeros_like(self.state[weight_in]["metric"])
        output_stat = torch.zeros_like(self.state[weight_out]["metric"])
        batch_size = 0
        for packet in packets:
            input_stat.add_(packet.metric_input_stat)
            output_stat.add_(packet.metric_output_stat)
            batch_size += int(packet.batch_size)

        if dist.is_initialized():
            world_size = dist.get_world_size()
            if world_size > 1:
                input_stat.div_(float(world_size))
                output_stat.div_(float(world_size))

        metric_in = self.state[weight_in]["metric"]
        metric_out = self.state[weight_out]["metric"]

        if batch_size < 1:
            return

        if group["loss_reduction"] == "sum":
            avg_factor = 1.0 / float(batch_size)
        else:
            avg_factor = float(batch_size)

        input_avg_factor = 1.0 / float(batch_size)
        metric_in.mul_(beta2).add_(input_stat, alpha=(1.0 - beta2) * input_avg_factor * (clip_coef ** 2))
        metric_out.mul_(beta2).add_(output_stat, alpha=(1.0 - beta2) * avg_factor)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._clear_autograd_proxy_grads()

        group = self.param_groups[0]
        lr = group["lr"]
        beta1, _ = group["betas"]
        group["step"] = group.get("step", 0) + 1
        step_val = int(group["step"])
        max_grad_norm = group["max_grad_norm"]
        self._reset_runtime_stats()

        packets_by_key = self._gather_ready_packets()
        self._runtime_stats["async_submitted"] = float(sum(len(v) for v in packets_by_key.values()))
        self._runtime_stats["async_completed"] = float(sum(len(v) for v in packets_by_key.values()))

        clip_coef = 1.0
        if max_grad_norm > 0.0:
            clip_coef = self._compute_clip_coef_from_packets(max_grad_norm=max_grad_norm, packets_by_key=packets_by_key)
            for _, param in self.other_parameters.items():
                if param.grad is not None:
                    param.grad.mul_(clip_coef)

        perform_amortized = self._should_perform_amortized(group, step_val)
        use_preconditioner = self._should_use_preconditioner(group, step_val)

        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            packets = packets_by_key.get(key)
            if not packets:
                continue

            weight_in, weight_out = self._get_pinned_lora_weights(module=module, module_name=name)
            self._init_buffers(weight_in, weight_out)
            self._ensure_production_fp32_state(weight_in, weight_out)
            metric_start = time.perf_counter()
            self._apply_diagonal_metric_packet(
                weight_in=weight_in,
                weight_out=weight_out,
                packets=packets,
                step_val=step_val,
                clip_coef=clip_coef,
            )

            input_tensor = torch.cat([packet.input for packet in packets], dim=0)
            grad_output_tensor = torch.cat([packet.grad_output for packet in packets], dim=0)
            if clip_coef != 1.0:
                input_tensor = input_tensor.mul(clip_coef)

            if use_preconditioner:
                metric_in, metric_out = self._get_preconditioner_metrics(
                    weight_in,
                    weight_out,
                    perform_amortized=perform_amortized,
                )
            else:
                metric_in, metric_out = self._grafted_metrics(weight_in, weight_out)
            self._runtime_stats["metric_time_s"] += float(time.perf_counter() - metric_start)

            projection_start = time.perf_counter()
            self._apply_scaled_update(
                weight_in=weight_in,
                weight_out=weight_out,
                input=input_tensor,
                grad_output=grad_output_tensor,
                metric_in=metric_in,
                metric_out=metric_out,
                beta1=beta1,
                lr_step=lr,
            )
            self._runtime_stats["projection_time_s"] += float(time.perf_counter() - projection_start)

        self._apply_other_parameter_updates(group=group)
        self._clear_autograd_proxy_grads()
        return loss
