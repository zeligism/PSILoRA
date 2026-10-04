#!/usr/bin/env python3
"""Compare per-turn and batched Cholesky status checks, locally or under NCCL."""

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models import LoRALinear
import src.psilora.optimizers.scaled as scaled
import src.psilora.utils as utils


@contextmanager
def checked_reference():
    """Reinstate the original per-turn status checks in recompression."""
    original_sum = scaled.low_rank_sum
    scaled.low_rank_sum = utils._low_rank_sum_impl
    try:
        yield
    finally:
        scaled.low_rank_sum = original_sum


def run_case(args, *, rank, device, metric_type):
    torch.manual_seed(args.seed)
    model = torch.nn.ModuleList([
        LoRALinear(args.in_features, args.out_features, rank=args.rank, bias=False)
        for _ in range(args.modules)
    ]).to(device)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith(("lora_A", "lora_B")))
    optimizer = scaled.ScaledPSILoraOptimizer(
        model.parameters(), model_context=model, lr=0.01, lookahead_iters=1,
        prox_reg=0.01, betas=(0.0, 0.99), damping=0.001, metric_type=metric_type,
        metric_rank_multiplier=1.0, max_grad_norm=0.0,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)
    inputs = torch.randn(args.rows, args.in_features, device=device, generator=generator)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = sum(module(inputs).square().mean() for module in model)
        loss.backward()
        optimizer.step()

    for _ in range(args.warmup_steps):
        step()
    torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()
    timings = []
    for _ in range(args.measured_steps):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - start)

    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profiler:
        with torch.profiler.record_function("measured_step"):
            step()
    counts = Counter()
    for event in profiler.events():
        parent = event.cpu_parent
        while parent is not None and parent.name != "measured_step":
            parent = parent.cpu_parent
        if parent is not None and ("Synchronize" in event.name or event.name == "aten::_local_scalar_dense"):
            counts[event.name] += 1
    state = {
        f"{index}/{name}/{key}": value.detach().clone()
        for index, module in enumerate(model)
        for name, parameter in (("A", module.lora_A), ("B", module.lora_B))
        for key, value in {"parameter": parameter, **optimizer.state[parameter]}.items()
        if isinstance(value, torch.Tensor)
    }
    return {
        "mean_step_ms": statistics.fmean(timings) * 1e3,
        "median_step_ms": statistics.median(timings) * 1e3,
        "min_step_ms": min(timings) * 1e3,
        "profiled_step_host_events": dict(counts),
    }, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--modules", type=int, default=4)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--in-features", type=int, default=64)
    parser.add_argument("--out-features", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument("--metrics", nargs="+", choices=("diagonal", "lowrank"), default=["diagonal", "lowrank"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    for key in ("modules", "rows", "in_features", "out_features", "rank", "warmup_steps", "measured_steps", "repeats"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    try:
        # Prime CUPTI before timing either variant; first profiler activation
        # otherwise causes substantial drift in the unaffected control case.
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
        ]):
            torch.ones(1, device=device).add_(1)
        cases = {}
        for metric_type in args.metrics:
            trials = []
            for trial in range(args.repeats):
                order = ("reference", "fixed") if trial % 2 == 0 else ("fixed", "reference")
                results = {}
                states = {}
                for variant in order:
                    if variant == "reference":
                        with checked_reference():
                            results[variant], states[variant] = run_case(args, rank=rank, device=device, metric_type=metric_type)
                    else:
                        results[variant], states[variant] = run_case(args, rank=rank, device=device, metric_type=metric_type)
                assert states["fixed"].keys() == states["reference"].keys()
                for key in states["fixed"]:
                    assert torch.equal(
                        states["fixed"][key].contiguous().reshape(-1).view(torch.uint8),
                        states["reference"][key].contiguous().reshape(-1).view(torch.uint8),
                    ), key
                trials.append({
                    "checked_reference": results["reference"], "fixed": results["fixed"],
                    "tensor_state_bitwise_equal": True,
                })
            cases[metric_type] = trials
        rank_reports = [None] * world_size
        if dist.is_initialized():
            dist.all_gather_object(rank_reports, {"rank": rank, "cases": cases})
        else:
            rank_reports[0] = {"rank": rank, "cases": cases}
        if rank == 0:
            report = {
                "benchmark": "cholesky_host_sync", "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda, "device_name": torch.cuda.get_device_name(device),
                "linalg_backend": str(torch.backends.cuda.preferred_linalg_library()),
                "world_size": world_size, "config": {**vars(args), "output_file": str(args.output_file)},
                "rank_reports": rank_reports,
                "notes": [
                    "Synthetic optimizer workload, not full-model Qwen training.",
                    "Zero-momentum diagonal metrics are an unaffected control; only lowrank exercises the fix.",
                    "Clipping is disabled to isolate optimizer solves; timings synchronize once per step.",
                    "Profile host events exclude profiler teardown and measurement-boundary synchronization.",
                    "One combined status check remains per recompression; checked replay handles numerical failure.",
                    "Cached Woodbury checks, low-rank spectral and row-count operations still synchronize.",
                ],
            }
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Report: {args.output_file}")
            for item in rank_reports:
                for metric_type, trials in item["cases"].items():
                    for trial, case in enumerate(trials):
                        before = case["checked_reference"]
                        after = case["fixed"]
                        print(
                            f"rank={item['rank']} metric={metric_type} trial={trial} "
                            f"median_ms={before['median_step_ms']:.3f}->{after['median_step_ms']:.3f} "
                            f"host_events={before['profiled_step_host_events']}"
                            f"->{after['profiled_step_host_events']} bitwise_equal=True"
                        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()