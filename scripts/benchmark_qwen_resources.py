#!/usr/bin/env python3

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METHODS = (
    "lora_adamw",
    "rplora",
    "lora_pro",
    "rsvdlora",
    "f_psilora_rf0",
    "f_psilora_rfr",
    "lora_one",
    "dora",
    "galore",
)


@dataclass(frozen=True)
class MethodSpec:
    learning_rate: str
    args: tuple[str, ...]


def method_specs(rank: int) -> dict[str, MethodSpec]:
    adamw = (
        "--optim", "adamw_torch", "--adam_beta1", "0.9", "--adam_beta2", "0.99",
        "--adam_epsilon", "1e-8",
    )
    lora = ("--lora_rank", str(rank), "--lora_alpha", str(rank))
    f_psilora = (
        "--optim", "sgd", "--momentum", "0.9", "--adapter_method", "lora",
        "--adapter_optimizer", "scaled_psilora", *lora, "--psilora_lookahead_iters", "0",
        "--psilora_beta1", "0.0",
        "--psilora_update_prox_reg", "1e-5", "--psilora_momentum_prox_reg", "1e-5",
        "--psilora_metric_prox_reg", "1e-5", "--psilora_min_update_prox_reg", "1e-6",
        "--psilora_min_momentum_prox_reg", "1e-6", "--psilora_min_metric_prox_reg", "1e-6",
        "--psilora_damping", "1e-5",
        "--psilora_kfac_metric", "true", "--psilora_metric_power", "0.5",
        "--learning_rate_for_non_lora", "1e-4",
    )
    return {
        "lora_adamw": MethodSpec("5e-4", ("--adapter_method", "lora", "--adapter_optimizer", "default", *lora, *adamw)),
        "rplora": MethodSpec("2e-3", ("--optim", "sgd", "--momentum", "0.9", "--adapter_method", "lora", "--adapter_optimizer", "precond_lora", *lora, "--psilora_prox_reg", "1e-2")),
        "lora_pro": MethodSpec("2e-4", ("--adapter_method", "lora", "--adapter_optimizer", "lora_pro", *lora, *adamw)),
        "rsvdlora": MethodSpec("2e-4", ("--adapter_method", "svdlora", "--adapter_optimizer", "default", *lora, "--svdlora_projection_backend", "randomized", *adamw)),
        "f_psilora_rf0": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10")),
        "f_psilora_rfr": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.95", "--psilora_metric_type", "lowrank", "--psilora_metric_rank_multiplier", "1", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_precondition_frequency", "5")),
        "lora_one": MethodSpec("2e-4", ("--adapter_method", "lora", "--adapter_optimizer", "lora_one", *lora, "--lora_one_init_batch_size", "1", "--lora_one_init_iters", "8", "--lora_one_gamma", "128", *adamw)),
        "dora": MethodSpec("2e-4", ("--adapter_method", "dora", "--adapter_optimizer", "default", *lora, *adamw)),
        "galore": MethodSpec("1e-4", ("--adapter_method", "full", "--adapter_optimizer", "galore", "--galore_rank", str(rank), "--galore_update_proj_gap", "200", "--galore_scale", "0.25", "--galore_proj_type", "std", *adamw)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark matched Qwen2.5-1.5B resource usage.")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output" / "qwen_resource_comparison")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    specs = method_specs(args.rank)
    unknown = sorted(set(args.methods) - set(specs))
    if unknown:
        parser.error(f"unsupported methods: {', '.join(unknown)}")
    if args.warmup_steps < 20 or args.measured_steps < 100:
        parser.error("resource comparisons require at least 20 warm-up and 100 measured steps")
    if args.num_gpus <= 0:
        parser.error("--num-gpus must be positive")
    micro_global_batch = args.num_gpus * args.per_device_train_batch_size
    if args.global_batch_size % micro_global_batch != 0:
        parser.error("--global-batch-size must be divisible by --num-gpus * --per-device-train-batch-size")
    return args


def build_command(args: argparse.Namespace, method: str, case_dir: Path) -> list[str]:
    spec = method_specs(args.rank)[method]
    total_steps = args.warmup_steps + args.measured_steps
    gradient_accumulation = args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size)
    command = [
        "torchrun", "--standalone", "--nproc_per_node", str(args.num_gpus), "src/run_clm.py",
        "--model_name_or_path", args.model, "--dataset_name", "wikitext",
        "--dataset_config_name", "wikitext-103-raw-v1", "--target_modules", "q_proj,v_proj",
        "--do_train", "--do_eval", "--block_size", str(args.block_size),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_train_batch_size),
        "--gradient_accumulation_steps", str(gradient_accumulation), "--max_steps", str(total_steps),
        "--eval_strategy", "no", "--save_strategy", "no", "--logging_steps", "10",
        "--bf16", "--dtype", "bfloat16", "--lr_scheduler_type", "linear", "--warmup_ratio", "0.03",
        "--gradient_checkpointing", "--ddp_find_unused_parameters", "false", "--report_to", "none",
        "--weight_decay", "0.0", "--seed", str(args.seed), "--learning_rate", spec.learning_rate,
        "--output_dir", str(case_dir / "trainer"), "--overwrite_output_dir",
        "--profile_runtime", "--profile_warmup_steps", str(args.warmup_steps),
        "--profile_output_file", str(case_dir / "profile.json"),
        "--profile_csv_output_file", str(case_dir / "profile.csv"),
        *spec.args,
    ]
    return command


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate_case(args: argparse.Namespace, method: str, case_dir: Path, command: list[str]) -> dict[str, Any]:
    profile_paths = sorted(case_dir.glob("profile.rank*.json")) or [case_dir / "profile.json"]
    profiles = [_load_json(path) for path in profile_paths if path.exists()]
    if len(profiles) != args.num_gpus:
        raise RuntimeError(f"{method}: expected {args.num_gpus} rank profiles, found {len(profiles)}")
    trainer_results_path = case_dir / "trainer" / "all_results.json"
    trainer_results = _load_json(trainer_results_path) if trainer_results_path.exists() else {}
    mean_step_time = max(float(profile["timings"]["wall_time_s"]["mean"]) for profile in profiles)
    optimizer_state_bytes = max(
        int(profile.get("metrics", {}).get("optimizer_state_tensor_bytes", {}).get("max", 0))
        for profile in profiles
    )
    return {
        "method": method,
        "validation_loss": trainer_results.get("eval_loss"),
        "peak_allocated_gpu_bytes": max(int(profile["memory"]["max_cuda_peak_allocated_bytes"]) for profile in profiles),
        "peak_reserved_gpu_bytes": max(int(profile["memory"]["max_cuda_peak_reserved_bytes"]) for profile in profiles),
        "time_per_step_s": mean_step_time,
        "tokens_per_second": args.global_batch_size * args.block_size / mean_step_time,
        "optimizer_state_tensor_bytes_per_device": optimizer_state_bytes,
        "num_gpus": args.num_gpus,
        "precision": args.precision,
        "block_size": args.block_size,
        "global_batch_size": args.global_batch_size,
        "gradient_accumulation_steps": args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size),
        "rank": args.rank,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measured_steps,
        "seed": args.seed,
        "command": shlex.join(command),
    }


def write_results(output_root: Path, rows: list[dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (output_root / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = []
    for method in args.methods:
        case_dir = args.output_root / method
        command = build_command(args, method, case_dir)
        if args.dry_run:
            print(f"[{method}] {shlex.join(command)}")
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        with (case_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (case_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy(), stdout=stdout, stderr=stderr, check=False)
        if completed.returncode != 0:
            print(f"{method} failed; see {case_dir / 'stderr.log'}", file=sys.stderr)
            return completed.returncode
        rows.append(aggregate_case(args, method, case_dir, command))
    if not args.dry_run:
        write_results(args.output_root, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())