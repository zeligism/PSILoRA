#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METHODS = (
    "lora_adamw",
    "rplora_adamw",
    "lora_pro",
    "rsvdlora",
    "f_psilora_rf0",
    "f_psilora_rf0_compiled",
    "f_psilora_rf0_no_grad",
    "f_psilora_rfr",
    "f_psilora_rfr_no_grad",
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
        "--psilora_clip_norm_mode", "bf16_output",
        "--psilora_update_prox_reg", "1e-5", "--psilora_momentum_prox_reg", "1e-5",
        "--psilora_metric_prox_reg", "1e-5", "--psilora_min_update_prox_reg", "1e-6",
        "--psilora_min_momentum_prox_reg", "1e-6", "--psilora_min_metric_prox_reg", "1e-6",
        "--psilora_damping", "1e-5",
        "--psilora_kfac_metric", "true", "--psilora_metric_power", "0.5",
        "--learning_rate_for_non_lora", "1e-4",
    )
    return {
        "lora_adamw": MethodSpec("5e-4", ("--adapter_method", "lora", "--adapter_optimizer", "default", *lora, *adamw)),
        "rplora_adamw": MethodSpec("1e-4", ("--adapter_method", "lora", "--adapter_optimizer", "precond_lora", *lora, "--psilora_prox_reg", "1e-6", *adamw)),
        "lora_pro": MethodSpec("2e-4", ("--adapter_method", "lora", "--adapter_optimizer", "lora_pro", *lora, *adamw)),
        "rsvdlora": MethodSpec("2e-4", ("--adapter_method", "svdlora", "--adapter_optimizer", "default", *lora, "--svdlora_projection_backend", "randomized", *adamw)),
        "f_psilora_rf0": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10")),
        "f_psilora_rf0_compiled": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_compile_projection")),
        "f_psilora_rf0_no_grad": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_no_lora_autograd_grads", "true")),
        "f_psilora_rfr": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.95", "--psilora_metric_type", "lowrank", "--psilora_metric_rank_multiplier", "1", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_precondition_frequency", "5")),
        "f_psilora_rfr_no_grad": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.95", "--psilora_metric_type", "lowrank", "--psilora_metric_rank_multiplier", "1", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_precondition_frequency", "5", "--psilora_no_lora_autograd_grads", "true")),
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
    parser.add_argument("--metric-rank", type=int, default=None, help="fixed low-rank F metric rank; default follows adapter rank")
    parser.add_argument("--precondition-frequency", type=int, default=5, help="low-rank F metric refresh cadence")
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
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
    for name in ("num_gpus", "rank", "block_size", "global_batch_size", "per_device_train_batch_size", "precondition_frequency"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.metric_rank is not None and args.metric_rank <= 0:
        parser.error("--metric-rank must be positive; use the diagonal method for rank zero")
    if not args.target_modules.strip() or any(not name.strip() for name in args.target_modules.split(",")):
        parser.error("--target-modules must be a comma-separated list of module names")
    micro_global_batch = args.num_gpus * args.per_device_train_batch_size
    if args.global_batch_size % micro_global_batch != 0:
        parser.error("--global-batch-size must be divisible by --num-gpus * --per-device-train-batch-size")
    return args


def build_command(args: argparse.Namespace, method: str, case_dir: Path) -> list[str]:
    spec = method_specs(args.rank)[method]
    method_args = list(spec.args)
    if "--psilora_metric_rank_multiplier" in method_args:
        metric_rank = getattr(args, "metric_rank", None)
        if metric_rank is not None:
            index = method_args.index("--psilora_metric_rank_multiplier")
            method_args[index + 1] = format(metric_rank / args.rank, ".12g")
        index = method_args.index("--psilora_precondition_frequency")
        method_args[index + 1] = str(getattr(args, "precondition_frequency", 5))
    total_steps = args.warmup_steps + args.measured_steps
    gradient_accumulation = args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size)
    command = [
        "torchrun", "--standalone", "--nproc_per_node", str(args.num_gpus), "src/run_clm.py",
        "--model_name_or_path", args.model, "--dataset_name", "wikitext",
        "--dataset_config_name", "wikitext-103-raw-v1", "--target_modules", getattr(args, "target_modules", "q_proj,v_proj"),
        "--do_train", "--do_eval", "--block_size", str(args.block_size),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_train_batch_size),
        "--gradient_accumulation_steps", str(gradient_accumulation), "--max_steps", str(total_steps),
        "--eval_strategy", "no", "--save_strategy", "no", "--logging_steps", "10",
        "--bf16", "--dtype", "bfloat16", "--lr_scheduler_type", "linear", "--warmup_ratio", "0.03",
        "--ddp_find_unused_parameters", "false", "--report_to", "none",
        "--weight_decay", "0.0", "--seed", str(args.seed), "--learning_rate", spec.learning_rate,
        "--output_dir", str(case_dir / "trainer"), "--overwrite_output_dir",
        "--profile_runtime", "--profile_warmup_steps", str(args.warmup_steps),
        "--profile_output_file", str(case_dir / "profile.json"),
        "--profile_csv_output_file", str(case_dir / "profile.csv"),
        *method_args,
    ]
    if getattr(args, "gradient_checkpointing", True):
        command.append("--gradient_checkpointing")
    return command


def is_completed(case_dir: Path, num_gpus: int) -> bool:
    if not (case_dir / "trainer" / "all_results.json").is_file():
        return False
    rank_profiles = list(case_dir.glob("profile.rank*.json"))
    if rank_profiles:
        return len(rank_profiles) == num_gpus
    return num_gpus == 1 and (case_dir / "profile.json").is_file()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for method in args.methods:
        case_dir = args.output_root / method
        command = build_command(args, method, case_dir)
        config_path = case_dir / "run_config.json"
        if not args.dry_run and config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if previous.get("command") != command:
                print(f"[{method}] configuration differs from {config_path}; use a new --output-root", file=sys.stderr)
                return 2
        if is_completed(case_dir, args.num_gpus):
            if not config_path.exists():
                print(f"[{method}] legacy artifacts have no run_config.json; configuration cannot be verified")
            print(f"[{method}] skipping completed run")
            continue
        if args.dry_run:
            print(f"[{method}] {shlex.join(command)}")
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        lowrank = "--psilora_metric_rank_multiplier" in command
        config = {
            "schema_version": 1,
            "method": method,
            "model": args.model,
            "rank": args.rank,
            "metric_rank": (args.metric_rank if args.metric_rank is not None else args.rank) if lowrank else None,
            "target_modules": args.target_modules,
            "gradient_checkpointing": args.gradient_checkpointing,
            "num_gpus": args.num_gpus,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "precision": args.precision,
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "precondition_frequency": args.precondition_frequency if lowrank else None,
            "block_size": args.block_size,
            "global_batch_size": args.global_batch_size,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size),
            "global_tokens_per_step": args.global_batch_size * args.block_size,
            "local_retained_token_budget": (args.global_batch_size // args.num_gpus) * args.block_size,
            "seed": args.seed,
            "command": command,
        }
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        with (case_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (case_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy(), stdout=stdout, stderr=stderr, check=False)
        if completed.returncode != 0:
            print(f"{method} failed; see {case_dir / 'stderr.log'}", file=sys.stderr)
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())