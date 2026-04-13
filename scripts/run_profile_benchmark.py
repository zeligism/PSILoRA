#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPT_ROOT = Path(__file__).resolve().parent
for candidate in (REPO_ROOT, SRC_ROOT, SCRIPT_ROOT):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from check_hf_refactor_parity import build_glue_command, prepare_assets


DEFAULT_METHODS = (
    "full",
    "lora",
    "svdlora",
    "svdlora_randomized",
    "svdlora_lanczos",
    "psilora",
    "scaled_psilora",
)
DEFAULT_FALLBACK_PATTERN = r"Fallback .* step"


def count_fallback_step_messages(text: str, fallback_pattern: re.Pattern[str]) -> int:
    return len(fallback_pattern.findall(text))


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line:
            return line
    return ""


@dataclass(frozen=True)
class BenchmarkCase:
    suite: str
    method: str
    command: list[str]
    case_dir: Path


def _normalize_methods(raw_methods: list[str]) -> list[str]:
    flattened: list[str] = []
    for item in raw_methods:
        flattened.extend(part.strip() for part in item.split(",") if part.strip())

    if not flattened:
        return list(DEFAULT_METHODS)

    unknown = sorted(set(flattened) - set(DEFAULT_METHODS))
    if unknown:
        raise ValueError(f"Unsupported methods: {', '.join(unknown)}")

    deduped: list[str] = []
    seen: set[str] = set()
    for method in flattened:
        if method not in seen:
            deduped.append(method)
            seen.add(method)
    return deduped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run toy + GLUE runtime profiling benchmark matrix.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "output" / "profile_benchmark",
        help="Directory used for benchmark artifacts.",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Benchmark seed.")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Warmup steps excluded from timing means.")
    parser.add_argument("--measured-steps", type=int, default=2, help="Measured training steps per benchmark case.")
    parser.add_argument("--trace-steps", type=int, default=0, help="Optional active trace steps per case.")
    parser.add_argument(
        "--methods",
        nargs="*",
        default=list(DEFAULT_METHODS),
        help="Benchmark methods to run. Supports repeated values or comma-separated lists.",
    )
    parser.add_argument(
        "--fallback-pattern",
        default=DEFAULT_FALLBACK_PATTERN,
        help="Regex used to detect fallback-step warnings in command stdout/stderr.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print generated commands without executing them.")
    args = parser.parse_args()
    try:
        args.methods = _normalize_methods(args.methods)
    except ValueError as err:
        parser.error(str(err))
    return args


def _set_or_append_arg(command: list[str], flag: str, value: str) -> list[str]:
    out = list(command)
    for idx, token in enumerate(out):
        if token == flag and idx + 1 < len(out):
            out[idx + 1] = value
            return out
    out.extend([flag, value])
    return out


def _profile_paths(case_dir: Path) -> tuple[Path, Path, Path]:
    return case_dir / "profile.json", case_dir / "profile.csv", case_dir / "trace"


def _toy_method_args(method: str) -> list[str]:
    if method == "full":
        return ["method=full", "optimizer=sgd", "lr=0.1"]
    if method == "lora":
        return ["method=lora", "optimizer=sgd", "lr=0.01"]
    if method == "svdlora":
        return ["method=svdlora", "optimizer=sgd", "lr=0.1"]
    if method == "svdlora_randomized":
        return [
            "method=svdlora",
            "optimizer=sgd",
            "lr=0.1",
            "svdlora_projection_backend=randomized",
        ]
    if method == "svdlora_lanczos":
        return [
            "method=svdlora",
            "optimizer=sgd",
            "lr=0.1",
            "svdlora_projection_backend=lanczos",
        ]
    if method == "psilora":
        return ["method=lora", "optimizer=psilora", "lr=0.05", "psilora_iters=1"]
    if method == "scaled_psilora":
        return ["method=lora", "optimizer=scaled_psilora", "lr=0.05", "psilora_iters=1"]
    raise ValueError(f"Unsupported toy method '{method}'.")


def _hf_method_args(method: str) -> list[str]:
    base_adamw = [
        "--optim",
        "adamw_torch",
        "--learning_rate",
        "1e-4",
        "--adam_beta1",
        "0.9",
        "--adam_beta2",
        "0.99",
        "--adam_epsilon",
        "1e-8",
        "--weight_decay",
        "0.0",
        "--max_grad_norm",
        "1.0",
    ]
    if method == "full":
        return [*base_adamw, "--adapter_method", "full", "--adapter_optimizer", "default"]
    if method == "lora":
        return [
            *base_adamw,
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "default",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
        ]
    if method == "svdlora":
        return [
            *base_adamw,
            "--adapter_method",
            "svdlora",
            "--adapter_optimizer",
            "default",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
        ]
    if method == "svdlora_randomized":
        return [
            *base_adamw,
            "--adapter_method",
            "svdlora",
            "--adapter_optimizer",
            "default",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--svdlora_projection_backend",
            "randomized",
        ]
    if method == "svdlora_lanczos":
        return [
            *base_adamw,
            "--adapter_method",
            "svdlora",
            "--adapter_optimizer",
            "default",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--svdlora_projection_backend",
            "lanczos",
        ]
    if method == "psilora":
        return [
            "--optim",
            "sgd",
            "--learning_rate",
            "5e-2",
            "--momentum",
            "0.9",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "psilora",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--psilora_lookahead_iters",
            "0",
            "--psilora_lmbd",
            "1e-2",
            "--learning_rate_for_non_lora",
            "1e-3",
        ]
    if method == "scaled_psilora":
        return [
            "--optim",
            "sgd",
            "--learning_rate",
            "5e-2",
            "--momentum",
            "0.9",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "scaled_psilora",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--psilora_lookahead_iters",
            "0",
            "--psilora_lmbd",
            "1e-2",
            "--learning_rate_for_non_lora",
            "1e-3",
        ]
    raise ValueError(f"Unsupported HF method '{method}'.")


def build_toy_cases(args: argparse.Namespace) -> list[BenchmarkCase]:
    total_steps = max(1, args.warmup_steps + args.measured_steps)
    cases: list[BenchmarkCase] = []

    for method in args.methods:
        case_dir = args.output_root / "toy" / method
        profile_json, profile_csv, trace_dir = _profile_paths(case_dir)
        command = [
            sys.executable,
            "-m",
            "src.run",
            "task=linear",
            f"seed={args.seed}",
            "num_epochs=1",
            "batch_size=64",
            "test_batch_size=64",
            "continue_training=false",
            "save_model_every_epoch=false",
            f"profile.enabled=true",
            f"profile.warmup_steps={args.warmup_steps}",
            f"profile.trace_steps={args.trace_steps}",
            f"profile.output_file={profile_json}",
            f"profile.csv_output_file={profile_csv}",
            f"profile.trace_dir={trace_dir}",
            f"hydra.run.dir={case_dir / 'hydra'}",
            f"task.default_hyperparams.in_features={64 * total_steps}",
            "task.default_hyperparams.out_features=128",
        ]
        command.extend(_toy_method_args(method))
        cases.append(BenchmarkCase(suite="toy", method=method, command=command, case_dir=case_dir))

    return cases


def build_hf_glue_cases(args: argparse.Namespace) -> list[BenchmarkCase]:
    total_steps = max(1, args.warmup_steps + args.measured_steps)

    if args.dry_run:
        class DryRunAssets:
            glue_model_dir = args.output_root / "assets" / "models" / "tiny_roberta_seqcls"
            glue_train_file = args.output_root / "assets" / "datasets" / "glue_train.csv"
            glue_validation_file = args.output_root / "assets" / "datasets" / "glue_validation.csv"

        assets = DryRunAssets()
    else:
        assets = prepare_assets(args.output_root)

    cases: list[BenchmarkCase] = []
    for method in args.methods:
        case_dir = args.output_root / "hf_glue" / method
        profile_json, profile_csv, trace_dir = _profile_paths(case_dir)

        command = build_glue_command(case_dir / "runner_output", assets)
        command = _set_or_append_arg(command, "--max_steps", str(total_steps))
        command = _set_or_append_arg(command, "--max_train_samples", str(max(8, total_steps * 2)))
        command = _set_or_append_arg(command, "--seed", str(args.seed))

        command.extend(_hf_method_args(method))
        command.extend(
            [
                "--profile_runtime",
                "--profile_warmup_steps",
                str(args.warmup_steps),
                "--profile_trace_steps",
                str(args.trace_steps),
                "--profile_output_file",
                str(profile_json),
                "--profile_csv_output_file",
                str(profile_csv),
                "--profile_trace_dir",
                str(trace_dir),
            ]
        )

        cases.append(BenchmarkCase(suite="hf_glue", method=method, command=command, case_dir=case_dir))

    return cases


def run_case(case: BenchmarkCase, *, fallback_pattern: re.Pattern[str]) -> dict[str, Any]:
    case.case_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = case.case_dir / "stdout.log"
    stderr_path = case.case_dir / "stderr.log"

    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    completed = subprocess.run(
        case.command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")

    profile_json_path, profile_csv_path, _ = _profile_paths(case.case_dir)
    profile_data = None
    profile_error = None
    if profile_json_path.exists():
        try:
            profile_data = json.loads(profile_json_path.read_text(encoding="utf-8"))
        except Exception as err:  # pragma: no cover - defensive
            profile_error = f"failed to parse profile.json: {err}"
    else:
        profile_error = "missing profile.json"

    fallback_regex_count = count_fallback_step_messages(
        (completed.stdout or "") + "\n" + (completed.stderr or ""),
        fallback_pattern,
    )

    status = "ok"
    failures: list[str] = []
    if completed.returncode != 0:
        status = "failed"
        failures.append(f"returncode={completed.returncode}")
        error_line = _last_nonempty_line(completed.stderr or "") or _last_nonempty_line(completed.stdout or "")
        if error_line:
            failures.append(f"error={error_line[:240]}")
    if profile_error is not None:
        status = "failed"
        failures.append(profile_error)
    if fallback_regex_count > 0:
        status = "failed"
        failures.append(f"fallback_regex_count={fallback_regex_count}")
    if not profile_csv_path.exists():
        status = "failed"
        failures.append("missing profile.csv")

    timings = (profile_data or {}).get("timings", {}) if isinstance(profile_data, dict) else {}
    memory = (profile_data or {}).get("memory", {}) if isinstance(profile_data, dict) else {}
    device = (profile_data or {}).get("device", "unknown") if isinstance(profile_data, dict) else "unknown"

    return {
        "suite": case.suite,
        "method": case.method,
        "device": str(device),
        "status": status,
        "failures": failures,
        "returncode": completed.returncode,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "profile_json": str(profile_json_path),
        "profile_csv": str(profile_csv_path),
        "fallback_regex_count": fallback_regex_count,
        "mean_step_time_s": float(timings.get("wall_time_s", {}).get("mean", 0.0)),
        "max_cuda_peak_allocated_bytes": int(memory.get("max_cuda_peak_allocated_bytes", 0)),
        "max_cuda_peak_reserved_bytes": int(memory.get("max_cuda_peak_reserved_bytes", 0)),
    }


def write_aggregate_reports(output_root: Path, case_reports: list[dict[str, Any]]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)

    aggregate_json = {
        "schema_version": 1,
        "output_root": str(output_root),
        "num_cases": len(case_reports),
        "num_failed": sum(1 for report in case_reports if report["status"] != "ok"),
        "cases": case_reports,
    }
    (output_root / "profile.json").write_text(json.dumps(aggregate_json, indent=2), encoding="utf-8")

    csv_path = output_root / "profile.csv"
    fieldnames = [
        "suite",
        "method",
        "device",
        "status",
        "returncode",
        "fallback_regex_count",
        "mean_step_time_s",
        "max_cuda_peak_allocated_bytes",
        "max_cuda_peak_reserved_bytes",
        "profile_json",
        "profile_csv",
        "stdout",
        "stderr",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for report in case_reports:
            row = {key: report.get(key) for key in fieldnames}
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    try:
        fallback_pattern = re.compile(args.fallback_pattern, flags=re.IGNORECASE)
    except re.error as err:
        print(f"Invalid --fallback-pattern regex: {err}", file=sys.stderr)
        return 2

    if not args.dry_run:
        try:
            import torch
        except ModuleNotFoundError:
            print("PyTorch is required for this benchmark harness.", file=sys.stderr)
            return 2
        if not torch.cuda.is_available():
            print("CUDA is not available; running benchmark on CPU.", file=sys.stderr)

    cases = [*build_toy_cases(args), *build_hf_glue_cases(args)]

    if args.dry_run:
        for case in cases:
            command_text = " ".join(str(token) for token in case.command)
            print(f"[{case.suite}:{case.method}] {command_text}")
        return 0

    reports: list[dict[str, Any]] = []
    for case in cases:
        report = run_case(case, fallback_pattern=fallback_pattern)
        reports.append(report)
        status = report["status"]
        print(f"[{case.suite}:{case.method}] status={status}")
        if report["failures"]:
            print("  failures=" + ", ".join(report["failures"]))

    write_aggregate_reports(args.output_root, reports)

    has_failures = any(report["status"] != "ok" for report in reports)
    return 1 if has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
