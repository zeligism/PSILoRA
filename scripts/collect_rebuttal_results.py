#!/usr/bin/env python3
"""Collect completed rebuttal Part A and Part B JSON artifacts into a single summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_part_a(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for method_dir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
            snap = _read_json(method_dir / "resource_snapshot.rank0.json")
            results = _read_json(method_dir / "trainer" / "all_results.json")
            cfg = _read_json(method_dir / "run_config.json")
            if snap is None or results is None:
                continue
            peak_alloc = int(snap["training_including_warmup_peak_allocated_bytes"])
            state_bytes = int(snap["registered_state_bytes"])
            direct_bytes = int(snap.get("direct_tensor_state_bytes", state_bytes))
            nested_bytes = int(snap.get("nested_state_bytes", 0))
            scratch_bytes = int(snap.get("exclusive_scratch_bytes", 0))
            rows.append(
                {
                    "cell": cell_dir.name,
                    "method": method_dir.name,
                    "rank": cfg.get("rank") if cfg else None,
                    "metric_rank": cfg.get("metric_rank") if cfg else None,
                    "block_size": cfg.get("block_size") if cfg else None,
                    "clip_norm_mode": cfg.get("psilora_clip_norm_mode") if cfg else None,
                    "training_including_warmup_peak_allocated_bytes": peak_alloc,
                    "peak_allocated_gib": round(peak_alloc / (1024 ** 3), 4),
                    "direct_tensor_state_bytes": direct_bytes,
                    "direct_tensor_state_mib": round(direct_bytes / (1024 ** 2), 4),
                    "nested_state_mib": round(nested_bytes / (1024 ** 2), 4),
                    "registered_state_bytes": state_bytes,
                    "registered_state_mib": round(state_bytes / (1024 ** 2), 4),
                    "exclusive_scratch_mib": round(scratch_bytes / (1024 ** 2), 4),
                    "synchronized_step_mean_s": snap.get("synchronized_step_mean_s"),
                    "eval_loss": results.get("eval_loss"),
                }
            )
    return rows


def collect_resource_comparison(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for method_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        results = _read_json(method_dir / "trainer" / "all_results.json")
        profiles = sorted(method_dir.glob("profile.rank*.json")) or (
            [method_dir / "profile.json"] if (method_dir / "profile.json").is_file() else []
        )
        if results is None or not profiles:
            continue
        prof_objs = [p for p in (_read_json(path) for path in profiles) if p is not None]
        if not prof_objs:
            continue
        snap = _read_json(method_dir / "resource_snapshot.rank0.json")
        slowest_step_s = max(float(p["timings"]["wall_time_s"]["mean"]) for p in prof_objs)
        peak_alloc = max(int(p["memory"]["max_cuda_peak_allocated_bytes"]) for p in prof_objs)
        peak_res = max(int(p["memory"]["max_cuda_peak_reserved_bytes"]) for p in prof_objs)
        rows.append(
            {
                "method": method_dir.name,
                "world_size": int(prof_objs[0].get("world_size", len(prof_objs))),
                "eval_loss": results.get("eval_loss"),
                "slowest_rank_mean_step_time_s": slowest_step_s,
                "max_peak_allocated_gib": round(peak_alloc / (1024 ** 3), 4),
                "max_peak_reserved_gib": round(peak_res / (1024 ** 3), 4),
                "direct_tensor_state_mib": (
                    round(int(snap["direct_tensor_state_bytes"]) / (1024 ** 2), 4)
                    if snap and "direct_tensor_state_bytes" in snap
                    else None
                ),
                "nested_descriptor_state_mib": (
                    round(int(snap["nested_state_bytes"]) / (1024 ** 2), 4)
                    if snap and "nested_state_bytes" in snap
                    else None
                ),
                "registered_state_mib": (
                    round(int(snap["registered_state_bytes"]) / (1024 ** 2), 4)
                    if snap and "registered_state_bytes" in snap
                    else None
                ),
                "exclusive_scratch_mib": (
                    round(int(snap["exclusive_scratch_bytes"]) / (1024 ** 2), 4)
                    if snap and "exclusive_scratch_bytes" in snap
                    else None
                ),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize completed rebuttal TODO outputs.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "output",
        help="Base output directory containing rebuttal_* subdirectories.",
    )
    args = parser.parse_args(argv)
    out = args.output_root

    part_a = collect_part_a(out / "rebuttal_rank_crossover_1gpu")
    if part_a:
        (out / "rebuttal_rank_crossover_1gpu" / "summary.json").write_text(
            json.dumps(part_a, indent=2) + "\n", encoding="utf-8"
        )
    part_a_rf8 = collect_part_a(out / "rebuttal_rank_crossover_1gpu_rf8")
    if part_a_rf8:
        (out / "rebuttal_rank_crossover_1gpu_rf8" / "summary.json").write_text(
            json.dumps(part_a_rf8, indent=2) + "\n", encoding="utf-8"
        )
    part_a_loranorm_rf8 = collect_part_a(out / "rebuttal_rank_crossover_1gpu_loranorm_rf8")
    if part_a_loranorm_rf8:
        (out / "rebuttal_rank_crossover_1gpu_loranorm_rf8" / "summary.json").write_text(
            json.dumps(part_a_loranorm_rf8, indent=2) + "\n", encoding="utf-8"
        )

    summary = {
        "part_a_rank_crossover_1gpu": part_a,
        "part_a_rank_crossover_1gpu_rf8": part_a_rf8,
        "part_a_rank_crossover_1gpu_loranorm_rf8": part_a_loranorm_rf8,
        "step_b1_1gpu_diag_manifest": _read_json(out / "rebuttal_qwen_1gpu_diag" / "manifest.json"),
        "step_b1_1gpu_fast_flags": collect_resource_comparison(out / "rebuttal_qwen_1gpu_fast_flags"),
        "step_b1_4gpu_ddp_costs": _read_json(out / "rebuttal_f_psilora_ddp_costs" / "report.json"),
        "step_b1_4gpu_diag_manifest": _read_json(out / "rebuttal_qwen_4gpu_diag" / "manifest.json"),
        "step_b2_1gpu_clip_loss_check": _read_json(
            out / "rebuttal_qwen_1gpu_clip_loss_check" / "comparison.json"
        ),
        "step_b2_4gpu_table2": collect_resource_comparison(
            out / "rebuttal_qwen_resource_comparison_4gpu"
        ),
        "step_b2_4gpu_table2_loranorm": collect_resource_comparison(
            out / "rebuttal_qwen_resource_comparison_4gpu_loranorm"
        ),
    }

    summary_path = out / "rebuttal_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "summary_file": str(summary_path),
                "part_a_completed_rows": len(part_a),
                "part_a_rf8_completed_rows": len(part_a_rf8),
                "part_a_loranorm_rf8_completed_rows": len(part_a_loranorm_rf8),
                "step_b1_1gpu_diag_ready": summary["step_b1_1gpu_diag_manifest"] is not None,
                "step_b1_4gpu_diag_ready": summary["step_b1_4gpu_diag_manifest"] is not None,
                "step_b2_clip_check_ready": summary["step_b2_1gpu_clip_loss_check"] is not None,
                "step_b2_4gpu_table2_completed_methods": len(summary["step_b2_4gpu_table2"]),
                "step_b2_4gpu_table2_loranorm_completed_methods": len(
                    summary["step_b2_4gpu_table2_loranorm"]
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
