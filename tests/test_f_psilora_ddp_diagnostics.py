import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(filename: str, module_name: str):
    script_path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_ddp_cost_geometry_matches_qwen_collective_counts() -> None:
    bench = _load_script(
        "benchmark_f_psilora_ddp_costs.py",
        "tests_benchmark_f_psilora_ddp_costs",
    )
    args = bench.parse_args([])
    shapes = bench._collective_shapes(args)

    assert len(shapes["metric"]) == 112
    assert len(shapes["projection"]) == 112
    assert sum(len(values) for values in shapes.values()) == 224
    assert sum(shapes["metric"]) == 136_192
    assert sum(shapes["projection"]) == 1_089_536
    assert 4 * sum(sum(values) for values in shapes.values()) == 4_902_912


def test_ddp_cost_parser_rejects_nonpositive_geometry() -> None:
    bench = _load_script(
        "benchmark_f_psilora_ddp_costs.py",
        "tests_benchmark_f_psilora_ddp_costs_invalid",
    )
    with pytest.raises(SystemExit):
        bench.parse_args(["--layers", "0"])


def test_qwen_diagnostic_defaults_build_four_gpu_matched_commands(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_ddp_diagnostics",
    )
    args = bench.parse_args(["--output-root", str(tmp_path)])

    assert tuple(args.cases) == bench.DEFAULT_CASES
    for case_name in args.cases:
        command = bench.build_case_command(args, bench.CASE_SPECS[case_name], tmp_path / case_name)
        command_text = " ".join(command)
        assert "--nproc_per_node 4" in command_text
        assert "--gradient_accumulation_steps 1" in command_text
        assert "--max_steps 250" in command_text
        assert "--profile_warmup_steps 50" in command_text
        assert "--profile_trace_steps 5" in command_text
        assert f"--profile_trace_dir {tmp_path / case_name / 'trace'}" in command_text


def test_qwen_diagnostic_no_clip_override_is_isolated(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_ddp_no_clip",
    )
    args = bench.parse_args(["--output-root", str(tmp_path)])

    for case_name, case in bench.CASE_SPECS.items():
        command = bench.build_case_command(args, case, tmp_path / case_name)
        max_grad_norm_indices = [index for index, token in enumerate(command) if token == "--max_grad_norm"]
        if case_name == "f_psilora_rf0_no_clip":
            assert len(max_grad_norm_indices) == 1
            assert command[max_grad_norm_indices[0] + 1] == "0.0"
        else:
            assert max_grad_norm_indices == []


def test_qwen_diagnostic_manifest_reports_clipping_delta(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_ddp_manifest",
    )
    args = bench.parse_args(["--output-root", str(tmp_path)])
    cases = [
        {
            "case": "f_psilora_rf0_reference",
            "slowest_rank_mean_step_time_s": 0.8,
        },
        {
            "case": "f_psilora_rf0_no_clip",
            "slowest_rank_mean_step_time_s": 0.6,
        },
    ]

    bench._write_manifest(args, cases)

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["gradient_accumulation_steps"] == 1
    assert manifest["interpretation"]["clipping_cost_s"] == pytest.approx(0.2)
    assert manifest["interpretation"]["clipping_speedup"] == pytest.approx(4.0 / 3.0)
    assert manifest["cases"][0]["tokens_per_second"] == pytest.approx(32 * 1024 / 0.8)