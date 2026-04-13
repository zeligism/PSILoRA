from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_profile_benchmark.py"


def _load_profile_benchmark_module():
    module_name = "tests_run_profile_benchmark_module"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_profile_benchmark_dry_run_matrix_and_step_settings() -> None:
    warmup_steps = 2
    measured_steps = 3
    total_steps = warmup_steps + measured_steps

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dry-run",
            "--seed",
            "99",
            "--warmup-steps",
            str(warmup_steps),
            "--measured-steps",
            str(measured_steps),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 14

    expected_labels = {
        "[toy:full]",
        "[toy:lora]",
        "[toy:svdlora]",
        "[toy:svdlora_randomized]",
        "[toy:svdlora_lanczos]",
        "[toy:psilora]",
        "[toy:scaled_psilora]",
        "[hf_glue:full]",
        "[hf_glue:lora]",
        "[hf_glue:svdlora]",
        "[hf_glue:svdlora_randomized]",
        "[hf_glue:svdlora_lanczos]",
        "[hf_glue:psilora]",
        "[hf_glue:scaled_psilora]",
    }

    found_labels = {line.split(" ", 1)[0] for line in lines}
    assert found_labels == expected_labels

    for line in lines:
        if line.startswith("[toy:"):
            assert "seed=99" in line
            assert f"profile.warmup_steps={warmup_steps}" in line
            assert f"task.default_hyperparams.in_features={64 * total_steps}" in line
        if line.startswith("[hf_glue:"):
            assert "--profile_warmup_steps 2" in line
            assert "--max_steps 5" in line
            assert "--seed 99" in line
        if line.startswith("[toy:svdlora_randomized]"):
            assert "svdlora_projection_backend=randomized" in line
        if line.startswith("[toy:svdlora_lanczos]"):
            assert "svdlora_projection_backend=lanczos" in line
        if line.startswith("[hf_glue:svdlora_randomized]"):
            assert "--svdlora_projection_backend randomized" in line
        if line.startswith("[hf_glue:svdlora_lanczos]"):
            assert "--svdlora_projection_backend lanczos" in line


def test_run_case_falls_back_to_regex_when_profile_has_no_structured_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _load_profile_benchmark_module()
    case_dir = tmp_path / "toy" / "scaled_psilora"
    case_dir.mkdir(parents=True, exist_ok=True)

    (case_dir / "profile.json").write_text(json.dumps({"timings": {}, "memory": {}, "steps": []}), encoding="utf-8")
    (case_dir / "profile.csv").write_text("step_index\n0\n", encoding="utf-8")

    def _fake_subprocess_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=kwargs.get("args", []),
            returncode=0,
            stdout="Fallback SGD step on self.lora",
            stderr="",
        )

    monkeypatch.setattr(benchmark.subprocess, "run", _fake_subprocess_run)

    case = benchmark.BenchmarkCase(
        suite="toy",
        method="scaled_psilora",
        command=["python", "-m", "src.run"],
        case_dir=case_dir,
    )
    report = benchmark.run_case(
        case,
        fallback_pattern=benchmark.re.compile(benchmark.DEFAULT_FALLBACK_PATTERN, flags=benchmark.re.IGNORECASE),
    )

    assert report["status"] == "failed"
    assert report["fallback_regex_count"] == 1
    assert "fallback_regex_count=1" in report["failures"]


def test_profile_benchmark_dry_run_accepts_method_filter_and_custom_pattern() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dry-run",
            "--methods",
            "psilora,scaled_psilora",
            "--fallback-pattern",
            "fallback .* step",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 4
    assert {line.split(" ", 1)[0] for line in lines} == {
        "[toy:psilora]",
        "[toy:scaled_psilora]",
        "[hf_glue:psilora]",
        "[hf_glue:scaled_psilora]",
    }
