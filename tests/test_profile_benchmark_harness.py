from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_profile_benchmark.py"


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
    assert len(lines) == 8

    expected_labels = {
        "[toy:full]",
        "[toy:lora]",
        "[toy:svdlora]",
        "[toy:oplora_scaled]",
        "[hf_glue:full]",
        "[hf_glue:lora]",
        "[hf_glue:svdlora]",
        "[hf_glue:oplora_scaled]",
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
