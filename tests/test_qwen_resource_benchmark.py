import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_qwen_resources import DEFAULT_METHODS, aggregate_case, build_command, parse_args


def test_resource_matrix_has_all_rebuttal_methods_with_matched_budget(tmp_path) -> None:
    args = parse_args(["--output-root", str(tmp_path), "--dry-run"])

    assert len(DEFAULT_METHODS) == 9
    for method in DEFAULT_METHODS:
        command = build_command(args, method, tmp_path / method)
        command_text = " ".join(command)
        assert "--max_steps 120" in command_text
        assert "--profile_warmup_steps 20" in command_text
        assert "--block_size 1024" in command_text
        assert "--gradient_accumulation_steps 4" in command_text
        assert "--bf16" in command
        assert "--lora_rank 8" in command_text or "--galore_rank 8" in command_text


def test_resource_matrix_enforces_minimum_measurement_budget() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--warmup-steps", "19"])
    with pytest.raises(SystemExit):
        parse_args(["--measured-steps", "99"])


def test_aggregate_case_takes_maximum_across_devices(tmp_path) -> None:
    args = parse_args(["--num-gpus", "2", "--global-batch-size", "32", "--per-device-train-batch-size", "8"])
    case_dir = tmp_path / "lora_adamw"
    trainer_dir = case_dir / "trainer"
    trainer_dir.mkdir(parents=True)
    (trainer_dir / "all_results.json").write_text(json.dumps({"eval_loss": 2.5}), encoding="utf-8")
    for rank, step_time, allocated, reserved, state_bytes in ((0, 2.0, 100, 300, 500), (1, 2.5, 200, 250, 600)):
        profile = {
            "timings": {"wall_time_s": {"mean": step_time}},
            "memory": {
                "max_cuda_peak_allocated_bytes": allocated,
                "max_cuda_peak_reserved_bytes": reserved,
            },
            "metrics": {"optimizer_state_tensor_bytes": {"max": state_bytes}},
        }
        (case_dir / f"profile.rank{rank}.json").write_text(json.dumps(profile), encoding="utf-8")

    row = aggregate_case(args, "lora_adamw", case_dir, ["python", "train.py"])

    assert row["validation_loss"] == 2.5
    assert row["peak_allocated_gpu_bytes"] == 200
    assert row["peak_reserved_gpu_bytes"] == 300
    assert row["optimizer_state_tensor_bytes_per_device"] == 600
    assert row["time_per_step_s"] == 2.5
    assert row["tokens_per_second"] == pytest.approx(32 * 1024 / 2.5)