import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_qwen_resources import DEFAULT_METHODS, aggregate_case, build_command, method_specs, parse_args


def test_resource_matrix_has_all_rebuttal_methods_with_matched_budget(tmp_path) -> None:
    args = parse_args(["--output-root", str(tmp_path), "--dry-run"])
    adamw_methods = {"lora_adamw", "rplora_adamw", "lora_pro", "rsvdlora", "lora_one", "dora", "galore"}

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
        if method in adamw_methods:
            assert "--optim adamw_torch" in command_text
            assert "--adam_beta1 0.9 --adam_beta2 0.99 --adam_epsilon 1e-8" in command_text
        else:
            assert "--adam_beta2" not in command

        if method == "rplora_adamw":
            assert "--learning_rate 1e-4" in command_text
            assert "--psilora_prox_reg 1e-6" in command_text


def test_resource_matrix_enforces_minimum_measurement_budget() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--warmup-steps", "19"])
    with pytest.raises(SystemExit):
        parse_args(["--measured-steps", "99"])


def test_qwen_method_specs_match_existing_experiment_configuration() -> None:
    specs = method_specs(rank=8)

    assert "--lora_one_init_batch_size 1" in " ".join(specs["lora_one"].args)

    diagonal = " ".join(specs["f_psilora_rf0"].args)
    assert "--psilora_beta2 0.99" in diagonal
    assert "--psilora_metric_type diagonal" in diagonal
    assert "--psilora_momentum_rank_multiplier 1e-10" in diagonal

    lowrank = " ".join(specs["f_psilora_rfr"].args)
    assert "--psilora_beta2 0.95" in lowrank
    assert "--psilora_metric_type lowrank" in lowrank
    assert "--psilora_metric_rank_multiplier 1" in lowrank
    assert "--psilora_momentum_rank_multiplier 1e-10" in lowrank
    assert "--psilora_precondition_frequency 5" in lowrank

    for method in ("f_psilora_rf0", "f_psilora_rfr"):
        method_args = " ".join(specs[method].args)
        assert "--psilora_min_update_prox_reg 1e-6" in method_args
        assert "--psilora_min_momentum_prox_reg 1e-6" in method_args
        assert "--psilora_min_metric_prox_reg 1e-6" in method_args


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