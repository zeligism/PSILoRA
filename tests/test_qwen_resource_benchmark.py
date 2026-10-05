import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_qwen_resources import DEFAULT_METHODS, build_command, main, method_specs, parse_args


def test_resource_matrix_has_all_rebuttal_methods_with_matched_budget(tmp_path) -> None:
    args = parse_args(["--output-root", str(tmp_path), "--dry-run"])
    adamw_methods = {"lora_adamw", "rplora_adamw", "lora_pro", "rsvdlora", "lora_one", "dora", "galore"}

    assert len(DEFAULT_METHODS) == 12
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


@pytest.mark.parametrize("option", ["--rank", "--metric-rank", "--block-size", "--global-batch-size", "--per-device-train-batch-size", "--precondition-frequency"])
def test_resource_matrix_rejects_nonpositive_sizes(option) -> None:
    with pytest.raises(SystemExit):
        parse_args([option, "0"])


def test_short_sequence_high_rank_controls_are_matched(tmp_path) -> None:
    args = parse_args([
        "--rank", "64", "--metric-rank", "4", "--precondition-frequency", "10",
        "--num-gpus", "4", "--block-size", "256", "--global-batch-size", "4",
        "--per-device-train-batch-size", "1", "--target-modules", "q_proj,k_proj,v_proj,o_proj",
        "--no-gradient-checkpointing", "--dry-run",
    ])
    for method in ("lora_adamw", "f_psilora_rf0", "f_psilora_rfr", "f_psilora_rfr_no_grad"):
        command = build_command(args, method, tmp_path / method)
        text = " ".join(command)
        assert "--lora_rank 64 --lora_alpha 64" in text
        assert "--block_size 256" in text
        assert "--gradient_accumulation_steps 1" in text
        assert "--target_modules q_proj,k_proj,v_proj,o_proj" in text
        assert "--gradient_checkpointing" not in command
        if "rfr" in method:
            assert "--psilora_metric_rank_multiplier 0.0625" in text
            assert "--psilora_precondition_frequency 10" in text
        else:
            assert "--psilora_metric_rank_multiplier" not in command
            assert "--psilora_precondition_frequency" not in command


def test_new_controls_preserve_legacy_diagnostic_namespace(tmp_path) -> None:
    from argparse import Namespace

    args = Namespace(model="Qwen/Qwen2.5-1.5B", num_gpus=4, block_size=1024,
                     global_batch_size=32, per_device_train_batch_size=8, rank=8,
                     warmup_steps=20, measured_steps=100, seed=0)
    command = build_command(args, "f_psilora_rfr", tmp_path)
    assert "--psilora_metric_rank_multiplier 1" in " ".join(command)
    assert "--psilora_precondition_frequency 5" in " ".join(command)
    assert "--gradient_checkpointing" in command


def test_qwen_method_specs_match_existing_experiment_configuration() -> None:
    specs = method_specs(rank=8)

    assert "--lora_one_init_batch_size 1" in " ".join(specs["lora_one"].args)

    diagonal = " ".join(specs["f_psilora_rf0"].args)
    assert "--psilora_beta2 0.99" in diagonal
    assert "--psilora_metric_type diagonal" in diagonal
    assert "--psilora_momentum_rank_multiplier 1e-10" in diagonal
    assert "--psilora_compile_projection" not in diagonal

    compiled_diagonal = " ".join(specs["f_psilora_rf0_compiled"].args)
    assert "--psilora_beta2 0.99" in compiled_diagonal
    assert "--psilora_metric_type diagonal" in compiled_diagonal
    assert "--psilora_momentum_rank_multiplier 1e-10" in compiled_diagonal
    assert "--psilora_compile_projection" in compiled_diagonal

    no_grad_diagonal = " ".join(specs["f_psilora_rf0_no_grad"].args)
    assert "--psilora_beta2 0.99" in no_grad_diagonal
    assert "--psilora_metric_type diagonal" in no_grad_diagonal
    assert "--psilora_compile_projection" not in no_grad_diagonal
    assert "--psilora_no_lora_autograd_grads true" in no_grad_diagonal

    lowrank = " ".join(specs["f_psilora_rfr"].args)
    assert "--psilora_beta2 0.95" in lowrank
    assert "--psilora_metric_type lowrank" in lowrank
    assert "--psilora_metric_rank_multiplier 1" in lowrank
    assert "--psilora_momentum_rank_multiplier 1e-10" in lowrank
    assert "--psilora_precondition_frequency 5" in lowrank

    no_grad_lowrank = " ".join(specs["f_psilora_rfr_no_grad"].args)
    assert "--psilora_beta2 0.95" in no_grad_lowrank
    assert "--psilora_metric_type lowrank" in no_grad_lowrank
    assert "--psilora_metric_rank_multiplier 1" in no_grad_lowrank
    assert "--psilora_momentum_rank_multiplier 1e-10" in no_grad_lowrank
    assert "--psilora_precondition_frequency 5" in no_grad_lowrank
    assert "--psilora_no_lora_autograd_grads true" in no_grad_lowrank

    fast_f_psilora_methods = {
        "f_psilora_rf0",
        "f_psilora_rf0_compiled",
        "f_psilora_rf0_no_grad",
        "f_psilora_rfr",
        "f_psilora_rfr_no_grad",
    }
    for method in fast_f_psilora_methods:
        method_args = " ".join(specs[method].args)
        assert "--psilora_clip_norm_mode bf16_output" in method_args
        assert "--psilora_min_update_prox_reg 1e-6" in method_args
        assert "--psilora_min_momentum_prox_reg 1e-6" in method_args
        assert "--psilora_min_metric_prox_reg 1e-6" in method_args

    for method in set(specs) - fast_f_psilora_methods:
        assert "--psilora_clip_norm_mode" not in specs[method].args


def test_historical_experiment_launchers_keep_reference_f_psilora_recipe() -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for script_name in (
        "run_compare_methods_glue_roberta.sh",
        "run_compare_methods_wikitext_qwen_1_5b.sh",
    ):
        script = (scripts_dir / script_name).read_text(encoding="utf-8")
        assert "psilora_clip_norm_mode" not in script
        assert "psilora_no_lora_autograd_grads" not in script


def test_main_only_runs_experiments(monkeypatch, tmp_path) -> None:
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)

    assert main(["--output-root", str(tmp_path), "--methods", "lora_adamw"]) == 0
    assert len(commands) == 1
    assert str(tmp_path / "lora_adamw" / "trainer") in commands[0]
    assert not (tmp_path / "results.csv").exists()
    assert not (tmp_path / "results.json").exists()


def test_run_records_token_budget_and_rejects_configuration_reuse(monkeypatch, tmp_path) -> None:
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    flags = ["--output-root", str(tmp_path), "--methods", "f_psilora_rfr",
             "--rank", "64", "--metric-rank", "4", "--block-size", "256",
             "--num-gpus", "4", "--global-batch-size", "4", "--per-device-train-batch-size", "1"]
    assert main(flags) == 0
    config_path = tmp_path / "f_psilora_rfr" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["metric_rank"] == 4
    assert config["global_tokens_per_step"] == 1024
    assert config["local_retained_token_budget"] == 256
    assert config["gradient_accumulation_steps"] == 1
    assert config["command"] == commands[0]
    assert main([*flags, "--block-size", "128"]) == 2
    assert len(commands) == 1
    assert json.loads(config_path.read_text(encoding="utf-8")) == config


def test_main_skips_completed_experiments(monkeypatch, tmp_path, capsys) -> None:
    completed_case = tmp_path / "lora_adamw"
    (completed_case / "trainer").mkdir(parents=True)
    (completed_case / "trainer" / "all_results.json").write_text("{}", encoding="utf-8")
    (completed_case / "profile.json").write_text("{}", encoding="utf-8")
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)

    assert main([
        "--output-root", str(tmp_path),
        "--methods", "lora_adamw", "dora",
    ]) == 0
    assert len(commands) == 1
    assert str(tmp_path / "dora" / "trainer") in commands[0]
    assert "[lora_adamw] skipping completed run" in capsys.readouterr().out


def test_notebook_discovers_and_aggregates_completed_runs(monkeypatch, tmp_path) -> None:
    case_dir = tmp_path / "lora_adamw"
    trainer_dir = case_dir / "trainer"
    trainer_dir.mkdir(parents=True)
    (trainer_dir / "all_results.json").write_text(json.dumps({"eval_loss": 2.5}), encoding="utf-8")
    for rank, step_time, allocated, reserved, state_bytes in (
        (0, 2.0, 100, 300, 500),
        (1, 2.5, 200, 250, 600),
    ):
        profile = {
            "world_size": 2,
            "warmup_steps": 20,
            "num_measured_steps": 100,
            "timings": {"wall_time_s": {"mean": step_time}},
            "memory": {
                "max_cuda_peak_allocated_bytes": allocated,
                "max_cuda_peak_reserved_bytes": reserved,
            },
            "metrics": {"optimizer_state_tensor_bytes": {"max": state_bytes}},
        }
        (case_dir / f"profile.rank{rank}.json").write_text(json.dumps(profile), encoding="utf-8")

    monkeypatch.setenv("QWEN_RESOURCE_OUTPUT", str(tmp_path))
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "plot_qwen_resource_comparison.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    namespace = {}
    for cell in code_cells[:2]:
        exec(compile("\n".join(cell["source"]), str(notebook_path), "exec"), namespace)

    assert "f_psilora_rf0_no_grad" in namespace["METHOD_LABELS"]
    assert "f_psilora_rfr_no_grad" in namespace["METHOD_LABELS"]
    row = namespace["results"].iloc[0]
    assert row["validation_loss"] == 2.5
    assert row["peak_allocated_gpu_bytes"] == 200
    assert row["peak_reserved_gpu_bytes"] == 300
    assert row["optimizer_state_tensor_bytes_per_device"] == 600
    assert row["time_per_step_s"] == 2.5
    assert row["tokens_per_second"] == pytest.approx(32 * 1024 / 2.5)