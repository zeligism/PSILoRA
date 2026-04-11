import importlib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_svdlora_fista_config_uses_supported_target():
    config_path = REPO_ROOT / "src/conf/optimizer/svdlora_fista.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    assert "_target_: src.oplora.svdlora_optimizers.SVDLoRAFISTA" in config_text


def test_legacy_svdlora_configs_removed():
    assert not (REPO_ROOT / "src/conf/optimizer/svdlora_apgd.yaml").exists()
    assert not (REPO_ROOT / "src/conf/optimizer/svdlora_new.yaml").exists()


def test_optimizer_config_targets_use_split_optimizer_modules():
    expected_targets = {
        "psilora.yaml": "_target_: src.oplora.optimizers.oplora_family.PSILoraOptimizer",
        "psilora_proj.yaml": "_target_: src.oplora.optimizers.oplora_family.PSILoraOptimizerProj",
        "scaled_psilora.yaml": "_target_: src.oplora.optimizers.scaled.ScaledPSILoraOptimizer",
        "psilora_fista.yaml": "_target_: src.oplora.optimizers.experimental.PSILoraOptimizerFISTA",
        "oplora.yaml": "_target_: src.oplora.optimizers.oplora_family.PSILoraOptimizer",
        "oplora_proj.yaml": "_target_: src.oplora.optimizers.oplora_family.PSILoraOptimizerProj",
        "scaled_oplora.yaml": "_target_: src.oplora.optimizers.scaled.ScaledPSILoraOptimizer",
        "oplora_fista.yaml": "_target_: src.oplora.optimizers.experimental.PSILoraOptimizerFISTA",
        "oplora_vr.yaml": "_target_: src.oplora.optimizers.experimental.PSILoraOptimizerVR",
        "sgd_precond_lora.yaml": "_target_: src.oplora.optimizers.preconditioned.SGDWithPreconditionedLora",
        "adamw_precond_lora.yaml": "_target_: src.oplora.optimizers.preconditioned.AdamWWithPreconditionedLora",
    }

    for filename, expected_target in expected_targets.items():
        config_path = REPO_ROOT / "src/conf/optimizer" / filename
        config_text = config_path.read_text(encoding="utf-8")
        assert expected_target in config_text


def test_optimizer_module_hard_break_and_new_paths():
    split_pkg = importlib.import_module("src.oplora.optimizers")
    assert hasattr(split_pkg, "PSILoraOptimizer")
    assert hasattr(split_pkg, "ScaledPSILoraOptimizer")
    assert hasattr(split_pkg, "OPLoraOptimizer")
    assert hasattr(split_pkg, "ScaledOPLoraOptimizer")

    importlib.import_module("src.oplora.optimizers.oplora_family")
    importlib.import_module("src.oplora.optimizers.scaled")
    importlib.import_module("src.oplora.optimizers.lora_pro")
    importlib.import_module("src.oplora.optimizers.preconditioned")
    importlib.import_module("src.oplora.optimizers.experimental")

    importlib.import_module("oplora.optimizers")

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.oplora.optimizer")

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("oplora.optimizer")
