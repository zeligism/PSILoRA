from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_svdlora_fista_config_uses_supported_target():
    config_path = REPO_ROOT / "src/conf/optimizer/svdlora_fista.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    assert "_target_: src.oplora.svdlora_optimizers.SVDLoRAFISTA" in config_text


def test_legacy_svdlora_configs_removed():
    assert not (REPO_ROOT / "src/conf/optimizer/svdlora_apgd.yaml").exists()
    assert not (REPO_ROOT / "src/conf/optimizer/svdlora_new.yaml").exists()
