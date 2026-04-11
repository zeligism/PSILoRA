from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")

from oplora_training_args import (
    reject_legacy_adapter_cli_flags,
    resolve_adapter_config,
    resolve_psilora_hyperparams,
    validate_adapter_flags,
)


def _make_training_args(**overrides):
    defaults = dict(
        optim="sgd",
        weight_decay=0.0,
        do_train=True,
        adapter_method="full",
        adapter_optimizer="default",
        target_modules="q_proj,v_proj",
        lora_rank=8,
        lora_alpha=16.0,
        psilora_lookahead_iters=1,
        learning_rate_for_non_lora=1e-4,
        psilora_metric_power=0.5,
        profile_warmup_steps=0,
        profile_trace_steps=0,
        lora_one_init_batch_size=1,
        lora_one_init_iters=8,
        lora_one_gamma=128.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(
    ("overrides", "expected_method", "expected_family"),
    [
        ({"adapter_method": "lora"}, "lora", "lora"),
        ({"adapter_method": "lora", "adapter_optimizer": "lora_one"}, "lora", "lora"),
        ({"adapter_method": "svdlora"}, "svdlora", "svdlora"),
        ({"adapter_method": "svdlora", "adapter_optimizer": "svdlora_fista"}, "svdlora", "svdlora"),
        ({"adapter_method": "lora", "adapter_optimizer": "psilora"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "scaled_psilora"}, "lora", "psilora"),
    ],
)
def test_resolve_adapter_config_maps_method_and_family(
    overrides: dict, expected_method: str, expected_family: str
) -> None:
    args = _make_training_args(**overrides)

    adapter_config = resolve_adapter_config(args)

    assert adapter_config.method == expected_method
    assert adapter_config.family == expected_family
    assert adapter_config.enabled is True


def test_resolve_adapter_config_rejects_full_with_non_default_optimizer() -> None:
    args = _make_training_args(adapter_method="full", adapter_optimizer="psilora")

    with pytest.raises(
        ValueError,
        match="requires `--adapter_optimizer default`",
    ):
        resolve_adapter_config(args)


def test_resolve_adapter_config_rejects_incompatible_method_optimizer_pair() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="svdlora_fista")

    with pytest.raises(ValueError, match="requires `--adapter_method svdlora`"):
        resolve_adapter_config(args)


def test_validate_adapter_flags_rejects_lora_only_optimizer_for_svdlora_method() -> None:
    args = _make_training_args(adapter_method="svdlora", adapter_optimizer="psilora_proj")

    with pytest.raises(ValueError, match="requires `--adapter_method lora`"):
        validate_adapter_flags(args)


def test_validate_adapter_flags_rejects_svdlora_only_optimizer_for_lora_method() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="svdlora_fista")

    with pytest.raises(ValueError, match="requires `--adapter_method svdlora`"):
        validate_adapter_flags(args)


def test_validate_adapter_flags_requires_target_modules_for_adapter() -> None:
    args = _make_training_args(adapter_method="lora", target_modules="  ")

    with pytest.raises(ValueError, match="Adapter methods require `--target_modules`"):
        validate_adapter_flags(args)


def test_reject_legacy_adapter_cli_flags_reports_replacements() -> None:
    with pytest.raises(ValueError) as err:
        reject_legacy_adapter_cli_flags(["--use_lora", "--use_oplora_scaled=true"])

    message = str(err.value)
    assert "--use_lora" in message
    assert "--use_oplora_scaled" in message
    assert "--adapter_method lora --adapter_optimizer default" in message
    assert "--adapter_method lora --adapter_optimizer scaled_psilora" in message


def test_reject_legacy_adapter_cli_flags_allows_new_interface() -> None:
    reject_legacy_adapter_cli_flags(
        ["--adapter_method", "lora", "--adapter_optimizer", "scaled_psilora"]
    )


def test_run_clm_rejects_legacy_flags_before_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datasets")
    pytest.importorskip("evaluate")
    run_clm = pytest.importorskip("run_clm", exc_type=ImportError)

    monkeypatch.setattr(run_clm.sys, "argv", ["run_clm.py", "--use_lora"])

    with pytest.raises(ValueError, match="Legacy adapter CLI flags are no longer supported"):
        run_clm.main()


def test_resolve_adapter_config_accepts_legacy_optimizer_alias() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="oplora_scaled")
    adapter_config = resolve_adapter_config(args)
    assert adapter_config.optimizer == "scaled_psilora"
    assert adapter_config.optimizer_mode == "psilora"


def test_resolve_psilora_hyperparams_accepts_legacy_aliases() -> None:
    args = _make_training_args(oplora_lmbd=3e-2, oplora_lookahead_iters=4, oplora_metric_power=0.25)
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.lmbd == pytest.approx(3e-2)
    assert resolved.lookahead_iters == 4
    assert resolved.metric_power == pytest.approx(0.25)


def test_resolve_psilora_hyperparams_rejects_conflicting_old_and_new_values() -> None:
    args = _make_training_args(psilora_lmbd=3e-2, oplora_lmbd=2e-2)
    with pytest.raises(ValueError, match="Conflicting values"):
        resolve_psilora_hyperparams(args)
