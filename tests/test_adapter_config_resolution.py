from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")

from oplora_training_args import resolve_adapter_config, validate_adapter_flags


def _make_training_args(**overrides):
    defaults = dict(
        optim="sgd",
        weight_decay=0.0,
        do_train=True,
        use_lora=False,
        use_lora_one=False,
        use_lora_pro=False,
        use_precond_lora=False,
        use_svdlora=False,
        use_svdlora_fista=False,
        use_oplora=False,
        use_oplora_proj=False,
        use_oplora_fista=False,
        use_oplora_scaled=False,
        target_modules="q_proj,v_proj",
        lora_rank=8,
        lora_alpha=16.0,
        oplora_lookahead_iters=1,
        learning_rate_for_non_lora=1e-4,
        oplora_metric_power=0.5,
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
        ({"use_lora": True}, "lora", "lora"),
        ({"use_lora": True, "use_lora_one": True}, "lora_one", "lora"),
        ({"use_svdlora": True}, "svdlora", "svdlora"),
        ({"use_svdlora": True, "use_svdlora_fista": True}, "svdlora_fista", "svdlora"),
        ({"use_oplora": True}, "oplora", "oplora"),
        ({"use_oplora": True, "use_oplora_scaled": True}, "oplora_scaled", "oplora"),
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


def test_resolve_adapter_config_rejects_multiple_lora_variants() -> None:
    args = _make_training_args(use_lora=True, use_lora_one=True, use_lora_pro=True)

    with pytest.raises(
        ValueError,
        match="Only one of `--use_lora_one`, `--use_lora_pro`, or `--use_precond_lora`",
    ):
        resolve_adapter_config(args)


def test_resolve_adapter_config_rejects_cross_family_mix() -> None:
    args = _make_training_args(use_lora=True, use_lora_one=True, use_svdlora=True)

    with pytest.raises(ValueError, match="Adapter methods are mutually exclusive"):
        resolve_adapter_config(args)


def test_validate_adapter_flags_requires_svdlora_parent_flag() -> None:
    args = _make_training_args(use_svdlora_fista=True)

    with pytest.raises(ValueError, match="`--use_svdlora_fista` requires `--use_svdlora`"):
        validate_adapter_flags(args)


def test_validate_adapter_flags_requires_oplora_parent_flag() -> None:
    args = _make_training_args(use_oplora_proj=True)

    with pytest.raises(ValueError, match="`--use_oplora_proj` requires `--use_oplora`"):
        validate_adapter_flags(args)


def test_validate_adapter_flags_requires_target_modules_for_adapter() -> None:
    args = _make_training_args(use_lora=True, target_modules="  ")

    with pytest.raises(ValueError, match="Adapter methods require `--target_modules`"):
        validate_adapter_flags(args)
