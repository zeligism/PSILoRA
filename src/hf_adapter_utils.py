import logging
from pathlib import Path

from peft import LoraConfig, get_peft_model
from transformers import TrainerCallback

from lora_one_for_hf import initialize_lora_one
from psilora_training_args import resolve_adapter_config, resolve_svdlora_hyperparams

try:
    from runtime_profiler import RuntimeProfiler
except ImportError:  # pragma: no cover - package-mode import path
    from src.runtime_profiler import RuntimeProfiler


def _parse_target_modules(target_modules: str) -> list[str]:
    modules = [target_module.strip() for target_module in target_modules.split(",") if target_module.strip()]
    if not modules:
        raise ValueError("Adapter methods require at least one non-empty target module.")
    return modules


def _register_svdlora_modules(peft_config) -> None:
    from torch.nn import Linear
    from svdlora_for_hf import SVDLoRALinear

    custom_modules = {Linear: SVDLoRALinear}

    try:
        from transformers.pytorch_utils import Conv1D

        custom_modules[Conv1D] = SVDLoRALinear
    except Exception:
        pass

    peft_config._register_custom_module(custom_modules)


def _configure_svdlora_projection(training_args) -> None:
    from svdlora_for_hf import set_svdlora_projection_config

    svdlora_hparams = resolve_svdlora_hyperparams(training_args)
    set_svdlora_projection_config(
        projection_backend=svdlora_hparams.projection_backend,
        singular_value_power=svdlora_hparams.singular_value_power,
        randomized_oversample=svdlora_hparams.randomized_oversample,
        randomized_niter=svdlora_hparams.randomized_niter,
        lanczos_maxiter=svdlora_hparams.lanczos_maxiter,
        lanczos_tol=svdlora_hparams.lanczos_tol,
        projection_fallback_to_full=svdlora_hparams.projection_fallback_to_full,
    )


def wrap_hf_model_with_lora(
    model,
    training_args,
    *,
    task_type: str,
    log: logging.Logger,
    fan_in_fan_out: bool = False,
    modules_to_save: list[str] | None = None,
):
    adapter_config = resolve_adapter_config(training_args)
    if not adapter_config.enabled:
        return model

    log.info("-----> Using LoRA")
    peft_kwargs = {
        "task_type": task_type,
        "target_modules": _parse_target_modules(training_args.target_modules),
        "r": training_args.lora_rank,
        "lora_alpha": training_args.lora_alpha,
        "lora_dropout": training_args.lora_dropout,
    }
    if fan_in_fan_out:
        peft_kwargs["fan_in_fan_out"] = True
    if modules_to_save is not None:
        peft_kwargs["modules_to_save"] = modules_to_save

    peft_config = LoraConfig(**peft_kwargs)

    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    if adapter_config.uses_svdlora_custom_modules:
        _configure_svdlora_projection(training_args)
        _register_svdlora_modules(peft_config)

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def maybe_initialize_hf_lora_one(model, train_dataset, data_collator, training_args, log: logging.Logger) -> None:
    adapter_config = resolve_adapter_config(training_args)
    if not adapter_config.uses_lora_one_init:
        return

    log.info("-----> Using LoRA-One")
    initialize_lora_one(
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
        training_args=training_args,
        log=log,
    )


def build_hf_runtime_profiler(training_args, *, profile_name: str) -> RuntimeProfiler | None:
    if not training_args.profile_runtime:
        return None

    profiler = RuntimeProfiler.from_dict(
        {
            "enabled": True,
            "output_file": training_args.profile_output_file,
            "csv_output_file": training_args.profile_csv_output_file,
            "warmup_steps": training_args.profile_warmup_steps,
            "trace_steps": training_args.profile_trace_steps,
            "trace_dir": training_args.profile_trace_dir,
        },
        profile_name=profile_name,
    )
    profiler.with_output_defaults(Path(training_args.output_dir))
    return profiler


class HFProfilerCallback(TrainerCallback):
    def __init__(self, profiler: RuntimeProfiler):
        self.profiler = profiler

    def on_train_begin(self, args, state, control, **kwargs):
        self.profiler.start()

    def on_step_begin(self, args, state, control, **kwargs):
        self.profiler.start_step(global_step=state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        optimizer = kwargs.get("optimizer")
        trainer = kwargs.get("trainer")
        if optimizer is None and trainer is not None:
            optimizer = getattr(trainer, "optimizer", None)
        get_metrics = getattr(optimizer, "get_runtime_metrics", None) if optimizer is not None else None
        if callable(get_metrics):
            self.profiler.record_step_metrics(get_metrics())
        self.profiler.end_step()

    def on_train_end(self, args, state, control, **kwargs):
        self.profiler.finalize()


def instrument_hf_trainer_with_runtime_profiler(trainer, profiler: RuntimeProfiler | None) -> None:
    if profiler is None:
        return

    trainer.add_callback(HFProfilerCallback(profiler=profiler))


def build_hf_callbacks(training_args, log: logging.Logger) -> list:
    adapter_config = resolve_adapter_config(training_args)
    if not adapter_config.uses_svdlora_custom_modules:
        return []

    if adapter_config.uses_svdlora_fista_callback:
        log.info("-----> Using SVDLoRA with FISTA")
        from svdlora_for_hf import SVDFISTACallback

        return [SVDFISTACallback(momentum=training_args.momentum)]

    log.info("-----> Using SVDLoRA")
    from svdlora_for_hf import SVDCallback

    return [SVDCallback]
