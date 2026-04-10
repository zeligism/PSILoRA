import logging

from peft import LoraConfig, get_peft_model

from lora_one_for_hf import initialize_lora_one
from oplora_training_args import uses_adapter_training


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


def wrap_hf_model_with_lora(
    model,
    training_args,
    *,
    task_type: str,
    log: logging.Logger,
    fan_in_fan_out: bool = False,
    modules_to_save: list[str] | None = None,
):
    if not uses_adapter_training(training_args):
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

    if training_args.use_svdlora:
        _register_svdlora_modules(peft_config)

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def maybe_initialize_hf_lora_one(model, train_dataset, data_collator, training_args, log: logging.Logger) -> None:
    if not training_args.use_lora_one:
        return

    log.info("-----> Using LoRA-One")
    initialize_lora_one(
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
        training_args=training_args,
        log=log,
    )


def build_hf_callbacks(training_args, log: logging.Logger) -> list:
    if not training_args.use_svdlora:
        return []

    if training_args.use_svdlora_fista:
        log.info("-----> Using SVDLoRA with FISTA")
        from svdlora_for_hf import SVDFISTACallback

        return [SVDFISTACallback(momentum=training_args.momentum)]

    log.info("-----> Using SVDLoRA")
    from svdlora_for_hf import SVDCallback

    return [SVDCallback]
