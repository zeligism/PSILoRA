from dataclasses import dataclass, field
from typing import Iterable, Optional

from transformers import Seq2SeqTrainingArguments, TrainingArguments


ADAPTER_METHOD_CHOICES = ("full", "lora", "svdlora")
ADAPTER_OPTIMIZER_CHOICES = (
    "default",
    "lora_one",
    "lora_pro",
    "precond_lora",
    "oplora",
    "oplora_proj",
    "oplora_fista",
    "oplora_scaled",
    "svdlora_fista",
)
OPLORA_OPTIMIZER_CHOICES = ("oplora", "oplora_proj", "oplora_fista", "oplora_scaled")
LEGACY_ADAPTER_FLAG_REPLACEMENTS = {
    "use_lora": "--adapter_method lora --adapter_optimizer default",
    "use_lora_one": "--adapter_method lora --adapter_optimizer lora_one",
    "use_lora_pro": "--adapter_method lora --adapter_optimizer lora_pro",
    "use_precond_lora": "--adapter_method lora --adapter_optimizer precond_lora",
    "use_svdlora": "--adapter_method svdlora --adapter_optimizer default",
    "use_svdlora_fista": "--adapter_method svdlora --adapter_optimizer svdlora_fista",
    "use_oplora": "--adapter_method lora --adapter_optimizer oplora",
    "use_oplora_proj": "--adapter_method lora --adapter_optimizer oplora_proj",
    "use_oplora_fista": "--adapter_method lora --adapter_optimizer oplora_fista",
    "use_oplora_scaled": "--adapter_method lora --adapter_optimizer oplora_scaled",
}


@dataclass(frozen=True)
class ResolvedAdapterConfig:
    method: str
    optimizer: str

    @property
    def enabled(self) -> bool:
        return self.method != "full"

    @property
    def family(self) -> str | None:
        if self.method == "svdlora":
            return "svdlora"
        if self.method == "lora" and self.optimizer in OPLORA_OPTIMIZER_CHOICES:
            return "oplora"
        if self.method == "lora":
            return "lora"
        return None

    @property
    def uses_lora_one_init(self) -> bool:
        return self.optimizer == "lora_one"

    @property
    def uses_svdlora_custom_modules(self) -> bool:
        return self.method == "svdlora"

    @property
    def uses_svdlora_fista_callback(self) -> bool:
        return self.optimizer == "svdlora_fista"

    @property
    def optimizer_mode(self) -> str:
        if self.optimizer == "lora_pro":
            return "lora_pro"
        if self.optimizer == "precond_lora":
            return "precond_lora"
        if self.optimizer in OPLORA_OPTIMIZER_CHOICES:
            return "oplora"
        return "default"

    @property
    def oplora_variant(self) -> str | None:
        if self.optimizer in OPLORA_OPTIMIZER_CHOICES:
            return self.optimizer
        return None


def _normalize_choice(raw_value, *, field_name: str, choices: tuple[str, ...]) -> str:
    value = raw_value.value if hasattr(raw_value, "value") else raw_value
    normalized = str(value).strip().lower()
    if normalized not in choices:
        raise ValueError(
            f"`--{field_name}` must be one of {', '.join(choices)}. Received: {raw_value!r}"
        )
    return normalized


def reject_legacy_adapter_cli_flags(argv: Iterable[str]) -> None:
    seen: set[str] = set()
    found_flags: list[str] = []

    for token in argv:
        if not token.startswith("--"):
            continue
        raw_name = token[2:].split("=", 1)[0]
        if raw_name in LEGACY_ADAPTER_FLAG_REPLACEMENTS and raw_name not in seen:
            found_flags.append(raw_name)
            seen.add(raw_name)

    if not found_flags:
        return

    replacements = "\n".join(
        f"  --{legacy_flag} -> {LEGACY_ADAPTER_FLAG_REPLACEMENTS[legacy_flag]}"
        for legacy_flag in found_flags
    )
    raise ValueError(
        "Legacy adapter CLI flags are no longer supported.\n"
        "Use `--adapter_method` + `--adapter_optimizer` instead.\n"
        f"Detected: {', '.join(f'--{flag}' for flag in found_flags)}\n"
        "Migration:\n"
        f"{replacements}"
    )


def _validate_method_optimizer_pair(method: str, optimizer: str) -> None:
    if method == "full" and optimizer != "default":
        raise ValueError("`--adapter_method full` requires `--adapter_optimizer default`.")
    if method == "lora" and optimizer == "svdlora_fista":
        raise ValueError("`--adapter_optimizer svdlora_fista` requires `--adapter_method svdlora`.")
    if method == "svdlora" and optimizer in {
        "lora_one",
        "lora_pro",
        "precond_lora",
        "oplora",
        "oplora_proj",
        "oplora_fista",
        "oplora_scaled",
    }:
        raise ValueError(
            f"`--adapter_optimizer {optimizer}` requires `--adapter_method lora`."
        )
    if method == "svdlora" and optimizer not in {"default", "svdlora_fista"}:
        raise ValueError(
            f"`--adapter_optimizer {optimizer}` is incompatible with `--adapter_method svdlora`."
        )
    if method == "lora" and optimizer not in {
        "default",
        "lora_one",
        "lora_pro",
        "precond_lora",
        "oplora",
        "oplora_proj",
        "oplora_fista",
        "oplora_scaled",
    }:
        raise ValueError(
            f"`--adapter_optimizer {optimizer}` is incompatible with `--adapter_method lora`."
        )


def resolve_adapter_config(training_args) -> ResolvedAdapterConfig:
    method = _normalize_choice(
        getattr(training_args, "adapter_method", "full"),
        field_name="adapter_method",
        choices=ADAPTER_METHOD_CHOICES,
    )
    optimizer = _normalize_choice(
        getattr(training_args, "adapter_optimizer", "default"),
        field_name="adapter_optimizer",
        choices=ADAPTER_OPTIMIZER_CHOICES,
    )
    _validate_method_optimizer_pair(method, optimizer)
    return ResolvedAdapterConfig(method=method, optimizer=optimizer)


def get_adapter_method(training_args):
    adapter_config = resolve_adapter_config(training_args)
    return None if adapter_config.method == "full" else adapter_config.method


def uses_adapter_training(training_args):
    return resolve_adapter_config(training_args).enabled


def is_sgd_optimizer(optim_name) -> bool:
    if optim_name is None:
        return False
    if hasattr(optim_name, "value"):
        optim_name = optim_name.value
    normalized = str(optim_name).strip().lower()
    return normalized == "sgd" or normalized.startswith("sgd_")


def validate_adapter_flags(training_args):
    adapter_config = resolve_adapter_config(training_args)

    if adapter_config.enabled:
        if training_args.target_modules is None or not any(
            target_module.strip() for target_module in training_args.target_modules.split(",")
        ):
            raise ValueError("Adapter methods require `--target_modules`.")
        if training_args.lora_rank <= 0:
            raise ValueError("`--lora_rank` must be positive when adapter training is enabled.")
        if training_args.lora_alpha <= 0:
            raise ValueError("`--lora_alpha` must be positive when adapter training is enabled.")

    if adapter_config.uses_lora_one_init:
        if training_args.lora_one_init_batch_size <= 0:
            raise ValueError("`--lora_one_init_batch_size` must be positive.")
        if training_args.lora_one_init_iters <= 0:
            raise ValueError("`--lora_one_init_iters` must be positive.")
        if training_args.lora_one_gamma <= 0:
            raise ValueError("`--lora_one_gamma` must be positive.")
        if not training_args.do_train:
            raise ValueError("`--adapter_optimizer lora_one` requires `--do_train`.")

    if adapter_config.optimizer == "lora_pro":
        if not training_args.do_train:
            raise ValueError("`--adapter_optimizer lora_pro` requires `--do_train`.")
        if training_args.weight_decay != 0.0:
            raise ValueError(
                "`--adapter_optimizer lora_pro` currently requires `--weight_decay 0.0` "
                "on the HF adapter-only path."
            )

    if adapter_config.optimizer in OPLORA_OPTIMIZER_CHOICES:
        if not is_sgd_optimizer(training_args.optim):
            raise ValueError("OPLoRA adapter optimizers currently require an SGD optimizer.")
        if training_args.weight_decay != 0.0:
            raise ValueError("OPLoRA adapter optimizers currently require `--weight_decay 0.0`.")
        if training_args.oplora_lookahead_iters < 0:
            raise ValueError("`--oplora_lookahead_iters` must be >= 0.")
        if training_args.learning_rate_for_non_lora <= 0:
            raise ValueError("`--learning_rate_for_non_lora` must be positive.")

    if adapter_config.optimizer == "oplora_scaled" and not (0.0 <= training_args.oplora_metric_power <= 1.0):
        raise ValueError("`--oplora_metric_power` must be between 0 and 1 for scaled OPLoRA.")

    if training_args.profile_warmup_steps < 0:
        raise ValueError("`--profile_warmup_steps` must be >= 0.")
    if training_args.profile_trace_steps < 0:
        raise ValueError("`--profile_trace_steps` must be >= 0.")


@dataclass
class OPLoRATrainingArguments(TrainingArguments):
    lora_rank: int = field(
        default=8,
        metadata={"help": "LoRA rank r"}
    )
    lora_alpha: float = field(
        default=16,
        metadata={"help": "LoRA alpha parameter"}
    )
    lora_dropout: float = field(
        default=0.1, metadata={"help": "dropout rate for LoRA modules"}
    )
    target_modules: Optional[str] = field(
        default=None, metadata={"help": "which modules to add LoRA layer to"}
    )
    adapter_method: str = field(
        default="full",
        metadata={
            "help": "Adapter method to train: `full`, `lora`, or `svdlora`.",
            "choices": ADAPTER_METHOD_CHOICES,
        },
    )
    adapter_optimizer: str = field(
        default="default",
        metadata={
            "help": (
                "Adapter optimizer variant: `default`, `lora_one`, `lora_pro`, `precond_lora`, "
                "`oplora`, `oplora_proj`, `oplora_fista`, `oplora_scaled`, or `svdlora_fista`."
            ),
            "choices": ADAPTER_OPTIMIZER_CHOICES,
        },
    )
    oplora_lmbd: float = field(
        default=1e-2, metadata={"help": "OPLoRA's lmbd"}
    )
    oplora_lookahead_iters: int = field(
        default=1, metadata={"help": "OPLoRA's lookahead_iters (>= 0)"}
    )
    oplora_damping: float = field(
        default=0.1, metadata={"help": "OPLoRA's damping factor for scaled OPLoRA"}
    )
    oplora_beta1: float = field(
        default=0.9, metadata={"help": "OPLoRA's beta1 for scaled OPLoRA"}
    )
    oplora_beta2: float = field(
        default=0.999, metadata={"help": "OPLoRA's beta2 for scaled OPLoRA"}
    )
    oplora_kfac_metric: bool = field(
        default=False, metadata={"help": "Whether to use KFAC metric for scaled OPLoRA"}
    )
    oplora_metric_power: float = field(
        default=0.5, metadata={"help": "Fractional power for scaled OPLoRA metric (0 to 1)"}
    )
    learning_rate_for_non_lora: float = field(
        default=5e-5, metadata={"help": "Learning rate for non-LoRA parameters (used with scaled OPLoRA)"}
    )
    profile_runtime: bool = field(
        default=False,
        metadata={"help": "Enable runtime profiling and emit profile artifacts."},
    )
    profile_output_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to output JSON profile file. Defaults to <output_dir>/profile.json when enabled."},
    )
    profile_csv_output_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to output CSV profile file. Defaults to <output_dir>/profile.csv when enabled."},
    )
    profile_warmup_steps: int = field(
        default=0,
        metadata={"help": "Number of initial training steps excluded from profile timing summary."},
    )
    profile_trace_steps: int = field(
        default=0,
        metadata={"help": "Number of active steps for optional Chrome trace emission (0 disables trace)."},
    )
    profile_trace_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory used for optional Chrome trace artifacts."},
    )
    momentum: float = field(
        default=0.9, metadata={"help": "SGD's momentum"}
    )
    lora_one_init_batch_size: int = field(
        default=1, metadata={"help": "micro-batch size used for LoRA-One gradient estimation"}
    )
    lora_one_init_iters: int = field(
        default=8, metadata={"help": "number of batches used for LoRA-One gradient estimation"}
    )
    lora_one_gamma: float = field(
        default=128.0, metadata={"help": "LoRA-One gamma scaling used in spectral initialization"}
    )


@dataclass
class OPLoRASeq2SeqTrainingArguments(Seq2SeqTrainingArguments, OPLoRATrainingArguments):
    pass
