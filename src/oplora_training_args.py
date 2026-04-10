from dataclasses import dataclass, field
from typing import Optional
from transformers import TrainingArguments, Seq2SeqTrainingArguments


ADAPTER_ENABLE_FLAGS = (
    "use_lora",
    "use_lora_one",
    "use_lora_pro",
    "use_precond_lora",
    "use_svdlora",
    "use_svdlora_fista",
    "use_oplora",
    "use_oplora_proj",
    "use_oplora_fista",
    "use_oplora_scaled",
)
LORA_VARIANT_FLAGS = (
    "use_lora_one",
    "use_lora_pro",
    "use_precond_lora",
)
OPLORA_VARIANT_FLAGS = (
    "use_oplora_proj",
    "use_oplora_fista",
    "use_oplora_scaled",
)
ADAPTER_METHOD_TO_FAMILY = {
    "lora": "lora",
    "lora_one": "lora",
    "lora_pro": "lora",
    "precond_lora": "lora",
    "svdlora": "svdlora",
    "svdlora_fista": "svdlora",
    "oplora": "oplora",
    "oplora_proj": "oplora",
    "oplora_fista": "oplora",
    "oplora_scaled": "oplora",
}


@dataclass(frozen=True)
class ResolvedAdapterConfig:
    method: str | None
    family: str | None

    @property
    def enabled(self) -> bool:
        return self.method is not None

    @property
    def uses_lora_one_init(self) -> bool:
        return self.method == "lora_one"

    @property
    def uses_svdlora_custom_modules(self) -> bool:
        return self.family == "svdlora"

    @property
    def uses_svdlora_fista_callback(self) -> bool:
        return self.method == "svdlora_fista"

    @property
    def optimizer_mode(self) -> str:
        if self.method == "lora_pro":
            return "lora_pro"
        if self.method == "precond_lora":
            return "precond_lora"
        if self.family == "oplora":
            return "oplora"
        return "default"


def _enabled_flags(training_args, flags):
    return [flag for flag in flags if getattr(training_args, flag, False)]


def _get_lora_family_method(training_args):
    enabled_variants = _enabled_flags(training_args, LORA_VARIANT_FLAGS)
    if len(enabled_variants) > 1:
        raise ValueError(
            "Only one of `--use_lora_one`, `--use_lora_pro`, or `--use_precond_lora` may be enabled."
        )
    if training_args.use_lora_one:
        return "lora_one"
    if training_args.use_lora_pro:
        return "lora_pro"
    if training_args.use_precond_lora:
        return "precond_lora"
    if training_args.use_lora and not _get_svdlora_method(training_args) and not _get_oplora_method(training_args):
        return "lora"
    return None


def _get_svdlora_method(training_args):
    return "svdlora_fista" if training_args.use_svdlora_fista else "svdlora" if training_args.use_svdlora else None


def _get_oplora_method(training_args):
    enabled_variants = _enabled_flags(training_args, OPLORA_VARIANT_FLAGS)
    if len(enabled_variants) > 1:
        raise ValueError(
            "Only one of `--use_oplora_proj`, `--use_oplora_fista`, or `--use_oplora_scaled` may be enabled."
        )
    if training_args.use_oplora_proj:
        return "oplora_proj"
    if training_args.use_oplora_fista:
        return "oplora_fista"
    if training_args.use_oplora_scaled:
        return "oplora_scaled"
    if training_args.use_oplora:
        return "oplora"
    return None


def resolve_adapter_config(training_args) -> ResolvedAdapterConfig:
    family_methods = [
        method
        for method in (
            _get_lora_family_method(training_args),
            _get_svdlora_method(training_args),
            _get_oplora_method(training_args),
        )
        if method is not None
    ]
    if len(family_methods) > 1:
        raise ValueError(
            "Adapter methods are mutually exclusive. Enabled methods: " + ", ".join(family_methods)
        )

    method = family_methods[0] if family_methods else None
    family = ADAPTER_METHOD_TO_FAMILY.get(method) if method is not None else None
    return ResolvedAdapterConfig(method=method, family=family)


def get_adapter_method(training_args):
    return resolve_adapter_config(training_args).method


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

    if training_args.use_svdlora_fista and not training_args.use_svdlora:
        raise ValueError("`--use_svdlora_fista` requires `--use_svdlora`.")

    enabled_oplora_variants = _enabled_flags(training_args, OPLORA_VARIANT_FLAGS)
    if enabled_oplora_variants and not training_args.use_oplora:
        raise ValueError(
            f"`--{enabled_oplora_variants[0]}` requires `--use_oplora`."
        )

    if training_args.use_lora_one:
        if not training_args.use_lora:
            raise ValueError("`--use_lora_one` requires `--use_lora`.")
        if training_args.lora_one_init_batch_size <= 0:
            raise ValueError("`--lora_one_init_batch_size` must be positive.")
        if training_args.lora_one_init_iters <= 0:
            raise ValueError("`--lora_one_init_iters` must be positive.")
        if training_args.lora_one_gamma <= 0:
            raise ValueError("`--lora_one_gamma` must be positive.")
        conflicting_flags = [
            "use_svdlora",
            "use_svdlora_fista",
            "use_oplora",
            "use_oplora_proj",
            "use_oplora_fista",
            "use_oplora_scaled",
            "use_precond_lora",
        ]
        enabled_conflicts = [f"--{flag}" for flag in conflicting_flags if getattr(training_args, flag)]
        if enabled_conflicts:
            raise ValueError(
                "`--use_lora_one` is mutually exclusive with: " + ", ".join(enabled_conflicts)
            )
        if not training_args.do_train:
            raise ValueError("`--use_lora_one` requires `--do_train`.")

    if training_args.use_lora_pro:
        if not training_args.use_lora:
            raise ValueError("`--use_lora_pro` requires `--use_lora`.")
        conflicting_flags = [
            "use_lora_one",
            "use_svdlora",
            "use_svdlora_fista",
            "use_oplora",
            "use_oplora_proj",
            "use_oplora_fista",
            "use_oplora_scaled",
            "use_precond_lora",
        ]
        enabled_conflicts = [f"--{flag}" for flag in conflicting_flags if getattr(training_args, flag)]
        if enabled_conflicts:
            raise ValueError(
                "`--use_lora_pro` is mutually exclusive with: " + ", ".join(enabled_conflicts)
            )
        if not training_args.do_train:
            raise ValueError("`--use_lora_pro` requires `--do_train`.")
        if training_args.weight_decay != 0.0:
            raise ValueError(
                "`--use_lora_pro` currently requires `--weight_decay 0.0` "
                "on the HF adapter-only path."
            )

    if training_args.use_precond_lora and not training_args.use_lora:
        raise ValueError("`--use_precond_lora` requires `--use_lora`.")

    if adapter_config.enabled:
        if training_args.target_modules is None or not any(
            target_module.strip() for target_module in training_args.target_modules.split(",")
        ):
            raise ValueError("Adapter methods require `--target_modules`.")
        if training_args.lora_rank <= 0:
            raise ValueError("`--lora_rank` must be positive when adapter training is enabled.")
        if training_args.lora_alpha <= 0:
            raise ValueError("`--lora_alpha` must be positive when adapter training is enabled.")

    if adapter_config.family == "oplora":
        if not is_sgd_optimizer(training_args.optim):
            raise ValueError("`--use_oplora` currently requires an SGD optimizer.")
        if training_args.weight_decay != 0.0:
            raise ValueError("`--use_oplora` currently requires `--weight_decay 0.0`.")
        if training_args.oplora_lookahead_iters < 0:
            raise ValueError("`--oplora_lookahead_iters` must be >= 0.")
        if training_args.learning_rate_for_non_lora <= 0:
            raise ValueError("`--learning_rate_for_non_lora` must be positive.")

    if adapter_config.method == "oplora_scaled" and not (0.0 <= training_args.oplora_metric_power <= 1.0):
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
    use_lora: bool = field(
        default=False, metadata={"help": "whether to finetune using LoRA"}
    )
    use_lora_one: bool = field(
        default=False, metadata={"help": "whether to initialize LoRA with LoRA-One before training"}
    )
    use_lora_pro: bool = field(
        default=False, metadata={"help": "whether to finetune using LoRA-Pro. `use_lora` must also be true."}
    )
    use_precond_lora: bool = field(
        default=False, metadata={"help": "whether to finetune using Precond. LoRA.  `use_lora` must also be true."}
    )
    use_svdlora: bool = field(
        default=False, metadata={"help": "whether to finetune using SVDLoRA"}
    )
    use_svdlora_fista: bool = field(
        default=False, metadata={"help": "whether to finetune using SVDLoRA with FISTA. `use_svdlora` must also be true."}
    )
    use_oplora: bool = field(
        default=False, metadata={"help": "whether to finetune using OPLoRA"}
    )
    use_oplora_proj: bool = field(
        default=False, metadata={"help": "whether to finetune using OPLoRA Proj. `use_oplora` must also be true."}
    )
    use_oplora_fista: bool = field(
        default=False, metadata={"help": "whether to finetune using OPLoRA FISTA. `use_oplora` must also be true."}
    )
    use_oplora_scaled: bool = field(
        default=False, metadata={"help": "whether to finetune using Scaled OPLoRA. `use_oplora` must also be true."}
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
