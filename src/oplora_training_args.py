from dataclasses import dataclass, field
from typing import Iterable, Optional
import warnings

from transformers import Seq2SeqTrainingArguments, TrainingArguments


ADAPTER_METHOD_CHOICES = ("full", "lora", "svdlora")
CANONICAL_ADAPTER_OPTIMIZER_CHOICES = (
    "default",
    "lora_one",
    "lora_pro",
    "precond_lora",
    "psilora",
    "psilora_proj",
    "psilora_fista",
    "scaled_psilora",
    "svdlora_fista",
)
LEGACY_ADAPTER_OPTIMIZER_ALIASES = {
    "oplora": "psilora",
    "oplora_proj": "psilora_proj",
    "oplora_fista": "psilora_fista",
    "oplora_scaled": "scaled_psilora",
}
ADAPTER_OPTIMIZER_CHOICES = (
    *CANONICAL_ADAPTER_OPTIMIZER_CHOICES,
    *tuple(LEGACY_ADAPTER_OPTIMIZER_ALIASES.keys()),
)
PSILORA_OPTIMIZER_CHOICES = ("psilora", "psilora_proj", "psilora_fista", "scaled_psilora")
OPLORA_OPTIMIZER_CHOICES = tuple(LEGACY_ADAPTER_OPTIMIZER_ALIASES.keys())
PSILORA_HPARAM_ALIASES = {
    "oplora_lmbd": "psilora_lmbd",
    "oplora_lookahead_iters": "psilora_lookahead_iters",
    "oplora_damping": "psilora_damping",
    "oplora_beta1": "psilora_beta1",
    "oplora_beta2": "psilora_beta2",
    "oplora_kfac_metric": "psilora_kfac_metric",
    "oplora_metric_power": "psilora_metric_power",
}
PSILORA_HPARAM_DEFAULTS = {
    "psilora_lmbd": 1e-2,
    "psilora_lookahead_iters": 1,
    "psilora_damping": 0.1,
    "psilora_beta1": 0.9,
    "psilora_beta2": 0.999,
    "psilora_kfac_metric": False,
    "psilora_metric_power": 0.5,
}
LEGACY_ADAPTER_FLAG_REPLACEMENTS = {
    "use_lora": "--adapter_method lora --adapter_optimizer default",
    "use_lora_one": "--adapter_method lora --adapter_optimizer lora_one",
    "use_lora_pro": "--adapter_method lora --adapter_optimizer lora_pro",
    "use_precond_lora": "--adapter_method lora --adapter_optimizer precond_lora",
    "use_svdlora": "--adapter_method svdlora --adapter_optimizer default",
    "use_svdlora_fista": "--adapter_method svdlora --adapter_optimizer svdlora_fista",
    "use_oplora": "--adapter_method lora --adapter_optimizer psilora",
    "use_oplora_proj": "--adapter_method lora --adapter_optimizer psilora_proj",
    "use_oplora_fista": "--adapter_method lora --adapter_optimizer psilora_fista",
    "use_oplora_scaled": "--adapter_method lora --adapter_optimizer scaled_psilora",
}
_WARNED_LEGACY_ADAPTER_OPTIMIZERS: set[str] = set()
_WARNED_LEGACY_PSILORA_FIELDS: set[str] = set()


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
        if self.method == "lora" and self.optimizer in PSILORA_OPTIMIZER_CHOICES:
            return "psilora"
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
        if self.optimizer in PSILORA_OPTIMIZER_CHOICES:
            return "psilora"
        return "default"

    @property
    def psilora_variant(self) -> str | None:
        if self.optimizer in PSILORA_OPTIMIZER_CHOICES:
            return self.optimizer
        return None

    @property
    def oplora_variant(self) -> str | None:
        return self.psilora_variant


@dataclass(frozen=True)
class ResolvedPSILoRAHyperparams:
    lmbd: float
    lookahead_iters: int
    damping: float
    beta1: float
    beta2: float
    kfac_metric: bool
    metric_power: float


def _normalize_choice(raw_value, *, field_name: str, choices: tuple[str, ...]) -> str:
    value = raw_value.value if hasattr(raw_value, "value") else raw_value
    normalized = str(value).strip().lower()
    if normalized not in choices:
        raise ValueError(
            f"`--{field_name}` must be one of {', '.join(choices)}. Received: {raw_value!r}"
        )
    return normalized


def _warn_once(seen: set[str], key: str, message: str) -> None:
    if key in seen:
        return
    seen.add(key)
    warnings.warn(message, UserWarning, stacklevel=3)


def normalize_adapter_optimizer_name(raw_optimizer: str, *, warn_legacy: bool = True) -> str:
    normalized = _normalize_choice(
        raw_optimizer,
        field_name="adapter_optimizer",
        choices=ADAPTER_OPTIMIZER_CHOICES,
    )
    canonical = LEGACY_ADAPTER_OPTIMIZER_ALIASES.get(normalized, normalized)
    if warn_legacy and canonical != normalized:
        _warn_once(
            _WARNED_LEGACY_ADAPTER_OPTIMIZERS,
            normalized,
            f"`--adapter_optimizer {normalized}` is deprecated; use `{canonical}`.",
        )
    return canonical


def _resolve_legacy_psilora_scalar(
    training_args,
    *,
    canonical_name: str,
    legacy_name: str,
):
    default = PSILORA_HPARAM_DEFAULTS[canonical_name]
    canonical_value = getattr(training_args, canonical_name, default)
    legacy_value = getattr(training_args, legacy_name, None)
    if legacy_value is None:
        return canonical_value
    if canonical_value != default and canonical_value != legacy_value:
        raise ValueError(
            f"Conflicting values for `--{canonical_name}` ({canonical_value}) and "
            f"`--{legacy_name}` ({legacy_value}). Use only one flag."
        )
    _warn_once(
        _WARNED_LEGACY_PSILORA_FIELDS,
        legacy_name,
        f"`--{legacy_name}` is deprecated; use `--{canonical_name}`.",
    )
    return legacy_value


def _resolve_legacy_psilora_kfac_metric(training_args) -> bool:
    canonical_name = "psilora_kfac_metric"
    legacy_name = "oplora_kfac_metric"
    default = PSILORA_HPARAM_DEFAULTS[canonical_name]
    canonical_value = bool(getattr(training_args, canonical_name, default))
    legacy_value = bool(getattr(training_args, legacy_name, False))
    if not legacy_value:
        return canonical_value
    if canonical_value is False:
        _warn_once(
            _WARNED_LEGACY_PSILORA_FIELDS,
            legacy_name,
            f"`--{legacy_name}` is deprecated; use `--{canonical_name}`.",
        )
        return True
    _warn_once(
        _WARNED_LEGACY_PSILORA_FIELDS,
        legacy_name,
        f"`--{legacy_name}` is deprecated; use `--{canonical_name}`.",
    )
    return canonical_value


def resolve_psilora_hyperparams(training_args) -> ResolvedPSILoRAHyperparams:
    return ResolvedPSILoRAHyperparams(
        lmbd=float(
            _resolve_legacy_psilora_scalar(
                training_args,
                canonical_name="psilora_lmbd",
                legacy_name="oplora_lmbd",
            )
        ),
        lookahead_iters=int(
            _resolve_legacy_psilora_scalar(
                training_args,
                canonical_name="psilora_lookahead_iters",
                legacy_name="oplora_lookahead_iters",
            )
        ),
        damping=float(
            _resolve_legacy_psilora_scalar(
                training_args,
                canonical_name="psilora_damping",
                legacy_name="oplora_damping",
            )
        ),
        beta1=float(
            _resolve_legacy_psilora_scalar(
                training_args,
                canonical_name="psilora_beta1",
                legacy_name="oplora_beta1",
            )
        ),
        beta2=float(
            _resolve_legacy_psilora_scalar(
                training_args,
                canonical_name="psilora_beta2",
                legacy_name="oplora_beta2",
            )
        ),
        kfac_metric=_resolve_legacy_psilora_kfac_metric(training_args),
        metric_power=float(
            _resolve_legacy_psilora_scalar(
                training_args,
                canonical_name="psilora_metric_power",
                legacy_name="oplora_metric_power",
            )
        ),
    )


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
        "psilora",
        "psilora_proj",
        "psilora_fista",
        "scaled_psilora",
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
        "psilora",
        "psilora_proj",
        "psilora_fista",
        "scaled_psilora",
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
    optimizer = normalize_adapter_optimizer_name(
        getattr(training_args, "adapter_optimizer", "default")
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
    psilora_hparams = resolve_psilora_hyperparams(training_args)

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

    if adapter_config.optimizer in PSILORA_OPTIMIZER_CHOICES:
        if not is_sgd_optimizer(training_args.optim):
            raise ValueError("PSI-LoRA adapter optimizers currently require an SGD optimizer.")
        if training_args.weight_decay != 0.0:
            raise ValueError("PSI-LoRA adapter optimizers currently require `--weight_decay 0.0`.")
        if psilora_hparams.lookahead_iters < 0:
            raise ValueError("`--psilora_lookahead_iters` must be >= 0.")
        if training_args.learning_rate_for_non_lora <= 0:
            raise ValueError("`--learning_rate_for_non_lora` must be positive.")

    if adapter_config.optimizer == "scaled_psilora" and not (0.0 <= psilora_hparams.metric_power <= 1.0):
        raise ValueError("`--psilora_metric_power` must be between 0 and 1 for scaled PSI-LoRA.")

    if training_args.profile_warmup_steps < 0:
        raise ValueError("`--profile_warmup_steps` must be >= 0.")
    if training_args.profile_trace_steps < 0:
        raise ValueError("`--profile_trace_steps` must be >= 0.")


@dataclass
class PSILoRATrainingArguments(TrainingArguments):
    overwrite_output_dir: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to overwrite the content of the output directory. "
                "Compatibility flag kept for scripts that still pass `--overwrite_output_dir`."
            )
        },
    )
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
                "`psilora`, `psilora_proj`, `psilora_fista`, `scaled_psilora`, or `svdlora_fista`. "
                "Legacy aliases (`oplora*`) are accepted with a deprecation warning."
            ),
            "choices": ADAPTER_OPTIMIZER_CHOICES,
        },
    )
    psilora_lmbd: float = field(
        default=1e-2, metadata={"help": "PSI-LoRA lmbd"}
    )
    psilora_lookahead_iters: int = field(
        default=1, metadata={"help": "PSI-LoRA lookahead_iters (>= 0)"}
    )
    psilora_damping: float = field(
        default=0.1, metadata={"help": "PSI-LoRA damping factor for scaled PSI-LoRA"}
    )
    psilora_beta1: float = field(
        default=0.9, metadata={"help": "PSI-LoRA beta1 for scaled PSI-LoRA"}
    )
    psilora_beta2: float = field(
        default=0.999, metadata={"help": "PSI-LoRA beta2 for scaled PSI-LoRA"}
    )
    psilora_kfac_metric: bool = field(
        default=False, metadata={"help": "Whether to use KFAC metric for scaled PSI-LoRA"}
    )
    psilora_metric_power: float = field(
        default=0.5, metadata={"help": "Fractional power for scaled PSI-LoRA metric (0 to 1)"}
    )
    oplora_lmbd: Optional[float] = field(
        default=None, metadata={"help": "Deprecated alias for `--psilora_lmbd`."}
    )
    oplora_lookahead_iters: Optional[int] = field(
        default=None, metadata={"help": "Deprecated alias for `--psilora_lookahead_iters`."}
    )
    oplora_damping: Optional[float] = field(
        default=None, metadata={"help": "Deprecated alias for `--psilora_damping`."}
    )
    oplora_beta1: Optional[float] = field(
        default=None, metadata={"help": "Deprecated alias for `--psilora_beta1`."}
    )
    oplora_beta2: Optional[float] = field(
        default=None, metadata={"help": "Deprecated alias for `--psilora_beta2`."}
    )
    oplora_kfac_metric: bool = field(
        default=False, metadata={"help": "Deprecated alias for `--psilora_kfac_metric`."}
    )
    oplora_metric_power: Optional[float] = field(
        default=None, metadata={"help": "Deprecated alias for `--psilora_metric_power`."}
    )
    learning_rate_for_non_lora: float = field(
        default=5e-5, metadata={"help": "Learning rate for non-LoRA parameters (used with scaled PSI-LoRA)"}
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
class PSILoRASeq2SeqTrainingArguments(Seq2SeqTrainingArguments, PSILoRATrainingArguments):
    pass


OPLoRATrainingArguments = PSILoRATrainingArguments
OPLoRASeq2SeqTrainingArguments = PSILoRASeq2SeqTrainingArguments
