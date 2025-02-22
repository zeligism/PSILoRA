# 
# OPLoRA: Optimally-preconditioned LoRA (or OverPowered LoRA, if you want).
# Use it as:
#   >>> GlobalOPLoRAConfig.lookahead_lr = my_lr
#   >>> peft_config = ...
#   >>> peft_config._register_custom_module({nn.Linear: OptimalLoRALinear})
#
import torch
from dataclasses import dataclass, replace
from typing import Callable
from functools import partial
from oplora.utils import sgd_step

StepFnType = Callable[..., torch.Tensor]


@dataclass
class OPLoRAConfig:
    eps_in: float = 1e-5
    eps_out: float = 1e-5
    lookahead_lr: float = 0.0
    lookahead_iters: int = 0
    step_fn: StepFnType = partial(sgd_step)  # fn(param, grad, lr) -> next_param
    full_proj: bool = False
    corrected_proj: bool = False  # XXX: semi-experimental
    alternating: bool = False


GlobalOPLoRAConfig = OPLoRAConfig()


def configure_oplora(oplora_config):
    global GlobalOPLoRAConfig
    GlobalOPLoRAConfig = replace(oplora_config)


def configure_oplora_step_fn(optim_step, **optim_step_args):
    global GlobalOPLoRAConfig
    GlobalOPLoRAConfig.step_fn = partial(optim_step, **optim_step_args)