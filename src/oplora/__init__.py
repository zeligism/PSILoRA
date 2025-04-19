# 
# OPLoRA: Optimally-preconditioned LoRA (or OverPowered LoRA, if you want).
# 
# First configure:
#   >>> from oplora import OPLoRAConfig, configure_oplora
#   >>> oplora_config = OPLoRAConfig(...)
#   >>> configure_oplora(oplora_config)
# 
# Then replace your modules:
#   >>> peft_config = ...
#   >>> from oplora.linear import OPLoRALinear
#   >>> peft_config._register_custom_module({nn.Linear: OPLoRALinear})
#
import torch
from dataclasses import dataclass, replace
from typing import Callable
from functools import partial
from oplora.utils import sgd_step

OPLORA_DTYPE = torch.float32


@dataclass
class OPLoRAConfig:
    eps_in: float = 1e-5
    eps_out: float = 1e-5
    lookahead_lr: float = 0.0
    lookahead_iters: int = 0
    step_fn: Callable[..., torch.Tensor] = partial(sgd_step)  # fn(param, grad, lr) -> next_param
    full_proj: bool = False
    corrected_proj: bool = False  # XXX: semi-experimental
    alternating: bool = False
    state_getter: Callable[..., dict] = lambda p: {}


GlobalOPLoRAConfig = OPLoRAConfig()


def configure_oplora(oplora_config):
    global GlobalOPLoRAConfig
    GlobalOPLoRAConfig = replace(oplora_config)


def configure_oplora_step_fn(optim_step, **optim_step_args):
    global GlobalOPLoRAConfig
    GlobalOPLoRAConfig.step_fn = partial(optim_step, **optim_step_args)
    GlobalOPLoRAConfig.state_getter = optim_step_args["state_getter"]  # XXX: might not be necessary