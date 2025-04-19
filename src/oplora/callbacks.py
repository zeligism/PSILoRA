import torch.nn as nn
from transformers import TrainerCallback
from .svd import SVDLoRALinear


class SVDCallback(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            for module in model.modules():
                if isinstance(module, SVDLoRALinear):
                    module.project_back()


class OPLoRACallback(TrainerCallback):
    def on_step_begin(self, args, state, control, **kwargs):
        # Save params
        ...

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            for module in model.modules():
                if isinstance(module, nn.Linear):
                    ...  # TODO: oplora_linear_fn
