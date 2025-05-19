import torch
import torch.nn as nn
from src.models import LoRALinear
from src.oplora import GlobalOPLoRAConfig
from src.oplora.linear_fn import oplora_linear


class OPLoRALinear(LoRALinear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        global GlobalOPLoRAConfig
        self.oplora_config = kwargs.get('oplora_config', GlobalOPLoRAConfig)

    def forward(self, x: torch.Tensor):
        result = nn.functional.linear(x, self.weight, bias=self.bias)
        result += oplora_linear(x, self.lora_A, self.lora_B, bias=self.lora_bias, oplora_config=self.oplora_config)
        return result