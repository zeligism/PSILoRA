import torch.nn as nn
from peft.tuners.lora import Linear
from oplora.linear_fn import oplora_linear
from oplora import GlobalOPLoRAConfig


class OPLoRALinear(Linear, nn.Module):
    """
    Mostly a reimplementation of peft.tuners.lora.LoRALinear.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # This is an important trick.
        # We use the global config by default instead of passing it to each instantation.
        # It can be overridden from the instantiation, but that requires tweaking the model's code a lot.
        global GlobalOPLoRAConfig
        self.oplora_config = kwargs.get('oplora_config', GlobalOPLoRAConfig)

    def forward(self, x, *args, **kwargs):
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif adapter_names is not None:
            result = self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            torch_result_dtype = result.dtype
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A.keys():
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(lora_A.weight.dtype)

                if not self.use_dora[active_adapter]:
                    # --- Here, we use our OPLoRA function --- #
                    # result = result + lora_B(lora_A(dropout(x))) * scaling
                    result = result + oplora_linear(
                        x,
                        lora_A.weight,
                        lora_B.weight,
                        bias=None,
                        oplora_config=self.oplora_config
                    )
                    # ------------------------------------ #
                else:
                    if isinstance(dropout, nn.Identity) or not self.training:
                        base_result = result
                    else:
                        x = dropout(x)
                        base_result = None

                    result = result + self.lora_magnitude_vector[active_adapter](
                        x,
                        lora_A=lora_A,
                        lora_B=lora_B,
                        scaling=scaling,
                        base_layer=self.get_base_layer(),
                        base_result=base_result,
                    )

            result = result.to(torch_result_dtype)

        return result
