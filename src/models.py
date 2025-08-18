import math
import torch
import torch.nn as nn
from functools import partial
from src.oplora import configure_oplora, OPLoRAConfig, GlobalOPLoRAConfig
from src.oplora.linear_fn import oplora_linear


class LeNet5(nn.Module):
    def __init__(self, num_classes=10, num_channels=1, LinearModule=nn.Linear):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(num_channels, 6 * num_channels, kernel_size=5),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(6 * num_channels, 16 * num_channels, kernel_size=5),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(1),
        )
        self.classifier = nn.Sequential(
            LinearModule(16 * 5 * 5 * num_channels, 120 * num_channels),
            nn.Tanh(),
            LinearModule(120 * num_channels, 84 * num_channels),
            nn.Tanh(),
            LinearModule(84 * num_channels, num_classes)
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.classifier(x)
        return x


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim, hidden_mult=4, p=0.1, LinearModule=nn.Linear):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p)
        self.fc1  = LinearModule(dim, dim * hidden_mult)
        self.fc2  = LinearModule(dim * hidden_mult, dim)

    def forward(self, x):
        h = self.norm(x)
        h = self.activation(self.fc1(h))
        h = self.dropout(self.fc2(h))
        return x + h


class PatchMLP(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_dim=4,
        num_channels=3,
        hidden_dim=256,
        depth=4,
        num_classes=10,
        mlp_ratio=2,
        dropout_p=0.1,
        LinearModule=nn.Linear,
    ):
        super().__init__()
        assert img_size % patch_dim == 0
        self.grid_size = img_size // patch_dim
        num_tokens = self.grid_size * self.grid_size

        self.patchify = nn.Conv2d(
            num_channels, hidden_dim, kernel_size=patch_dim, stride=patch_dim, bias=True
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            ResidualMLPBlock(
                hidden_dim, hidden_mult=mlp_ratio, p=dropout_p, LinearModule=LinearModule
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(hidden_dim)
        self.head = LinearModule(hidden_dim, num_classes)

    def forward(self, x):
        # x: (N, C, H, W)
        x = self.patchify(x)  # (N, hidden_dim, kh, kw)
        x = x.flatten(2).transpose(1, 2)  # (N, T, hidden_dim)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = x.mean(dim=1)  # average tokens -> (N, hidden_dim)
        return self.head(x)  # (N, num_classes)


class LoRALinear(nn.Linear):
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        rank: int = 0,
        zero_base_weight: bool = False,
        inital_lora_weight: torch.Tensor = None,
        **kwargs
        ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        self.weight.requires_grad = False
        if zero_base_weight:
            nn.init.zeros_(self.weight)

        self.rank = rank
        self.lora_A = nn.Parameter(torch.empty((rank, in_features)))
        self.lora_B = nn.Parameter(torch.empty((out_features, rank)))

        with torch.no_grad():
            if inital_lora_weight is not None:
                U, S, Vt = torch.linalg.svd(inital_lora_weight)
                self.lora_A.copy_(torch.diag(S[:rank] ** 0.5) @ Vt[:rank, :])
                self.lora_B.copy_(U[:, :rank] @ torch.diag(S[:rank] ** 0.5))
            else:
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                nn.init.zeros_(self.lora_B)

        self.lora_bias = None
        if self.bias is not None:
            self.bias.requires_grad = False
            if zero_base_weight:
                nn.init.zeros_(self.bias)
            self.lora_bias = nn.Parameter(torch.zeros((out_features)))

    def forward(self, x: torch.Tensor):
        result = nn.functional.linear(x, self.weight, bias=self.bias)
        result += x @ self.lora_A.T @ self.lora_B.T
        if self.bias is not None:
            result += self.lora_bias.view(1, -1)
        return result

    @property
    def merged_weight(self):
        return self.weight + self.lora_B @ self.lora_A


class SVDLoRALinear(nn.Linear):
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        rank: int = 0,
        zero_base_weight: bool = False,
        inital_lora_weight: torch.Tensor = None,
        **kwargs
        ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        self.weight.requires_grad = False
        if zero_base_weight:
            nn.init.zeros_(self.weight)

        self.rank = rank
        self.lora_W = nn.Parameter(torch.empty((out_features, in_features)))

        with torch.no_grad():
            if inital_lora_weight is not None:
                self.project(inital_lora_weight)
            else:
                nn.init.zeros_(self.lora_W)

        if self.bias is not None:
            self.bias.requires_grad = False
            if zero_base_weight:
                nn.init.zeros_(self.bias)
            self.lora_bias = nn.Parameter(torch.zeros((out_features)))

    def forward(self, x: torch.Tensor):
        result = nn.functional.linear(x, self.weight + self.lora_W, bias=self.bias)
        if self.bias is not None:
            result += self.lora_bias.view(1, -1)
        return result

    @torch.no_grad()
    def project(self, W):
        r = self.rank
        U, S, Vt = torch.linalg.svd(W)
        self.lora_W.copy_(U[:, :r] @ torch.diag(S[:r]) @ Vt[:r, :])

    @torch.no_grad()
    def project_back(self):
        self.project(self.lora_W)

    @property
    def merged_weight(self):
        return self.weight + self.lora_W



def get_model(model_name, model_config, dataset_name, LinearModule=nn.Linear):
    num_channels = 1 if "mnist" in dataset_name else 3
    num_classes = 100 if "cifar100" in dataset_name else 10
    if model_name == "lenet5":
        model = LeNet5(num_channels=num_channels, num_classes=num_classes, LinearModule=LinearModule)
    elif model_name == "patchmlp":
        model = PatchMLP(
            num_channels=num_channels, num_classes=num_classes, LinearModule=LinearModule
        )
    elif model_name == "linear":
        # W_0 is basically a kaiming_unform initialized weight
        W_0 = nn.Linear(model_config.in_features, model_config.out_features, bias=False).weight.data.detach().clone()
        model = LinearModule(model_config.in_features, model_config.out_features, bias=False, inital_lora_weight=W_0, zero_base_weight=True)
    return model


def get_linear_module(cfg):
    if cfg.method == "full":
        LinearModule = nn.Linear
    elif cfg.method == "lora":
        LinearModule = partial(LoRALinear, rank=cfg.rank)
    elif cfg.method == "svdlora":
        LinearModule = partial(SVDLoRALinear, rank=cfg.rank)
    elif cfg.method == "oplora":
        # We import OPLoRA lazily
        from .models_oplora import OPLoRALinear

        class DebugOPLoRALinear(OPLoRALinear):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.svdlora = SVDLoRALinear(*args, **kwargs)
                with torch.no_grad():
                    nn.init.zeros_(self.svdlora.lora_W)

            def forward(self, x: torch.Tensor):
                result = nn.functional.linear(x, self.weight + self.svdlora.lora_W, bias=self.bias)
                result += oplora_linear(x, self.lora_A, self.lora_B, bias=self.lora_bias, oplora_config=self.oplora_config)
                return result

            @torch.no_grad()
            def project_back(self):
                # self.svdlora.project_back()
                self.svdlora.lora_W.zero_()
                if self.svdlora.lora_bias is not None:
                    self.svdlora.lora_bias.zero_()

        # XXX
        LinearModule = partial(OPLoRALinear, rank=cfg.rank)
        # LinearModule = partial(DebugOPLoRALinear, rank=cfg.rank)
    else:
        raise NotImplementedError(cfg.method)

    return LinearModule