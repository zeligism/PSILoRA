from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from .utils import AverageMeters
from typing import Callable

LossFn   = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
MetricFn = Callable[[torch.Tensor, torch.Tensor], float]

class BasicTrainer:
    def __init__(self,
                 model: torch.nn.Module,
                 train_loader: DataLoader,
                 train_criterion: LossFn,
                 test_loader: DataLoader,
                 test_criterion: LossFn,
                 optimizer: torch.optim.Optimizer,
                 device: torch.device = torch.device("cpu"),
                 metric_fns: dict[str, MetricFn] = {}
                 ) -> None:
        self.model: torch.nn.Module = model
        self.train_loader = train_loader
        self.train_criterion = train_criterion
        self.test_loader = test_loader
        self.test_criterion = test_criterion
        self.optimizer = optimizer
        self.device = device
        self.metric_fns = metric_fns

    def train(self) -> dict[str, float]:
        self.model.train()
        avg_meters = AverageMeters()
        for inputs, labels in tqdm(self.train_loader, desc="Training", leave=False):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.train_criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            for m in self.model.modules():
                if hasattr(m, "project_back"):
                    m.project_back()

            avg_meters.update({"loss": loss.item()})
            for metric_key, metric_fn in self.metric_fns.items():
                metric_val = metric_fn(outputs, labels)
                avg_meters.update({metric_key: metric_val})

            # XXX
            if "Debug" in self.model.__class__.__name__ \
                    and "momentum_buffer" in self.optimizer.state[self.model.lora_A]:
                with torch.no_grad():
                    mom_A = self.optimizer.state[self.model.lora_A]["momentum_buffer"]
                    mom_B = self.optimizer.state[self.model.lora_B]["momentum_buffer"]
                    mom_W = self.optimizer.state[self.model.svdlora.lora_W]["momentum_buffer"]
                    from .oplora.utils import safe_inv
                    P = safe_inv(self.model.lora_B.T @ self.model.lora_B) @ self.model.lora_B.T
                    diff_A = torch.norm(mom_A - P @ mom_W).div(self.model.lora_B.norm()).item()  # TODO: precond
                    P = self.model.lora_A.T @ safe_inv(self.model.lora_A @ self.model.lora_A.T)
                    diff_B = torch.norm(mom_B - mom_W @ P).div(self.model.lora_A.norm()).item()
                    avg_meters.update({"diff_A": diff_A, "diff_B": diff_B})

        return avg_meters.asdict(prefix="train_")

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        self.model.eval()
        avg_meters = AverageMeters()
        for inputs, labels in tqdm(self.test_loader, desc="Testing", leave=False):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            outputs = self.model(inputs)
            loss = self.test_criterion(outputs, labels)

            avg_meters.update({"loss": loss.item()})
            for metric_key, metric_fn in self.metric_fns.items():
                metric_val = metric_fn(outputs, labels)
                avg_meters.update({metric_key: metric_val})

        return avg_meters.asdict(prefix="test_")