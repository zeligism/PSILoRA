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

            if hasattr(self.model, "project_back"):
                self.model.project_back()

            avg_meters.update({"loss": loss.item()})
            for metric_key, metric_fn in self.metric_fns.items():
                metric_val = metric_fn(outputs, labels)
                avg_meters.update({metric_key: metric_val})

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