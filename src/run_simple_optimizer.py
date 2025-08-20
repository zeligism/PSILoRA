import logging
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from omegaconf import OmegaConf, DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig
from typing import Optional, Any

from src.basic_trainer import BasicTrainer
from src.models import get_model, get_linear_module
from src.utils import Metrics, accuracy

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

logger = logging.getLogger(__name__)


class LinearSyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, in_features, out_features, rank, input_type):
        self.in_features = in_features
        self.out_features = out_features
        self.input_type = input_type

        self.W = torch.randn(self.in_features, self.out_features)

        if self.input_type == "eye":
            self.X = torch.eye(self.in_features)
        elif self.input_type == "random":
            X = torch.randn(self.in_features, self.in_features)
            X, _ = torch.linalg.qr(X @ X.T)
            self.X = X
        else:
            raise NotImplementedError(f"Unknown input type: {self.input_type}")

        self.Y = self.X @ self.W

        if self.input_type == "eye":
            U, S, Vt = torch.linalg.svd(self.W)
            self.W_opt = U[:, :rank] @ torch.diag(S[:rank]) @ Vt[:rank, :]
            self.fopt = (self.W - self.W_opt).pow(2).sum().item()
            # print(f"Rank-r approximation error (lowest possible) = {self.fopt}")
        elif self.input_type == "random":
            # XXX: not yet sure about this (look up reduced-rank regression)
            _, _, Vt = torch.linalg.svd(self.Y)
            self.W_opt = self.Y @ Vt[:rank, :].T @ Vt[:rank, :]
            self.fopt = (self.W - self.W_opt).pow(2).sum().item()

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def get_data_loaders(
        dataset_name,
        dataset_config,
        data_dir,
        batch_size=64,
        test_batch_size=512,
        num_workers=0
        ) -> tuple[DataLoader, DataLoader]:
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=False, download=True, transform=transform
        )
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=test_batch_size, shuffle=False, num_workers=num_workers
        )

    elif dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True,download=True, transform=transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform
        )
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=test_batch_size, shuffle=False, num_workers=num_workers
        )

    elif dataset_name == "linear":
        test_batch_size = max(dataset_config.in_features, dataset_config.out_features)
        dataset = LinearSyntheticDataset(
            dataset_config.in_features, dataset_config.out_features,
            dataset_config.rank, dataset_config.input_type
        )
        train_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        test_loader = DataLoader(
            dataset, batch_size=test_batch_size, shuffle=False, num_workers=0
        )

    else:
        raise NotImplementedError(dataset_name)

    return train_loader, test_loader


def init_device():
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


def init_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_optimizer(model: torch.nn.Module, args: DictConfig) -> optim.Optimizer:
    if args.optimizer == "sgd":
        return optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    elif args.optimizer == "adam":
        return optim.Adam(model.parameters(), lr=args.lr)
    elif args.optimizer == "adamw":
        return optim.AdamW(model.parameters(), lr=args.lr)
    else:
        return NotImplementedError(args.optimizer)


def get_lr_scheduler(
        optimizer: optim.Optimizer,
        args: DictConfig
        ) -> Optional[optim.lr_scheduler.LRScheduler]:
    if args.lr_scheduler is None:
        return None
    else:
        return NotImplementedError(args.lr_scheduler)


def train(cfg: DictConfig, device: torch.device, save_path: Path) -> Any:
    # ----- Init ----- #
    # Paths
    config_path = save_path / "config.yaml"
    metrics_path = save_path / "metrics.json" 
    model_path = save_path / "model.pth"

    # Save config
    OmegaConf.save(cfg, config_path)

    if cfg.method.startswith("oplora"):
        if cfg.method.startswith("oplora_"):
            cfg.oplora_config.lookahead_iters = int(cfg.method.split("_")[1])
        logger.info(f"Using OPLoRA with lookahead_iters={cfg.oplora_config.lookahead_iters}")
        # Use vanilla LoRA but with OPLoRA optimizer
        cfg.method = "lora"
        cfg.optimizer = "oplora"  # <---
    else:
        logger.info(f"Using {cfg.method} method with {cfg.optimizer} optimizer")

    # Model & Data
    train_loader, test_loader = get_data_loaders(
        cfg.dataset, cfg.dataset_config, Path(cfg.data_dir), batch_size=cfg.batch_size,
        test_batch_size=cfg.test_batch_size, num_workers=cfg.num_workers
    )
    LinearModule = get_linear_module(cfg)
    # Ensure they all runs start from the same point XXX: is this necessary?
    if cfg.dataset == "linear":
        init_seed(cfg.seed)
    model = get_model(cfg, LinearModule).to(device)

    # Loss
    if cfg.dataset == "linear":
        class MSELossMinusMin(nn.MSELoss):
            def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                return super().forward(input, target) - train_loader.dataset.fopt

        criterion = MSELossMinusMin(reduction="sum")
        metric_fns = {}
    else:
        criterion = nn.CrossEntropyLoss()
        metric_fns = {"accuracy": accuracy}

    # Optimizer
    if cfg.optimizer == "oplora":  # <---
        from src.oplora.optimizer import OPLoraOptimizer, OPLoraOptimizerProj, ScaledOPLoraOptimizer
        if cfg.oplora_config.get("scaled", False):
            betas = (cfg.oplora_config.beta1, cfg.oplora_config.beta2)
            logger.info(f"Using Scaled OPLoRA optimizer (betas = {betas})")
            optimizer = ScaledOPLoraOptimizer(
                model,
                lr=cfg.lr,
                lookahead_iters=cfg.oplora_config.lookahead_iters,
                lmbd=cfg.oplora_config.lmbd,
                momentum=cfg.momentum,
                betas=betas,
                loss_reduction="sum" if cfg.dataset == "linear" else "mean",
                damping=cfg.oplora_config.damping,
                metric_type=cfg.oplora_config.metric_type,
            )
        else:
            logger.info("Using OPLoRA optimizer")
            optimizer = OPLoraOptimizer(
                model,
                lr=cfg.lr,
                lookahead_iters=cfg.oplora_config.lookahead_iters,
                lmbd=cfg.oplora_config.lmbd,
                momentum=cfg.momentum,
            )
    else:
        optimizer = get_optimizer(model, cfg)
    scheduler = get_lr_scheduler(optimizer, cfg)

    trainer = BasicTrainer(model, train_loader, criterion, test_loader, criterion,
                            optimizer, device, metric_fns=metric_fns)

    # ----- Train ----- #
    # Load metrics and model
    metrics = Metrics()
    epochs_done = 0
    if cfg.continue_training:
        # Load recorded metrics and check last epoch
        if metrics_path.exists():
            metrics.load(metrics_path)
            epochs_done = metrics.get_last_index()
        if cfg.num_epochs <= epochs_done:
            logger.info("Run already done.")  # this helps skip run during sweeps
            return metrics.get(-1, cfg.target_metric)
        # Load model
        logger.info(f"Loading model from: {model_path}")
        if model_path.exists():
            model.load_state_dict(torch.load(model_path, weights_only=True))
            logger.info(f"Continue training from epoch {epochs_done + 1}")
        else:
            logger.info("Model not found!")
            logger.info(f"Training from scratch for {cfg.num_epochs} epochs")
            metrics = Metrics()
            epochs_done = 0

    # Training loop
    for epoch in range(epochs_done + 1, cfg.num_epochs + 1):
        train_metrics = trainer.train()
        test_metrics = trainer.evaluate()
        if scheduler is not None:
            scheduler.step()
        metrics.update(epoch, {**train_metrics, **test_metrics})
        metrics.save(metrics_path)
        logger.info(f"Train | Epoch {epoch}/{cfg.num_epochs} | " +\
                    '\t'.join([f"{key}: {val:.4f}" for key, val in train_metrics.items()]))
        logger.info(f"Test  | Epoch {epoch}/{cfg.num_epochs} | " +\
                    '\t'.join([f"{key}: {val:.4f}" for key, val in test_metrics.items()]))
        if cfg.save_model:
            torch.save(model.state_dict(), save_path / "model.pth")

    try:
        return metrics.get(-1, cfg.target_metric)
    except:
        return float('nan')


@hydra.main(version_base=None, config_path="conf", config_name="base")
def main(cfg):
    hydra_cfg = HydraConfig.get()
    save_path = Path(hydra_cfg.runtime.output_dir)
    device = init_device()
    init_seed(cfg.seed)
    logger.info(f"Using device: {device}")
    logger.info(f"seed: {cfg.seed}")

    final_target_metric = train(cfg, device, save_path)

    return final_target_metric


if __name__ == '__main__':
    main()
