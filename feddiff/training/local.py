"""Local client training.

D-020: SGD, lr 0.01, momentum 0.9, weight_decay 0.0, batch 32, 3 local epochs — LFighter's
exact CIFAR-10 setting.

This code path is **identical for every client**, honest or malicious. An attacker differs
only in the labels its dataset serves (D-007), which is what makes any difference the server
observes attributable to the data rather than to a different training procedure.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from feddiff.config import Config


class TrainingError(Exception):
    """Raised when a local training step is misconfigured."""


@dataclass
class LocalResult:
    n_samples: int
    n_batches: int
    mean_loss: float
    final_epoch_loss: float
    train_accuracy: float


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    t = cfg.train
    if t.optimizer is None or t.lr is None:
        raise TrainingError("train.optimizer and train.lr must be set (DECISIONS.md D-020)")

    if t.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=t.lr,
            momentum=t.momentum or 0.0,
            weight_decay=t.weight_decay or 0.0,
        )
    if t.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=t.lr,
            weight_decay=t.weight_decay or 0.0,
        )
    raise TrainingError(f"unknown optimizer: {t.optimizer!r}")


def train_local(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    device: torch.device,
) -> LocalResult:
    """Run `cfg.train.local_epochs` epochs of SGD on one client's data.

    Mutates `model` in place. The caller is responsible for having loaded the current
    global weights into it first, and for computing the delta afterwards.

    A fresh optimizer is built per call: momentum buffers do NOT persist across rounds in
    FedAvg — the client receives weights, not optimizer state. Carrying momentum over would
    be a silent deviation from the algorithm.
    """
    epochs = cfg.train.local_epochs
    if epochs is None:
        raise TrainingError("train.local_epochs must be set (DECISIONS.md D-020)")

    model.to(device).train()
    optimizer = build_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_batches = 0
    epoch_loss = 0.0
    correct = 0
    seen = 0

    for _ in range(epochs):
        epoch_loss = 0.0
        epoch_batches = 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_batches += 1
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.numel()

        total_loss += epoch_loss
        total_batches += epoch_batches
        if epoch_batches:
            epoch_loss /= epoch_batches

    if total_batches == 0:
        raise TrainingError(
            "client produced zero batches — its dataset is empty or smaller than the "
            "batch size with drop_last enabled"
        )

    return LocalResult(
        n_samples=len(loader.dataset),
        n_batches=total_batches,
        mean_loss=total_loss / total_batches,
        final_epoch_loss=epoch_loss,
        # Training accuracy is measured against the labels the client was GIVEN, not the
        # clean ones. For a P3 attacker a high value means it successfully learned the
        # flip — that is signal, not a bug.
        train_accuracy=correct / seen if seen else 0.0,
    )
