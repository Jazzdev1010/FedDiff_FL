"""Model construction from config."""

from __future__ import annotations

import torch.nn as nn

from feddiff.config import Config
from feddiff.models.resnet import (
    count_parameters,
    output_layer_name,
    resnet18,
    resnet34,
)
from feddiff.models.simple_cnn import SimpleCNN

__all__ = [
    "SimpleCNN",
    "build_model",
    "count_parameters",
    "output_layer_name",
    "resnet18",
    "resnet34",
]

# in_channels and image size per dataset
_DATASET_SHAPE = {
    "mnist": (1, 28),
    "cifar10": (3, 32),
    "cifar100": (3, 32),
}


def build_model(cfg: Config) -> nn.Module:
    """Construct the model named by the config.

    Every architecture exposes its classifier as `.fc`, so update extraction can find the
    output-layer block without knowing which model it is holding.
    """
    arch = cfg.model.arch
    num_classes = cfg.model.num_classes
    if arch is None or num_classes is None:
        raise ValueError("model.arch and model.num_classes must be set (see DECISIONS.md O-001)")

    if arch == "resnet18":
        return resnet18(num_classes, cfg.model.norm_layer, cfg.model.norm_groups)
    if arch == "resnet34":
        return resnet34(num_classes, cfg.model.norm_layer, cfg.model.norm_groups)
    if arch == "simple_cnn":
        in_channels, image_size = _DATASET_SHAPE.get(cfg.data.dataset or "mnist", (1, 28))
        return SimpleCNN(num_classes, in_channels=in_channels, image_size=image_size)

    raise ValueError(f"unknown architecture: {arch!r}")
