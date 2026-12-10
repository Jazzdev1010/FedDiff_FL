"""ResNet-18 for CIFAR, with a configurable normalisation layer.

DECISIONS.md D-019 (ResNet-18) and D-021 (GroupNorm, not BatchNorm).

Two departures from `torchvision.models.resnet18`, both standard for CIFAR and both
deliberate:

1. **CIFAR stem.** The ImageNet stem is a 7x7 stride-2 conv followed by a 3x3 stride-2
   maxpool, which takes a 32x32 image down to 8x8 before the first residual block and
   throws away most of the spatial information. The CIFAR variant uses a 3x3 stride-1 conv
   and drops the maxpool. This is what every CIFAR ResNet baseline does, including the ones
   this project compares against.

2. **GroupNorm.** BatchNorm's running mean/variance are estimated on each client's skewed
   local distribution and then averaged across clients, which corrupts them under non-IID
   partitioning. At alpha=0.5 that is a live risk. GroupNorm carries no cross-batch state.
   Ref: Hsieh et al., "The Non-IID Data Quagmire of Decentralized Machine Learning", ICML 2020.

   This is a deliberate deviation from LFighter and FedCorr, which do not state a
   substitution and so presumably use BatchNorm. `norm_layer: batchnorm` reproduces their
   presumed setting for the Phase 7 ablation.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
from torchvision.models import resnet18 as tv_resnet18
from torchvision.models import resnet34 as tv_resnet34


def group_norm_factory(num_groups: int):
    """Build a GroupNorm constructor with the torchvision norm_layer signature.

    torchvision calls `norm_layer(num_channels)`. GroupNorm needs (num_groups, num_channels),
    and num_channels must be divisible by num_groups — ResNet widths are 64/128/256/512, all
    divisible by 32, but `min` keeps this safe for any width.
    """

    def build(num_channels: int) -> nn.GroupNorm:
        groups = min(num_groups, num_channels)
        while num_channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, num_channels)

    return build


def _norm_layer(name: str, num_groups: int):
    if name == "groupnorm":
        return group_norm_factory(num_groups)
    if name == "batchnorm":
        return nn.BatchNorm2d
    raise ValueError(f"unknown norm_layer: {name!r}")


def _apply_cifar_stem(model: nn.Module, norm_layer) -> nn.Module:
    """Replace the ImageNet stem with the CIFAR one."""
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.bn1 = norm_layer(64)
    model.maxpool = nn.Identity()
    return model


def resnet18(
    num_classes: int,
    norm_layer: str = "groupnorm",
    norm_groups: int = 32,
) -> nn.Module:
    norm = _norm_layer(norm_layer, norm_groups)
    model = tv_resnet18(weights=None, num_classes=num_classes, norm_layer=norm)
    return _apply_cifar_stem(model, norm)


def resnet34(
    num_classes: int,
    norm_layer: str = "groupnorm",
    norm_groups: int = 32,
) -> nn.Module:
    norm = _norm_layer(norm_layer, norm_groups)
    model = tv_resnet34(weights=None, num_classes=num_classes, norm_layer=norm)
    return _apply_cifar_stem(model, norm)


def output_layer_name() -> str:
    """The classifier layer, whose delta is the FedDiff core statistic (P-002, D-019).

    For torchvision ResNets this is `fc`. Kept as a function so the update-extraction code
    never hardcodes a string that would silently break on a different architecture.
    """
    return "fc"


@torch.no_grad()
def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(total params, output-layer params). Used to sanity-check the dump size."""
    total = sum(p.numel() for p in model.parameters())
    fc = getattr(model, output_layer_name())
    out = sum(p.numel() for p in fc.parameters())
    return total, out
