"""Small CNN — the MNIST smoke-test model and a fast development stand-in.

Roughly the two-conv / two-FC network LFighter uses for MNIST (~22K parameters there).
Not a research model for CIFAR-10: it is far too weak for the accuracy to be credible.
Use it to debug the federation plumbing quickly, then switch to ResNet-18 (D-019).
"""

from __future__ import annotations

import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 1, image_size: int = 28) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        spatial = image_size // 4
        self.flat_dim = 32 * spatial * spatial
        self.classifier = nn.Sequential(
            nn.Linear(self.flat_dim, 128),
            nn.ReLU(inplace=True),
        )
        # Named `fc` so update extraction finds the output layer the same way it does on
        # ResNet — see models.resnet.output_layer_name().
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return self.fc(x)
