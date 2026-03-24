from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from dc_vae.models.classifier import LatentMLPClassifier


def _conv_out_size(size: int, kernel: int = 4, stride: int = 2, padding: int = 1) -> int:
    return (size + 2 * padding - kernel) // stride + 1


class Tier1StandardCNN(nn.Module):
    """Standard CNN baseline using the same trunk width as the Tier-1 DC-VAE encoder."""

    def __init__(self, in_channels: int, input_hw: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        h = _conv_out_size(_conv_out_size(_conv_out_size(input_hw)))
        flat_dim = 128 * h * h
        self.fc = nn.Sequential(nn.Linear(flat_dim, 256), nn.ReLU(inplace=True))
        self.classifier = LatentMLPClassifier(256, num_classes, hidden=hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        h = h.view(h.size(0), -1)
        h = self.fc(h)
        return self.classifier(h)


class WaterbirdsERM(nn.Module):
    """Standard ERM baseline: pretrained ResNet-18 fine-tuned end-to-end."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_baseline_model(cfg: dict) -> nn.Module:
    dataset = str(cfg["dataset"]).lower().replace("-", "_")
    num_classes = int(cfg.get("num_classes", 10))
    if dataset == "waterbirds":
        return WaterbirdsERM(num_classes=num_classes)
    if dataset == "colored_mnist":
        return Tier1StandardCNN(
            in_channels=3,
            input_hw=28,
            num_classes=num_classes,
            hidden_dim=int(cfg.get("classifier_hidden", 64)),
        )
    raise ValueError(f"Unsupported baseline dataset: {cfg['dataset']}")
