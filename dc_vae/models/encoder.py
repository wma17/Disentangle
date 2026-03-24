from typing import Tuple

import torch
import torch.nn as nn


def _conv_out_size(size: int, kernel: int = 4, stride: int = 2, padding: int = 1) -> int:
    return (size + 2 * padding - kernel) // stride + 1


class Tier1CNNEncoder(nn.Module):
    """Shared CNN trunk + z_c / z_s Gaussian heads (Tier 1)."""

    def __init__(self, in_channels: int, dim_c: int, dim_s: int, input_hw: int = 28):
        super().__init__()
        self.input_hw = input_hw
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
        self._flat = 128 * h * h
        self.fc = nn.Sequential(nn.Linear(self._flat, 256), nn.ReLU(inplace=True))
        self.fc_mu_logvar_c = nn.Linear(256, dim_c * 2)
        self.fc_mu_logvar_s = nn.Linear(256, dim_s * 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        h = h.view(h.size(0), -1)
        h = self.fc(h)
        stats_c = self.fc_mu_logvar_c(h)
        stats_s = self.fc_mu_logvar_s(h)
        dim_c = stats_c.size(1) // 2
        mu_c, logvar_c = stats_c[:, :dim_c], stats_c[:, dim_c:]
        dim_s = stats_s.size(1) // 2
        mu_s, logvar_s = stats_s[:, :dim_s], stats_s[:, dim_s:]
        return mu_c, logvar_c, mu_s, logvar_s


class Tier2FeatureEncoder(nn.Module):
    """Frozen backbone + learned split heads on 512-d features."""

    def __init__(self, backbone: nn.Module, dim_c: int, dim_s: int, feat_dim: int = 512):
        super().__init__()
        self.backbone = backbone
        self.head_c = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, dim_c * 2),
        )
        self.head_s = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, dim_s * 2),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            h = self.backbone(x)
        h = h.detach()
        stats_c = self.head_c(h)
        stats_s = self.head_s(h)
        dim_c = stats_c.size(1) // 2
        mu_c, logvar_c = stats_c[:, :dim_c], stats_c[:, dim_c:]
        dim_s = stats_s.size(1) // 2
        mu_s, logvar_s = stats_s[:, :dim_s], stats_s[:, dim_s:]
        return mu_c, logvar_c, mu_s, logvar_s, h
