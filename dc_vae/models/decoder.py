import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import _conv_out_size


class Tier1CNNDecoder(nn.Module):
    def __init__(self, dim_c: int, dim_s: int, out_channels: int, input_hw: int = 28):
        super().__init__()
        h = _conv_out_size(_conv_out_size(_conv_out_size(input_hw)))
        self.h = h
        self.flat = 128 * h * h
        self.fc = nn.Sequential(
            nn.Linear(dim_c + dim_s, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.flat),
            nn.ReLU(inplace=True),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, out_channels, 4, stride=2, padding=1),
        )
        self.target_hw = input_hw

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b = z.size(0)
        h = self.fc(z)
        h = h.view(b, 128, self.h, self.h)
        h = self.deconv(h)
        if h.shape[-1] != self.target_hw or h.shape[-2] != self.target_hw:
            h = F.interpolate(h, size=(self.target_hw, self.target_hw), mode="bilinear", align_corners=False)
        return torch.sigmoid(h)


class Tier2FeatureDecoder(nn.Module):
    """Maps concat(z_c, z_s) to backbone feature dimension (e.g. 512)."""

    def __init__(self, dim_c: int, dim_s: int, feat_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_c + dim_s, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, feat_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
