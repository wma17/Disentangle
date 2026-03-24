import torch
import torch.nn.functional as F


def reconstruction_loss_tier1(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy(x_hat, x, reduction="sum") / x.size(0)


def reconstruction_loss_features(h_hat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(h_hat, h, reduction="sum") / h.size(0)
