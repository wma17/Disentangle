import torch


def cross_covariance_loss(z_c: torch.Tensor, z_s: torch.Tensor) -> torch.Tensor:
    n = z_c.size(0)
    if n < 2:
        return z_c.new_zeros(())
    z_c_c = z_c - z_c.mean(dim=0, keepdim=True)
    z_s_c = z_s - z_s.mean(dim=0, keepdim=True)
    denom = max(n - 1, 1)
    cov = (z_c_c.T @ z_s_c) / denom
    return (cov**2).sum() / (z_c.size(1) * z_s.size(1))
