from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid


def _to_vis_grid(x: torch.Tensor, nrow: int = 8) -> torch.Tensor:
    if x.size(1) == 1:
        x = x.repeat(1, 3, 1, 1)
    return make_grid(x.detach().cpu().clamp(0, 1), nrow=nrow, padding=2)


def _denorm_cifar(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def _feat_err_maps(x_hat: torch.Tensor, h: torch.Tensor, nrow: int) -> torch.Tensor:
    """|x_hat - h| reshaped to pseudo-images 16x32 (512 dims), grayscale x3."""
    err = (x_hat - h).abs()
    n = min(x_hat.size(0), nrow * nrow)
    err = err[:n].view(n, 16, 32)
    err = err / (err.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8))
    err = err.unsqueeze(1).repeat(1, 3, 1, 1)
    return make_grid(err.cpu(), nrow=nrow, padding=2)


def _nearest_feature_retrieval(query: torch.Tensor, pool: torch.Tensor, pool_images: torch.Tensor) -> torch.Tensor:
    q = F.normalize(query, dim=1)
    p = F.normalize(pool, dim=1)
    idx = (q @ p.t()).argmax(dim=1)
    return pool_images[idx]


def _chw_to_show(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)


def save_reconstruction_panel(
    model: torch.nn.Module,
    x: torch.Tensor,
    out_path: Path,
    nrow: int = 8,
    tier: int = 1,
    title: Optional[str] = None,
) -> None:
    device = next(model.parameters()).device
    x = x[: nrow * nrow].to(device)
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        if tier == 1:
            x_vis = x
            full_vis = model.reconstruct(x)
            zero_vis = model.reconstruct_zero_zc(x)
            top = _to_vis_grid(x_vis, nrow=nrow)
            mid = _to_vis_grid(full_vis, nrow=nrow)
            bot = _to_vis_grid(zero_vis, nrow=nrow)
            rows = [
                ("inputs", top),
                ("reconstruction", mid),
                ("recon z_c=0", bot),
            ]
        else:
            x_vis = _denorm_cifar(x)
            out_f = model(x)
            h = out_f["h"]
            z_c = out_f["mu_c"]
            z_s = out_f["mu_s"]
            full_hat = model.decoder(torch.cat([z_c, z_s], dim=-1))
            zero_hat = model.decoder(torch.cat([torch.zeros_like(z_c), z_s], dim=-1))
            top = _to_vis_grid(x_vis, nrow=nrow)
            mid = _to_vis_grid(_nearest_feature_retrieval(full_hat, h, x_vis), nrow=nrow)
            bot = _to_vis_grid(_nearest_feature_retrieval(zero_hat, h, x_vis), nrow=nrow)
            rows = [
                ("inputs (denorm)", top),
                ("NN(full decode)", mid),
                ("NN(z_c=0 decode)", bot),
            ]

    nrows = len(rows)
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 3.2 * nrows), dpi=100)
    if nrows == 1:
        axes = [axes]
    for ax, (lab, grid) in zip(axes, rows):
        ax.imshow(np.clip(_chw_to_show(grid), 0, 1))
        ax.set_ylabel(lab, rotation=90, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=10, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def save_swap_panel(
    model: torch.nn.Module,
    x: torch.Tensor,
    out_path: Path,
    n_pairs: int = 8,
    title: Optional[str] = None,
) -> None:
    if getattr(model, "tier", 1) != 1:
        return

    device = next(model.parameters()).device
    x = x.to(device)
    n_pairs = min(n_pairs, x.size(0) // 2)
    if n_pairs <= 0:
        return

    x_a = x[:n_pairs]
    x_b = x[n_pairs : 2 * n_pairs]
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        mu_c_a, _, mu_s_a, _ = model.encoder(x_a)
        mu_c_b, _, mu_s_b, _ = model.encoder(x_b)
        x_ab = model.decode(mu_c_a, mu_s_b, mask_zc=False)
        x_ba = model.decode(mu_c_b, mu_s_a, mask_zc=False)
        rows = [
            ("A", _to_vis_grid(x_a, nrow=n_pairs)),
            ("B", _to_vis_grid(x_b, nrow=n_pairs)),
            ("A_c + B_s", _to_vis_grid(x_ab, nrow=n_pairs)),
            ("B_c + A_s", _to_vis_grid(x_ba, nrow=n_pairs)),
        ]

    fig, axes = plt.subplots(len(rows), 1, figsize=(max(8, n_pairs * 1.6), 10), dpi=100)
    for ax, (lab, grid) in zip(axes, rows):
        ax.imshow(np.clip(_chw_to_show(grid), 0, 1))
        ax.set_ylabel(lab, rotation=90, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=10, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
