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
            mid = _feat_err_maps(full_hat, h, nrow=nrow)
            bot = _feat_err_maps(zero_hat, h, nrow=nrow)
            w0 = top.shape[2]
            mid = F.interpolate(mid.unsqueeze(0), size=(top.shape[1], w0), mode="bilinear", align_corners=False).squeeze(0)
            bot = F.interpolate(bot.unsqueeze(0), size=(top.shape[1], w0), mode="bilinear", align_corners=False).squeeze(0)
            rows = [
                ("inputs (denorm)", top),
                ("|Δh| full recon", mid),
                ("|Δh| z_c=0", bot),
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
