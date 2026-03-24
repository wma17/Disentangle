from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn


def build_swap_permutation(
    y: torch.Tensor,
    confounder: Optional[torch.Tensor] = None,
    *,
    require_diff_label: bool = True,
    require_diff_confounder: bool = False,
) -> torch.Tensor:
    b = int(y.size(0))
    device = y.device
    if b <= 1:
        return torch.arange(b, device=device)

    perm = torch.empty(b, dtype=torch.long, device=device)
    eye = torch.eye(b, dtype=torch.bool, device=device)
    valid = ~eye
    if require_diff_label:
        valid &= y[:, None] != y[None, :]
    if require_diff_confounder and confounder is not None:
        valid &= confounder[:, None] != confounder[None, :]

    for i in range(b):
        candidates = torch.nonzero(valid[i], as_tuple=False).flatten()
        if candidates.numel() == 0:
            j = torch.randint(0, b - 1, (1,), device=device)
            perm[i] = j + (j >= i).long()
        else:
            idx = torch.randint(0, candidates.numel(), (1,), device=device)
            perm[i] = candidates[idx]
    return perm


def compute_swap_losses(
    model: nn.Module,
    outputs: Dict[str, torch.Tensor],
    y: torch.Tensor,
    *,
    confounder: Optional[torch.Tensor] = None,
    require_diff_label: bool = True,
    require_diff_confounder: bool = False,
    use_mean_latents: bool = True,
) -> Dict[str, torch.Tensor]:
    z_c_src = outputs["mu_c"] if use_mean_latents else outputs["z_c"]
    z_s_src = outputs["mu_s"] if use_mean_latents else outputs["z_s"]
    perm = build_swap_permutation(
        y,
        confounder=confounder,
        require_diff_label=require_diff_label,
        require_diff_confounder=require_diff_confounder,
    )
    z_s_tgt = z_s_src[perm]
    y_src = y

    x_swap = model.decode(z_c_src, z_s_tgt, mask_zc=False)
    if model.tier == 1:
        mu_c_swap, _, mu_s_swap, _ = model.encoder(x_swap)
    else:
        mu_c_swap, _, mu_s_swap, _, _ = model.encoder(x_swap)

    l_swap_c = F.mse_loss(mu_c_swap, z_c_src.detach())
    l_swap_s = F.mse_loss(mu_s_swap, z_s_tgt.detach())
    l_swap_cls = F.cross_entropy(model.classifier(mu_c_swap), y_src)

    return {
        "l_swap_c": l_swap_c,
        "l_swap_s": l_swap_s,
        "l_swap_cls": l_swap_cls,
    }
