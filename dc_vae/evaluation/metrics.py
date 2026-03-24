from __future__ import annotations

from collections import defaultdict
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dc_vae.losses.kl_divergence import kl_divergence
from dc_vae.losses.reconstruction import reconstruction_loss_features, reconstruction_loss_tier1


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor, dict | None]:
    if isinstance(batch, dict):
        return batch["x"], batch["y"], batch
    return batch[0], batch[1], None


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, prefix: str) -> Dict[str, float]:
    model.eval()
    totals = {
        "n": 0,
        "cls_correct": 0,
        "adv_correct": 0,
        "l_cls": 0.0,
        "l_recon": 0.0,
        "l_kl_c": 0.0,
        "l_kl_s": 0.0,
    }
    group_correct = defaultdict(float)
    group_total = defaultdict(float)

    for batch in loader:
        x, y, raw = _unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)
        out = model(x, y, lambda_adv=1.0)
        if getattr(model, "tier", 1) == 1:
            l_recon = reconstruction_loss_tier1(out["x_hat"], x)
        else:
            l_recon = reconstruction_loss_features(out["x_hat"], out["h"])
        l_cls = F.cross_entropy(out["logits_cls"], y)
        l_kl_c = kl_divergence(out["mu_c"], out["logvar_c"])
        l_kl_s = kl_divergence(out["mu_s"], out["logvar_s"])

        pred = out["logits_cls"].argmax(dim=1)
        adv_pred = out["logits_adv"].argmax(dim=1)
        bs = x.size(0)
        totals["n"] += bs
        totals["cls_correct"] += int((pred == y).sum().item())
        totals["adv_correct"] += int((adv_pred == y).sum().item())
        totals["l_cls"] += float(l_cls.item()) * bs
        totals["l_recon"] += float(l_recon.item()) * bs
        totals["l_kl_c"] += float(l_kl_c.item()) * bs
        totals["l_kl_s"] += float(l_kl_s.item()) * bs

        if raw is not None and "group" in raw:
            group = raw["group"].to(device)
            ok = (pred == y).float()
            for gi in group.unique():
                gi_int = int(gi.item())
                mask = group == gi
                group_correct[gi_int] += float(ok[mask].sum().item())
                group_total[gi_int] += float(mask.sum().item())

    n = max(totals["n"], 1)
    metrics = {
        f"{prefix}/cls_acc": totals["cls_correct"] / n,
        f"{prefix}/adv_acc": totals["adv_correct"] / n,
        f"{prefix}/l_cls": totals["l_cls"] / n,
        f"{prefix}/l_recon": totals["l_recon"] / n,
        f"{prefix}/kl_c": totals["l_kl_c"] / n,
        f"{prefix}/kl_s": totals["l_kl_s"] / n,
    }
    if group_total:
        accs = [group_correct[g] / max(group_total[g], 1.0) for g in sorted(group_total)]
        metrics[f"{prefix}/worst_group_acc"] = float(min(accs)) if accs else 0.0
        metrics[f"{prefix}/mean_group_acc"] = float(sum(accs) / max(len(accs), 1))
    return metrics


@torch.no_grad()
def evaluate_loaders(
    model: nn.Module,
    loaders: Mapping[str, DataLoader],
    device: torch.device,
) -> Dict[str, float]:
    all_metrics: Dict[str, float] = {}
    for name, loader in loaders.items():
        all_metrics.update(evaluate_loader(model, loader, device, name))
    if "test_biased/cls_acc" in all_metrics and "test_unbiased/cls_acc" in all_metrics:
        all_metrics["bias_gap"] = all_metrics["test_biased/cls_acc"] - all_metrics["test_unbiased/cls_acc"]
    return all_metrics
