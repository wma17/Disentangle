from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainedProbe:
    model: nn.Module
    mean: torch.Tensor
    std: torch.Tensor
    device: torch.device


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(batch, dict):
        return (
            batch["x"],
            batch["y"],
            batch.get("confounder"),
            batch.get("group"),
        )
    x, y = batch[:2]
    confounder = batch[2] if len(batch) > 2 else None
    group = batch[3] if len(batch) > 3 else None
    return x, y, confounder, group


@torch.no_grad()
def collect_latents(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, torch.Tensor]:
    model.eval()
    zc_list = []
    zs_list = []
    y_list = []
    confounder_list = []
    group_list = []

    for batch in loader:
        x, y, confounder, group = _unpack_batch(batch)
        x = x.to(device)
        if getattr(model, "tier", 1) == 1:
            mu_c, _, mu_s, _ = model.encoder(x)
        else:
            mu_c, _, mu_s, _, _ = model.encoder(x)
        zc_list.append(mu_c.detach().cpu())
        zs_list.append(mu_s.detach().cpu())
        y_list.append(y.detach().cpu())
        if confounder is not None:
            confounder_list.append(confounder.detach().cpu())
        if group is not None:
            group_list.append(group.detach().cpu())

    out = {
        "z_c": torch.cat(zc_list, dim=0),
        "z_s": torch.cat(zs_list, dim=0),
        "y": torch.cat(y_list, dim=0),
    }
    if confounder_list:
        out["confounder"] = torch.cat(confounder_list, dim=0)
    if group_list:
        out["group"] = torch.cat(group_list, dim=0)
    return out


def _build_probe(in_dim: int, out_dim: int, hidden_dim: Optional[int]) -> nn.Module:
    if hidden_dim is None:
        return nn.Linear(in_dim, out_dim)
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


def fit_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    *,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    hidden_dim: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> TrainedProbe:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_x = train_x.float()
    train_y = train_y.long()
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    x_norm = (train_x - mean) / std

    num_classes = int(train_y.max().item()) + 1
    model = _build_probe(x_norm.size(1), num_classes, hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    dataset = TensorDataset(x_norm, train_y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    return TrainedProbe(model=model, mean=mean, std=std, device=device)


@torch.no_grad()
def evaluate_probe(probe: TrainedProbe, eval_x: torch.Tensor, eval_y: torch.Tensor) -> float:
    eval_x = eval_x.float()
    eval_y = eval_y.long()
    x_norm = (eval_x - probe.mean) / probe.std
    logits = probe.model(x_norm.to(probe.device))
    pred = logits.argmax(dim=1).cpu()
    return float((pred == eval_y).float().mean().item())


def fit_confounder_probes(
    train_repr: Mapping[str, torch.Tensor],
    *,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
) -> Dict[str, TrainedProbe]:
    if "confounder" not in train_repr:
        raise ValueError("Confounder labels are required for confounder probes.")
    return {
        "zc_class": fit_probe(
            train_repr["z_c"],
            train_repr["y"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
        ),
        "zc_confounder": fit_probe(
            train_repr["z_c"],
            train_repr["confounder"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
        ),
        "zs_class": fit_probe(
            train_repr["z_s"],
            train_repr["y"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
        ),
        "zs_confounder": fit_probe(
            train_repr["z_s"],
            train_repr["confounder"],
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
        ),
    }


def evaluate_confounder_probes(
    probes: Mapping[str, TrainedProbe],
    eval_repr: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    if "confounder" not in eval_repr:
        raise ValueError("Confounder labels are required for confounder probes.")
    return {
        "zc_class_acc": evaluate_probe(probes["zc_class"], eval_repr["z_c"], eval_repr["y"]),
        "zc_confounder_acc": evaluate_probe(
            probes["zc_confounder"], eval_repr["z_c"], eval_repr["confounder"]
        ),
        "zs_class_acc": evaluate_probe(probes["zs_class"], eval_repr["z_s"], eval_repr["y"]),
        "zs_confounder_acc": evaluate_probe(
            probes["zs_confounder"], eval_repr["z_s"], eval_repr["confounder"]
        ),
    }
