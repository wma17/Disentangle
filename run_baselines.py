#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from baselines import build_baseline_model
from dc_vae.data.biased_datasets import download_waterbirds_archive
from dc_vae.data.datasets import get_loaders
from train import load_merged_config


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor, dict | None]:
    if isinstance(batch, dict):
        return batch["x"], batch["y"], batch
    return batch[0], batch[1], None


@torch.no_grad()
def evaluate_classifier(model, loaders: dict, device: torch.device) -> dict[str, float]:
    model.eval()
    metrics: dict[str, float] = {}
    for prefix, loader in loaders.items():
        total = 0
        correct = 0
        loss_sum = 0.0
        group_correct = defaultdict(float)
        group_total = defaultdict(float)
        for batch in loader:
            x, y, raw = _unpack_batch(batch)
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            pred = logits.argmax(dim=1)
            bs = x.size(0)
            total += bs
            correct += int((pred == y).sum().item())
            loss_sum += float(loss.item()) * bs
            if raw is not None and "group" in raw:
                group = raw["group"].to(device)
                ok = (pred == y).float()
                for gi in group.unique():
                    gi_int = int(gi.item())
                    mask = group == gi
                    group_correct[gi_int] += float(ok[mask].sum().item())
                    group_total[gi_int] += float(mask.sum().item())

        denom = max(total, 1)
        metrics[f"{prefix}/cls_acc"] = correct / denom
        metrics[f"{prefix}/loss"] = loss_sum / denom
        if group_total:
            accs = [group_correct[g] / max(group_total[g], 1.0) for g in sorted(group_total)]
            metrics[f"{prefix}/worst_group_acc"] = float(min(accs)) if accs else 0.0
            metrics[f"{prefix}/mean_group_acc"] = float(sum(accs) / max(len(accs), 1))

    if "test_biased/cls_acc" in metrics and "test_unbiased/cls_acc" in metrics:
        metrics["bias_gap"] = metrics["test_biased/cls_acc"] - metrics["test_unbiased/cls_acc"]
    return metrics


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--download-waterbirds",
        action="store_true",
        help="Download & extract Waterbirds before training if needed.",
    )
    args = parser.parse_args()

    cfg = load_merged_config(args.config, root / "configs" / "default.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_root = Path(cfg["data_root"])
    if args.download_waterbirds or cfg.get("download_waterbirds", False):
        print("Ensuring Waterbirds is present under data_root...")
        download_waterbirds_archive(data_root)

    train_loader, val_loader = get_loaders(
        str(cfg["dataset"]),
        data_root,
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
        tier=int(cfg.get("tier", 1)),
        cfg=cfg,
    )
    val_loaders = {"val": val_loader} if not isinstance(val_loader, dict) else dict(val_loader)

    model = build_baseline_model(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("baseline_lr", cfg.get("lr_main", 1e-3))),
        weight_decay=float(cfg.get("baseline_weight_decay", cfg.get("weight_decay", 1e-5))),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=int(cfg["total_epochs"]), eta_min=1e-6)

    run_dir = root / "runs" / str(cfg.get("run_name", "baseline"))
    run_dir.mkdir(parents=True, exist_ok=True)

    best_key = "test_unbiased/cls_acc" if "colored" in str(cfg["dataset"]).lower() else "val/worst_group_acc"
    best_score = float("-inf")

    for epoch in range(int(cfg["total_epochs"])):
        model.train()
        pbar = tqdm(
            train_loader,
            desc=f"epoch {epoch+1}/{int(cfg['total_epochs'])}",
            disable=not sys.stderr.isatty(),
        )
        for batch in pbar:
            x, y, _ = _unpack_batch(batch)
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.get("grad_clip", 5.0)))
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        scheduler.step()
        metrics = evaluate_classifier(model, val_loaders, device)
        line = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
        print(f"[epoch {epoch+1}] {line}")

        score = metrics.get(best_key, float("-inf"))
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "metrics": metrics,
                },
                run_dir / "best.pt",
            )

        ckpt_every = int(cfg.get("checkpoint_every", 10))
        if (epoch + 1) % ckpt_every == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "metrics": metrics,
                },
                run_dir / f"checkpoint_epoch_{epoch+1:04d}.pt",
            )

    final_metrics = evaluate_classifier(model, val_loaders, device)
    line = " ".join(f"{k}={v:.4f}" for k, v in sorted(final_metrics.items()))
    print(f"[final] {line}")
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": cfg,
            "metrics": final_metrics,
        },
        run_dir / "final.pt",
    )


if __name__ == "__main__":
    main()
