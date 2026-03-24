#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dc_vae.data.datasets import get_loaders
from dc_vae.evaluation import (
    collect_latents,
    evaluate_confounder_probes,
    evaluate_loaders,
    fit_confounder_probes,
)
from dc_vae.models.backbones import build_frozen_resnet18_cifar, build_frozen_resnet18_imagenet
from dc_vae.models.dc_vae import DCVAE
from train import load_merged_config


def build_model(cfg: dict) -> DCVAE:
    tier = int(cfg["tier"])
    ds_name = str(cfg["dataset"]).lower().replace("-", "_")
    num_classes = int(cfg.get("num_classes", 10))
    dim_c = int(cfg["dim_c"])
    dim_s = int(cfg["dim_s"])

    if ds_name == "colored_mnist":
        ch, hw = 3, 28
    elif ds_name == "waterbirds":
        ch = 3
        hw = int(cfg.get("input_hw", int(cfg.get("waterbirds_image_size", 224))))
    else:
        ch = int(cfg.get("in_channels", 1 if tier == 1 and "mnist" in ds_name else 3))
        hw = int(cfg.get("input_hw", 28 if "mnist" in ds_name else 32))

    if tier == 1:
        return DCVAE(
            tier=1,
            num_classes=num_classes,
            dim_c=dim_c,
            dim_s=dim_s,
            in_channels=ch,
            input_hw=hw,
            p_drop_zc=float(cfg["p_drop_zc"]),
            classifier_hidden=int(cfg.get("classifier_hidden", 64)),
            adversary_hidden=int(cfg.get("adversary_hidden", 64)),
        )

    backbone = build_frozen_resnet18_imagenet() if ds_name == "waterbirds" else build_frozen_resnet18_cifar()
    return DCVAE(
        tier=2,
        num_classes=num_classes,
        dim_c=dim_c,
        dim_s=dim_s,
        in_channels=3,
        input_hw=hw,
        backbone=backbone,
        feat_dim=512,
        p_drop_zc=float(cfg["p_drop_zc"]),
        classifier_hidden=int(cfg.get("classifier_hidden", 64)),
        adversary_hidden=int(cfg.get("adversary_hidden", 64)),
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe-epochs", type=int, default=20)
    parser.add_argument("--probe-batch-size", type=int, default=1024)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cfg = load_merged_config(args.config, root / "configs" / "default.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = get_loaders(
        str(cfg["dataset"]),
        Path(cfg["data_root"]),
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
        tier=int(cfg["tier"]),
        cfg=cfg,
    )
    val_loaders = {"val": val_loader} if not isinstance(val_loader, dict) else dict(val_loader)

    model = build_model(cfg).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    report = {
        "config": {
            "dataset": cfg["dataset"],
            "tier": int(cfg["tier"]),
            "run_name": cfg.get("run_name"),
        },
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "metrics": evaluate_loaders(model, val_loaders, device),
    }

    if not args.skip_probes:
        train_repr = collect_latents(model, train_loader, device)
        probes = fit_confounder_probes(
            train_repr,
            epochs=int(args.probe_epochs),
            batch_size=int(args.probe_batch_size),
            lr=float(args.probe_lr),
            weight_decay=float(args.probe_weight_decay),
            device=device,
        )
        probe_metrics = {}
        for split_name, loader in val_loaders.items():
            eval_repr = collect_latents(model, loader, device)
            probe_metrics[split_name] = evaluate_confounder_probes(probes, eval_repr)
        report["probes"] = probe_metrics

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
