#!/usr/bin/env python3
"""Train DC-VAE: `PYTHONPATH=. python train.py --config configs/colored_mnist.yaml`"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
import yaml

from dc_vae.data.biased_datasets import download_waterbirds_archive
from dc_vae.data.datasets import get_loaders
from dc_vae.models.backbones import build_frozen_resnet18_cifar, build_frozen_resnet18_imagenet
from dc_vae.models.dc_vae import DCVAE
from dc_vae.training.trainer import Trainer


def deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_merged_config(config_path: Path, default_path: Path) -> dict:
    with open(default_path, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    with open(config_path, "r", encoding="utf-8") as f:
        override = yaml.safe_load(f)
    return deep_merge(base, override)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=root / "configs" / "colored_mnist.yaml")
    parser.add_argument(
        "--download-waterbirds",
        action="store_true",
        help="Download & extract Waterbirds into data_root before training",
    )
    args = parser.parse_args()
    default_cfg = root / "configs" / "default.yaml"
    cfg = load_merged_config(args.config, default_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_root = Path(cfg["data_root"])
    tier = int(cfg["tier"])
    ds_name = str(cfg["dataset"])

    if args.download_waterbirds or cfg.get("download_waterbirds", False):
        print("Ensuring Waterbirds is present under data_root...")
        download_waterbirds_archive(data_root)

    train_loader, val_loader = get_loaders(
        ds_name,
        data_root,
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
        tier=tier,
        cfg=cfg,
    )

    num_classes = int(cfg.get("num_classes", 10))
    dim_c = int(cfg["dim_c"])
    dim_s = int(cfg["dim_s"])
    ds_lower = ds_name.lower().replace("-", "_")

    if ds_lower == "colored_mnist":
        ch, hw = 3, 28
    elif ds_lower == "waterbirds":
        ch = 3
        hw = int(cfg.get("input_hw", int(cfg.get("waterbirds_image_size", 224))))
    else:
        ch = int(cfg.get("in_channels", 1 if tier == 1 and "mnist" in ds_lower else 3))
        hw = int(cfg.get("input_hw", 28 if "mnist" in ds_lower else 32))

    if tier == 1:
        model = DCVAE(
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
    else:
        if ds_lower == "waterbirds":
            backbone = build_frozen_resnet18_imagenet()
        else:
            backbone = build_frozen_resnet18_cifar()
        model = DCVAE(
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
        model.backbone.eval()

    run_dir = root / "runs" / str(cfg.get("run_name", "experiment"))
    trainer = Trainer(model, train_loader, val_loader, cfg, run_dir, device)
    trainer.train()


if __name__ == "__main__":
    main()
