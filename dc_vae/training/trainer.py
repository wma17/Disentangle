import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dc_vae.evaluation.visualizations import save_reconstruction_panel, save_swap_panel
from dc_vae.losses.combined import compute_losses, determine_phase, get_weights
from dc_vae.losses.swap import compute_swap_losses
from dc_vae.models.dc_vae import reparameterize
from dc_vae.training.optimizers import build_optimizers, main_trainable_parameters

ValLoaderSpec = Union[DataLoader, Mapping[str, DataLoader]]


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: ValLoaderSpec,
        cfg: Dict[str, Any],
        run_dir: Path,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        if isinstance(val_loader, DataLoader):
            self.val_loaders: Dict[str, DataLoader] = {"val": val_loader}
        else:
            self.val_loaders = dict(val_loader)
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = device
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir = self.run_dir / "samples"
        self.samples_dir.mkdir(exist_ok=True)

        self.opt_main, self.opt_adv = build_optimizers(
            self.model,
            lr_main=float(cfg["lr_main"]),
            lr_adv=float(cfg["lr_adv"]),
            weight_decay=float(cfg.get("weight_decay", 1e-5)),
        )
        self._main_params = main_trainable_parameters(self.model)
        self.sched_main = CosineAnnealingLR(self.opt_main, T_max=int(cfg["total_epochs"]), eta_min=1e-6)
        self.global_step = 0
        self._viz_batch: Optional[Dict[str, torch.Tensor]] = None

    def _pick_viz_loader(self) -> DataLoader:
        order: List[str] = []
        ds = str(self.cfg.get("dataset", "")).lower()
        if "colored" in ds:
            order = ["test_unbiased", "test_biased", "val"]
        elif "waterbird" in ds:
            order = ["test", "val"]
        else:
            order = ["val", "test", "test_unbiased", "test_biased"]
        for k in order:
            if k in self.val_loaders:
                return self.val_loaders[k]
        return next(iter(self.val_loaders.values()))

    def _unpack_batch(self, batch) -> tuple:
        if isinstance(batch, dict):
            x = batch["x"].to(self.device)
            y = batch["y"].to(self.device)
            return x, y, batch
        x, y = batch[0].to(self.device), batch[1].to(self.device)
        return x, y, None

    def _cache_viz_batch(self) -> None:
        if self._viz_batch is None:
            loader = self._pick_viz_loader()
            b = next(iter(loader))
            if isinstance(b, dict):
                self._viz_batch = {"x": b["x"][: int(self.cfg.get("viz_nrow", 8)) ** 2]}
            else:
                self._viz_batch = {"x": b[0][: int(self.cfg.get("viz_nrow", 8)) ** 2]}

    @torch.no_grad()
    def _evaluate_loader(self, epoch: int, loader: DataLoader, prefix: str) -> Dict[str, float]:
        self.model.eval()
        tot = {
            "loss": 0.0,
            "cls_correct": 0,
            "adv_correct": 0,
            "n": 0,
            "l_recon": 0.0,
            "l_cls": 0.0,
        }
        w = get_weights(epoch, int(self.cfg["total_epochs"]), self.cfg)
        group_correct: Dict[int, float] = defaultdict(float)
        group_total: Dict[int, float] = defaultdict(float)

        for batch in loader:
            x, y, raw = self._unpack_batch(batch)
            out = self.model(x, y, lambda_adv=w.lambda_adv)
            losses = compute_losses(out, x, y, self.model.tier, w)
            bs = x.size(0)
            tot["loss"] += float(losses["total_main"].item()) * bs
            tot["l_recon"] += float(losses["l_recon"].item()) * bs
            tot["l_cls"] += float(losses["l_cls"].item()) * bs
            pred = out["logits_cls"].argmax(1)
            tot["cls_correct"] += int((pred == y).sum().item())
            if (
                str(self.cfg.get("dataset", "")).lower() == "waterbirds"
                and raw is not None
                and "group" in raw
            ):
                g = raw["group"].to(self.device)
                ok = (pred == y).float()
                for gi in g.unique():
                    gi = int(gi.item())
                    m = g == gi
                    group_correct[gi] += float(ok[m].sum().item())
                    group_total[gi] += float(m.sum().item())

            with torch.inference_mode():
                if self.model.tier == 1:
                    _, _, mu_s, logvar_s = self.model.encoder(x)
                else:
                    _, _, mu_s, logvar_s, _ = self.model.encoder(x)
                z_s = reparameterize(mu_s, logvar_s)
                adv_logits = self.model.adversary(z_s)
            tot["adv_correct"] += int((adv_logits.argmax(1) == y).sum().item())
            tot["n"] += bs

        n = max(tot["n"], 1)
        metrics = {
            f"{prefix}/loss": tot["loss"] / n,
            f"{prefix}/cls_acc": tot["cls_correct"] / n,
            f"{prefix}/adv_acc": tot["adv_correct"] / n,
            f"{prefix}/l_recon": tot["l_recon"] / n,
            f"{prefix}/l_cls": tot["l_cls"] / n,
        }
        if group_total:
            accs = [group_correct[g] / max(group_total[g], 1.0) for g in sorted(group_total.keys())]
            metrics[f"{prefix}/worst_group_acc"] = float(min(accs)) if accs else 0.0
            metrics[f"{prefix}/mean_group_acc"] = float(sum(accs) / max(len(accs), 1))
        return metrics

    def _val_epoch(self, epoch: int) -> Dict[str, float]:
        all_m: Dict[str, float] = {}
        for name, loader in self.val_loaders.items():
            all_m.update(self._evaluate_loader(epoch, loader, name))
        return all_m

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        w = get_weights(epoch, int(self.cfg["total_epochs"]), self.cfg)
        total_epochs = int(self.cfg["total_epochs"])
        phase = determine_phase(epoch, total_epochs, float(self.cfg["warmup_fraction"]), float(self.cfg["finetune_fraction"]))
        if phase == "finetune":
            self.model.set_p_drop_zc(float(self.cfg.get("p_drop_zc_finetune", 0.1)))
        else:
            self.model.set_p_drop_zc(float(self.cfg["p_drop_zc"]))

        sums: Dict[str, float] = {}
        count = 0
        pbar = tqdm(
            self.train_loader,
            desc=f"epoch {epoch+1}/{total_epochs} [{phase}]",
            disable=not sys.stderr.isatty(),
        )
        for batch in pbar:
            x, y, raw = self._unpack_batch(batch)
            bs = x.size(0)
            count += bs

            out = self.model(x, y, lambda_adv=w.lambda_adv)
            losses = compute_losses(out, x, y, self.model.tier, w)
            if w.swap_c > 0.0 or w.swap_s > 0.0 or w.swap_cls > 0.0:
                confounder = None
                if raw is not None and "confounder" in raw:
                    confounder = raw["confounder"].to(self.device)
                swap_losses = compute_swap_losses(
                    self.model,
                    out,
                    y,
                    confounder=confounder,
                    require_diff_label=bool(self.cfg.get("swap_diff_label", True)),
                    require_diff_confounder=bool(self.cfg.get("swap_diff_confounder", False)),
                    use_mean_latents=bool(self.cfg.get("swap_use_mean_latents", True)),
                )
                losses.update(swap_losses)
                losses["l_swap_total"] = (
                    w.swap_c * losses["l_swap_c"]
                    + w.swap_s * losses["l_swap_s"]
                    + w.swap_cls * losses["l_swap_cls"]
                )
                losses["total_main"] = losses["total_main"] + losses["l_swap_total"]

            if w.zero_cls > 0.0:
                z_s_zero = out["mu_s"] if bool(self.cfg.get("swap_use_mean_latents", True)) else out["z_s"]
                x_zero = self.model.decode(torch.zeros_like(out["mu_c"]), z_s_zero, mask_zc=False)
                if self.model.tier == 1:
                    mu_c_zero, _, _, _ = self.model.encoder(x_zero)
                else:
                    mu_c_zero, _, _, _, _ = self.model.encoder(x_zero)
                logits_zero = self.model.classifier(mu_c_zero)
                uniform = torch.full_like(logits_zero, 1.0 / logits_zero.size(1))
                losses["l_zero_cls"] = F.kl_div(F.log_softmax(logits_zero, dim=1), uniform, reduction="batchmean")
                losses["l_zero_total"] = w.zero_cls * losses["l_zero_cls"]
                losses["total_main"] = losses["total_main"] + losses["l_zero_total"]

            self.opt_main.zero_grad(set_to_none=True)
            losses["total_main"].backward()
            torch.nn.utils.clip_grad_norm_(self._main_params, max_norm=float(self.cfg.get("grad_clip", 5.0)))
            self.opt_main.step()

            if phase != "finetune":
                self.opt_adv.zero_grad(set_to_none=True)
                with torch.no_grad():
                    if self.model.tier == 1:
                        _, _, mu_s, logvar_s = self.model.encoder(x)
                    else:
                        _, _, mu_s, logvar_s, _ = self.model.encoder(x)
                    z_s = reparameterize(mu_s, logvar_s)
                logits_adv = self.model.adversary(z_s)
                loss_adv = F.cross_entropy(logits_adv, y)
                loss_adv.backward()
                self.opt_adv.step()

            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach().item()) * bs

            self.global_step += 1
            if self.global_step % int(self.cfg.get("log_every", 50)) == 0:
                pbar.set_postfix(
                    recon=losses["l_recon"].item(),
                    cls=losses["l_cls"].item(),
                    swap=losses.get("l_swap_total", torch.tensor(0.0, device=x.device)).item(),
                    zero=losses.get("l_zero_total", torch.tensor(0.0, device=x.device)).item(),
                    total=losses["total_main"].item(),
                )

        n = max(count, 1)
        return {f"train/{k}": v / n for k, v in sums.items()}

    def train(self) -> None:
        total_epochs = int(self.cfg["total_epochs"])
        e2 = int(total_epochs * (1.0 - float(self.cfg["finetune_fraction"])))
        finetune_started = False

        for epoch in range(total_epochs):
            if epoch == e2 and not finetune_started:
                finetune_started = True
                for g in self.opt_main.param_groups:
                    g["lr"] *= 0.1

            self._train_epoch(epoch)
            self.sched_main.step()
            metrics = self._val_epoch(epoch)

            line = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
            print(f"[epoch {epoch+1}] {line}")

            if (epoch + 1) % int(self.cfg.get("viz_every", 1)) == 0:
                self._cache_viz_batch()
                assert self._viz_batch is not None
                save_reconstruction_panel(
                    self.model,
                    self._viz_batch["x"],
                    self.samples_dir / f"epoch_{epoch+1:04d}.png",
                    nrow=int(self.cfg.get("viz_nrow", 8)),
                    tier=self.model.tier,
                    title=f"{self.cfg.get('dataset','')} epoch {epoch+1}",
                )
                if (
                    self.model.tier == 1
                    and (
                        float(self.cfg.get("swap_c_weight", 0.0)) > 0.0
                        or float(self.cfg.get("swap_s_weight", 0.0)) > 0.0
                        or float(self.cfg.get("swap_cls_weight", 0.0)) > 0.0
                    )
                ):
                    save_swap_panel(
                        self.model,
                        self._viz_batch["x"],
                        self.samples_dir / f"swap_epoch_{epoch+1:04d}.png",
                        n_pairs=min(8, int(self.cfg.get("viz_nrow", 8))),
                        title=f"{self.cfg.get('dataset','')} swap epoch {epoch+1}",
                    )

            ckpt_every = int(self.cfg.get("checkpoint_every", 10))
            if (epoch + 1) % ckpt_every == 0:
                ckpt = {
                    "epoch": epoch,
                    "model": self.model.state_dict(),
                    "opt_main": self.opt_main.state_dict(),
                    "opt_adv": self.opt_adv.state_dict(),
                    "cfg": self.cfg,
                }
                torch.save(ckpt, self.run_dir / f"checkpoint_epoch_{epoch+1:04d}.pt")

        torch.save(
            {
                "model": self.model.state_dict(),
                "cfg": self.cfg,
            },
            self.run_dir / "final.pt",
        )
