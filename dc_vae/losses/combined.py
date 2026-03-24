from dataclasses import dataclass
from typing import Any, Dict, Literal, Tuple

import torch
import torch.nn.functional as F

from .decorrelation import cross_covariance_loss
from .kl_divergence import kl_divergence
from .reconstruction import reconstruction_loss_features, reconstruction_loss_tier1

Phase = Literal["warmup", "full", "finetune"]


@dataclass
class LossWeights:
    alpha_cls: float
    beta_c: float
    beta_s: float
    gamma: float
    delta: float
    lambda_adv: float
    swap_c: float
    swap_s: float
    swap_cls: float
    zero_cls: float


def determine_phase(epoch: int, total_epochs: int, warmup_fraction: float, finetune_fraction: float) -> Phase:
    e1 = int(total_epochs * warmup_fraction)
    if total_epochs > 1:
        e1 = max(1, e1)
    e2 = int(total_epochs * (1.0 - finetune_fraction))
    if epoch < e1:
        return "warmup"
    if epoch < e2:
        return "full"
    return "finetune"


def schedule_kl(epoch: int, warmup_epochs: int, target_beta_c: float, target_beta_s: float) -> Tuple[float, float]:
    if warmup_epochs <= 0:
        return target_beta_c, target_beta_s
    t = min(1.0, (epoch + 1) / warmup_epochs)
    return target_beta_c * t, target_beta_s * t


def schedule_adv(
    epoch: int, phase2_start: int, phase2_end: int, adv_ramp_fraction: float, gamma_target: float, lambda_target: float
) -> Tuple[float, float]:
    if epoch < phase2_start:
        return 0.0, 0.0
    if epoch >= phase2_end:
        return gamma_target, lambda_target
    phase2_len = max(phase2_end - phase2_start, 1)
    ramp_epochs = max(1, int(phase2_len * adv_ramp_fraction))
    e = epoch - phase2_start + 1
    t = min(1.0, e / ramp_epochs)
    return gamma_target * t, lambda_target * t


def schedule_scalar(
    epoch: int,
    phase2_start: int,
    phase2_end: int,
    ramp_fraction: float,
    target: float,
) -> float:
    if epoch < phase2_start:
        return 0.0
    if epoch >= phase2_end:
        return target
    phase2_len = max(phase2_end - phase2_start, 1)
    ramp_epochs = max(1, int(phase2_len * ramp_fraction))
    e = epoch - phase2_start + 1
    t = min(1.0, e / ramp_epochs)
    return target * t


def get_weights(
    epoch: int,
    total_epochs: int,
    cfg: Dict[str, Any],
) -> LossWeights:
    warmup_f = float(cfg.get("warmup_fraction", 0.2))
    finetune_f = float(cfg.get("finetune_fraction", 0.1))
    phase = determine_phase(epoch, total_epochs, warmup_f, finetune_f)
    e1 = int(total_epochs * warmup_f)
    if total_epochs > 1:
        e1 = max(1, e1)
    e2 = int(total_epochs * (1.0 - finetune_f))

    target_beta_c = float(cfg["beta_c"])
    target_beta_s = float(cfg["beta_s"])
    beta_c, beta_s = schedule_kl(epoch, e1, target_beta_c, target_beta_s)

    gamma_t = float(cfg["gamma"])
    lambda_adv_t = float(cfg.get("lambda_adv", 1.0))
    gamma, lambda_adv = schedule_adv(epoch, e1, e2, float(cfg.get("adv_ramp_fraction", 0.3)), gamma_t, lambda_adv_t)

    swap_ramp = float(cfg.get("swap_ramp_fraction", 0.2))
    swap_c = schedule_scalar(epoch, e1, e2, swap_ramp, float(cfg.get("swap_c_weight", 0.0)))
    swap_s = schedule_scalar(epoch, e1, e2, swap_ramp, float(cfg.get("swap_s_weight", 0.0)))
    swap_cls = schedule_scalar(epoch, e1, e2, swap_ramp, float(cfg.get("swap_cls_weight", 0.0)))
    zero_cls = schedule_scalar(epoch, e1, e2, swap_ramp, float(cfg.get("zero_cls_weight", 0.0)))

    alpha = float(cfg["alpha"])
    delta = float(cfg["delta"])

    if phase == "warmup":
        alpha = 0.0
        gamma = 0.0
        lambda_adv = 0.0
        delta = 0.0
        swap_c = 0.0
        swap_s = 0.0
        swap_cls = 0.0
        zero_cls = 0.0
    elif phase == "finetune":
        beta_c = target_beta_c * 0.7
        beta_s = target_beta_s
        # gamma, lambda_adv unchanged: GRL stays on; adversary optimizer frozen in trainer (plan §5.1 Phase 3).

    return LossWeights(
        alpha_cls=alpha,
        beta_c=beta_c,
        beta_s=beta_s,
        gamma=gamma,
        delta=delta,
        lambda_adv=lambda_adv,
        swap_c=swap_c,
        swap_s=swap_s,
        swap_cls=swap_cls,
        zero_cls=zero_cls,
    )


def compute_losses(
    outputs: Dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    tier: int,
    w: LossWeights,
) -> Dict[str, torch.Tensor]:
    if tier == 1:
        l_recon = reconstruction_loss_tier1(outputs["x_hat"], x)
    else:
        l_recon = reconstruction_loss_features(outputs["x_hat"], outputs["h"])

    l_kl_c = kl_divergence(outputs["mu_c"], outputs["logvar_c"])
    l_kl_s = kl_divergence(outputs["mu_s"], outputs["logvar_s"])
    l_cls = F.cross_entropy(outputs["logits_cls"], y)
    l_adv_main = F.cross_entropy(outputs["logits_adv"], y)
    l_decorr = cross_covariance_loss(outputs["z_c"], outputs["z_s"])

    total = (
        l_recon
        + w.alpha_cls * l_cls
        + w.beta_c * l_kl_c
        + w.beta_s * l_kl_s
        + w.gamma * l_adv_main
        + w.delta * l_decorr
    )

    return {
        "l_recon": l_recon,
        "l_kl_c": l_kl_c,
        "l_kl_s": l_kl_s,
        "l_cls": l_cls,
        "l_adv_main": l_adv_main,
        "l_decorr": l_decorr,
        "total_main": total,
    }
