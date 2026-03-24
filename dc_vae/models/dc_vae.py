from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .classifier import LatentMLPAdversary, LatentMLPClassifier
from .decoder import Tier1CNNDecoder, Tier2FeatureDecoder
from .encoder import Tier1CNNEncoder, Tier2FeatureEncoder
from .gradient_reversal import grad_reverse


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class DCVAE(nn.Module):
    def __init__(
        self,
        tier: int,
        num_classes: int,
        dim_c: int,
        dim_s: int,
        in_channels: int = 1,
        input_hw: int = 28,
        backbone: Optional[nn.Module] = None,
        feat_dim: int = 512,
        p_drop_zc: float = 0.3,
        classifier_hidden: int = 64,
        adversary_hidden: int = 64,
    ):
        super().__init__()
        self.tier = tier
        self.num_classes = num_classes
        self.dim_c = dim_c
        self.dim_s = dim_s
        self.p_drop_zc = p_drop_zc
        self.in_channels = in_channels
        self.input_hw = input_hw
        self.feat_dim = feat_dim

        if tier == 1:
            self.encoder = Tier1CNNEncoder(in_channels, dim_c, dim_s, input_hw=input_hw)
            self.decoder = Tier1CNNDecoder(dim_c, dim_s, out_channels=in_channels, input_hw=input_hw)
        elif tier == 2:
            assert backbone is not None
            self.backbone = backbone
            self.encoder = Tier2FeatureEncoder(backbone, dim_c, dim_s, feat_dim=feat_dim)
            self.decoder = Tier2FeatureDecoder(dim_c, dim_s, feat_dim=feat_dim)
        else:
            raise ValueError(f"Unsupported tier {tier}")

        self.classifier = LatentMLPClassifier(dim_c, num_classes, hidden=classifier_hidden)
        self.adversary = LatentMLPAdversary(dim_s, num_classes, hidden=adversary_hidden)

    def set_p_drop_zc(self, p: float) -> None:
        self.p_drop_zc = float(p)

    def _mask_zc(self, z_c: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return z_c
        b = z_c.size(0)
        mask = (torch.rand(b, 1, device=z_c.device, dtype=z_c.dtype) > self.p_drop_zc).float()
        return z_c * mask

    def decode(self, z_c: torch.Tensor, z_s: torch.Tensor, mask_zc: bool = True) -> torch.Tensor:
        z_c_in = self._mask_zc(z_c) if mask_zc else z_c
        z = torch.cat([z_c_in, z_s], dim=-1)
        return self.decoder(z)

    def forward(
        self, x: torch.Tensor, y: Optional[torch.Tensor] = None, lambda_adv: float = 1.0
    ) -> Dict[str, Any]:
        h_feat: Optional[torch.Tensor] = None
        if self.tier == 1:
            mu_c, logvar_c, mu_s, logvar_s = self.encoder(x)
        else:
            mu_c, logvar_c, mu_s, logvar_s, h_feat = self.encoder(x)

        z_c = reparameterize(mu_c, logvar_c)
        z_s = reparameterize(mu_s, logvar_s)

        x_hat = self.decode(z_c, z_s, mask_zc=True)
        logits_cls = self.classifier(z_c)
        z_s_rev = grad_reverse(z_s, lambda_adv)
        logits_adv = self.adversary(z_s_rev)

        out: Dict[str, Any] = {
            "x_hat": x_hat,
            "mu_c": mu_c,
            "logvar_c": logvar_c,
            "mu_s": mu_s,
            "logvar_s": logvar_s,
            "z_c": z_c,
            "z_s": z_s,
            "logits_cls": logits_cls,
            "logits_adv": logits_adv,
        }
        if h_feat is not None:
            out["h"] = h_feat
        return out

    @torch.inference_mode()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        if self.tier == 1:
            mu_c, logvar_c, mu_s, logvar_s = self.encoder(x)
        else:
            mu_c, logvar_c, mu_s, logvar_s, _ = self.encoder(x)
        z_c = mu_c
        z_s = mu_s
        x_hat = self.decode(z_c, z_s, mask_zc=False)
        if was_training:
            self.train()
        return x_hat

    @torch.inference_mode()
    def reconstruct_zero_zc(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        if self.tier == 1:
            _, _, mu_s, logvar_s = self.encoder(x)
        else:
            _, _, mu_s, logvar_s, _ = self.encoder(x)
        z_c = torch.zeros(x.size(0), self.dim_c, device=x.device, dtype=x.dtype)
        z_s = mu_s
        x_hat = self.decode(z_c, z_s, mask_zc=False)
        if was_training:
            self.train()
        return x_hat
