from typing import List

import torch.nn as nn
from torch import optim


def main_trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    if model.tier == 1:
        params: List[nn.Parameter] = []
        params += list(model.encoder.parameters())
        params += list(model.decoder.parameters())
        params += list(model.classifier.parameters())
        return params
    params = []
    params += list(model.encoder.head_c.parameters())
    params += list(model.encoder.head_s.parameters())
    params += list(model.decoder.parameters())
    params += list(model.classifier.parameters())
    return params


def build_optimizers(
    model: nn.Module,
    lr_main: float,
    lr_adv: float,
    weight_decay: float = 1e-5,
):
    main_params = main_trainable_parameters(model)
    opt_main = optim.Adam(main_params, lr=lr_main, betas=(0.9, 0.999), weight_decay=weight_decay)
    opt_adv = optim.Adam(model.adversary.parameters(), lr=lr_adv, betas=(0.5, 0.999))
    return opt_main, opt_adv
