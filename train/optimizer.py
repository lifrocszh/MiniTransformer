from collections.abc import Iterable

import torch


try:
    from muon import MuonWithAuxAdam  # type: ignore
except ImportError:
    MuonWithAuxAdam = None


def build_pretrain_optimizer(model: torch.nn.Module, lr_muon: float, lr_adamw: float, weight_decay: float):
    hidden_weights = []
    hidden_other = []
    nonhidden_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(key in name for key in ("embed", "head", "norm", "bias")):
            nonhidden_params.append(param)
        elif param.ndim >= 2:
            hidden_weights.append(param)
        else:
            hidden_other.append(param)

    if MuonWithAuxAdam is not None:
        groups = [
            dict(params=hidden_weights, use_muon=True, lr=lr_muon, weight_decay=weight_decay),
            dict(
                params=hidden_other + nonhidden_params,
                use_muon=False,
                lr=lr_adamw,
                betas=(0.9, 0.95),
                weight_decay=weight_decay,
            ),
        ]
        return MuonWithAuxAdam(groups)

    return torch.optim.AdamW(
        [
            {"params": hidden_weights, "lr": lr_muon, "weight_decay": weight_decay},
            {"params": hidden_other + nonhidden_params, "lr": lr_adamw, "weight_decay": weight_decay},
        ],
        betas=(0.9, 0.95),
    )


def build_adamw_optimizer(params: Iterable[torch.nn.Parameter], lr: float, weight_decay: float):
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
