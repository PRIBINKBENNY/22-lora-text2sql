"""LoRA from scratch (Hu et al., 2021).

A frozen Linear W gets a trainable low-rank update:  y = W x + (alpha / r) * B (A x),  with A: r x in, B: out x r.
B starts at zero, so the adapted model is exactly the base model at step 0. After training, B A can be folded into W
("merge"), so inference costs nothing extra.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.05):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        return y + (self.drop(x) @ self.A.T @ self.B.T) * self.scale

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += (self.B @ self.A) * self.scale
            self.merged = True


def inject(model: nn.Module, targets=("q_proj", "v_proj"), r: int = 8, alpha: float = 16, dropout: float = 0.05) -> list[str]:
    """Freeze the whole model, then wrap every Linear whose name ends in one of `targets`."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and cname in targets:
                setattr(mod, cname, LoRALinear(child, r, alpha, dropout))
                wrapped.append(f"{name}.{cname}")
    return wrapped


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


def load_lora(model: nn.Module, state: dict[str, torch.Tensor]):
    missing = set(state) - set(model.state_dict())
    if missing:
        raise KeyError(f"adapter keys not in model: {sorted(missing)[:3]}")
    model.load_state_dict(state, strict=False)


def merge_all(model: nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
            n += 1
    return n


def count_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
