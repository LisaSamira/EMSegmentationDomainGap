"""Loss und LR-Schedule."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, eps: float = 1.0):
        super().__init__()
        self.w, self.eps = dice_weight, eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        if self.w == 0:
            return bce
        p = torch.sigmoid(logits)
        inter = (p * target).sum((1, 2, 3))
        dice = (2 * inter + self.eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + self.eps)
        return bce + self.w * (1 - dice).mean()


def make_scheduler(opt, total_steps: int, warmup_steps: int):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)
