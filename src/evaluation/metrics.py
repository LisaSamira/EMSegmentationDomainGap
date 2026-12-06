"""Evaluation (Foreground-IoU, Dice). Wiederverwendbar für Cross-Dataset-Tests."""
from __future__ import annotations

import torch

from src.utils import Timer


@torch.no_grad()
def evaluate(model, loader, device, criterion, threshold=0.5, amp=True) -> dict:
    """Foreground-IoU & Dice. Primär: Mikro-Mittel über alle Pixel des Datensatzes;
    zusätzlich: Mittel über Einzelbilder (leere GT+Pred zählt als 1.0). Wiederverwendbar für Cross-Dataset-Tests."""
    model.eval()
    tp = fp = fn = 0
    loss_sum, n = 0.0, 0
    per_iou, per_dice = [], []
    with Timer(device) as t:
        for b in loader:
            x = b["image"].to(device, non_blocking=True)
            y = b["mask"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                logits = model(x)
            logits = logits.float()
            loss_sum += criterion(logits, y).item() * x.size(0)
            n += x.size(0)
            pred, tgt = logits.sigmoid() > threshold, y > 0.5
            d = (1, 2, 3)
            tp_i, fp_i, fn_i = (pred & tgt).sum(d), (pred & ~tgt).sum(d), (~pred & tgt).sum(d)
            tp += tp_i.sum().item(); fp += fp_i.sum().item(); fn += fn_i.sum().item()
            union = tp_i + fp_i + fn_i
            den = 2 * tp_i + fp_i + fn_i
            per_iou.append(torch.where(union == 0, torch.ones_like(union, dtype=torch.float),
                                       tp_i / union.clamp(min=1)).cpu())
            per_dice.append(torch.where(den == 0, torch.ones_like(den, dtype=torch.float),
                                        2 * tp_i / den.clamp(min=1)).cpu())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return dict(iou=iou, dice=dice, iou_img=torch.cat(per_iou).mean().item(),
                dice_img=torch.cat(per_dice).mean().item(), loss=loss_sum / max(n, 1),
                time_s=t.elapsed, n_images=n, ms_per_image=1000 * t.elapsed / max(n, 1))
