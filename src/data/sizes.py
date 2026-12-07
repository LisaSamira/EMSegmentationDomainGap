"""Bildgrößen-Auswahl und -Statistik für den Modus ``input_mode=crop_reflect``.

Strategie:
  * Bevorzuge Bilder, die bereits mindestens ``img_size`` in H und W haben.
  * Reicht deren Anzahl nicht für den benötigten Split (train+val+test), nimm alle
    Bilder (große + kleine) und reflection-paddiere die kleinen später im Crop.
  * Alles wird detailliert als Statistik zurückgegeben, damit später auswertbar
    ist, ob Reflection-Padding einen Unterschied gemacht hat.
"""
from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.data.pairs import Pair
from src.data.tiff_io import tiff_shape


@dataclass
class SizeSelection:
    pairs: list[Pair]
    sizes: dict[str, tuple[int, int]]
    stats: dict


def _size_counts(sizes: dict[str, tuple[int, int]], names: set[str] | None = None) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for name, (h, w) in sizes.items():
        if names is None or name in names:
            counts[f"{h}x{w}"] += 1
    return dict(sorted(counts.items()))


def select_pairs_by_size(
    pairs: list[Pair],
    img_size: int,
    required_total: int,
    prefer_large: bool = True,
    shape_fn: Callable[[Path], tuple[int, int]] = tiff_shape,
) -> SizeSelection:
    """Wählt das Bild-Pool für crop_reflect aus.

    ``required_total`` ist die Anzahl, die für den geplanten Split gebraucht wird
    (typischerweise train_size + val_size + test_size). Sind genug große Bilder
    vorhanden, werden nur diese verwendet; sonst werden alle Bilder genommen und die
    kleinen später reflection-padded.
    """
    sizes: dict[str, tuple[int, int]] = {}
    large: list[Pair] = []
    small: list[Pair] = []
    for p in pairs:
        h, w = shape_fn(p.image)
        h, w = int(h), int(w)
        sizes[p.name] = (h, w)
        if h >= img_size and w >= img_size:
            large.append(p)
        else:
            small.append(p)

    if prefer_large and len(large) >= required_total:
        selected = large
        reason = "large_only"
    else:
        selected = list(pairs)
        reason = "include_small" if prefer_large else "prefer_large_disabled"

    selected_names = {p.name for p in selected}
    large_names = {p.name for p in large}
    n_selected = len(selected)
    n_padded_selected = sum(
        1 for p in selected
        if sizes[p.name][0] < img_size or sizes[p.name][1] < img_size
    )
    stats = {
        "img_size": int(img_size),
        "required_total": int(required_total),
        "prefer_large": bool(prefer_large),
        "selection_reason": reason,
        "n_available": len(pairs),
        "n_large_available": len(large),
        "n_small_available": len(small),
        "n_selected": n_selected,
        "n_large_selected": sum(1 for n in selected_names if n in large_names),
        "n_small_selected": n_selected - sum(1 for n in selected_names if n in large_names),
        "n_padded_selected": n_padded_selected,
        "padded_fraction_selected": round(n_padded_selected / n_selected, 4) if n_selected else 0.0,
        "image_size_counts_available": _size_counts(sizes),
        "image_size_counts_selected": _size_counts(sizes, selected_names),
    }
    return SizeSelection(pairs=selected, sizes=sizes, stats=stats)


def summarize_sizes(pairs: list[Pair], sizes: dict[str, tuple[int, int]], img_size: int) -> dict:
    """Detaillierte Größen-/Padding-Statistik für einen Split."""
    rows = []
    for p in pairs:
        h, w = sizes[p.name]
        pad_h, pad_w = max(0, img_size - h), max(0, img_size - w)
        rows.append((h, w, pad_h, pad_w))
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hs = [r[0] for r in rows]
    ws = [r[1] for r in rows]
    pad_hs = [r[2] for r in rows]
    pad_ws = [r[3] for r in rows]
    pad_pixels = [ph * w + pw * h + ph * pw for h, w, ph, pw in rows]
    n_padded = sum(1 for ph, pw in zip(pad_hs, pad_ws) if ph > 0 or pw > 0)
    return {
        "n": n,
        "n_large": sum(1 for h, w in zip(hs, ws) if h >= img_size and w >= img_size),
        "n_small": sum(1 for h, w in zip(hs, ws) if h < img_size or w < img_size),
        "n_padded": n_padded,
        "n_padded_h": sum(1 for ph in pad_hs if ph > 0),
        "n_padded_w": sum(1 for pw in pad_ws if pw > 0),
        "n_padded_both": sum(1 for ph, pw in zip(pad_hs, pad_ws) if ph > 0 and pw > 0),
        "orig_h_min": int(min(hs)),
        "orig_h_median": float(statistics.median(hs)),
        "orig_h_max": int(max(hs)),
        "orig_w_min": int(min(ws)),
        "orig_w_median": float(statistics.median(ws)),
        "orig_w_max": int(max(ws)),
        "pad_h_max": int(max(pad_hs)),
        "pad_w_max": int(max(pad_ws)),
        "pad_pixels_mean": round(statistics.fmean(pad_pixels), 2),
        "pad_pixels_max": int(max(pad_pixels)),
        "padded_fraction": round(n_padded / n, 4),
        "image_size_counts": _size_counts({p.name: sizes[p.name] for p in pairs}),
    }


def size_rows(pairs: list[Pair], sizes: dict[str, tuple[int, int]], img_size: int,
               split: str) -> list[dict]:
    """Eine Zeile pro Bild für split.json/results.json und die W&B-Tabelle."""
    rows = []
    for p in pairs:
        h, w = sizes[p.name]
        pad_h, pad_w = max(0, img_size - h), max(0, img_size - w)
        rows.append({
            "split": split,
            "image": p.name,
            "orig_h": int(h),
            "orig_w": int(w),
            "is_large": bool(h >= img_size and w >= img_size),
            "padded": bool(pad_h > 0 or pad_w > 0),
            "pad_h": int(pad_h),
            "pad_w": int(pad_w),
        })
    return rows
