"""Crop-Auswahl für die Eingabemodi ``input_mode=crop`` und ``crop_reflect`` (reines numpy, kein torch).

Idee: Pro Bild genau EIN Crop (size x size) aus dem Originalbild, ohne Resampling.
Der Crop wird so gewählt, dass er mindestens ``min_fg`` Vordergrund (Mitochondrien) enthält,
damit nicht viele leere EM-Crops entstehen.

Ablauf pro Bild:
  1. Kandidatenpositionen auf einem Raster (Schrittweite size//8, Randposition immer dabei).
  2. Mit einem Integralbild wird der Vordergrundanteil jedes Kandidaten berechnet.
  3. Gültig = Anteil >= min_fg. Unter den gültigen wird zufällig (aber deterministisch) gewählt.
  4. Gibt es keinen gültigen Kandidaten (Mitochondrien sehr klein): Kandidat mit maximalem Anteil
     (Gleichstand zufällig). Ein nicht-leeres Bild erzeugt so nie einen leeren Crop, solange
     irgendein Crop Vordergrund enthalten kann.
  5. Bilder mit leerer Originalmaske bleiben leer (wird nur gezählt/geloggt).

Zu kleine Bilder werden vor der Crop-Auswahl aufgefüllt:
  * ``pad_mode="mean"`` (bisheriges ``crop``): Bild mit Bildmittelwert, Maske mit 0.
  * ``pad_mode="reflect"`` (``crop_reflect``): Bild und Maske mit Reflection-Padding.

Der Zufall hängt nur von (seed, size, Bildname) ab, NICHT von train_size. Dadurch behalten die
geschachtelten Trainingsmengen (15 ⊂ 25 ⊂ ...) für dasselbe Bild denselben Crop.
"""
from __future__ import annotations

import zlib
from collections import Counter

import numpy as np


def crop_rng(seed: int, size: int, name: str) -> np.random.Generator:
    """Deterministischer RNG pro (seed, size, Bildname); unabhängig von train_size und Reihenfolge."""
    return np.random.default_rng(zlib.crc32(f"{seed}|{size}|{name}".encode()))


def _positions(length: int, size: int, stride: int) -> np.ndarray:
    """Startpositionen 0, stride, 2*stride, ... (nur solche mit start+size <= length) plus die Randposition."""
    last = length - size
    if last <= 0:
        return np.array([0])
    pos = np.arange(0, last + 1, stride)
    if pos[-1] != last:
        pos = np.append(pos, last)
    return pos


def _fg_fractions(mask: np.ndarray, size: int, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Vordergrundanteil für alle Kandidaten (len(ys) x len(xs)) über ein Integralbild."""
    ii = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
    y0, x0 = ys[:, None], xs[None, :]
    s = ii[y0 + size, x0 + size] - ii[y0, x0 + size] - ii[y0 + size, x0] + ii[y0, x0]
    return s / float(size * size)


def choose_crop(mask: np.ndarray, size: int, min_fg: float, rng: np.random.Generator,
                stride: int | None = None) -> tuple[int, int, float, bool]:
    """Wählt die linke obere Ecke (y, x) eines size x size Crops.

    Erwartet mask.shape >= (size, size) (kleinere Bilder werden vorher in extract_crop gepaddet).
    Rückgabe: (y, x, fg_frac, fallback). fallback=True, wenn kein Kandidat min_fg erreicht hat.
    """
    h, w = mask.shape
    if h < size or w < size:
        raise ValueError(f"mask {mask.shape} kleiner als size={size}")
    stride = max(1, stride or size // 8)
    ys, xs = _positions(h, size, stride), _positions(w, size, stride)
    frac = _fg_fractions(mask, size, ys, xs)
    valid = np.argwhere(frac >= min_fg)
    fallback = len(valid) == 0
    if fallback:
        valid = np.argwhere(frac >= frac.max())
    iy, ix = valid[int(rng.integers(len(valid)))]
    return int(ys[iy]), int(xs[ix]), float(frac[iy, ix]), bool(fallback)


def extract_crop(img: np.ndarray, mask: np.ndarray, size: int, min_fg: float, name: str, seed: int = 0,
                 pad_mode: str = "mean"):
    """Schneidet aus (img, mask) einen Crop. img: float32 [H,W] (schon normalisiert), mask: bool/0-1 [H,W].

    pad_mode="mean": Bild unten/rechts mit Bildmittelwert, Maske mit 0 (bisheriges crop).
    pad_mode="reflect": Bild und Maske unten/rechts mit Reflection-Padding (crop_reflect).

    Rückgabe: (img_crop, mask_crop, meta). ``meta['padded']`` ist True, wenn das Originalbild
    kleiner als der Crop war; ``pad_h``/``pad_w`` geben die Padding-Breite an.
    """
    if pad_mode not in ("mean", "reflect"):
        raise ValueError(f"pad_mode muss 'mean' oder 'reflect' sein, nicht {pad_mode!r}")
    mask = mask > 0
    h0, w0 = mask.shape
    pad_h, pad_w = max(0, size - h0), max(0, size - w0)
    padded = pad_h > 0 or pad_w > 0
    if padded:
        pad_width = ((0, pad_h), (0, pad_w))
        if pad_mode == "mean":
            img = np.pad(img, pad_width, mode="constant", constant_values=float(img.mean()))
            mask = np.pad(mask, pad_width, mode="constant", constant_values=False)
        else:
            img = np.pad(img, pad_width, mode="reflect")
            mask = np.pad(mask, pad_width, mode="reflect")
    img_fg = float(mask[:h0, :w0].mean())
    y, x, frac, fb = choose_crop(mask, size, min_fg, crop_rng(seed, size, name))
    meta = dict(y=y, x=x, size=size, orig_h=h0, orig_w=w0, fg_frac=frac, img_fg_frac=img_fg,
                fallback=bool(fb and img_fg > 0), padded=bool(padded),
                pad_h=int(pad_h), pad_w=int(pad_w), pad_mode=pad_mode,
                is_large=bool(h0 >= size and w0 >= size))
    return img[y:y + size, x:x + size], mask[y:y + size, x:x + size].astype(np.float32), meta


def summarize_crops(metas: list[dict]) -> dict:
    """Kennzahlen über eine Liste von Crop-Metas (für W&B, split.json, results.json)."""
    n = len(metas)
    if n == 0:
        return {"n": 0}
    crop_fg = np.array([m["fg_frac"] for m in metas])
    img_fg = np.array([m["img_fg_frac"] for m in metas])
    orig_h = np.array([m["orig_h"] for m in metas])
    orig_w = np.array([m["orig_w"] for m in metas])
    pad_h = np.array([m.get("pad_h", 0) for m in metas])
    pad_w = np.array([m.get("pad_w", 0) for m in metas])
    pad_pixels = orig_h * pad_w + orig_w * pad_h + pad_h * pad_w
    empty_img = img_fg == 0
    empty_crop = crop_fg == 0
    return {
        "n": n,
        "n_empty_images": int(empty_img.sum()),                      # Originalmaske schon leer
        "n_empty_crops": int(empty_crop.sum()),
        "n_new_empty_crops": int((empty_crop & ~empty_img).sum()),   # durch das Cropping neu entstanden (sollte 0 sein)
        "n_below_thr_nonempty": int(sum(m["fallback"] for m in metas)),  # Fallback-Crops (< crop_min_fg, aber > 0)
        "n_large": int(sum(1 for m in metas if m.get("is_large", False))),
        "n_small": int(sum(1 for m in metas if not m.get("is_large", False))),
        "n_padded": int(sum(m["padded"] for m in metas)),
        "n_padded_h": int((pad_h > 0).sum()),
        "n_padded_w": int((pad_w > 0).sum()),
        "n_padded_both": int(((pad_h > 0) & (pad_w > 0)).sum()),
        "orig_h_min": int(orig_h.min()),
        "orig_h_median": float(np.median(orig_h)),
        "orig_h_max": int(orig_h.max()),
        "orig_w_min": int(orig_w.min()),
        "orig_w_median": float(np.median(orig_w)),
        "orig_w_max": int(orig_w.max()),
        "pad_h_max": int(pad_h.max()),
        "pad_w_max": int(pad_w.max()),
        "pad_pixels_mean": float(pad_pixels.mean()),
        "pad_pixels_max": int(pad_pixels.max()),
        "pad_mode_counts": dict(sorted(Counter(m.get("pad_mode", "") for m in metas).items())),
        "image_size_counts": dict(sorted(Counter(f"{h}x{w}" for h, w in zip(orig_h, orig_w)).items())),
        "crop_fg_mean": float(crop_fg.mean()),
        "crop_fg_median": float(np.median(crop_fg)),
        "crop_fg_min": float(crop_fg.min()),
        "image_fg_mean": float(img_fg.mean()),
    }


def format_crop_stats(s: dict) -> str:
    if not s.get("n"):
        return "n=0"
    return (f"n={s['n']} groß={s.get('n_large', 0)} klein={s.get('n_small', 0)} "
            f"leer_original={s['n_empty_images']} leer_crop={s['n_empty_crops']} "
            f"neu_leer={s['n_new_empty_crops']} fallback={s['n_below_thr_nonempty']} "
            f"gepaddet={s['n_padded']} (h={s.get('n_padded_h', 0)}, w={s.get('n_padded_w', 0)}) "
            f"fg_crop(mean/med/min)={s['crop_fg_mean']:.3f}/{s['crop_fg_median']:.3f}/{s['crop_fg_min']:.3f} "
            f"fg_bild(mean)={s['image_fg_mean']:.3f}")
