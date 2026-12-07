"""Crop-Auswahl für den Eingabemodus ``input_mode=crop`` (reines numpy, kein torch).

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

Der Zufall hängt nur von (seed, size, Bildname) ab, NICHT von train_size. Dadurch behalten die
geschachtelten Trainingsmengen (15 ⊂ 25 ⊂ ...) für dasselbe Bild denselben Crop.
"""
from __future__ import annotations

import zlib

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


def extract_crop(img: np.ndarray, mask: np.ndarray, size: int, min_fg: float, name: str, seed: int = 0):
    """Schneidet aus (img, mask) einen Crop. img: float32 [H,W] (schon normalisiert), mask: bool/0-1 [H,W].

    Rückgabe: (img_crop, mask_crop, meta). Bilder, die in einer Richtung kleiner als size sind,
    werden unten/rechts mit dem Bildmittelwert (Maske: 0) aufgefüllt (meta['padded']=True).
    """
    mask = mask > 0
    h0, w0 = mask.shape
    padded = h0 < size or w0 < size
    if padded:
        ph, pw = max(0, size - h0), max(0, size - w0)
        img = np.pad(img, ((0, ph), (0, pw)), mode="constant", constant_values=float(img.mean()))
        mask = np.pad(mask, ((0, ph), (0, pw)), mode="constant", constant_values=False)
    img_fg = float(mask[:h0, :w0].mean())
    y, x, frac, fb = choose_crop(mask, size, min_fg, crop_rng(seed, size, name))
    meta = dict(y=y, x=x, size=size, orig_h=h0, orig_w=w0, fg_frac=frac, img_fg_frac=img_fg,
                fallback=bool(fb and img_fg > 0), padded=bool(padded))
    return img[y:y + size, x:x + size], mask[y:y + size, x:x + size].astype(np.float32), meta


def summarize_crops(metas: list[dict]) -> dict:
    """Kennzahlen über eine Liste von Crop-Metas (für W&B, split.json, results.json)."""
    n = len(metas)
    if n == 0:
        return {"n": 0}
    crop_fg = np.array([m["fg_frac"] for m in metas])
    img_fg = np.array([m["img_fg_frac"] for m in metas])
    empty_img = img_fg == 0
    empty_crop = crop_fg == 0
    return {
        "n": n,
        "n_empty_images": int(empty_img.sum()),                      # Originalmaske schon leer
        "n_empty_crops": int(empty_crop.sum()),
        "n_new_empty_crops": int((empty_crop & ~empty_img).sum()),   # durch das Cropping neu entstanden (sollte 0 sein)
        "n_below_thr_nonempty": int(sum(m["fallback"] for m in metas)),  # Fallback-Crops (< crop_min_fg, aber > 0)
        "n_padded": int(sum(m["padded"] for m in metas)),
        "crop_fg_mean": float(crop_fg.mean()),
        "crop_fg_median": float(np.median(crop_fg)),
        "crop_fg_min": float(crop_fg.min()),
        "image_fg_mean": float(img_fg.mean()),
    }


def format_crop_stats(s: dict) -> str:
    if not s.get("n"):
        return "n=0"
    return (f"n={s['n']} leer_original={s['n_empty_images']} leer_crop={s['n_empty_crops']} "
            f"neu_leer={s['n_new_empty_crops']} fallback={s['n_below_thr_nonempty']} gepaddet={s['n_padded']} "
            f"fg_crop(mean/med/min)={s['crop_fg_mean']:.3f}/{s['crop_fg_median']:.3f}/{s['crop_fg_min']:.3f} "
            f"fg_bild(mean)={s['image_fg_mean']:.3f}")
