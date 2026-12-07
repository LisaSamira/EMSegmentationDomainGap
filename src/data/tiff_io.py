"""TIFF-Hilfsfunktionen (früher dreifach kopiert in dataset.py, preview.py, dataset_analysis.py)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np


TIFF_EXTS = (".tif", ".tiff")


def natural_sort_key(s: str) -> tuple[list[tuple[int, int | str]], str]:
    """Zerlegt einen String für 'Natural Sorting' (z. B. heart_image2 vor heart_image10).

    Verhindert Typ-Konflikte (str vs. int in Python 3) durch getypte 2-Tupel:
    (0, str_lower) für Text, (1, int_val) für Zahlenblöcke.
    Garantiert deterministisches, stabiles Sortieren über heterogene Benennungsschemata
    (LOC-Tags, ROI-Tags, unpadded Slice-Nummern, Hashes).
    """
    tokens = re.split(r"(\d+)", s)
    key: list[tuple[int, int | str]] = []
    for t in tokens:
        if not t:
            continue
        if t.isdigit():
            key.append((1, int(t)))
        else:
            key.append((0, t.lower()))
    return (key, s)


def tiff_shape(path: Path) -> tuple[int, int]:
    """Liest nur die 2D-Form (H, W) einer TIFF-Datei, ohne die Pixeldaten zu laden."""
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            shape = tuple(tf.pages[0].shape)
    except ImportError:
        from PIL import Image
        with Image.open(str(path)) as im:
            shape = (im.height, im.width)
    if len(shape) == 3:
        shape = shape[:2] if shape[-1] in (2, 3, 4) else shape[1:]
    if len(shape) != 2:
        raise ValueError(f"{path}: unerwartete Dimensionen {shape}")
    return int(shape[0]), int(shape[1])


def load_tiff(path: Path) -> np.ndarray:
    try:
        import tifffile
        a = np.squeeze(tifffile.imread(str(path)))
    except ImportError:
        from PIL import Image
        a = np.array(Image.open(str(path)))
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (2, 3, 4) else a[0]
    if a.ndim != 2:
        raise ValueError(f"{path}: unerwartete Dimensionen {a.shape}")
    return a
