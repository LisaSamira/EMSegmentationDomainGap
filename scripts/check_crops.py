"""Prüft die Crop-Auswahl (input_mode=crop/crop_reflect) VOR dem Training, ohne torch/GPU.

Pro Datensatz und Crop-Größe: wie viele Crops erreichen die Schwelle (crop_min_fg), wie viele fallen auf den
Fallback zurück, wie viele Crops sind leer (nur weil schon die Originalmaske leer war?), wie viele Bilder sind
kleiner als der Crop (werden gepaddet) und wie groß die Bilder sind. Dazu Min/Median der Bildgrößen und die
Verteilung der Originalgrößen.

Beispiele (im Container, Repo-Ordner):
    python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 Wei2020_MitoEM-R Wei2020_MitoEM-H
    python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 --sizes 224 --min_fg 0.1 --previews 8
    python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 --max_images 0     # alle Bilder (langsam)
    python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 --sizes 448 --pad_mode reflect

Ausgabe: Tabelle auf der Konsole + <preview_dir>/crop_check/crop_check.csv (+ PNG-Overlays mit --previews N).
Die CSV wird bei jedem Lauf aktualisiert: gleiche Kombination (dataset, size, min_fg, pad_mode) wird ersetzt,
alle anderen Zeilen bleiben erhalten.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.data.crops import extract_crop, summarize_crops  # noqa: E402
from src.data.pairs import discover_pairs  # noqa: E402
from src.data.tiff_io import load_tiff  # noqa: E402


def to_float01(a: np.ndarray) -> np.ndarray:
    """Identisch zu src.data.dataset._to_float01 (hier dupliziert, damit das Skript ohne torch läuft)."""
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def save_overlay(img, msk, y, x, size, out: Path) -> None:
    from PIL import Image
    rgb = np.stack([img] * 3, -1)
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    m = msk > 0
    rgb[m] = (0.5 * rgb[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    rgb[y:y + 3, x:x + size] = rgb[y + size - 3:y + size, x:x + size] = (0, 255, 0)
    rgb[y:y + size, x:x + 3] = rgb[y:y + size, x + size - 3:x + size] = (0, 255, 0)
    Image.fromarray(rgb).save(out)


def _row_key(r: dict) -> tuple:
    return (str(r.get("dataset", "")), str(r.get("size", "")),
            str(r.get("min_fg", "")), str(r.get("pad_mode", "")))


def update_csv(csv_path: Path, rows: list[dict]) -> tuple[int, int, int]:
    """Aktualisiert crop_check.csv: gleiche (dataset,size,min_fg,pad_mode) ersetzen, Rest behalten."""
    existing_rows, fieldnames = [], []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)
            fieldnames = list(reader.fieldnames or [])
    new_keys = {_row_key(r) for r in rows}
    merged = [r for r in existing_rows if _row_key(r) not in new_keys] + rows
    merged.sort(key=lambda r: (str(r.get("dataset", "")), int(r.get("size", 0)),
                              str(r.get("pad_mode", "")), str(r.get("min_fg", ""))))
    for r in merged:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(merged)
    return len(merged), len(rows), len(merged) - len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=str(paths.data_root()),
                    help="Default: $DATA_ROOT bzw. <Workspace>/data/EMPIAR-11037/cem_mitolab (siehe src/paths.py)")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 224, 448])
    ap.add_argument("--min_fg", type=float, default=0.05)
    ap.add_argument("--pad_mode", choices=("mean", "reflect"), default="reflect",
                    help="Padding für zu kleine Bilder: reflect (neu) oder mean (alt)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_images", type=int, default=500, help="Zufallsstichprobe pro Datensatz; 0 = alle")
    ap.add_argument("--previews", type=int, default=0, help="Anzahl PNG-Overlays pro Datensatz und Größe")
    a = ap.parse_args()

    root = paths.collection_root(a.data_root)
    out_dir = paths.preview_dir() / "crop_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in a.datasets:
        pairs = discover_pairs(root, ds)
        if a.max_images and len(pairs) > a.max_images:
            pairs = random.Random(a.seed).sample(pairs, a.max_images)
        loaded = []
        for p in pairs:
            img, msk = to_float01(load_tiff(p.image)), load_tiff(p.mask) > 0
            loaded.append((p.name, img, msk))
        hs = np.array([m.shape[0] for _, _, m in loaded])
        ws = np.array([m.shape[1] for _, _, m in loaded])
        size_counts = dict(sorted(Counter(f"{h}x{w}" for h, w in zip(hs, ws)).items()))
        print(f"\n=== {ds}: {len(loaded)} Bilder | H min/med/max = {hs.min()}/{int(np.median(hs))}/{hs.max()} "
              f"| W min/med/max = {ws.min()}/{int(np.median(ws))}/{ws.max()}")
        print(f"  Größenverteilung: {size_counts}")
        for size in a.sizes:
            metas, shown = [], 0
            for name, img, msk in loaded:
                ic, mc, meta = extract_crop(img, msk, size, a.min_fg, name, a.seed, pad_mode=a.pad_mode)
                metas.append(meta)
                if shown < a.previews and meta["img_fg_frac"] > 0:
                    ph, pw = max(0, size - img.shape[0]), max(0, size - img.shape[1])
                    if a.pad_mode == "reflect":
                        img_p = np.pad(img, ((0, ph), (0, pw)), mode="reflect")
                        msk_p = np.pad(msk, ((0, ph), (0, pw)), mode="reflect")
                    else:
                        img_p = np.pad(img, ((0, ph), (0, pw)), mode="constant", constant_values=float(img.mean()))
                        msk_p = np.pad(msk, ((0, ph), (0, pw)), mode="constant", constant_values=False)
                    save_overlay(img_p, msk_p, meta["y"], meta["x"], size,
                                  out_dir / f"{ds}_s{size}_{Path(name).stem}.png")
                    shown += 1
            st = summarize_crops(metas)
            n_small = int(((hs < size) | (ws < size)).sum())
            print(f"  size={size:3d}: >=thr: {st['n'] - st['n_below_thr_nonempty'] - st['n_empty_images']:4d} | "
                  f"fallback: {st['n_below_thr_nonempty']:3d} | leer(Original): {st['n_empty_images']:3d} | "
                  f"NEU leer: {st['n_new_empty_crops']:3d} | groß: {st['n_large']:3d} | klein: {st['n_small']:3d} | "
                  f"gepaddet: {st['n_padded']:3d} (h={st['n_padded_h']}, w={st['n_padded_w']}) | "
                  f"pad_max h/w: {st['pad_h_max']}/{st['pad_w_max']} | "
                  f"fg_crop mean/med/min: {st['crop_fg_mean']:.3f}/{st['crop_fg_median']:.3f}/{st['crop_fg_min']:.3f} "
                  f"| fg_bild mean: {st['image_fg_mean']:.3f}")
            rows.append({"dataset": ds, "size": size, "min_fg": a.min_fg, "pad_mode": a.pad_mode,
                         "n_small_images": n_small, "img_h_min": int(hs.min()), "img_w_min": int(ws.min()),
                         **st})
    csv_path = out_dir / "crop_check.csv"
    n_total, n_new, n_kept = update_csv(csv_path, rows)
    print(f"\nCSV: {csv_path} ({n_total} Zeilen; {n_new} neu/aktualisiert, "
          f"{n_kept} bestehende behalten)"
          + (f"\nPNGs: {out_dir}" if a.previews else ""))


if __name__ == "__main__":
    main()
