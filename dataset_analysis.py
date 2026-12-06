"""Vollständige Analyse eines oder aller CEM-MitoLab-Datensätze.

Beispiele:
    # Einen Datensatz analysieren:
    python dataset_analysis.py --data_root /pfad/cem_mitolab --dataset Bleck2018_SoleusBV2

    # Alle Sub-Datensätze analysieren + Vergleich:
    python dataset_analysis.py --data_root /pfad/cem_mitolab --all

    # Nur den Vergleich aus bereits vorhandenen Analysen neu bauen:
    python dataset_analysis.py --compare_only --out_dir dataset_analysis

    # Schnelltest mit den ersten 50 Bildern:
    python dataset_analysis.py --data_root /pfad/cem_mitolab --dataset Bleck2018_SoleusBV2 \
        --max_images 50 --num_workers 8

Ausgaben pro Datensatz in <out_dir>/<dataset>/:
    per_image.csv        # eine Zeile pro Bild (Fläche, Instanzen, LOC, ROI, ...)
    per_loc.csv          # Zusammenfassung pro LOC
    per_roi.csv          # Zusammenfassung pro ROI
    area_histogram.csv   # Verteilung der Mitochondrienfläche (exakter 0-Bin + 5-%-Bins)
    area_histogram.png   # dieselbe Verteilung als Bild
    summary.json         # alle Kennzahlen maschinenlesbar
    summary.txt          # lesbare Zusammenfassung

Vergleich aller Datensätze in <out_dir>/comparison/:
    dataset_summary.csv          # eine Zeile pro Datensatz
    area_cutoffs_counts.csv      # Bilder mit Fläche > Cut-off (absolute Zahlen)
    area_cutoffs_percent.csv     # dieselben Zahlen als Prozent
    area_bins.csv                # Bilder pro exaktem 0-Bin + 5-%-Flächenbin
    image_sizes.csv              # Bildgrößen pro Datensatz
    image_size_totals.csv        # Bildgrößen über alle Datensätze
    selection_candidates.csv     # Top 25 nur mit >=25 nicht-leeren Bildern (15/5/5)
    selection_candidates_all.csv  # Top 25 über alle Datensätze
    comparison.txt               # lesbare Zusammenfassung
    *.png                        # visuelle Vergleiche
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # Plots werden dann übersprungen
    Image = ImageDraw = ImageFont = None

TIFF_EXTS = (".tif", ".tiff")
DEFAULT_CUTOFFS = [0.0, 1.0, 5.0, 10.0, 20.0, 30.0, 50.0]
AREA_BINS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 100.0]
AREA_BIN_LABELS = ["0"] + [f"{AREA_BINS[i]:g}-{AREA_BINS[i + 1]:g}" for i in range(len(AREA_BINS) - 1)]

PER_IMAGE_FIELDS = [
    "dataset", "image", "mask", "status", "error",
    "image_width", "image_height", "mask_width", "mask_height",
    "fg_pixels", "total_pixels", "area_percent",
    "n_instances", "mask_max", "mask_is_binary",
    "instance_area_px_min", "instance_area_px_median",
    "instance_area_px_mean", "instance_area_px_max",
    "roi", "loc", "slice",
]

DATASET_FIELDS = [
    "rank", "dataset", "dim", "selection_score",
    "n_images", "n_ok", "n_nonempty", "n_missing_mask", "n_errors",
    "n_empty", "pct_empty",
    "area_mean", "area_std", "area_median", "area_p05", "area_p95", "area_min", "area_max",
    "n_instances_total", "n_instances_median",
    "n_locs", "n_rois", "n_image_sizes", "mean_images_per_loc",
    "enough_for_15_5_5", "enough_for_25_25_25", "enough_for_100_25_25",
    "enough_for_200_25_25", "enough_for_400_25_25",
    "image_sizes",
]


# --------------------------------------------------------------------------- #
# Einlesen
# --------------------------------------------------------------------------- #
def natural_sort_key(s: str) -> tuple[list[tuple[int, int | str]], str]:
    tokens = re.split(r"(\d+)", s)
    key: list[tuple[int, int | str]] = []
    for t in tokens:
        if not t:
            continue
        key.append((1, int(t)) if t.isdigit() else (0, t.lower()))
    return (key, s)


def load_tiff(path: Path) -> np.ndarray:
    try:
        import tifffile
        a = np.squeeze(tifffile.imread(str(path)))
    except ImportError:
        from PIL import Image as PILImage
        a = np.array(PILImage.open(str(path)))
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (2, 3, 4) else a[0]
    if a.ndim != 2:
        raise ValueError(f"{path}: unerwartete Dimensionen {a.shape}")
    return a


def parse_meta(name: str) -> dict:
    """Zieht ROI, LOC und Slice aus dem Dateinamen."""
    roi = re.search(r"ROI-(.+?)-LOC-", name)
    loc = re.search(r"LOC-(\d+)", name)
    sl = re.search(r"LOC-\d+_(\d+)", name)
    return {
        "roi": roi.group(1) if roi else "",
        "loc": loc.group(1) if loc else "",
        "slice": int(sl.group(1)) if sl else None,
    }


def parse_dim(name: str) -> str:
    m = re.search(r"_(2D|3D)(?:_|$)", name)
    return m.group(1) if m else ""


def list_datasets(root: Path) -> list[str]:
    return sorted(
        [d.name for d in root.iterdir()
         if d.is_dir() and (d / "images").is_dir() and (d / "masks").is_dir()],
        key=natural_sort_key,
    )


def discover_tasks(root: Path, dataset: str, max_images: int = 0) -> list[tuple]:
    img_dir, mask_dir = root / dataset / "images", root / dataset / "masks"
    imgs = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in TIFF_EXTS],
        key=lambda p: natural_sort_key(p.name),
    )
    if max_images and max_images > 0:
        imgs = imgs[:max_images]
    tasks = []
    for img in imgs:
        mask = mask_dir / img.name
        tasks.append((dataset, img, mask if mask.exists() else None))
    return tasks


# --------------------------------------------------------------------------- #
# Analyse eines Bildes
# --------------------------------------------------------------------------- #
def analyze_one(task: tuple) -> dict:
    dataset, img_path, mask_path = task
    meta = parse_meta(img_path.name)
    row = {
        "dataset": dataset, "image": img_path.name,
        "mask": mask_path.name if mask_path else "",
        "status": "ok", "error": "",
        "image_width": None, "image_height": None,
        "mask_width": None, "mask_height": None,
        "fg_pixels": None, "total_pixels": None, "area_percent": None,
        "n_instances": None, "mask_max": None, "mask_is_binary": None,
        "instance_area_px_min": None, "instance_area_px_median": None,
        "instance_area_px_mean": None, "instance_area_px_max": None,
        "roi": meta["roi"], "loc": meta["loc"], "slice": meta["slice"],
        "_instance_areas": [],
    }
    if mask_path is None:
        row["status"] = "missing_mask"
        return row
    try:
        img = load_tiff(img_path)
        mask = load_tiff(mask_path)
    except Exception as e:  # beschädigte Datei o. Ä.
        row["status"] = "error"
        row["error"] = str(e)
        return row

    row["image_width"], row["image_height"] = int(img.shape[1]), int(img.shape[0])
    row["mask_width"], row["mask_height"] = int(mask.shape[1]), int(mask.shape[0])

    fg = int((mask > 0).sum())
    total = int(mask.size)
    row["fg_pixels"] = fg
    row["total_pixels"] = total
    row["area_percent"] = round(100.0 * fg / total, 4) if total else 0.0

    mask_max = int(mask.max()) if mask.size else 0
    row["mask_max"] = mask_max
    row["mask_is_binary"] = mask_max <= 1

    if mask_max > 1:  # Instanz-Labels 1..N
        labels = np.unique(mask)
        n_inst = int(len(labels) - (1 if labels[0] == 0 else 0))
        areas = np.bincount(mask.ravel().astype(np.int64))[1:]
        areas = areas[areas > 0]
    else:             # binäre Maske: eine Instanz, falls Vordergrund
        n_inst = int(fg > 0)
        areas = np.array([fg], dtype=np.int64) if fg > 0 else np.array([], dtype=np.int64)

    row["n_instances"] = n_inst
    if len(areas):
        row["instance_area_px_min"] = int(areas.min())
        row["instance_area_px_median"] = float(np.median(areas))
        row["instance_area_px_mean"] = float(areas.mean())
        row["instance_area_px_max"] = int(areas.max())
        row["_instance_areas"] = [int(a) for a in areas]
    return row


# --------------------------------------------------------------------------- #
# Statistik
# --------------------------------------------------------------------------- #
def _stats(values: list) -> dict:
    vals = sorted(float(v) for v in values if v is not None)
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None,
                "p05": None, "p25": None, "median": None, "p75": None, "p95": None, "max": None}

    def pct(p: float) -> float:
        if n == 1:
            return vals[0]
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

    return {
        "n": n,
        "mean": round(statistics.fmean(vals), 4),
        "std": round(statistics.pstdev(vals), 4) if n > 1 else 0.0,
        "min": round(vals[0], 4),
        "p05": round(pct(0.05), 4),
        "p25": round(pct(0.25), 4),
        "median": round(pct(0.5), 4),
        "p75": round(pct(0.75), 4),
        "p95": round(pct(0.95), 4),
        "max": round(vals[-1], 4),
    }


def group_summary(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        areas = [r["area_percent"] for r in rs]
        out[g] = {
            "n_images": len(rs),
            "n_empty": sum(1 for a in areas if a == 0),
            "area_percent_mean": round(statistics.fmean(areas), 4) if areas else 0.0,
            "area_percent_median": round(statistics.median(areas), 4) if areas else 0.0,
            "n_instances_total": sum(r["n_instances"] for r in rs),
        }
    return out


def summarize(rows: list[dict], tiny_area: float, large_area: float) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    areas = [r["area_percent"] for r in ok]
    nonempty = [a for a in areas if a > 0]
    inst_counts = [r["n_instances"] for r in ok]
    inst_areas = [a for r in ok for a in r["_instance_areas"]]

    return {
        "n_images": len(rows),
        "n_ok": len(ok),
        "n_missing_mask": sum(1 for r in rows if r["status"] == "missing_mask"),
        "n_errors": sum(1 for r in rows if r["status"] == "error"),
        "n_empty_masks": sum(1 for a in areas if a == 0),
        "pct_empty_masks": round(100.0 * sum(1 for a in areas if a == 0) / len(ok), 4) if ok else 0.0,
        "n_tiny_masks": sum(1 for a in areas if 0 < a < tiny_area),
        "n_large_masks": sum(1 for a in areas if a > large_area),
        "tiny_area_threshold": tiny_area,
        "large_area_threshold": large_area,
        "area_percent": _stats(areas),
        "area_percent_nonempty": _stats(nonempty),
        "n_instances_total": sum(inst_counts),
        "n_zero_instance_images": sum(1 for n in inst_counts if n == 0),
        "n_instances": _stats(inst_counts),
        "instance_area_px": _stats(inst_areas),
        "mask_is_binary_count": sum(1 for r in ok if r["mask_is_binary"]),
        "image_size_counts": dict(Counter(f"{r['image_width']}x{r['image_height']}" for r in ok)),
        "mask_size_counts": dict(Counter(f"{r['mask_width']}x{r['mask_height']}" for r in ok)),
        "per_loc": group_summary(ok, "loc"),
        "per_roi": group_summary(ok, "roi"),
    }


# --------------------------------------------------------------------------- #
# Ausgabe pro Datensatz
# --------------------------------------------------------------------------- #
def write_per_image(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PER_IMAGE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_group_csv(path: Path, groups: dict, key_name: str):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([key_name, "n_images", "n_empty", "area_percent_mean",
                         "area_percent_median", "n_instances_total"])
        for g, s in groups.items():
            writer.writerow([g, s["n_images"], s["n_empty"], s["area_percent_mean"],
                             s["area_percent_median"], s["n_instances_total"]])


def area_bin_counts(areas: list[float]) -> list[int]:
    counts = [0] * len(AREA_BIN_LABELS)
    for a in areas:
        if a == 0:
            counts[0] += 1
        else:
            idx = bisect.bisect_right(AREA_BINS, a)
            counts[min(max(idx, 1), len(counts) - 1)] += 1
    return counts


def write_area_bins(path: Path, areas: list[float]):
    counts = area_bin_counts(areas)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bin_label", "count"])
        for label, c in zip(AREA_BIN_LABELS, counts):
            writer.writerow([label, c])


def write_summary_txt(path: Path, s: dict):
    a = s["area_percent"]
    an = s["area_percent_nonempty"]
    inst = s["n_instances"]
    ia = s["instance_area_px"]

    def fmt(d: dict, key: str) -> str:
        v = d.get(key)
        return "–" if v is None else f"{v:.2f}"

    lines = [
        f"Datensatz: {s['dataset']}",
        f"Bilder insgesamt: {s['n_images']}",
        f"  mit Maske: {s['n_ok']}",
        f"  fehlende Masken: {s['n_missing_mask']}",
        f"  Fehler: {s['n_errors']}",
        f"  leere Masken (0% Fläche): {s['n_empty_masks']} ({s['pct_empty_masks']:.2f}%)",
        f"  winzige Masken (<{s['tiny_area_threshold']}%): {s['n_tiny_masks']}",
        f"  große Masken (>{s['large_area_threshold']}%): {s['n_large_masks']}",
        "",
        "Mitochondrienfläche pro Bild (%):",
        f"  mean ± std: {fmt(a, 'mean')} ± {fmt(a, 'std')}",
        f"  min / p05 / median / p95 / max: "
        f"{fmt(a, 'min')} / {fmt(a, 'p05')} / {fmt(a, 'median')} / {fmt(a, 'p95')} / {fmt(a, 'max')}",
        f"  nur nicht-leere Bilder: mean {fmt(an, 'mean')}, median {fmt(an, 'median')}",
        "",
        "Instanzen:",
        f"  gesamt: {s['n_instances_total']}",
        f"  pro Bild: mean {fmt(inst, 'mean')}, median {fmt(inst, 'median')}, max {fmt(inst, 'max')}",
        f"  Bilder ohne Instanz: {s['n_zero_instance_images']}",
        f"  Instanzfläche (px): min {fmt(ia, 'min')}, median {fmt(ia, 'median')}, "
        f"mean {fmt(ia, 'mean')}, max {fmt(ia, 'max')}",
        "",
        f"Bildgrößen (Breite x Höhe): {s['image_size_counts']}",
        f"Maskengrößen (Breite x Höhe): {s['mask_size_counts']}",
        f"Binäre Masken: {s['mask_is_binary_count']}",
        "",
        "LOC-Zusammenfassung:",
    ]
    for loc, g in s["per_loc"].items():
        lines.append(f"  LOC-{loc}: {g['n_images']} Bilder, leer {g['n_empty']}, "
                     f"mean {g['area_percent_mean']:.2f}%, median {g['area_percent_median']:.2f}%, "
                     f"Instanzen {g['n_instances_total']}")
    lines += ["", "ROI-Zusammenfassung:"]
    for roi, g in s["per_roi"].items():
        lines.append(f"  {roi}: {g['n_images']} Bilder, leer {g['n_empty']}, "
                     f"mean {g['area_percent_mean']:.2f}%, median {g['area_percent_median']:.2f}%, "
                     f"Instanzen {g['n_instances_total']}")
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Plots (Pillow, ohne matplotlib)
# --------------------------------------------------------------------------- #
def _font(size: int = 12):
    if ImageFont is None:
        return None
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _plots_enabled() -> bool:
    return Image is not None


def plot_histogram(path: Path, areas: list[float], title: str, bin_width: float = 5.0):
    if not _plots_enabled():
        return
    counts = area_bin_counts(areas)
    n_bins = len(counts)

    width, height = 900, 420
    left, right, top, bottom = 60, 20, 50, 55
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(16), _font(11), _font(9)
    d.text((15, 12), title, font=f_title, fill=(0, 0, 0))
    plot_w, plot_h = width - left - right, height - top - bottom
    maxc = max(counts) if counts else 1
    bw = plot_w / n_bins
    for i, c in enumerate(counts):
        x0 = left + i * bw
        h = int(plot_h * c / maxc) if maxc else 0
        y0 = top + plot_h - h
        d.rectangle([x0 + 1, y0, x0 + bw - 2, top + plot_h], fill=(70, 120, 200))
        if c:
            d.text((x0 + 2, max(top, y0 - 14)), str(c), font=f_small, fill=(0, 0, 0))
        d.text((x0 + 1, top + plot_h + 4), AREA_BIN_LABELS[i], font=f_small, fill=(0, 0, 0))
    d.line([left, top + plot_h, left + plot_w, top + plot_h], fill=(0, 0, 0))
    d.text((left, height - 20), "Mitochondrienflaeche (%)", font=f, fill=(0, 0, 0))
    d.text((5, top - 8), "Bilder", font=f, fill=(0, 0, 0))
    img.save(path)


def plot_bar_h(path: Path, labels: list[str], values: list[float], title: str,
               xlabel: str, value_fmt: str = "{:.2f}", errors: list[float] | None = None):
    if not _plots_enabled():
        return
    n = len(labels)
    row_h = 26
    left, right, top, bottom = 330, 100, 55, 35
    width = 1200
    height = top + n * row_h + bottom
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(16), _font(11), _font(10)
    d.text((15, 12), title, font=f_title, fill=(0, 0, 0))
    maxv = max(values) if values else 1.0
    plot_w = width - left - right
    for i, (lab, val) in enumerate(zip(labels, values)):
        y = top + i * row_h
        d.text((8, y + 5), str(lab)[:42], font=f_small, fill=(0, 0, 0))
        w = int(plot_w * (val / maxv)) if maxv > 0 else 0
        d.rectangle([left, y + 4, left + w, y + row_h - 4], fill=(70, 120, 200))
        if errors is not None and i < len(errors):
            e = int(plot_w * (errors[i] / maxv)) if maxv > 0 else 0
            d.line([left + max(0, w - e), y + row_h // 2, left + min(plot_w, w + e), y + row_h // 2],
                   fill=(20, 20, 20), width=2)
        d.text((left + w + 5, y + 5), value_fmt.format(val), font=f_small, fill=(0, 0, 0))
    d.line([left, top - 5, left, height - bottom + 5], fill=(0, 0, 0))
    d.text((left, height - 22), xlabel, font=f, fill=(0, 0, 0))
    img.save(path)


def plot_area_range(path: Path, rows: list[dict], title: str):
    if not _plots_enabled():
        return
    rows = [r for r in rows if r["area_median"] is not None]
    n = len(rows)
    row_h = 26
    left, right, top, bottom = 330, 60, 55, 55
    width = 1200
    height = top + n * row_h + bottom
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(16), _font(11), _font(10)
    d.text((15, 12), title, font=f_title, fill=(0, 0, 0))
    plot_w = width - left - right
    for i, r in enumerate(rows):
        y = top + i * row_h
        d.text((8, y + 5), r["dataset"][:42], font=f_small, fill=(0, 0, 0))
        x05 = left + int(plot_w * (r["area_p05"] or 0) / 100)
        x95 = left + int(plot_w * (r["area_p95"] or 0) / 100)
        xmed = left + int(plot_w * (r["area_median"] or 0) / 100)
        xmean = left + int(plot_w * (r["area_mean"] or 0) / 100)
        yc = y + row_h // 2
        d.line([x05, yc, x95, yc], fill=(160, 160, 160), width=4)
        d.ellipse([xmed - 4, yc - 4, xmed + 4, yc + 4], fill=(70, 120, 200))
        d.ellipse([xmean - 3, yc - 3, xmean + 3, yc + 3], fill=(200, 60, 60))
    d.line([left, top - 5, left, height - bottom + 5], fill=(0, 0, 0))
    d.text((left, height - 22), "Mitochondrienflaeche (%) - grau: p05-p95, blau: Median, rot: Mittel",
           font=f, fill=(0, 0, 0))
    img.save(path)


def plot_heatmap(path: Path, row_labels: list[str], col_labels: list[str],
                  values: list[list[float]], title: str, value_fmt: str = "{:.0f}",
                  cell_w: int = 90, cell_h: int = 26):
    if not _plots_enabled():
        return
    left, top, right, bottom = 330, 70, 20, 30
    width = left + len(col_labels) * cell_w + right
    height = top + len(row_labels) * cell_h + bottom
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f_small = _font(16), _font(10)
    d.text((15, 12), title, font=f_title, fill=(0, 0, 0))
    vmin = min(min(row) for row in values) if values else 0
    vmax = max(max(row) for row in values) if values else 1

    def color(v: float):
        t = 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
        return (int(255 * (1 - t) + 30 * t), int(255 * (1 - t) + 80 * t), int(255 * (1 - t) + 180 * t))

    for j, col in enumerate(col_labels):
        d.text((left + j * cell_w + 4, top - 22), str(col), font=f_small, fill=(0, 0, 0))
    for i, row in enumerate(row_labels):
        y = top + i * cell_h
        d.text((8, y + 6), str(row)[:40], font=f_small, fill=(0, 0, 0))
        for j, v in enumerate(values[i]):
            x = left + j * cell_w
            d.rectangle([x, y, x + cell_w - 1, y + cell_h - 1], fill=color(v), outline=(210, 210, 210))
            d.text((x + 4, y + 6), value_fmt.format(v), font=f_small, fill=(0, 0, 0))
    img.save(path)


def _overlaps(box: tuple, boxes: list[tuple]) -> bool:
    x0, y0, x1, y1 = box
    for a, b, c, d in boxes:
        if not (x1 < a or x0 > c or y1 < b or y0 > d):
            return True
    return False


def plot_scatter(path: Path, rows: list[dict], title: str):
    if not _plots_enabled():
        return
    rows = [r for r in rows if r["area_mean"] is not None and r["n_images"]]
    width, height = 1200, 720
    left, right, top, bottom = 100, 60, 70, 80
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(16), _font(11), _font(9)
    d.text((15, 12), title, font=f_title, fill=(0, 0, 0))
    plot_w, plot_h = width - left - right, height - top - bottom

    xs = [r["n_images"] for r in rows]
    ys = [r["area_mean"] for r in rows]
    xmin, xmax = min(xs), max(xs)
    ymax = max(ys) * 1.10 if ys else 1.0
    use_log = xmax / max(xmin, 1) > 20

    def xpos(v: float) -> int:
        if use_log:
            lo, hi = math.log10(max(xmin, 1)), math.log10(max(xmax, 1))
            t = (math.log10(max(v, 1)) - lo) / (hi - lo) if hi > lo else 0.5
        else:
            t = (v - xmin) / (xmax - xmin) if xmax > xmin else 0.5
        return left + int(plot_w * t)

    def ypos(v: float) -> int:
        return top + plot_h - int(plot_h * v / ymax) if ymax else top + plot_h

    for yt in range(0, int(ymax) + 1, 10):
        y = ypos(yt)
        d.line([left, y, left + plot_w, y], fill=(235, 235, 235))
        d.text((left - 28, y - 6), str(yt), font=f_small, fill=(0, 0, 0))
    if use_log:
        lo, hi = int(math.floor(math.log10(max(xmin, 1)))), int(math.ceil(math.log10(max(xmax, 1))))
        for e in range(lo, hi + 1):
            for m in (1, 2, 5):
                v = m * 10 ** e
                if xmin <= v <= xmax * 1.05:
                    x = xpos(v)
                    d.line([x, top, x, top + plot_h], fill=(235, 235, 235))
                    d.text((x - 12, top + plot_h + 5), str(v), font=f_small, fill=(0, 0, 0))
    else:
        for v in range(int(xmin), int(xmax) + 1, max(1, (int(xmax) - int(xmin)) // 5 or 1)):
            x = xpos(v)
            d.text((x - 12, top + plot_h + 5), str(v), font=f_small, fill=(0, 0, 0))

    placed: list[tuple] = []
    for r in sorted(rows, key=lambda r: r["area_mean"]):
        x, y = xpos(r["n_images"]), ypos(r["area_mean"])
        rad = 4 + int(10 * min((r["n_instances_total"] or 0) / 20000, 1))
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(70, 120, 200), outline=(0, 0, 0))
        label = r["dataset"][:40]
        tw = int(d.textlength(label, font=f_small))
        th = 12
        candidates = [
            (x + rad + 3, y - th // 2, x + rad + 3 + tw, y + th // 2),
            (x - rad - 3 - tw, y - th // 2, x - rad - 3, y + th // 2),
            (x - tw // 2, y - rad - 3 - th, x + tw // 2, y - rad - 3),
            (x - tw // 2, y + rad + 3, x + tw // 2, y + rad + 3 + th),
        ]
        box = next((c for c in candidates
                    if c[0] >= 0 and c[2] <= width and c[1] >= 0 and c[3] <= height
                    and not _overlaps(c, placed)), candidates[0])
        placed.append(box)
        d.text((box[0], box[1]), label, font=f_small, fill=(0, 0, 0))

    d.line([left, top, left, top + plot_h], fill=(0, 0, 0))
    d.line([left, top + plot_h, left + plot_w, top + plot_h], fill=(0, 0, 0))
    d.text((left, height - 24), "Anzahl Bilder" + (" (log)" if use_log else ""), font=f, fill=(0, 0, 0))
    d.text((5, top - 24), "Mittlere Mitochondrienflaeche (%)", font=f, fill=(0, 0, 0))
    img.save(path)


def selection_score(r: dict) -> float:
    """Heuristik: genug Bilder, wenige leere Masken, ausgewogene Fläche, LOC-/Größenvielfalt."""
    enough = min((r["n_nonempty"] or 0) / 25.0, 1.0)
    nonempty = 1.0 - (r["pct_empty"] or 0) / 100.0
    area_balance = 1.0 - min(abs((r["area_mean"] or 0) - 15.0) / 15.0, 1.0)
    loc_div = min((r["n_locs"] or 0) / 3.0, 1.0)
    size_div = min((r["n_image_sizes"] or 0) / 2.0, 1.0)
    inst_div = min((r["n_instances_median"] or 0) / 20.0, 1.0)
    return round(0.30 * enough + 0.25 * nonempty + 0.20 * area_balance
                 + 0.15 * loc_div + 0.05 * size_div + 0.05 * inst_div, 4)


def dataset_row(ds: str, s: dict) -> dict:
    a = s["area_percent"]
    inst = s["n_instances"]
    loc_sizes = [g["n_images"] for g in s.get("per_loc", {}).values()]
    return {
        "dataset": ds,
        "dim": parse_dim(ds),
        "n_images": s["n_images"],
        "n_ok": s["n_ok"],
        "n_nonempty": s["n_ok"] - s["n_empty_masks"],
        "n_missing_mask": s["n_missing_mask"],
        "n_errors": s["n_errors"],
        "n_empty": s["n_empty_masks"],
        "pct_empty": s["pct_empty_masks"],
        "area_mean": a["mean"],
        "area_std": a["std"],
        "area_median": a["median"],
        "area_p05": a["p05"],
        "area_p95": a["p95"],
        "area_min": a["min"],
        "area_max": a["max"],
        "n_instances_total": s["n_instances_total"],
        "n_instances_median": inst["median"],
        "n_locs": len(s.get("per_loc", {})),
        "n_rois": len(s.get("per_roi", {})),
        "n_image_sizes": len(s["image_size_counts"]),
        "mean_images_per_loc": round(statistics.fmean(loc_sizes), 2) if loc_sizes else 0.0,
        "enough_for_15_5_5": (s["n_ok"] - s["n_empty_masks"]) >= 25,
        "enough_for_25_25_25": (s["n_ok"] - s["n_empty_masks"]) >= 75,
        "enough_for_100_25_25": (s["n_ok"] - s["n_empty_masks"]) >= 150,
        "enough_for_200_25_25": (s["n_ok"] - s["n_empty_masks"]) >= 250,
        "enough_for_400_25_25": (s["n_ok"] - s["n_empty_masks"]) >= 450,
        "image_sizes": ";".join(f"{k}:{v}" for k, v in sorted(s["image_size_counts"].items())),
    }


def load_summaries(out_root: Path) -> dict[str, dict]:
    summaries = {}
    for d in sorted(out_root.iterdir(), key=lambda p: natural_sort_key(p.name)):
        f = d / "summary.json"
        if f.exists():
            summaries[d.name] = json.loads(f.read_text())
    return summaries


def load_per_image(out_root: Path, dataset: str) -> list[dict]:
    f = out_root / dataset / "per_image.csv"
    rows = []
    if not f.exists():
        return rows
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            r["area_percent"] = float(r["area_percent"]) if r.get("area_percent") not in (None, "") else None
            r["n_instances"] = int(r["n_instances"]) if r.get("n_instances") not in (None, "") else None
            r["status"] = r.get("status", "ok")
            rows.append(r)
    return rows


def write_dict_csv(path: Path, rows: list[dict], fields: list[str]):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_matrix_csv(path: Path, index_name: str, cols: list[float],
                      matrix: dict[str, dict[float, int]], percent: bool = False,
                      n_images: dict[str, int] | None = None):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([index_name] + [f">{c:g}%" for c in cols])
        for ds, vals in matrix.items():
            if percent:
                n = (n_images or {}).get(ds, 0)
                row = [round(100.0 * vals[c] / n, 2) if n else 0.0 for c in cols]
            else:
                row = [vals[c] for c in cols]
            writer.writerow([ds] + row)


def build_comparison(out_root: Path, summaries: dict[str, dict], rows_by_dataset: dict[str, list[dict]],
                     cutoffs: list[float], top_n: int, plot_min_images: int):
    comp = out_root / "comparison"
    comp.mkdir(parents=True, exist_ok=True)

    rows = [dataset_row(ds, s) for ds, s in summaries.items()]
    for r in rows:
        r["selection_score"] = selection_score(r)
    rows.sort(key=lambda r: (-r["selection_score"], -r["n_ok"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    write_dict_csv(comp / "dataset_summary.csv", rows, DATASET_FIELDS)
    eligible = [r for r in rows if r["enough_for_15_5_5"]]
    candidates = []
    for i, r in enumerate(eligible[:top_n], 1):
        rr = dict(r)
        rr["candidate_rank"] = i
        candidates.append(rr)
    write_dict_csv(comp / "selection_candidates.csv", candidates, ["candidate_rank"] + DATASET_FIELDS)
    write_dict_csv(comp / "selection_candidates_all.csv", rows[:top_n], DATASET_FIELDS)

    cutoff_counts: dict[str, dict[float, int]] = {}
    for ds, prows in rows_by_dataset.items():
        areas = [r["area_percent"] for r in prows if r.get("status") == "ok" and r["area_percent"] is not None]
        cutoff_counts[ds] = {c: sum(1 for a in areas if a > c) for c in cutoffs}
    n_ok = {ds: s["n_ok"] for ds, s in summaries.items()}
    write_matrix_csv(comp / "area_cutoffs_counts.csv", "dataset", cutoffs, cutoff_counts)
    write_matrix_csv(comp / "area_cutoffs_percent.csv", "dataset", cutoffs, cutoff_counts,
                     percent=True, n_images=n_ok)

    bin_counts: dict[str, dict[str, int]] = {}
    for ds, prows in rows_by_dataset.items():
        areas = [r["area_percent"] for r in prows if r.get("status") == "ok" and r["area_percent"] is not None]
        counts = area_bin_counts(areas)
        bin_counts[ds] = {label: counts[i] for i, label in enumerate(AREA_BIN_LABELS)}
    bin_cols = AREA_BIN_LABELS
    write_matrix_csv_str(comp / "area_bins.csv", "dataset", bin_cols, bin_counts)

    sizes = sorted({s for sm in summaries.values() for s in sm["image_size_counts"]})
    size_matrix = {ds: {s: sm["image_size_counts"].get(s, 0) for s in sizes}
                   for ds, sm in summaries.items()}
    write_matrix_csv_str(comp / "image_sizes.csv", "dataset", sizes, size_matrix)
    size_totals = []
    for s in sizes:
        n_ds = sum(1 for sm in summaries.values() if sm["image_size_counts"].get(s, 0) > 0)
        n_img = sum(sm["image_size_counts"].get(s, 0) for sm in summaries.values())
        size_totals.append({"size": s, "n_datasets": n_ds, "n_images": n_img})
    with open(comp / "image_size_totals.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["size", "n_datasets", "n_images"])
        writer.writeheader()
        writer.writerows(size_totals)

    n_enough25 = sum(1 for r in rows if r["enough_for_15_5_5"])
    n_enough75 = sum(1 for r in rows if r["enough_for_25_25_25"])
    n_enough150 = sum(1 for r in rows if r["enough_for_100_25_25"])
    n_enough250 = sum(1 for r in rows if r["enough_for_200_25_25"])
    n_enough450 = sum(1 for r in rows if r["enough_for_400_25_25"])
    lines = [
        "Vergleich aller Datensätze",
        f"Datensätze insgesamt: {len(rows)}",
        f"Bilder insgesamt: {sum(r['n_images'] for r in rows)}",
        f"Datensätze mit >=25 nicht-leeren Bildern (15/5/5): {n_enough25}",
        f"Datensätze mit >=75 nicht-leeren Bildern (25/25/25): {n_enough75}",
        f"Datensätze mit >=150 nicht-leeren Bildern (100/25/25): {n_enough150}",
        f"Datensätze mit >=250 nicht-leeren Bildern (200/25/25): {n_enough250}",
        f"Datensätze mit >=450 nicht-leeren Bildern (400/25/25): {n_enough450}",
        f"Datensätze ohne leere Maske: {sum(1 for r in rows if r['n_empty'] == 0)}",
        "",
        f"Hinweis: Für 15/5/5 werden >=25 nicht-leere Bilder benötigt; das erfüllen {n_enough25} Datensätze.",
    ]
    if n_enough25 < top_n:
        lines.append(f"  -> Für {top_n} Datensätze reichen die Bildzahlen nicht; "
                     f"val/test kleiner wählen oder kleinere train_size verwenden.")
    lines += ["", f"Top {min(top_n, len(eligible))} nach selection_score (nur mit >=25 nicht-leeren Bildern):"]
    for i, r in enumerate(eligible[:top_n], 1):
        lines.append(
            f"  {i:>3}. {r['dataset']}: score {r['selection_score']:.3f}, "
            f"{r['n_images']} Bilder ({r['n_nonempty']} nicht-leer), mean {r['area_mean']:.2f}%, "
            f"median {r['area_median']:.2f}%, leer {r['pct_empty']:.1f}%, "
            f"LOC {r['n_locs']}, Größen {r['n_image_sizes']}"
        )
    lines += [
        "",
        f"Top {min(top_n, len(rows))} über alle Datensätze -> selection_candidates_all.csv",
        "",
        "selection_score (Heuristik, 0–1):",
        "  30% genug nicht-leere Bilder (bis 25), 25% wenige leere Masken,",
        "  20% mittlere Fläche nahe 15%, 15% LOC-Vielfalt,",
        "  5% Größenvielfalt, 5% Instanzvielfalt.",
    ]
    (comp / "comparison.txt").write_text("\n".join(lines) + "\n")

    plot_rows = [r for r in rows if r["n_ok"] >= plot_min_images][:top_n]
    if len(plot_rows) >= 2:
        plot_rows = sorted(plot_rows, key=lambda r: r["area_mean"])
        labels = [r["dataset"] for r in plot_rows]
        plot_bar_h(comp / "area_mean_bar.png", labels, [r["area_mean"] for r in plot_rows],
                   "Mittlere Mitochondrienflaeche pro Datensatz", "Flaeche (%)",
                   errors=[r["area_std"] for r in plot_rows])
        plot_area_range(comp / "area_range_bar.png", plot_rows,
                        "Verteilung der Mitochondrienflaeche pro Datensatz")
        n_rows = sorted(plot_rows, key=lambda r: r["n_images"])
        empty_rows = sorted(plot_rows, key=lambda r: r["pct_empty"])
        plot_bar_h(comp / "n_images_bar.png", [r["dataset"] for r in n_rows],
                   [r["n_images"] for r in n_rows],
                   "Bilder pro Datensatz", "Anzahl Bilder", value_fmt="{:.0f}")
        plot_bar_h(comp / "empty_fraction_bar.png", [r["dataset"] for r in empty_rows],
                   [r["pct_empty"] for r in empty_rows],
                   "Leere Masken pro Datensatz", "% Bilder mit 0% Flaeche", value_fmt="{:.1f}%")
        plot_heatmap(comp / "area_cutoffs_counts_heatmap.png", labels,
                     [f">{c:g}%" for c in cutoffs],
                     [[cutoff_counts[r["dataset"]][c] for c in cutoffs] for r in plot_rows],
                     "Bilder mit Flaeche > Cut-off (Anzahl)", value_fmt="{:.0f}")
        plot_heatmap(comp / "area_cutoffs_percent_heatmap.png", labels,
                     [f">{c:g}%" for c in cutoffs],
                     [[round(100.0 * cutoff_counts[r["dataset"]][c] / r["n_ok"], 2) if r["n_ok"] else 0
                       for c in cutoffs] for r in plot_rows],
                     "Bilder mit Flaeche > Cut-off (%)", value_fmt="{:.1f}")
        plot_heatmap(comp / "area_bins_heatmap.png", labels, bin_cols,
                     [[bin_counts[r["dataset"]][b] for b in bin_cols] for r in plot_rows],
                     "Bilder pro Flaechenbin (Anzahl)", value_fmt="{:.0f}")
        top_sizes = [x["size"] for x in sorted(size_totals, key=lambda x: -x["n_images"])[:10]]
        other_sizes = [s for s in sizes if s not in top_sizes]
        heat_sizes = top_sizes + (["other"] if other_sizes else [])
        heat_matrix = {}
        for ds, sm in summaries.items():
            row = {s: sm["image_size_counts"].get(s, 0) for s in top_sizes}
            row["other"] = sum(sm["image_size_counts"].get(s, 0) for s in other_sizes)
            heat_matrix[ds] = row
        plot_heatmap(comp / "image_sizes_heatmap.png", labels, heat_sizes,
                     [[heat_matrix[r["dataset"]][s] for s in heat_sizes] for r in plot_rows],
                     "Bildgroessen pro Datensatz (Top 10 + other)", value_fmt="{:.0f}")
        plot_scatter(comp / "selection_scatter.png", plot_rows,
                     "Datensatz-Vergleich: Groesse vs. Flaeche (Punktgroesse = Instanzen)")

    print(f"[comparison] {len(rows)} Datensätze, {sum(r['n_images'] for r in rows)} Bilder "
          f"-> {comp}/")
    print(f"[comparison] >=25 nicht-leere Bilder: {n_enough25} Datensätze, >=75: {n_enough75} Datensätze")


def write_matrix_csv_str(path: Path, index_name: str, cols: list[str],
                          matrix: dict[str, dict[str, int]]):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([index_name] + cols)
        for ds, vals in matrix.items():
            writer.writerow([ds] + [vals[c] for c in cols])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default=None, help="Pfad zu cem_mitolab (außer bei --compare_only)")
    p.add_argument("--dataset", default=None, help="Ein Sub-Datensatz; ohne Angabe werden alle analysiert")
    p.add_argument("--all", action="store_true", help="Explizit alle Sub-Datensätze analysieren")
    p.add_argument("--compare_only", action="store_true",
                   help="Keine Bilder neu analysieren; Vergleich aus vorhandenen summary.json/per_image.csv bauen")
    p.add_argument("--out_dir", default="dataset_analysis", help="Ausgabeordner (Default: dataset_analysis)")
    p.add_argument("--num_workers", type=int, default=4, help="Parallele Prozesse (Default: 4)")
    p.add_argument("--max_images", type=int, default=0, help="0 = alle Bilder (für Schnelltests)")
    p.add_argument("--tiny_area", type=float, default=0.1, help="Schwelle für 'winzige' Masken in %% (Default: 0.1)")
    p.add_argument("--large_area", type=float, default=80.0, help="Schwelle für 'große' Masken in %% (Default: 80)")
    p.add_argument("--cutoffs", default="0,1,5,10,20,30,50",
                   help="Kommagetrennte Flächen-Cut-offs in %% (Default: 0,1,5,10,20,30,50)")
    p.add_argument("--top_n", type=int, default=25, help="Anzahl Datensätze in selection_candidates.csv (Default: 25)")
    p.add_argument("--plot_min_images", type=int, default=25,
                   help="Nur Datensätze mit mindestens so vielen Bildern plotten (Default: 25)")
    args = p.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cutoffs = [float(c) for c in args.cutoffs.split(",") if c.strip()]

    if args.compare_only:
        summaries = load_summaries(out_root)
        if not summaries:
            raise SystemExit(f"Keine summary.json unter {out_root} gefunden.")
        rows_by_dataset = {ds: load_per_image(out_root, ds) for ds in summaries}
        build_comparison(out_root, summaries, rows_by_dataset, cutoffs, args.top_n, args.plot_min_images)
        return

    if not args.data_root:
        p.error("--data_root ist erforderlich (außer bei --compare_only).")
    root = Path(args.data_root)
    if not root.is_dir():
        raise SystemExit(f"data_root nicht gefunden: {root}")

    datasets = [args.dataset] if args.dataset else list_datasets(root)
    if not datasets:
        raise SystemExit(f"Keine Sub-Datensätze unter {root} gefunden.")

    summaries: dict[str, dict] = {}
    rows_by_dataset: dict[str, list[dict]] = {}

    for ds in datasets:
        tasks = discover_tasks(root, ds, args.max_images)
        if not tasks:
            print(f"[analysis] {ds}: keine Bilder gefunden, überspringe.")
            continue
        print(f"[analysis] {ds}: {len(tasks)} Bilder ...")

        if args.num_workers > 1:
            with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                rows = list(ex.map(analyze_one, tasks, chunksize=8))
        else:
            rows = [analyze_one(t) for t in tasks]

        summary = summarize(rows, args.tiny_area, args.large_area)
        summary["dataset"] = ds

        ds_out = out_root / ds
        ds_out.mkdir(parents=True, exist_ok=True)
        write_per_image(ds_out / "per_image.csv", rows)
        write_group_csv(ds_out / "per_loc.csv", summary["per_loc"], "loc")
        write_group_csv(ds_out / "per_roi.csv", summary["per_roi"], "roi")
        areas_ok = [r["area_percent"] for r in rows if r["status"] == "ok"]
        write_area_bins(ds_out / "area_histogram.csv", areas_ok)
        plot_histogram(ds_out / "area_histogram.png", areas_ok,
                       f"{ds}: Mitochondrienflaeche pro Bild")
        with open(ds_out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        write_summary_txt(ds_out / "summary.txt", summary)

        print(f"[analysis] {ds}: {summary['n_ok']} Bilder, "
              f"Mittel {summary['area_percent']['mean']:.2f}% Fläche, "
              f"0%-Bilder {summary['n_empty_masks']} -> {ds_out}/")
        summaries[ds] = summary
        rows_by_dataset[ds] = rows

    if len(summaries) >= 2:
        build_comparison(out_root, summaries, rows_by_dataset, cutoffs, args.top_n, args.plot_min_images)

    if len(summaries) > 1:
        all_rows = [r for rows in rows_by_dataset.values() for r in rows]
        write_per_image(out_root / "all_per_image.csv", all_rows)
        with open(out_root / "all_summary.json", "w") as f:
            json.dump(summaries, f, indent=2, ensure_ascii=False)
        print(f"[analysis] Gesamt -> {out_root}/all_summary.json")


if __name__ == "__main__":
    main()
