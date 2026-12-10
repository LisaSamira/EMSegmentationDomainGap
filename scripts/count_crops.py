"""Zählt Bilder und mögliche Crops pro Datensatz (Sliding Window).

Für jedes Bild und jede Crop-Größe:
  * stride = round(size * stride_frac)
  * n_crops_no_pad = 0, wenn H < size oder W < size
  * n_crops_no_pad = (1 + (H-size)//stride) * (1 + (W-size)//stride), sonst
  * n_crops_pad = n_crops_no_pad für große Bilder
  * n_crops_pad = 1 für zu kleine Bilder (Reflection-Padding)

Beispiele:
    python scripts/count_crops.py --sizes 128 224 448 --stride_frac 0.5
    python scripts/count_crops.py --sizes 128 224 448 --stride_frac 0.5 --min_fg 0.05
    python scripts/count_crops.py --sizes 128 224 448 --max_images 50
    python scripts/count_crops.py --from_summary /pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/dataset_analysis/ZZ_comparison/dataset_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.data.pairs import discover_pairs, list_datasets  # noqa: E402
from src.data.tiff_io import load_tiff, tiff_shape  # noqa: E402

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

DEFAULT_BINS = [0, 10, 15, 25, 50, 100, 200, 400]


def _stride(size: int, frac: float) -> int:
    return max(1, int(round(size * frac)))


def _n_windows(length: int, size: int, stride: int) -> int:
    if length < size:
        return 0
    return 1 + (length - size) // stride


def _n_crops(h: int, w: int, size: int, stride: int) -> int:
    return _n_windows(h, size, stride) * _n_windows(w, size, stride)


def _bin_labels(bins: list[int]) -> list[str]:
    out = []
    for i, lo in enumerate(bins):
        hi = bins[i + 1] if i + 1 < len(bins) else None
        if hi is None:
            out.append(f"{lo}+")
        elif hi == lo + 1:
            out.append(f"{lo}")
        else:
            out.append(f"{lo}-{hi - 1}")
    return out


def _bin_label(v: int, bins: list[int]) -> str:
    for label, lo in zip(_bin_labels(bins), bins):
        pass
    for i, lo in enumerate(bins):
        hi = bins[i + 1] if i + 1 < len(bins) else None
        if v >= lo and (hi is None or v < hi):
            return _bin_labels(bins)[i]
    return f"{bins[-1]}+"


def _count_one(task: tuple) -> dict:
    ds, img_path, mask_path, sizes, min_fg, stride_frac = task
    row = {"dataset": ds, "image": img_path.name, "height": None, "width": None, "error": ""}
    try:
        h, w = tiff_shape(img_path)
        row["height"], row["width"] = int(h), int(w)
    except Exception as e:
        row["error"] = str(e)
        for size in sizes:
            row[f"crops_no_pad_{size}"] = 0
            row[f"crops_pad_{size}"] = 1
            row[f"too_small_{size}"] = True
        return row

    mask = None
    if min_fg > 0 and mask_path is not None:
        try:
            mask = load_tiff(mask_path) > 0
        except Exception as e:
            row["error"] = str(e)

    for size in sizes:
        stride = _stride(size, stride_frac)
        n_no = _n_crops(h, w, size, stride)
        small = h < size or w < size
        n_pad = 1 if small else n_no
        row[f"stride_{size}"] = stride
        row[f"crops_no_pad_{size}"] = n_no
        row[f"crops_pad_{size}"] = n_pad
        row[f"too_small_{size}"] = bool(small)
        if min_fg > 0 and mask is not None:
            if small:
                ge_no, ge_pad = 0, int(float(mask.mean()) >= min_fg)
            else:
                ny, nx = _n_windows(h, size, stride), _n_windows(w, size, stride)
                ge_no = 0
                for iy in range(ny):
                    y0 = iy * stride
                    for ix in range(nx):
                        x0 = ix * stride
                        if float(mask[y0:y0 + size, x0:x0 + size].mean()) >= min_fg:
                            ge_no += 1
                ge_pad = ge_no
            row[f"ge_min_fg_no_pad_{size}"] = ge_no
            row[f"ge_min_fg_pad_{size}"] = ge_pad
    return row


def _summary_row(ds: str, rows: list[dict], size: int, min_fg: float, stride_frac: float) -> dict:
    no = [int(r[f"crops_no_pad_{size}"]) for r in rows]
    pad = [int(r[f"crops_pad_{size}"]) for r in rows]
    ge_no = [int(r.get(f"ge_min_fg_no_pad_{size}", 0)) for r in rows]
    ge_pad = [int(r.get(f"ge_min_fg_pad_{size}", 0)) for r in rows]
    n = len(rows)
    total_no, total_pad = int(sum(no)), int(sum(pad))
    n_ge_no, n_ge_pad = int(sum(ge_no)), int(sum(ge_pad))
    return {
        "dataset": ds,
        "size": size,
        "stride_frac": stride_frac,
        "stride": _stride(size, stride_frac),
        "min_fg": min_fg,
        "n_images": n,
        "n_errors": int(sum(1 for r in rows if r.get("error"))),
        "n_images_too_small": int(sum(1 for r in rows if r.get(f"too_small_{size}"))),
        "n_images_used_no_pad": int(sum(1 for v in no if v > 0)),
        "n_images_used_pad": int(sum(1 for v in pad if v > 0)),
        "total_crops_no_pad": total_no,
        "total_crops_pad": total_pad,
        "n_crops_ge_min_fg_no_pad": n_ge_no,
        "n_crops_ge_min_fg_pad": n_ge_pad,
        "pct_crops_ge_min_fg_no_pad": round(100.0 * n_ge_no / total_no, 4) if total_no else 0.0,
        "pct_crops_ge_min_fg_pad": round(100.0 * n_ge_pad / total_pad, 4) if total_pad else 0.0,
        "n_images_with_ge_min_fg_crop_no_pad": int(sum(1 for v in ge_no if v > 0)),
        "n_images_with_ge_min_fg_crop_pad": int(sum(1 for v in ge_pad if v > 0)),
        "mean_crops_no_pad": round(total_no / n, 2) if n else 0.0,
        "median_crops_no_pad": float(np.median(no)) if no else 0.0,
        "max_crops_no_pad": int(max(no)) if no else 0,
        "mean_crops_pad": round(total_pad / n, 2) if n else 0.0,
        "median_crops_pad": float(np.median(pad)) if pad else 0.0,
        "max_crops_pad": int(max(pad)) if pad else 0,
    }


def _total_row(rows: list[dict], size: int, min_fg: float, stride_frac: float) -> dict:
    rows = [r for r in rows if r["size"] == size and r["dataset"] != "__TOTAL__"]
    n = sum(int(r["n_images"]) for r in rows)
    total_no = sum(int(r["total_crops_no_pad"]) for r in rows)
    total_pad = sum(int(r["total_crops_pad"]) for r in rows)
    ge_no = sum(int(r.get("n_crops_ge_min_fg_no_pad", 0)) for r in rows)
    ge_pad = sum(int(r.get("n_crops_ge_min_fg_pad", 0)) for r in rows)
    return {
        "dataset": "__TOTAL__", "size": size, "stride_frac": stride_frac,
        "stride": _stride(size, stride_frac), "min_fg": min_fg,
        "n_images": n, "n_errors": sum(int(r.get("n_errors", 0)) for r in rows),
        "n_images_too_small": sum(int(r.get("n_images_too_small", 0)) for r in rows),
        "n_images_used_no_pad": sum(int(r.get("n_images_used_no_pad", 0)) for r in rows),
        "n_images_used_pad": sum(int(r.get("n_images_used_pad", 0)) for r in rows),
        "total_crops_no_pad": total_no, "total_crops_pad": total_pad,
        "n_crops_ge_min_fg_no_pad": ge_no, "n_crops_ge_min_fg_pad": ge_pad,
        "pct_crops_ge_min_fg_no_pad": round(100.0 * ge_no / total_no, 4) if total_no else 0.0,
        "pct_crops_ge_min_fg_pad": round(100.0 * ge_pad / total_pad, 4) if total_pad else 0.0,
        "n_images_with_ge_min_fg_crop_no_pad": sum(int(r.get("n_images_with_ge_min_fg_crop_no_pad", 0)) for r in rows),
        "n_images_with_ge_min_fg_crop_pad": sum(int(r.get("n_images_with_ge_min_fg_crop_pad", 0)) for r in rows),
        "mean_crops_no_pad": round(total_no / n, 2) if n else 0.0,
        "median_crops_no_pad": 0.0,
        "max_crops_no_pad": max((int(r["total_crops_no_pad"]) for r in rows), default=0),
        "mean_crops_pad": round(total_pad / n, 2) if n else 0.0,
        "median_crops_pad": 0.0,
        "max_crops_pad": max((int(r["total_crops_pad"]) for r in rows), default=0),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _distribution(summary: list[dict], sizes: list[int], bins: list[int]) -> list[dict]:
    labels = _bin_labels(bins)
    out = []
    for size in sizes:
        for variant, key in (("no_pad", "total_crops_no_pad"), ("pad", "total_crops_pad")):
            vals = [int(r[key]) for r in summary if r["dataset"] != "__TOTAL__" and r["size"] == size]
            counts = Counter(_bin_label(v, bins) for v in vals)
            for label in labels:
                out.append({"size": size, "variant": variant, "bin": label,
                            "n_datasets": int(counts.get(label, 0)),
                            "n_crops": int(sum(v for v in vals if _bin_label(v, bins) == label))})
    return out


def _distribution_summary(summary: list[dict], sizes: list[int]) -> list[dict]:
    out = []
    for size in sizes:
        for variant, key in (("no_pad", "total_crops_no_pad"), ("pad", "total_crops_pad")):
            vals = [int(r[key]) for r in summary if r["dataset"] != "__TOTAL__" and r["size"] == size]
            out.append({
                "size": size, "variant": variant,
                "n_datasets": len(vals),
                "n_datasets_with_crops": int(sum(1 for v in vals if v > 0)),
                "total_crops": int(sum(vals)),
                "mean_crops": round(float(np.mean(vals)), 2) if vals else 0.0,
                "median_crops": float(np.median(vals)) if vals else 0.0,
                "max_crops": int(max(vals)) if vals else 0,
            })
    return out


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


def _plot_distribution(path: Path, dist: list[dict], sizes: list[int], bins: list[int]) -> None:
    if Image is None:
        return
    labels = _bin_labels(bins)
    colors = {"no_pad": (70, 120, 200), "pad": (220, 130, 40)}
    width, row_h = 1200, 300
    height = 60 + row_h * len(sizes)
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(16), _font(10), _font(9)
    by = {(r["size"], r["variant"], r["bin"]): r["n_datasets"] for r in dist}
    for si, size in enumerate(sizes):
        top = 30 + si * row_h
        d.text((15, top - 20), f"{size}x{size}: Datensätze pro Crop-Anzahl", font=f_title, fill=(0, 0, 0))
        left, right, plot_top, plot_h = 70, 20, top, 180
        plot_w = width - left - right
        maxv = max([by.get((size, v, b), 0) for v in ("no_pad", "pad") for b in labels] + [1])
        bw = plot_w / max(1, len(labels) * 2)
        for i, label in enumerate(labels):
            for j, variant in enumerate(("no_pad", "pad")):
                v = by.get((size, variant, label), 0)
                h = int(plot_h * v / maxv) if maxv else 0
                x0 = left + i * len(("no_pad", "pad")) * bw + j * bw
                y0 = plot_top + plot_h - h
                d.rectangle([x0 + 1, y0, x0 + bw - 2, plot_top + plot_h], fill=colors[variant])
                if v:
                    d.text((x0 + 2, max(plot_top, y0 - 12)), str(v), font=f_small, fill=(0, 0, 0))
            d.text((left + i * 2 * bw + 1, plot_top + plot_h + 4), label, font=f_small, fill=(0, 0, 0))
        d.line([left, plot_top + plot_h, left + plot_w, plot_top + plot_h], fill=(0, 0, 0))
        d.text((5, plot_top + 5), "Datensätze", font=f, fill=(0, 0, 0))
        d.text((left, plot_top + plot_h + 24), "Crops pro Datensatz", font=f, fill=(0, 0, 0))
    d.rectangle([width - 210, 8, width - 190, 18], fill=colors["no_pad"])
    d.text((width - 185, 6), "ohne Padding", font=f_small, fill=(0, 0, 0))
    d.rectangle([width - 100, 8, width - 80, 18], fill=colors["pad"])
    d.text((width - 75, 6), "mit Padding", font=f_small, fill=(0, 0, 0))
    img.save(path)


def _plot_totals(path: Path, summary: list[dict], sizes: list[int]) -> None:
    if Image is None:
        return
    totals = {(r["size"], "no_pad"): r["total_crops_no_pad"] for r in summary if r["dataset"] == "__TOTAL__"}
    totals.update({(r["size"], "pad"): r["total_crops_pad"] for r in summary if r["dataset"] == "__TOTAL__"})
    width, height = 1000, 420
    left, right, top, bottom = 80, 20, 60, 70
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(16), _font(10), _font(9)
    d.text((15, 12), "Gesamtzahl möglicher Crops pro Input-Größe", font=f_title, fill=(0, 0, 0))
    plot_w, plot_h = width - left - right, height - top - bottom
    vals = [max(1, totals.get((s, v), 0)) for s in sizes for v in ("no_pad", "pad")]
    max_log = max(math.log10(v) for v in vals)
    bw = plot_w / len(vals)
    colors = {"no_pad": (70, 120, 200), "pad": (220, 130, 40)}
    for i, (size, variant) in enumerate([(s, v) for s in sizes for v in ("no_pad", "pad")]):
        v = totals.get((size, variant), 0)
        h = int(plot_h * math.log10(max(1, v)) / max_log) if max_log else 0
        x0 = left + i * bw
        y0 = top + plot_h - h
        d.rectangle([x0 + 4, y0, x0 + bw - 4, top + plot_h], fill=colors[variant])
        d.text((x0 + 6, max(top, y0 - 14)), f"{v:,}", font=f_small, fill=(0, 0, 0))
        d.text((x0 + 2, top + plot_h + 4), f"{size}\n{variant}", font=f_small, fill=(0, 0, 0))
    d.line([left, top + plot_h, left + plot_w, top + plot_h], fill=(0, 0, 0))
    d.text((5, top - 10), "Crops (log)", font=f, fill=(0, 0, 0))
    d.rectangle([width - 210, 8, width - 190, 18], fill=colors["no_pad"])
    d.text((width - 185, 6), "ohne Padding", font=f_small, fill=(0, 0, 0))
    d.rectangle([width - 100, 8, width - 80, 18], fill=colors["pad"])
    d.text((width - 75, 6), "mit Padding", font=f_small, fill=(0, 0, 0))
    img.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default=str(paths.data_root()),
                   help="Default: $DATA_ROOT bzw. <Workspace>/data/EMPIAR-11037/cem_mitolab (siehe src/paths.py)")
    p.add_argument("--datasets", nargs="+", default=None, help="Default: alle Sub-Datensätze")
    p.add_argument("--sizes", type=int, nargs="+", default=[128, 224, 448])
    p.add_argument("--stride_frac", type=float, default=0.5,
                   help="Sliding-Window-Schrittweite als Anteil der Crop-Größe (Default: 0.5 = 50%% Overlap)")
    p.add_argument("--min_fg", type=float, default=0.0,
                   help="Optional: nur Crops mit mindestens diesem Mito-Anteil zählen")
    p.add_argument("--max_images", type=int, default=0, help="Max. Bilder pro Datensatz (0 = alle)")
    p.add_argument("--num_workers", type=int, default=4, help="Parallele Prozesse (Default: 4)")
    p.add_argument("--per_image", action="store_true", help="Zusätzlich crop_counts_per_image.csv schreiben")
    p.add_argument("--bins", type=int, nargs="+", default=DEFAULT_BINS,
                   help="Untere Grenzen für die Verteilungs-Bins (Default: 0 10 15 25 50 100 200 400)")
    p.add_argument("--from_summary", default=None,
                   help="Statt TIFFs zu lesen, eine vorhandene dataset_summary.csv auswerten")
    p.add_argument("--out_dir", default=str(paths.analysis_dir() / "crop_counts"),
                   help="Ausgabeordner (Default: <Workspace>/dataset_analysis/crop_counts)")
    a = p.parse_args()

    sizes = sorted({int(s) for s in a.sizes})
    bins = sorted({int(b) for b in a.bins})
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    if a.from_summary:
        if a.min_fg > 0:
            raise SystemExit("--min_fg ist mit --from_summary nicht möglich (keine Masken in der CSV).")
        if a.per_image:
            raise SystemExit("--per_image ist mit --from_summary nicht möglich (keine Einzelbilder in der CSV).")
        summary_rows = list(csv.DictReader(open(a.from_summary)))
        rows = []
        for r in summary_rows:
            ds = r["dataset"]
            n_images = int(r["n_images"])
            for size in sizes:
                stride = _stride(size, a.stride_frac)
                no = pad = small = 0
                for part in (r.get("image_sizes") or "").split(";"):
                    if not part:
                        continue
                    m = part.split(":")
                    if len(m) != 2:
                        continue
                    hw, c_s = m
                    h_s, w_s = hw.split("x")
                    h, w, c = int(h_s), int(w_s), int(c_s)
                    if h >= size and w >= size:
                        n = _n_crops(h, w, size, stride)
                        no += n * c
                        pad += n * c
                    else:
                        small += c
                        pad += c
                rows.append({
                    "dataset": ds, "size": size, "stride_frac": a.stride_frac,
                    "stride": stride, "min_fg": 0.0, "n_images": n_images,
                    "n_errors": 0, "n_images_too_small": int(small),
                    "n_images_used_no_pad": int(n_images - small),
                    "n_images_used_pad": n_images,
                    "total_crops_no_pad": int(no), "total_crops_pad": int(pad),
                })
        names = [r["dataset"] for r in summary_rows]
    else:
        root = paths.collection_root(a.data_root)
        names = a.datasets or list(list_datasets(root).keys())
        if not names:
            raise SystemExit(f"Keine Sub-Datensätze unter {root} gefunden.")
        tasks = []
        for ds in names:
            pairs = discover_pairs(root, ds)
            if a.max_images and len(pairs) > a.max_images:
                pairs = pairs[:a.max_images]
            for pair in pairs:
                tasks.append((ds, pair.image, pair.mask, tuple(sizes), a.min_fg, a.stride_frac))
        print(f"[count_crops] {len(names)} Datensätze, {len(tasks)} Bilder, "
              f"Größen={sizes}, stride_frac={a.stride_frac}, min_fg={a.min_fg}")
        if a.num_workers > 1:
            with ProcessPoolExecutor(max_workers=a.num_workers) as ex:
                rows = list(ex.map(_count_one, tasks, chunksize=8))
        else:
            rows = [_count_one(t) for t in tasks]

    if a.from_summary:
        summary = list(rows)
        for size in sizes:
            summary.append(_total_row(rows, size, a.min_fg, a.stride_frac))
    else:
        summary = []
        for ds in names:
            ds_rows = [r for r in rows if r["dataset"] == ds]
            for size in sizes:
                summary.append(_summary_row(ds, ds_rows, size, a.min_fg, a.stride_frac))
        for size in sizes:
            summary.append(_summary_row("__TOTAL__", rows, size, a.min_fg, a.stride_frac))

    csv_path = out_dir / "crop_counts.csv"
    _write_csv(csv_path, summary)

    dist = _distribution(summary, sizes, bins)
    dist_path = out_dir / "crop_count_distribution.csv"
    _write_csv(dist_path, dist)

    dist_summary = _distribution_summary(summary, sizes)
    dist_sum_path = out_dir / "crop_count_summary.csv"
    _write_csv(dist_sum_path, dist_summary)

    per_path = None
    if a.per_image:
        per_path = out_dir / "crop_counts_per_image.csv"
        _write_csv(per_path, rows)

    _plot_distribution(out_dir / "crop_count_distribution.png", dist, sizes, bins)
    _plot_totals(out_dir / "crop_totals_by_size.png", summary, sizes)

    print(f"\n{'dataset':35s} {'size':>5s} {'Bilder':>7s} {'zu klein':>9s} "
          f"{'Crops noPad':>12s} {'Crops pad':>10s}")
    for r in summary:
        if r["dataset"] == "__TOTAL__":
            print("-" * 90)
        print(f"{r['dataset']:35s} {r['size']:5d} {r['n_images']:7d} {r['n_images_too_small']:9d} "
              f"{r['total_crops_no_pad']:12d} {r['total_crops_pad']:10d}")
    print(f"\nCSV: {csv_path}")
    print(f"Verteilung: {dist_path} / {dist_sum_path}")
    if per_path:
        print(f"Per-Image: {per_path}")
    if Image is not None:
        print(f"PNGs: {out_dir / 'crop_count_distribution.png'} / {out_dir / 'crop_totals_by_size.png'}")


if __name__ == "__main__":
    main()
