"""Visualisiert crop_count_distribution.csv und crop_count_summary.csv als SVG.

Reine Standardbibliothek, kein matplotlib/PIL nötig. Die SVGs lassen sich direkt
im Browser öffnen.

Beispiel:
    python scripts/plot_crop_counts.py --in_dir $SDG_WORKSPACE/dataset_analysis/ZZ_crop_counts
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402

COLORS = {"no_pad": "#4678c8", "pad": "#dc8228"}


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _svg_text(x, y, text, size=12, anchor="start", weight="normal", fill="#000"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">'
            f'{escape(str(text))}</text>')


def _svg_rect(x, y, w, h, fill, stroke="none"):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0, w):.1f}" height="{max(0, h):.1f}" fill="{fill}" stroke="{stroke}"/>'


def _write_svg(path: Path, width: int, height: int, parts: list[str]) -> None:
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'<rect width="100%" height="100%" fill="#ffffff"/>\n'
        + "\n".join(parts) + "\n</svg>\n"
    )


def plot_distribution(in_dir: Path) -> Path:
    rows = _read_csv(in_dir / "crop_count_distribution.csv")
    sizes = sorted({int(r["size"]) for r in rows})
    bins = list(dict.fromkeys(r["bin"] for r in rows))
    variants = ["no_pad", "pad"]
    data = {(int(r["size"]), r["variant"], r["bin"]): int(r["n_datasets"]) for r in rows}

    width, panel_h = 1200, 300
    height = 50 + panel_h * len(sizes)
    parts = [_svg_text(20, 25, "Crop-Count-Verteilung: Anzahl Datensätze pro Crop-Anzahl", 18, weight="bold")]
    for si, size in enumerate(sizes):
        top = 40 + si * panel_h
        left, right, plot_top, plot_h = 90, 30, top + 20, 200
        plot_w = width - left - right
        maxv = max([data.get((size, v, b), 0) for v in variants for b in bins] + [1])
        parts.append(_svg_text(20, top, f"{size}x{size}", 14, weight="bold"))
        parts.append(_svg_text(20, top + 16, "stride_frac=0.5", 10, fill="#555"))
        # y grid + labels
        for tick in (0, maxv // 2, maxv):
            y = plot_top + plot_h - plot_h * tick / maxv
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#dddddd"/>')
            parts.append(_svg_text(left - 8, y + 4, tick, 10, anchor="end", fill="#444"))
        # bars
        group_w = plot_w / max(1, len(bins))
        bar_w = group_w * 0.34
        for bi, bin_label in enumerate(bins):
            for vi, variant in enumerate(variants):
                v = data.get((size, variant, bin_label), 0)
                h = plot_h * v / maxv if maxv else 0
                x = left + bi * group_w + group_w * 0.08 + vi * bar_w
                y = plot_top + plot_h - h
                parts.append(_svg_rect(x, y, bar_w, h, COLORS[variant]))
                parts.append(_svg_text(x + bar_w / 2, max(plot_top + 8, y - 4), v, 9, anchor="middle"))
            parts.append(_svg_text(left + bi * group_w + group_w / 2, plot_top + plot_h + 16,
                                   bin_label, 9, anchor="middle"))
        parts.append(f'<line x1="{left}" y1="{plot_top + plot_h}" x2="{left + plot_w}" '
                     f'y2="{plot_top + plot_h}" stroke="#000"/>')
        parts.append(f'<line x1="{left}" y1="{plot_top}" x2="{left}" y2="{plot_top + plot_h}" stroke="#000"/>')
        parts.append(_svg_text(left + plot_w / 2, plot_top + plot_h + 40, "Crops pro Datensatz", 11, anchor="middle"))
        parts.append(_svg_text(14, plot_top + plot_h / 2, "Datensätze", 11, anchor="middle"))
    # legend
    lx = width - 240
    parts.append(_svg_rect(lx, 12, 14, 14, COLORS["no_pad"]))
    parts.append(_svg_text(lx + 20, 24, "ohne Padding", 11))
    parts.append(_svg_rect(lx + 120, 12, 14, 14, COLORS["pad"]))
    parts.append(_svg_text(lx + 140, 24, "mit Padding", 11))
    out = in_dir / "crop_count_distribution.svg"
    _write_svg(out, width, height, parts)
    return out


def plot_totals(in_dir: Path) -> Path:
    rows = _read_csv(in_dir / "crop_count_summary.csv")
    sizes = sorted({int(r["size"]) for r in rows})
    data = {(int(r["size"]), r["variant"]): int(r["total_crops"]) for r in rows}
    variants = ["no_pad", "pad"]
    width, height = 1000, 430
    left, right, top, bottom = 100, 30, 60, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    vals = [max(1, data.get((s, v), 0)) for s in sizes for v in variants]
    max_log = max(math.log10(v) for v in vals)
    parts = [_svg_text(20, 25, "Gesamtzahl möglicher Crops pro Input-Größe", 18, weight="bold")]
    group_w = plot_w / len(sizes)
    bar_w = group_w * 0.32
    for si, size in enumerate(sizes):
        for vi, variant in enumerate(variants):
            v = data.get((size, variant), 0)
            h = plot_h * math.log10(max(1, v)) / max_log if max_log else 0
            x = left + si * group_w + group_w * 0.12 + vi * bar_w
            y = top + plot_h - h
            parts.append(_svg_rect(x, y, bar_w, h, COLORS[variant]))
            parts.append(_svg_text(x + bar_w / 2, max(top + 8, y - 5), f"{v:,}", 10, anchor="middle"))
        parts.append(_svg_text(left + si * group_w + group_w / 2, top + plot_h + 20, f"{size}x{size}", 12, anchor="middle"))
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#000"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#000"/>')
    for tick in range(0, int(max_log) + 1):
        y = top + plot_h - plot_h * tick / max_log if max_log else top + plot_h
        parts.append(f'<line x1="{left - 5}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="#000"/>')
        parts.append(_svg_text(left - 8, y + 4, f"10^{tick}", 9, anchor="end"))
    parts.append(_svg_text(left + plot_w / 2, height - 25, "Input-Größe", 11, anchor="middle"))
    parts.append(_svg_text(18, top + plot_h / 2, "Crops (log)", 11, anchor="middle"))
    lx = width - 240
    parts.append(_svg_rect(lx, 12, 14, 14, COLORS["no_pad"]))
    parts.append(_svg_text(lx + 20, 24, "ohne Padding", 11))
    parts.append(_svg_rect(lx + 120, 12, 14, 14, COLORS["pad"]))
    parts.append(_svg_text(lx + 140, 24, "mit Padding", 11))
    out = in_dir / "crop_totals_by_size.svg"
    _write_svg(out, width, height, parts)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in_dir", default=str(paths.analysis_dir() / "ZZ_crop_counts"),
                   help="Ordner mit crop_count_distribution.csv / crop_count_summary.csv")
    a = p.parse_args()
    in_dir = Path(a.in_dir)
    if not (in_dir / "crop_count_distribution.csv").is_file():
        raise SystemExit(f"Datei nicht gefunden: {in_dir / 'crop_count_distribution.csv'}")
    dist = plot_distribution(in_dir)
    totals = plot_totals(in_dir)
    print(f"SVG: {dist}")
    print(f"SVG: {totals}")


if __name__ == "__main__":
    main()
