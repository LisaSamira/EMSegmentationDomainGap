"""Bild/Masken-Paare finden (CEM-MitoLab-Ordnerstruktur: <root>/<sub_dataset>/{images,masks}/<name>.tiff)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

from src.data.tiff_io import TIFF_EXTS, natural_sort_key


@dataclass(frozen=True)
class Pair:
    image: Path
    mask: Path
    dataset: str

    @property
    def name(self) -> str:
        return f"{self.dataset}/{self.image.name}"


def _list_tiffs(folder: Path) -> list[Path]:
    return sorted(
        (p for p in folder.iterdir() if p.suffix.lower() in TIFF_EXTS),
        key=lambda p: natural_sort_key(p.name),
    )


def list_datasets(root: str | Path) -> dict[str, int]:
    """Alle Sub-Datensätze (Ordner mit images/ und masks/) samt Bildanzahl."""
    root = Path(root)
    out = {}
    for d in sorted(
        (p for p in root.iterdir() if p.is_dir()),
        key=lambda p: natural_sort_key(p.name),
    ):
        if (d / "images").is_dir() and (d / "masks").is_dir():
            out[d.name] = len(_list_tiffs(d / "images"))
    return out


def parse_dataset_arg(datasets: str | list[str] | None) -> list[str] | None:
    """'all' / None -> None (= alle). Komma-getrennter String oder Liste -> Liste."""
    if datasets is None:
        return None
    if isinstance(datasets, str):
        datasets = [d.strip() for d in datasets.split(",") if d.strip()]
    if not datasets or [d.lower() for d in datasets] == ["all"]:
        return None
    return list(datasets)


def discover_pairs(root: str | Path, datasets: str | list[str] | None = None) -> list[Pair]:
    root = Path(root)
    names = parse_dataset_arg(datasets) or list(list_datasets(root).keys())
    pairs: list[Pair] = []
    for ds in names:
        img_dir, mask_dir = root / ds / "images", root / ds / "masks"
        if not img_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"{ds}: images/ oder masks/ fehlt unter {root / ds}")
        missing = 0
        for img in _list_tiffs(img_dir):
            mask = mask_dir / img.name
            if mask.exists():
                pairs.append(Pair(img, mask, ds))
            else:
                missing += 1
        if missing:
            warnings.warn(f"{ds}: {missing} Bilder ohne passende Maske übersprungen")
    if not pairs:
        raise RuntimeError(f"Keine Bild/Masken-Paare unter {root} gefunden.")
    return pairs
