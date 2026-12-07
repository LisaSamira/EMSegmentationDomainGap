"""Daten-Pipeline für binäre Mitochondrien-Segmentierung (2D) auf CEM-MitoLab-artigen Ordnern.

Erwartete Struktur (EMPIAR-11037, bereits in 2D-TIFFs konvertiert):

    <data_root>/                      # z. B. $DATA_ROOT
        <sub_dataset>/images/<name>.tiff
        <sub_dataset>/masks/<name>.tiff      # gleicher Dateiname wie das Bild

Sub-Datensätze auflisten:  python scripts/list_datasets.py --min_images 100
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode

from src.data.crops import extract_crop, summarize_crops
from src.data.pairs import Pair, discover_pairs
from src.data.sizes import select_pairs_by_size, size_rows, summarize_sizes
from src.data.splits import make_splits
from src.data.tiff_io import load_tiff


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_float01(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


DEFAULT_AUG = dict(flip=True, rot90=True, rot_deg=0.0, intensity=0.2)


class MitoDataset(Dataset):
    """Liefert dict(image [3,S,S] normalisiert, mask [1,S,S] in {0,1}, name).

    input_mode:
      "resize":        ganzes Bild auf S x S skaliert (Verhalten v1.0, unverändert).
      "crop":          ein S x S Crop aus dem Originalbild (kein Resampling); zu kleine Bilder
                       werden mit dem Bildmittelwert gepaddet (Maske 0).
      "crop_reflect":  wie "crop", aber zu kleine Bilder werden mit Reflection-Padding
                       auf mindestens S x S erweitert (Bild und Maske gleich).
      crop_min_fg = Mindestanteil Vordergrund im Crop, crop_seed = Seed der Crop-Auswahl.
    """

    def __init__(self, pairs: list[Pair], img_size: int = 448, train: bool = False,
                 aug: dict | None = None, cache: bool = True,
                 input_mode: str = "resize", crop_min_fg: float = 0.05, crop_seed: int = 0):
        if input_mode not in ("resize", "crop", "crop_reflect"):
            raise ValueError(f"input_mode muss 'resize', 'crop' oder 'crop_reflect' sein, nicht {input_mode!r}")
        self.pairs, self.size, self.train = pairs, img_size, train
        self.input_mode, self.crop_min_fg, self.crop_seed = input_mode, crop_min_fg, crop_seed
        self.pad_mode = "reflect" if input_mode == "crop_reflect" else "mean"
        self.crop_meta: dict[str, dict] = {}  # Bildname -> Crop-/Padding-Infos (nur Crop-Modi)
        self.aug = {**DEFAULT_AUG, **(aug or {})}
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        self._cache = [self._load(p) for p in pairs] if cache else None

    def _load_crop(self, pair: Pair):
        img = _to_float01(load_tiff(pair.image))  # Normierung über das GANZE Bild, dann croppen
        msk = load_tiff(pair.mask) > 0            # Instanzen -> binär
        img, msk, meta = extract_crop(img, msk, self.size, self.crop_min_fg, pair.name, self.crop_seed,
                                      pad_mode=self.pad_mode)
        self.crop_meta[pair.name] = meta
        return torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(np.ascontiguousarray(msk))[None]

    def _load(self, pair: Pair):
        if self.input_mode in ("crop", "crop_reflect"):
            return self._load_crop(pair)
        img = torch.from_numpy(_to_float01(load_tiff(pair.image)))[None]
        msk = torch.from_numpy((load_tiff(pair.mask) > 0).astype(np.float32))[None]  # Instanzen -> binär
        size = [self.size, self.size]
        img = TF.resize(img, size, interpolation=InterpolationMode.BILINEAR, antialias=True)
        msk = TF.resize(msk, size, interpolation=InterpolationMode.NEAREST)
        return img.clamp_(0, 1), msk

    def _augment(self, img: torch.Tensor, msk: torch.Tensor):
        a = self.aug
        if a["flip"]:
            if torch.rand(()) < 0.5:
                img, msk = img.flip(-1), msk.flip(-1)
            if torch.rand(()) < 0.5:
                img, msk = img.flip(-2), msk.flip(-2)
        if a["rot90"]:
            k = int(torch.randint(0, 4, ()))
            img, msk = torch.rot90(img, k, (-2, -1)), torch.rot90(msk, k, (-2, -1))
        if a["rot_deg"] > 0 and torch.rand(()) < 0.5:
            ang = float((torch.rand(()) * 2 - 1) * a["rot_deg"])
            img = TF.rotate(img, ang, interpolation=InterpolationMode.BILINEAR, fill=[float(img.mean())])
            msk = TF.rotate(msk, ang, interpolation=InterpolationMode.NEAREST, fill=[0.0])
        if a["intensity"] > 0 and torch.rand(()) < 0.5:  # leichter Kontrast-/Helligkeits-Jitter
            s = a["intensity"]
            c = 1 + (torch.rand(()) * 2 - 1) * s
            b = (torch.rand(()) * 2 - 1) * s * 0.5
            mu = img.mean()
            img = ((img - mu) * c + mu + b).clamp(0, 1)
        return img.contiguous(), msk.contiguous()

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        img, msk = self._cache[i] if self._cache is not None else self._load(self.pairs[i])
        if self.train:
            img, msk = self._augment(img.clone(), msk.clone())
        img = (img.expand(3, -1, -1) - self.mean) / self.std
        return {"image": img, "mask": msk, "name": self.pairs[i].name}


def _worker_init(worker_id: int):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def get_dataloaders(cfg: dict):
    """Baut train/val/test-Loader aus einer Config. Gibt (loaders, info) zurück.

    info enthält Bildanzahlen und die Dateilisten aller drei Splits (train/val/test).
    """
    all_pairs = discover_pairs(cfg["data_root"], cfg.get("datasets"))
    input_mode = cfg.get("input_mode", "resize")
    img_size = int(cfg["img_size"])
    cache = cfg.get("cache_data", True)
    nw = cfg.get("num_workers", 4)
    size_selection = None
    pairs = all_pairs
    required_total = cfg.get("native_size_min_total")
    if required_total is None:
        required_total = cfg["train_size"] + cfg["val_size"] + cfg["test_size"]
    required_total = int(required_total)
    if input_mode == "crop_reflect":
        # Neue Strategie: bevorzugt Bilder >= img_size; nur bei Bedarf kleine Bilder dazu.
        size_selection = select_pairs_by_size(
            all_pairs, img_size, required_total,
            prefer_large=bool(cfg.get("prefer_native_size", True)),
        )
        pairs = size_selection.pairs

    splits = make_splits(pairs, cfg["train_size"], cfg["val_size"], cfg["test_size"],
                         cfg.get("split_seed", 0), cfg.get("split_mode", "contiguous"))
    aug = dict(flip=cfg.get("aug_flip", True), rot90=cfg.get("aug_rot90", True),
               rot_deg=cfg.get("aug_rot_deg", 0.0), intensity=cfg.get("aug_intensity", 0.2))
    datasets: dict[str, MitoDataset] = {}
    gen = torch.Generator().manual_seed(cfg.get("seed", 0))

    def make(name, train):
        ds = MitoDataset(splits[name], img_size, train=train, aug=aug, cache=cache,
                         input_mode=input_mode, crop_min_fg=cfg.get("crop_min_fg", 0.05),
                         crop_seed=cfg.get("crop_seed", 0))
        datasets[name] = ds
        return DataLoader(ds, batch_size=cfg["batch_size"] if train else max(cfg["batch_size"], 8),
                          shuffle=train, num_workers=nw, pin_memory=torch.cuda.is_available(),
                          persistent_workers=nw > 0, worker_init_fn=_worker_init,
                          generator=gen if train else None)

    loaders = {k: make(k, k == "train") for k in ("train", "val", "test")}
    info = {
        "input_mode": input_mode,
        "img_size": img_size,
        "n_total_discovered": len(all_pairs),
        "n_total_available": len(pairs),
        "n": {k: len(v) for k, v in splits.items()},
        "datasets_in_train": sorted({p.dataset for p in splits["train"]}),
        "train_files": [p.name for p in splits["train"]],
        "val_files": [p.name for p in splits["val"]],
        "test_files": [p.name for p in splits["test"]],
    }
    if size_selection is not None:
        info["size_selection"] = size_selection.stats
        info["size_stats"] = {
            split: summarize_sizes(splits[split], size_selection.sizes, img_size)
            for split in ("train", "val", "test")
        }
        size_meta = []
        for split in ("train", "val", "test"):
            size_meta.extend(size_rows(splits[split], size_selection.sizes, img_size, split))
        if cache:
            for row in size_meta:
                meta = datasets[row["split"]].crop_meta.get(row["image"])
                if meta:
                    row.update({
                        "crop_y": int(meta["y"]),
                        "crop_x": int(meta["x"]),
                        "crop_size": int(meta["size"]),
                        "crop_fg_frac": round(float(meta["fg_frac"]), 6),
                        "crop_fallback": bool(meta["fallback"]),
                    })
        info["size_meta"] = size_meta
    if input_mode in ("crop", "crop_reflect") and cache:
        # Crop-Infos nur mit Cache verfügbar (dort wird jedes Bild genau einmal geladen).
        info["crop_stats"] = {k: summarize_crops(list(datasets[k].crop_meta.values())) for k in loaders}
        info["crop_boxes"] = {
            split: [
                {"image": name, "y": int(m["y"]), "x": int(m["x"]), "size": int(m["size"]),
                 "fg_frac": round(float(m["fg_frac"]), 6), "fallback": bool(m["fallback"]),
                 "padded": bool(m["padded"]), "pad_h": int(m.get("pad_h", 0)),
                 "pad_w": int(m.get("pad_w", 0))}
                for name, m in datasets[split].crop_meta.items()
            ]
            for split in ("train", "val", "test")
        }
    return loaders, info
