"""Config-Handling.

Schichtung (spätere überschreibt frühere):
    configs/default.yaml  <  configs/backbone/<name>.yaml  <  configs/experiment/<name>.yaml  <  CLI (--key wert)

Alle Keys aus default.yaml sind als --key wert überschreibbar (auch durch einen wandb-Sweep).
Datensatz-Eigenschaften liegen in configs/data/<datensatz>.yaml.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

from src import paths


def _read_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _find(group: str, name: str) -> Path:
    """configs/<group>/<name>.yaml; alternativ darf name direkt ein Pfad zu einer YAML-Datei sein."""
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.is_file():
        return p
    f = paths.CONFIG_DIR / group / f"{name}.yaml"
    if not f.is_file():
        avail = sorted(x.stem for x in (paths.CONFIG_DIR / group).glob("*.yaml"))
        raise FileNotFoundError(f"configs/{group}/{name}.yaml nicht gefunden. Vorhanden: {avail}")
    return f


def load_defaults(experiment: str | None = None, backbone: str | None = None) -> dict:
    """default.yaml + Backbone + Experiment zu einem Dict zusammensetzen (noch ohne CLI-Overrides)."""
    base = _read_yaml(paths.CONFIG_DIR / "default.yaml")
    exp = _read_yaml(_find("experiment", experiment)) if experiment else {}
    bb_name = backbone or exp.get("backbone") or base["backbone"]
    bb = _read_yaml(_find("backbone", bb_name))
    unknown = set(exp) - set(base) - set(bb)
    if unknown:
        raise KeyError(f"Experiment '{experiment}': unbekannte Keys {sorted(unknown)} (Tippfehler?)")
    cfg = {**base, **bb, **exp}
    cfg["backbone"] = bb_name
    cfg["experiment"] = experiment
    return cfg


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "t", "yes", "y")


def build_parser(defaults: dict, description: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in defaults.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=str2bool, default=v)
        elif v is None:
            p.add_argument(f"--{k}", type=str, default=None)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    return p


def resolve_paths(cfg: dict) -> dict:
    """Leere Pfade (null) mit den Workspace-Defaults aus src/paths.py füllen."""
    cfg = dict(cfg)
    cfg["data_root"] = str(paths.collection_root(cfg.get("data_root") or paths.data_root()))
    if not cfg.get("out_dir"):
        cfg["out_dir"] = str(paths.runs_dir())
    return cfg


def parse_args(argv: list[str] | None = None, description: str | None = None) -> dict:
    """CLI -> fertige Config. --experiment und --backbone werden zuerst gelesen, da sie die Defaults bestimmen."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--experiment", default=None)
    pre.add_argument("--backbone", default=None)
    known, _ = pre.parse_known_args(argv)
    defaults = load_defaults(known.experiment, known.backbone)
    return resolve_paths(vars(build_parser(defaults, description).parse_args(argv)))


def parse_override(defaults: dict, item: str) -> tuple[str, object]:
    """'key=wert' -> (key, wert) mit dem Typ des Default-Werts (für sweep --set)."""
    k, v = item.split("=", 1)
    if k not in defaults:
        raise KeyError(f"--set {k}: unbekannter Key. Erlaubt: {list(defaults)}")
    d = defaults[k]
    return k, (str2bool(v) if isinstance(d, bool) else (type(d)(v) if d is not None else v))


# --------------------------------------------------------------------------- #
# Datensatz-Configs (configs/data/<datensatz>.yaml)
# --------------------------------------------------------------------------- #
def load_data_config(name: str) -> dict | None:
    f = paths.CONFIG_DIR / "data" / f"{name}.yaml"
    return _read_yaml(f) if f.is_file() else None


def derive_tag(first: str) -> str:
    """Fallback-Kurzname, z. B. 'Bleck2018_SoleusBV2' -> 'Bleck2018'."""
    tag = first.split("_")[0]
    tag = re.sub(r"[^A-Za-z0-9.-]+", "", tag)
    return tag or "dataset"


def dataset_tag(datasets: str | list[str] | None) -> str:
    """Kurzer Datensatzname für Ordnernamen. Bevorzugt `tag` aus configs/data/<datensatz>.yaml."""
    if not datasets:
        return "all"
    if isinstance(datasets, str):
        datasets = datasets.split(",")
    first = str(datasets[0]).strip()
    cfg = load_data_config(first)
    if cfg and cfg.get("tag"):
        return str(cfg["tag"])
    return derive_tag(first)
