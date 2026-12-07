"""Zentrale Pfade. Alles Große (Daten, Runs, Logs, W&B, Analysen) liegt im Workspace, nicht im Repo.

Umgebungsvariablen:
    SDG_WORKSPACE   Wurzel des Workspaces.
                    Default: /pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap (falls vorhanden)
    DATA_ROOT       Ordner mit den Sub-Datensätzen (cem_mitolab) oder ein übergeordneter Ordner
                    (data/ oder data/EMPIAR-11037/).
                    Default: $SDG_WORKSPACE/data/EMPIAR-11037/cem_mitolab

Ohne SDG_WORKSPACE wird DEFAULT_WORKSPACE verwendet, falls es existiert; sonst wird alles unterhalb des
Repo-Ordners angelegt.

W&B: wandb legt seine Dateien in <WANDB_DIR>/wandb/ ab. configure_wandb_dir() setzt WANDB_DIR deshalb auf den
Workspace selbst, sodass die Dateien in $SDG_WORKSPACE/wandb/ landen.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
STUDIES_DIR = REPO_ROOT / "studies"

DEFAULT_WORKSPACE = Path("/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap")
_DATA_SUBPATH = Path("data/EMPIAR-11037/cem_mitolab")


def workspace() -> Path | None:
    v = os.environ.get("SDG_WORKSPACE")
    if v:
        return Path(v).expanduser()
    return DEFAULT_WORKSPACE if DEFAULT_WORKSPACE.is_dir() else None


def _base() -> Path:
    return workspace() or REPO_ROOT


def runs_dir() -> Path:
    return _base() / "runs"


def logs_dir() -> Path:
    return _base() / "logs"


def wandb_dir() -> Path:
    return _base() / "wandb"


def preview_dir() -> Path:
    return _base() / "preview_output"


def analysis_dir() -> Path:
    return _base() / "dataset_analysis"


def _is_collection(p: Path) -> bool:
    """True, wenn p direkt Sub-Datensätze mit images/ und masks/ enthält."""
    return p.is_dir() and any(
        d.is_dir() and (d / "images").is_dir() and (d / "masks").is_dir()
        for d in p.iterdir()
    )


def _resolve_data_root(p: Path) -> Path:
    """Akzeptiert auch übergeordnete Ordner (data/, data/EMPIAR-11037/) und findet cem_mitolab."""
    if not p.is_dir():
        return p
    for candidate in (p, p / "EMPIAR-11037" / "cem_mitolab", p / "cem_mitolab"):
        if _is_collection(candidate):
            return candidate
    return p


def resolve_data_root(p: str | Path | None) -> Path:
    """Öffentlicher Wrapper: löst --data_root/--root-Pfade genauso auf wie DATA_ROOT."""
    if p is None or str(p).strip() == "":
        return data_root()
    return _resolve_data_root(Path(p).expanduser())


def collection_root(p: str | Path | None) -> Path:
    """Wie resolve_data_root, entfernt aber einen Datensatz-Ordner (mit images/ und masks/)."""
    root = resolve_data_root(p)
    if (root / "images").is_dir() and (root / "masks").is_dir():
        return root.parent
    return root


def data_root() -> Path:
    v = os.environ.get("DATA_ROOT")
    root = Path(v).expanduser() if v else _base() / _DATA_SUBPATH
    return _resolve_data_root(root)


def configure_wandb_dir() -> None:
    """Setzt WANDB_DIR auf den Workspace (nur wenn ein Workspace existiert und WANDB_DIR noch nicht gesetzt ist)."""
    ws = workspace()
    if ws is not None:
        ws.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WANDB_DIR", str(ws))
