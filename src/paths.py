"""Zentrale Pfade. Alles Große (Daten, Runs, Logs, W&B, Analysen) liegt im Workspace, nicht im Repo.

Umgebungsvariablen:
    SDG_WORKSPACE   Wurzel des Workspaces, z. B. /pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap
    DATA_ROOT       Ordner mit den Sub-Datensätzen (cem_mitolab).
                    Default: $SDG_WORKSPACE/data/EMPIAR-11037/data/cem_mitolab

Ohne SDG_WORKSPACE (z. B. auf dem Laptop) wird alles unterhalb des Repo-Ordners angelegt.

W&B: wandb legt seine Dateien in <WANDB_DIR>/wandb/ ab. configure_wandb_dir() setzt WANDB_DIR deshalb auf den
Workspace selbst, sodass die Dateien in $SDG_WORKSPACE/wandb/ landen.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
STUDIES_DIR = REPO_ROOT / "studies"

_DATA_SUBPATH = Path("data/EMPIAR-11037/data/cem_mitolab")


def workspace() -> Path | None:
    v = os.environ.get("SDG_WORKSPACE")
    return Path(v).expanduser() if v else None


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


def data_root() -> Path:
    v = os.environ.get("DATA_ROOT")
    return Path(v).expanduser() if v else _base() / _DATA_SUBPATH


def configure_wandb_dir() -> None:
    """Setzt WANDB_DIR auf den Workspace (nur wenn SDG_WORKSPACE gesetzt und WANDB_DIR noch nicht gesetzt ist)."""
    ws = workspace()
    if ws is not None:
        ws.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WANDB_DIR", str(ws))
