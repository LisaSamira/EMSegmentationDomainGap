"""Epochen-basiertes Training + Evaluation (Foreground-IoU, Dice) mit Zeitmessung und W&B-Logging.

Einzelner Lauf:
    python scripts/train.py --datasets "Bleck2018_SoleusBV2" --train_size 25 --wandb_mode offline
Mit einer Experiment-Config (configs/experiment/<name>.yaml):
    python scripts/train.py --experiment s01_datasize_448 --train_size 25

Alle Keys aus configs/default.yaml sind als --key wert überschreibbar (auch durch einen wandb-Sweep).
Schichtung: default.yaml < backbone < experiment < CLI. Pfade: siehe src/paths.py (SDG_WORKSPACE, DATA_ROOT).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_args  # noqa: E402
from src.training.trainer import run  # noqa: E402

if __name__ == "__main__":
    run(parse_args(description=__doc__))
