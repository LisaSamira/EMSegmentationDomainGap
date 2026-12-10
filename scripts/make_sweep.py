"""W&B-Sweep pro Trainingsgröße (15, 25, 50, 100, 200, 400).

Suchraum: studies/s01_datasize/sweep_space.yaml (modular editierbar).

Alles in einem Prozess (sequentiell):
    python scripts/make_sweep.py --experiment s01_datasize_448 --datasets "Bleck2018_SoleusBV2" --count 25

Nur Sweeps anlegen und Agents separat starten (z. B. SLURM, parallel):
    python scripts/make_sweep.py --create_only --experiment s01_datasize_448 --datasets "..." \\
        --record studies/s01_datasize/sweeps.csv
    # gibt `wandb agent <entity/project/id>` je Größe aus; --record hängt die Sweep-IDs an die CSV an

Feste Hyperparameter überschreiben:  --set epochs=50 --set img_size=224 --set split_mode=contiguous
Studie s02 (Crop, mehrere Input-Größen): siehe slurm/create_sweeps_s02.sh
"""
from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

import wandb
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.config import load_defaults, parse_override  # noqa: E402


def load_space(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_sweep_config(space: dict, train_size: int, fixed: dict, input_mode: str = "resize",
                       img_size: int = 448) -> dict:
    params = dict(space["parameters"])
    params.update(space.get("per_train_size", {}).get(train_size, {}))
    params.update({k: {"value": v} for k, v in fixed.items() if v is not None})
    params["train_size"] = {"value": train_size}

    dataset_name = fixed.get("datasets", "unknown")

    cfg = {
        "name": f"datasize-{train_size}-{dataset_name}-{input_mode}{img_size}",
        "method": space.get("method", "bayes"),
        "metric": space["metric"],
        "parameters": params,
        "program": "scripts/train.py",
    }
    if "early_terminate" in space:
        cfg["early_terminate"] = space["early_terminate"]
    return cfg


def parse_set(items: list[str], defaults: dict) -> dict:
    return dict(parse_override(defaults, it) for it in (items or []))


def record_sweep(csv_path: str, study: str, dataset: str, input_mode: str, img_size: int,
                 train_size: int, sweep_id: str) -> None:
    p = Path(csv_path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(["study", "dataset", "input_mode", "img_size", "train_size", "sweep_id"])
        w.writerow([study, dataset, input_mode, img_size, train_size, sweep_id])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default=str(paths.STUDIES_DIR / "s01_datasize" / "sweep_space.yaml"))
    ap.add_argument("--experiment", default=None,
                    help="Name aus configs/experiment/ (wird als fester Wert an alle Runs weitergegeben)")
    ap.add_argument("--train_sizes", type=int, nargs="+", default=[15, 25, 50, 100, 200, 400])
    ap.add_argument("--count", type=int, default=25, help="Läufe pro Sweep (pro Trainingsgröße)")
    ap.add_argument("--data_root", default=str(paths.data_root()),
                    help="Default: $DATA_ROOT bzw. <Workspace>/data/EMPIAR-11037/cem_mitolab (siehe src/paths.py)")
    ap.add_argument("--datasets", default="Bleck2018_SoleusBV2", help="Genau ein Sub-Datensatz (z. B. 'Bleck2018_SoleusBV2'). Datensätze nicht mischen!")
    ap.add_argument("--project", default=None, help="Default: wandb_project aus der Config")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--create_only", action="store_true")
    ap.add_argument("--record", default=None, metavar="CSV",
                    help="Sweep-IDs (study,dataset,input_mode,img_size,train_size,sweep_id) an diese CSV anhängen")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="feste Config-Werte")
    a = ap.parse_args()

    defaults = load_defaults(a.experiment)
    data_root = str(paths.collection_root(a.data_root))
    project = a.project or defaults["wandb_project"]

    if not a.datasets or a.datasets.lower() == "all" or "," in a.datasets:
        warnings.warn(
            f"Achtung: Es sollte genau ein Sub-Datensatz gewählt werden (aktuell: '{a.datasets}'), "
            "um Domänen im Sinne von 'What makes EM datasets different?' nicht zu vermischen!"
        )

    space = load_space(a.space)
    fixed = {"data_root": data_root, "datasets": a.datasets, "experiment": a.experiment,
             "wandb_project": project, "wandb_entity": a.entity, **parse_set(a.set, defaults)}

    eff = {**defaults, **parse_set(a.set, defaults)}  # effektive Werte: Defaults < Experiment < --set
    input_mode, img_size = eff["input_mode"], int(eff["img_size"])
    print(f"[sweep] experiment={a.experiment} dataset={a.datasets} input_mode={input_mode} img_size={img_size}")

    sweep_ids = {}
    for n in a.train_sizes:
        sid = wandb.sweep(build_sweep_config(space, n, fixed, input_mode, img_size), project=project, entity=a.entity)
        sweep_ids[n] = sid
        print(f"[sweep] train_size={n}: {sid}")
        if a.record:
            record_sweep(a.record, a.experiment or "unknown", a.datasets, input_mode, img_size, n, sid)
        if a.create_only:
            ent = a.entity or "<entity>"
            print(f"        wandb agent {ent}/{project}/{sid} --count {a.count}")
            continue
        from src.training.trainer import run  # lazy: --create_only braucht kein torch
        wandb.agent(sid, function=run, count=a.count, project=project, entity=a.entity)

    print("\nSweep-IDs:", sweep_ids)


if __name__ == "__main__":
    main()
