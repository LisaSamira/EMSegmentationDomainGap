# EMSegmentationDomainGap

Code für die Masterarbeit *„What makes EM datasets different?“*: Segmentierung von Mitochondrien in 2D-EM-Daten (CEM-MitoLab, EMPIAR-11037) mit eingefrorenem Foundation-Backbone (DINOv3) und leichtem trainierbarem Conv-Head.

## Struktur

```
src/                  wiederverwendbarer Code (importierbar, ohne Experiment-Einstellungen)
  paths.py            alle Pfade (Workspace, Daten, Runs, W&B), gesteuert über Umgebungsvariablen
  config.py           Config-Schichtung und CLI
  data/               tiff_io.py, pairs.py (Dateien finden), splits.py, crops.py (Crop-Auswahl),
                      dataset.py (Dataset, DataLoader)
  models/model.py     Backbone + Light Head, MODEL_REGISTRY
  training/           trainer.py (Trainingsschleife), components.py (Loss, Scheduler)
  evaluation/         metrics.py (IoU, Dice)
scripts/              Startknöpfe: train.py, make_sweep.py, list_datasets.py, make_data_configs.py,
                      preview.py, dataset_analysis.py, check_crops.py
configs/              Einstellungen als YAML
  default.yaml          Standardwerte (früher DEFAULTS in train.py)
  backbone/             frozen Backbones
  data/                 eine Datei pro Datensatz (Name, Kurz-Tag)
  experiment/           feste Einstellungen je Studie
studies/<studie>/     eine Forschungsfrage: README, Sweep-Suchraum, Sweep-IDs, später Analyse und Ergebnistabellen
slurm/                sbatch-Template und Submit-Skript
docs/experiment_log.md  Tagebuch aller Studien
tests/                schnelle Tests ohne GPU
```

Merkregel: neue Funktion → `src/`, neue Einstellung → `configs/`, neue Frage → `studies/`.

Große Ordner (`wandb/`, `logs/`, `runs/`, `preview_output/`, `dataset_analysis/`, `data/`) liegen **nicht** im Repo, sondern im Workspace.

## Einrichtung

```bash
# in ~/.bashrc
export SDG_WORKSPACE=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap
# optional, falls die Daten woanders liegen als $SDG_WORKSPACE/data/EMPIAR-11037/cem_mitolab:
# export DATA_ROOT=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/data/EMPIAR-11037/cem_mitolab

pip install -r requirements.txt
wandb login
huggingface-cli login   # DINOv3 ist ein gated Modell: Zugriff vorher auf HuggingFace beantragen
```

Benötigt wird `transformers>=4.56` (DINOv3-Unterstützung). `facebook/dinov3-vitl16-pretrain-lvd1689m` ist gated: Zugriff unter [huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) mit „Agree and access repository“ anfordern und ein Read-Token (`huggingface-cli login` oder `export HF_TOKEN=...`) verwenden.

Ohne `SDG_WORKSPACE` wird `/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap` verwendet, falls es existiert; sonst werden alle Ordner unterhalb des Repos angelegt.

| Was | Ort |
| --- | --- |
| Rohdaten | `$DATA_ROOT` (Default `$SDG_WORKSPACE/data/EMPIAR-11037/cem_mitolab`) |
| Runs (Checkpoints, `results.json`, `split.json`) | `$SDG_WORKSPACE/runs/` |
| W&B-Dateien | `$SDG_WORKSPACE/wandb/` (über `WANDB_DIR`) |
| SLURM-Logs | `$SDG_WORKSPACE/logs/` |
| Vorschau / Datensatz-Analyse | `$SDG_WORKSPACE/preview_output/`, `$SDG_WORKSPACE/dataset_analysis/` |

## Benutzung

Alle Skripte werden aus dem Repo-Ordner gestartet (`python scripts/<name>.py`); ein `pip install` des Pakets ist nicht nötig.

```bash
# Sub-Datensätze auflisten
python scripts/list_datasets.py --min_images 450

# Einzellauf (Test, ohne Online-Logging)
python scripts/train.py --datasets "Bleck2018_SoleusBV2" --train_size 25 --wandb_mode offline

# Einzellauf mit Experiment-Config
python scripts/train.py --experiment s01_datasize_448 --datasets "Bleck2018_SoleusBV2" --train_size 25

# Sweeps für alle Größen anlegen und sequentiell abarbeiten
python scripts/make_sweep.py --experiment s01_datasize_448 --datasets "Bleck2018_SoleusBV2" --count 25

# Sweeps nur anlegen (Sweep-IDs landen in der CSV) und als SLURM-Job abarbeiten
python scripts/make_sweep.py --create_only --experiment s01_datasize_448 --datasets "Bleck2018_SoleusBV2" \
    --record studies/s01_datasize/sweeps.csv
bash slurm/submit_sweep.sh s01_datasize_448 Bleck2018_SoleusBV2

# Datensatz-Configs für alle Sub-Datensätze erzeugen (bestehende bleiben unberührt)
python scripts/make_data_configs.py

# Tests (ohne GPU)
python -m pytest tests
```

### Input: `resize`, `crop` oder `crop_reflect`

`input_mode` (Default `resize` = Verhalten v1.0) und `img_size` (128 | 224 | 448) legen fest, was das Modell sieht:

- `resize`: das ganze Bild wird auf `img_size × img_size` skaliert (Seitenverhältnis wird verzerrt).
- `crop`: pro Bild **ein** Crop `img_size × img_size` aus dem Originalbild, ohne Resampling. Zu kleine Bilder werden unten/rechts mit dem Bildmittelwert (Maske 0) aufgefüllt.
- `crop_reflect`: wie `crop`, aber mit neuer Strategie: Bevorzugt werden Bilder, die bereits mindestens `img_size × img_size` haben. Reichen diese nicht für `native_size_min_total` (Default: `train_size + val_size + test_size`), werden kleinere Bilder ergänzt und unten/rechts mit **Reflection-Padding** auf mindestens `img_size` erweitert; Bild und Maske werden gleich behandelt.

In beiden Crop-Modi wird der Crop zufällig (aber pro Bild deterministisch, unabhängig von `train_size`) unter den Positionen gewählt, die mindestens `crop_min_fg` (Default 0.05 = 5 %) Mitochondrien-Fläche enthalten. Gibt es keine solche Position, wird die mit dem größten Anteil genommen. Bilder mit leerer Originalmaske bleiben leer. Details: `src/data/crops.py`, `src/data/sizes.py`, `scripts/check_crops.py`.

`crop_reflect` loggt zusätzlich pro Split die Originalgrößen, die Anzahl großer/kleiner Bilder, Padding-Breiten und die Größenverteilung (`size_selection`, `size_stats`, `size_meta`, W&B-Tabelle `data/image_sizes`), damit sich Reflection-Padding später auswerten lässt.

```bash
python scripts/train.py --input_mode crop --img_size 224 --crop_min_fg 0.05 --train_size 25
python scripts/train.py --input_mode crop_reflect --img_size 224 --crop_min_fg 0.05 --train_size 25
python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 --sizes 128 224 448 --pad_mode reflect   # ohne GPU
```

Alle Keys aus `configs/default.yaml` sind als `--key wert` überschreibbar, z. B. `--lr 3e-4 --batch_size 16 --img_size 224`. Boolesche Werte: `--amp false`. Feste Werte für alle Sweeps: `--set img_size=224 --set patience=0`.

### Config-Schichtung

`configs/default.yaml` < `configs/backbone/<name>.yaml` < `configs/experiment/<name>.yaml` < Kommandozeile. Der Name der verwendeten Experiment-Config und des Backbones wird in W&B mitgeloggt (`experiment`, `backbone`).

Achtung bei YAML: Fließkommazahlen mit Dezimalpunkt schreiben (`1.0e-3`, nicht `1e-3`), sonst entsteht ein String.

### Neue Datensätze, Backbones, Studien

- **Datensatz:** `python scripts/make_data_configs.py` erzeugt `configs/data/<name>.yaml` (Name + Kurz-Tag für Ordnernamen in `runs/`).
- **Backbone:** Datei `configs/backbone/<name>.yaml` mit `model` und `backbone_name` (und ggf. weiteren Modell-Keys); Auswahl mit `--backbone <name>`. Für andere Modellfamilien eine Klasse in `src/models/model.py` ergänzen und in `MODEL_REGISTRY` eintragen.
- **Studie:** Ordner `studies/sNN_<name>/` (README, Suchraum, `sweeps.csv`), Experiment-Config `configs/experiment/sNN_<name>.yaml`, eine Zeile in `docs/experiment_log.md`, Git-Tag auf dem Stand, mit dem gelaufen wurde.

## Datensatz-Analyse

```bash
# Vorschau + Statistik (Mitochondrienfläche pro Bild)
python scripts/preview.py --data_root $DATA_ROOT --dataset Bleck2018_SoleusBV2 --num 5

# Statistik für bereits vorhandene Previews nachträglich schreiben
# (mit --data_root werden auch die Instanzanzahlen aus den Originalmasken ergänzt)
python scripts/preview.py --report_only --data_root $DATA_ROOT

# Vollständige Analyse (Fläche, Instanzen, LOC/ROI, Histogramm)
python scripts/dataset_analysis.py --data_root $DATA_ROOT --dataset Bleck2018_SoleusBV2

# Alle Datensätze analysieren + Vergleich bauen
python scripts/dataset_analysis.py --data_root $DATA_ROOT --all

# Nur den Vergleich aus vorhandenen Analysen neu bauen
python scripts/dataset_analysis.py --compare_only
```

`preview.py` schreibt `preview_stats.csv` in den Ausgabeordner und aktualisiert danach automatisch `preview_stats_all.csv`; `--report_only` erzeugt beides nachträglich aus vorhandenen `_preview.png`. `dataset_analysis.py` schreibt pro Datensatz `per_image.csv`, `per_loc.csv`, `per_roi.csv`, `area_histogram.csv`, `area_histogram.png`, `summary.json` und `summary.txt` nach `<out_dir>/<dataset>/`. Der Vergleich aller Datensätze liegt unter `<out_dir>/comparison/`:

- `dataset_summary.csv`: eine Zeile pro Datensatz (Bilder, nicht-leere Bilder, leere Masken, Fläche, Instanzen, LOC/ROI, Bildgrößen, genug nicht-leere Bilder für 15/5/5, 25/25/25, 100/25/25, 200/25/25, 400/25/25)
- `area_cutoffs_counts.csv` / `area_cutoffs_percent.csv`: Bilder mit Fläche > Cut-off (0/1/5/10/20/30/50 %) als Zahlen und Prozent
- `area_bins.csv` / `area_bins_heatmap.png`: Bilder pro **exaktem 0-%-Bin** + 5-%-Flächenbins
- `image_sizes.csv` / `image_size_totals.csv`: Bildgrößen pro Datensatz bzw. insgesamt
- `selection_candidates.csv`: Top 25 nach `selection_score` unter Datensätzen mit >=25 **nicht-leeren** Bildern
- `selection_candidates_all.csv`: Top 25 über alle Datensätze
- `comparison.txt` und `*.png`: lesbare Zusammenfassung und visuelle Vergleiche

## Studien

| Studie | Inhalt |
| --- | --- |
| [`s01_datasize`](studies/s01_datasize/README.md) | Datensatzgrößen-Test (15–400 Bilder), Hyperparameter-Sweep pro Größe, Input 448x448 (Resize) |
| [`s02_datasize_inputsize`](studies/s02_datasize_inputsize/README.md) | wie s01, aber Crop mit Reflection-Padding und Input-Größen 128 / 224 / 448, für Bleck2018, MitoEM-R, MitoEM-H, 314W440, 5j54Gst |

Stand und Fazit aller Studien: [`docs/experiment_log.md`](docs/experiment_log.md).
