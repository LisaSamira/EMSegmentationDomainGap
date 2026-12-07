# Studie s01: Datensatzgrößen-Test (448x448, Resize)

Frage: Wie gut funktionieren verschiedene Trainingsgrößen (**15, 25, 50, 100, 200, 400 Bilder**) für ein eingefrorenes DINOv3-Backbone mit leichtem Conv-Head? Pro Datensatz und Größe ein Hyperparameter-Sweep mit Weights & Biases.

- **Task:** binäre Segmentierung von Mitochondrien in 2D
- **Modell:** eingefrorenes DINOv3-Backbone + trainierbarer leichter Conv-Head
- **Metriken:** Foreground-IoU und Dice, dazu detaillierte Zeitmessung (Training, Validierung, Test)
- **Stand im Git:** Tag `v1.0_dataset_size_tests_448x448`
- **Config:** [`configs/experiment/s01_datasize_448.yaml`](../../configs/experiment/s01_datasize_448.yaml)
- **Suchraum:** [`sweep_space.yaml`](sweep_space.yaml), **Sweep-IDs:** [`sweeps.csv`](sweeps.csv) (5 Datensätze x 6 Größen = 30 Sweeps, je 25 Runs; CSV-Spalten `study,dataset,input_mode,img_size,train_size,sweep_id`, alle Zeilen hier `resize,448`)
- **W&B-Projekt:** `lisa-greiner-university-ulm/sdg-datasize-tests`

Datensätze: `Bleck2018_SoleusBV2`, `Wei2020_MitoEM-H`, `Wei2020_MitoEM-R`, `314W440Y68Pf573BO3p2_3D`, `5j54Gst6j5069xCUpF5M_2D`.

> Die 30 Sweeps wurden mit `program: train.py` (Code vor der Umstrukturierung) angelegt. Neue Sweeps mit `scripts/make_sweep.py` verwenden `program: scripts/train.py`. Abgeschlossene Sweeps lassen sich unverändert auswerten, zum Fortsetzen alter Sweeps wäre der Stand des Tags nötig.

## Ausführen

```bash
# Sweeps anlegen (IDs in die CSV schreiben), dann je Datensatz einen SLURM-Job
python scripts/make_sweep.py --create_only --experiment s01_datasize_448 --datasets "Bleck2018_SoleusBV2" \
    --record studies/s01_datasize/sweeps.csv
bash slurm/submit_sweep.sh s01_datasize_448 Bleck2018_SoleusBV2
```

Die `wandb agent`-Befehle laufen als separate SLURM-Jobs; auch mehrere Agents auf denselben Sweep sind möglich.

## Datenstruktur

Erwartet wird das bereits in 2D-TIFFs konvertierte CEM-MitoLab (EMPIAR-11037). `$DATA_ROOT` zeigt auf den Ordner `cem_mitolab` (Default: `/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/data/EMPIAR-11037/cem_mitolab`):

```
cem_mitolab/
├── Bleck2018_SoleusBV2/
│   ├── images/<name>.tiff
│   └── masks/<name>.tiff      # gleicher Dateiname wie das Bild
├── Wei2020_MitoEM-H/
└── ...
```

- Bilder ohne gleichnamige Maske werden übersprungen (mit Warnung).
- Masken werden binarisiert (`> 0`), die Instanz-Labels also zu einer Vordergrundmaske zusammengefasst.
- Bilder werden auf `img_size × img_size` skaliert (`input_mode: resize`, Default 448, Vielfaches von 16). Nicht-quadratische Bilder werden dabei leicht verzerrt. Crop-Variante und weitere Input-Größen: Studie [s02](../s02_datasize_inputsize/README.md).

Für 400 Trainingsbilder werden mindestens `400 + val_size + test_size` Bilder benötigt (Default 450). `python scripts/list_datasets.py --min_images 450` listet die passenden Sub-Datensätze (in CEM-MitoLab genau 10).

Um Domänen-Eigenschaften und Unterschiede sauber zu erforschen, werden Datensätze **niemals vermischt/gepoolt**, sondern jeder Datensatz wird separat trainiert und evaluiert: `--datasets "<SubDataset>"`.

## Datensplit

- **Val und Test sind fest** (`val_size`, `test_size`, Default je 25) und hängen nicht von `train_size` ab.
- **Trainingsmengen sind geschachtelt:** `train(15) ⊂ train(25) ⊂ … ⊂ train(400)`, solange `split_seed` gleich bleibt. Unterschiede zwischen Größen sind so echte Größeneffekte.
- `split_mode`:
  - `contiguous` (Standard): Val/Test werden pro Sub-Datensatz als zusammenhängende Blöcke vom Ende der sortierten Liste genommen. Achtung: gruppiert nur nach Sub-Datensatz, nicht nach LOC/Volume, bei mehreren LOCs kann der Schnitt durch ein Volume laufen (siehe „Bekannte Einschränkungen“).
  - `random`: globales Mischen (führt bei 3D-Volumendaten zu künstlich überhöhten Scores durch Nachbarschnitt-Leakage).

## Modell

`DinoV3Segmenter` (`src/models/model.py`):

- Backbone: `facebook/dinov3-vitl16-pretrain-lvd1689m` (über `--backbone` bzw. `--backbone_name` änderbar), vollständig eingefroren und immer im `eval`-Modus. CLS- und Register-Tokens werden entfernt, die Patch-Tokens zu einer Feature-Map umgeformt.
- `n_feature_layers`: `1` = letzte Schicht, `4` = vier gleichmäßig verteilte Schichten, konkateniert.
- Head (`LightConvHead`): BatchNorm → 1×1-Conv → 3×3-Conv → Dropout → 2× (bilineares Upsampling ×2 + 3×3-Conv) → 1×1-Conv → bilineares Upsampling auf Eingabegröße. Gibt Logits aus.
- Nur der Head wird trainiert und gespeichert (`best_head.pt`).

Weitere Modelle: neue Klasse mit `forward(x) -> Logits [B,1,H,W]`, `trainable_parameters()` und `trainable_state_dict()` schreiben, in `MODEL_REGISTRY` eintragen und mit `--model <name>` auswählen. In `src/training/trainer.py` wird der Head beim Laden des besten Checkpoints über `model.head` angesprochen. Hat eine neue Variante kein `head`-Attribut, muss diese Stelle angepasst werden.

## Training und Evaluation

- AdamW, Cosine-Schedule mit linearem Warmup, Gradient Clipping, bf16-Autocast (nur auf GPU)
- Loss: BCE + `dice_weight` × Dice-Loss
- Bestes Modell nach **Val-IoU**; Early Stopping über `patience` (Default 20, `0` = aus)
- Nach dem Training (oder nach einem Abbruch) wird der beste Checkpoint einmal auf dem **Testset** ausgewertet

### Metriken

- `iou`, `dice`: pixelweise über das gesamte Set (Mikro-Mittel), das ist die Hauptmetrik
- `iou_img`, `dice_img`: Mittel über Einzelbilder (leere GT und leere Vorhersage zählt als 1.0)

Mit Schwelle `--threshold 0.5`. Gemessen wird auf der skalierten Auflösung (`img_size`), nicht auf der Originalgröße.

### Zeitmessung

Alle Zeiten sind CUDA-synchronisiert (`torch.cuda.synchronize`) und werden pro Epoche nach W&B geloggt, die Summen zusätzlich in die Run-Summary:

| Key | Bedeutung |
| --- | --- |
| `time/setup_data_s`, `time/setup_model_s` | Laden der Daten bzw. des Modells |
| `time/train_epoch_s` | Dauer einer Trainingsepoche |
| `time/train_dataload_wait_s` | Zeit, die auf den DataLoader gewartet wurde |
| `time/val_s` | Validierungsdauer pro Epoche |
| `time/train_total_s`, `time/train_mean_epoch_s` | Gesamt- bzw. mittlere Trainingszeit (ohne Validierung) |
| `time/test_s`, `time/test_ms_per_image` | Testdauer gesamt und pro Bild |
| `time/run_total_s` | gesamte Laufzeit |
| `gpu_peak_mem_gb` | maximaler GPU-Speicher |

Bei aktivem Early Stopping hängt die Trainingszeit von der Zahl der gelaufenen Epochen ab (`epochs_run`). Für volle Epochen-Budgets `--patience 0` setzen.

## Sweep-Konfiguration

Der Suchraum steht in `sweep_space.yaml` und wird ohne Codeänderung angepasst:

- `method`: `grid`, `random` oder `bayes` (Default)
- `metric`: `val/best_iou` (monoton steigendes Maximum der Val-IoU), niemals Test
- kein `early_terminate`/Hyperband: Pruning würde Runs datensatzgrößenabhängig unterschiedlich stark abbrechen und den Datenmengen-Vergleich verzerren. Early Stopping passiert run-lokal über `patience`.
- `parameters`: Lernrate, Weight Decay, Batchgröße, Head-Kanäle, Dropout, Dice-Gewicht, Anzahl Feature-Layer
- `per_train_size`: Überschreibungen pro Trainingsgröße (Epochen 200/150/100/60/40/30). Achtung: Optimierungsschritte sind `epochs × ceil(train_size / batch_size)`; da `batch_size` mitgesweept wird, sind die Schritte über die Größen **nicht** exakt vergleichbar.

Für jede Trainingsgröße wird ein eigener Sweep angelegt (`datasize-<n>-<datensatz>`), Runs werden in W&B nach `train_size_<n>` gruppiert.

## Ausgabe

```
$SDG_WORKSPACE/runs/<datensatz-tag>_n<train_size>_<wandb_run_id>/
├── best_head.pt     # Gewichte des Heads (bei erster Val-Verbesserung)
├── split.json       # Dateilisten für Train/Val/Test (direkt nach dem Laden)
└── results.json     # Config, Split-Info, beste Val-Werte, Test-Metriken, Zeiten, status
```

`results.json` wird auch bei einem Abbruch geschrieben (`status: "interrupted"`); der Test wird dann mit dem besten Checkpoint nachgeholt. Es enthält die Dateinamen von Trainings-, Val- und Testbildern.

## Bekannte Einschränkungen

- Pro Sweep-Lauf ein Seed. Für die finale Bewertung der besten Konfiguration (3 Seeds laut Konzept) ist noch keine Automatisierung enthalten.
- `split_mode="contiguous"` gruppiert nur nach Sub-Datensatz, nicht nach LOC/Volume. Enthält ein Sub-Datensatz mehrere LOCs, kann der Schnitt mitten durch ein Volume laufen (Train/Val aus derselben Serie). Fix: pro (Dataset, LOC) gruppieren.
- Bei 15 Trainingsbildern und einer Val-Menge von 25 Bildern ist die Val-IoU verrauscht, die Sweep-Ergebnisse für kleine Größen sind entsprechend mit Vorsicht zu lesen. `val_size` lässt sich erhöhen.
- Die Pipeline ist bisher nur für Training und Test auf derselben Datenmenge ausgelegt. `evaluate()` in `src/evaluation/metrics.py` ist aber so gebaut, dass es später für Cross-Dataset-Tests (N×N-Matrix) wiederverwendet werden kann.
