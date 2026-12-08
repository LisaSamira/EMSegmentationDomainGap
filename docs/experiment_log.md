# Experiment-Log

Eine Zeile pro Studie, Sweep oder wichtigem Einzellauf. Neue Zeilen unten anhängen.
Reproduzierbarkeit: Git-Tag/Commit + Config (`configs/experiment/<name>.yaml`) + Sweep-IDs (`studies/<studie>/sweeps.csv`).

| ID | Frage | Config / Studie | Commit/Tag | W&B-Projekt | Status | Fazit |
|---|---|---|---|---|---|---|
| s01-448 | Ab welcher Trainingsgröße (15–400) trägt ein frozen DINOv3 + leichter Conv-Head? 5 Datensätze, Resize auf 448x448 | `configs/experiment/s01_datasize_448.yaml`, `studies/s01_datasize/` | `v1.0_dataset_size_tests_448x448` | `sdg-datasize-tests` | abgeschlossen (30 Sweeps à 25 Runs) | siehe W&B / Analyse folgt |
| s02 | Wie hängt der Datengrößen-Effekt (10–400) von der Input-Größe (128/224/448, Crop mit >= 5 % Mito-Anteil, 1 Crop pro Bild) ab? Bevorzugt Bilder >= Input-Größe; kleine Bilder nur bei Bedarf mit Reflection-Padding. Bleck2018, MitoEM-R, MitoEM-H, 314W440, 5j54Gst | `configs/experiment/s02_datasize_inputsize.yaml`, `studies/s02_datasize_inputsize/` | _Tag nach Commit eintragen_ | `sdg-datasize-tests` | Sweeps angelegt? / gestartet? eintragen (105 Sweeps à 25 Runs) | – |
| R00 | Regressionstest der Umstrukturierung: neuer Code vs. Tag v1.0 (n=15, 3 Epochen, gleicher Seed, Val/Test-IoU) | `tests/` + manueller Lauf auf GPU | _noch ausstehend_ | – | offen | – |
