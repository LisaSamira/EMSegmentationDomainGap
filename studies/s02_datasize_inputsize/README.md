# Studie s02: Datensatzgrößen-Test mit variabler Input-Größe (Crop)

Frage: Wie ändert sich der Effekt der Trainingsgröße (**15, 25, 50, 100, 200, 400 Bilder**), wenn das Modell statt des ganzen, skalierten Bildes einen **Crop** in nativer Auflösung sieht, und wie hängt das von der **Input-Größe (128, 224, 448)** ab?

- **Datensätze:** `Bleck2018_SoleusBV2`, `Wei2020_MitoEM-R`, `Wei2020_MitoEM-H` (je einzeln, nie gepoolt)
- **Kombinationen:** 3 Datensätze × 3 Input-Größen × 6 Trainingsgrößen = **54 Sweeps**, je 25 Runs (= 9 SLURM-Jobs à 6 Sweeps)
- **Config:** [`configs/experiment/s02_datasize_inputsize.yaml`](../../configs/experiment/s02_datasize_inputsize.yaml) (`input_mode: crop`, `crop_min_fg: 0.05`); `img_size` wird pro Sweep per `--set img_size=...` gesetzt
- **Suchraum:** [`sweep_space.yaml`](sweep_space.yaml) (Kopie von s01, damit s01 und s02 unabhängig änderbar sind), **Sweep-IDs:** [`sweeps.csv`](sweeps.csv)
- **W&B-Projekt:** `lisa-greiner-university-ulm/sdg-datasize-tests`; Gruppe `crop<img_size>_train_size_<n>`, Tags `crop`, `<img_size>px`, `s02_datasize_inputsize`, `n<n>`

## Crop-Regel (ein Crop pro Bild)

1. Das Bild wird über das **ganze Originalbild** auf [0,1] normiert und dann gecroppt (kein Resampling, keine Skalierung).
2. Kandidatenpositionen auf einem Raster (Schrittweite `img_size // 8`, Randposition immer enthalten); der Mito-Anteil jedes Kandidaten wird über ein Integralbild berechnet.
3. Gültig sind Positionen mit Anteil ≥ `crop_min_fg` (**5 %**). Unter den gültigen wird zufällig gewählt, deterministisch aus `(crop_seed, img_size, Bildname)`. Dadurch bekommt dasselbe Bild in `train(15) ⊂ train(25) ⊂ …` immer denselben Crop, und Größeneffekte bleiben echte Größeneffekte.
4. Fallback, wenn keine Position 5 % erreicht (sehr kleine Mitochondrien): Position mit dem maximalen Anteil. So entsteht aus einem nicht-leeren Bild nie ein leerer Crop.
5. Bilder, die kleiner als der Crop sind, werden unten/rechts mit dem Bildmittelwert (Maske 0) aufgefüllt (`n_padded` im Log).
6. Bilder mit leerer Originalmaske bleiben leer (`n_empty_images`), das ist kein Crop-Effekt.
7. Der Rest des Bildes wird verworfen. Sliding Window / Reflection Padding sind noch nicht umgesetzt.

Gilt für **Train, Val und Test** gleichermaßen (ein fester Crop pro Bild). Konsequenz: Die Test-Pixelmengen unterscheiden sich zwischen 128/224/448 (je ein anderes Fenster pro Bild), die IoU-Werte sind zwischen Input-Größen nur eingeschränkt direkt vergleichbar. Mit Sliding Window (volle Bildfläche) entfällt das später.

## Was geloggt wird

- W&B-Config: `input_mode`, `img_size`, `crop_min_fg`, `crop_seed`, `crop_stats` (pro Split)
- W&B-Metriken bei Step 0: `crop/<train|val|test>/{n, n_empty_images, n_empty_crops, n_new_empty_crops, n_below_thr_nonempty, n_padded, crop_fg_mean, crop_fg_median, crop_fg_min, image_fg_mean}`
  - `n_new_empty_crops` muss **0** sein; `n_below_thr_nonempty` = Fallback-Crops unter 5 %
- `runs/<tag>_n<n>_<id>/split.json` und `results.json`: zusätzlich `input_mode`, `crop_stats`, `crop_boxes` (Bildname → `[y, x, size, fg_anteil]`), jeder Crop ist damit exakt rekonstruierbar
- Konsole: `[crop] <split>: ...` je Split

## Ausführen

```bash
# 0) (im Container, keine GPU nötig) Crop-Kennzahlen vor dem Start prüfen
python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 Wei2020_MitoEM-R Wei2020_MitoEM-H --previews 5

# 1) (im Container) 54 Sweeps anlegen -> studies/s02_datasize_inputsize/sweeps.csv
bash slurm/create_sweeps_s02.sh

# 2) (außerhalb des Containers) CSV committen, dann 9 Jobs abschicken
bash slurm/submit_s02.sh
# oder einzeln:  bash slurm/submit_sweep.sh s02_datasize_inputsize Bleck2018_SoleusBV2 25 224
```

## Offene Punkte

- Sliding Window (volle Bildfläche für Val/Test) und ggf. Reflection Padding statt Mittelwert-Padding.
- Die Epochenbudgets (`per_train_size`) stammen aus s01; bei 128 px sind Läufe deutlich schneller, bei 448 gleich teuer wie in s01.
- Schwelle `crop_min_fg=0.05` ist ein erster Wert; nach `check_crops.py` ggf. pro Datensatz prüfen, ob sehr viele Fallbacks auftreten.
