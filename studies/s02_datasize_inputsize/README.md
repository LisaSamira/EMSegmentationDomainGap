# Studie s02: Datensatzgrößen-Test mit variabler Input-Größe (Crop + Reflection)

Frage: Wie ändert sich der Effekt der Trainingsgröße (**10, 15, 25, 50, 100, 200, 400 Bilder**), wenn das Modell statt des ganzen, skalierten Bildes einen **Crop** in nativer Auflösung sieht, und wie hängt das von der **Input-Größe (128, 224, 448)** ab?

- **Datensätze:** `Bleck2018_SoleusBV2`, `Wei2020_MitoEM-R`, `Wei2020_MitoEM-H`, `314W440Y68Pf573BO3p2_3D`, `5j54Gst6j5069xCUpF5M_2D` (je einzeln, nie gepoolt)
- **Kombinationen:** 5 Datensätze × 3 Input-Größen × 7 Trainingsgrößen = **105 Sweeps**, je 25 Runs (= 15 SLURM-Jobs à 7 Sweeps)
- **Config:** [`configs/experiment/s02_datasize_inputsize.yaml`](../../configs/experiment/s02_datasize_inputsize.yaml) (`input_mode: crop_reflect`, `crop_min_fg: 0.05`, `prefer_native_size: true`, `native_size_min_total: 450`); `img_size` wird pro Sweep per `--set img_size=...` gesetzt
- **Suchraum:** [`sweep_space.yaml`](sweep_space.yaml) (Kopie von s01, damit s01 und s02 unabhängig änderbar sind), **Sweep-IDs:** [`sweeps.csv`](sweeps.csv)
- **W&B-Projekt:** `lisa-greiner-university-ulm/sdg-datasize-tests`; Gruppe `reflect<img_size>_train_size_<n>`, Tags `crop_reflect`, `<img_size>px`, `s02_datasize_inputsize`, `n<n>`

## Crop-Regel (ein Crop pro Bild)

1. Das Bild wird über das **ganze Originalbild** auf [0,1] normiert und dann gecroppt (kein Resampling, keine Skalierung).
2. **Bildauswahl:** Bevorzugt werden Bilder, die in H und W bereits mindestens `img_size` haben. Reichen diese nicht für `native_size_min_total` (hier 450 = 400 max. train + 25 val + 25 test), werden kleinere Bilder ergänzt. Dadurch bleibt die Auswahl über alle `train_sizes` fix.
3. Kandidatenpositionen auf einem Raster (Schrittweite `img_size // 8`, Randposition immer enthalten); der Mito-Anteil jedes Kandidaten wird über ein Integralbild berechnet.
4. Gültig sind Positionen mit Anteil ≥ `crop_min_fg` (**5 %**). Unter den gültigen wird zufällig gewählt, deterministisch aus `(crop_seed, img_size, Bildname)`. Dadurch bekommt dasselbe Bild in `train(15) ⊂ train(25) ⊂ …` immer denselben Crop, und Größeneffekte bleiben echte Größeneffekte.
5. Fallback, wenn keine Position 5 % erreicht (sehr kleine Mitochondrien): Position mit dem maximalen Anteil. So entsteht aus einem nicht-leeren Bild nie ein leerer Crop.
6. Bilder, die kleiner als der Crop sind, werden unten/rechts mit **Reflection-Padding** auf mindestens `img_size` erweitert; die Maske wird genauso gespiegelt. `pad_h`, `pad_w` und `n_padded` stehen im Log.
7. Bilder mit leerer Originalmaske bleiben leer (`n_empty_images`), das ist kein Crop-Effekt.
8. Der Rest des Bildes wird verworfen. Sliding Window ist noch nicht umgesetzt.

Gilt für **Train, Val und Test** gleichermaßen (ein fester Crop pro Bild). Konsequenz: Die Test-Pixelmengen unterscheiden sich zwischen 128/224/448 (je ein anderes Fenster pro Bild), die IoU-Werte sind zwischen Input-Größen nur eingeschränkt direkt vergleichbar. Mit Sliding Window (volle Bildfläche) entfällt das später.

## Was geloggt wird

- W&B-Config: `input_mode`, `img_size`, `crop_min_fg`, `crop_seed`, `prefer_native_size`, `native_size_min_total`, `crop_stats` (pro Split), `size_selection` (Bildauswahl), `size_stats` (pro Split)
- W&B-Metriken bei Step 0: `crop/<train|val|test>/{n, n_empty_images, n_empty_crops, n_new_empty_crops, n_below_thr_nonempty, n_large, n_small, n_padded, n_padded_h, n_padded_w, n_padded_both, orig_h_min, orig_h_median, orig_h_max, orig_w_min, orig_w_median, orig_w_max, pad_h_max, pad_w_max, pad_pixels_mean, pad_pixels_max, crop_fg_mean, crop_fg_median, crop_fg_min, image_fg_mean}`
  - `n_new_empty_crops` muss **0** sein; `n_below_thr_nonempty` = Fallback-Crops unter 5 %
- W&B-Metriken zusätzlich: `size/<train|val|test>/{n, n_large, n_small, n_padded, n_padded_h, n_padded_w, n_padded_both, orig_h_min, orig_h_median, orig_h_max, orig_w_min, orig_w_median, orig_w_max, pad_h_max, pad_w_max, pad_pixels_mean, pad_pixels_max, padded_fraction}`
- W&B-Tabelle `data/image_sizes`: eine Zeile pro ausgewähltem Bild (`split`, `image`, `orig_h`, `orig_w`, `is_large`, `padded`, `pad_h`, `pad_w`, `crop_y`, `crop_x`, `crop_size`, `crop_fg_frac`, `crop_fallback`)
- `runs/<tag>_n<n>_<id>/split.json` und `results.json`: zusätzlich `input_mode`, `crop_stats`, `crop_boxes` (pro Split, inkl. Bildname, Crop und Padding), `size_selection`, `size_stats`, `size_meta` (eine Zeile pro Bild), jeder Crop ist damit exakt rekonstruierbar
- Konsole: `[crop] <split>: ...` und `[size] <split>: ...` je Split

Damit lässt sich später auswerten, ob Reflection-Padding einen Unterschied gemacht hat: `size_selection.selection_reason`, `n_padded`, `padded_fraction`, `orig_h/w`-Verteilung und die W&B-Tabelle `data/image_sizes` enthalten alle nötigen Informationen.

## Ausführen

```bash
# 0) (im Container, keine GPU nötig) Crop-Kennzahlen vor dem Start prüfen
python scripts/check_crops.py --datasets Bleck2018_SoleusBV2 Wei2020_MitoEM-R Wei2020_MitoEM-H 314W440Y68Pf573BO3p2_3D 5j54Gst6j5069xCUpF5M_2D --previews 5

# 1) (im Container) 105 Sweeps anlegen -> studies/s02_datasize_inputsize/sweeps.csv
bash slurm/create_sweeps_s02.sh

# 2) (außerhalb des Containers) CSV committen, dann 15 Jobs abschicken
bash slurm/submit_s02.sh
# nur die neuen Datensätze:  ONLY_DATASETS="314W440Y68Pf573BO3p2_3D 5j54Gst6j5069xCUpF5M_2D" bash slurm/submit_s02.sh
# oder einzeln:  bash slurm/submit_sweep.sh s02_datasize_inputsize Bleck2018_SoleusBV2 25 224
```

## Offene Punkte

- Sliding Window (volle Bildfläche für Val/Test).
- Die Epochenbudgets (`per_train_size`) stammen aus s01; für 10 Bilder wurde 250 Epochen ergänzt. Bei 128 px sind Läufe deutlich schneller, bei 448 gleich teuer wie in s01.
- Schwelle `crop_min_fg=0.05` ist ein erster Wert; nach `check_crops.py` ggf. pro Datensatz prüfen, ob sehr viele Fallbacks auftreten.
- Der alte Mean-Padding-Modus bleibt als `input_mode: crop` erhalten, damit Reflection-Padding vs. Mean-Padding bzw. unveränderte große Bilder verglichen werden können.
