#!/usr/bin/env bash
# Legt die 105 W&B-Sweeps der Studie s02 an: 5 Datensätze x 3 Input-Größen x 7 Trainingsgrößen.
# LÄUFT INNERHALB DES CONTAINERS (braucht wandb; keine GPU nötig). Aufruf im Repo-Ordner:
#     bash slurm/create_sweeps_s02.sh
# Bereits in der CSV eingetragene Kombinationen (Datensatz + Größe) werden übersprungen -> gefahrlos wiederholbar.
set -euo pipefail

export SDG_WORKSPACE="${SDG_WORKSPACE:-/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap}"
export WANDB_DIR="${WANDB_DIR:-$SDG_WORKSPACE}"
STUDY_DIR="studies/s02_datasize_inputsize"
CSV="$STUDY_DIR/sweeps.csv"
DATASETS=(Bleck2018_SoleusBV2 Wei2020_MitoEM-R Wei2020_MitoEM-H 314W440Y68Pf573BO3p2_3D 5j54Gst6j5069xCUpF5M_2D)
SIZES=(128 224 448)
TRAIN_SIZES=(10 15 25 50 100 200 400)

for ds in "${DATASETS[@]}"; do
    for sz in "${SIZES[@]}"; do
        if [ -f "$CSV" ] && awk -F, -v d="$ds" -v z="$sz" 'NR>1 && $2==d && $4==z {f=1} END{exit !f}' "$CSV"; then
            echo "[skip] $ds img_size=$sz steht schon in $CSV"
            continue
        fi
        echo "=== $ds img_size=$sz ==="
        python scripts/make_sweep.py --create_only \
            --experiment s02_datasize_inputsize \
            --space "$STUDY_DIR/sweep_space.yaml" \
            --datasets "$ds" --train_sizes "${TRAIN_SIZES[@]}" --set "img_size=$sz" --count 25 \
            --record "$CSV"
    done
done
echo "Fertig. Sweep-IDs: $CSV ($(($(wc -l < "$CSV") - 1)) Zeilen, erwartet 105)"
