#!/usr/bin/env bash
# Schickt die 9 SLURM-Jobs der Studie s02 ab (3 Datensätze x 3 Input-Größen, je 6 Sweeps à 25 Runs nacheinander).
# LÄUFT AUSSERHALB DES CONTAINERS (dort wo sbatch verfügbar ist). Voraussetzung: slurm/create_sweeps_s02.sh lief,
# studies/s02_datasize_inputsize/sweeps.csv hat 54 Zeilen.
#     bash slurm/submit_s02.sh
# Nur eine Kombination:  bash slurm/submit_sweep.sh s02_datasize_inputsize Bleck2018_SoleusBV2 25 224
set -euo pipefail
export SDG_WORKSPACE="${SDG_WORKSPACE:-/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap}"
export SWEEPS_CSV="studies/s02_datasize_inputsize/sweeps.csv"
n=$(($(wc -l < "$SWEEPS_CSV") - 1))
[ "$n" -eq 54 ] || { echo "Erwartet 54 Sweeps in $SWEEPS_CSV, gefunden: $n" >&2; exit 1; }
for ds in Bleck2018_SoleusBV2 Wei2020_MitoEM-R Wei2020_MitoEM-H; do
    for sz in 128 224 448; do
        bash slurm/submit_sweep.sh s02_datasize_inputsize "$ds" 25 "$sz"
    done
done
