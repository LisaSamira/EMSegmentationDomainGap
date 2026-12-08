#!/usr/bin/env bash
# Schickt die SLURM-Jobs der Studie s02 ab (5 Datensätze x 3 Input-Größen, je 7 Sweeps à 25 Runs nacheinander).
# LÄUFT AUSSERHALB DES CONTAINERS (dort wo sbatch verfügbar ist). Voraussetzung: slurm/create_sweeps_s02.sh lief,
# studies/s02_datasize_inputsize/sweeps.csv hat 105 Zeilen.
#     bash slurm/submit_s02.sh
# Nur neue Datensätze:  ONLY_DATASETS="314W440Y68Pf573BO3p2_3D 5j54Gst6j5069xCUpF5M_2D" bash slurm/submit_s02.sh
# Nur eine Kombination:  bash slurm/submit_sweep.sh s02_datasize_inputsize Bleck2018_SoleusBV2 25 224
set -euo pipefail

export SDG_WORKSPACE="${SDG_WORKSPACE:-/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap}"
export SWEEPS_CSV="${SWEEPS_CSV:-studies/s02_datasize_inputsize/sweeps.csv}"
STUDY="s02_datasize_inputsize"
DATASETS=(Bleck2018_SoleusBV2 Wei2020_MitoEM-R Wei2020_MitoEM-H 314W440Y68Pf573BO3p2_3D 5j54Gst6j5069xCUpF5M_2D)
if [ -n "${ONLY_DATASETS:-}" ]; then
    read -r -a DATASETS <<< "$ONLY_DATASETS"
fi
SIZES=(128 224 448)
EXPECTED_SWEEPS=105
SWEEPS_PER_COMBO=7
COUNT="${COUNT:-25}"

[ -d "$SDG_WORKSPACE" ] || { echo "FEHLER: SDG_WORKSPACE nicht gefunden: $SDG_WORKSPACE" >&2; exit 1; }
[ -f "$SWEEPS_CSV" ] || { echo "FEHLER: $SWEEPS_CSV fehlt. Erst slurm/create_sweeps_s02.sh ausführen." >&2; exit 1; }

n=$(($(wc -l < "$SWEEPS_CSV") - 1))
[ "$n" -eq "$EXPECTED_SWEEPS" ] || {
    echo "FEHLER: Erwartet $EXPECTED_SWEEPS Sweeps in $SWEEPS_CSV, gefunden: $n" >&2
    exit 1
}
if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "FEHLER: Keine Datensätze ausgewählt." >&2
    exit 1
fi

echo "=== s02 submit ==="
echo "Start:         $(date)"
echo "Host:          $(hostname)"
echo "Repo:          $(pwd)"
echo "Workspace:     $SDG_WORKSPACE"
echo "CSV:           $SWEEPS_CSV"
echo "Sweeps:        $n (erwartet $EXPECTED_SWEEPS)"
echo "Study:         $(awk -F, 'NR>1 {print $1}' "$SWEEPS_CSV" | sort -u | paste -sd, -)"
echo "Input-Mode:    $(awk -F, 'NR>1 {print $3}' "$SWEEPS_CSV" | sort -u | paste -sd, -)"
echo "Datasets:      ${DATASETS[*]}"
echo "Img-Sizes:     $(awk -F, 'NR>1 {print $4}' "$SWEEPS_CSV" | sort -n -u | paste -sd, -)"
echo "Train-Sizes:   $(awk -F, 'NR>1 {print $5}' "$SWEEPS_CSV" | sort -n -u | paste -sd, -)"
echo "Jobs:          $((${#DATASETS[@]} * ${#SIZES[@]})) (${#DATASETS[@]} Datasets x ${#SIZES[@]} Input-Sizes), je $SWEEPS_PER_COMBO Sweeps x $COUNT Runs"
echo "Logs:          $SDG_WORKSPACE/logs/"
echo

for ds in "${DATASETS[@]}"; do
    for sz in "${SIZES[@]}"; do
        count=$(awk -F, -v d="$ds" -v z="$sz" 'NR>1 && $2==d && $4==z {c++} END{print c+0}' "$SWEEPS_CSV")
        train_sizes=$(awk -F, -v d="$ds" -v z="$sz" 'NR>1 && $2==d && $4==z {print $5}' "$SWEEPS_CSV" | sort -n | paste -sd, -)
        if [ "$count" -ne "$SWEEPS_PER_COMBO" ]; then
            echo "FEHLER: $ds/${sz}px hat $count Sweeps (erwartet $SWEEPS_PER_COMBO). Erst slurm/create_sweeps_s02.sh ausführen." >&2
            exit 1
        fi
        case "$sz" in
            128|224) JOB_TIME="06:00:00" ;;
            448) JOB_TIME="10:00:00" ;;
            *) JOB_TIME="" ;;
        esac
        echo "--- Submit: dataset=$ds img_size=$sz sweeps=$count train_sizes=${train_sizes:-?} time=${JOB_TIME:-<default>} ---"
        echo "    TIME=$JOB_TIME bash slurm/submit_sweep.sh $STUDY $ds $COUNT $sz"
        TIME="$JOB_TIME" bash slurm/submit_sweep.sh "$STUDY" "$ds" "$COUNT" "$sz"
    done
done

echo "=== fertig: $(date) ==="
echo "Status prüfen: squeue -u $USER"
