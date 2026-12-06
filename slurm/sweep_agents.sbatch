#!/usr/bin/env bash
# Startet die W&B-Agents aller Trainingsgrößen einer Studie für einen Datensatz.
# Die Sweep-IDs stehen in studies/<studie>/sweeps.csv (Spalten: study,dataset,train_size,sweep_id).
#
# Aufruf (empfohlen):  bash slurm/submit_sweep.sh <study> <dataset> [count]
#   z. B.              bash slurm/submit_sweep.sh s01_datasize_448 Bleck2018_SoleusBV2
# Direkt:              sbatch --export=ALL,STUDY=...,DATASET=...,COUNT=25 slurm/sweep_agents.sbatch

#SBATCH --job-name=sweep_agents
#SBATCH --output=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/logs/%x_%j.out
#SBATCH --time=10:00:00

# Resource allocation
#SBATCH --partition=gpu_h100,gpu_h100_il
#SBATCH --ntasks=1
#SBATCH --mem=128gb
#SBATCH --gpus=1
#SBATCH --gres=gpu:1
#SBATCH --gpu-bind=single:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --mem-bind=local,verbose
#SBATCH --mincpus=4

# --- Container Setup ---
#SBATCH --container-image=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/sqsh_images/sdg_2.sqsh
#SBATCH --container-mounts=/etc/slurm/task_prolog:/etc/slurm/task_prolog,/scratch:/scratch,/usr/lib64/slurm:/usr/lib64/slurm,/usr/lib64/libhwloc.so:/usr/lib64/libhwloc.so,/usr/lib64/libhwloc.so.15:/usr/lib64/libhwloc.so.15,/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap:/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap
#SBATCH --container-mount-home
#SBATCH --container-workdir=/home/ul/ul_student/ul_lxm75/EMSegmentationDomainGap

# --- Notifications (E-Mail vor der Veröffentlichung des Repos entfernen!) ---
#SBATCH --mail-type=ALL
#SBATCH --mail-user=lisa.greiner@uni-ulm.de

# --- Parameter ---
STUDY="${STUDY:?STUDY nicht gesetzt (z. B. s01_datasize_448)}"
DATASET="${DATASET:?DATASET nicht gesetzt (z. B. Bleck2018_SoleusBV2)}"
COUNT="${COUNT:-25}"
PROJECT="${WANDB_PROJECT_PATH:-lisa-greiner-university-ulm/sdg-datasize-tests}"
SWEEPS_CSV="${SWEEPS_CSV:-studies/s01_datasize/sweeps.csv}"

# Pfade: alles Große liegt im Workspace (siehe src/paths.py). W&B legt seine Dateien in $WANDB_DIR/wandb/ ab.
export SDG_WORKSPACE="${SDG_WORKSPACE:-/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap}"
export WANDB_DIR="${WANDB_DIR:-$SDG_WORKSPACE}"

mapfile -t ROWS < <(awk -F, -v s="$STUDY" -v d="$DATASET" 'NR>1 && $1==s && $2==d {print $3" "$4}' "$SWEEPS_CSV" | sort -n)
if [ "${#ROWS[@]}" -eq 0 ]; then
    echo "Keine Sweeps für study=$STUDY dataset=$DATASET in $SWEEPS_CSV gefunden." >&2
    exit 1
fi

echo "=== Job started at $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Run Parameters:"
echo "-----------------------------------"
echo "Study:        $STUDY"
echo "Dataset:      $DATASET"
echo "Project:      $PROJECT"
echo "Count/Sweep:  $COUNT"
echo "Workspace:    $SDG_WORKSPACE"
echo "Sweeps:       ${ROWS[*]}"
echo "-----------------------------------"

nvidia-smi

echo "=== Python Environment ==="
python3 --version
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

echo "=== Starting W&B Agents ==="
for row in "${ROWS[@]}"; do
    read -r SIZE SID <<< "$row"
    echo "--- train_size=$SIZE sweep=$SID ---"
    wandb agent "${PROJECT}/${SID}" --count "${COUNT}"
done

echo "=== Job completed at $(date) ==="
