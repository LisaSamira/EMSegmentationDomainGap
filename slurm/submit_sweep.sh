#!/usr/bin/env bash
# Schickt die Sweep-Agents einer Studie für einen Datensatz an SLURM.
# Aufruf (im Repo-Ordner):  bash slurm/submit_sweep.sh <study> <dataset> [count] [img_size]
#   img_size (optional) wählt nur die Sweeps dieser Input-Größe (Pflicht bei s02: 128 | 224 | 448)
#   z. B.                   bash slurm/submit_sweep.sh s01_datasize_448 Bleck2018_SoleusBV2
# SDG_WORKSPACE kann per Umgebung überschrieben werden (Default: /pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap).
# TIME kann per Umgebung überschrieben werden, z. B. TIME=06:00:00 (Default: #SBATCH-Zeit im sbatch-File).
# EXCLUDE_NODES kann per Umgebung überschrieben werden, z. B. EXCLUDE_NODES=uc3n074.
# PARTITION kann per Umgebung überschrieben werden, z. B. PARTITION=dev_gpu_h100,dev_gpu_a100_il.
# ENROOT_RUNTIME_PATH/XDG_RUNTIME_DIR können per Umgebung gesetzt werden, falls /run/user/<uid> auf einem Node fehlt.
set -euo pipefail

STUDY="${1:?Aufruf: bash slurm/submit_sweep.sh <study> <dataset> [count] [img_size]}"
DATASET="${2:?Aufruf: bash slurm/submit_sweep.sh <study> <dataset> [count] [img_size]}"
COUNT="${3:-25}"
IMG_SIZE="${4:-}"
SWEEPS_CSV="${SWEEPS_CSV:-}"
export SDG_WORKSPACE="${SDG_WORKSPACE:-/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap}"
export ENROOT_RUNTIME_PATH="${SDG_ENROOT_RUNTIME_PATH:-/tmp/enroot-$USER}"
export XDG_RUNTIME_DIR="${SDG_XDG_RUNTIME_DIR:-/tmp/xdg-$USER}"

mkdir -p "$SDG_WORKSPACE/logs"   # muss vor dem Jobstart existieren, sonst gehen die Logs verloren

TIME_ARG=()
if [ -n "${TIME:-}" ]; then
    TIME_ARG=(--time="$TIME")
fi
EXCLUDE_ARG=()
if [ -n "${EXCLUDE_NODES:-}" ]; then
    EXCLUDE_ARG=(--exclude="$EXCLUDE_NODES")
fi
PARTITION_ARG=()
if [ -n "${PARTITION:-}" ]; then
    PARTITION_ARG=(--partition="$PARTITION")
fi
ENROOT_EXPORT=",ENROOT_RUNTIME_PATH=$ENROOT_RUNTIME_PATH,XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"

echo "[submit] study=$STUDY dataset=$DATASET count=$COUNT img_size=${IMG_SIZE:-*} time=${TIME:-<sbatch-default>} exclude=${EXCLUDE_NODES:-<none>} partition=${PARTITION:-<sbatch-default>} runtime=${ENROOT_RUNTIME_PATH} csv=${SWEEPS_CSV:-<sweep_agents-default>}"

sbatch "${TIME_ARG[@]}" "${EXCLUDE_ARG[@]}" "${PARTITION_ARG[@]}" \
    --job-name="sw_${DATASET:0:14}${IMG_SIZE:+_$IMG_SIZE}" \
    --output="$SDG_WORKSPACE/logs/%x_%j.out" \
    --export="ALL,STUDY=${STUDY},DATASET=${DATASET},COUNT=${COUNT},IMG_SIZE=${IMG_SIZE}${SWEEPS_CSV:+,SWEEPS_CSV=$SWEEPS_CSV}${ENROOT_EXPORT}" \
    slurm/sweep_agents.sbatch
