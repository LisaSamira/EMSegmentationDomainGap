#!/usr/bin/env bash
# Schickt die Sweep-Agents einer Studie für einen Datensatz an SLURM.
# Aufruf (im Repo-Ordner):  bash slurm/submit_sweep.sh <study> <dataset> [count]
#   z. B.                   bash slurm/submit_sweep.sh s01_datasize_448 Bleck2018_SoleusBV2
# Benötigt: export SDG_WORKSPACE=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap  (z. B. in ~/.bashrc)
set -euo pipefail

STUDY="${1:?Aufruf: bash slurm/submit_sweep.sh <study> <dataset> [count]}"
DATASET="${2:?Aufruf: bash slurm/submit_sweep.sh <study> <dataset> [count]}"
COUNT="${3:-25}"
: "${SDG_WORKSPACE:?SDG_WORKSPACE ist nicht gesetzt}"

mkdir -p "$SDG_WORKSPACE/logs"   # muss vor dem Jobstart existieren, sonst gehen die Logs verloren

sbatch \
    --job-name="sw_${DATASET:0:14}" \
    --output="$SDG_WORKSPACE/logs/%x_%j.out" \
    --export="ALL,STUDY=${STUDY},DATASET=${DATASET},COUNT=${COUNT}" \
    slurm/sweep_agents.sbatch
