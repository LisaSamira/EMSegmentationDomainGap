#!/usr/bin/env bash
# Kurzer, unabhängiger Smoke-Test für s02/crop_reflect. Verändert keine echten Sweeps.
# Aufruf (im Repo-Ordner, außerhalb des Containers):
#     sbatch slurm/smoke_test_s02.sbatch
# Danach den Run im W&B-Projekt "sdg-smoke-tests" löschen.

#SBATCH --job-name=smoke_s02
#SBATCH --output=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/logs/%x_%j.out
#SBATCH --time=00:35:00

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
#SBATCH --export=ALL,ENROOT_RUNTIME_PATH=/tmp/enroot-ul_lxm75,XDG_RUNTIME_DIR=/tmp/xdg-ul_lxm75
#SBATCH --container-image=/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap/sqsh_images/sdg_2.sqsh
#SBATCH --container-mounts=/etc/slurm/task_prolog:/etc/slurm/task_prolog,/scratch:/scratch,/usr/lib64/slurm:/usr/lib64/slurm,/usr/lib64/libhwloc.so:/usr/lib64/libhwloc.so,/usr/lib64/libhwloc.so.15:/usr/lib64/libhwloc.so.15,/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap:/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap
#SBATCH --container-mount-home
#SBATCH --container-workdir=/home/ul/ul_student/ul_lxm75/EMSegmentationDomainGap

# --- Notifications ---
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=lisa.greiner@uni-ulm.de

set -euo pipefail
export SDG_WORKSPACE="${SDG_WORKSPACE:-/pfs/work9/workspace/scratch/ul_lxm75-segmdomaingap}"
export WANDB_DIR="${WANDB_DIR:-$SDG_WORKSPACE}"

echo "=== Smoke-Test s02 ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "Start:  $(date)"
echo "Workspace: $SDG_WORKSPACE"

nvidia-smi
python3 --version
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

python scripts/train.py \
    --experiment s02_datasize_inputsize \
    --datasets Bleck2018_SoleusBV2 \
    --train_size 10 \
    --img_size 224 \
    --input_mode crop_reflect \
    --epochs 1 \
    --patience 0 \
    --batch_size 4 \
    --num_workers 2 \
    --wandb_mode online \
    --wandb_project sdg-smoke-tests \
    --wandb_entity lisa-greiner-university-ulm \
    --out_dir "$SDG_WORKSPACE/smoke_runs"

echo "=== Smoke-Test fertig: $(date) ==="
