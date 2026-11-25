#!/bin/bash
#SBATCH --job-name=mifno_eval
#SBATCH --account=odr@h100
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# Evaluation / diagnostics on one H100. The commands to run come in $EVAL_CMD (exported at sbatch time).
set -euo pipefail
REPO=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS
module purge; module load ${ARCH_MOD-arch/h100} pytorch-gpu/py3/2.8.0   # ARCH_MOD= (empty) on A100
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} PYTHONUNBUFFERED=1
cd $REPO/MIFNO/models
eval "$EVAL_CMD"
