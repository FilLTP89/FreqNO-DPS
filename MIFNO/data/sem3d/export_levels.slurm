#!/bin/bash
# Multi-level geology export (MLMC levels) for the rf set: mesher + randomField per sample, no SEM3D solver.
# sbatch --array=0-(N-1) ... export_levels.slurm   (each array task takes every N-th sample)
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0 >/dev/null 2>&1
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
export ENV_SEM=${ENV_SEM:-/lustre/fswork/projects/rech/yuw/upz57sx/hkt/scripts/env-a100.sh}
export SEM_LAUNCH=${SEM_LAUNCH:-"srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-1} --exact"}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
SCR=/lustre/fsn1/projects/rech/yuw/upz57sx
NT=${NTASKS_EXPORT:-${SLURM_ARRAY_TASK_COUNT:-1}}
python -u $D/export_levels.py --data $SCR/SEM3D_T1000_r130_g7 --out ${OUT:-$SCR/SEM3D_T1000_r130_g7_levels} \
    --task ${SLURM_ARRAY_TASK_ID:-0} --ntasks $NT --tmp ${JOBSCRATCH:-$SCR/tmp_levels} "$@"
