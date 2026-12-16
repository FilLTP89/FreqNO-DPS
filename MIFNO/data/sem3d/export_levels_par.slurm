#!/bin/bash
# Parallel level export inside one allocation: W workers (background processes), randomField run as a singleton
# MPI process (SEM_LAUNCH empty). Worker w of job-array task a takes the samples (a W + w) mod (NA W).
set -uo pipefail
module purge
module load pytorch-gpu/py3/2.8.0 >/dev/null 2>&1
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
export ENV_SEM=/lustre/fswork/projects/rech/yuw/upz57sx/hkt/scripts/env-a100.sh SEM_LAUNCH="${SEM_LAUNCH-}" OMP_NUM_THREADS=1
SCR=/lustre/fsn1/projects/rech/yuw/upz57sx
W=${WORKERS:-8}; NA=${NARRAY:-1}; A=${SLURM_ARRAY_TASK_ID:-0}
for w in $(seq 0 $((W - 1))); do
  python -u $D/export_levels.py --data $SCR/SEM3D_T1000_r130_g7 --out ${OUT:-$SCR/SEM3D_T1000_r130_g7_levels} \
      --task $((A * W + w)) --ntasks $((NA * W)) --tmp ${JOBSCRATCH:-$SCR/tmp_levels} "$@" > ${LOGP:-/dev/null}_a${A}_w$w 2>&1 &
done
wait
echo "all workers done"
