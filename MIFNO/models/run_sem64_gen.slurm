#!/bin/bash
#SBATCH --job-name=sem64_gen
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH --array=0-3
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/slurm_sem64_%A_%a.out
set -euo pipefail
mkdir -p /lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_r130_64x64_truth
mkdir -p /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs
module --no-pager purge
module --no-pager load arch/a100 pytorch-gpu/py3/2.8.0
cd /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models

PT=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_T1000_r130_g7/test
OUT=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_r130_64x64_truth

# 4 array tasks x 2 samples = 8 exact ngll=7 64x64 SEM3D test runs (sample29000..sample29007)
IDX0=$((SLURM_ARRAY_TASK_ID * 2))
for OFFSET in 0 1; do
    ID=$((29000 + IDX0 + OFFSET))
    NAME="sample${ID}.h5"
    echo "=== Generating 64x64 exact SEM3D truth for ${NAME} ==="
    python3 -u gen_sem3d_64x64_truth.py \
        --ref "${PT}/${NAME}" \
        --out "${OUT}/${NAME}" \
        --case "${JOBSCRATCH}/sem64_${ID}"
done
