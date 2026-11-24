#!/bin/bash
#SBATCH --job-name=sem3d_mpml
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/sem3d/%x_%j.out
# Multi-axial PML pilot: ROWS at 12.8 s, pipeline rf, generator arguments VARGS (e.g. "--pml-material mean --mpml 0.1").
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
OUT=$SCRATCH/SEM3D_pilot
for r in $ROWS; do
    python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf --row $r --pipeline rf --sim-time 12.8 \
        --pml-layers 3 --nsolids 0 $VARGS --case $JOBSCRATCH/c --out $OUT/${TAG}_$r.h5 || echo "row $r -> exit $?"
done
