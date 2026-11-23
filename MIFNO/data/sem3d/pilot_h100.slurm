#!/bin/bash
#SBATCH --job-name=sem3d_h100
#SBATCH --account=odr@h100
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# One PML variant (VARGS) on one row that blows up.
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf-h100 --row ${ROW:-129016} --pipeline rf --sim-time 12.8 \
    $VARGS --case $JOBSCRATCH/c --out $SCRATCH/SEM3D_pilot/c6_${TAG}_${ROW:-129016}.h5 || echo "-> exit $?"
