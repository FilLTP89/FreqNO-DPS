#!/bin/bash
#SBATCH --job-name=sem3d_pml
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# Homogeneous-PML test on the cases that blow up with PMLs copying the heterogeneous layers.
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
EX=/lustre/fswork/projects/rech/yuw/upz57sx/flehmann/HEMEW3D-main/simulation/v2/examples
OUT=$SCRATCH/SEM3D_pilot
run() { echo "== $*"; python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf --pml-material mean "$@" || echo "   -> exit $?"; }
for r in ${ROWS:-100002 100003}; do
    run --row $r --pipeline ${PIPE:-rf} --sim-time 12.8 --pml-layers ${NPML:-3} --rf-from $EX/rf_$r --case $JOBSCRATCH/c --out $OUT/c3_${PIPE:-rf}_mean_pml${NPML:-3}_$r.h5
done
