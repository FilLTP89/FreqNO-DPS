#!/bin/bash
#SBATCH --job-name=sem3d_batch
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:55:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# Homogeneous-PML batch: ROWS at SIMT seconds, pipeline rf (database process), fresh random fields.
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
EX=/lustre/fswork/projects/rech/yuw/upz57sx/flehmann/HEMEW3D-main/simulation/v2/examples
OUT=$SCRATCH/SEM3D_pilot
for r in $ROWS; do
    extra=""; [ "$REUSE" = "1" ] && extra="--rf-from $EX/rf_$r"
    echo "== row $r"
    python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf --pml-material mean --pml-layers 3 ${PMLARGS:---pml-npow 1} \
        --row $r --pipeline rf --sim-time $SIMT $extra --case $JOBSCRATCH/c --out $OUT/${TAG}_$r.h5 || echo "   -> exit $?"
done
