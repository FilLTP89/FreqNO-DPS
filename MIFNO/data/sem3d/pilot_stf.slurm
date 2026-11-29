#!/bin/bash
#SBATCH --job-name=sem3d_stf
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/sem3d/%x_%j.out
# Rise-time pilot: production setting (rf, copy PML, MPML 0.1, 3 layers, elastic, 12.8 s) with source time function
# STF (file) and NGLL GLL points, on ROWS, written to $SCRATCH/SEM3D_pilot_stf/<TAG>_<row>.h5. BUILD: SEM3D build.
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
OUT=${OUT:-$SCRATCH/SEM3D_pilot_stf}
for r in $ROWS; do
    python $D/gen_sample.py --build ${BUILD:-$WORK/build/openacc/release-2025-rf} --row $r --pipeline ${PIPE:-rf} --sim-time ${SIMT:-12.8} \
        --pml-layers 3 --nsolids 0 --mpml 0.1 --stf $STF --ngll $NGLL ${SEED0:+--seed $((SEED0 + r))} ${EXTRA:-} --case $JOBSCRATCH/c --out $OUT/${TAG}_$r.h5 \
        || echo "row $r -> exit $?"
done
