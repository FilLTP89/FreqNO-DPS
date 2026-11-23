#!/bin/bash
#SBATCH --job-name=sem3d_pilot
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
# SEM3D pilot. PART=c0: same random fields as examples/rf_1000xx, simulated as det and sharp (8 s)
#                       and rf again (wrapper check).
#              PART=c1: late-time stability at 12.8 s, 3 vs 5 PML layers; fresh draws (timing, randomField path).
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
EX=/lustre/fswork/projects/rech/yuw/upz57sx/flehmann/HEMEW3D-main/simulation/v2/examples
OUT=$SCRATCH/SEM3D_pilot; mkdir -p $OUT
BUILD=${BUILD:-$WORK/build/openacc/release-2025-rf}
run() { echo "== $*"; python $D/gen_sample.py --build $BUILD "$@" || echo "   -> exit $?"; }
if [ "$PART" = "c0" ]; then
    run --row 100000 --pipeline rf --sim-time 8 --rf-from $EX/rf_100000 --case $JOBSCRATCH/c --out $OUT/c0_rf_100000.h5
    for r in 100000 100001 100002 100003 100004; do
        for p in sharp det; do
            run --row $r --pipeline $p --sim-time 8 --rf-from $EX/rf_$r --case $JOBSCRATCH/c --out $OUT/c0_${p}_$r.h5
        done
    done
else
    for r in 100002 100003; do
        for n in 3 5; do
            run --row $r --pipeline rf --sim-time 12.8 --pml-layers $n --rf-from $EX/rf_$r --case $JOBSCRATCH/c --out $OUT/c1_rf_pml${n}${TAG}_$r.h5
        done
    done
    run --row 100003 --pipeline det --sim-time 12.8 --pml-layers 5 --rf-from $EX/rf_100003 --case $JOBSCRATCH/c --out $OUT/c1_det_pml5${TAG}_100003.h5
    for r in 100010 100011; do
        run --row $r --pipeline rf --sim-time 12.8 --pml-layers 5 --case $JOBSCRATCH/c --out $OUT/c2_rf_pml5${TAG}_$r.h5
    done
fi
