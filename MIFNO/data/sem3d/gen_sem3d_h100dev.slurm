#!/bin/bash
#SBATCH --job-name=sem3d_h100
#SBATCH --account=odr@h100
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/sem3d/%x_%j.out
# Setting (2026-11-24): copy PML (database convention) made stable by the multi-axial PML (--mpml 0.1), elastic.
# SEM3D production on 4 H100 (one worker per GPU), same settings and row claims as gen_sem3d_a100.slurm.
# Works through SPLITS in order, stops starting new samples 6 min before the limit, resubmits itself while rows remain.
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
OUT=${OUT:-$SCRATCH/SEM3D_T1280}
export ENV_SEM=$D/env-h100.sh SEM_LAUNCH="srun --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --exact"
BUILD=${BUILD:-$WORK/build/openacc/release-2025-rf-h100}
SIMT=${SIMT:-12.8}; STF=${STF:-}; NGLL=${NGLL:-5}
PIPE=${PIPE:-rf}; SEED0=${SEED0:-}; SRCWIDE=${SRCWIDE:-0}
SPLITS=${SPLITS:-"test:129000:1000 val:127000:1000 train:100000:10000"}
PMLMAT=${PMLMAT:-copy}; MPML=${MPML:-0.1}
HOURS=${HOURS:-2}                   # job time limit in hours (dev: 2; regular H100 queue: up to 20, with --qos/--time)
T_END=$(( $(date +%s) + HOURS * 3600 - 6 * 60 ))
worker() {
    local w=$1
    for spec in $SPLITS; do
        IFS=: read -r split row0 ns <<<"$spec"; mkdir -p $OUT/$split/.claims
        for ((k = 0; k < ns; k++)); do
            [ $(date +%s) -ge $T_END ] && return
            row=$((row0 + k)); name=sample$((row - 100000)).h5
            [ -f $OUT/$split/$name ] || [ -f $OUT/$split/rejected/$name ] && continue
            mkdir $OUT/$split/.claims/$row 2>/dev/null || continue
            python $D/gen_sample.py --build $BUILD --row $row --pipeline $PIPE --sim-time $SIMT --pml-material $PMLMAT \
                --mpml $MPML --pml-layers 3 --nsolids 0 ${STF:+--stf $STF} --ngll $NGLL ${SEED0:+--seed $((SEED0 + row))} $( [ "$SRCWIDE" = 1 ] && echo --src-wide ) --case $JOBSCRATCH/c$w --out $OUT/$split/$name || echo "row $row -> exit $?"
        done
    done
    echo "worker $w: all rows claimed"; touch $JOBSCRATCH/done$w
}
for w in 0 1 2 3; do worker $w & done; wait
if [ "${NORESUB:-0}" != "1" ] && ! ls $JOBSCRATCH/done* >/dev/null 2>&1; then   # NORESUB=1: one-off job (regular queue)
    for try in 1 2 3 4 5 6; do sbatch --export=ALL $D/gen_sem3d_h100dev.slurm && break; sleep 45; done
fi
