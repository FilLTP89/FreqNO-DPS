#!/bin/bash
#SBATCH --job-name=sem3d_gen
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/sem3d/%x_%A_%a.out
# Production of SEM3D samples (database process, copy PML stabilised by the multi-axial PML --mpml 0.1, elastic), one A100 per array task, PER samples per task (restartable: existing outputs,
# accepted or rejected, are skipped).
#   sbatch --array=0-416%24 --export=ALL,SPLIT=train,ROW0=100000,NS=10000 gen_sem3d_a100.slurm
# Output: $OUT/$SPLIT/sample<row-100000>.h5 (the HEMEWS index of the metadata row); failures in $OUT/$SPLIT/rejected/.
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
OUT=${OUT:-$SCRATCH/SEM3D_T1280}
PER=${PER:-24}; SIMT=${SIMT:-12.8}; PIPE=${PIPE:-rf}; PMLMAT=${PMLMAT:-copy}; NPML=${NPML:-3}; NSOL=${NSOL:-0}; MPML=${MPML:-0.1}
BUILD=${BUILD:-$WORK/build/openacc/release-2025-rf}
STF=${STF:-}; NGLL=${NGLL:-5}          # source time function file (default database ramp) and GLL points
SEED0=${SEED0:-}; SRCWIDE=${SRCWIDE:-0}  # random-field seed = SEED0 + row (default 1e6 + row); 1: --src-wide
mkdir -p $OUT/$SPLIT/.claims
for ((j = 0; j < PER; j++)); do
    k=$((SLURM_ARRAY_TASK_ID * PER + j)); [ $k -ge $NS ] && break
    row=$((ROW0 + k)); name=sample$((row - 100000)).h5
    [ -f $OUT/$SPLIT/$name ] || [ -f $OUT/$SPLIT/rejected/$name ] && continue
    mkdir $OUT/$SPLIT/.claims/$row 2>/dev/null || continue      # shared with the H100 dev chain
    python $D/gen_sample.py --build $BUILD --row $row --pipeline $PIPE --sim-time $SIMT \
        --pml-material $PMLMAT --mpml $MPML --pml-layers $NPML --nsolids $NSOL ${STF:+--stf $STF} --ngll $NGLL ${SEED0:+--seed $((SEED0 + row))} $( [ "$SRCWIDE" = 1 ] && echo --src-wide ) ${GEN_EXTRA:-} \
        --case $JOBSCRATCH/c --out $OUT/$SPLIT/$name || echo "row $row -> exit $?"
done
