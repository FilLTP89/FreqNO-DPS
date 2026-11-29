#!/bin/bash
#SBATCH --job-name=fwi_acq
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
# FWI-type acquisition test: geologies of rows 129000-129009 (seed 3e6 + row, sharp: the moment and force test
# geologies) x 25 vertical point forces (downward) on a 5 x 5 surface grid (x, y in 1.2 ... 8.4 km, z = -1 m).
# Array task t -> row 129000 + t // 25 ... runs PER consecutive (row, source) pairs.  sbatch --array=0-24 fwi_acquisition.slurm
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
OUT=$SCRATCH/SEM3D_v3_force/fwi; mkdir -p $OUT
PER=${PER:-10}; GRID=(1200 3000 4800 6600 8400)
for ((j = 0; j < PER; j++)); do
    k=$((SLURM_ARRAY_TASK_ID * PER + j)); [ $k -ge 250 ] && break
    row=$((129000 + k / 25)); q=$((k % 25)); x=${GRID[$((q % 5))]}; y=${GRID[$((q / 5))]}
    name=acq_${row}_$(printf %02d $q).h5
    [ -f $OUT/$name ] || [ -f $OUT/rejected/$name ] && continue
    python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf-gll7 --row $row --seed $((3000000 + row)) --pipeline sharp \
        --sim-time 10 --pml-layers 3 --nsolids 0 --mpml 0.1 --ngll 7 --stf $D/stf/ramp_rise130ms.txt \
        --force --src-xyz $x $y -1 --force-dir 0 0 -1 --case $JOBSCRATCH/c --out $OUT/$name || echo "row $row source $q -> exit $?"
done
