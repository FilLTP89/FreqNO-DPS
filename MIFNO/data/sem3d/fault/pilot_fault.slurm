#!/bin/bash
#SBATCH --job-name=sem3d_fault
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/sem3d/%x_%j.out
# Finite-fault check for the events in EVDIRS (fault/make_rik_event.py outputs): SEM3D with the RIK extended source, and
# (CENTROID=1) the centroid point source with the event's total source time function, on the same geology (row, seed and
# pipeline of the point-source sample). Production setting otherwise (copy PML, MPML 0.1, elastic, 7 GLL, 10 s + 1 s).
module purge; module load pytorch-gpu/py3/2.8.0
D=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d
for ev in $EVDIRS; do
    read row seed pipe cx cy cz <<<$(python -c "import json; e=json.load(open('$ev/event.json')); print(e['row'], e['rf_seed'], e['pipeline'], *e['centroid_m'])")
    name=$(basename $ev)
    python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf-gll7 --row $row --seed $seed --pipeline $pipe \
        --sim-time 10 --pml-layers 3 --nsolids 0 --mpml 0.1 --ngll 7 --fault $ev \
        --case $JOBSCRATCH/c --out $(dirname $ev)/fault_$name.h5 || echo "fault $name -> exit $?"
    if [ "${CENTROID:-1}" = 1 ]; then
        python $D/gen_sample.py --build $WORK/build/openacc/release-2025-rf-gll7 --row $row --seed $seed --pipeline $pipe \
            --sim-time 10 --pml-layers 3 --nsolids 0 --mpml 0.1 --ngll 7 --src-xyz $cx $cy $cz --stf $ev/stf_total.txt \
            --case $JOBSCRATCH/c --out $(dirname $ev)/centroid_$name.h5 || echo "centroid $name -> exit $?"
    fi
done
