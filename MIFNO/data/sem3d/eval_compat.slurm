#!/bin/bash
#SBATCH --job-name=sem3d_compat
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# HEMEWS-trained run 2 on the new SEM3D test samples, 6.4 s at 50 Hz, for several time origins of the view
# (the stored traces start at simulation time 0.1 s; the published database appears to start ~0.14 s later).
module purge; module load pytorch-gpu/py3/2.8.0
R=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS; M=$R/MIFNO/logs/models
H=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
SRC=$SCRATCH/SEM3D_T1280/test; V=$SCRATCH/SEM3D_views; mkdir -p $V
R2=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-epochs200
export PYTHONPATH=$R
cd $R/MIFNO/models
for t0 in ${T0S:-0.0 0.10 0.14 0.18}; do
    rm -rf $V/compat_t$t0; python $R/MIFNO/data/sem3d/make_view.py $SRC $V/compat_t$t0 --t0 $t0 --duration 6.4 --decim 2
    python eval_step2.py $V/compat_t$t0 --dir_train ${H}_train --first 29000 --n ${N:-1000} --tests indist \
        --model "nd:run2=$M/bestmodel-$R2.pt,$M/architecture-$R2.json" --out $R/MIFNO/logs/loss/sem3d_compat_t$t0.json 2>&1 | grep -v Warning | tail -4
done
