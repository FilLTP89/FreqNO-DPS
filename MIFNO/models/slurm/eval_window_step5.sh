#!/bin/bash
# Step 5 pilot, part (a): does the time embedding reach 10 s and 12.8 s by DIRECT QUERY, with no rollout?
# Read-only. Windows in stored samples at dt = 0.01 s. The first three (320/480/640 = 3.2/4.8/6.4 s) are the
# windows the earlier time study measured, so they ANCHOR this run: if they reproduce 2.763 / 2.803 / 2.914
# the 10 s and 12.8 s numbers can be trusted, and if they do not the setup differs and the extrapolation
# says nothing. k = 2 only: these checkpoints have no @spectral_head, so the stored 0.01 s step (k = 1) is
# finer than they were trained for and is out of spec -- the first attempt (job 1340508) showed exactly that,
# k=1 worse than k=2 at every window.
# e3-phys carries @cond_duration + @time_modes_physical and was trained on mixed crops of SEM3D_T1280;
# e3-nophys is the same run without physical time modes -- the controlled pair for the duration question.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
M=../logs/models
P=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280
python -u eval_step2.py $SCRATCH/SEM3D_T1280/test \
    --dir_train /lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0_train \
    --tests time --n 64 --first 29000 --dt 0.01 --bs 8 \
    --windows 320 480 640 1000 1280 --steps 2 \
    --model "nd:e3phys=$M/bestmodel-$P-e3-phys-epochs120.pt,$M/architecture-$P-e3-phys-epochs120.json" \
    --model "nd:e3nophys=$M/bestmodel-$P-e3-nophys-epochs120.pt,$M/architecture-$P-e3-nophys-epochs120.json" \
    --out ../logs/loss/eval_window_step5.json
