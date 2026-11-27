#!/bin/bash
# Moment test of vanilla MIFNO with M0 rescaling ('vanilla-m0': u(M) = M0 * net(M / M0), training M0 = 1)
set -euo pipefail
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
V32=MIFNO3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-wiggles-epochs160
V16=MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip-epochs200
python eval_step2.py ${D}_test --dir_train ${D}_train --n 300 --tests moment --out $L/loss/step2_vanilla_m0_rescale.json \
  --model "vanilla-m0:vanilla_dv32_rescaled=$M/bestmodel-$V32.pt,$M/architecture-$V32.json" \
  --model "vanilla-m0:vanilla_dv16_rescaled=$M/bestmodel-$V16.pt,$M/architecture-$V16.json"
