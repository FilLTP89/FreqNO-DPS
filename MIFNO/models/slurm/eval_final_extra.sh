#!/bin/bash
# Final test numbers for runs finished on 26 Nov: ND dv16 without time features (HEMEWS, 1000) and E2 (new SEM3D, 995)
set -euo pipefail
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
V=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_views/test_50hz_12s8
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
NOTF=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-notf-epochs200
E2=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280-e2-mix-epochs120
python eval_step2.py ${D}_test --dir_train ${D}_train --n 1000 --tests indist --out $L/loss/step2_final_notf_indist.json \
  --model "nd:notf=$M/bestmodel-$NOTF.pt,$M/architecture-$NOTF.json"
python eval_step2.py $V --dir_train ${D}_train --n 1000 --tests time --windows 320 480 640 --steps 1 --crop_len 640 \
  --out $L/loss/step2_final_e2.json --model "nd:e2_mix=$M/bestmodel-$E2.pt,$M/architecture-$E2.json"
