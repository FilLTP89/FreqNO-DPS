#!/bin/bash
# Same-recipe comparison at 200 epochs on the test set: original MIFNO (vanilla_r2) vs MIFNO_ND (run 2)
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
R2=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-epochs200
V2=MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip-epochs200
python eval_step2.py ${D}_test --dir_train ${D}_train --n ${N:-1000} --tests indist moment --out $L/loss/step2_same_recipe.json \
  --model "vanilla:vanilla_r2=$M/bestmodel-$V2.pt,$M/architecture-$V2.json" \
  --model "nd:run2=$M/bestmodel-$R2.pt,$M/architecture-$R2.json"
