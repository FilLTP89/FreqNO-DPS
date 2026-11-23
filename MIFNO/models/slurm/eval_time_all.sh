#!/bin/bash
# Time-window / time-step tests (eval_step2 --tests time indist) for the time-indexing study
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
P=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film
R2=${P}-clip10-epochs200
python eval_step2.py ${D}_test --dir_train ${D}_train --n ${N:-300} --tests indist time --out $L/loss/step2_time_all.json \
  --model "vanilla:vanillaHF (crop)=$L/../../checkpoints/mifno_3d_S32_T320.pt,$L/../../checkpoints/mifno_3d_S32_T320_architecture.json" \
  --model "nd-crop:run2 (crop)=$M/bestmodel-$R2.pt,$M/architecture-$R2.json" \
  --model "nd:run2 (native)=$M/bestmodel-$R2.pt,$M/architecture-$R2.json" \
  --model "nd:timevar=$M/bestmodel-${P}-timevar-epochs200.pt,$M/architecture-${P}-timevar-epochs200.json" \
  --model "nd:timevar_notf=$M/bestmodel-${P}-timevar-notf-epochs200.pt,$M/architecture-${P}-timevar-notf-epochs200.json" \
  --model "nd:timevar_normt=$M/bestmodel-${P}-timevar-normt-epochs200.pt,$M/architecture-${P}-timevar-normt-epochs200.json"
