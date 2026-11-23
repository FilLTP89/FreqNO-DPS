#!/bin/bash
# Moment-tensor tests (M0 scaling, -M, D4, superposition) + in-distribution per mechanism, all model versions
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
P=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate
R2=${P}0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-epochs200
F=${P}0p0008-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-ft
R3=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-wiggles-epochs160
V2=MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip-epochs200
python eval_step2.py ${D}_test --dir_train ${D}_train --n ${N:-300} --tests indist moment --out $L/loss/step2_moment_all.json \
  --model "vanilla:vanillaHF=$L/../../checkpoints/mifno_3d_S32_T320.pt,$L/../../checkpoints/mifno_3d_S32_T320_architecture.json" \
  --model "vanilla:vanilla_r2=$M/bestmodel-$V2.pt,$M/architecture-$V2.json" \
  --model "nd:run2=$M/bestmodel-$R2.pt,$M/architecture-$R2.json" \
  --model "nd:run4_wiggles=$M/bestmodel-${F}-wiggles-epochs60.pt,$M/architecture-${F}-wiggles-epochs60.json" \
  --model "nd:ft_env=$M/bestmodel-${F}-env-epochs60.pt,$M/architecture-${F}-env-epochs60.json" \
  --model "nd:ft_env_gain=$M/bestmodel-${F}-env-gain-epochs60.pt,$M/architecture-${F}-env-gain-epochs60.json" \
  --model "nd:run3_dv32=$M/bestmodel-$R3.pt,$M/architecture-$R3.json"
