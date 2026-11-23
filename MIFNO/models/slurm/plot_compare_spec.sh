#!/bin/bash
# Comparison figures with the spectral-bias fine-tunes (logs/figures/spec/compare_*.png);
# run via: EVAL_CMD="bash slurm/plot_compare_spec.sh" sbatch eval_dev.slurm
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
P=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate
R2=${P}0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-epochs200
F=${P}0p0008-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-ft
mkdir -p $L/figures/spec
python plot_compare.py ${D}_test --dir_train ${D}_train --n ${N:-500} --out_dir $L/figures/spec \
  --model "vanilla:vanilla (published)=$L/../../checkpoints/mifno_3d_S32_T320.pt,$L/../../checkpoints/mifno_3d_S32_T320_architecture.json" \
  --model "nd:run 2 (ND)=$M/bestmodel-$R2.pt,$M/architecture-$R2.json" \
  --model "nd:run 4 (+ STFT)=$M/bestmodel-${F}-wiggles-epochs60.pt,$M/architecture-${F}-wiggles-epochs60.json" \
  --model "nd:+ envelope=$M/bestmodel-${F}-env-epochs60.pt,$M/architecture-${F}-env-epochs60.json" \
  --model "nd:+ BSP=$M/bestmodel-${F}-bsp-epochs60.pt,$M/architecture-${F}-bsp-epochs60.json" \
  --model "nd:+ BSP + HFS + SOAP=$M/bestmodel-${F}-spec-epochs60.pt,$M/architecture-${F}-spec-epochs60.json"
