#!/bin/bash
# Band-resolved test comparison for the Daedalus-style cooldown fine-tune: B6 vs its two 12-epoch arms.
# eval_v3.py (not eval_bands.py, which still builds the old 320-sample window) on the rf set B6 was trained on.
# A script file, not an inline EVAL_CMD: sbatch --export is comma-separated and would split the --model pairs.
set -euo pipefail
M=../logs/models
P=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p
B6=${P}0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B6-epochs60
FT=${P}000183-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B6ft
python eval_v3.py --tests point --n 500 \
    --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test \
    --model "B6=$M/bestmodel-$B6.pt,$M/architecture-$B6.json" \
    --model "B6ft_cool=$M/bestmodel-$FT-cool-epochs12.pt,$M/architecture-$FT-cool-epochs12.json" \
    --model "B6ft_ctl=$M/bestmodel-$FT-ctl-epochs12.pt,$M/architecture-$FT-ctl-epochs12.json" \
    --out ../logs/loss/eval_cooldown_bands.json
