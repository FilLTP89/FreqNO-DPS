#!/bin/bash
set -euo pipefail
python eval_v3.py --model B9=../logs/models//bestmodel-MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B9-epochs60.pt,../logs/models//architecture-MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B9-epochs60.json --tests dt \
    --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test --rise_dir $SCRATCH/SEM3D_rise_test_sharp --n 500 \
    --out ../logs/figures/eval_v3_B9_dt.json
