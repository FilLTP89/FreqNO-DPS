#!/bin/bash
# One read-only pass over every variant produced so far, on all five of Filippo's criteria.
# eval_v3.py writes its json after each test, so partial results survive a wall-time stop.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
M=../logs/models
PA=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3
PF=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film
A=()
for b in B0 B1 B2 B3 B4 B5 B6 B7 B8 B9 B10; do
  A+=(--model "$b=$M/bestmodel-$PA-$b-epochs60.pt,$M/architecture-$PA-$b-epochs60.json")
done
A+=(--model "nd=$M/bestmodel-$PF-v3final-nd-epochs100.pt,$M/architecture-$PF-v3final-nd-epochs100.json")
A+=(--model "vanilla=$M/bestmodel-$PF-v3final-vanilla-epochs100.pt,$M/architecture-$PF-v3final-vanilla-epochs100.json")

echo "######## 1. point on the rf set — the number every ablation has been quoted on ########"
python eval_v3.py --tests point --n 400 --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test \
    "${A[@]}" --out ../logs/loss/eval_all_point_rf.json

echo "######## 2. sharp point + moment linearity + dt + rise + force/FWI (skipped where no force basis) ########"
python eval_v3.py --tests point moment dt force fwi rise --n 400 \
    --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    --force_dir $SCRATCH/SEM3D_v3_force/test \
    --fwi_dir $SCRATCH/SEM3D_v3_force/fwi \
    --rise_dir $SCRATCH/SEM3D_rise_test \
    "${A[@]}" --out ../logs/loss/eval_all_criteria.json
