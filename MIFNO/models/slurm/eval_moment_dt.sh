#!/bin/bash
# Step 0 remainder: moment linearity/superposition and dt exactness for all 13 variants.
# (fwi already measured for nd/vanilla in job 1329814; B0-B10 have no force basis so fwi does not apply.)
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
python -u eval_v3.py --tests moment dt --n 32 --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    "${A[@]}" --out ../logs/loss/eval_all_moment_dt.json
