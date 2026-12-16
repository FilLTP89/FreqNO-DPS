#!/bin/bash
# Goal 5 numbers: the joint moment + surface-force finals on the force test set and the FWI acquisition,
# plus the point test on both pipelines. Mid-training checkpoints (nd ep 37, vanilla ep 28) -- a status read.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
M=../logs/models
P=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film
ND="nd=$M/bestmodel-$P-v3final-nd-epochs100.pt,$M/architecture-$P-v3final-nd-epochs100.json"
VA="vanilla=$M/bestmodel-$P-v3final-vanilla-epochs100.pt,$M/architecture-$P-v3final-vanilla-epochs100.json"

echo "######## point on the rf set (comparable to every ablation number) ########"
python eval_v3.py --tests point --n 500 --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test \
    --model "$ND" --model "$VA" --out ../logs/loss/eval_finals_point_rf.json

echo "######## point on sharp + force + fwi (goal 5) ########"
python eval_v3.py --tests point force fwi --n 500 \
    --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    --force_dir $SCRATCH/SEM3D_v3_force/test \
    --fwi_dir $SCRATCH/SEM3D_v3_force/fwi \
    --model "$ND" --model "$VA" --out ../logs/loss/eval_finals_force_fwi.json
