#!/bin/bash
# Winner pick (2026-12-11): B14 (bundle, ep 60, rf set) vs v3final-nd (ep 100, sharp+force), B13 as the anchor
# to the 2026-12-05/06 tables. Same tests and n as eval_b11_b13.sh, plus force/fwi (skipped without force basis).
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
SCRATCH=${SCRATCH:-/lustre/fsn1/projects/rech/yuw/upz57sx}
M=../logs/models
PA=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3
PF=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film
A=(--model "B13=$M/bestmodel-$PA-B13-epochs60.pt,$M/architecture-$PA-B13-epochs60.json"
   --model "B14=$M/bestmodel-$PA-B14-t256-epochs60.pt,$M/architecture-$PA-B14-t256-epochs60.json"
   --model "nd=$M/bestmodel-$PF-v3final-nd-epochs100.pt,$M/architecture-$PF-v3final-nd-epochs100.json")
AF=(--model "nd:B13=$M/bestmodel-$PA-B13-epochs60.pt,$M/architecture-$PA-B13-epochs60.json"
    --model "nd:B14=$M/bestmodel-$PA-B14-t256-epochs60.pt,$M/architecture-$PA-B14-t256-epochs60.json"
    --model "nd:nd=$M/bestmodel-$PF-v3final-nd-epochs100.pt,$M/architecture-$PF-v3final-nd-epochs100.json")

echo "######## 1. point on rf (n=400) ########"
python -u eval_v3.py --tests point --n 400 --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test \
    "${A[@]}" --out ../logs/loss/eval_winner_rf.json

echo "######## 2. sharp point + rise + force + fwi (n=400) ########"
python -u eval_v3.py --tests point rise force fwi --n 400 \
    --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    --rise_dir $SCRATCH/SEM3D_rise_test \
    --force_dir $SCRATCH/SEM3D_v3_force/test \
    --fwi_dir $SCRATCH/SEM3D_v3_force/fwi \
    "${A[@]}" --out ../logs/loss/eval_winner_sharp.json

echo "######## 3. moment linearity + dt (n=32) ########"
python -u eval_v3.py --tests moment dt --n 32 --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    "${A[@]}" --out ../logs/loss/eval_winner_moment_dt.json

echo "######## 4. extended faults (Mw 5.2 + Mw 4.0) ########"
S=$SCRATCH/SEM3D_fault_test
python -u eval_fault.py --events $S/ev_129000 $S/ev_129000_mw40 "${AF[@]}" --out_dir ../logs/figures/fault_winner
