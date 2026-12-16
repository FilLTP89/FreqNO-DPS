#!/bin/bash
# Steps 2 & 3 evaluation: B13 (@moveout_spread, ep 59) and B11 (B9 arch + B6 losses, ep 58) vs B9 (ep 60)
# Apples-to-apples with Step 0 (eval_all_criteria.sh + eval_moment_dt.sh + eval_fault_step0.sh).
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
SCRATCH=${SCRATCH:-/lustre/fsn1/projects/rech/yuw/upz57sx}
M=../logs/models
PA=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3

A=()
AF=()
for b in B9 B11 B13; do
  A+=(--model "$b=$M/bestmodel-$PA-$b-epochs60.pt,$M/architecture-$PA-$b-epochs60.json")
  AF+=(--model "nd:$b=$M/bestmodel-$PA-$b-epochs60.pt,$M/architecture-$PA-$b-epochs60.json")
done

echo "######## 1. point on rf (n=400, bands + windows + PGV) ########"
python -u eval_v3.py --tests point --n 400 --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test \
    "${A[@]}" --out ../logs/loss/eval_b11_b13_rf.json

echo "######## 2. sharp point + rise (n=400) ########"
python -u eval_v3.py --tests point rise --n 400 \
    --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    --rise_dir $SCRATCH/SEM3D_rise_test \
    "${A[@]}" --out ../logs/loss/eval_b11_b13_sharp_rise.json

echo "######## 3. moment linearity + dt (n=32) ########"
python -u eval_v3.py --tests moment dt --n 32 \
    --point_dir $SCRATCH/SEM3D_v3_sharp/test \
    "${A[@]}" --out ../logs/loss/eval_b11_b13_moment_dt.json

echo "######## 4. extended faults (Mw 5.2 + Mw 4.0) ########"
S=$SCRATCH/SEM3D_fault_test
python -u eval_fault.py --events $S/ev_129000 $S/ev_129000_mw40 "${AF[@]}" --out_dir ../logs/figures/fault_b11_b13
