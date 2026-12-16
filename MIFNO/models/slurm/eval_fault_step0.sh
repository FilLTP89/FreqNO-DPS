#!/bin/bash
# Step 0, criterion 5: extended faults by linear superposition of RIK subfaults, no retraining.
# Focused subset: B6 (best pre-green-heads), B9 (best ablation), B10 (fft_fix), and both finals.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
M=../logs/models
PA=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3
PF=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film
S=$SCRATCH/SEM3D_fault_test
A=()
for b in B6 B9 B10; do
  A+=(--model "nd:$b=$M/bestmodel-$PA-$b-epochs60.pt,$M/architecture-$PA-$b-epochs60.json")
done
A+=(--model "nd:v3final-nd=$M/bestmodel-$PF-v3final-nd-epochs100.pt,$M/architecture-$PF-v3final-nd-epochs100.json")
A+=(--model "nd:v3final-vanilla=$M/bestmodel-$PF-v3final-vanilla-epochs100.pt,$M/architecture-$PF-v3final-vanilla-epochs100.json")
python eval_fault.py --events $S/ev_129000 $S/ev_129000_mw40 "${A[@]}" --out_dir ../logs/figures/fault_step0
