#!/bin/bash
# Step 4: the stage-2 bundle at its current epoch against the FROZEN stage 1, on the force test set and the
# FWI acquisition. Same metrics as every other v3 number (eval_v3.py), so these are comparable to Goal 5's
# force 1.7049 / FWI 1.5933. Read-only; the chain keeps writing bestmodel-stage2-s4force-*, so the number is
# "the best epoch so far", which the output states.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
# sbatch inherits the submission directory, which is models/ -- $0 points into SLURM's spool, not the repo
M=../logs/models
S1=$SCRATCH/step4_stage1
S2CK=$M/bestmodel-stage2-s4force-tail256-dv32.pt
S2AR=$M/architecture-stage2-s4force-tail256-dv32.json
python -c "import json;h=json.load(open('../logs/loss/metrics-stage2-s4force-tail256-dv32.json'));
print(f'stage 2 checkpoint: best of {len(h[\"val\"])} epochs, val {min(h[\"val\"]):.4f} against stage 1 {h[\"stage1_val\"]:.4f}')"
python -u eval_v3.py --tests force fwi --n ${N:-250} --bs 8 \
    --force_dir $SCRATCH/SEM3D_v3_force/test --fwi_dir $SCRATCH/SEM3D_v3_force/fwi \
    --model "stage1=$S1/stage1_ckpt.pt,$S1/stage1_arch.json" \
    --model "bundle=$S2CK,$S2AR,$S1/stage1_ckpt.pt,$S1/stage1_arch.json" \
    --out ../logs/loss/eval_stage2_force.json
