#!/bin/bash
# One dev-GPU job answering three questions raised while B10 runs:
#  1. cost of the 500-sample trunk tail (as trained) vs ending at 256         -> bench_tail.py
#  2. does the trunk use anything above 12.8 Hz, i.e. would a 256 tail clip?  -> probe_hf_energy.py on B9
#  3. does the AGC loss cost PGV, or is PGV ~ -0.36 without it?               -> eval_v3.py on B2/B3/B4/B6/B9
# B2 = spectral head + STF, no band/AGC; B3 = + band; B4 = + AGC; B6 = + band + AGC + arrivals; B9 = green heads, neither.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
M=../logs/models
P=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3
mk() { echo "$1=$M/bestmodel-$P-$1-epochs60.pt,$M/architecture-$P-$1-epochs60.json"; }

echo "################ 1. trunk tail cost ################"
python bench_tail.py "$M/architecture-$P-B9-epochs60.json"

echo "################ 2. latent HF energy (B9) ################"
python probe_hf_energy.py "$M/bestmodel-$P-B9-epochs60.pt" "$M/architecture-$P-B9-epochs60.json" 8 \
    "$SCRATCH/SEM3D_T1000_r130_g7/test"

echo "################ 3. PGV with and without the AGC loss ################"
python eval_v3.py --tests point --n 500 \
    --point_dir $SCRATCH/SEM3D_T1000_r130_g7/test \
    --model "$(mk B2)" --model "$(mk B3)" --model "$(mk B4)" --model "$(mk B6)" --model "$(mk B9)" \
    --out ../logs/loss/eval_pgv_ablations.json
