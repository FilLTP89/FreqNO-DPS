#!/bin/bash
# MLMC pilot evaluation against SEM3D (rf test set, samples with exported levels, n = 400, per-sample metrics kept).
#   STAGE=zeroshot  the winner (v3final-nd, padded geology modes) at 32, 64 (interpolated = same function / exported),
#                   128 (interpolated / exported): Phase 0 resolution check
#   STAGE=arms      the three pilot arms, each at 32 and 64
set -euo pipefail
module purge; module load arch/a100; module load pytorch-gpu/py3/2.8.0
cd /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models
S=/lustre/fsn1/projects/rech/yuw/upz57sx; G=${GATE:-$S/mlmc_gate/out_nd}; P=$S/mlmc_pilot; O=../logs/loss
T="--tests point --n 400 --per_sample --point_dir $S/SEM3D_T1000_r130_g7/test --levels_dir $S/SEM3D_T1000_r130_g7_levels/test"
if [ "$STAGE" = zeroshot ]; then
  Mz=(--model "ND=$G/bestmodel-geo.pt,$G/architecture-geo.json" --model "B14=$S/mlmc_gate/out/bestmodel-geo.pt,$S/mlmc_gate/out/architecture-geo.json")
  python -u eval_v3.py $T "${Mz[@]}" --out $O/eval_mlmc_zeroshot_32.json
  python -u eval_v3.py $T "${Mz[@]}" --level 64 --interp --out $O/eval_mlmc_zeroshot_64i.json
  python -u eval_v3.py $T "${Mz[@]}" --level 64 --out $O/eval_mlmc_zeroshot_64.json
  python -u eval_v3.py $T "${Mz[@]}" --level 128 --interp --out $O/eval_mlmc_zeroshot_128i.json
  python -u eval_v3.py $T "${Mz[@]}" --level 128 --out $O/eval_mlmc_zeroshot_128.json
else
  Ma=()
  for a in p32 p64 m3264; do Ma+=(--model "$a=$P/bestmodel-mlmc-$a.pt,$P/architecture-mlmc-$a.json"); done
  python -u eval_v3.py $T "${Ma[@]}" --out $O/eval_mlmc_arms_32.json
  python -u eval_v3.py $T "${Ma[@]}" --level 64 --out $O/eval_mlmc_arms_64.json
  python -u eval_v3.py $T "${Ma[@]}" --level 64 --interp --out $O/eval_mlmc_arms_64i.json
fi
