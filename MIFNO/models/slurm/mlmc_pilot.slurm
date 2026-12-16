#!/bin/bash
# MLMC pilot arm (train_mlmc.py), warm start from the padded winner, v3final-nd (verify_geo_levels.py output).
#   ARM=p32   single level 32^3 (control)        ARM=p64   single level 64^3
#   ARM=m3264 MLMC 32 + 64: b0 = 8 coarse samples per GPU, b1 coupled samples from Giles' rule
#             b1 = 8 sqrt(V_d C_0 / (V_0 (C_1 + C_0))) on a 64-sample bench at the start of the job, in [2, 8]
set -euo pipefail
module purge; module load arch/a100; module load pytorch-gpu/py3/2.8.0
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=4
cd /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models
G=${GATE:-/lustre/fsn1/projects/rech/yuw/upz57sx/mlmc_gate/out_nd}   # base = the winner (v3final-nd, ep 100)
OUT=/lustre/fsn1/projects/rech/yuw/upz57sx/mlmc_pilot
NG=$(nvidia-smi -L | wc -l)
COMMON="--arch $G/architecture-geo.json --init $G/bestmodel-geo.pt --budget_h ${BUDGET:-6} --lr ${LR:-2e-4} --out_dir $OUT --nval 480"
case $ARM in
  p32)   L="--levels 32 --batch 8";;
  p64)   L="--levels 64 --batch 8";;
  m3264)
    if [ ! -f $OUT/bench-m3264.json ]; then
      srun --ntasks=1 torchrun --standalone --nproc_per_node=1 train_mlmc.py --bench $COMMON --levels 32 64 --batch 8 8 \
          --n_var 64 --tag m3264 --workers 4
    fi
    B1=$(python -c "
import json, math; b = json.load(open('$OUT/bench-m3264.json'))
r = 8 * math.sqrt(b['V_d_64_32'] * b['C_32'] / (b['V_32'] * (b['C_64'] + b['C_32'])))
print(max(2, min(8, round(r))))")
    echo "Giles allocation: b1 = $B1"
    L="--levels 32 64 --batch 8 $B1";;
  *) echo "unknown ARM $ARM"; exit 1;;
esac
srun --ntasks=1 torchrun --standalone --nproc_per_node=$NG train_mlmc.py $COMMON $L --tag $ARM --workers 4
