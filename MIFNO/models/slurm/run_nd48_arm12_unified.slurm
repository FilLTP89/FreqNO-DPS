#!/bin/bash
#SBATCH --job-name=nd48_arm12_uni
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --time=10:30:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/unified/slurm_%x_%j.out
#
# Unified Final Champion Checkpoint:
#   Warm-starts v3final-nd48 (dv=48, 100 ep, 40k joint) with Track 1 Arm 1+2 winning recipe:
#     - Strict Gate G1 resolution invariance (--geo_caps --geo_k_cap 16 --geo_skip_z 8 --geo_alias_free --geo_alias_grid 64 --geo_strict_g1 --grid_fix)
#     - Arrival-relative Timewise FiLM (--time_film) + physics-prior envelope loss (--w_prior 0.5 on moments, 0.0 on forces)
#     - Joint 4-stream training with exact D4 augmentation:
#         30% r130 (32^3) + 30% r130 (64^3) + 15% SEM3D_v3_sharp (32^3) + 25% SEM3D_v3_force (32^3)
#   Auto-evaluates all suites (32/64/128 RF, sharp, force, rise, fwi, dt, Mw 5.2 & Mw 4.0 faults) at the end.
set -euo pipefail
module --no-pager purge
module --no-pager load arch/a100
module --no-pager load pytorch-gpu/py3/2.8.0
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/mpl_uni_$SLURM_JOB_ID
export TORCH_HOME=/tmp/torch_uni_$SLURM_JOB_ID
mkdir -p "$MPLCONFIGDIR" "$TORCH_HOME"

S=/lustre/fsn1/projects/rech/yuw/upz57sx
W=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models
WM=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/models
OUT=$S/track1_outputs/unified
mkdir -p "$OUT/fault_unified"

TAG=nd48_arm12_unified
INIT_CK="$WM/bestmodel-MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film-v3final-nd48-epochs100.pt"
INIT_AR="$WM/architecture-MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film-v3final-nd48-epochs100.json"

cd "$W"

echo "=== TRAINING UNIFIED CHAMPION: $TAG (4 A100, 8.0h budget) ==="
srun --ntasks=1 torchrun --standalone --nproc_per_node=4 train_mlmc.py \
  --arch "$INIT_AR" \
  --init "$INIT_CK" \
  --data "$S/SEM3D_T1000_r130_g7" \
  --levels_root "$S/SEM3D_T1000_r130_g7_levels" \
  --levels 32 64 \
  --batch 4 4 \
  --mix_levels \
  --sharp_data "$S/SEM3D_v3_sharp" --sharp_batch 4 --w_sharp 0.15 \
  --force_data "$S/SEM3D_v3_force" --force_batch 4 --w_force 0.25 \
  --augment \
  --geo_modes 16 \
  --geo_caps --geo_k_cap 16 --geo_skip_z 8 \
  --geo_alias_free --geo_alias_grid 64 \
  --geo_strict_g1 --grid_fix \
  --time_film --w_prior 0.5 --w_prior_force 0.0 \
  --lr 1.5e-4 --warmup_frac 0.04 --budget_h 8.0 --val_every_min 45 \
  --tag "$TAG" --out_dir "$OUT"

CK="$OUT/bestmodel-mlmc-$TAG.pt"
AR="$OUT/architecture-mlmc-$TAG.json"

echo "=== AUTO-EVAL 1: RF Point Multi-Resolution (32^3, 64^3, unseen 128^3, n=400) ==="
for LV in 32 64 128; do
  BS=8; [ "$LV" = "64" ] && BS=4; [ "$LV" = "128" ] && BS=2
  python -u eval_v3.py --tests point --n 400 --bs "$BS" --per_sample \
    --point_dir "$S/SEM3D_T1000_r130_g7/test" \
    --levels_dir "$S/SEM3D_T1000_r130_g7_levels/test" \
    --level "$LV" \
    --model "${TAG}=${CK},${AR}" \
    --out "$OUT/eval_${TAG}_${LV}.json"
done

echo "=== AUTO-EVAL 2: Cross-Suite (sharp n=400, force n=400, rise n=23, fwi, dt) ==="
python -u eval_v3.py --tests point force rise fwi dt --n 400 --bs 8 \
  --point_dir "$S/SEM3D_v3_sharp/test" \
  --force_dir "$S/SEM3D_v3_force/test" \
  --rise_dir "$S/SEM3D_rise_test" \
  --fwi_dir "$S/SEM3D_v3_force/fwi" \
  --model "${TAG}=${CK},${AR}" \
  --out "$OUT/eval_${TAG}_cross_suite.json"

echo "=== AUTO-EVAL 3: Extended Fault Superposition (Mw 5.2 & Mw 4.0) ==="
python -u eval_fault.py \
  --events "$S/SEM3D_fault_test/ev_129000" "$S/SEM3D_fault_test/ev_129000_mw40" \
  --model "nd:${TAG}=${CK},${AR}" \
  --out_dir "$OUT/fault_unified"

echo "=== DONE UNIFIED CHAMPION: $TAG ==="
