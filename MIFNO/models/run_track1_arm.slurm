#!/bin/bash
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --time=07:00:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/slurm_%x_%j.out
# Track 1 Phase T1-B Warm-Start Arms (exact p32 control budget: 4 A100 x 6h, lr=2e-4, EMA 0.999)
#   ARM=arm1_resinv  : @geo_caps + @geo_alias_free (K=16, 64^3 aa-grid, grid_fix) + 50/50 32^3 & 64^3
#   ARM=arm2_ampfilm : Filippo's E_prior (w_prior=0.5) + arrival-relative Timewise FiLM at Q-heads (32^3)
#   ARM=arm3_pst     : Granados et al. (2023) zero-init LatentPST on trunk receiver plane (32^3)
set -euo pipefail
module --no-pager purge; module --no-pager load arch/a100; module --no-pager load pytorch-gpu/py3/2.8.0
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=4
cd /lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track1/MIFNO/models

G=/lustre/fsn1/projects/rech/yuw/upz57sx/mlmc_gate/out_nd
OUT=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/arms
mkdir -p "$OUT"
NG=$(nvidia-smi -L | wc -l)
COMMON="--arch $G/architecture-geo.json --init $G/bestmodel-geo.pt --budget_h 6.0 --lr 2e-4 --out_dir $OUT --nval 480 --workers 4"

case "$ARM" in
  arm1_resinv)
    EXTRA="--geo_modes 16 --geo_caps --geo_k_cap 16 --geo_skip_z 8 --geo_alias_free --geo_alias_grid 64 --grid_fix --mix_levels --levels 32 64 --batch 4 4"
    ;;
  arm2_ampfilm)
    EXTRA="--geo_modes 32 --time_film --w_prior 0.5 --levels 32 --batch 8"
    ;;
  arm3_pst)
    EXTRA="--geo_modes 32 --latent_pst --levels 32 --batch 8"
    ;;
  arm12_resinv_ampfilm)
    EXTRA="--geo_modes 16 --geo_caps --geo_k_cap 16 --geo_skip_z 8 --geo_alias_free --geo_alias_grid 64 --geo_strict_g1 --grid_fix --mix_levels --time_film --w_prior 0.5 --levels 32 64 --batch 4 4"
    ;;
  *) echo "Unknown ARM=$ARM"; exit 1;;
esac

echo "=== Launching Track 1 $ARM on $NG A100 GPUs ==="
srun --ntasks=1 torchrun --standalone --nproc_per_node=$NG train_mlmc.py $COMMON $EXTRA --tag "$ARM"

echo "=== Post-training full n=400 eval_v3 for $ARM ==="
S=/lustre/fsn1/projects/rech/yuw/upz57sx
T="--tests point --n 400 --per_sample --point_dir $S/SEM3D_T1000_r130_g7/test --levels_dir $S/SEM3D_T1000_r130_g7_levels/test"
M="--model $ARM=$OUT/bestmodel-mlmc-$ARM.pt,$OUT/architecture-mlmc-$ARM.json"
python -u eval_v3.py $T $M --out "$OUT/eval_${ARM}_32.json"
if [ "$ARM" = "arm1_resinv" ] || [ "$ARM" = "arm12_resinv_ampfilm" ]; then
  python -u eval_v3.py $T $M --level 64 --interp --out "$OUT/eval_${ARM}_64i.json"
  python -u eval_v3.py $T $M --level 64 --out "$OUT/eval_${ARM}_64.json"
  python -u eval_v3.py $T $M --level 128 --interp --out "$OUT/eval_${ARM}_128i.json"
  python -u eval_v3.py $T $M --level 128 --out "$OUT/eval_${ARM}_128.json"
fi
echo "=== DONE $ARM ==="
