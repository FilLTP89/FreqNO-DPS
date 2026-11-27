#!/bin/bash
# Width x depth sweep of MIFNO_ND on the full HEMEWS-3D training split (27,000 samples; D4 augmentation on the fly =
# the 4 rotations x 2 mirrors of each sample), run-3 recipe on a 60-epoch cosine schedule, ranked on validation.
#   bash submit_sweep.sh [NLANES]      (default 6 lanes of 4 A100; runs in a lane go one at a time via --dependency=singleton)
set -euo pipefail
cd "$(dirname "$0")"
NL=${1:-6}
COMMON="@w_trace 0.5 @w_dt 0.5 @w_stft 0.25 @augment @scheduler cosine @ema_decay 0.999 @aux_ramp_epochs 10 @warmup_epochs 3"
BASE="MODEL=MIFNO_ND NTRAIN=27000 NVAL=2000 T_OUT=320 TRAIN_DIR= VAL_DIR= D3_TAIL= M3_TAIL= MT=40 LR=0.0016 CLIP=10 EPOCHS=60 INIT= TAG=-sweep60"
# cheapest first, so early lanes report soon; activation checkpointing for the large configurations
i=0
for cfg in "16 8" "16 12" "32 8" "16 16" "32 12" "48 8" "16 24" "64 8" "32 16" "48 12" "64 12" "32 24" "48 16" "64 16" "48 24" "64 24"; do
    set -- $cfg; dv=$1; L=$2
    x=""; { [ $dv -ge 48 ] || [ $L -ge 24 ]; } && x="@grad_ckpt"
    lane=$(( i % NL + 1 )); i=$(( i + 1 ))
    j=$(env $BASE DV=$dv NLAYERS=$L EXTRA_ARGS="$COMMON $x" sbatch --parsable -A yuw@a100 -C a100 --qos=qos_gpu_a100-t3 \
        --gres=gpu:4 --cpus-per-task=32 --dependency=singleton --job-name=sweep_lane$lane --export=ALL train_mifno_nd_h100.slurm)
    echo "dv$dv L$L -> lane $lane, job $j"
done
