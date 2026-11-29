#!/bin/bash
# MIFNO v3 ablations on the new SEM3D set (0.13 s source, 7 GLL, 10 s, trained at 50 Hz), dv32, 12 layers, 60 epochs.
#   bash submit_v3_ablation.sh B0 B1 ...        (SMOKE=1: 8 epochs on 512 samples, one A100 dev job)
#   B0  baseline: run-3 recipe without absolute time features (best E1 setting)
#   B1  + geology transposed to the receiver layout (geo_yx)
#   B2  B1 + spectral head (exact band-limited output) + source-time-function output layer (Green's function)
#   B3  B2 + per-band complex spectral loss         B4  B2 + AGC loss         B5  B2 + arrival-relative time features
#   B6  B2 + band loss + AGC loss + arrival features
#   B7  B2 + neural Green's function heads, linear in the moment tensor (@green_heads 6)
#   B8  B7 with 60 time modes (1.2 fmax x 10 s) from the 2nd time layer on: 128 256 500 500 samples, modes 16 60 60 60
#   B9  B7 with a 128-sample latent third axis from the source injection on: 60 modes in every layer after it
set -euo pipefail
S=$SCRATCH/SEM3D_T1000_r130_g7
STF=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt
BASE="@t_hat_ref 50 @grad_ckpt @w_trace 0.5 @w_dt 0.5 @w_stft 0.25 @aux_ramp_epochs 10 @augment @scheduler cosine @warmup_epochs 3 @ema_decay 0.999 @time_decim 2 @val_decim 2 @no_time_features"
V2="@geo_yx @spectral_head @stf_layer $STF"
declare -A X=(
  [B0]=""
  [B1]="@geo_yx"
  [B2]="$V2"
  [B3]="$V2 @w_band 1"
  [B4]="$V2 @w_agc 0.5"
  [B5]="$V2 @arrival_features"
  [B6]="$V2 @w_band 1 @w_agc 0.5 @arrival_features"
  [B7]="$V2 @green_heads 6"
  [B8]="$V2 @green_heads 6"
  [B9]="$V2 @green_heads 6"
)
for run in "$@"; do
    [ -n "${X[$run]+x}" ] || { echo "unknown run $run"; exit 1; }
    D3T="64 128 256 500"; M3T="16 32 60 60"
    D3F=""; M3F=""
    [ "$run" = B8 ] && { D3T="128 256 500 500"; M3T="16 60 60 60"; }
    [ "$run" = B9 ] && { D3F="32 32 32 32 128 128 128 128 128 256 500 500"; M3F="16 16 16 16 60 60 60 60 60 60 60 60"; }
    if [ "${SMOKE:-0}" = 1 ]; then Q="--qos=qos_gpu_a100-dev --time=00:50:00 --gres=gpu:1 --cpus-per-task=16"; SM=1; else Q="--qos=qos_gpu_a100-t3 --time=20:00:00 --gres=gpu:4 --cpus-per-task=32"; SM=0; fi
    sbatch --parsable -A yuw@a100 -C a100 $Q --job-name=v3_$run \
        --export=ALL,SMOKE=$SM,MODEL=MIFNO_ND,DV=32,NLAYERS=12,LR=0.0016,CLIP=10,EPOCHS=60,NTRAIN=9700,NVAL=960,T_OUT=1000,TRAIN_DIR=$S/train,VAL_DIR=$S/val,D3_TAIL="$D3T",M3_TAIL="$M3T",D3_FULL="$D3F",M3_FULL="$M3F",TAG=-v3-$run,INIT=,EXTRA_ARGS="$BASE ${X[$run]}" \
        $(dirname "$0")/train_mifno_nd_h100.slurm
done
