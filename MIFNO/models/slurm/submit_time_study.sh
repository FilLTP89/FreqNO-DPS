#!/bin/bash
# Time-embedding study on the new SEM3D set (12.8 s at 100 Hz, trained at 50 Hz unless stated).
#   submit_time_study.sh [RUN ...]        RUN in e1_tf e1_notf e1_tf_s1 e1_notf_s1 e2_mix e3_phys e3_nophys e4_rate
#   QOS=qos_gpu_h100-dev TIME=02:00:00 (default: H100 dev chains, resubmitted by the job itself)
#   ACCOUNT=yuw@a100 GPU=a100 QOS=qos_gpu_a100-t3 TIME=20:00:00 CPUS=32 for A100 runs
#   SMOKE_N=64 runs one short job (2 epochs on SMOKE_N samples) instead of the full run.
# Recipe = run 3 (dv32, lr 1.6e-3, clip 10, trace/dt/stft losses, D4 augmentation, cosine, EMA), time axis doubled:
# the trunk ends at 640 samples over the window and the last two layers keep 80 time modes (6.25 Hz over 12.8 s,
# reference window t_hat_ref = 64 periods = 12.8 s,
# as 40 modes over 6.4 s in run 3).
set -euo pipefail
S=$SCRATCH/SEM3D_T1280; TRAIN_DIR=${TRAIN_DIR:-$S/train}; VAL_DIR=${VAL_DIR:-$S/val}
QOS=${QOS:-qos_gpu_h100-dev}; TIME=${TIME:-02:00:00}; ACCOUNT=${ACCOUNT:-odr@h100}; GPU=${GPU:-h100}; CPUS=${CPUS:-96}
EPOCHS=${EPOCHS:-120}; NTRAIN=${NTRAIN:-10000}; NVAL=${NVAL:-1000}
BASE="@t_hat_ref 64 @grad_ckpt @w_trace 0.5 @w_dt 0.5 @w_stft 0.25 @aux_ramp_epochs 20 @augment @scheduler cosine @warmup_epochs 3 @ema_decay 0.999"
declare -A X=(
  [e1_tf]="@time_decim 2 @val_decim 2"
  [e1_notf]="@time_decim 2 @val_decim 2 @no_time_features"
  [e1_tf_s1]="@time_decim 2 @val_decim 2 @seed 1"
  [e1_notf_s1]="@time_decim 2 @val_decim 2 @no_time_features @seed 1"
  [e2_mix]="@time_crop_lengths 320 640 960 1280 @time_decim 2 @val_decim 2 @cond_duration @time_modes_physical"
  [e3_phys]="@time_crop_lengths 320 640 960 @time_decim 2 @val_T_w 960 @val_decim 2 @cond_duration @time_modes_physical"
  [e3_nophys]="@time_crop_lengths 320 640 960 @time_decim 2 @val_T_w 960 @val_decim 2 @cond_duration"
  [e4_rate]="@time_decim 1 2 @val_decim 2"
)
for run in "$@"; do
    [ -n "${X[$run]:-}" ] || { echo "unknown run $run"; exit 1; }
    tag="-s1280-${run//_/-}"; n=$NTRAIN; nv=$NVAL; ep=$EPOCHS; t=$TIME
    if [ -n "${SMOKE_N:-}" ]; then tag="$tag-smoke"; n=$SMOKE_N; nv=$((SMOKE_N / 4)); ep=2; t=00:40:00; fi
    sbatch --account=$ACCOUNT --constraint=$GPU --qos=$QOS --time=$t --gres=gpu:${NGPUS:-4} --cpus-per-task=$CPUS --job-name=ts_$run \
        --export=ALL,MODEL=MIFNO_ND,DV=32,LR=0.0016,CLIP=10,EPOCHS=$ep,NTRAIN=$n,NVAL=$nv,T_OUT=1280,TRAIN_DIR=$TRAIN_DIR,VAL_DIR=$VAL_DIR,D3_TAIL="128 256 512 640",M3_TAIL="16 64 80 80",TAG=$tag,INIT=,EXTRA_ARGS="$BASE ${X[$run]}" \
        $(dirname "$0")/train_mifno_nd_h100.slurm
done
