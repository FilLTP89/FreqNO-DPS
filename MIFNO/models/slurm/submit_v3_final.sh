#!/bin/bash
# MIFNO v3 final (ND): B9 architecture + all v3 components, joint moment-tensor + surface-force training on campaign v3.
#   bash submit_v3_final.sh            (SMOKE=1: 8 epochs on 512 mixed samples, one A100 dev job)
# 12 layers, dv 32, latent third axis 128 from the source injection, 60 time modes (1.2 fmax x 10 s), 9 Green heads
# (6 moment + 3 force), arrival features, spectral head, Green-function output with the 0.13 s source, band + AGC losses.
#   VARIANT=vanilla SS=_fixed EXTRA_MORE=@fixed_scales bash submit_v3_final.sh   (vanilla twin: fixed dimensional scales)
set -euo pipefail
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs
STF=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt
TR="$SCRATCH/SEM3D_v3_sharp/train $SCRATCH/SEM3D_v3_force/train"; VA="$SCRATCH/SEM3D_v3_sharp/val $SCRATCH/SEM3D_v3_force/val"
X="@t_hat_ref 50 @grad_ckpt @w_trace 0.5 @w_dt 0.5 @w_stft 0.25 @aux_ramp_epochs 15 @augment @scheduler cosine @warmup_epochs 3 @ema_decay 0.999"
X="$X @time_decim 2 @val_decim 2 @no_time_features @geo_yx @spectral_head @stf_layer $STF @green_heads 9 @source_basis"
X="$X @scale_stats_force $L/scale_stats_v3_force${SS:-}.npz @w_band 1 @w_agc 0.5 @arrival_features"
D3F="32 32 32 32 128 128 128 128 128 256 500 500"; M3F="16 16 16 16 60 60 60 60 60 60 60 60"
if [ "${SMOKE:-0}" = 1 ]; then Q="--qos=qos_gpu_a100-dev --time=00:50:00 --gres=gpu:1 --cpus-per-task=16"; SM=1
else Q="--qos=qos_gpu_a100-t3 --time=20:00:00 --gres=gpu:${NGPU:-8} --cpus-per-task=$((8 * ${NGPU:-8}))"; SM=0; fi
sbatch --parsable -A yuw@a100 -C a100 $Q ${DEP:+--dependency=$DEP} --job-name=v3_final_${VARIANT:-nd} \
    --export=ALL,SMOKE=$SM,MODEL=MIFNO_ND,DV=${DV:-32},NLAYERS=12,LR=0.0016,CLIP=10,EPOCHS=${EPOCHS:-100},NTRAIN=40000,NVAL=2000,T_OUT=1000,TRAIN_DIR="$TR",VAL_DIR="$VA",D3_FULL="$D3F",M3_FULL="$M3F",SCALE_STATS=$L/scale_stats_v3${SS:-}.npz,TAG=-v3final-${VARIANT:-nd},INIT=,EXTRA_ARGS="$X ${EXTRA_MORE:-}" \
    $(dirname "$0")/train_mifno_nd_h100.slurm
