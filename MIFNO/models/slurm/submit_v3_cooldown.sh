#!/bin/bash
# Daedalus-style cooldown test (arXiv:2611.05735, daedalus.ethz.ch), as a fine-tune of the B6 ablation.
#
# Their claim: train the operator under a cheap proxy loss, then spend the final fifth of the epochs
# under the *physical* loss at the constant tail learning rate. Reported: -31% error on steady problems,
# no harm on evolution problems (-8% vs the proxy loss alone), +16% training time; the pure physical loss
# was *worse* on their evolution problems (+22%, +71% on the acoustic-wave case AWA-Layer).
#
# Our analogue: B6 trains on the physical time-domain terms (w_global 1, w_trace 0.5, w_dt 0.5, w_agc 0.5)
# together with the spectral / phase-free proxies (w_band 1, w_stft 0.25) throughout. The cooldown drops the
# proxies for the final epochs. Two arms, 12 epochs (= a fifth of B6's 60), identical data, identical
# constant learning rate 1.83e-4 (where B6's cosine sat at epoch 48, its 80% point), aux ramp off:
#
#   cool  @cooldown_proxy 0   proxies off   -> physical terms alone      (the cooldown)
#   ctl   @cooldown_proxy 1   proxies on    -> plain fine-tune, same lr  (the control)
#
# The only difference between the arms is the two proxy weights, so the comparison isolates the cooldown.
#   bash submit_v3_cooldown.sh cool ctl        (SMOKE=1: 8 epochs on 512 samples, one A100 dev job)
set -euo pipefail
S=$SCRATCH/SEM3D_T1000_r130_g7
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs
STF=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt
B6=$L/models/bestmodel-MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B6-epochs60.pt
[ -f "$B6" ] || { echo "missing B6 checkpoint: $B6"; exit 1; }
# B6's own recipe, with the aux ramp and the warmup removed (a fine-tune starts at full weights and full rate)
BASE="@t_hat_ref 50 @grad_ckpt @w_trace 0.5 @w_dt 0.5 @w_stft 0.25 @aux_ramp_epochs 0 @augment @scheduler cosine @warmup_epochs 1 @ema_decay 0.999 @time_decim 2 @val_decim 2 @no_time_features"
B6FLAGS="@geo_yx @spectral_head @stf_layer $STF @w_band 1 @w_agc 0.5 @arrival_features"
declare -A PROXY=( [cool]=0 [ctl]=1 )
# SEED=n repeats the pair with another initialisation; the tag keeps the runs apart.
SEEDTAG=""; [ "${SEED:-0}" != 0 ] && SEEDTAG="-s${SEED}"
for run in "$@"; do
    [ -n "${PROXY[$run]+x}" ] || { echo "unknown arm $run (use cool or ctl)"; exit 1; }
    if [ "${SMOKE:-0}" = 1 ]; then Q="--qos=qos_gpu_a100-dev --time=00:50:00 --gres=gpu:1 --cpus-per-task=16"; SM=1; NG=1
    else Q="--qos=qos_gpu_a100-t3 --time=06:00:00 --gres=gpu:4 --cpus-per-task=32"; SM=0; NG=4; fi
    sbatch --parsable -A yuw@a100 -C a100 $Q --job-name=v3_cd_$run \
        --export=ALL,SMOKE=$SM,MODEL=MIFNO_ND,DV=32,NLAYERS=12,LR=0.000183,CLIP=10,EPOCHS=12,NTRAIN=9700,NVAL=960,T_OUT=1000,TRAIN_DIR=$S/train,VAL_DIR=$S/val,D3_TAIL="64 128 256 500",M3_TAIL="16 32 60 60",TAG=-v3-B6ft-$run${SEEDTAG},INIT=$B6,EXTRA_ARGS="$BASE $B6FLAGS @cooldown_frac 1 @cooldown_proxy ${PROXY[$run]} @seed ${SEED:-0}" \
        $(dirname "$0")/train_mifno_nd_h100.slurm
done
