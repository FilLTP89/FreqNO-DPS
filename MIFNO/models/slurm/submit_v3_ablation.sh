#!/bin/bash
# MIFNO v3 ablations on the new SEM3D set (0.13 s source, 7 GLL, 10 s, trained at 50 Hz), dv32, 12 layers, 60 epochs.
#   bash submit_v3_ablation.sh B0 B1 ...        (SMOKE=1: 8 epochs on 512 samples, one A100 dev job)
#   TAIL256=1 and/or DV=48 change the trunk recipe (measured on an A100, job 1294714):
#     the 500-sample tail costs 1.31x the step time and 1.77x the memory of a 256 tail, and the HF-energy
#     probe on B9 found layers 10-11 carry 1.44e-02 / 6.39e-02 of their energy above 6 Hz but only 8.0e-04 /
#     1.3e-03 above 12.8 Hz -- 256 is the right stopping point for a 5 Hz target, 128 is not.
#     dv32->dv48 costs 1.71x (not the 2.25x a naive width^2 estimate gives) for 2.23x the parameters, so
#     TAIL256=1 DV=48 runs at 1.33x the time of the default recipe on 0.847x its memory.
#   B0  baseline: run-3 recipe without absolute time features (best E1 setting)
#   B1  + geology transposed to the receiver layout (geo_yx)
#   B2  B1 + spectral head (exact band-limited output) + source-time-function output layer (Green's function)
#   B3  B2 + per-band complex spectral loss         B4  B2 + AGC loss         B5  B2 + arrival-relative time features
#   B6  B2 + band loss + AGC loss + arrival features
#   B7  B2 + neural Green's function heads, linear in the moment tensor (@green_heads 6)
#   B8  B7 with 60 time modes (1.2 fmax x 10 s) from the 2nd time layer on: 128 256 500 500 samples, modes 16 60 60 60
#   B9  B7 with a 128-sample latent third axis from the source injection on: 60 modes in every layer after it
#   B10 B9 + @fft_fix: full third-axis band in the ModifyDimensions3d skip path (it kept only half the
#       Nyquist: a 3.2 Hz low-pass on a 10 s / 128-sample axis, measured) with an identity short-circuit
#       where no resampling is needed, and the Y/X branches of FactorizedSpectralConv3d resampled once so
#       they align with the Z branch at the three layers that change the third axis (32->128, 128->256,
#       256->500), where they used to hold the window compressed into its first S3/D3 and zeros after.
#   B11 B9's architecture with B6's losses -- the one combination the campaign never tried. The 2026-12-04 PGV
#       eval showed each ingredient owns a different defect: green heads -> overall error and PGV (-0.2704 vs
#       -0.3630), the band loss -> 0-1 Hz (2.351 -> 1.973), the AGC loss -> late windows and PGV. B9 has the
#       architecture and neither loss; B6 has both losses and neither architecture. Same D3 tail as B9 on
#       purpose: one variable against B9, so a win or a loss is attributable.
#   B12 DROPPED, not merely untried: the hypothesis was that augment.py's one-cell geology mirror forces the
#       trunk to learn a half-wavelength-inconsistent map. Measured in output space (job 1329859) the whole
#       registration error is worth -0.0001 rel L1 (-0.01%) with 7/16 samples improving -- noise. The exact
#       mirror fix stays in grid_conventions.md as a correctness note, but it buys no accuracy.
#   B14 THE BUNDLE: B13's moveout + B11's losses and arrival features + the two Step 3 flags (@source_phys,
#       @grid_fix), on the 256 tail. B11 and B13 beat B9 by different amounts on different criteria (B13 takes
#       sharp point, 2-5 Hz and PGV; B11 takes 0-1 Hz, the late coda, 1 s rise and the Mw 5.2 fault), so the
#       question is whether they add. It is also the only trained configuration where @arrival_features and
#       @moveout_spread coexist, which is what the aligned-frame fix in forward() exists for -- gate 9 of
#       verify_step3.py covers exactly this combination (ratio 2.0, superposition 5.8e-07, dt 0.292 %).
#   B13 B9 + @moveout_spread: the trunk predicts the field with geometric moveout and 1/R spreading divided
#       out, and both are restored analytically after band-limitation. Measured justification (job 1329859):
#       removing moveout+spreading moves 0.2564 -> 0.5352 of the field energy into the lowest wavenumbers
#       (+108.7%, every one of 16 samples improving, 1.275x-4.361x) and cuts the receiver-to-receiver
#       amplitude spread from 8.5 to 5.9. The restore is pure phase x positive gain, so M0 linearity and
#       superposition stay exact (gates D1 = [2.0, 2.0, 2.0], D2 = 2.9e-07) and band-limitation stays exact
#       (no onset taper -- deliberately dropped). One variable against B9.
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
  [B10]="$V2 @green_heads 6 @fft_fix"
  [B11]="$V2 @green_heads 6 @w_band 1 @w_agc 0.5 @arrival_features"
  [B13]="$V2 @green_heads 6 @moveout_spread"
  [B14]="$V2 @green_heads 6 @moveout_spread @w_band 1 @w_agc 0.5 @arrival_features @source_phys @grid_fix"
)
for run in "$@"; do
    [ -n "${X[$run]+x}" ] || { echo "unknown run $run"; exit 1; }
    D3T="64 128 256 500"; M3T="16 32 60 60"
    D3F=""; M3F=""
    [ "$run" = B8 ] && { D3T="128 256 500 500"; M3T="16 60 60 60"; }
    case "$run" in B9|B10|B11|B13|B14) D3F="32 32 32 32 128 128 128 128 128 256 500 500"; M3F="16 16 16 16 60 60 60 60 60 60 60 60";; esac
    TAGX=""
    if [ "${TAIL256:-0}" = 1 ]; then D3T="${D3T//500/256}"; D3F="${D3F//500/256}"; TAGX="$TAGX-t256"; fi
    [ "${DV:-32}" = 32 ] || TAGX="$TAGX-dv${DV}"
    if [ "${SMOKE:-0}" = 1 ]; then Q="--qos=qos_gpu_a100-dev --time=00:50:00 --gres=gpu:1 --cpus-per-task=16"; SM=1; else Q="--qos=qos_gpu_a100-t3 --time=20:00:00 --gres=gpu:4 --cpus-per-task=32"; SM=0; fi
    sbatch --parsable -A yuw@a100 -C a100 $Q --job-name=v3_$run \
        --export=ALL,SMOKE=$SM,MODEL=MIFNO_ND,DV=${DV:-32},NLAYERS=12,LR=0.0016,CLIP=10,EPOCHS=60,NTRAIN=9700,NVAL=960,T_OUT=1000,TRAIN_DIR=$S/train,VAL_DIR=$S/val,D3_TAIL="$D3T",M3_TAIL="$M3T",D3_FULL="$D3F",M3_FULL="$M3F",TAG=-v3-$run$TAGX,INIT=,EXTRA_ARGS="$BASE ${X[$run]}" \
        $(dirname "$0")/train_mifno_nd_h100.slurm
done
