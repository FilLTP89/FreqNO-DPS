#!/bin/bash
# Phase A comparisons, run by eval_dev.slurm (EVAL_CMD="bash slurm/eval_phaseA.sh PART"):
#   hemews_indist  HEMEWS test (1000): run 2 / run 4 / new-loss fine-tunes / dv32 runs / vanilla, full 6.4 s window
#   hemews_moment  HEMEWS test (300): moment-tensor tests and time windows/steps for the finished fine-tunes
#   sem3d_time     new SEM3D test set (995, 12.8 s at 50 Hz view): time-study models vs run 2 on windows 6.4/9.6/12.8 s
# Checkpoints of runs still training are their current best (interim).
set -euo pipefail
PART=$1
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
P16=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate
P32=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain
R2=${P16}0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-epochs200
F=${P16}0p0008-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-ft
R3=${P32}27000-batchsize8-normedsource-nd-tf16-cf0-film-wiggles-epochs160
SP32=${P32}27000-batchsize8-normedsource-nd-tf16-cf0-film-spec-epochs160
NOTF=${P16}0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-clip10-notf-epochs200
V2=MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip-epochs200
VW=MIFNO3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-wiggles-epochs160
E=${P32}6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280
m() { echo "--model $1:$2=$M/bestmodel-$3.pt,$M/architecture-$3.json"; }
FT="$(m nd run2 $R2) $(m nd run4_wiggles $F-wiggles-epochs60) $(m nd ft_corr $F-corr-epochs60) $(m nd ft_causal $F-causal-epochs60) $(m nd ft_h1 $F-h1-epochs60) $(m nd ft_all3 $F-all3-epochs60)"
case $PART in
hemews_indist)
  python eval_step2.py ${D}_test --dir_train ${D}_train --n 1000 --tests indist --out $L/loss/step2_phaseA_indist.json \
    $(m vanilla vanilla_r2 $V2) $(m vanilla vanilla_dv32_wiggles_interim $VW) $FT $(m nd ft_spec $F-spec-epochs60) \
    $(m nd notf_interim $NOTF) $(m nd run3_dv32_interim $R3) $(m nd spec32_interim $SP32) ;;
hemews_moment)
  python eval_step2.py ${D}_test --dir_train ${D}_train --n 300 --tests moment time --out $L/loss/step2_phaseA_moment_time.json $FT ;;
sem3d_time)
  V=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_views/test_50hz_12s8
  python eval_step2.py $V --dir_train ${D}_train --n 1000 --tests time --windows 320 480 640 --steps 1 --crop_len 640 \
    --out $L/loss/step2_phaseA_sem3d_time.json $(m nd run2 $R2) \
    $(m nd e1_tf $E-e1-tf-epochs120) $(m nd e1_notf $E-e1-notf-epochs120) $(m nd e1_tf_s1 $E-e1-tf-s1-epochs120) \
    $(m nd e1_notf_s1 $E-e1-notf-s1-epochs120) $(m nd-crop e1_tf_cut $E-e1-tf-epochs120) $(m nd-crop e1_notf_cut $E-e1-notf-epochs120) \
    $(m nd e3_phys $E-e3-phys-epochs120) $(m nd e3_nophys $E-e3-nophys-epochs120) $(m nd e4_rate $E-e4-rate-epochs120) ;;
*) echo "unknown part $PART"; exit 1 ;;
esac
