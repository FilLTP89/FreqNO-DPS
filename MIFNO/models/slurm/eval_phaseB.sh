#!/bin/bash
# Phase B (final) comparisons, run by eval_dev.slurm (EVAL_CMD="bash slurm/eval_phaseB.sh PART").
# Phase A (eval_phaseA.sh) already holds the finished dv16 models (run 2, run 4, fine-tunes, vanilla run 2);
# these parts add the models that were interim there or finished since.
#   hemews_dv32    HEMEWS test: final dv32 ND (run 3) vs final dv32 vanilla (same recipe), in-distribution (1000)
#                  and moment / time-window tests (300), with run 2 and vanilla run 2 as references
#   sem3d_e1       new SEM3D test (995, 12.8 s at 50 Hz): the four final E1 runs (time features on/off, 2 seeds),
#                  native and predict-12.8-s-then-cut
#   sem3d_other    same test: E3 (variable windows, physical / index time modes), E4 (two sampling rates), E2 (mix,
#                  interim if still training) and the HEMEWS-trained run 2 / run 3 as transfer references
#   hemews_late    HEMEWS test: runs finished after 26 Nov (no-time-feature run, BSP from scratch, BSP fine-tune of
#                  run 3, time-variable HEMEWS runs, second seeds); a missing checkpoint is skipped
set -euo pipefail
PART=$1
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0
V=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_views/test_50hz_12s8
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs; M=$L/models
P16=MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film
P32=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain
R2=${P16}-clip10-epochs200
R3=${P32}27000-batchsize8-normedsource-nd-tf16-cf0-film-wiggles-epochs160
V2=MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip-epochs200
V32=MIFNO3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-wiggles-epochs160
E=${P32}6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280
m() { echo "--model $1:$2=$M/bestmodel-$3.pt,$M/architecture-$3.json"; }
# like m, but only when the checkpoint exists
mq() { if [ -f "$M/bestmodel-$3.pt" ]; then m "$@"; else echo "skip $2 (no checkpoint)" >&2; fi; }
case $PART in
hemews_dv32)
  python eval_step2.py ${D}_test --dir_train ${D}_train --n 1000 --tests indist --out $L/loss/step2_phaseB_dv32_indist.json \
    $(m nd run3_dv32 $R3) $(m vanilla vanilla_dv32 $V32)
  python eval_step2.py ${D}_test --dir_train ${D}_train --n 300 --tests moment time --out $L/loss/step2_phaseB_dv32_moment_time.json \
    $(m nd run3_dv32 $R3) $(m nd-crop run3_dv32_crop $R3) $(m vanilla vanilla_dv32 $V32) $(m vanilla vanilla_r2 $V2) ;;
sem3d_e1)
  python eval_step2.py $V --dir_train ${D}_train --n 1000 --tests time --windows 320 480 640 --steps 1 --crop_len 640 \
    --out $L/loss/step2_phaseB_sem3d_e1.json \
    $(m nd e1_tf $E-e1-tf-epochs120) $(m nd e1_notf $E-e1-notf-epochs120) \
    $(m nd e1_tf_s1 $E-e1-tf-s1-epochs120) $(m nd e1_notf_s1 $E-e1-notf-s1-epochs120) \
    $(m nd-crop e1_tf_cut $E-e1-tf-epochs120) $(m nd-crop e1_notf_cut $E-e1-notf-epochs120) \
    $(m nd-crop e1_tf_s1_cut $E-e1-tf-s1-epochs120) $(m nd-crop e1_notf_s1_cut $E-e1-notf-s1-epochs120) ;;
sem3d_other)
  python eval_step2.py $V --dir_train ${D}_train --n 1000 --tests time --windows 320 480 640 --steps 1 --crop_len 640 \
    --out $L/loss/step2_phaseB_sem3d_other.json \
    $(m nd run2 $R2) $(m nd run3_dv32 $R3) \
    $(m nd e3_phys $E-e3-phys-epochs120) $(m nd e3_nophys $E-e3-nophys-epochs120) \
    $(m nd e4_rate $E-e4-rate-epochs120) $(m nd-crop e4_rate_cut $E-e4-rate-epochs120) \
    $(m nd e2_mix $E-e2-mix-epochs120) $(m nd-crop e2_mix_cut $E-e2-mix-epochs120) ;;
hemews_late)
  F32=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0008-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film-ft-bsp-epochs60
  VS1=MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip-seed1-epochs200
  MODELS="$(mq nd notf ${P16}-clip10-notf-epochs200) $(mq nd spec32 ${P32}27000-batchsize8-normedsource-nd-tf16-cf0-film-spec-epochs160)
    $(mq nd run3_ft_bsp $F32) $(mq nd run2_seed1 ${P16}-clip10-seed1-epochs200) $(mq vanilla vanilla_r2_seed1 $VS1)"
  TVM="$(mq nd run2 $R2) $(mq nd-crop run2_crop $R2) $(mq nd tv_phys ${P16}-timevar-phys-epochs200)
    $(mq nd tv_phys_notf ${P16}-timevar-phys-notf-epochs200) $(mq nd tvx ${P16}-tvx-epochs200) $(mq nd tvx_phys ${P16}-tvx-phys-epochs200)"
  python eval_step2.py ${D}_test --dir_train ${D}_train --n 1000 --tests indist --out $L/loss/step2_phaseB_late_indist.json $MODELS
  python eval_step2.py ${D}_test --dir_train ${D}_train --n 300 --tests time --out $L/loss/step2_phaseB_late_time.json $TVM ;;
*) echo "unknown part $PART"; exit 1 ;;
esac
