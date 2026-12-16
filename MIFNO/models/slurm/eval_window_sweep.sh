#!/bin/bash
# Step 5 pilot, part (b): pin down the one anomaly in 1341305 and anchor the protocol against the earlier study.
#
# The anchor mapping in 1341305's header was WRONG: the earlier study (eval_phaseA/B, --dt 0.02 --steps 1)
# gave its windows in 0.02 s samples, so its 320/480/640 are 6.4 / 9.6 / 12.8 s -- not 3.2 / 4.8 / 6.4 s.
# Read on the right axis, 1341305 already agrees with the LATER of the two earlier runs:
#     6.4 s   mine 2.338 (bands 0.78 ...)   evB 2.385 (0.72 ...)   evA 2.763 (0.34 ...)
#    12.8 s   mine 2.928 (0.58 ...)         evB 2.919 (0.59 ...)   evA 2.914 (0.24 ...)
# evA (2026-11-25) and evB (2026-11-26) ran the SAME checkpoint on the SAME set one day apart and disagree,
# with evA showing the collapsed-band signature everywhere; evA is superseded by a code fix between them.
#
# (A) reproduces evB's protocol exactly (the 50 Hz view, dt 0.02, k = 1) so the anchor is measured, not inferred.
# (B) sweeps T_w around the single anomaly of 1341305 -- 4.8 s (240 output samples), rel L1 2.974 with band
#     ratios 0.16/0.08/0.04 while both its neighbours 3.2 s and 6.4 s are healthy. Either it is a narrow
#     pathology at one output length or a broad dip; the 10 s number is only usable if it is narrow.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
M=../logs/models
L=../logs/loss
P=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280
D=/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0_train
MODELS=(--model "nd:e3phys=$M/bestmodel-$P-e3-phys-epochs120.pt,$M/architecture-$P-e3-phys-epochs120.json"
        --model "nd:e3nophys=$M/bestmodel-$P-e3-nophys-epochs120.pt,$M/architecture-$P-e3-nophys-epochs120.json")

echo "######## (A) evB protocol: 50 Hz view, dt 0.02, k=1, windows 6.4 / 9.6 / 12.8 s ########"
python -u eval_step2.py /lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_views/test_50hz_12s8 \
    --dir_train $D --tests time --n 128 --first 29000 --dt 0.02 --bs 8 \
    --windows 320 480 640 --steps 1 --out $L/eval_window_anchor.json "${MODELS[@]}"

echo "######## (B) dip sweep: SEM3D_T1280, dt 0.01, k=2, 2.4 s -> 6.4 s ########"
python -u eval_step2.py $SCRATCH/SEM3D_T1280/test \
    --dir_train $D --tests time --n 64 --first 29000 --dt 0.01 --bs 8 \
    --windows 240 320 400 440 480 520 560 640 --steps 2 \
    --out $L/eval_window_sweep.json "${MODELS[@]}"
