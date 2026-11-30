#!/bin/bash
set -euo pipefail
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs
python compute_scale_stats.py $SCRATCH/SEM3D_v3_sharp/train --n 1500 --fixed --out $L/scale_stats_v3_fixed.npz
python compute_scale_stats.py $SCRATCH/SEM3D_v3_force/train --n 1500 --force --fixed --out $L/scale_stats_v3_force_fixed.npz
