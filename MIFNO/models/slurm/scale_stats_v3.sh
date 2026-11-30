#!/bin/bash
# Amplitude constants of the v3 data: c_ref (moment tensors, campaign v3 sharp) and c_ref_F (surface forces)
set -euo pipefail
L=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs
python compute_scale_stats.py $SCRATCH/SEM3D_v3_sharp/train --n 1500 --out $L/scale_stats_v3.npz
python compute_scale_stats.py $SCRATCH/SEM3D_v3_force/train --n 1500 --force --out $L/scale_stats_v3_force.npz
