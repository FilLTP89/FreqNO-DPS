#!/bin/bash
# Rise-time conversion test (eval_rise.py) on the 24 SEM3D events of pilot_stf.slurm (rows 129004-129027)
set -euo pipefail
python eval_rise.py --dir $SCRATCH/SEM3D_rise_test --rows $(seq 129004 129027) --rises 1000 560 280 130 --base 560 \
  --out_dir /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/figures/rise
