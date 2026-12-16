#!/bin/bash
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
python plot_v3_force_waveforms.py --out_dir ../logs/figures --n 120
