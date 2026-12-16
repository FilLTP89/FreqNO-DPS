#!/bin/bash
# Time histories of B1..B10 against SEM3D (logs/figures/v3_waveforms_*.png)
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
python plot_v3_waveforms.py --out_dir ../logs/figures --n 24
