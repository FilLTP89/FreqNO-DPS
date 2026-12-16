#!/bin/bash
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
python measure_physics_hypotheses.py 16
