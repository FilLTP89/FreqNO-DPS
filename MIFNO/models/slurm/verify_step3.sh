#!/bin/bash
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
python -u verify_step3.py
