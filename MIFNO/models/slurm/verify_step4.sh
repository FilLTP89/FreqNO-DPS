#!/bin/bash
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
python -u verify_step4.py
echo
echo "######## Step 3 gates re-run: a regression test on the return_basis / inject patch ########"
echo "######## every number must match job 1339426 exactly                               ########"
python -u verify_step3.py
