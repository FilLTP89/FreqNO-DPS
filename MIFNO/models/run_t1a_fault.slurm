#!/bin/bash
#SBATCH --job-name=t1a_fault
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/slurm_t1a_fault_%j.out
set -euo pipefail
module --no-pager purge
module --no-pager load pytorch-gpu/py3/2.8.0
cd /lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track1/MIFNO/models
M=/lustre/fsn1/projects/rech/yuw/upz57sx/MIFNO_logs/models
PA=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3
PF=MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film
S=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_fault_test
OUT=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/fault_fixed
mkdir -p "$OUT"
python -u eval_fault.py --events $S/ev_129000 $S/ev_129000_mw40 \
  --model "nd:B13=$M/bestmodel-$PA-B13-epochs60.pt,$M/architecture-$PA-B13-epochs60.json" \
  --model "nd:B14=$M/bestmodel-$PA-B14-t256-epochs60.pt,$M/architecture-$PA-B14-t256-epochs60.json" \
  --model "nd:v3final-nd=$M/bestmodel-$PF-v3final-nd-epochs100.pt,$M/architecture-$PF-v3final-nd-epochs100.json" \
  --model "nd:v3final-vanilla=$M/bestmodel-$PF-v3final-vanilla-epochs100.pt,$M/architecture-$PF-v3final-vanilla-epochs100.json" \
  --out_dir "$OUT"
