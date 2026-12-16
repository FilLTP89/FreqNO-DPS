#!/bin/bash
#SBATCH --job-name=t1b_ver
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/slurm_t1b_ver_%j.out
set -euo pipefail
module --no-pager purge; module --no-pager load pytorch-gpu/py3/2.8.0
cd /lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track1/MIFNO/models
python -u t1b_verify_arms.py
S=/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_fault_test
A=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/arms
python -u eval_fault.py --events $S/ev_129000 $S/ev_129000_mw40 \
  --model "nd:p32=/lustre/fsn1/projects/rech/yuw/upz57sx/mlmc_pilot/bestmodel-mlmc-p32.pt,/lustre/fsn1/projects/rech/yuw/upz57sx/mlmc_pilot/architecture-mlmc-p32.json" \
  --model "nd:arm1_resinv=$A/bestmodel-mlmc-arm1_resinv.pt,$A/architecture-mlmc-arm1_resinv.json" \
  --model "nd:arm2_ampfilm=$A/bestmodel-mlmc-arm2_ampfilm.pt,$A/architecture-mlmc-arm2_ampfilm.json" \
  --model "nd:arm3_pst=$A/bestmodel-mlmc-arm3_pst.pt,$A/architecture-mlmc-arm3_pst.json" \
  --out_dir /lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/fault_arms
