#!/bin/bash
#SBATCH --job-name=t1a_s0jit
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/slurm_t1a_s0jit_%j.out
set -euo pipefail
module --no-pager purge
module --no-pager load pytorch-gpu/py3/2.8.0
cd /lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track1/MIFNO/models
python -u t1a_s0_and_timing.py
