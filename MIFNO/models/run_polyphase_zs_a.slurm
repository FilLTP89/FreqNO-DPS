#!/bin/bash
#SBATCH --job-name=ppi_zs_a
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/slurm_ppi_zs_a_%j.out
set -euo pipefail
mkdir -p /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs
module --no-pager purge
module --no-pager load arch/a100 pytorch-gpu/py3/2.8.0
cd /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models
python3 -u test_polyphase.py
python3 -u bench_polyphase_zero_shot.py --n 400 --n_q64 64 --do_profile \
    --models p32 B14 v3final-nd v3final-vanilla \
    --out /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/zero_shot_partA.json
