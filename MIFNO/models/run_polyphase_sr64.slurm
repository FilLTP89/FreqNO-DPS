#!/bin/bash
#SBATCH --job-name=ppi_sr64
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/slurm_ppi_sr64_%j.out
set -euo pipefail
mkdir -p /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs
module --no-pager purge
module --no-pager load arch/a100 pytorch-gpu/py3/2.8.0
cd /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models
python3 -u bench_polyphase_superres64.py \
    --truth_dir /lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_r130_64x64_truth \
    --out /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/superres64_results.json \
    --snap_out /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/superres64_showcase.npz
