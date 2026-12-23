#!/bin/bash
#SBATCH --job-name=ppi_zs1
#SBATCH --account=yuw@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --array=0-4
#SBATCH --output=/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/slurm_ppi_zs1_%A_%a.out
set -euo pipefail
mkdir -p /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs
module --no-pager purge
module --no-pager load arch/a100 pytorch-gpu/py3/2.8.0
cd /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models

MODELS=(B14 v3final-nd v3final-vanilla arm12_resinv_ampfilm nd48_arm12_unified_p2)
M="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "=== Running full zero-shot PPI benchmark for ${M} ==="
python3 -u bench_polyphase_zero_shot.py --n 400 --n_q64 64 \
    --models "${M}" \
    --out "/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/zero_shot_${M}.json"
