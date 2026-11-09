#!/bin/bash
# Stage data to SCRATCH (no-op if already there), then train on H100 once staging succeeded.
#   ./submit.sh          full training
#   ./submit.sh smoke    30-min check on qos_gpu_h100-dev (512 samples, 2 epochs)
cd "$(dirname "$0")"
jid=$(sbatch --parsable stage_data.slurm)
echo "staging job $jid"
if [ "${1:-}" = "smoke" ]; then
    sbatch --dependency=afterok:$jid --qos=qos_gpu_h100-dev --time=00:30:00 --export=ALL,SMOKE=1 train_mifno_nd_h100.slurm
else
    sbatch --dependency=afterok:$jid train_mifno_nd_h100.slurm
fi
