#!/bin/bash
# Step 4: the stage-2 Green-basis residual on point forces (v3_stage2.Stage2Green, train_stage2.py).
#
#   SMOKE=1 bash submit_stage2_force.sh     4 epochs on 512 samples, dev QoS -- plumbing only
#   bash submit_stage2_force.sh             the full run on SEM3D_v3_force (9883 / 965), t3, self-chaining
#
# Stage 1 is the FROZEN snapshot of v3final-nd in $SCRATCH/step4_stage1 (green_heads 9, 500 tail, t_hat_ref 50),
# so the chain that keeps rewriting v3final-nd's checkpoint cannot move the reference underneath the experiment.
# Stage 2 carries the 256 tail: measured at 16 % off the step and 10.3 GB off the peak, and exact because the
# spectral head band-limit-resamples 256 -> 500 (Nyquist 4.0 against f_cut 1.2).
# Gates for all of this: verify_step4.py, job 1344490, 12/12 PASS.
set -euo pipefail
SD=$(cd "$(dirname "$0")" && pwd); MODELS=$(dirname "$SD")
S1=${S1:-$SCRATCH/step4_stage1}
D=$SCRATCH/SEM3D_v3_force
LOGS=/lustre/fsn1/projects/rech/yuw/upz57sx/MIFNO_logs/slurm
ARGS="--s1_arch $S1/stage1_arch.json --s1_ckpt $S1/stage1_ckpt.pt --dir_train $D/train --dir_val $D/val \
      --basis force --tail 256 --decim 2 --T_stored 1000 --grad_ckpt"

if [ "${SMOKE:-0}" = 1 ]; then
  JOB=s4f_smoke; QOS=qos_gpu_a100-dev; TIME=01:50:00; TAG=smoke-s4force; CHAIN=0
  ARGS="$ARGS --tag $TAG --epochs 4 --bs 8 --n_train 512 --n_val 128 --workers 4 --max_minutes 95"
else
  JOB=s4f; QOS=qos_gpu_a100-t3; TIME=19:50:00; TAG=s4force; CHAIN=1
  # max_minutes is checked AFTER each epoch, and an epoch costs ~80 min, so the budget has to leave a whole
  # epoch of margin inside the 1190 min wall limit -- 1150 did not, and job 1363411 was killed mid-epoch 15.
  ARGS="$ARGS --tag $TAG --epochs 60 --bs 8 --workers 8 --resume --max_minutes 1060"
fi
EPOCHS=$(echo "$ARGS" | sed -n 's/.*--epochs \([0-9]*\).*/\1/p')
MET=$MODELS/../logs/loss/metrics-stage2-$TAG-tail256-dv32.json

cat > /tmp/$USER-$JOB.slurm <<SL
#!/bin/bash
#SBATCH --job-name=$JOB
#SBATCH -A yuw@a100
#SBATCH -C a100
#SBATCH --qos=$QOS
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=$TIME
#SBATCH --output=$LOGS/${JOB}_%j.out
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.8.0
cd $MODELS
python -u train_stage2.py $ARGS
# self-resubmit until the epoch target is reached: train_stage2.py stops cleanly on its own budget, so this
# line is reached, and --resume picks the chain up from resume-stage2-<tag>.pt
DONE=\$(python -c "import json;print(len(json.load(open('$MET'))['val']))" 2>/dev/null || echo 0)
echo "chain: \$DONE / $EPOCHS epochs done"
if [ "$CHAIN" = 1 ] && [ "\$DONE" -lt $EPOCHS ]; then bash $SD/submit_stage2_force.sh; fi
SL
sbatch /tmp/$USER-$JOB.slurm
