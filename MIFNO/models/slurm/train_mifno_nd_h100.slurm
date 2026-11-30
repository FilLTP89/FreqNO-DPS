#!/bin/bash
#SBATCH --job-name=mifno_nd
#SBATCH --account=odr@h100
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --time=20:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out

# Dimensionless MIFNO (MIFNO_ND, report ch. 14) on HEMEWS-3D, 4 x H100, project odr.
# Resubmits itself while the latest checkpoint exists (training stops ~1.5 epoch before
# the wall-time limit, see @walltime_hours).
# Smoke test:  sbatch --qos=qos_gpu_h100-dev --time=00:30:00 --export=ALL,SMOKE=1 train_mifno_nd_h100.slurm
# Same job on 4 x A100 80 GB (project yuw; same batch, so results compare directly; about 2x slower):
#   sbatch -A yuw@a100 -C a100 --qos=qos_gpu_a100-t3 --cpus-per-task=32 --export=ALL train_mifno_nd_h100.slurm
# Resubmits keep the account, GPU type, QoS and cores of the job that submits them.
set -euo pipefail

REPO=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS
DATA=${HEMEWS_SCRATCH:-$SCRATCH/HEMEWS3D}
LOGS=$REPO/MIFNO/logs/
SMOKE=${SMOKE:-0}
# Hyper-parameter overrides (defaults = first full run, job 549633). Exported, so resubmits keep them.
LR=${LR:-0.0004}
CLIP=${CLIP:-1.0}
TAG=${TAG:-}
DV=${DV:-16}                 # channels
MT=${MT:-32}                 # time modes of the last 2 layers (32 -> 5 Hz over 6.4 s, 40 -> 6.25 Hz)
EPOCHS=${EPOCHS:-200}
INIT=${INIT:-}               # optional state_dict to start from (fine-tuning); ignored when resuming
EXTRA_ARGS=${EXTRA_ARGS:-}   # further train.py options (losses, augmentation, scheduler, EMA)
MODEL=${MODEL:-MIFNO_ND}     # MIFNO_ND, or MIFNO (original, for the comparison of step 2)
NTRAIN=${NTRAIN:-27000}; NVAL=${NVAL:-2000}   # other datasets (SEM3D sets): sizes, folders, stored length
TRAIN_DIR=${TRAIN_DIR:-}; VAL_DIR=${VAL_DIR:-}; T_OUT=${T_OUT:-320}
D3_TAIL=${D3_TAIL:-}; M3_TAIL=${M3_TAIL:-}      # last 4 layers (time axis): sizes and modes
NLAYERS=${NLAYERS:-16}       # Fourier layers (>= 8)
export LR CLIP TAG DV MT EPOCHS INIT EXTRA_ARGS MODEL NTRAIN NVAL TRAIN_DIR VAL_DIR T_OUT D3_TAIL M3_TAIL NLAYERS D3_FULL M3_FULL SCALE_STATS
# GPUs of this job (sbatch --gres=gpu:N, kept by resubmits). Fewer than 4 GPUs: gradient accumulation keeps the
# global batch of 4 x 8 samples (same learning rate and schedule), so a chain may change shape between jobs.
NGPU=${SLURM_GPUS_ON_NODE:-4}; ACCUM=$(( 4 / NGPU > 1 ? 4 / NGPU : 1 ))

case "${SLURM_JOB_PARTITION:-}" in gpu_p5*) GPU=a100 ;; *) GPU=h100 ;; esac
# this job's QoS and time limit (resubmits keep them; the in-training stop follows the limit, e.g. 2 h dev chains)
QOS_NOW=$(squeue -h -j $SLURM_JOB_ID -o %q 2>/dev/null); QOS_NOW=${QOS_NOW:-qos_gpu_${GPU}-t3}
TLIM=$(squeue -h -j $SLURM_JOB_ID -o %l 2>/dev/null); TLIM=${TLIM:-20:00:00}
TLH=$(echo "$TLIM" | awk -F'[-:]' '{n=NF; d=(n==4)?$1:0; h=(n>=3)?$(n-2):0; m=$(n-1); printf "%.3f", d*24+h+m/60}')
module purge
module load arch/$GPU
module load pytorch-gpu/py3/2.8.0
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# mifno_model.py imports MIFNO.models.*, so the repo root must be importable
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
cd $REPO/MIFNO/models
mkdir -p $LOGS/models $LOGS/loss

# Output scale constant c_ref (computed once from 3000 training samples)
SCALE_STATS=${SCALE_STATS:-$LOGS/scale_stats.npz}     # amplitude constant c_ref (v3 data: scale_stats_v3.npz)
[ -f $SCALE_STATS ] || python compute_scale_stats.py $DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_train --n 3000 --out $SCALE_STATS

# Architecture of launch_mifno.sh: NLAYERS layers (default 16, >= 8: branching at layer 4), last 4 lift the 3rd axis
# from depth (32) to time (320)
LIST_D12="$(printf '32 %.0s' $(seq $NLAYERS))"
LIST_M12="$(printf '16 %.0s' $(seq $NLAYERS))"
LIST_D3="$(printf '32 %.0s' $(seq $((NLAYERS - 4))))${D3_TAIL:-64 128 256 320}"
LIST_M3="$(printf '16 %.0s' $(seq $((NLAYERS - 4))))${M3_TAIL:-16 32 $MT $MT}"   # layer N-3 sees 64 time samples: <= 33 modes
# full override of the third-axis sizes and modes (one value per layer), e.g. a latent third axis wider than the depth grid
[ -n "${D3_FULL:-}" ] && LIST_D3="$D3_FULL"
[ -n "${M3_FULL:-}" ] && LIST_M3="$M3_FULL"

if [ "$SMOKE" = "1" ]; then
    python test_mifno_nd.py $DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_val $LOGS/scale_stats.npz
    EXTRA="@Ntrain 512 @Nval 128 @epochs 8 @additional_name -smoke$TAG"; WALL=0.4
else
    EXTRA="@Ntrain $NTRAIN @Nval $NVAL @epochs $EPOCHS${TAG:+ @additional_name $TAG}"
    WALL=$(awk -v t=$TLH 'BEGIN {printf "%.2f", (t >= 10) ? t - 0.5 : t - 0.12}')
fi
if [ "$MODEL" = "MIFNO" ]; then   # original model: HEMEWS-normalised inputs, distance/Vs trace normalisation
    SUFFIX="-normedtraces"; MODEL_ARGS="@normalize_traces"
else
    SUFFIX="-nd-tf16-cf0-film"; MODEL_ARGS=""
fi
NAME="${MODEL}3D-moment-dv${DV}-${NLAYERS}layers-S32-T320-learningrate${LR//./p}-Ntrain$( [ "$SMOKE" = "1" ] && echo 512 || echo $NTRAIN)-batchsize8-normedsource${SUFFIX}$( [ "$SMOKE" = "1" ] && echo "-smoke$TAG" || echo "$TAG")"
LATEST=$LOGS/models/latest-$NAME.pt
RESTART=""
if [ -f "$LATEST" ]; then RESTART="@restart_model $LATEST"; echo "Resuming from $LATEST"
elif [ -n "$INIT" ]; then RESTART="@restart_model $INIT"; echo "Initialising from $INIT"; fi

NW=$(( ${SLURM_CPUS_PER_TASK:-96} / NGPU - 2 )); [ $NW -gt 12 ] && NW=12   # data-loader workers per GPU
srun torchrun --standalone --nproc_per_node=$NGPU train.py \
    @model_type $MODEL $MODEL_ARGS @nlayers $NLAYERS @branching_index 4 @dv $DV \
    @list_D1 $LIST_D12 @list_D2 $LIST_D12 @list_D3 $LIST_D3 \
    @list_M1 $LIST_M12 @list_M2 $LIST_M12 @list_M3 $LIST_M3 \
    @learning_rate $LR @grad_clip $CLIP @batch_size 8 @source_orientation moment @normalize_source \
    @n_time_freqs 16 @n_coord_freqs 0 @scale_stats $SCALE_STATS \
    @num_workers $NW @walltime_hours $WALL @accum_steps $ACCUM \
    @T_out $T_OUT \
    @dir_data_train ${TRAIN_DIR:-$DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_train} \
    @dir_data_val ${VAL_DIR:-$DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_val} \
    @dir_logs $LOGS $EXTRA $EXTRA_ARGS $RESTART

# Chain the next job while training is not finished
if [ "$SMOKE" != "1" ] && [ -f "$LATEST" ]; then
    echo "Latest checkpoint still present: resubmitting"
    # dev QoS allows 10 jobs per user (pending included): retry for a few minutes if the limit is hit
    for try in 1 2 3 4 5 6 7 8; do
        sbatch --account=$SLURM_JOB_ACCOUNT --constraint=$GPU --qos=$QOS_NOW --time=$TLIM \
            --gres=gpu:$NGPU --cpus-per-task=$SLURM_CPUS_PER_TASK ${RESUB_EXTRA:-} --export=ALL --job-name=$SLURM_JOB_NAME \
            $REPO/MIFNO/models/slurm/train_mifno_nd_h100.slurm && break
        sleep 45
    done
fi
