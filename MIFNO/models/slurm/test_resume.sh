#!/bin/bash
# Short check of the training options of the 'wiggles' runs on 1 GPU: aux-loss ramp, augmentation, cosine + EMA,
# wall-time stop with EMA in the checkpoint, then resume from it.
set -euo pipefail
DATA=$SCRATCH/HEMEWS3D; LOGS=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/
D12="$(printf '32 %.0s' $(seq 16))"; M12="$(printf '16 %.0s' $(seq 16))"
D3="$(printf '32 %.0s' $(seq 12))64 128 256 320"; M3="$(printf '16 %.0s' $(seq 12))16 32 40 40"
ARGS="@model_type MIFNO_ND @nlayers 16 @branching_index 4 @dv 32 @list_D1 $D12 @list_D2 $D12 @list_D3 $D3
 @list_M1 $M12 @list_M2 $M12 @list_M3 $M3 @learning_rate 0.0016 @grad_clip 10 @batch_size 8 @source_orientation moment
 @normalize_source @n_time_freqs 16 @n_coord_freqs 0 @scale_stats $LOGS/scale_stats.npz @num_workers 8
 @dir_data_train $DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_train @dir_data_val $DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_val
 @dir_logs $LOGS @Ntrain 256 @Nval 64 @epochs 4 @additional_name -resumetest
 @w_trace 0.5 @w_dt 0.5 @w_stft 0.25 @aux_ramp_epochs 2 @augment @scheduler cosine @warmup_epochs 1 @ema_decay 0.99"
NAME=MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain256-batchsize8-normedsource-nd-tf16-cf0-film-resumetest
rm -f $LOGS/models/latest-$NAME.pt
echo "--- part 1: stops after the first epoch (wall time)"
torchrun --standalone --nproc_per_node=1 train.py $ARGS @walltime_hours 0.004 2>&1 | grep -v "it/s\]\|Warning\|WeightNorm\|strides"
python -c "import torch; c=torch.load('$LOGS/models/latest-$NAME.pt', map_location='cpu', weights_only=False); print('checkpoint epoch', c['epoch'], 'ema saved:', c['ema'] is not None, 'lr', c['optimizer']['param_groups'][0]['lr'])"
echo "--- part 2: resume"
torchrun --standalone --nproc_per_node=1 train.py $ARGS @restart_model $LOGS/models/latest-$NAME.pt 2>&1 | grep -v "it/s\]\|Warning\|WeightNorm\|strides"
python -c "
import json; d=json.load(open('$LOGS/loss/metrics-$NAME.json')); t=d['train']; v=d['val']
print('epochs', d['epochs']); print('lr', t['lr']); print('train obj (ramped)', [round(x,3) for x in t['loss_objective']])
print('train terms', {k: [round(x,3) for x in t[k]] for k in t if k.startswith('term_')})
print('val rel', [round(x,3) for x in v['loss_relative']], 'val obj', [round(x,3) for x in v['loss_objective']])
print('bands', v['bands_hz'], 'last ratio', [round(x,3) for x in v['band_energy_ratio'][-1]])"
python plot_val_cases.py $LOGS/models/bestmodel-$NAME-epochs4.pt $LOGS/models/architecture-$NAME-epochs4.json $DATA/HEMEWS3D_S32_Z32_T320_fmax5_rot0_val --idx 0 --out /tmp/resumetest.png 2>&1 | tail -1
