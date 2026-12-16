import os
import numpy as np
import timeit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import h5py
import json
import argparse
import math
import contextlib


from utils_models import get_batch_size, loss_criterion, RunningAverage, EarlyStopper
from ffno_model import FFNO_3D
from mifno_model import MIFNO_3D
from mifno_nd_model import MIFNO_ND_3D
from dataloaders import GeologyTracesSourceDataset, GeologyTracesSourceDatasetND
from v3_ops import OutputLayer
from scaling import to_physical, COND_DIM, N_LAMBDA_REF, T_HAT_REF
from torch.utils.data import default_collate


def save_atomic(obj, path):
    ''' torch.save to a temporary file, then rename: a full disk or a killed job never leaves a truncated file
    in place of the previous checkpoint '''
    tmp = path + '.tmp'
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class TimeCrop:
    ''' collate: one window length and one decimation factor per batch (same output length within a batch).
    Traces are cut to [0, T_w) and decimated by k; dt_hat is multiplied by k. Exact: HEMEWS traces are
    band-limited to ~6 Hz, well below the Nyquist frequency of dt = 0.04 s (12.5 Hz). '''
    def __init__(self, lengths, decims):
        self.lengths, self.decims = list(lengths), list(decims)

    def __call__(self, batch):
        b = list(default_collate(batch))
        # per-sample, per-component amplitude of the full window: the loss of a cropped window is measured
        # in units of the event's amplitude, not of the (possibly almost empty) window
        b.append(torch.stack([b[i].abs().mean(dim=(1, 2, 3, 4)) for i in (1, 2, 3)], dim=1))
        T_w = self.lengths[int(torch.randint(len(self.lengths), (1,)))] if self.lengths else b[1].shape[3]
        k = self.decims[int(torch.randint(len(self.decims), (1,)))]
        for i in (1, 2, 3):
            b[i] = b[i][:, :, :, :T_w:k, :].contiguous()
        if k != 1:
            b[8] = b[8] * k
            b[6] = b[6].clone()
            b[6][:, 3] += math.log(k)   # cond[3] = log(dt_hat / 0.1), see scaling.compute_scales
        return b
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from utils_metrics import lowpass_torch_butter
from losses_nd import objective, BandStats
import copy
from tqdm import tqdm

parser = argparse.ArgumentParser(prefix_chars='@')
parser.add_argument('@model_type', type=str, default="MIFNO", help="Architecture used: MIFNO, MIFNO_ND (dimensionless, report ch. 14) or FFNO")
parser.add_argument('@S_in', type=int, default=32, help="Size of the spatial input grid")
parser.add_argument('@S_in_z', type=int, default=32, help="Size of the spatial input grid")
parser.add_argument('@S_out', type=int, default=32, help="Size of the spatial output grid")
parser.add_argument('@T_out', type=int, default=320, help="Number of time steps")
parser.add_argument('@nlayers', type=int, help="Number of layers")
parser.add_argument('@branching_index', type=int, help="Index of the first FFNO block seeing the source")
parser.add_argument('@dv', type=int, help = "Number of channels")
parser.add_argument('@list_dv', type=int, nargs='+', help = "Number of channels in uplfit block + each Fourier block (used only in F-FNO, not in MIFNO)")
parser.add_argument('@list_D1', type=int, nargs='+', help = "Dimensions along the 1st dimension after each block")
parser.add_argument('@list_D2', type=int, nargs='+', help = "Dimensions along the 2nd dimension after each block")
parser.add_argument('@list_D3', type=int, nargs='+', help = "Dimensions along the 3rd dimension after each block")
parser.add_argument('@list_M1', type=int, nargs='+', help = "Number of modes along the 1st dimension after each block")
parser.add_argument('@list_M2', type=int, nargs='+', help = "Number of modes along the 2nd dimension after each block")
parser.add_argument('@list_M3', type=int, nargs='+', help = "Number of modes along the 3rd dimension after each block")
parser.add_argument('@Ntrain', type=int, default=27000, help="Number of training samples")
parser.add_argument('@Nval', type=int, default=3000, help="Number of validation samples")
parser.add_argument('@batch_size', type=int, default=16, help = 'batch size')
parser.add_argument('@source_orientation', type=str, default='angle', help="angle or moment")
parser.add_argument('@normalize_source', action='store_true', help='Whether to normalize the source position and the angles (if applicable)')
parser.add_argument('@normalize_traces', action='store_true', help='Whether to normalize the traces')
parser.add_argument('@padding', type=int, default=0, help = "Number of pixels for padding on each side of x and y")
parser.add_argument('@epochs', type=int, default=600, help = 'Number of epochs')
parser.add_argument('@learning_rate', type=float, default=0.0006, help='learning rate')
parser.add_argument('@loss_weights', type=float, nargs='+', default = [1.0, 0.0], help = "Weight of L1 loss, L2 loss")
parser.add_argument('@dir_data_train', type=str, nargs='+', default=['../data/formatted/HEMEWS3D_S32_Z32_T320_fmax5_rot0_train'], help="Name of folders with training data")
parser.add_argument('@dir_data_val', type=str, nargs='+', default=['../data/formatted/HEMEWS3D_S32_Z32_T320_fmax5_rot0_val'], help="Name of folders with training data")
parser.add_argument('@dir_logs', type=str, default='../logs/', help="Path to folder to store loss and models")
parser.add_argument('@additional_name', type=str, default="", help="string to add to the configuration name for saved outputs")
parser.add_argument('@restart_model', type=str, default="", help="Path to the model to use as initialization")
parser.add_argument('@start_epoch', type=int, default=0, help="Epoch to start, >0 if initializing with a trained model")
parser.add_argument('@seed', type=int, default=0, help="Seed to initialize pytorch")
parser.add_argument('@downsample_k', type=int, default=1, help="Downsample factor along time axis (1 = no downsample)")
parser.add_argument('@n_time_freqs', type=int, default=16, help="MIFNO_ND: number of sin/cos time features at the Q heads (up to fmax)")
parser.add_argument('@n_coord_freqs', type=int, default=0, help="MIFNO_ND: number of sin/cos coordinate features per axis at P (up to 1 cycle per wavelength)")
parser.add_argument('@no_film', action='store_true', help="MIFNO_ND: disable FiLM conditioning of the Q heads")
parser.add_argument('@scale_stats', type=str, default='', help="MIFNO_ND: npz with c_ref (compute_scale_stats.py)")
parser.add_argument('@grad_clip', type=float, default=1.0, help="Max gradient norm (0 = no clipping)")
parser.add_argument('@num_workers', type=int, default=8, help="Dataloader workers per GPU")
parser.add_argument('@w_trace', type=float, default=0., help="MIFNO_ND: weight of the per-trace relative L1 (losses_nd.py)")
parser.add_argument('@w_dt', type=float, default=0., help="MIFNO_ND: weight of the relative L1 on du/dt")
parser.add_argument('@w_stft', type=float, default=0., help="MIFNO_ND: weight of the multi-resolution STFT loss")
parser.add_argument('@w_env', type=float, default=0., help="MIFNO_ND: weight of the log-envelope loss (phase-free amplitude, losses_nd.env_loss)")
parser.add_argument('@env_win', type=int, default=16, help="MIFNO_ND: envelope window (samples)")
parser.add_argument('@w_global', type=float, default=1., help="MIFNO_ND: weight of the global relative L1")
parser.add_argument('@w_bsp', type=float, default=0., help="MIFNO_ND: weight of the log binned spectral power loss (losses_nd.bsp_loss)")
parser.add_argument('@w_corr', type=float, default=0., help="MIFNO_ND: weight of the snapshot cross-correlation regularisation (losses_nd.corr_loss, arXiv:2505.24145)")
parser.add_argument('@corr_lag', type=int, default=1, help="corr_loss: lag between the two snapshots (samples)")
parser.add_argument('@corr_centre', type=str, default='pair', choices=['pair', 'none'], help="corr_loss: fluctuation = u - mean of the two snapshots ('pair', paper) or raw u ('none')")
parser.add_argument('@w_causal', type=float, default=0., help="MIFNO_ND: weight of the causally weighted per-trace loss (losses_nd.causal_loss)")
parser.add_argument('@causal_eps', type=float, default=5., help="causal_loss: causality parameter epsilon")
parser.add_argument('@causal_chunks', type=int, default=32, help="causal_loss: number of time chunks")
parser.add_argument('@w_h1', type=float, default=0., help="MIFNO_ND: weight of the relative H1 loss (losses_nd.h1_loss)")
parser.add_argument('@w_band', type=float, default=0., help="v3: weight of the per-band relative complex spectral loss (losses_nd.band_loss)")
parser.add_argument('@band_df', type=float, default=0.1, help="v3: band width of band_loss in periods^-1 (0.1 = 0.5 Hz at fmax 5 Hz)")
parser.add_argument('@w_agc', type=float, default=0., help="v3: weight of the AGC-normalised relative L1 (losses_nd.agc_loss)")
parser.add_argument('@agc_win', type=int, default=25, help="v3: AGC window in samples (odd)")
parser.add_argument('@agc_floor', type=float, default=0.1, help="v3: AGC floor, fraction of the trace's largest running RMS")
parser.add_argument('@geo_yx', action='store_true', help="v3: transpose the geology [x, y, z] to the receiver layout [y, x] inside the model")
parser.add_argument('@source_phys', action='store_true', help="MIFNO_ND v3: 8 dimensionless source-geometry fields (offsets, 1/r, Gaussians, eikonal S-time cube) added to the source embedding at the branching index through a zero-initialised projection (position-only: keeps exact M0 linearity)")
parser.add_argument('@grid_fix', action='store_true', help="MIFNO_ND v3: get_grid samples i/n like the archived nodes instead of linspace(0,1,n) (+3.2%% stretch at 32), and @augment mirrors the geology with the registration-exact shift-by-1 instead of a plain flip")
parser.add_argument('@moveout_spread', action='store_true', help="MIFNO_ND v3: the heads predict the moveout-aligned, spreading-normalised Green's function; the output layer restores both (position-only, dimensionless, keeps exact M0 linearity and band-limitation)")
parser.add_argument('@fft_fix', action='store_true', help="v3: repair the third-axis FFT handling - full third-axis band in the ModifyDimensions3d skip path (it kept only half the Nyquist) plus an identity short-circuit when no resampling is needed, and resample the third axis once so the Y/X branches of FactorizedSpectralConv3d align with the Z branch when S3 != D3. Changes the architecture: off by default, so existing runs and resubmits are unaffected")
parser.add_argument('@arrival_features', action='store_true', help="v3: P/S travel times from the inputs, time features relative to them at the heads")
parser.add_argument('@spectral_head', action='store_true', help="v3: heads on the native time grid, exact band-limited resampling to the output length")
parser.add_argument('@f_cut', type=float, default=1.2, help="v3: band limit of the spectral head, periods^-1 (1.2 = 6 Hz at fmax 5 Hz)")
parser.add_argument('@stf_layer', type=str, default='', help="v3: source time function file; the network predicts the Green's function and the output is convolved with this source and the 5 Hz filtfilt Butterworth (v3_ops.OutputLayer)")
parser.add_argument('@green_heads', type=int, default=0, help="v3: neural Green's function heads, linear in the source (6: moment tensor; 9: + forces; 0 = off)")
parser.add_argument('@source_basis', action='store_true', help="v3: source vector [position, unit moment (6), unit force (3)] (point forces allowed; use @green_heads 9)")
parser.add_argument('@fixed_scales', action='store_true', help="v3 vanilla twin: fixed dimensional normalisation instead of the per-sample ND scales (scaling.model_inputs)")
parser.add_argument('@scale_stats_force', type=str, default='', help="v3: npz with c_ref_F for point forces (compute_scale_stats.py --force)")
parser.add_argument('@fmax', type=float, default=5.0, help="v3: fmax (Hz) of the data, to convert dt_hat to seconds for the output layer")
parser.add_argument('@hfs_patch', type=int, default=0, help="MIFNO_ND: high-frequency scaling after every Fourier layer, patch size (0 = off)")
parser.add_argument('@optimizer', type=str, default='adam', choices=['adam', 'soap'], help="Adam, or SOAP (third_party/soap.py)")
parser.add_argument('@soap_precond_freq', type=int, default=10, help="SOAP: preconditioner update frequency")
parser.add_argument('@grad_ckpt', action='store_true', help="MIFNO_ND: activation checkpointing of every Fourier layer (less memory, ~30%% more compute)")
parser.add_argument('@soap_betas', type=float, nargs=2, default=[0.9, 0.999], help="SOAP: (beta1, beta2); the authors use 0.95 0.95")
parser.add_argument('@amp_head', action='store_true', help="MIFNO_ND: learned per-receiver gain exp(g(x,y)) on the output")
parser.add_argument('@aux_ramp_epochs', type=int, default=0, help="MIFNO_ND: ramp the w_trace/w_dt/w_stft weights linearly from 0 over this many epochs (training only)")
parser.add_argument('@cooldown_frac', type=float, default=0., help="Daedalus-style cooldown: final fraction of the epochs trained on the physical (time-domain) terms alone, at the constant tail learning rate. 0 disables it (default)")
parser.add_argument('@cooldown_proxy', type=float, default=0., help="cooldown: factor applied to the spectral/phase-free proxy weights (w_band, w_stft, w_bsp, w_env) during the cooldown (0 = switch them off)")
parser.add_argument('@trace_floor', type=float, default=0.1, help="MIFNO_ND: per-trace scale floor, fraction of the sample mean |u|")
parser.add_argument('@augment', action='store_true', help="MIFNO_ND: random D4 symmetry of the training samples (augment.py)")
parser.add_argument('@scheduler', type=str, default='plateau', help="plateau (ReduceLROnPlateau) or cosine (warmup + cosine decay)")
parser.add_argument('@warmup_epochs', type=int, default=3, help="cosine: linear warmup epochs")
parser.add_argument('@lr_min_factor', type=float, default=0.01, help="cosine: final lr / peak lr")
parser.add_argument('@ema_decay', type=float, default=0., help="EMA of the weights (per step) used for validation and the saved best model; 0 = off")
parser.add_argument('@time_crop_lengths', type=int, nargs='*', default=[], help="MIFNO_ND: training windows drawn per batch among these lengths (samples at the stored dt); empty = full window")
parser.add_argument('@time_decim', type=int, nargs='*', default=[1], help="MIFNO_ND: time decimation factors drawn per batch (dt_hat is multiplied accordingly)")
parser.add_argument('@val_T_w', type=int, default=0, help="MIFNO_ND: validation window length (0 = full)")
parser.add_argument('@val_decim', type=int, default=1, help="MIFNO_ND: validation decimation factor")
parser.add_argument('@t_hat_ref', type=float, default=T_HAT_REF, help="MIFNO_ND: reference window in periods of fmax (HEMEWS 6.4 s x 5 Hz = 32); time features, duration conditioning and physical time modes are relative to it")
parser.add_argument('@cond_duration', action='store_true', help="MIFNO_ND: append the window length (in periods) to the conditioning")
parser.add_argument('@time_modes_physical', action='store_true', help="MIFNO_ND: time-axis spectral weights indexed by physical frequency (number of time modes follows the window length)")
parser.add_argument('@time_norm', type=str, default='ref', choices=['ref', 'window'], help="MIFNO_ND: time index at Q = absolute time in periods ('ref') or fraction of the output window t/duration ('window')")
parser.add_argument('@no_time_features', action='store_true', help="MIFNO_ND: no explicit time index at the Q heads (ablation)")
parser.add_argument('@walltime_hours', type=float, default=0., help="Stop cleanly (keeping the latest checkpoint) before this many hours; 0 = no limit")
parser.add_argument('@accum_steps', type=int, default=1, help="micro-batches per optimizer step (gradient accumulation): 1 GPU x 4 steps = 4 GPUs x 1 step, same global batch and learning rate")
options = parser.parse_args().__dict__
t_start = timeit.default_timer()

torch.manual_seed(options['seed'])
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


dir_logs = options['dir_logs']                    
batch_size = options['batch_size']
Ntrain = options['Ntrain']
Nval = options['Nval']
learning_rate = options['learning_rate']
weight_decay = 0.00001
patience = 60 # number of epochs to wait for the validation loss to decrease before stopping the training
epochs = options['epochs']
# Daedalus-style cooldown: first epoch index (0-based) of the final cooldown_frac of the run.
# cooldown_frac = 0 leaves cooldown_start = epochs, so no epoch is ever a cooldown epoch and
# both the learning-rate schedule and the loss weights are exactly those of an unpatched run.
cooldown_start = epochs - int(round(options['cooldown_frac'] * epochs)) if options['cooldown_frac'] > 0 else epochs
start_epoch = options['start_epoch']
loss_weights = options['loss_weights']
restart_model = options['restart_model']

# Model parameters
model_type = options['model_type']
source_orientation = options['source_orientation']
normalize_source = options['normalize_source']
if normalize_source:
    transform_position=[9600,9600,-9600]
else:
    transform_position = None
    
if options['normalize_traces']:
    normalize_traces = 'distance_Vs'
else:
    normalize_traces = None
nlayers = options['nlayers']
S_in = options['S_in']
S_in_z = options['S_in_z']
S_out = options['S_out']
T_out = options['T_out']
padding = options['padding']


if __name__ == '__main__':
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    verbose = 2 if rank == 0 else 0

    is_nd = model_type == 'MIFNO_ND'
    # objective of losses_nd.py (extra loss terms, val selection on it): MIFNO_ND, or the original MIFNO when an
    # extra term is requested (same training recipe for both models)
    use_obj = is_nd or any(options[k] > 0 for k in ('w_trace', 'w_dt', 'w_stft', 'w_env', 'w_bsp', 'w_corr', 'w_causal', 'w_h1', 'w_band', 'w_agc'))
    c_ref = 1.0
    if is_nd:
        if options['scale_stats'] == '':
            raise Exception("MIFNO_ND needs @scale_stats (run compute_scale_stats.py first)")
        c_ref = float(np.load(options['scale_stats'])['c_ref'])

    if is_nd:
        c_ref_F = float(np.load(options['scale_stats_force'])['c_ref']) if options['scale_stats_force'] else 1.0
        train_data = GeologyTracesSourceDatasetND(options['dir_data_train'], T_out=T_out, S_in=S_in, S_in_z=S_in_z,
                                                  S_out=S_out, N=Ntrain, c_ref=c_ref, augment=options['augment'],
                                                  exact_mirror=options['grid_fix'],
                                                  source_basis=options['source_basis'], c_ref_F=c_ref_F, fixed_scales=options['fixed_scales'])
        val_data = GeologyTracesSourceDatasetND(options['dir_data_val'], T_out=T_out, S_in=S_in, S_in_z=S_in_z,
                                                S_out=S_out, N=Nval, c_ref=c_ref, source_basis=options['source_basis'],
                                                c_ref_F=c_ref_F, fixed_scales=options['fixed_scales'])
        with h5py.File(val_data.all_files[0], 'r') as _f:
            data_dt = float(_f.attrs.get('dt', 0.02))     # stored time step (HEMEWS 0.02 s, new SEM3D sets 0.01 s)
    else:
        data_dt = 0.02
        train_data = GeologyTracesSourceDataset(options['dir_data_train'], S_in=S_in, S_in_z=S_in_z,
                                              S_out=S_out, T_out=T_out,
                                              transform_a='normal', N=Ntrain, orientation=source_orientation, 
                                              transform_position=transform_position, transform_angle='unit',
                                              transform_traces=normalize_traces, augment=options['augment'],
                                              exact_mirror=options['grid_fix'])
        val_data = GeologyTracesSourceDataset(options['dir_data_val'], S_in=S_in, S_in_z=S_in_z,
                                            S_out=S_out, T_out=T_out,
                                            transform_a='normal', N=Nval, orientation=source_orientation,
                                            transform_position=transform_position, transform_angle='unit',
                                            transform_traces=normalize_traces)
        
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_data,
                                                                    shuffle=True,
                                                                    num_replicas=world_size,
                                                                    rank=rank)

    time_varying = is_nd and (len(options['time_crop_lengths']) > 0 or options['time_decim'] != [1])
    train_loader = torch.utils.data.DataLoader(train_data,
                                               batch_size=batch_size,
                                               pin_memory=True,
                                               num_workers=options['num_workers'],
                                               persistent_workers=True,
                                               sampler=train_sampler,
                                               collate_fn=TimeCrop(options['time_crop_lengths'], options['time_decim']) if time_varying else None
    )
    
    val_crop = is_nd and (options['val_T_w'] > 0 or options['val_decim'] != 1)
    val_loader = torch.utils.data.DataLoader(val_data,
                                             batch_size=batch_size,
                                             shuffle=True,
                                             num_workers=options['num_workers'],
                                             collate_fn=TimeCrop([options['val_T_w']] if options['val_T_w'] > 0 else [],
                                                                 [options['val_decim']]) if val_crop else None)

    if verbose:
        print(f'using {len(train_data)} training data and {len(val_data)} validation data')

    ### MODEL
    device = torch.device(f"cuda:{local_rank}")


    dv = options['dv']
    list_D1 = np.array(options['list_D1']).astype(int)
    list_D2 = np.array(options['list_D2']).astype(int)
    list_D3 = np.array(options['list_D3']).astype(int)
    list_M1 = np.array(options['list_M1']).astype(int)
    list_M2 = np.array(options['list_M2']).astype(int)
    list_M3 = np.array(options['list_M3']).astype(int)

    assert nlayers == list_D1.shape[0]

    name_config = f"{model_type}3D-{source_orientation}-dv{dv}-{nlayers}layers-S{S_in}-T320-"\
        f"learningrate{str(learning_rate).replace('.','p')}-Ntrain{Ntrain}-batchsize{batch_size}"
    if normalize_source:
        name_config += "-normedsource"
    if normalize_traces is not None:
        name_config += "-normedtraces"
    if is_nd:
        name_config += f"-nd-tf{options['n_time_freqs']}-cf{options['n_coord_freqs']}" + ("-nofilm" if options['no_film'] else "-film")
    name_config += options['additional_name']

    ## Build the initial model
    if model_type == 'MIFNO':
        branching_index = options['branching_index']
        if source_orientation == 'angle':
            input_dim = 4 # a, x, y, z
            output_dim = 1
            source_dim = 6 # 3 coordinates + 3 angles
            model = MIFNO_3D(list_D1, list_D2, list_D3,
                             list_M1, list_M2, list_M3, dv,
                            input_dim=input_dim, output_dim=output_dim, source_dim=source_dim, 
                            n_layers=nlayers, branching_index=branching_index, padding=padding,
            )

        elif source_orientation == 'moment':
            input_dim = 4 # a, x, y, z
            output_dim = 1
            source_dim = 9 # 3 coordinates + 6 moment tensor components
            model = MIFNO_3D(list_D1, list_D2, list_D3,
                             list_M1, list_M2, list_M3, dv,
                            input_dim=input_dim, output_dim=output_dim, source_dim=source_dim,
                            n_layers=nlayers, branching_index=branching_index, padding=padding,
            )

        else:
            raise Exception(f"source {source_orientation} is not defined")
    
    if model_type == 'MIFNO_ND':
        branching_index = options['branching_index']
        input_dim = 1   # log(Vs/V0); coordinates are built inside the model
        output_dim = 1
        source_dim = 12 if options['source_basis'] else 9   # position + unit moment tensor (+ unit force)
        model = MIFNO_ND_3D(list_D1, list_D2, list_D3, list_M1, list_M2, list_M3, dv,
                            output_dim=output_dim, source_dim=source_dim, cond_dim=COND_DIM,
                            branching_index=branching_index, n_layers=nlayers, padding=padding,
                            n_time_freqs=options['n_time_freqs'], n_coord_freqs=options['n_coord_freqs'],
                            use_film=not options['no_film'], cond_duration=options['cond_duration'],
                            time_features=not options['no_time_features'], time_norm=options['time_norm'],
                            amp_head=options['amp_head'], hfs_patch=options['hfs_patch'],
                            time_modes_physical=options['time_modes_physical'], t_hat_ref=options['t_hat_ref'],
                            geo_yx=options['geo_yx'], arrival_feats=options['arrival_features'], fft_fix=options['fft_fix'], moveout_spread=options['moveout_spread'],
                            source_phys=options['source_phys'], grid_fix=options['grid_fix'],
                            spectral_head=options['spectral_head'], f_cut=options['f_cut'], green_heads=options['green_heads'])
        model.grad_ckpt = options['grad_ckpt']

    if model_type == 'FFNO':
        list_dv = np.array(options['list_dv']).astype(int)
        if source_orientation == 'angle':
            input_dim = 10 # a, x, y, z, x_s, y_s, z_s, strike, dip, rake
            output_dim = 1
            model = FFNO_3D(list_D1, list_D2, list_D3,
                            list_M1, list_M2, list_M3, dv, list_dv,
                            input_dim=input_dim, output_dim=output_dim, list_width=list_dv,
                            n_layers=nlayers, padding=padding
            )

        elif source_orientation == 'moment':
            input_dim = 13 # a, x, y, z, x_s, y_s, z_s, Mxx, Myy, Mzz, Mxy, Mxz, Myz
            output_dim = 1
            model = FFNO_3D(list_D1, list_D2, list_D3,
                            list_M1, list_M2, list_M3, dv,
                            input_dim=input_dim, output_dim=output_dim, list_width=list_dv,
                            n_layers=nlayers, padding=padding
            )

        else:
            raise Exception(f"source {source_orientation} is not defined")
    
    
    if rank == 0:
        if model_type in ('MIFNO', 'MIFNO_ND'):
            with open(f"{dir_logs}models/architecture-{name_config}-epochs{epochs}.json", mode='w', encoding='utf-8') as param_file:
                json.dump({'architecture':{'model type':model_type,
                                           'input dim':input_dim,
                                           'output dim':output_dim,
                                           'source dim':source_dim,
                                           'nlayers':nlayers,
                                           'branching index':branching_index,
                                           'dv':dv,
                                           'list D1':list(list_D1.astype(float)),
                                           'list D2':list(list_D2.astype(float)),
                                           'list D3':list(list_D3.astype(float)),
                                           'list M1':list(list_M1.astype(float)),
                                           'list M2':list(list_M2.astype(float)),
                                           'list M3':list(list_M3.astype(float)),
                                           'padding':padding,
                                           'n time freqs':options['n_time_freqs'] if is_nd else None,
                                           'n coord freqs':options['n_coord_freqs'] if is_nd else None,
                                           'film':(not options['no_film']) if is_nd else None,
                                           'cond duration':options['cond_duration'] if is_nd else None,
                                           'time features':(not options['no_time_features']) if is_nd else None,
                                           'time norm':options['time_norm'] if is_nd else None,
                                           'amp head':options['amp_head'] if is_nd else None,
                                           'hfs patch':options['hfs_patch'] if is_nd else None,
                                           'time modes physical':options['time_modes_physical'] if is_nd else None,
                                           'geo yx':options['geo_yx'] if is_nd else None,
                                           'fft fix':options['fft_fix'] if is_nd else None,
                                               'moveout spread':options['moveout_spread'] if is_nd else None,
                                               'source phys':options['source_phys'] if is_nd else None,
                                               'grid fix':options['grid_fix'] if is_nd else None,
                                           'arrival features':options['arrival_features'] if is_nd else None,
                                           'spectral head':options['spectral_head'] if is_nd else None,
                                           'f cut':options['f_cut'] if is_nd else None,
                                           'green heads':options['green_heads'] if is_nd else None,
                                           'source basis':options['source_basis'] if is_nd else None,
                                           'fixed scales':options['fixed_scales'] if is_nd else None,
                                           'stf layer':options['stf_layer'] if is_nd else None,
                                           'fmax':options['fmax'] if is_nd else None,
                                           'time crop lengths':options['time_crop_lengths'] if is_nd else None,
                                           'time decim':options['time_decim'] if is_nd else None,
                            },
                           'scaling':{'c_ref':c_ref, 'c_ref_F':c_ref_F if is_nd else None, 'n_lambda_ref':N_LAMBDA_REF, 't_hat_ref':options['t_hat_ref'],
                                      'U':'c_ref M0 fmax / (rho Vs_src^1.5 V0^1.5 R)', 'a_in':'log(Vs/V0)'} if is_nd else None,
                           
                           'optimization':{'weight decay':weight_decay,
                                           'patience':patience,
                                           'epochs':epochs,
                                           'learning rate':learning_rate,
                                           'loss weights (L1, L2)':loss_weights,
                                           **{k: options[k] for k in ('optimizer', 'soap_precond_freq', 'soap_betas', 'w_corr', 'corr_lag', 'corr_centre', 'w_causal', 'causal_eps', 'causal_chunks', 'w_h1', 'w_bsp', 'w_env', 'env_win', 'w_global', 'w_trace', 'w_dt', 'w_stft', 'trace_floor', 'aux_ramp_epochs', 'augment',
                                                                      'scheduler', 'warmup_epochs', 'lr_min_factor',
                                                                      'ema_decay', 'grad_clip')}
                           },
                           
                           'data':{'Ntrain':Ntrain,
                                   'Nval':Nval,
                                   'batch size':batch_size,
                                   'source orientation':source_orientation,
                                   'normalize source':normalize_source,
                                   'transform position':transform_position,
                                   'normalize traces':normalize_traces,
                                   'data train':options['dir_data_train'],
                                   'data val':options['dir_data_val']
                           },

                }, param_file)

        if model_type == 'FFNO':
            with open(f"{dir_logs}models/architecture-{name_config}-epochs{epochs}.json", mode='w', encoding='utf-8') as param_file:
                json.dump({'architecture':{'model type':model_type,
                                           'input dim':input_dim,
                                           'output dim':output_dim,
                                           'nlayers':nlayers,
                                           'list dv':list(list_dv.astype(float)),
                                           'list D1':list(list_D1.astype(float)),
                                           'list D2':list(list_D2.astype(float)),
                                           'list D3':list(list_D3.astype(float)),
                                           'list M1':list(list_M1.astype(float)),
                                           'list M2':list(list_M2.astype(float)),
                                           'list M3':list(list_M3.astype(float)),
                                           'padding':padding},
                           
                           'optimization':{'weight decay':weight_decay,
                                           'patience':patience,
                                           'epochs':epochs,
                                           'learning rate':learning_rate,
                                           'loss weights (L1, L2)':loss_weights
                           },
                           
                           'data':{'Ntrain':Ntrain,
                                   'Nval':Nval,
                                   'batch size':batch_size,
                                   'source orientation':source_orientation,
                                   'normalize source':normalize_source,
                                   'transform position':transform_position,
                                   'normalize traces':normalize_traces,
                                   'data train':options['dir_data_train'],
                                   'data val':options['dir_data_val']
                           }
                }, param_file)

    
    # Store losses history (overwritten when resuming)
    train_history = {'loss_relative':[], 'loss_absolute':[]}
    val_history = {'loss_relative':[], 'loss_absolute':[], 'loss_relative_physical':[]}
    best_loss = np.inf

    restore_optim = None
    if restart_model != "":  # initialize weights with a trained model
        ckpt = torch.load(restart_model, map_location=device)
 
        # New format: dict with 'model', 'optimizer', etc.
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
            restore_optim = ckpt
            start_epoch = ckpt['epoch'] + 1
            best_loss = ckpt['best_loss']
            train_history = ckpt['train_history']
            val_history = ckpt['val_history']
            if verbose:
                print(f"Resuming from epoch {start_epoch} (best_loss={best_loss:.5f})")
        else:
            # plain state_dict (fine-tuning): layers added since (gain head) keep their initialisation
            missing, unexpected = model.load_state_dict(ckpt, strict=False)
            new = [k for k in missing if k.replace('module.', '').startswith(('gain.', 'hfs.'))]
            if unexpected or len(new) != len(missing):
                raise RuntimeError(f'incompatible init: missing {missing}, unexpected {unexpected}')
            if verbose:
                print(f"model loaded! ({len(new)} new gain-head / HFS tensors initialised)")

    # ---- Train all params (you requested unfreeze everything) ----
    for name, p in model.named_parameters():
        p.requires_grad = True
    if verbose:
        print("Training all parameters")

    if torch.cuda.device_count() >= 1:
        NGPUs = torch.cuda.device_count()
    else:
        NGPUs = 0
    if verbose:
        print(f'Using {NGPUs} GPUs for training')

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if verbose:
        print(f"Num trainable params: {sum(p.numel() for p in trainable_params):.2e}")

    model.to(device)
    # broadcast_buffers=False: buffers are constants, and validation runs on rank 0 only (no collective may run there)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False,
                broadcast_buffers=False)


    if verbose:
        nb_params = 0
        for name, layer in model.named_parameters():
            nb_params += torch.numel(layer)
        print(f'Total nb of parameters : {nb_params:.2e}')

    
    ### OPTIMIZER
    accum = max(options['accum_steps'], 1)
    global_bs = batch_size * world_size * accum
    reference_bs = 128
    if options['optimizer'] == 'soap':   # same learning rate as Adam; Adam-like betas; no extra weight decay
        try:
            from third_party.soap import SOAP
        except ImportError:
            from MIFNO.models.third_party.soap import SOAP
        optimizer = SOAP(trainable_params, lr=learning_rate * (global_bs / reference_bs), betas=tuple(options['soap_betas']),
                         weight_decay=0., precondition_frequency=options['soap_precond_freq'])
    else:
        optimizer = optim.Adam(trainable_params, lr=learning_rate * (global_bs / reference_bs), betas=(0.9, 0.999))

    if options['scheduler'] == 'cosine':
        wu, fmin = max(options['warmup_epochs'], 1), options['lr_min_factor']
        def lr_factor(e):
            if e < wu:
                return (e + 1) / wu
            e = min(e, max(cooldown_start, wu))  # cooldown: constant tail rate (no-op when disabled)
            return fmin + (1 - fmin) * 0.5 * (1 + math.cos(math.pi * min(e - wu, epochs - wu) / max(epochs - wu, 1)))
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    else:
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min', factor=0.5, patience=15
        )

    # EMA of the weights, on rank 0 only (validation and saving happen there)
    ema_model = None
    if options['ema_decay'] > 0 and rank == 0:
        ema_model = copy.deepcopy(model.module).eval()
        for q in ema_model.parameters():
            q.requires_grad_(False)
        if restore_optim is not None and restore_optim.get('ema') is not None:
            ema_model.load_state_dict(restore_optim['ema'])
        ema_params = list(ema_model.parameters())
        live_params = list(model.module.parameters())
 
    early_stopper = EarlyStopper(patience=patience, min_delta=0.0001)
 
    if restore_optim is not None and restore_optim.get('optimizer') is not None:
        optimizer.load_state_dict(restore_optim['optimizer'])
        lr_scheduler.load_state_dict(restore_optim['scheduler'])
        if verbose:
            print(f"Optimizer and scheduler restored from checkpoint")
    elif restore_optim is not None:
        # checkpoint rebuilt from a best model (rebuild_checkpoint.py): fresh Adam moments, schedule fast-forwarded
        if options['scheduler'] == 'cosine':
            for _ in range(start_epoch):
                lr_scheduler.step()
        elif train_history.get('lr'):
            for g in optimizer.param_groups:
                g['lr'] = train_history['lr'][-1]
        if verbose:
            print(f"Rebuilt checkpoint: fresh optimizer state, lr = {optimizer.param_groups[0]['lr']:.3e} at epoch {start_epoch}")
    
    def run_batch(batch, net=None):
        net = model if net is None else net
        ''' returns predictions, targets, batch size and per-sample U (None for MIFNO) '''
        a = batch[0].to(device, non_blocking=True)
        u = tuple(batch[i].to(device, non_blocking=True) for i in (1, 2, 3))
        s = batch[4].to(device, non_blocking=True)
        if is_nd:
            U = batch[5].to(device)
            cond = batch[6].to(device)
            L_over_lam = batch[7].to(device)
            dt_hat = batch[8].to(device)
            k = options['downsample_k']
            u = tuple(ui[:, :, :, ::k, :] for ui in u)
            out = net(a, s, cond, L_over_lam, dt_hat * k, T_out=u[0].shape[3])
            if options['stf_layer']:    # Green's function -> response to the data's source, low-passed as the data
                dt_s = float(dt_hat[0]) * k / options['fmax']
                out = tuple(output_layer(o[..., 0], options['stf_layer'], dt_s)[..., None] for o in out)
            run_batch.scales = batch[9].to(device) if len(batch) > 9 else None
            run_batch.dt_hat = float(batch[8][0]) * k
        else:
            U = None
            out = net(a, s)
        return out, u, get_batch_size(a), U

    output_layer = OutputLayer(fmax=options['fmax'])
    run_batch.scales = None
    run_batch.dt_hat = 0.1     # HEMEWS: dt * fmax (original MIFNO)
    time_stop = False
    last_epoch_saved = start_epoch
    epoch_times = []
    ep = start_epoch - 1      # defined even when a resumed job has no epoch left to run
    ### TRAINING       
    for ep in range(start_epoch, epochs):
        train_sampler.set_epoch(ep)
        #lr_scheduler.step()
        t1 = timeit.default_timer()
        model.train()
        if rank == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"[epoch {ep+1}] lr = {lr:.3e}" + (f"  [cooldown: proxy weights x {options['cooldown_proxy']:g}, constant tail rate]" if ep >= cooldown_start else ""))
        train_losses_relative = RunningAverage()
        train_losses_absolute = RunningAverage()
        train_losses_objective = RunningAverage()
        train_terms = {kt: RunningAverage() for kt in ('global', 'trace', 'dt', 'stft', 'env', 'bsp', 'corr', 'causal', 'h1', 'band', 'agc')}
        n_skipped, max_gnorm, gnorms = 0, 0.0, []
        if rank == 0:
            pbar = tqdm(train_loader, desc=f"Epoch {ep+1}/{epochs}", ncols=120)
        else:
            pbar = train_loader
        
        # training (accum micro-batches per optimizer step; the last group of the epoch may be smaller)
        n_batches = len(train_loader)
        optimizer.zero_grad()
        for it, _ in enumerate(pbar):
            (outE, outN, outZ), (uE_ds, uN_ds, uZ_ds), nb, _U = run_batch(_)

            loss_rel = loss_criterion((outE, outN, outZ),
                                    (uE_ds, uN_ds, uZ_ds),
                                    loss_weights, relative=True)
            loss_abs = loss_criterion((outE, outN, outZ),
                                    (uE_ds, uN_ds, uZ_ds),
                                    loss_weights, relative=False)
            loss_train = loss_rel
            if use_obj:
                ramp = min(1., ep / options['aux_ramp_epochs']) if options['aux_ramp_epochs'] > 0 else 1.
                # Daedalus-style cooldown (arXiv:2611.05735): the last cooldown_frac of the epochs drops the
                # spectral / phase-free proxies and optimises the physical time-domain terms alone.
                prox = options['cooldown_proxy'] if ep >= cooldown_start else 1.
                loss_train, terms = objective((outE, outN, outZ), (uE_ds, uN_ds, uZ_ds), ramp * options['w_trace'],
                                              ramp * options['w_dt'], prox * ramp * options['w_stft'], options['trace_floor'],
                                              scales=run_batch.scales, w_env=prox * ramp * options['w_env'],
                                              env_win=options['env_win'], w_global=options['w_global'],
                                              w_bsp=prox * ramp * options['w_bsp'], dt_hat=run_batch.dt_hat,
                                              w_corr=ramp * options['w_corr'], corr_lag=options['corr_lag'],
                                              corr_centre=options['corr_centre'], w_causal=ramp * options['w_causal'],
                                              causal_eps=options['causal_eps'], causal_chunks=options['causal_chunks'],
                                              w_h1=ramp * options['w_h1'], w_band=prox * ramp * options['w_band'],
                                              band_df=options['band_df'], w_agc=ramp * options['w_agc'],
                                              agc_win=options['agc_win'], agc_floor=options['agc_floor'])
                loss_rel = terms['global']
                train_losses_objective.update(loss_train.item(), nb)
                for kt, vt in terms.items():
                    train_terms[kt].update(vt.item() if torch.is_tensor(vt) else float(vt), nb)
            
            train_losses_relative.update(loss_rel.item(), nb)
            train_losses_absolute.update(loss_abs.item(), nb)
            
            # compute gradients and update parameters
            g_size = accum if it // accum < n_batches // accum else n_batches % accum
            sync = (it + 1) % accum == 0 or it + 1 == n_batches
            with (contextlib.nullcontext() if sync else model.no_sync()):
                (loss_train / g_size).backward()
            if not sync:
                continue
            # gradients are all-reduced by DDP, so every rank sees the same norm and skips the same steps

            gnorm = torch.nn.utils.clip_grad_norm_(trainable_params,
                                                   options['grad_clip'] if options['grad_clip'] > 0 else float('inf'))
            if torch.isfinite(gnorm):
                optimizer.step()
                if ema_model is not None:
                    with torch.no_grad():
                        torch._foreach_mul_(ema_params, options['ema_decay'])
                        torch._foreach_add_(ema_params, [q.detach() for q in live_params], alpha=1 - options['ema_decay'])
            else:
                n_skipped += 1
            optimizer.zero_grad()
            max_gnorm = max(max_gnorm, float(gnorm) if torch.isfinite(gnorm) else float('inf'))
            if torch.isfinite(gnorm):
                gnorms.append(float(gnorm))
        
        if rank == 0:
            print(f'[epoch {ep+1}] max grad norm before clipping = {max_gnorm:.3e}, skipped steps = {n_skipped}', flush=True)
        g = np.array(gnorms) if gnorms else np.array([np.nan])
        for key, val in (('grad_norm_mean', float(g.mean())), ('grad_norm_p99', float(np.quantile(g, 0.99))),
                         ('grad_norm_max_finite', float(g.max())), ('skipped_steps', n_skipped),
                         ('lr', optimizer.param_groups[0]['lr'])):
            train_history.setdefault(key, []).append(val)
        train_history['loss_relative'].append(train_losses_relative.avg)
        train_history['loss_absolute'].append(train_losses_absolute.avg)
        if use_obj:
            train_history.setdefault('loss_objective', []).append(train_losses_objective.avg)
            for kt, vt in train_terms.items():
                train_history.setdefault(f'term_{kt}', []).append(vt.avg)

        if options['optimizer'] == 'soap':   # DDP syncs gradients only: keep the ranks bit-identical despite eigh/QR
            with torch.no_grad():
                for p_ in model.parameters():
                    dist.broadcast(p_.data, src=0)

        # validation
        should_stop = torch.zeros(1, device=device)
        val_metric = torch.zeros(1, device=device)
        if rank == 0:
            model.eval()
            val_net = ema_model if ema_model is not None else model.module
            with torch.no_grad():
                val_losses_relative = RunningAverage()
                val_losses_absolute = RunningAverage()
                val_losses_physical = RunningAverage()
                val_losses_objective = RunningAverage()
                val_bands = BandStats(dt=data_dt * options['downsample_k'] * options['val_decim'])

                for _ in val_loader:
                    # validation on rank 0 only: bypass the DDP wrapper so no collective is issued
                    (outE, outN, outZ), (uE_ds, uN_ds, uZ_ds), nb, U = run_batch(_, net=val_net)
                    if use_obj:
                        lo, _t = objective((outE, outN, outZ), (uE_ds, uN_ds, uZ_ds), options['w_trace'],
                                           options['w_dt'], options['w_stft'], options['trace_floor'],
                                           scales=run_batch.scales, w_env=options['w_env'],
                                           env_win=options['env_win'], w_global=options['w_global'],
                                           w_bsp=options['w_bsp'], dt_hat=run_batch.dt_hat,
                                           w_corr=options['w_corr'], corr_lag=options['corr_lag'],
                                           corr_centre=options['corr_centre'], w_causal=options['w_causal'],
                                           causal_eps=options['causal_eps'], causal_chunks=options['causal_chunks'],
                                           w_h1=options['w_h1'], w_band=options['w_band'], band_df=options['band_df'],
                                           w_agc=options['w_agc'], agc_win=options['agc_win'], agc_floor=options['agc_floor'])
                        val_losses_objective.update(lo.item(), nb)
                        val_bands.update((outE, outN, outZ), (uE_ds, uN_ds, uZ_ds))
                    if is_nd:  # relative error back in physical units (sanity check of the scaling)
                        loss_phys = loss_criterion(tuple(to_physical(o, U) for o in (outE, outN, outZ)),
                                                   tuple(to_physical(o, U) for o in (uE_ds, uN_ds, uZ_ds)),
                                                   loss_weights, relative=True)
                        val_losses_physical.update(loss_phys.item(), nb)

                    # existing
                    loss_rel_val = loss_criterion((outE, outN, outZ),
                                            (uE_ds, uN_ds, uZ_ds),
                                            loss_weights, relative=True)
                    if is_nd:   # same normalisation as the training loss (full-window amplitude when cropped)
                        loss_rel_val = _t['global']
                    loss_abs_val = loss_criterion((outE, outN, outZ),
                                            (uE_ds, uN_ds, uZ_ds),
                                            loss_weights, relative=False)
                    
                    val_losses_relative.update(loss_rel_val.item(), nb)
                    val_losses_absolute.update(loss_abs_val.item(), nb)

                val_history['loss_relative'].append(val_losses_relative.avg)
                val_history['loss_absolute'].append(val_losses_absolute.avg)
                val_history.setdefault('loss_relative_physical', []).append(val_losses_physical.avg)
                if use_obj:
                    val_history.setdefault('loss_objective', []).append(val_losses_objective.avg)
                    br = val_bands.result()
                    val_history['bands_hz'] = br['bands_hz']
                    val_history.setdefault('band_nrmse', []).append(br['nrmse'])
                    val_history.setdefault('band_energy_ratio', []).append(br['energy_ratio'])
                # model selection on the training objective (= relative L1 when no extra term is used)
                sel = val_losses_objective.avg if use_obj else val_losses_relative.avg
                val_metric.fill_(sel)
            

            t2 = timeit.default_timer()
            print(f'Epoch {ep+1}/{epochs}: {t2-t1:.2f}s - Training loss = {train_losses_relative.avg:.5f} - Validation loss = {val_losses_relative.avg:.5f}'\
                  f' - Training accuracy = {train_losses_absolute.avg:.5f} - Validation accuracy = {val_losses_absolute.avg:.5f}'
                  + (f' - Validation loss (physical units) = {val_losses_physical.avg:.5f}' if is_nd else ''), flush=True)

            # save the model (EMA weights when enabled)
            if sel < best_loss:
                best_loss = sel
                save_atomic(val_net.state_dict(), f'{dir_logs}models/bestmodel-{name_config}-epochs{epochs}.pt')
 
            # save resumable checkpoint every epoch (atomic: a failed write keeps the previous checkpoint)
            save_atomic({
                'epoch': ep,
                'model': model.module.state_dict(),
                'ema': ema_model.state_dict() if ema_model is not None else None,
                'optimizer': optimizer.state_dict(),
                'scheduler': lr_scheduler.state_dict(),
                'best_loss': best_loss,
                'train_history': train_history,
                'val_history': val_history,
            }, f'{dir_logs}models/latest-{name_config}.pt')
   
            # per-epoch metrics for the dashboard (export_dashboard.py)
            with open(f'{dir_logs}loss/metrics-{name_config}.json', 'w') as fm:
                json.dump({'name': name_config, 'grad_clip': options['grad_clip'],
                           'epochs': list(range(1, len(train_history['loss_relative']) + 1)),
                           'train': train_history, 'val': val_history}, fm)

            if early_stopper.early_stop(sel):
                should_stop.fill_(1)

            # stop before the wall-time limit; the latest checkpoint is kept for resubmission
            epoch_times.append(t2 - t1)
            elapsed_h = (timeit.default_timer() - t_start) / 3600
            if options['walltime_hours'] > 0 and ep + 1 < epochs and elapsed_h + 1.5 * max(epoch_times) / 3600 > options['walltime_hours']:
                print(f'Stopping at epoch {ep+1} before the wall-time limit ({elapsed_h:.2f} h elapsed)', flush=True)
                should_stop.fill_(2)

            # save intermediate losses
            if ep%2==0:
                with h5py.File(f'{dir_logs}loss/loss-{name_config}-epoch{ep}on{epochs}.h5', 'w') as f:
                    f.create_dataset('epochs', data=np.arange(start_epoch, ep+1))
                    f.create_dataset('train_loss_relative', data=train_history['loss_relative'])
                    f.create_dataset('train_loss_absolute', data=train_history['loss_absolute'])
                    f.create_dataset('val_loss_relative', data=val_history['loss_relative'])
                    f.create_dataset('val_loss_absolute', data=val_history['loss_absolute'])

                # remove the previous losses saved
                if ep>start_epoch+1:
                    os.remove(f'{dir_logs}loss/loss-{name_config}-epoch{ep-2}on{epochs}.h5')

                last_epoch_saved = ep # to remove the last intermediate save at the end


        # every rank steps the scheduler with the same metric, so the learning rates stay identical
        # (the scheduler used to step on rank 0 only: after a plateau decay the replicas diverged)
        dist.broadcast(val_metric, src=0)
        if options['scheduler'] == 'cosine':
            lr_scheduler.step()
        else:
            lr_scheduler.step(val_metric.item())
        dist.broadcast(should_stop, src=0)
        if should_stop.item() == 2:
            time_stop = True
            break
        if should_stop.item() == 1:
            break
                

    if rank == 0 and time_stop:
        print('Wall-time stop: keeping latest checkpoint for the next job', flush=True)
    if rank == 0 and not time_stop:
        # save the final loss
        with h5py.File(f'{dir_logs}loss/loss-{name_config}-epochs{ep+1}.h5', 'w') as f:
            f.create_dataset('epochs', data=np.arange(start_epoch, ep+1))
            f.create_dataset('train_loss_relative', data=train_history['loss_relative'])
            f.create_dataset('train_loss_absolute', data=train_history['loss_absolute'])
            f.create_dataset('val_loss_relative', data=val_history['loss_relative'])
            f.create_dataset('val_loss_absolute', data=val_history['loss_absolute'])
            
        if os.path.exists(f'{dir_logs}loss/loss-{name_config}-epoch{last_epoch_saved}on{epochs}.h5'):
            os.remove(f'{dir_logs}loss/loss-{name_config}-epoch{last_epoch_saved}on{epochs}.h5')
            
        # rename the model in case the training stopped before the final epoch
        if ep!= epochs-1:
            os.rename(f'{dir_logs}models/bestmodel-{name_config}-epochs{epochs}.pt', f'{dir_logs}models/bestmodel-{name_config}-epochs{ep+1}.pt')
            os.rename(f'{dir_logs}models/architecture-{name_config}-epochs{epochs}.json', f'{dir_logs}models/architecture-{name_config}-epochs{ep+1}.json')
 
        # Remove latest checkpoint so auto-resubmit knows training is done
        latest_ckpt = f'{dir_logs}models/latest-{name_config}.pt'
        if os.path.exists(latest_ckpt):
            os.remove(latest_ckpt)
            print("Training complete — removed latest checkpoint")
