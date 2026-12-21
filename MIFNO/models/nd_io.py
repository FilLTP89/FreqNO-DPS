"""Load a trained MIFNO_ND_3D from (checkpoint, architecture json)."""
import json
import torch
from mifno_nd_model import MIFNO_ND_3D
from v3_ops import OutputLayer

_OL = OutputLayer()


def load_nd(ckpt, arch, device='cpu', strict=True, arch_overrides=None):
    ''' strict / arch_overrides: for the opt-in v3 flags, build a model with a flag the checkpoint predates and
    load the shared weights (the new module stays at its zero-init). Defaults leave every caller unchanged. '''
    A = json.load(open(arch))
    ar, sc = A['architecture'], A['scaling']
    if arch_overrides:
        ar = dict(ar, **arch_overrides)
    iv = lambda k: [int(v) for v in ar[k]]
    model = MIFNO_ND_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                        int(ar['dv']), output_dim=1, source_dim=int(ar['source dim']),
                        branching_index=int(ar['branching index']), n_layers=int(ar['nlayers']),
                        n_time_freqs=int(ar['n time freqs']), n_coord_freqs=int(ar['n coord freqs']),
                        use_film=bool(ar['film']), cond_duration=bool(ar.get('cond duration') or False),
                        time_features=ar.get('time features') is not False,
                        time_norm=ar.get('time norm') or 'ref', amp_head=bool(ar.get('amp head') or False),
                        hfs_patch=int(ar.get('hfs patch') or 0),
                        time_modes_physical=bool(ar.get('time modes physical') or False),
                        t_hat_ref=float(sc.get('t_hat_ref') or 32.0),
                        geo_yx=bool(ar.get('geo yx') or False), arrival_feats=bool(ar.get('arrival features') or False),
                        fft_fix=bool(ar.get('fft fix') or False),
                        moveout_spread=bool(ar.get('moveout spread') or False),
                        source_phys=bool(ar.get('source phys') or False),
                        grid_fix=bool(ar.get('grid fix') or False),
                        spectral_head=bool(ar.get('spectral head') or False), f_cut=float(ar.get('f cut') or 1.2),
                        green_heads=int(ar.get('green heads') or 0),
                        geo_levels=bool(ar.get('geo levels') or False),
                        geo_caps=bool(ar.get('geo caps') or False),
                        geo_k_cap=int(ar.get('geo k cap') or 16),
                        geo_skip_z=int(ar.get('geo skip z') or 8),
                        geo_alias_free=bool(ar.get('geo alias free') or False),
                        geo_alias_grid=int(ar.get('geo alias grid') or 64),
                        geo_strict_g1=bool(ar.get('geo strict g1') or False),
                        time_film=bool(ar.get('time film') or False),
                        latent_pst=bool(ar.get('latent pst') or False),
                        xy_coupled_2d=bool(ar.get('xy coupled 2d') or False),
                        xy_modes=int(ar.get('xy modes') or 12),
                        xy_bottleneck=int(ar.get('xy bottleneck') or 16),
                        polar_feats=bool(ar.get('polar feats') or False))
    state = torch.load(ckpt, map_location='cpu')
    if isinstance(state, dict) and 'model' in state:          # resumable checkpoint: prefer EMA weights
        state = state.get('ema') or state['model']
    model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=strict)
    model.stf_layer = ar.get('stf layer') or ''      # v3: the network predicts the Green's function
    model.fmax_hz = float(ar.get('fmax') or 5.0)
    model.fixed_scales = bool(ar.get('fixed scales') or False)     # vanilla twin: scaling.model_inputs(fixed=True)
    model.source_basis = bool(ar.get('source basis') or False)
    return model.to(device).eval(), sc['c_ref']


def apply_stf(model, out, dt_hat, stf=None):
    ''' v3 models (architecture 'stf layer'): convolve the predicted Green's function with a source time function
    (default: the training one) and the data's 5 Hz zero-phase Butterworth. Other models: unchanged. '''
    if not getattr(model, 'stf_layer', ''):
        return out
    dt_s = float(dt_hat.reshape(-1)[0]) / model.fmax_hz
    return tuple(_OL(o[..., 0], stf or model.stf_layer, dt_s)[..., None] for o in out)


def load_vanilla(ckpt, arch, device='cpu', strict=True):
    ''' original MIFNO_3D (HEMEWS-normalised inputs; output = u * norm_constant_distance_Vs) '''
    from mifno_model import MIFNO_3D
    A = json.load(open(arch))
    ar = A['architecture']
    iv = lambda k: [int(v) for v in ar[k]]
    model = MIFNO_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                     int(ar['dv']), input_dim=int(ar['input dim']), output_dim=1, source_dim=int(ar['source dim']),
                     n_layers=int(ar['nlayers']), branching_index=int(ar['branching index']), padding=int(ar['padding']))
    state = torch.load(ckpt, map_location='cpu')
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=strict)
    return model.to(device).eval(), A['data']


def run(model, batch, device):
    ''' batch from GeologyTracesSourceDatasetND (collated) -> ((pE, pN, pZ), (uE, uN, uZ), U) '''
    b = [x.to(device, non_blocking=True) for x in batch]
    with torch.no_grad():
        out = apply_stf(model, model(b[0], b[4], b[6], b[7], b[8]), b[8])
    return out, (b[1], b[2], b[3]), b[5]
