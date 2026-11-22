"""Load a trained MIFNO_ND_3D from (checkpoint, architecture json)."""
import json
import torch
from mifno_nd_model import MIFNO_ND_3D


def load_nd(ckpt, arch, device='cpu'):
    A = json.load(open(arch))
    ar, sc = A['architecture'], A['scaling']
    iv = lambda k: [int(v) for v in ar[k]]
    model = MIFNO_ND_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                        int(ar['dv']), output_dim=1, source_dim=int(ar['source dim']),
                        branching_index=int(ar['branching index']), n_layers=int(ar['nlayers']),
                        n_time_freqs=int(ar['n time freqs']), n_coord_freqs=int(ar['n coord freqs']),
                        use_film=bool(ar['film']))
    state = torch.load(ckpt, map_location='cpu')
    if isinstance(state, dict) and 'model' in state:          # resumable checkpoint: prefer EMA weights
        state = state.get('ema') or state['model']
    model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()})
    return model.to(device).eval(), sc['c_ref']


def run(model, batch, device):
    ''' batch from GeologyTracesSourceDatasetND (collated) -> ((pE, pN, pZ), (uE, uN, uZ), U) '''
    b = [x.to(device, non_blocking=True) for x in batch]
    with torch.no_grad():
        out = model(b[0], b[4], b[6], b[7], b[8])
    return out, (b[1], b[2], b[3]), b[5]
