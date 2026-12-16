"""How much of the trunk's latent time-axis energy sits above the 6 Hz output band, per layer.
Decides whether ending the trunk at D3=256 (Nyquist 12.8 Hz) instead of 500 (25 Hz) would clip anything the
network is actually using, and how much GELU harmonic content the 128-sample layers (Nyquist 6.4 Hz) already fold.
    python probe_hf_energy.py CKPT ARCH [N_SAMPLES] [TEST_DIR]
The latent third axis spans the 10 s window, so bin k of an rfft over D3 samples is k/10 Hz."""
import glob, json, sys
import numpy as np, h5py, torch
from scaling import read_meta, model_inputs
from nd_io import load_nd

CKPT, ARCH = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
TDIR = sys.argv[4] if len(sys.argv) > 4 else __import__('os').path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/test')
WIN, DT, N_OUT, F_OUT = 10.0, 0.02, 500, 6.0      # window, output dt, output length, spectral-head cutoff
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m, c_ref = load_nd(CKPT, ARCH, dev)
A = json.load(open(ARCH)); D3 = [int(v) for v in A['architecture']['list D3']]
print(f'model {CKPT.split("/")[-1]}\n list D3 {D3}', flush=True)

cap = {}
orig = m._layer
def tap(i, x):
    out = orig(i, x)
    cap[i] = out.detach().float()
    return out
m._layer = tap

files = sorted(glob.glob(f'{TDIR}/sample*.h5'))[:N]
mis = []
for f in files:
    with h5py.File(f, 'r') as h:
        meta = read_meta(h); meta['dt'] = DT
        mis.append(model_inputs(h['a'][:].astype(np.float32), h['s'][:].astype(np.float64), meta,
                                moment=h['moment'][:].astype(np.float64), c_ref=c_ref,
                                fixed=m.fixed_scales, source_basis=m.source_basis))
t = lambda k: torch.as_tensor(np.stack([mi[k] for mi in mis]), dtype=torch.float32, device=dev)
with torch.no_grad():
    out = m(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), t('dt_hat'), T_out=N_OUT)
print(f'{len(files)} samples, output {tuple(out[0].shape)}\n', flush=True)

def frac_above(a, f0):
    """fraction of time-axis energy at or above f0, over an axis of a.shape[-1] samples spanning WIN seconds"""
    n = a.shape[-1]
    F = torch.fft.rfft(a.double(), dim=-1, norm='forward')
    p = F.abs() ** 2
    p[..., 1:] *= 2                      # one-sided power
    f = torch.fft.rfftfreq(n, WIN / n).to(p.device)
    tot = p.sum()
    return float(p[..., f >= f0].sum() / tot) if tot > 0 else float('nan')

print(f'{"layer":>5} {"D3":>4} {"Nyq Hz":>7} {">6 Hz":>9} {">12.8 Hz":>9}   mean|a|')
rows = []
for i in sorted(cap):
    a = cap[i]
    if D3[i] <= D3[0]:
        print(f'{i:5d} {D3[i]:4d} {"(depth axis, not time)":>28}'); continue
    nyq = D3[i] / (2 * WIN)
    g6 = frac_above(a, F_OUT)
    g13 = frac_above(a, 12.8) if nyq > 12.8 else float('nan')
    rows.append((i, D3[i], nyq, g6, g13))
    print(f'{i:5d} {D3[i]:4d} {nyq:7.1f} {g6:9.2e} {g13:9.2e}   {a.abs().mean():.3e}', flush=True)

u = torch.stack([o[..., 0] for o in out], 1)
print(f'\nprediction (before apply_stf): energy >6 Hz = {frac_above(u, F_OUT):.3e}, >12.8 Hz = {frac_above(u, 12.8):.3e}')
tail = [r for r in rows if r[1] > 256]
if tail:
    print(f'\nthe {len(tail)} layer(s) at D3>256 keep {np.mean([r[4] for r in tail]):.3e} of their energy above 12.8 Hz'
          f' -> that is what a 256 tail would fold or discard')
mid = [r for r in rows if r[1] == 128]
if mid:
    print(f'the {len(mid)} layer(s) at D3=128 already run with Nyquist 6.4 Hz and carry'
          f' {np.mean([r[3] for r in mid]):.3e} of their energy above 6 Hz')
