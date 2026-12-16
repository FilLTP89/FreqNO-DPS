"""Two measurements that decide whether B12 (augment fix) and B13 (moveout/spreading output transform)
are worth a 20 h slot each. Both run on real SEM3D samples; neither trains anything.

A. What the augment.py one-cell geology shift actually costs in OUTPUT space.
   Mirror a test sample exactly (traces, source, moment) and predict twice: once with the geology that
   augment.py produces (a plain flip) and once with the registration-correct flip. Both are compared with the
   same exactly-mirrored SEM3D truth, so the difference is the cost of the 300 m misregistration alone.

B. Does moveout alignment + spreading normalisation flatten the field, as the factorized layers would need?
   On the SEM3D truth itself: 2-D spatial bandwidth over (y, x) and the near/far amplitude spread, before and
   after shifting every trace by -t_shift and multiplying by R_hyp / R_ref.
   t_shift = max(0.92 * t_P - 0.75 periods, 0); the 8 % + buffer keeps the ~4 % graph overestimate from clipping P.
"""
import glob, json, os, sys
import numpy as np, h5py, torch
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf
from v3_ops import travel_times
from augment import d4_transform

ARCH_DIR = '../logs/models'
P9 = ('MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-'
      'normedsource-nd-tf16-cf0-film-v3-B9-epochs60')
TDIR = os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/test')
STF = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
DT, N_OUT, L, FMAX = 0.02, 500, 9600., 5.0
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
files = sorted(glob.glob(f'{TDIR}/sample*.h5'))[:N]


def raw(path):
    with h5py.File(path, 'r') as h:
        return (h['a'][:].astype(np.float32), h['s'][:].astype(np.float64), h['moment'][:].astype(np.float64),
                *[h[c][:].astype(np.float64)[..., ::2][..., :N_OUT] for c in ('uE', 'uN', 'uZ')], read_meta(h))


def rl1(x, t):
    return float(sum(np.abs(x[c] - t[c]).sum() / max(np.abs(t[c]).sum(), 1e-30) for c in range(3)))


print('=' * 78)
print('A. cost of the augment.py one-cell geology mirror, measured in output space')
print('=' * 78)
m, c_ref = load_nd(f'{ARCH_DIR}/bestmodel-{P9}.pt', f'{ARCH_DIR}/architecture-{P9}.json', dev)


def predict(a, s, M, meta):
    mi = model_inputs(a, s, meta, moment=M, c_ref=c_ref, fixed=m.fixed_scales, source_basis=m.source_basis)
    t = lambda k: torch.as_tensor(mi[k][None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        o = m(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), t('dt_hat'), T_out=N_OUT)
        o = apply_stf(m, o, t('dt_hat'), STF)
    return torch.stack([q[..., 0] for q in o], 1)[0].cpu().numpy().astype(np.float64) * mi['U']


rows = []
for fp in files:
    a, s, M, uE, uN, uZ, meta = raw(fp)
    meta['dt'] = DT
    e0 = rl1(predict(a, s, M, meta), np.stack([uE, uN, uZ]))
    # augment.py's mirror E, exactly as it ships
    ap, sp, Mp, eP, nP, zP = d4_transform(a, s, M, uE, uN, uZ, flipE=True, L=(L, L))
    # the same mirror with the registration fix: node x_j -> x_{n-j}, exact on 31 of 32 planes
    af = np.empty_like(ap); af[1:] = ap[:-1]; af[0] = a[-1]
    tgt = np.stack([eP, nP, zP])
    ep_, ef_ = rl1(predict(ap, sp, Mp, meta), tgt), rl1(predict(af, sp, Mp, meta), tgt)
    rows.append((e0, ep_, ef_))
    print(f'  {os.path.basename(fp)}  unmirrored {e0:.4f} | mirrored: augment.py {ep_:.4f}  fixed {ef_:.4f}'
          f'  ({ef_ - ep_:+.4f})', flush=True)
r = np.array(rows)
print(f'\n  mean over {len(r)}: unmirrored {r[:,0].mean():.4f} | augment.py {r[:,1].mean():.4f} | '
      f'fixed {r[:,2].mean():.4f}')
print(f'  registration cost = {r[:,1].mean() - r[:,2].mean():+.4f} rel L1 '
      f'({(r[:,1].mean() - r[:,2].mean()) / r[:,2].mean() * 100:+.2f} %), '
      f'wins {int((r[:,2] < r[:,1]).sum())}/{len(r)}')
print('  NOTE: B9 was trained WITH the buggy mirror, so this understates what a correctly-trained model gains.')
del m

print()
print('=' * 78)
print('B. does moveout + spreading normalisation flatten the field? (SEM3D truth only)')
print('=' * 78)
c = (np.arange(32) + 0.5) * L / 32
yy, xx = np.meshgrid(c, c, indexing='ij')
f = np.fft.rfftfreq(N_OUT, DT)
lowk, bw0, bw1, sp0, sp1, caus = [], [], [], [], [], []
for fp in files:
    a, s, M, uE, uN, uZ, meta = raw(fp)
    vs = torch.as_tensor(a[None], dtype=torch.float32)
    src = torch.as_tensor(s[None], dtype=torch.float32) * torch.tensor([[1., 1., 1.]])
    tp, ts = travel_times(vs, src, L=(L, L, L), rec_order='yx')
    tP = tp[0].numpy()                                                   # (y, x) seconds
    R = np.sqrt((xx - s[0]) ** 2 + (yy - s[1]) ** 2 + s[2] ** 2)
    tsh = np.maximum(0.92 * tP - 0.75 / FMAX, 0.0)
    u = np.stack([uE, uN, uZ])
    U = np.fft.rfft(u, axis=-1)
    Ushift = U * np.exp(-2j * np.pi * f[None, None, None, :] * (-tsh)[None, :, :, None])
    v = np.fft.irfft(Ushift, n=N_OUT, axis=-1) * (R / R.mean())[None, :, :, None]

    def band(q):           # fraction of (k_y, k_x) energy in the lowest quarter of modes
        Q = np.fft.fft2(q, axes=(1, 2))
        p = np.abs(Q) ** 2
        k = np.fft.fftfreq(32) * 32
        msk = (np.abs(k)[:, None] <= 4) & (np.abs(k)[None, :] <= 4)
        return float(p[:, msk].sum() / max(p.sum(), 1e-30))

    def spread(q):         # near/far peak-amplitude dynamic range
        pk = np.abs(q).max(axis=(0, 3))
        return float(np.percentile(pk, 95) / max(np.percentile(pk, 5), 1e-30))
    bw0.append(band(u)); bw1.append(band(v)); sp0.append(spread(u)); sp1.append(spread(v))
print(f'  spatial energy in the lowest quarter of (k_y, k_x):  raw {np.mean(bw0):.4f}  ->  '
      f'aligned {np.mean(bw1):.4f}   ({(np.mean(bw1) / np.mean(bw0) - 1) * 100:+.1f} %)')
print(f'  peak-amplitude spread p95/p05 across receivers:      raw {np.mean(sp0):8.1f}  ->  '
      f'aligned {np.mean(sp1):8.1f}   ({np.mean(sp1) / np.mean(sp0):.3f}x)')
print(f'  per-sample low-k gain: min {np.min(np.array(bw1)/np.array(bw0)):.3f}  '
      f'max {np.max(np.array(bw1)/np.array(bw0)):.3f}')
