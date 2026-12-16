"""Time histories for the surface-force sources, SEM3D against each trained variant.

  v3_force_waveforms.png   five test forces chosen to span the direction sphere (vertical -> horizontal),
                           E, N, Z at a median-distance receiver, one row per force
  v3_force_fwi.png         the FWI acquisition (vertical surface forces): Z at three distances, one row per
                           geology -- the configuration an inversion would actually use

Only models with a force basis can be shown: @green_heads 9 @source_basis, i.e. the two v3 finals. The B1-B10
ablations are moment-only (6 heads) and cannot take a force at all.

usage: python plot_v3_force_waveforms.py [--n 120] [--out_dir ../logs/figures]
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplconfig')
import argparse, glob, json
import numpy as np, h5py, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf

M = '../logs/models'
PF = ('MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-'
      'normedsource-nd-tf16-cf0-film')
VARIANTS = [('nd', 'v3final-nd', 'ND (nondimensional)'), ('vanilla', 'v3final-vanilla', 'vanilla twin (fixed scales)')]
STF = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
DT, N_OUT, L, COMP = 0.02, 500, 9600., ('E', 'N', 'Z')

p = argparse.ArgumentParser()
p.add_argument('--force_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_force/test'))
p.add_argument('--fwi_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_force/fwi'))
p.add_argument('--out_dir', default='../logs/figures')
p.add_argument('--n', type=int, default=120)
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

ACC = ['#2a78d6', '#eb6834']                       # categorical slots 0 and 1, fixed order
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def load_force(path):
    with h5py.File(path, 'r') as h:
        d = dict(path=path, meta=read_meta(h), a=h['a'][:].astype(np.float32), s=h['s'][:].astype(np.float64),
                 M=h['moment'][:].astype(np.float64), F=h['force'][:].astype(np.float64),
                 F0=float(h.attrs['force_amplitude']),
                 u=np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::2][..., :N_OUT])
    d['meta']['dt'] = DT
    return d


models = {}
for key, tag, label in VARIANTS:
    ck, ar = f'{M}/bestmodel-{PF}-{tag}-epochs100.pt', f'{M}/architecture-{PF}-{tag}-epochs100.json'
    m, c_ref = load_nd(ck, ar, dev)
    A = json.load(open(ar))
    models[key] = (m, c_ref, float(A['scaling'].get('c_ref_F') or 1.0), label)
    print(f'{key}: source_basis={m.source_basis} green heads={A["architecture"].get("green heads")}', flush=True)
assert all(v[0].source_basis for v in models.values()), 'a variant has no force basis'


def predict(key, b):
    m, c_ref, c_ref_F, _ = models[key]
    mi = model_inputs(b['a'], b['s'], b['meta'], moment=b['M'], force_amp=b['F0'], force=b['F'],
                      c_ref=c_ref, c_ref_F=c_ref_F, fixed=m.fixed_scales, source_basis=m.source_basis)
    t = lambda k: torch.as_tensor(mi[k][None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        o = m(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), t('dt_hat'), T_out=N_OUT)
        o = apply_stf(m, o, t('dt_hat'), STF)
    return torch.stack([q[..., 0] for q in o], 1)[0].cpu().numpy().astype(np.float64) * mi['U']


cgrid = (np.arange(32) + 0.5) * L / 32
yy, xx = np.meshgrid(cgrid, cgrid, indexing='ij')


def receivers(b):
    d = np.sqrt((xx - b['s'][0]) ** 2 + (yy - b['s'][1]) ** 2 + b['s'][2] ** 2)
    f = np.argsort(d.ravel())
    return d, [(n, int(k // 32), int(k % 32)) for n, k in
               (('nearest', f[0]), ('median', f[len(f) // 2]), ('farthest', f[-1]))]


def grid_figure(fname, samples, cols_of, title, rowlab):
    nr, nc = len(samples), 3
    fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 1.15 * nr), sharex=True,
                           gridspec_kw=dict(hspace=0.5, wspace=0.17))
    ax = np.atleast_2d(ax)
    for i, b in enumerate(samples):
        pr = {k: predict(k, b) for k in models}
        for j, (ctitle, ci, iy, ix) in enumerate(cols_of(b)):
            a = ax[i, j]
            truth = b['u'][ci, iy, ix]
            sc = max(np.abs(truth).max(), 1e-30)
            a.axhline(0, color=GRID, lw=0.5)
            for s_ in (1, -1):
                a.axhline(s_, color=GRID, lw=0.5, ls=(0, (3, 3)))
            a.plot(tt, truth / sc, color=INK, lw=1.0, zorder=3, label='SEM3D' if i == 0 and j == 0 else None)
            txt = []
            for q, (key, _, lab) in enumerate([(k, None, models[k][3]) for k in models]):
                y = pr[key][ci, iy, ix]
                a.plot(tt, y / sc, color=ACC[q], lw=1.3, alpha=0.88, zorder=4 + q,
                       label=lab if i == 0 and j == 0 else None)
                txt.append(f'{key} {np.abs(y - truth).sum() / max(np.abs(truth).sum(), 1e-30):.2f}')
            a.text(0.985, 0.06, 'rel L1  ' + '  '.join(txt), transform=a.transAxes, ha='right', va='bottom',
                   fontsize=6.5, color=MUTED)
            a.set_ylim(-2.4, 2.4); a.set_yticks([-1, 0, 1]); a.tick_params(length=2)
            if i == 0:
                a.set_title(ctitle, fontsize=8.5, pad=6)
            if j == 0:
                lab, sub = rowlab(b)
                a.set_ylabel(lab, fontsize=9, rotation=0, ha='right', va='center', labelpad=8, color=INK, y=0.6)
                a.text(-0.012, 0.18, sub, transform=a.transAxes, ha='right', va='top', fontsize=6.2,
                       color=MUTED, linespacing=1.4)
            if i == nr - 1:
                a.set_xlabel('time (s)', fontsize=8)
    ax[0, 0].legend(loc='upper left', bbox_to_anchor=(0, 2.0), ncol=3, fontsize=8)
    fig.suptitle(title, x=0.012, y=0.997, ha='left', fontsize=10.5)
    fig.text(0.012, 0.004, 'each trace divided by the true peak of that receiver and component; '
             'dashed lines at ±1 are the SEM3D peak', ha='left', fontsize=6.5, color=MUTED)
    out = f'{args.out_dir}/{fname}'
    fig.savefig(out, dpi=160, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('wrote', out, flush=True)


tt = np.arange(N_OUT) * DT
os.makedirs(args.out_dir, exist_ok=True)

# --- figure 1: forces spanning the direction sphere
files = sorted(glob.glob(f'{args.force_dir}/sample*.h5'))[:args.n]
S = [load_force(f) for f in files]
F = np.array([b['F'] / np.linalg.norm(b['F']) for b in S])
want = [('vertical', np.argmax(np.abs(F[:, 2]))), ('east', np.argmax(np.abs(F[:, 0]))),
        ('north', np.argmax(np.abs(F[:, 1]))),
        ('oblique', int(np.argmin(np.abs(np.abs(F[:, 2]) - 0.577)))),
        ('shallow-dip', int(np.argmin(np.abs(F[:, 2]))))]
seen, pick = set(), []
for nm, k in want:
    if k not in seen:
        seen.add(k); pick.append((nm, S[k]))
print('forces chosen:', [(nm, np.round(b['F'] / np.linalg.norm(b['F']), 2).tolist()) for nm, b in pick])


def cols_median(b):
    d, r = receivers(b)
    nm, iy, ix = r[1]
    return [(f'{c} — {d[iy, ix] / 1000:.1f} km', k, iy, ix) for k, c in enumerate(COMP)]


lut = {id(b): nm for nm, b in pick}
grid_figure('v3_force_waveforms.png', [b for _, b in pick], cols_median,
            'Surface-force sources: SEM3D vs the two v3 variants (three components at a median receiver)',
            lambda b: (lut[id(b)], 'f = [{:.2f}, {:.2f}, {:.2f}]\n{}'.format(
                *(b['F'] / np.linalg.norm(b['F'])), os.path.basename(b['path']))))

# --- figure 2: the FWI acquisition (vertical forces), one row per geology
fw = sorted(glob.glob(f'{args.fwi_dir}/acq_*.h5'))
geo = sorted({os.path.basename(f).split('_')[1] for f in fw})[:4]
Sf = [load_force([f for f in fw if f'_{g}_' in os.path.basename(f)][0]) for g in geo]


def cols_dist(b):
    d, r = receivers(b)
    return [(f'Z — {nm} receiver, {d[iy, ix] / 1000:.1f} km', 2, iy, ix) for nm, iy, ix in r]


lut2 = {id(b): g for b, g in zip(Sf, geo)}
grid_figure('v3_force_fwi.png', Sf, cols_dist,
            'FWI acquisition — vertical surface force, vertical component with distance',
            lambda b: ('geo ' + lut2[id(b)], 'f = [0, 0, -1]\n{}'.format(os.path.basename(b['path']))))
