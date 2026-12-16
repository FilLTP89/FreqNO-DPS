"""Time histories of every v3 ablation against SEM3D, one row per case.

  v3_waveforms_components.png   one event, one receiver: E, N, Z down the columns, B1..B10 down the rows
  v3_waveforms_distance.png     the same event, vertical component at the nearest / median / farthest receiver

Built on eval_v3's prediction path (scaling.model_inputs + nd_io.load_nd + nd_io.apply_stf), not on
plot_compare.py, which predates v3 and would plot the raw Green's function instead of the waveform.

Form: emphasis + small multiples. The SEM3D reference is context in the text ink, the prediction is the one
accent hue, and identity comes from the row label -- ten categorical hues would be unreadable and is exactly
what the dataviz skill forbids. Each trace is divided by the true peak of that receiver and component, so the
dashed unit lines read as amplitude bias directly.

usage: python plot_v3_waveforms.py --out_dir ../logs/figures [--n 24] [--event IDX]
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplconfig')
import argparse, glob, json, re
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf

M = '../logs/models'
P = ('MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-'
     'normedsource-nd-tf16-cf0-film-v3')
CASES = [('B1', 'geo_yx'), ('B2', '+ spectral head + STF'), ('B3', '+ band loss'), ('B4', '+ AGC loss'),
         ('B5', '+ arrival features'), ('B6', '+ band + AGC + arrivals'), ('B7', '+ green heads'),
         ('B8', 'green heads, 60 modes'), ('B9', 'green heads, 128 latent'), ('B10', 'B9 + fft_fix')]
STF = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
DT, N_OUT, L, COMP = 0.02, 500, 9600., ('E', 'N', 'Z')

p = argparse.ArgumentParser()
p.add_argument('--point_dir', default=os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/test'))
p.add_argument('--out_dir', default='../logs/figures')
p.add_argument('--n', type=int, default=24, help='samples loaded; the event shown is the median true PGV')
p.add_argument('--event', type=int, default=None)
p.add_argument('--bs', type=int, default=8)
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# reference palette, light mode (the slots already validated in plot_compare.py; node is unavailable here)
ACCENT, INK, INK2, MUTED, GRID, SURF = '#2a78d6', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def final_val(case):
    f = glob.glob(f'{M}/../loss/metrics-*-v3-{case}.json')
    if not f:
        return None, None
    v = json.load(open(f[0]))['val']['loss_relative']
    return v[-1], len(v)


def load_sample(path):
    with h5py.File(path, 'r') as h:
        d = dict(path=path, meta=read_meta(h), a=h['a'][:].astype(np.float32), s=h['s'][:].astype(np.float64),
                 M=h['moment'][:].astype(np.float64),
                 u=np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::2][..., :N_OUT])
    d['meta']['dt'] = DT
    return d


files = sorted(glob.glob(f'{args.point_dir}/sample*.h5'))[:args.n]
S = [load_sample(f) for f in files]
pk = np.array([np.abs(b['u']).max() for b in S])
ev = args.event if args.event is not None else int(np.argsort(pk)[len(pk) // 2])
b = S[ev]
print(f'{len(S)} samples from {args.point_dir}; event {ev} = {os.path.basename(b["path"])} (median true PGV)')

# receivers at (i + 1/2) L / 32; traces are [y, x, t]
c = (np.arange(32) + 0.5) * L / 32
yy, xx = np.meshgrid(c, c, indexing='ij')
sx, sy, sz = b['s']
dist = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2 + sz ** 2)
flat = np.argsort(dist.ravel())
picks = [('nearest', flat[0]), ('median', flat[len(flat) // 2]), ('farthest', flat[-1])]
picks = [(nm, int(k // 32), int(k % 32)) for nm, k in picks]
print(f'source ({sx:.0f}, {sy:.0f}, {sz:.0f}) m; receivers ' +
      ', '.join(f'{nm} r={dist[iy, ix] / 1000:.2f} km' for nm, iy, ix in picks))

preds = {}
for case, _ in CASES:
    ck, ar = f'{M}/bestmodel-{P}-{case}-epochs60.pt', f'{M}/architecture-{P}-{case}-epochs60.json'
    m, c_ref = load_nd(ck, ar, dev)
    A = json.load(open(ar))
    mi = model_inputs(b['a'], b['s'], b['meta'], moment=b['M'], c_ref=c_ref,
                      fixed=m.fixed_scales, source_basis=m.source_basis)
    t = lambda k: torch.as_tensor(mi[k][None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        o = m(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), t('dt_hat'), T_out=N_OUT)
        o = apply_stf(m, o, t('dt_hat'), STF)
    preds[case] = torch.stack([q[..., 0] for q in o], 1)[0].cpu().numpy().astype(np.float64) * mi['U']
    del m
    v, ne = final_val(case)
    print(f'  {case}: val {v:.4f} at epoch {ne}', flush=True)

tt = np.arange(N_OUT) * DT
os.makedirs(args.out_dir, exist_ok=True)


def grid_figure(fname, cols, title):
    """cols: list of (column title, component index, iy, ix)"""
    nr, nc = len(CASES), len(cols)
    fig, ax = plt.subplots(nr, nc, figsize=(3.4 * nc, 1.02 * nr), sharex=True,
                           gridspec_kw=dict(hspace=0.45, wspace=0.16))
    for i, (case, note) in enumerate(CASES):
        v, ne = final_val(case)
        for j, (ctitle, ci, iy, ix) in enumerate(cols):
            a = ax[i, j]
            truth = b['u'][ci, iy, ix]
            pred = preds[case][ci, iy, ix]
            sc = max(np.abs(truth).max(), 1e-30)
            a.axhline(0, color=GRID, lw=0.5, zorder=1)
            for s_ in (1, -1):
                a.axhline(s_, color=GRID, lw=0.5, ls=(0, (3, 3)), zorder=1)
            a.plot(tt, truth / sc, color=INK, lw=1.0, zorder=3,
                   label='SEM3D' if (i == 0 and j == 0) else None)
            a.plot(tt, pred / sc, color=ACCENT, lw=1.4, alpha=0.9, zorder=4,
                   label='MIFNO' if (i == 0 and j == 0) else None)
            r = np.abs(pred - truth).sum() / max(np.abs(truth).sum(), 1e-30)
            a.text(0.985, 0.08, f'rel L1 {r:.2f}   peak {np.abs(pred).max() / sc:.2f}', transform=a.transAxes,
                   ha='right', va='bottom', fontsize=6.5, color=MUTED)
            a.set_ylim(-2.3, 2.3); a.set_yticks([-1, 0, 1]); a.tick_params(length=2)
            if i == 0:
                a.set_title(ctitle, fontsize=8.5, pad=6)
            if j == 0:
                a.set_ylabel(f'{case}', fontsize=9.5, rotation=0, ha='right', va='center', labelpad=8,
                             color=INK, y=0.62)
                a.text(-0.012, 0.16, f'{note}\nval {v:.3f} · ep {ne}', transform=a.transAxes, ha='right',
                       va='top', fontsize=6.2, color=MUTED, linespacing=1.4)
            if i == nr - 1:
                a.set_xlabel('time (s)', fontsize=8)
    ax[0, 0].legend(loc='upper left', bbox_to_anchor=(0, 1.9), ncol=2, fontsize=8)
    fig.suptitle(title, x=0.012, y=0.995, ha='left', fontsize=10.5)
    fig.text(0.012, 0.004, 'each trace divided by the true peak of that receiver and component; '
             'dashed lines at ±1 are the true peak', ha='left', fontsize=6.5, color=MUTED)
    out = f'{args.out_dir}/{fname}'
    fig.savefig(out, dpi=160, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('wrote', out, flush=True)


nm, iy, ix = picks[1]
grid_figure('v3_waveforms_components.png',
            [(f'{c_} — {nm} receiver, {dist[iy, ix] / 1000:.1f} km', k, iy, ix) for k, c_ in enumerate(COMP)],
            f'v3 ablations vs SEM3D — {os.path.basename(b["path"])}, three components at one receiver')
grid_figure('v3_waveforms_distance.png',
            [(f'Z — {nm_} receiver, {dist[iy_, ix_] / 1000:.1f} km', 2, iy_, ix_) for nm_, iy_, ix_ in picks],
            f'v3 ablations vs SEM3D — {os.path.basename(b["path"])}, vertical component with distance')
