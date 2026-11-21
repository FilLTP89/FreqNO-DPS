"""Plot MIFNO_ND predictions against SEM3D on validation samples (physical units).

For each sample: E/N/Z velocity traces at 3 surface receivers (centre, quarter, corner),
and a uZ surface snapshot at the time of peak |uZ| (truth, prediction, difference).

usage: python plot_val_cases.py <checkpoint.pt> <architecture.json> <dir_val> --idx 0 7 42 --out cases.png
"""
import argparse, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataloaders import GeologyTracesSourceDatasetND
from mifno_nd_model import MIFNO_ND_3D

p = argparse.ArgumentParser()
p.add_argument('ckpt'); p.add_argument('arch'); p.add_argument('dir_val')
p.add_argument('--idx', type=int, nargs='+', default=[0, 7, 42])
p.add_argument('--out', default='val_cases.png')
args = p.parse_args()

A = json.load(open(args.arch))
ar, sc = A['architecture'], A['scaling']
iv = lambda k: [int(v) for v in ar[k]]
model = MIFNO_ND_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                    int(ar['dv']), output_dim=1, source_dim=int(ar['source dim']), branching_index=int(ar['branching index']),
                    n_layers=int(ar['nlayers']), n_time_freqs=int(ar['n time freqs']), n_coord_freqs=int(ar['n coord freqs']),
                    use_film=bool(ar['film']))
state = torch.load(args.ckpt, map_location='cpu')
state = state.get('model', state)
model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()})
model.eval()

ds = GeologyTracesSourceDatasetND([args.dir_val], c_ref=sc['c_ref'])
dt = 0.02
t = np.arange(320) * dt
rec = [(16, 16, 'centre'), (8, 8, 'quart'), (2, 2, 'coin')]
comps = ['E', 'N', 'Z']

n = len(args.idx)
fig = plt.figure(figsize=(16, 4.2 * n), constrained_layout=True)
sub = fig.subfigures(n, 1)
sub = np.atleast_1d(sub)
for row, i in enumerate(args.idx):
    b = ds[i]
    x = [torch.as_tensor(v)[None] if np.ndim(v) else torch.tensor([v]) for v in b]
    with torch.no_grad():
        out = model(x[0], x[4], x[6], x[7], x[8])
    U = float(b[5])
    true = [b[k][..., 0] * U for k in (1, 2, 3)]
    pred = [o[0, ..., 0].numpy() * U for o in out]
    rel = sum(np.abs(p_ - t_).mean() / np.abs(t_).mean() for p_, t_ in zip(pred, true))
    name = ds.all_files[i].split('/')[-1]
    sub[row].suptitle(f'{name}  ·  perte relative L1 (somme E+N+Z) = {rel:.2f}  ·  U = {U:.2e} m/s', fontsize=11, x=0.01, ha='left')
    ax = sub[row].subplots(1, 6, gridspec_kw=dict(width_ratios=[1, 1, 1, 0.8, 0.8, 0.8]))
    for c in range(3):
        for r, (ix, iy, lab) in enumerate(rec):
            s = np.abs(true[c][[q[0] for q in rec], [q[1] for q in rec]]).max()
            off = -2.2 * r * s
            ax[c].plot(t, true[c][ix, iy] + off, color='#222', lw=1.2, label='SEM3D' if r == 0 else None)
            ax[c].plot(t, pred[c][ix, iy] + off, color='#2a78d6', lw=1.2, label='MIFNO_ND' if r == 0 else None)
            ax[c].text(t[-1], off, lab, ha='right', va='bottom', fontsize=8, color='#555')
        ax[c].set_title(f'u{comps[c]}, 3 récepteurs', fontsize=10)
        ax[c].set_xlabel('t (s)'); ax[c].set_yticks([])
        for sp in ('top', 'right', 'left'): ax[c].spines[sp].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False, loc='upper right')
    k = int(np.abs(true[2]).max(axis=(0, 1)).argmax())
    v = np.abs(true[2][..., k]).max()
    for j, (img, ttl) in enumerate([(true[2][..., k], 'SEM3D'), (pred[2][..., k], 'MIFNO_ND'), (pred[2][..., k] - true[2][..., k], 'écart')]):
        im = ax[3 + j].imshow(img.T, origin='lower', cmap='RdBu_r', vmin=-v, vmax=v)
        ax[3 + j].set_title(f'uZ en surface, t = {t[k]:.2f} s\n{ttl}', fontsize=9)
        ax[3 + j].set_xticks([]); ax[3 + j].set_yticks([])
    fig.colorbar(im, ax=ax[3:], shrink=0.8, label='m/s')
fig.savefig(args.out, dpi=110)
print('saved', args.out)
