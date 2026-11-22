"""Per-frequency-band error of MIFNO_ND checkpoints (where do the wiggles go?).

usage: python eval_bands.py <dir_data> --model "label=ckpt,arch.json" [--model ...] --n 1000 --out bands.json [--fig bands.png]
"""
import argparse, json
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataloaders import GeologyTracesSourceDatasetND
from losses_nd import BandStats, rel_global, rel_dt
from nd_io import load_nd, run

p = argparse.ArgumentParser()
p.add_argument('dir_data')
p.add_argument('--model', action='append', required=True)
p.add_argument('--n', type=int, default=1000)
p.add_argument('--out', default='bands.json')
p.add_argument('--fig', default='')
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

results = {}
for spec in args.model:
    label, paths = spec.split('=', 1)
    ckpt, arch = paths.split(',')
    model, c_ref = load_nd(ckpt, arch, dev)
    ds = GeologyTracesSourceDatasetND([args.dir_data], N=args.n, c_ref=c_ref)
    bs, l1, l1dt, n = BandStats(), 0., 0., 0
    for batch in DataLoader(ds, batch_size=16, num_workers=8):
        out, u, _ = run(model, batch, dev)
        m = len(batch[0])
        l1 += sum(rel_global(o, t).item() for o, t in zip(out, u)) * m
        l1dt += sum(rel_dt(o, t).item() for o, t in zip(out, u)) * m
        n += m
        bs.update(out, u)
    r = bs.result(); r['rel_L1'] = l1 / n; r['rel_L1_dt'] = l1dt / n; r['n'] = n
    results[label] = r
    print(label, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) and k != 'bands_hz' else v) for k, v in r.items()}), flush=True)
json.dump(results, open(args.out, 'w'), indent=1)

if args.fig:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    labs = list(results); bands = results[labs[0]]['bands_hz']; x = np.arange(len(bands))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    w = 0.8 / len(labs)
    for i, l in enumerate(labs):
        ax[0].bar(x + i * w, results[l]['nrmse'], w, label=f"{l} (L1 {results[l]['rel_L1']:.2f})")
        ax[1].bar(x + i * w, results[l]['energy_ratio'], w, label=l)
    for a, t in zip(ax, ('Erreur relative par bande (NRMSE)', 'Énergie prédite / vraie par bande')):
        a.set_xticks(x + 0.4 - w / 2, bands); a.set_xlabel('Hz'); a.set_title(t, fontsize=10)
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
    ax[1].axhline(1, color='#888', lw=1, ls='--')
    ax[0].legend(frameon=False, fontsize=8)
    frac = results[labs[0]]['energy_fraction']
    for xi, fr in zip(x, frac):
        ax[0].text(xi + 0.4 - w / 2, 0.02, f'{100*fr:.1f}%', ha='center', fontsize=7, color='#555')
    fig.savefig(args.fig, dpi=110)
    print('saved', args.fig)
