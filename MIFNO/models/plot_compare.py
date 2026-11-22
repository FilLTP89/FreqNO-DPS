"""Side-by-side comparison of trained models on the test set (figures for the report).

  compare_waveforms.png  one test event (median difficulty for the first ND model): vertical component at the
                         nearest, a median-distance and the farthest receiver; one column per model, truth in black,
                         every trace divided by the true peak of that receiver (rows share the same scale)
  compare_amplitude.png  per-receiver amplitude bias vs hypocentral distance (median PGV ratio, energy ratio,
                         zero-lag correlation) and energy ratio per frequency band, all models on the same axes

usage: python plot_compare.py <dir_test> --dir_train <dir_train> --model "vanilla:label=ckpt,arch" \
           --model "nd:label=ckpt,arch" ... [--n 500] [--event IDX] --out_dir <figures dir>
"""
import argparse, json
import numpy as np
import torch
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scaling import HEMEWS_DEFAULTS, compute_scales
from dataloaders import norm_constant_distance_Vs
from nd_io import load_nd, load_vanilla
from losses_nd import BandStats

p = argparse.ArgumentParser()
p.add_argument('dir_test')
p.add_argument('--dir_train', required=True)
p.add_argument('--model', action='append', required=True)
p.add_argument('--n', type=int, default=500)
p.add_argument('--first', type=int, default=29000)
p.add_argument('--event', type=int, default=None, help='index (0..n-1) of the event shown; default: median difficulty')
p.add_argument('--bs', type=int, default=16)
p.add_argument('--out_dir', required=True)
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L, DT = 9600., 0.02
XR = (np.arange(32) + 0.5) * L / 32

# reference palette (dataviz skill, light mode), categorical slots in fixed order
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

S = []
for i in range(args.first, args.first + args.n):
    with h5py.File(f'{args.dir_test}/sample{i}.h5', 'r') as f:
        S.append(dict(idx=i, a=f['a'][:].astype(np.float32), s=f['s'][:].astype(np.float64),
                      M=f['moment'][:].astype(np.float64),
                      u=np.stack([f[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float32)))
print(f'{len(S)} samples', flush=True)


class ND:
    def __init__(self, ckpt, arch):
        self.m, self.c_ref = load_nd(ckpt, arch, dev)

    @torch.no_grad()
    def __call__(self, batch):
        xs, ss, Us, cs, Ls, ds = [], [], [], [], [], []
        for b in batch:
            sc = compute_scales(b['a'], b['s'], b['M'], HEMEWS_DEFAULTS, c_ref=self.c_ref)
            xs.append(np.log(b['a'] / sc['V0'])[..., None])
            ss.append(np.concatenate([b['s'] / np.array([L, L, -L]), b['M'] / sc['M0']])[None])
            Us.append(sc['U']); cs.append(sc['cond']); Ls.append(sc['L_over_lam']); ds.append(sc['dt_hat'])
        t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
        out = self.m(t(xs), t(ss), t(cs), t(Ls), t(ds), T_out=320)
        return torch.stack([o[..., 0] for o in out], 1).cpu().numpy() * np.array(Us)[:, None, None, None, None]


class Vanilla:
    def __init__(self, ckpt, arch):
        self.m, self.data = load_vanilla(ckpt, arch, dev)
        self.am = np.load(args.dir_train + '/a_mean.npy')[:32, :32, :32]
        self.ast = np.load(args.dir_train + '/a_std.npy')[:32, :32, :32]

    @torch.no_grad()
    def __call__(self, batch):
        xs, ss, ns = [], [], []
        for b in batch:
            xs.append(((b['a'] - self.am) / (4 * self.ast + 1e-6))[..., None])
            ss.append(np.concatenate([b['s'] / np.array([L, L, -L]), b['M']])[None])
            ns.append(norm_constant_distance_Vs(b['s'], b['a']) if self.data['normalize traces'] else 1.)
        t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
        out = self.m(t(xs), t(ss))
        return torch.stack([o[..., 0] for o in out], 1).cpu().numpy() / np.array(ns)[:, None, None, None, None]


def dist(b):
    s = b['s']
    return np.sqrt((XR[None, :] - s[0]) ** 2 + (XR[:, None] - s[1]) ** 2 + s[2] ** 2)


labels, preds, stats = [], {}, {}
REDGES = np.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20]) * 1e3
for spec in args.model:
    kind, rest = spec.split(':', 1)
    label, paths = rest.split('=', 1)
    model = Vanilla(*paths.split(',')) if kind == 'vanilla' else ND(*paths.split(','))
    labels.append(label)
    P, r_, lr_, le_, cc_, l1_ = [], [], [], [], [], []
    bands = BandStats(dt=DT)
    for i0 in range(0, len(S), args.bs):
        batch = S[i0:i0 + args.bs]
        out = model(batch)
        for b, pr in zip(batch, out):
            tr = b['u']
            P.append(pr.astype(np.float32))
            pt, pp = np.sqrt((tr ** 2).sum(0)).max(-1), np.sqrt((pr ** 2).sum(0)).max(-1)
            r_.append(dist(b).ravel()); lr_.append(np.log10(pp / pt).ravel())
            le_.append(np.log10((pr ** 2).sum(axis=(0, 3)) / (tr ** 2).sum(axis=(0, 3))).ravel())
            cc_.append(((pr * tr).sum(axis=(0, 3)) / np.sqrt((pr ** 2).sum(axis=(0, 3)) * (tr ** 2).sum(axis=(0, 3)))).ravel())
            l1_.append(float((np.abs(pr - tr).mean(axis=(0, 3)) / np.abs(tr).mean(axis=(0, 3))).mean()))
            bands.update(tuple(torch.as_tensor(pr[c])[None, ..., None] for c in range(3)),
                         tuple(torch.as_tensor(tr[c])[None, ..., None] for c in range(3)))
    preds[label] = P
    r_, lr_, le_, cc_ = map(np.concatenate, (r_, lr_, le_, cc_))
    st = {'trace_rel_l1_per_event': l1_, 'bands': bands.result(), 'r_km': [], 'pgv_pct': [], 'energy_pct': [], 'corr': []}
    for lo, hi in zip(REDGES[:-1], REDGES[1:]):
        m = (r_ >= lo) & (r_ < hi)
        if m.sum() < 200:
            continue
        st['r_km'].append(float(np.median(r_[m])) / 1e3)
        st['pgv_pct'].append(100 * (10 ** np.median(lr_[m]) - 1))
        st['energy_pct'].append(100 * (10 ** np.median(le_[m]) - 1))
        st['corr'].append(float(np.median(cc_[m])))
    stats[label] = st
    print(label, 'mean per-trace rel L1 = %.3f' % np.mean(l1_), flush=True)
    del model; torch.cuda.empty_cache()

json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'trace_rel_l1_per_event'} | {'trace_rel_l1': float(np.mean(v['trace_rel_l1_per_event']))}
           for k, v in stats.items()}, open(f'{args.out_dir}/compare_stats.json', 'w'), indent=1)
col = {lab: SERIES[i] for i, lab in enumerate(labels)}

# ------------------------------------------------------------------ figure 1: waveforms
ref = stats[labels[min(1, len(labels) - 1)]]['trace_rel_l1_per_event']
ev = args.event if args.event is not None else int(np.argsort(ref)[len(ref) // 2])
b = S[ev]
r = dist(b)
near = np.unravel_index(np.argmin(r), r.shape)
mid = np.unravel_index(np.argmin(np.abs(r - np.median(r))), r.shape)
far = np.unravel_index(np.argmax(r), r.shape)
t = np.arange(320) * DT
fig, axs = plt.subplots(3, len(labels), figsize=(2.9 * len(labels), 7.0), sharex=True, sharey='row')
axs = np.atleast_2d(axs)
for row, (name, rc) in enumerate((("nearest receiver", near), ("median distance", mid), ("farthest receiver", far))):
    tz = b['u'][2][rc]
    peak = np.abs(tz).max()
    for c, lab in enumerate(labels):
        ax = axs[row, c]
        pz = preds[lab][ev][2][rc]
        ax.plot(t, tz / peak, color=INK, lw=1.5, label='simulation')
        ax.plot(t, pz / peak, color=col[lab], lw=1.1, label=lab)
        ratio = np.abs(pz).max() / peak
        cc = float((pz * tz).sum() / np.sqrt((pz ** 2).sum() * (tz ** 2).sum()))
        ax.text(1.0, 1.02, f'peak ×{ratio:.2f} · corr {cc:.2f}', transform=ax.transAxes, ha='right', va='bottom',
                fontsize=8, color=INK2)
        if row == 0:
            ax.text(0.0, 1.16, lab, transform=ax.transAxes, ha='left', va='bottom', fontsize=10, color=INK)
        if c == 0:
            ax.set_ylabel(f'{name}\n{r[rc] / 1e3:.1f} km\nu / true peak', fontsize=8.5)
        if row == 2:
            ax.set_xlabel('time (s)')
handles = [plt.Line2D([], [], color=INK, lw=1.5)] + [plt.Line2D([], [], color=col[l], lw=1.1) for l in labels]
fig.legend(handles, ['simulation'] + labels, loc='lower center', ncol=len(labels) + 1, bbox_to_anchor=(0.5, -0.005))
fig.suptitle(f'Vertical velocity, test event {b["idx"]} (median difficulty)  —  traces divided by the true peak of '
             'each receiver', x=0.01, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(f'{args.out_dir}/compare_waveforms.png', dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: amplitude vs distance, bands
fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
for lab in labels:
    st = stats[lab]
    kw = dict(color=col[lab], lw=2, marker='o', ms=4.5, label=lab)
    axs[0].plot(st['r_km'], st['pgv_pct'], **kw)
    axs[1].plot(st['r_km'], st['energy_pct'], **kw)
    axs[2].plot(st['r_km'], st['corr'], **kw)
    bd = st['bands']
    axs[3].plot(range(len(bd['bands_hz']) - 1), 100 * (np.array(bd['energy_ratio'][:-1]) - 1), **kw)
for ax in axs[:2]:
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel('hypocentral distance (km)')
axs[2].set_xlabel('hypocentral distance (km)')
axs[0].set_title('Peak velocity bias (median, %)', loc='left', fontsize=10)
axs[1].set_title('Energy bias (median, %)', loc='left', fontsize=10)
axs[2].set_title('Correlation with simulation (median)', loc='left', fontsize=10)
axs[3].set_title('Energy bias per frequency band (%)', loc='left', fontsize=10)
axs[3].axhline(0, color=MUTED, lw=1)
bl = stats[labels[0]]['bands']['bands_hz'][:-1]
axs[3].set_xticks(range(len(bl))); axs[3].set_xticklabels([f'{x} Hz' for x in bl])
axs[0].legend(loc='lower left', fontsize=8.5)
fig.suptitle(f'Amplitude fit on {len(S)} test events (all receivers, 3 components)', x=0.01, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f'{args.out_dir}/compare_amplitude.png', dpi=150)
plt.close(fig)
print('saved', args.out_dir, 'event', b['idx'])
