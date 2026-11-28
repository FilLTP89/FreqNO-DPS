"""Different source rise times by linear convolution (no retraining).

Every model was trained with one source time function (the database ramp, 5-95 % rise 0.56 s). By linearity the
response to another moment-rate function is the prediction filtered by the ratio of the two moment-rate spectra:
    u_tau(f) = u_base(f) * S_tau(f) / S_base(f)
(same onset, so no extra delay). The ratio is applied up to 6 Hz and tapered to 0 at 8 Hz (the 5 Hz Butterworth
truth has no energy there, while the ratio grows without bound).

Truth: SEM3D runs of the same events at each rise time (pilot_stf.slurm, $SCRATCH/SEM3D_rise_test/rise<ms>_<row>.h5,
100 Hz, 10 s, 7 GLL). Compared:
  - each model's prediction (made once, base rise time), converted to every rise time;
  - the SEM3D base-rise-time run converted the same way (check of the method on the truth itself).

    python eval_rise.py --dir $SCRATCH/SEM3D_rise_test --rows 129004 ... --out_dir ../logs/figures/rise
Writes rise_results.json and figures (light and dark): rise_summary, rise_traces, rise_spectra.
"""
import argparse, json, os
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scaling import HEMEWS_DEFAULTS, compute_scales
from dataloaders import norm_constant_distance_Vs
from nd_io import load_nd, load_vanilla

p = argparse.ArgumentParser()
p.add_argument('--dir', required=True)
p.add_argument('--rows', type=int, nargs='+', required=True)
p.add_argument('--rises', type=int, nargs='+', default=[1000, 560, 280, 130], help='rise times (ms) of the SEM3D runs')
p.add_argument('--base', type=int, default=560, help='rise time (ms) the models were trained with')
p.add_argument('--stf_dir', default='/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf')
p.add_argument('--out_dir', required=True)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

M_DIR = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/models'
HEM = '/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0'
P32 = 'MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain'
MODELS = [  # key, label, kind, checkpoint name, output samples at 50 Hz
    ('nd32', 'ND dv32 (HEMEWS)', 'nd', f'{P32}27000-batchsize8-normedsource-nd-tf16-cf0-film-wiggles-epochs160', 320),
    ('van32', 'vanilla dv32 (HEMEWS)', 'vanilla',
     'MIFNO3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-wiggles-epochs160', 320),
    ('e1', 'ND E1 (new SEM3D set)', 'nd', f'{P32}6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280-e1-notf-epochs120', 640),
]
L, DT = 9600., 0.02
A_MEAN = np.load(f'{HEM}_train/a_mean.npy')[:32, :32, :32]
A_STD = np.load(f'{HEM}_train/a_std.npy')[:32, :32, :32]


# ---------------------------------------------------------------- source spectra and conversion
def moment_rate(ms):
    r = np.loadtxt(f'{args.stf_dir}/ramp_rise{ms}ms.txt')
    t, s = r[:, 0], r[:, 1]
    keep = t < 8.0                                   # the ramps reach their final value within 3 s
    return t[keep], np.gradient(s, t)[keep]


def spectrum(ms, f):
    t, d = moment_rate(ms)
    dt = t[1] - t[0]
    out = np.empty(len(f), complex)
    for i0 in range(0, len(f), 256):                 # direct transform at the requested frequencies
        out[i0:i0 + 256] = (d[None, :] * np.exp(-2j * np.pi * f[i0:i0 + 256, None] * t[None, :])).sum(1) * dt
    return out


_cache = {}


def convert(u, dt, src, dst):
    ''' u (..., N) recorded with rise time src (ms) -> rise time dst (ms), zero-padded linear filtering '''
    if src == dst:
        return u
    N = u.shape[-1]
    f = np.fft.rfftfreq(2 * N, dt)
    key = (src, dst, 2 * N, dt)
    if key not in _cache:
        R = spectrum(dst, f) / spectrum(src, f)
        taper = np.clip((8.0 - f) / 2.0, 0, 1)
        taper = np.where(f <= 6.0, 1.0, 0.5 - 0.5 * np.cos(np.pi * taper))
        _cache[key] = R * taper
    U = np.fft.rfft(u, n=2 * N, axis=-1) * _cache[key]
    return np.fft.irfft(U, n=2 * N, axis=-1)[..., :N]


# ---------------------------------------------------------------- models
class ND:
    def __init__(self, name):
        self.m, self.c_ref = load_nd(f'{M_DIR}/bestmodel-{name}.pt', f'{M_DIR}/architecture-{name}.json', dev)

    @torch.no_grad()
    def __call__(self, b, T_out):
        sc = compute_scales(b['a'], b['s'], b['M'], dict(HEMEWS_DEFAULTS, dt=DT), c_ref=self.c_ref)
        t = lambda v: torch.as_tensor(np.array(v)[None], dtype=torch.float32, device=dev)
        o = self.m(t(np.log(b['a'] / sc['V0'])[..., None]), t(np.concatenate([b['s'] / np.array([L, L, -L]), b['M'] / sc['M0']])[None]),
                   t(sc['cond']), t(sc['L_over_lam']), t(sc['dt_hat']), T_out=T_out)
        return torch.stack([x[0, ..., 0] for x in o]).cpu().numpy() * sc['U']


class Vanilla:
    def __init__(self, name):
        self.m, self.data = load_vanilla(f'{M_DIR}/bestmodel-{name}.pt', f'{M_DIR}/architecture-{name}.json', dev)

    @torch.no_grad()
    def __call__(self, b, T_out):
        t = lambda v: torch.as_tensor(np.array(v)[None], dtype=torch.float32, device=dev)
        o = self.m(t(((b['a'] - A_MEAN) / (4 * A_STD + 1e-6))[..., None]), t(np.concatenate([b['s'] / np.array([L, L, -L]), b['M']])[None]))
        n = norm_constant_distance_Vs(b['s'], b['a']) if self.data['normalize traces'] else 1.
        return torch.stack([x[0, ..., 0] for x in o]).cpu().numpy() / n


def rel_l1(pr, tr):
    sc = np.abs(tr).mean(axis=(1, 2, 3), keepdims=True) + 1e-30
    return float((np.abs(pr - tr) / sc).mean(axis=(1, 2, 3)).sum())


def band_ratio(pr, tr, dt, lo, hi):
    f = np.fft.rfftfreq(tr.shape[-1], dt); m = (f >= lo) & (f < hi)
    P = np.abs(np.fft.rfft(pr, axis=-1)[..., m]) ** 2; T = np.abs(np.fft.rfft(tr, axis=-1)[..., m]) ** 2
    return float(P.sum() / T.sum())


# ---------------------------------------------------------------- data
EV = []
for row in args.rows:
    files = {r: f'{args.dir}/rise{r}_{row}.h5' for r in args.rises}
    if not all(os.path.exists(f) for f in files.values()):
        print('skip row', row, '(missing run)'); continue
    ev = dict(row=row, u={})
    for r, f in files.items():
        with h5py.File(f, 'r') as h:
            ev['u'][r] = np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::2]   # 50 Hz
            if r == args.base:
                ev.update(a=h['a'][:].astype(np.float32), s=h['s'][:].astype(np.float64), M=h['moment'][:].astype(np.float64))
    EV.append(ev)
print(len(EV), 'events with all rise times', flush=True)
WIN = {'6.4 s': 320, '10 s': 500}

res = {'rows': [e['row'] for e in EV], 'rises_ms': args.rises, 'base_ms': args.base, 'models': {}}
preds = {}
for key, lab, kind, name, T_out in MODELS:
    m = ND(name) if kind == 'nd' else Vanilla(name)
    preds[key] = [m(e, T_out) for e in EV]
    del m; torch.cuda.empty_cache()
preds['sem3d'] = [e['u'][args.base] for e in EV]
LABELS = {k: lab for k, lab, *_ in MODELS} | {'sem3d': f'SEM3D {args.base / 1000:.2f} s run, converted'}

for key, P in preds.items():
    R = {}
    for r in args.rises:
        for wname, n in WIN.items():
            if P[0].shape[-1] < n:
                continue
            e_l1, e_hi, e_lo = [], [], []
            for e, pr in zip(EV, P):
                c = convert(pr, DT, args.base, r)[..., :n]; tr = e['u'][r][..., :n]   # convert the full record, then cut
                e_l1.append(rel_l1(c, tr)); e_lo.append(band_ratio(c, tr, DT, 0.2, 2.5)); e_hi.append(band_ratio(c, tr, DT, 2.5, 5.0))
            R[f'{r}|{wname}'] = dict(rel_L1=float(np.mean(e_l1)), rel_L1_per_event=e_l1,
                                    energy_ratio_0p2_2p5Hz=float(np.median(e_lo)), energy_ratio_2p5_5Hz=float(np.median(e_hi)))
    res['models'][key] = dict(label=LABELS[key], results=R)
    print(key, {k: round(v['rel_L1'], 3) for k, v in R.items()}, flush=True)
json.dump(res, open(f'{args.out_dir}/rise_results.json', 'w'), indent=1)

# ---------------------------------------------------------------- figures
THEMES = {
    'light': dict(surf='#ffffff', ink='#191919', ink2='#666666', grid='#e8e8e8',
                  s=['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'],
                  seq=['#84b9f3', '#338ced', '#1b64be', '#0e3d7e']),   # rise time, long -> short
    'dark': dict(surf='#191919', ink='#efefef', ink2='#9c9c9c', grid='#333333',
                 s=['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'],
                 seq=['#1b64be', '#338ced', '#6aabf1', '#b6d5f8'])}
COL = {'nd32': 0, 'van32': 1, 'e1': 2, 'sem3d': 3}


def use(mode):
    T = THEMES[mode]
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': T['ink2'], 'axes.labelcolor': T['ink2'], 'xtick.color': T['ink2'],
                         'ytick.color': T['ink2'], 'text.color': T['ink'], 'axes.titlecolor': T['ink'], 'figure.facecolor': T['surf'],
                         'axes.facecolor': T['surf'], 'savefig.facecolor': T['surf'], 'axes.grid': True, 'grid.color': T['grid'],
                         'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                         'axes.titlesize': 9})
    return T


rises_s = np.array(args.rises) / 1000.
for mode in ('light', 'dark'):
    T = use(mode)
    # summary: error and high-frequency energy against rise time
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for key in ('nd32', 'van32', 'e1', 'sem3d'):
        R = res['models'][key]['results']
        for ax, (w, q) in zip(axs, (('6.4 s', 'rel_L1'), ('10 s', 'rel_L1'), ('6.4 s', 'energy_ratio_2p5_5Hz'))):
            ys = [R.get(f'{r}|{w}', {}).get(q, np.nan) for r in args.rises]
            if np.all(np.isnan(ys)):
                continue
            ax.plot(rises_s, ys, color=T['s'][COL[key]], lw=1.6, marker='o', ms=6, mec=T['surf'], mew=1.2,
                    ls='--' if key == 'sem3d' else '-', label=LABELS[key])
    for ax, title in zip(axs, ('relative L1, first 6.4 s', 'relative L1, 10 s (models covering 10 s)',
                               'energy ratio pred / true, 2.5-5 Hz, first 6.4 s')):
        ax.set_xscale('log'); ax.set_xticks(rises_s); ax.set_xticklabels([f'{x:g}' for x in rises_s]); ax.minorticks_off()
        ax.axvline(args.base / 1000., color=T['ink2'], lw=0.8, ls=':'); ax.set_xlabel('source rise time (s)'); ax.set_title(title, loc='left')
    axs[2].axhline(1, color=T['ink2'], lw=0.8); axs[2].set_yscale('log')
    axs[0].legend(loc='upper left', fontsize=7.5)
    fig.suptitle(f'Rise times by convolution of predictions made with the {args.base / 1000:.2f} s training source '
                 f'(dotted line), {len(EV)} new SEM3D test events', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{args.out_dir}/rise_summary_{mode}.png', dpi=150, bbox_inches='tight'); plt.close(fig)

    # traces: median event, three receivers, every rise time
    l1 = np.array(res['models']['nd32']['results'][f'{args.base}|6.4 s']['rel_L1_per_event'])
    k = int(np.argsort(l1)[len(l1) // 2]); e = EV[k]
    XR = (np.arange(32) + 0.5) * L / 32
    rr = np.sqrt((XR[None, :] - e['s'][0]) ** 2 + (XR[:, None] - e['s'][1]) ** 2)
    order = np.argsort(rr.ravel()); recs = []
    for q in (order[0], order[len(order) // 2], order[-1]):
        i, j = np.unravel_index(q, rr.shape); c = int(np.argmax(np.abs(e['u'][args.base][:, i, j]).max(-1))); recs.append((i, j, c, rr[i, j] / 1e3))
    n = 320; t = np.arange(n) * DT
    fig, axs = plt.subplots(len(args.rises), 3, figsize=(12, 2.1 * len(args.rises) + 0.8), sharex=True)
    for a_i, r in enumerate(args.rises):
        for b_i, (i, j, c, dist) in enumerate(recs):
            ax = axs[a_i, b_i]; tr = e['u'][r][c, i, j, :n]
            ax.plot(t, tr, color=T['ink'], lw=1.5, label='SEM3D at this rise time', zorder=3)
            for key in ('nd32', 'van32', 'e1'):
                cv = convert(preds[key][k], DT, args.base, r)[c, i, j, :n]
                ax.plot(t, cv, color=T['s'][COL[key]], lw=1.1, label=LABELS[key], zorder=4)
            pk = np.abs(tr).max(); ax.set_ylim(-1.4 * pk, 1.4 * pk)
            if a_i == 0:
                ax.set_title(f'receiver at {dist:.1f} km, u{"ENZ"[c]}', loc='left')
            if b_i == 0:
                ax.set_ylabel(f'rise {r / 1000:g} s' + (' (trained)' if r == args.base else '') + '\nvelocity (m/s)')
        axs[-1, 1].set_xlabel('time (s)')
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.965), fontsize=8)
    fig.suptitle(f'Test event {e["row"] - 100000} (median difficulty): the same prediction converted to each rise time',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f'{args.out_dir}/rise_traces_{mode}.png', dpi=150, bbox_inches='tight'); plt.close(fig)

    # spectra: predicted / true amplitude spectrum against frequency, per model, one line per rise time
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    f = np.fft.rfftfreq(n, DT); sel = (f > 0.2) & (f <= 6)
    for ax, key in zip(axs, ('nd32', 'van32', 'e1', 'sem3d')):
        for ci, r in enumerate(args.rises):
            num = sum(np.abs(np.fft.rfft(convert(pp, DT, args.base, r)[..., :n], axis=-1)).mean(axis=(0, 1, 2)) for pp in preds[key])
            den = sum(np.abs(np.fft.rfft(ev['u'][r][..., :n], axis=-1)).mean(axis=(0, 1, 2)) for ev in EV)
            ax.plot(f[sel], (num / den)[sel], lw=1.5, color=T['seq'][ci % len(T['seq'])], label=f'rise {r / 1000:g} s')
        ax.axhline(1, color=T['ink2'], lw=0.8); ax.set_title(LABELS[key], loc='left'); ax.set_xlabel('frequency (Hz)')
    axs[0].set_ylabel('mean |pred| / mean |true| spectrum'); axs[0].legend(fontsize=7.5)
    fig.suptitle('Amplitude spectrum of the converted predictions relative to SEM3D, first 6.4 s', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{args.out_dir}/rise_spectra_{mode}.png', dpi=150, bbox_inches='tight'); plt.close(fig)
print('figures written to', args.out_dir)
