"""Report figures: learning curves, moment-magnitude scaling and time-embedding comparisons (time histories and
surface snapshots). Each figure is written twice, <name>_light.png and <name>_dark.png.

  python plot_story.py curves --out_dir DIR    CPU: learning curves (metrics JSON), M0 sweep summary (eval JSON)
  python plot_story.py moment --out_dir DIR    GPU: HEMEWS test event, ND vs vanilla (dv32) at M0 x 0.01 / 1 / 100
  python plot_story.py time   --out_dir DIR    GPU: HEMEWS windows and time features on/off; SEM3D 12.8 s set

The event shown is the median-difficulty one (relative L1 of the first model) among the first --n_pick test
samples. Receiver arrays are u[c][iN, iE, t]; snapshots are drawn with E to the right and N up.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

p = argparse.ArgumentParser()
p.add_argument('part', choices=['curves', 'moment', 'time'])
p.add_argument('--out_dir', required=True)
p.add_argument('--n_pick', type=int, default=64)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

LOGS = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs'
M_DIR, LOSS = f'{LOGS}/models', f'{LOGS}/loss'
HEM = '/lustre/fsn1/projects/rech/yuw/upz57sx/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0'
SEM = '/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_views/test_50hz_12s8'
P16 = 'MIFNO_ND3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-nd-tf16-cf0-film'
P32 = 'MIFNO_ND3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain'
NAMES = dict(
    run2=f'{P16}-clip10', notf=f'{P16}-clip10-notf',
    run3=f'{P32}27000-batchsize8-normedsource-nd-tf16-cf0-film-wiggles',
    van16='MIFNO3D-moment-dv16-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-noclip',
    van32='MIFNO3D-moment-dv32-16layers-S32-T320-learningrate0p0016-Ntrain27000-batchsize8-normedsource-normedtraces-wiggles',
    tv=f'{P16}-timevar', tv_notf=f'{P16}-timevar-notf', tv_phys=f'{P16}-timevar-phys', tv_phys_notf=f'{P16}-timevar-phys-notf',
    tvx=f'{P16}-tvx', tvx_phys=f'{P16}-tvx-phys',
    **{e.replace('-', '_'): f'{P32}6000-batchsize8-normedsource-nd-tf16-cf0-film-s1280-{e}'
       for e in ('e1-tf', 'e1-notf', 'e1-tf-s1', 'e1-notf-s1', 'e2-mix', 'e3-phys', 'e3-nophys', 'e4-rate')})
EPOCHS = dict(run2=200, notf=200, run3=160, van16=200, van32=160, tv=200, tv_notf=200, tv_phys=200, tv_phys_notf=200,
              tvx=200, tvx_phys=200)

# ---------------------------------------------------------------- style (dataviz reference palette, both modes)
THEMES = {
    'light': dict(surf='#ffffff', ink='#191919', ink2='#666666', grid='#e8e8e8', mid='#efefef',
                  s=['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']),
    'dark': dict(surf='#191919', ink='#efefef', ink2='#9c9c9c', grid='#333333', mid='#383838',
                 s=['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']),
}


def use(mode):
    T = THEMES[mode]
    plt.rcParams.update({
        'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': T['ink2'], 'axes.labelcolor': T['ink2'],
        'xtick.color': T['ink2'], 'ytick.color': T['ink2'], 'text.color': T['ink'], 'axes.titlecolor': T['ink'],
        'figure.facecolor': T['surf'], 'axes.facecolor': T['surf'], 'savefig.facecolor': T['surf'],
        'axes.grid': True, 'grid.color': T['grid'], 'grid.linewidth': 0.6, 'axes.spines.top': False,
        'axes.spines.right': False, 'legend.frameon': False, 'axes.titlesize': 9, 'axes.titleweight': 'normal',
        'lines.solid_capstyle': 'round'})
    # diverging blue <-> red with a neutral grey midpoint of the mode
    T['div'] = LinearSegmentedColormap.from_list(
        'div', ['#0e3d7e', '#257de0', '#9dc8f7', T['mid'], '#f5a3a3', '#ec4647', '#8f1d1e'])
    return T


def save(fig, name, mode):
    fig.savefig(f'{args.out_dir}/{name}_{mode}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def both(fn, *a):
    for mode in ('light', 'dark'):
        fn(use(mode), mode, *a)


# ================================================================ curves (CPU)
def metrics(key):
    f = f'{LOSS}/metrics-{NAMES[key]}.json'
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    v = np.array([np.nan if x is None else x for x in d['val']['loss_relative']], float)
    t = np.array([np.nan if x is None else x for x in d['train']['loss_relative']], float)
    return dict(val=v, train=t, ep=np.arange(1, len(v) + 1))


def curves_fig(T, mode):
    # ---- figure 1: HEMEWS 6.4 s, ND vs vanilla, time features on/off
    series = [('run3', 'ND dv32 (run 3)', 0), ('van32', 'vanilla dv32', 1), ('run2', 'ND dv16 (run 2)', 2),
              ('van16', 'vanilla dv16', 3), ('notf', 'ND dv16, no time features', 4)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, which, title in zip(axs, ('val', 'train'), ('Validation (2,000 samples)', 'Training')):
        for key, lab, si in series:
            m = metrics(key)
            if m is None:
                continue
            done = len(m['ep'])
            ax.plot(m['ep'], m[which], color=T['s'][si], lw=1.6,
                    label=lab + ('' if done >= EPOCHS[key] else f' ({done}/{EPOCHS[key]} ep.)'))
        ax.set_title(title, loc='left'); ax.set_xlabel('epoch'); ax.set_ylim(1.4, 2.8)
    axs[0].set_ylabel('relative L1 (sum over E, N, Z)')
    axs[1].legend(loc='upper right', fontsize=8)
    fig.suptitle('HEMEWS-3D, 6.4 s window: learning curves', x=0.01, ha='left', fontsize=10)
    save(fig, 'curves_hemews', mode)

    # ---- figure 2: time-embedding runs (each panel validates on its own window: compare within a panel)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    panels = [
        ('HEMEWS, variable windows 2.6-5.1 s\n(validation on 5.12 s)',
         [('tv', 'time features, index modes', 0, '-'), ('tv_notf', 'no time features, index modes', 1, '-'),
          ('tv_phys', 'time features, physical modes', 2, '-'), ('tv_phys_notf', 'no time features, physical modes', 3, '-')]),
        ('HEMEWS, short windows 2.6-3.8 s\n(validation on 3.84 s)',
         [('tvx', 'time features, index modes', 0, '-'), ('tvx_phys', 'time features, physical modes', 2, '-')]),
        ('New SEM3D set, full 12.8 s\n(validation on 12.8 s)',
         [('e1_tf', 'E1 time features', 0, '-'), ('e1_tf_s1', 'E1 time features, seed 1', 0, '--'),
          ('e1_notf', 'E1 no time features', 1, '-'), ('e1_notf_s1', 'E1 no time features, seed 1', 1, '--'),
          ('e2_mix', 'E2 windows 3.2-12.8 s', 4, '-'), ('e4_rate', 'E4 two sampling rates', 5, '-')]),
        ('New SEM3D set, windows 3.2-9.6 s\n(validation on 9.6 s)',
         [('e3_phys', 'E3 physical modes', 2, '-'), ('e3_nophys', 'E3 index modes', 0, '-')]),
    ]
    for ax, (title, ser) in zip(axs, panels):
        lo = []
        for key, lab, si, ls in ser:
            m = metrics(key)
            if m is None:
                continue
            ep_tot = EPOCHS.get(key, 120)
            ax.plot(m['ep'], m['val'], color=T['s'][si], lw=1.5, ls=ls,
                    label=lab + ('' if len(m['ep']) >= ep_tot else f' ({len(m["ep"])}/{ep_tot})'))
            lo.append(np.nanmin(m['val']))
        ax.set_title(title, loc='left'); ax.set_xlabel('epoch')
        if lo:
            ax.set_ylim(min(lo) - 0.1, min(lo) + 1.2)
        ax.legend(loc='upper right', fontsize=7)
    axs[0].set_ylabel('validation relative L1')
    fig.suptitle('Time-embedding runs: validation curves (scales differ between panels)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    save(fig, 'curves_time', mode)


def moment_summary_fig(T, mode):
    B = json.load(open(f'{LOSS}/step2_phaseB_dv32_moment_time.json'))['moment']
    A = json.load(open(f'{LOSS}/step2_phaseA_moment_time.json'))['moment']
    R = json.load(open(f'{LOSS}/step2_vanilla_m0_rescale.json'))['moment']
    ser = [('ND dv32', B['run3_dv32'], 0, 'o', '-'), ('vanilla dv32', B['vanilla_dv32'], 1, 's', '-'),
           ('vanilla dv32, input rescaled to M0 = 1', R['vanilla_dv32_rescaled'], 1, '^', '--'),
           ('ND dv16', A['run2'], 2, 'o', '-'), ('vanilla dv16', B['vanilla_r2'], 3, 's', '-')]
    al = [0.01, 0.1, 1, 10, 100]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for lab, Rm, si, mk, ls in ser:
        y1 = [Rm[f'scale {a:g}']['rel_L1'] for a in al]
        y2 = [10 ** Rm[f'scale {a:g}']['log10_pgv_ratio_median'] for a in al]
        kw = dict(color=T['s'][si], lw=1.6, ls=ls, marker=mk, ms=6, mec=T['surf'], mew=1.2, label=lab)
        axs[0].plot(al, y1, **kw); axs[1].plot(al, y2, **kw)
    for ax in axs:
        ax.set_xscale('log'); ax.set_xlabel('M0 / M0 of the test event (traces scaled by the same factor)')
        ax.set_xticks(al); ax.set_xticklabels(['0.01', '0.1', '1', '10', '100'])
        ax.axvline(1, color=T['ink2'], lw=0.8, ls=':')
    axs[0].set_yscale('log'); axs[0].set_ylabel('relative L1 (300 test events)')
    axs[0].annotate('ND dv32 (1.574) and rescaled\nvanilla dv32 (1.588) overlap', xy=(100, 1.6), xycoords='data',
                    xytext=(0.97, 0.55), textcoords='axes fraction', ha='right', va='bottom', fontsize=7.5, color=T['ink2'],
                    arrowprops=dict(arrowstyle='->', color=T['ink2'], lw=0.8))
    axs[0].set_yticks([1.5, 2, 3, 5, 10, 20, 30]); axs[0].set_yticklabels(['1.5', '2', '3', '5', '10', '20', '30'])
    axs[0].minorticks_off()
    axs[0].set_title('Error vs moment magnitude', loc='left')
    axs[1].set_yscale('log'); axs[1].axhline(1, color=T['ink2'], lw=0.8)
    axs[1].set_ylabel('median predicted / true peak velocity'); axs[1].set_title('Amplitude vs moment magnitude', loc='left')
    axs[1].set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3, 10]); axs[1].set_yticklabels(['0.01', '0.03', '0.1', '0.3', '1', '3', '10'])
    axs[1].minorticks_off()
    axs[0].legend(loc='upper center', fontsize=8)
    fig.tight_layout()
    save(fig, 'moment_summary', mode)


if args.part == 'curves':
    both(curves_fig)
    both(moment_summary_fig)
    print('curves done')
    raise SystemExit

# ================================================================ models (GPU parts)
import h5py
import torch
from scaling import HEMEWS_DEFAULTS, compute_scales
from dataloaders import norm_constant_distance_Vs
from nd_io import load_nd, load_vanilla
from mifno_nd_model import MIFNO_ND_3D

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = 9600.
XR = (np.arange(32) + 0.5) * L / 32
A_MEAN = np.load(f'{HEM}_train/a_mean.npy')[:32, :32, :32]
A_STD = np.load(f'{HEM}_train/a_std.npy')[:32, :32, :32]


def load_set(d, n):
    S = []
    for i in range(29000, 29000 + 3 * n):
        if len(S) == n:
            break
        if not os.path.exists(f'{d}/sample{i}.h5'):
            continue
        with h5py.File(f'{d}/sample{i}.h5', 'r') as f:
            S.append(dict(idx=i, a=f['a'][:].astype(np.float32), s=f['s'][:].astype(np.float64),
                          M=f['moment'][:].astype(np.float64),
                          u=np.stack([f[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float32)))
    return S


class ND:
    def __init__(self, key):
        n = NAMES[key] + f'-epochs{EPOCHS.get(key, 120)}'
        self.m, self.c_ref = load_nd(f'{M_DIR}/bestmodel-{n}.pt', f'{M_DIR}/architecture-{n}.json', dev)

    @torch.no_grad()
    def __call__(self, batch, T_out=320, dt=0.02):
        meta = dict(HEMEWS_DEFAULTS, dt=dt)
        out = []
        for i0 in range(0, len(batch), 8):
            xs, ss, Us, cs, Ls, ds = [], [], [], [], [], []
            for b in batch[i0:i0 + 8]:
                sc = compute_scales(b['a'], b['s'], b['M'], meta, c_ref=self.c_ref)
                xs.append(np.log(b['a'] / sc['V0'])[..., None])
                ss.append(np.concatenate([b['s'] / np.array([L, L, -L]), b['M'] / sc['M0']])[None])
                Us.append(sc['U']); cs.append(sc['cond']); Ls.append(sc['L_over_lam']); ds.append(sc['dt_hat'])
            t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
            o = self.m(t(xs), t(ss), t(cs), t(Ls), t(ds), T_out=T_out)
            out.append(torch.stack([x[..., 0] for x in o], 1).cpu().numpy() * np.array(Us)[:, None, None, None, None])
        return np.concatenate(out)


class Vanilla:
    def __init__(self, key):
        n = NAMES[key] + f'-epochs{EPOCHS[key]}'
        self.m, self.data = load_vanilla(f'{M_DIR}/bestmodel-{n}.pt', f'{M_DIR}/architecture-{n}.json', dev)

    @torch.no_grad()
    def __call__(self, batch, T_out=320, dt=0.02):
        out = []
        for i0 in range(0, len(batch), 8):
            xs, ss, ns = [], [], []
            for b in batch[i0:i0 + 8]:
                xs.append(((b['a'] - A_MEAN) / (4 * A_STD + 1e-6))[..., None])
                ss.append(np.concatenate([b['s'] / np.array([L, L, -L]), b['M']])[None])
                ns.append(norm_constant_distance_Vs(b['s'], b['a']) if self.data['normalize traces'] else 1.)
            t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
            o = self.m(t(xs), t(ss))
            out.append(torch.stack([x[..., 0] for x in o], 1).cpu().numpy() / np.array(ns)[:, None, None, None, None])
        return np.concatenate(out)


def rel_l1(pr, tr):
    sc = np.abs(tr).mean(axis=(1, 2, 3), keepdims=True) + 1e-30
    return float((np.abs(pr - tr) / sc).mean(axis=(1, 2, 3)).sum())


def median_event(S, P):
    e = np.array([rel_l1(p_, b['u'][..., :p_.shape[-1]]) for b, p_ in zip(S, P)])
    return int(np.argsort(e)[len(e) // 2])


def receivers(b):
    ''' nearest, median-distance and farthest receiver (epicentral distance), with the component of largest peak '''
    r = np.sqrt((XR[None, :] - b['s'][0]) ** 2 + (XR[:, None] - b['s'][1]) ** 2)
    order = np.argsort(r.ravel())
    out = []
    for k in (order[0], order[len(order) // 2], order[-1]):
        i, j = np.unravel_index(k, r.shape)
        c = int(np.argmax(np.abs(b['u'][:, i, j]).max(-1)))
        out.append((i, j, c, r[i, j] / 1e3))
    return out



def top_legend(fig, ax, ncol, y=0.955):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=8, handlelength=2.2)


def snap_times(u, dt, n=4):
    ''' snapshot times from the event itself: first arrival (5 % of the peak surface energy), the energy peak and
    the coda after it, evenly spaced '''
    e = (u ** 2).sum(axis=(0, 1, 2))
    t_a, t_p = int((e > 0.05 * e.max()).argmax()), int(e.argmax())
    step = max((t_p - t_a) / (n - 2), 5)
    return [min(int(round(t_a + k * step)), len(e) - 1) * dt for k in range(n)]

COMP = 'ENZ'


def trace_panel(ax, T, t, truth, preds, ylim_from_truth=True, clip=1.35):
    ax.plot(t[:len(truth)], truth, color=T['ink'], lw=1.5, label='SEM3D (truth)', zorder=3)
    notes = []
    pk = np.abs(truth).max()
    for lab, y, si, ls in preds:
        ax.plot(t[:len(y)], y, color=T['s'][si], lw=1.1, ls=ls, label=lab, zorder=4)
        r = np.abs(y).max() / pk
        if ylim_from_truth and r > clip:
            notes.append(f'{lab}: peak ×{r:.0f}' if r >= 10 else f'{lab}: peak ×{r:.1f}')
    if ylim_from_truth:
        ax.set_ylim(-clip * pk, clip * pk)
    if notes:
        ax.text(0.99, 0.97, '\n'.join(notes), transform=ax.transAxes, ha='right', va='top', fontsize=7, color=T['ink2'])


def snap_grid(T, mode, name, title, rows, cols, fields, epi, per_col=True, cbar_label='velocity (m/s)'):
    ''' fields[r][c]: 2-D arrays (iN, iE); one colour scale per column (per_col) or for the whole figure '''
    nr, nc = len(rows), len(cols)
    fig, axs = plt.subplots(nr, nc, figsize=(2.0 * nc + 0.8, 2.0 * nr + 0.4), squeeze=False)
    vg = max(np.abs(fields[0][c]).max() for c in range(nc))
    for c in range(nc):
        v = np.abs(fields[0][c]).max() if per_col else vg
        for r in range(nr):
            ax = axs[r, c]
            im = ax.imshow(fields[r][c], origin='lower', extent=[0, 9.6, 0, 9.6], cmap=T['div'], vmin=-v, vmax=v,
                           interpolation='bilinear')
            ax.plot(epi[0] / 1e3, epi[1] / 1e3, marker='*', ms=7, color=T['ink'], mec=T['surf'], mew=0.8)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=8.5)
            if c == 0:
                ax.set_ylabel(rows[r], fontsize=8.5, color=T['ink'])
        if per_col:
            cb = fig.colorbar(im, ax=axs[:, c], orientation='horizontal', fraction=0.04, pad=0.02, aspect=18)
            cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
            cb.ax.xaxis.get_offset_text().set_fontsize(6.5)
    if not per_col:
        cb = fig.colorbar(im, ax=axs, orientation='vertical', fraction=0.03, pad=0.02)
        cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False); cb.set_label(cbar_label, fontsize=7.5)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10)
    save(fig, name, mode)


STATS = {}

# ================================================================ moment magnitude (GPU)
if args.part == 'moment':
    S = load_set(f'{HEM}_test', args.n_pick)
    nd, va = ND('run3'), Vanilla('van32')
    P1 = nd(S)
    ev = median_event(S, P1)
    b = S[ev]
    t = np.arange(320) * 0.02
    AL = [0.01, 1., 100.]
    pred = {a: (nd([dict(b, M=a * b['M'])])[0] / a, va([dict(b, M=a * b['M'])])[0] / a) for a in AL}
    STATS['moment_event'] = dict(sample=b['idx'], src_km=(b['s'] / 1e3).round(2).tolist(),
                                 rel_l1={f'{a:g}': dict(nd=rel_l1(pred[a][0], b['u']),
                                                        vanilla=rel_l1(pred[a][1], b['u'])) for a in AL})
    rec = receivers(b)

    def traces_moment(T, mode):
        fig, axs = plt.subplots(len(AL), 3, figsize=(11, 6.6), sharex=True)
        for r, a in enumerate(AL):
            for c, (i, j, comp, dist) in enumerate(rec):
                ax = axs[r, c]
                trace_panel(ax, T, t, b['u'][comp, i, j],
                            [('ND dv32', pred[a][0][comp, i, j], 0, '-'), ('vanilla dv32', pred[a][1][comp, i, j], 1, '-')])
                if r == 0:
                    ax.set_title(f'receiver at {dist:.1f} km, u{COMP[comp]}', loc='left')
                if c == 0:
                    ax.set_ylabel(f'M0 × {a:g}\nvelocity / {a:g} (m/s)')
                if r == len(AL) - 1:
                    ax.set_xlabel('time (s)')
        top_legend(fig, axs[0, 0], 3)
        fig.suptitle(f'Test event {b["idx"]} (median difficulty): time histories when the moment is scaled. '
                     'Predictions are divided by the scale factor, so a perfect model overlays the truth in every row',
                     x=0.01, ha='left', fontsize=9.5)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        save(fig, 'traces_moment', mode)

    both(traces_moment)
    comp = int(np.argmax((b['u'] ** 2).sum(axis=(1, 2, 3))))
    e_t = (b['u'][comp] ** 2).sum(axis=(0, 1))
    it = int(np.argmax(e_t))
    STATS['moment_event']['snap_component'] = COMP[comp]; STATS['moment_event']['snap_time_s'] = it * 0.02

    def snaps_moment(T, mode):
        f = [[b['u'][comp, :, :, it]] * 3, [pred[a][0][comp, :, :, it] for a in AL], [pred[a][1][comp, :, :, it] for a in AL]]
        snap_grid(T, mode, 'snaps_moment', f'Surface u{COMP[comp]} at t = {it * 0.02:.2f} s, divided by the M0 factor '
                  '(same colour scale everywhere)', ['SEM3D (truth)', 'ND dv32', 'vanilla dv32'],
                  [f'M0 × {a:g}' for a in AL], f, b['s'], per_col=False, cbar_label=f'u{COMP[comp]} / factor (m/s)')

    both(snaps_moment)
    TS = snap_times(b['u'], 0.02)
    STATS['moment_event']['snap_times_s'] = TS
    P2 = va([b])[0]

    def snaps_hemews(T, mode):
        idx = [int(round(x / 0.02)) for x in TS]
        f = [[b['u'][comp, :, :, k] for k in idx], [P1[ev][comp, :, :, k] for k in idx], [P2[comp, :, :, k] for k in idx]]
        snap_grid(T, mode, 'snaps_hemews', f'Surface u{COMP[comp]} snapshots, test event {b["idx"]} (one colour scale per time)',
                  ['SEM3D (truth)', 'ND dv32', 'vanilla dv32'], [f't = {x:.2f} s' for x in TS], f, b['s'])

    both(snaps_hemews)
    json.dump(STATS, open(f'{args.out_dir}/stats_moment.json', 'w'), indent=1)
    print(json.dumps(STATS, indent=1))

# ================================================================ time embedding (GPU)
if args.part == 'time':
    # ---- HEMEWS: other windows (ND asked directly vs predict 6.4 s and cut vs trained on variable windows)
    S = load_set(f'{HEM}_test', args.n_pick)
    r3 = ND('run3')
    P1 = r3(S)
    ev = median_event(S, P1)
    b = S[ev]
    t = np.arange(320) * 0.02
    rec = receivers(b)
    W = [128, 192]
    tvx = ND('tvx')
    win = {w: dict(native=r3([b], T_out=w)[0], crop=P1[ev][..., :w], tvx=tvx([b], T_out=w)[0]) for w in W}
    r2, nf = ND('run2'), ND('notf')
    q2, qn = r2([b])[0], nf([b])[0]
    STATS['hemews_event'] = dict(sample=b['idx'],
                                 rel_l1={f'{w}': {k: rel_l1(v, b['u'][..., :w]) for k, v in win[w].items()} for w in W}
                                 | {'run2': rel_l1(q2, b['u']), 'notf': rel_l1(qn, b['u']),
                                    'run3': rel_l1(P1[ev], b['u'])})
    del tvx

    def traces_window(T, mode):
        fig, axs = plt.subplots(len(W) + 1, 3, figsize=(11, 6.8))
        for r, w in enumerate(W):
            for c, (i, j, comp, dist) in enumerate(rec):
                ax = axs[r, c]
                trace_panel(ax, T, t, b['u'][comp, i, j, :w],
                            [('ND dv32 asked for this window', win[w]['native'][comp, i, j], 1, '-'),
                             ('ND dv32: predict 6.4 s, then cut', win[w]['crop'][comp, i, j], 0, '-'),
                             ('ND dv16 trained on 2.6-3.8 s windows', win[w]['tvx'][comp, i, j], 2, '-')])
                ax.set_xlim(0, w * 0.02)
                if r == 0:
                    ax.set_title(f'receiver at {dist:.1f} km, u{COMP[comp]}', loc='left')
                if c == 0:
                    ax.set_ylabel(f'window {w * 0.02:.2f} s\nvelocity (m/s)')
        for c, (i, j, comp, dist) in enumerate(rec):
            ax = axs[-1, c]
            trace_panel(ax, T, t, b['u'][comp, i, j], [('ND dv16 with time features (run 2)', q2[comp, i, j], 2, '-'),
                                                       ('ND dv16 without time features', qn[comp, i, j], 4, '-')])
            ax.set_xlabel('time (s)')
            if c == 0:
                ax.set_ylabel('full 6.4 s window\nvelocity (m/s)')
        top_legend(fig, axs[0, 0], 4, y=0.955)
        axs[-1, 0].legend(loc='upper left', fontsize=7.5)
        fig.suptitle(f'HEMEWS test event {b["idx"]}: other windows (top rows) and time features on/off (bottom row)',
                     x=0.01, ha='left', fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.925])
        save(fig, 'traces_window', mode)

    both(traces_window)
    del r3, r2, nf; torch.cuda.empty_cache()

    # ---- new SEM3D set, 12.8 s (50 Hz view)
    S = load_set(SEM, args.n_pick)
    e1 = ND('e1_tf')
    Q1 = e1(S, T_out=640)
    ev = median_event(S, Q1)
    b = S[ev]
    t = np.arange(640) * 0.02
    rec = receivers(b)
    preds = {'e1_tf': Q1[ev]}
    for key in ('e1_notf', 'e3_phys', 'run2'):
        m = ND(key)
        preds[key] = m([b], T_out=640)[0]
        del m; torch.cuda.empty_cache()
    STATS['sem3d_event'] = dict(sample=b['idx'], rel_l1={k: rel_l1(v, b['u']) for k, v in preds.items()})
    LAB = {'e1_tf': ('E1, time features', 0), 'e1_notf': ('E1, no time features', 1),
           'run2': ('HEMEWS run 2 (trained on 6.4 s)', 2), 'e3_phys': ('E3, variable windows', 3)}

    def traces_sem3d(T, mode):
        fig, axs = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
        for ax, (i, j, comp, dist) in zip(axs, rec):
            trace_panel(ax, T, t, b['u'][comp, i, j], [(LAB[k][0], preds[k][comp, i, j], LAB[k][1], '-')
                                                       for k in ('e1_tf', 'e1_notf', 'run2')])
            ax.axvline(6.4, color=T['ink2'], lw=0.8, ls=':')
            ax.set_title(f'receiver at {dist:.1f} km, u{COMP[comp]}', loc='left'); ax.set_ylabel('velocity (m/s)')
        axs[0].text(6.45, axs[0].get_ylim()[1] * 0.92, 'end of the HEMEWS window', fontsize=7, color=T['ink2'], va='top')
        axs[-1].set_xlabel('time (s)'); top_legend(fig, axs[0], 4, y=0.96)
        fig.suptitle(f'New SEM3D test event {b["idx"]} (12.8 s at 50 Hz, median difficulty for E1)', x=0.01, ha='left', fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.935])
        save(fig, 'traces_sem3d', mode)

    both(traces_sem3d)
    comp = int(np.argmax((b['u'] ** 2).sum(axis=(1, 2, 3))))
    TS = [2.0, 3.5, 5.0, 6.5]

    def snaps_sem3d(T, mode):
        idx = [int(round(x / 0.02)) for x in TS]
        keys = ['e1_tf', 'e1_notf', 'e3_phys', 'run2']
        f = [[b['u'][comp, :, :, k] for k in idx]] + [[preds[m][comp, :, :, k] for k in idx] for m in keys]
        snap_grid(T, mode, 'snaps_sem3d', f'Surface u{COMP[comp]} snapshots, new SEM3D test event {b["idx"]} '
                  '(one colour scale per time)', ['SEM3D (truth)'] + [LAB[k][0].replace(' (trained on 6.4 s)', '') for k in keys],
                  [f't = {x:g} s' for x in TS], f, b['s'])

    both(snaps_sem3d)
    json.dump(STATS, open(f'{args.out_dir}/stats_time.json', 'w'), indent=1)
    print(json.dumps(STATS, indent=1))
