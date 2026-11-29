"""Step 2 of the evaluation plan: MIFNO_ND vs the original MIFNO, importance of the time index,
and fit against different moment tensors. All metrics are computed in physical units (m/s) on the
same raw test samples, whatever the model's own normalisation.

Tests (--tests):
  indist   full window, untransformed: relative L1, relative L1 of du/dt, PGV ratio, per-band errors,
           and the relative L1 per mechanism class (rake: strike-slip / normal / reverse; dip bins)
  time     windows T_w (samples at 0.02 s) x time-step factors k (dt = 0.02 k; k = 0.5 is compared on
           the stored samples). MIFNO_ND models are run natively (T_out, dt_hat); the original MIFNO and
           any model given with mode 'crop' predict the full 6.4 s window, which is then cut/resampled.
  moment   M -> alpha M (alpha = 0.01 ... 100, and -1: the reversed mechanism), truth alpha u (exact,
           linear elasticity); the 8 symmetries of the square (augment.py, exact); superposition
           consistency u(Ma + Mb) vs u(Ma) + u(Mb) (no truth needed, physics is linear)

usage: python eval_step2.py <dir_test> --dir_train <dir_train> \
           --model "nd:label=ckpt,arch" --model "vanilla:label=ckpt,arch" [--model "nd-crop:label=..."] \
           --tests indist time moment --n 500 --out step2.json
"""
import argparse, json, math
import numpy as np
import torch
import os
import h5py
from losses_nd import BandStats
from scaling import HEMEWS_DEFAULTS, compute_scales
from dataloaders import norm_constant_distance_Vs
from augment import d4_transform, ALL_D4
from nd_io import load_nd, load_vanilla, apply_stf
from mifno_nd_model import MIFNO_ND_3D

p = argparse.ArgumentParser()
p.add_argument('dir_test')
p.add_argument('--dir_train', required=True, help='folder with a_mean.npy / a_std.npy (original MIFNO inputs)')
p.add_argument('--model', action='append', required=True)
p.add_argument('--tests', nargs='+', default=['indist', 'time', 'moment'])
p.add_argument('--n', type=int, default=500)
p.add_argument('--first', type=int, default=29000, help='index of the first test sample')
p.add_argument('--windows', type=int, nargs='+', default=[128, 192, 256, 320])
p.add_argument('--steps', type=float, nargs='+', default=[0.5, 1, 2, 4])
p.add_argument('--bs', type=int, default=16)
p.add_argument('--out', default='step2.json')
p.add_argument('--dt', type=float, default=0.02, help='time step of the stored traces (s); SEM3D sets: 0.01')
p.add_argument('--crop_len', type=int, default=320, help="full window (stored samples) predicted by 'nd-crop' models")
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L, DT = 9600., args.dt

# ------------------------------------------------------------------ data (kept in memory)
S = []
for i in range(args.first, args.first + args.n):
    if not os.path.exists(f'{args.dir_test}/sample{i}.h5'):   # SEM3D sets: rejected samples leave gaps
        continue
    with h5py.File(f'{args.dir_test}/sample{i}.h5', 'r') as f:
        S.append(dict(a=f['a'][:].astype(np.float32), s=f['s'][:].astype(np.float64),
                      M=f['moment'][:].astype(np.float64), ang=f['angle'][:].astype(np.float64),
                      u=np.stack([f[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float32)))
print(f'{len(S)} test samples loaded', flush=True)
A_MEAN = np.load(args.dir_train + '/a_mean.npy')[:32, :32, :32]
A_STD = np.load(args.dir_train + '/a_std.npy')[:32, :32, :32]


def n_out(T_w, k):
    return int(round(T_w / k)) if k < 1 else len(range(0, T_w, int(k)))


def window(u, T_w, k):
    ''' truth (or a full-window prediction) on the window [0, T_w*0.02 s) with dt = 0.02 k (u: (..., T)) '''
    if k >= 1:
        return u[..., :T_w:int(k)]
    # finer step: Fourier interpolation (only used for full-window predictions of 'crop' models)
    return MIFNO_ND_3D.resample_time(torch.as_tensor(u[..., :T_w]), n_out(T_w, k)).numpy()


# ------------------------------------------------------------------ models
class ND:
    def __init__(self, ckpt, arch, crop=False):
        self.m, self.c_ref = load_nd(ckpt, arch, dev)
        self.crop = crop

    def __call__(self, batch, T_w=320, k=1):
        if self.crop:
            return window(self.native(batch, args.crop_len, 1), T_w, k)
        return self.native(batch, T_w, k)

    @torch.no_grad()
    def native(self, batch, T_w=320, k=1):
        meta = dict(HEMEWS_DEFAULTS, dt=DT * k)
        xs, ss, Us, cs, Ls, ds = [], [], [], [], [], []
        for b in batch:
            sc = compute_scales(b['a'], b['s'], b['M'], meta, c_ref=self.c_ref)
            xs.append(np.log(b['a'] / sc['V0'])[..., None])
            ss.append(np.concatenate([b['s'] / np.array([L, L, -L]), b['M'] / sc['M0']])[None])
            Us.append(sc['U']); cs.append(sc['cond']); Ls.append(sc['L_over_lam']); ds.append(sc['dt_hat'])
        t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
        out = apply_stf(self.m, self.m(t(xs), t(ss), t(cs), t(Ls), t(ds), T_out=n_out(T_w, k)), t(ds))
        return torch.stack([o[..., 0] for o in out], 1).cpu().numpy() * np.array(Us)[:, None, None, None, None]


def scalar_moment(M):
    ''' M0 = sqrt(sum_ij M_ij^2 / 2) for (Mxx, Myy, Mzz, Mxy, Mxz, Myz); every HEMEWS-3D event has M0 = 1 '''
    return float(np.sqrt((M[0] ** 2 + M[1] ** 2 + M[2] ** 2 + 2 * (M[3] ** 2 + M[4] ** 2 + M[5] ** 2)) / 2))


class Vanilla:
    ''' m0_rescale ('vanilla-m0'): the moment tensor is brought back to the training magnitude (M0 = 1) before the
    network and the output is multiplied by the event's M0, i.e. u(M) = M0 * net(M / M0) (linearity in the source) '''
    def __init__(self, ckpt, arch, m0_rescale=False):
        self.m, self.data = load_vanilla(ckpt, arch, dev)
        self.m0_rescale = m0_rescale

    @torch.no_grad()
    def __call__(self, batch, T_w=320, k=1):
        xs, ss, ns, gs = [], [], [], []
        for b in batch:
            g = scalar_moment(b['M']) if self.m0_rescale else 1.
            xs.append(((b['a'] - A_MEAN) / (4 * A_STD + 1e-6))[..., None])
            ss.append(np.concatenate([b['s'] / np.array([L, L, -L]), b['M'] / g])[None])
            ns.append(norm_constant_distance_Vs(b['s'], b['a']) if self.data['normalize traces'] else 1.)
            gs.append(g)
        t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
        out = self.m(t(xs), t(ss))
        u = torch.stack([o[..., 0] for o in out], 1).cpu().numpy() * (np.array(gs) / np.array(ns))[:, None, None, None, None]
        return window(u, T_w, k)


models = {}
for spec in args.model:
    kind, rest = spec.split(':', 1)
    label, paths = rest.split('=', 1)
    ckpt, arch = paths.split(',')
    models[label] = (Vanilla(ckpt, arch, m0_rescale=(kind == 'vanilla-m0')) if kind.startswith('vanilla')
                     else ND(ckpt, arch, crop=(kind == 'nd-crop')))
    print('loaded', label, kind, flush=True)


# ------------------------------------------------------------------ metrics
class Acc:
    ''' per-sample relative L1 (sum over E, N, Z, as the training loss), relative L1 of du/dt,
    log10 PGV ratio (per component), per-band errors '''
    def __init__(self, dt):
        self.l1, self.l1dt, self.pgv, self.pre = [], [], [], []
        self.bands = BandStats(dt=dt)

    def add(self, pred, true):
        for pr, tr in zip(pred, true):
            sc = np.abs(tr).mean(axis=(1, 2, 3), keepdims=True) + 1e-30
            self.l1.append(float((np.abs(pr - tr) / sc).mean(axis=(1, 2, 3)).sum()))
            dp, dt_ = np.diff(pr, axis=-1), np.diff(tr, axis=-1)
            self.l1dt.append(float((np.abs(dp - dt_) / (np.abs(dt_).mean(axis=(1, 2, 3), keepdims=True) + 1e-30)).mean(axis=(1, 2, 3)).sum()))
            self.pgv.append(np.log10(np.abs(pr).max(axis=(1, 2, 3)) / np.abs(tr).max(axis=(1, 2, 3))).tolist())
            # precursor energy: predicted energy more than 10 samples before the true first arrival of each
            # receiver (first time |u| > 5 % of its max), as a fraction of the predicted energy
            amp = np.sqrt((tr ** 2).sum(0))
            ta = (amp > 0.05 * amp.max(-1, keepdims=True)).argmax(-1)
            before = np.arange(tr.shape[-1])[None, None, :] < (ta[..., None] - 10)
            e = (pr ** 2).sum(0)
            self.pre.append(float((e * before).sum() / (e.sum() + 1e-30)))
        tp = lambda x: tuple(torch.as_tensor(x[:, c, ..., None]) for c in range(3))
        self.bands.update(tp(pred), tp(true))

    def result(self, per_sample=False):
        pgv = np.array(self.pgv)
        r = dict(rel_L1=float(np.mean(self.l1)), rel_L1_median=float(np.median(self.l1)),
                 rel_L1_dt=float(np.mean(self.l1dt)), log10_pgv_ratio_median=float(np.median(pgv)),
                 log10_pgv_ratio_abs_median=float(np.median(np.abs(pgv))),
                 precursor_energy_fraction=float(np.mean(self.pre)), **self.bands.result())
        if per_sample:
            r['per_sample_rel_L1'] = self.l1
        return r


def batches():
    for i in range(0, len(S), args.bs):
        yield S[i:i + args.bs]


def evaluate(model, transform=lambda b: (b, b['u']), T_w=320, k=1, per_sample=False):
    acc = Acc(DT * max(k, 1))   # k < 1 is compared on the stored samples
    for chunk in batches():
        tb = [transform(b) for b in chunk]
        inp = [x[0] for x in tb]
        true = np.stack([window(x[1], T_w, k) if k >= 1 else x[1][..., :T_w] for x in tb])
        pred = model(inp, T_w, k)
        if k < 1:
            pred = pred[..., ::int(round(1 / k))]     # compare on the stored samples
        acc.add(pred, true)
    return acc.result(per_sample)


results = {'n': len(S), 'first': args.first, 'models': list(models)}

if 'indist' in args.tests:
    rake = np.array([((b['ang'][2] + 180) % 360) - 180 for b in S])
    dip = np.array([b['ang'][1] for b in S])
    cls = np.where((np.abs(rake) <= 30) | (np.abs(rake) >= 150), 'strike-slip', np.where(rake > 0, 'reverse', 'normal'))
    dbin = np.digitize(dip, [30, 60])
    results['indist'] = {}
    for lab, m in models.items():
        r = evaluate(m, per_sample=True)
        l1 = np.array(r.pop('per_sample_rel_L1'))
        r['by_mechanism'] = {c: dict(n=int((cls == c).sum()), rel_L1=float(l1[cls == c].mean())) for c in ('strike-slip', 'normal', 'reverse')}
        r['by_dip'] = {f'{lo}-{hi}': dict(n=int((dbin == j).sum()), rel_L1=float(l1[dbin == j].mean()))
                       for j, (lo, hi) in enumerate(((0, 30), (30, 60), (60, 90))) if (dbin == j).any()}
        results['indist'][lab] = r
        print('indist', lab, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, r['by_mechanism'], flush=True)

if 'time' in args.tests:
    results['time'] = {}
    for lab, m in models.items():
        results['time'][lab] = {}
        for T_w in args.windows:
            for k in args.steps:
                r = evaluate(m, T_w=T_w, k=k)
                results['time'][lab][f'{T_w}|{k:g}'] = r
                print(f'time {lab} T_w={T_w} k={k:g}: rel L1 {r["rel_L1"]:.3f}  band ratio {np.round(r["energy_ratio"], 2).tolist()}', flush=True)

if 'moment' in args.tests:
    results['moment'] = {}
    rng = np.random.default_rng(0)
    partner = rng.permutation(len(S))
    for lab, m in models.items():
        R = {}
        for alpha in (0.01, 0.1, 1., 10., 100., -1.):
            r = evaluate(m, transform=lambda b, a=alpha: (dict(b, M=a * b['M']), a * b['u']))
            R[f'scale {alpha:g}'] = {k: r[k] for k in ('rel_L1', 'log10_pgv_ratio_median', 'log10_pgv_ratio_abs_median')}
        for g in ALL_D4:
            def tf(b, g=g):
                a2, s2, M2, e, n, z = d4_transform(b['a'], b['s'], b['M'], *b['u'], *g)
                return dict(b, a=a2, s=s2, M=M2), np.stack([e, n, z])
            r = evaluate(m, transform=tf)
            name = '+'.join(x for x, on in zip(('mirrorE', 'mirrorN', 'swapEN'), g) if on) or 'identity'
            R['D4 ' + name] = {'rel_L1': r['rel_L1']}
        # superposition: same geology and position, mechanisms Ma (own) and Mb (another sample's)
        err_sup, err_supn, err_odd = [], [], []
        for i0 in range(0, len(S), args.bs):
            chunk = S[i0:i0 + args.bs]
            Mb = [S[partner[i0 + j]]['M'] for j in range(len(chunk))]
            ua = m(chunk); ub = m([dict(b, M=mb) for b, mb in zip(chunk, Mb)])
            uab = m([dict(b, M=b['M'] + mb) for b, mb in zip(chunk, Mb)])
            uneg = m([dict(b, M=-b['M']) for b in chunk])
            # same, with the sum rescaled to the norm of Ma (moment amplitude kept in the training range)
            c = [np.linalg.norm(b['M']) / np.linalg.norm(b['M'] + mb) for b, mb in zip(chunk, Mb)]
            uabn = m([dict(b, M=cj * (b['M'] + mb)) for b, mb, cj in zip(chunk, Mb, c)])
            for j in range(len(chunk)):
                err_sup.append(np.abs(uab[j] - ua[j] - ub[j]).sum() / np.abs(uab[j]).sum())
                err_supn.append(np.abs(uabn[j] - c[j] * (ua[j] + ub[j])).sum() / np.abs(uabn[j]).sum())
                err_odd.append(np.abs(uneg[j] + ua[j]).sum() / np.abs(ua[j]).sum())
        R['superposition_error'] = float(np.mean(err_sup))
        R['superposition_error_normed'] = float(np.mean(err_supn))
        R['odd_symmetry_error'] = float(np.mean(err_odd))
        results['moment'][lab] = R
        print('moment', lab, json.dumps({k: (round(v['rel_L1'], 3) if isinstance(v, dict) else round(v, 3)) for k, v in R.items()}), flush=True)

json.dump(results, open(args.out, 'w'), indent=1)
print('saved', args.out)
