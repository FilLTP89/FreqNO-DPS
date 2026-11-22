"""Role of the amplitude normalisation in MIFNO (original and MIFNO_ND).

Part A (data only): how large the traces are in each normalisation, compared with the eps = 1e-2 of the
original metric (evaluate_metrics.py: |p - u| / (|u| + 1e-2), pointwise, in units u * 1e-8 Vs_src^2 R);
dynamic range across receivers within one event and how much of it the geometric spreading 1/r explains;
which receivers the training loss (relative L1 with one scale per sample) actually weights; and how the
metric / losses react to known amplitude errors (weak receivers halved, strong receivers -5 %).

Part B (models): per-receiver amplitude bias log10(PGV_pred / PGV_true), relative L1 of the trace and
zero-lag correlation, binned by the receiver's PGV relative to the strongest receiver of its event.

usage: python analyze_norm.py <dir_test> --c_ref_arch <ND arch json> [--model "nd:label=ckpt,arch" ...]
"""
import argparse, json
import numpy as np
import torch
import h5py
from scaling import HEMEWS_DEFAULTS, compute_scales
from dataloaders import norm_constant_distance_Vs
from nd_io import load_nd, load_vanilla

p = argparse.ArgumentParser()
p.add_argument('dir_test')
p.add_argument('--dir_train', default=None)
p.add_argument('--c_ref_arch', required=True)
p.add_argument('--model', action='append', default=[])
p.add_argument('--n', type=int, default=1000)
p.add_argument('--first', type=int, default=29000)
p.add_argument('--bs', type=int, default=16)
p.add_argument('--out', default='norm_analysis.json')
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L, DT, EPS = 9600., 0.02, 1e-2
C_REF = json.load(open(args.c_ref_arch))['scaling']['c_ref']
XR = (np.arange(32) + 0.5) * L / 32                       # receiver coordinates (symmetric in [0, L])

S = []
for i in range(args.first, args.first + args.n):
    with h5py.File(f'{args.dir_test}/sample{i}.h5', 'r') as f:
        S.append(dict(a=f['a'][:].astype(np.float32), s=f['s'][:].astype(np.float64),
                      M=f['moment'][:].astype(np.float64),
                      u=np.stack([f[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)))
print(f'{len(S)} samples', flush=True)


def pct(x, q=(5, 25, 50, 75, 95)):
    return {f'p{k}': float(v) for k, v in zip(q, np.percentile(x, q))}


def receiver_geom(b):
    s = b['s']   # traces are [N index (y), E index (x), t]
    return np.sqrt((XR[None, :] - s[0]) ** 2 + (XR[:, None] - s[1]) ** 2 + s[2] ** 2)


def rmae_eps(pr, tr, eps=EPS):
    ''' original metric (evaluate_metrics.py), units of the traces given '''
    base = np.abs(tr) + eps
    return float((np.abs(pr - tr) / base).mean(-1).mean())


def rel_global(pr, tr):
    ''' training loss of MIFNO / MIFNO_ND (sum over components, one scale per sample and component) '''
    return float(sum((np.abs(pc - tc) / (np.abs(tc).mean() + 1e-30)).mean() for pc, tc in zip(pr, tr)))


def rel_trace(pr, tr, floor=1e-3):
    ''' relative L1 per receiver (scale = mean |u| of the receiver, all components), floored '''
    sc = np.abs(tr).mean(axis=(0, 3))
    sc = np.maximum(sc, floor * sc.max())
    return float((np.abs(pr - tr).mean(axis=(0, 3)) / sc).mean())


# ======================================================================== Part A
hist_edges = np.linspace(-12, 4, 161)
hist = {k: np.zeros(160) for k in ('vanilla', 'nd')}
below = {k: [0, 0, 0.] for k in ('vanilla', 'nd')}       # points < eps, points, energy share < eps
trace_pgv = {'vanilla': [], 'nd': []}
smean = {'raw': [], 'vanilla': [], 'nd': []}
dyn, std_raw, std_r, std_fit, slope, top10, neff = [], [], [], [], [], [], []
pert = {k: {m: [] for m in ('rmae_eps1e-2', 'rmae_eps_rel', 'rel_global', 'rel_trace')}
        for k in ('weak_half_x0.5', 'strong_10pct_x0.95', 'all_x0.9')}
for b in S:
    u = b['u']
    nc = norm_constant_distance_Vs(b['s'], b['a'])
    U = compute_scales(b['a'], b['s'], b['M'], HEMEWS_DEFAULTS, c_ref=C_REF)['U']
    for k, v in (('vanilla', u * nc), ('nd', u / U)):
        av = np.abs(v).ravel()
        h, _ = np.histogram(np.log10(av + 1e-30), hist_edges)
        hist[k] += h
        m = av < EPS
        below[k][0] += int(m.sum()); below[k][1] += av.size; below[k][2] += float((av[m] ** 2).sum() / (av ** 2).sum())
        trace_pgv[k] += np.abs(v).max(-1).ravel().tolist()
        smean[k].append(float(np.abs(v).mean()))
    smean['raw'].append(float(np.abs(u).mean()))

    pgv = np.sqrt((u ** 2).sum(0)).max(-1)                # (N, E) vector PGV per receiver
    r = receiver_geom(b)
    lp, lr = np.log10(pgv), np.log10(r)
    dyn += np.log10(pgv / pgv.max()).ravel().tolist()
    std_raw.append(float(lp.std()))
    std_r.append(float((lp + lr).std()))                  # after removing 1/r
    A = np.stack([lr.ravel(), np.ones(lr.size)], 1)
    coef, *_ = np.linalg.lstsq(A, lp.ravel(), rcond=None)
    slope.append(float(coef[0])); std_fit.append(float((lp.ravel() - A @ coef).std()))
    w = np.abs(u).mean(axis=(0, 3)).ravel()               # weight of each receiver in rel_global for a uniform relative error
    ws = np.sort(w)[::-1]
    top10.append(float(ws[:len(ws) // 10].sum() / ws.sum()))
    neff.append(float(w.sum() ** 2 / (w ** 2).sum() / w.size))

    # metric / loss response to known amplitude errors (vanilla units for the eps metric)
    weak = pgv < np.median(pgv)
    strong = pgv >= np.percentile(pgv, 90)
    v = u * nc
    for name, fac in (('weak_half_x0.5', np.where(weak, 0.5, 1.)), ('strong_10pct_x0.95', np.where(strong, 0.95, 1.)),
                      ('all_x0.9', np.full(pgv.shape, 0.9))):
        pv = v * fac[None, :, :, None]
        pert[name]['rmae_eps1e-2'].append(rmae_eps(pv, v))
        pert[name]['rmae_eps_rel'].append(rmae_eps(pv, v, eps=1e-2 * np.abs(v).max()))
        pert[name]['rel_global'].append(rel_global(pv, v))
        pert[name]['rel_trace'].append(rel_trace(pv, v))

res = {'A': {
    'abs_u_log10_percentiles': {k: {q: float(hist_edges[np.searchsorted(np.cumsum(hist[k]) / hist[k].sum(), q / 100)])
                                    for q in (5, 25, 50, 75, 95, 99)} for k in hist},
    'fraction_points_below_eps': {k: below[k][0] / below[k][1] for k in below},
    'energy_share_below_eps': {k: below[k][2] / len(S) for k in below},
    'trace_pgv': {k: dict(pct(np.array(trace_pgv[k])), frac_below_eps=float(np.mean(np.array(trace_pgv[k]) < EPS)),
                          frac_below_10eps=float(np.mean(np.array(trace_pgv[k]) < 10 * EPS))) for k in trace_pgv},
    'sample_mean_abs_u': {k: dict(pct(np.array(v)), log10_std=float(np.log10(v).std())) for k, v in smean.items()},
    'receiver_log10_pgv_over_event_max': pct(np.array(dyn)),
    'within_event_log10_pgv_std': {'raw': float(np.mean(std_raw)), 'after_1_over_r': float(np.mean(std_r)),
                                   'after_fitted_power_law': float(np.mean(std_fit)), 'fitted_slope': pct(np.array(slope))},
    'rel_global_weight_top10pct_receivers': pct(np.array(top10)),
    'rel_global_effective_receiver_fraction': pct(np.array(neff)),
    'perturbations': {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in pert.items()},
}}
print(json.dumps(res['A'], indent=1), flush=True)


# ======================================================================== Part B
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


BINS = [0., 0.01, 0.03, 0.1, 0.3, 1.0001]                 # receiver PGV / event max PGV
RBINS = [0., 3000., 5000., 7000., 9000., 1e9]             # hypocentral distance (m)
res['B'] = {}
for spec in args.model:
    kind, rest = spec.split(':', 1)
    label, paths = rest.split('=', 1)
    model = Vanilla(*paths.split(',')) if kind == 'vanilla' else ND(*paths.split(','))
    rel, rr, lr, l1, cc, er, rm_eps, rm_rel, rg, rt = [], [], [], [], [], [], [], [], [], []
    for i0 in range(0, len(S), args.bs):
        batch = S[i0:i0 + args.bs]
        P = model(batch)
        for b, pr in zip(batch, P):
            tr = b['u']
            pt = np.sqrt((tr ** 2).sum(0)).max(-1); pp = np.sqrt((pr ** 2).sum(0)).max(-1)
            rel += (pt / pt.max()).ravel().tolist(); rr += receiver_geom(b).ravel().tolist()
            lr += np.log10(pp / pt).ravel().tolist()
            l1 += (np.abs(pr - tr).mean(axis=(0, 3)) / np.abs(tr).mean(axis=(0, 3))).ravel().tolist()
            cc += ((pr * tr).sum(axis=(0, 3)) / np.sqrt((pr ** 2).sum(axis=(0, 3)) * (tr ** 2).sum(axis=(0, 3)))).ravel().tolist()
            er += np.log10((pr ** 2).sum(axis=(0, 3)) / (tr ** 2).sum(axis=(0, 3))).ravel().tolist()
            nc = norm_constant_distance_Vs(b['s'], b['a'])
            rm_eps.append(rmae_eps(pr * nc, tr * nc)); rm_rel.append(rmae_eps(pr * nc, tr * nc, eps=1e-2 * np.abs(tr * nc).max()))
            rg.append(rel_global(pr, tr)); rt.append(rel_trace(pr, tr))
    rel, rr, lr, l1, cc, er = map(np.array, (rel, rr, lr, l1, cc, er))
    out = {'global': {'rmae_eps1e-2': float(np.mean(rm_eps)), 'rmae_eps_rel': float(np.mean(rm_rel)),
                      'rel_global': float(np.mean(rg)), 'rel_trace': float(np.mean(rt))}}
    for key, x, edges in (('by_rel_pgv', rel, BINS), ('by_distance', rr, RBINS)):
        out[key] = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum() == 0:
                continue
            out[key].append(dict(bin=[lo, hi], n=int(m.sum()), frac=float(m.mean()),
                                 log10_pgv_ratio_median=float(np.median(lr[m])), log10_pgv_ratio_mean=float(lr[m].mean()),
                                 abs_log10_pgv_ratio_mean=float(np.abs(lr[m]).mean()),
                                 log10_energy_ratio_median=float(np.median(er[m])),
                                 trace_rel_l1_median=float(np.median(l1[m])), corr_median=float(np.median(cc[m]))))
    res['B'][label] = out
    print(label, json.dumps(out, indent=1), flush=True)

json.dump(res, open(args.out, 'w'), indent=1)
print('saved', args.out)
