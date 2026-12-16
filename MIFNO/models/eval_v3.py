"""Evaluation of MIFNO v3 models against SEM3D (every reference is a SEM3D simulation).

    python eval_v3.py --model LABEL=ckpt,arch [...] --tests point force rise moment dt fwi --out RESULTS.json

Tests
  point   moment-tensor test set (campaign v3, sharp; --point_dir): relative L1 (sum over E, N, Z) on 10 s, per 2.5 s
          window and per frequency band (0-1, 1-2, 2-3, 3-5 Hz), log10 PGV ratio
  force   surface-force test set (--force_dir), same metrics (needs a model with source_basis / 9 Green heads)
  rise    other rise times by linear convolution of the predicted Green's function (v3 output layer, no division)
          against SEM3D runs at each rise time (--rise_dir, pilot_stf.slurm files rise<ms>_<row>.h5)
  moment  M0 x 0.01 ... x 100 and sign flip (truth scaled), superposition of two mechanisms at one position
  dt      exactness of the time axis: the same prediction at 100 Hz decimated vs 50 Hz (spectral head)
  fwi     FWI acquisition set (--fwi_dir): 10 geologies x 25 vertical surface forces, error per geology and per source
All models go through scaling.model_inputs (ND or fixed "vanilla twin" scales from the architecture file) and
nd_io.apply_stf (v3 Green's-function output convolved with the requested source time function).
"""
import argparse, glob, json, os, re
import numpy as np
import h5py
import torch
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf

STF_DIR = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf'
p = argparse.ArgumentParser()
p.add_argument('--model', action='append', required=True, help='LABEL=ckpt,arch')
p.add_argument('--tests', nargs='+', default=['point', 'force', 'rise', 'moment', 'dt', 'fwi'])
p.add_argument('--point_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_sharp/test'))
p.add_argument('--force_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_force/test'))
p.add_argument('--rise_dir', default=os.path.expandvars('$SCRATCH/SEM3D_rise_test'))
p.add_argument('--fwi_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_force/fwi'))
p.add_argument('--n', type=int, default=1000)
p.add_argument('--bs', type=int, default=8)
p.add_argument('--out', required=True)
p.add_argument('--level', type=int, default=32, help='geology resolution given to the model (n^3, n = 32 r): MLMC pilot,\n'
               'needs a model with geo levels and --levels_dir; scales and targets stay those of the 32^3 sample')
p.add_argument('--levels_dir', default='', help='export_levels.py outputs for --point_dir (same file names); when set,\n'
               'only samples that have a levels file are used, at every --level, so levels compare on one set')
p.add_argument('--interp', action='store_true', help='with --level n: trilinear interpolation of the 32^3 array onto\n'
               'the n^3 nodes instead of the exported field (same function, finer sampling: the discretisation control)')
p.add_argument('--per_sample', action='store_true', help='also store every per-sample metric (paired comparisons)')
args = p.parse_args()
assert args.level == 32 or args.tests == ['point'], '--level applies to the point test only'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DT, N_OUT = 0.02, 500                     # 50 Hz, 10 s
STF_TRAIN = f'{STF_DIR}/ramp_rise130ms.txt'
BANDS = [(0, 1), (1, 2), (2, 3), (3, 5)]


def load_sample(path, decim=2):
    with h5py.File(path, 'r') as h:
        d = dict(path=path, meta=read_meta(h), a=h['a'][:].astype(np.float32), s=h['s'][:].astype(np.float64),
                 M=h['moment'][:].astype(np.float64),
                 u=np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::decim][..., :N_OUT * 2 // decim])
        if 'force' in h.keys():
            d['F'] = h['force'][:].astype(np.float64); d['F0'] = float(h.attrs['force_amplitude'])
    d['meta']['dt'] = DT
    if args.level != 32 and args.interp:
        from scipy.interpolate import RegularGridInterpolator
        L, n = d['meta']['Lx'], args.level
        x32 = np.arange(32) * L / 32
        x = np.minimum(np.arange(n) * L / n, x32[-1])          # nodes beyond the last 32-node: constant
        X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
        d['a_lvl'] = RegularGridInterpolator((x32, x32, x32), d['a'].astype(np.float64))(
            np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)).reshape(n, n, n)
    elif args.level != 32:
        with h5py.File(os.path.join(args.levels_dir, os.path.basename(path)), 'r') as h:
            d['a_lvl'] = h[f'a{args.level}'][:].astype(np.float64)
    return d


class Model:
    def __init__(self, spec):
        ''' LABEL=ckpt,arch for a plain MIFNO_ND, or LABEL=s2ckpt,s2arch,s1ckpt,s1arch for a Step 4 bundle
        (v3_stage2.Stage2Green): same call signature, so every test below is unchanged. '''
        self.label, paths = spec.split('=', 1)
        parts = paths.split(',')
        if len(parts) == 4:
            from v3_stage2 import Stage2Green, build_stage2
            s2ck, s2ar, s1ck, s1ar = parts
            s1, self.c_ref = load_nd(s1ck, s1ar, dev)
            b = json.load(open(s2ar)).get('stage2', {})
            s2, _ = build_stage2(s2ar)            # the stage-2 json already holds its own (256-tail) architecture
            net = Stage2Green(s1, s2.to(dev), basis_slice=tuple(b.get('basis_slice', (6, 9))),
                              inject_at=b.get('inject_at'), skip_at=b.get('skip_at'), zero_init=False)
            miss, unexp = net.load_state_dict(torch.load(s2ck, map_location=dev), strict=False)
            bad = [k for k in miss if not k.startswith('stage1.')]
            assert not unexp and not bad, f'stage-2 checkpoint does not match: missing {bad}, unexpected {unexp}'
            for k in ('stf_layer', 'fmax_hz', 'fixed_scales', 'source_basis'):
                setattr(net, k, getattr(s1, k))
            self.m = net.to(dev).eval()
            A = json.load(open(s1ar))
        else:
            ckpt, arch = parts
            self.m, self.c_ref = load_nd(ckpt, arch, dev)
            A = json.load(open(arch))
        self.c_ref_F = float(A['scaling'].get('c_ref_F') or 1.0)
        self.T_native = int(A['architecture']['list D3'][-1])

    @torch.no_grad()
    def predict(self, samples, stf=None, T_out=None, dt=DT):
        T_out = T_out or N_OUT
        out = []
        for i0 in range(0, len(samples), args.bs):
            mis = []
            for b in samples[i0:i0 + args.bs]:
                meta = dict(b['meta'], dt=dt)
                mis.append(model_inputs(b['a'], b['s'], meta, moment=b.get('M'), force_amp=b.get('F0'), force=b.get('F'),
                                        c_ref=self.c_ref, c_ref_F=self.c_ref_F, fixed=self.m.fixed_scales,
                                        source_basis=self.m.source_basis))
            for mi, b in zip(mis, samples[i0:i0 + args.bs]):
                if 'a_lvl' in b:       # same V0 (from the 32^3 array): log(a_n / V0)
                    logV0 = float(np.log(b['a'][0, 0, 0]) - mi['a_in'][0, 0, 0, 0])
                    mi['a_in'] = (np.log(b['a_lvl']) - logV0)[..., None].astype(np.float32)
            t = lambda k: torch.as_tensor(np.stack([mi[k] for mi in mis]), dtype=torch.float32, device=dev)
            dt_hat = t('dt_hat')
            o = self.m(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), dt_hat, T_out=T_out)
            o = apply_stf(self.m, o, dt_hat, stf or STF_TRAIN)
            U = np.array([mi['U'] for mi in mis], dtype=np.float64)
            out.append(torch.stack([x[..., 0] for x in o], 1).cpu().numpy().astype(np.float64) * U[:, None, None, None, None])
        return np.concatenate(out)


def rl1(x, t, sl=slice(None)):
    return float(sum(np.abs(x[c][..., sl] - t[c][..., sl]).sum() / max(np.abs(t[c][..., sl]).sum(), 1e-30) for c in range(3)))


def band(u, lo, hi):
    U = np.fft.rfft(u, axis=-1); f = np.fft.rfftfreq(u.shape[-1], DT); U[..., (f < lo) | (f >= hi)] = 0
    return np.fft.irfft(U, n=u.shape[-1], axis=-1)


def metrics(preds, samples):
    R = dict(rel_L1=[], **{f'win {w}-{w + 2.5}': [] for w in (0, 2.5, 5, 7.5)}, **{f'band {lo}-{hi} Hz': [] for lo, hi in BANDS},
             log10_pgv_ratio=[])
    for x, b in zip(preds, samples):
        t = b['u']
        R['rel_L1'].append(rl1(x, t))
        for w in (0, 2.5, 5, 7.5):
            R[f'win {w}-{w + 2.5}'].append(rl1(x, t, slice(int(w / DT), int((w + 2.5) / DT))))
        for lo, hi in BANDS:
            R[f'band {lo}-{hi} Hz'].append(rl1(band(x, lo, hi), band(t, lo, hi)))
        R['log10_pgv_ratio'].append(float(np.log10(np.abs(x).max() / np.abs(t).max())))
    out = {k: float(np.mean(v)) for k, v in R.items()}
    out['log10_pgv_ratio_abs_median'] = float(np.median(np.abs(R['log10_pgv_ratio'])))
    out['n'] = len(samples)
    if args.per_sample:
        out['per_sample'] = R
    return out


models = [Model(s) for s in args.model]
results = {'models': [m.label for m in models]}

if 'point' in args.tests:
    PF = sorted(glob.glob(f'{args.point_dir}/sample*.h5'))
    if args.levels_dir:
        PF = [f for f in PF if os.path.exists(os.path.join(args.levels_dir, os.path.basename(f)))]
    S = [load_sample(f) for f in PF[:args.n]]
    results['point'] = {m.label: metrics(m.predict(S), S) for m in models}
    results['point_files'] = [os.path.basename(b['path']) for b in S]
    results['level'] = args.level
    print('point', json.dumps(results['point'], indent=1), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)

if 'force' in args.tests:
    S = [load_sample(f) for f in sorted(glob.glob(f'{args.force_dir}/sample*.h5'))[:args.n]]
    results['force'] = {m.label: metrics(m.predict(S), S) for m in models if m.m.source_basis}
    print('force', json.dumps(results['force'], indent=1), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)

if 'rise' in args.tests:
    rises = [1000, 560, 280, 130]
    rows = sorted({int(re.search(r'_(\d+)\.h5$', f).group(1)) for f in glob.glob(f'{args.rise_dir}/rise130_*.h5')})
    rows = [r for r in rows if all(os.path.exists(f'{args.rise_dir}/rise{q}_{r}.h5') for q in rises)]
    results['rise'] = {}
    for m in models:
        R = {}
        for q in rises:
            S = [load_sample(f'{args.rise_dir}/rise{q}_{r}.h5') for r in rows]
            R[f'{q / 1000:g} s'] = metrics(m.predict(S, stf=f'{STF_DIR}/ramp_rise{q}ms.txt'), S)
        results['rise'][m.label] = R
    print('rise', json.dumps({m: {k: round(v['rel_L1'], 3) for k, v in R.items()} for m, R in results['rise'].items()}), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)

if 'moment' in args.tests:
    S = [load_sample(f) for f in sorted(glob.glob(f'{args.point_dir}/sample*.h5'))[:min(args.n, 300)]]
    results['moment'] = {}
    for m in models:
        R = {}
        for al in (0.01, 0.1, 1.0, 10.0, 100.0, -1.0):
            Sa = [dict(b, M=al * b['M'], u=al * b['u']) for b in S]
            R[f'scale {al:g}'] = metrics(m.predict(Sa), Sa)['rel_L1']
        rng = np.random.default_rng(0); part = rng.permutation(len(S))
        Sb = [dict(b, M=S[part[i]]['M']) for i, b in enumerate(S)]; Sab = [dict(b, M=b['M'] + S[part[i]]['M']) for i, b in enumerate(S)]
        ua, ub, uab = m.predict(S), m.predict(Sb), m.predict(Sab)
        R['superposition_error'] = float(np.mean([np.abs(uab[i] - ua[i] - ub[i]).sum() / np.abs(uab[i]).sum() for i in range(len(S))]))
        results['moment'][m.label] = R
    print('moment', json.dumps(results['moment']), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)

if 'dt' in args.tests:
    S = [load_sample(f, decim=1) for f in sorted(glob.glob(f'{args.point_dir}/sample*.h5'))[:16]]
    results['dt'] = {}
    for m in models:
        u100 = m.predict(S, T_out=2 * N_OUT, dt=DT / 2)
        u50 = m.predict(S)
        results['dt'][m.label] = dict(max_rel_diff_decimated=float(np.abs(u100[..., ::2] - u50).max() / np.abs(u50).max()),
                                      rel_L1_vs_sem3d_100Hz=float(np.mean([rl1(x, b['u'][..., :2 * N_OUT]) for x, b in zip(u100, S)])))
    print('dt', json.dumps(results['dt']), flush=True)
    json.dump(results, open(args.out, 'w'), indent=1)

if 'fwi' in args.tests:
    files = sorted(glob.glob(f'{args.fwi_dir}/acq_*.h5'))
    S = [load_sample(f) for f in files]
    results['fwi'] = {}
    for m in models:
        if not m.m.source_basis:
            continue
        P = m.predict(S); per = [rl1(x, b['u']) for x, b in zip(P, S)]
        geo = {}
        for f, e in zip(files, per):
            geo.setdefault(re.search(r'acq_(\d+)_', f).group(1), []).append(e)
        results['fwi'][m.label] = dict(rel_L1=float(np.mean(per)), per_geology={k: float(np.mean(v)) for k, v in geo.items()})
    print('fwi', json.dumps(results['fwi']), flush=True)

json.dump(results, open(args.out, 'w'), indent=1)
print('saved', args.out)
