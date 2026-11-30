"""Compute c_ref for MIFNO_ND: the constant that makes the median over training samples of
mean|u| / U equal to 1, with U = M0 fmax / (rho Vs_src^1.5 V0^1.5 R) (scaling.py).

Also reports the log-amplitude spread before/after scaling, and against the former
MIFNO factor 1e-8 Vs_src^2 R.

usage: python compute_scale_stats.py <dir_data_train> [--n 3000] [--out scale_stats.npz]
"""
import argparse, glob, os
import numpy as np
import h5py
from scaling import read_meta, compute_scales, compute_scales_force, model_inputs

p = argparse.ArgumentParser()
p.add_argument('dir_data', nargs='+')
p.add_argument('--n', type=int, default=3000)
p.add_argument('--out', default='scale_stats.npz')
p.add_argument('--force', action='store_true', help='point-force samples: c_ref_F of scaling.compute_scales_force')
p.add_argument('--fixed', action='store_true', help='fixed (vanilla-twin) scales of scaling.model_inputs')
args = p.parse_args()

files = []
for d in args.dir_data:
    files += sorted(glob.glob(os.path.join(d, 'sample*.h5')))
rng = np.random.default_rng(0)
files = list(rng.choice(files, size=min(args.n, len(files)), replace=False))

amp, U, old = [], [], []
for fn in files:
    with h5py.File(fn, 'r') as f:
        meta = read_meta(f)
        a = f['a'][:]
        s = f['s'][:].astype(np.float64)
        m = f['moment'][:].astype(np.float64)
        u = np.stack([f[k][:] for k in ('uE', 'uN', 'uZ')])
    if args.force:
        with h5py.File(fn, 'r') as f:
            F0, fdir = float(f.attrs['force_amplitude']), f['force'][:]
        sc = compute_scales_force(a, s, F0, meta, c_ref_F=1.0)
        if args.fixed:
            sc['U'] = float(model_inputs(a, s, meta, force_amp=F0, force=fdir, fixed=True, source_basis=True)['U'])
    else:
        sc = compute_scales(a, s, m, meta, c_ref=1.0)
        if args.fixed:
            sc['U'] = float(model_inputs(a, s, meta, moment=m, fixed=True)['U'])
    amp.append(np.abs(u).mean())
    U.append(sc['U'])
    old.append(1e-8 * sc['Vsrc'] ** 2 * np.sqrt((1e-3 * s[2]) ** 2 + (1e-3 * meta['Lx'] / 4) ** 2))

amp, U, old = map(np.array, (amp, U, old))
c_ref = float(np.median(amp / U))
print(f'{len(files)} samples')
print(f'c_ref = {c_ref:.6e}')
print(f'std log mean|u|          (raw)        = {np.log(amp).std():.3f}')
print(f'std log mean|u|/U        (MIFNO_ND)   = {np.log(amp / U).std():.3f}')
print(f'std log mean|u|*old_cst  (MIFNO)      = {np.log(amp * old).std():.3f}')
q = np.quantile(amp / U / c_ref, [0.01, 0.5, 0.99])
print(f'mean|u_hat| quantiles 1/50/99 % = {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}')
np.savez(args.out, c_ref=c_ref, n=len(files))
print(f'saved {args.out}')
