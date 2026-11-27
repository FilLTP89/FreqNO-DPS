#!/usr/bin/env python3
"""Rise-time pilot (pilot_stf.slurm): numerical accuracy and signal content per source time function.

    python analyze_stf_pilot.py $SCRATCH/SEM3D_pilot_stf --rows 129000 129001 129002 129003 --rises 560 280 130

For each rise time: relative L1 between the 5-GLL (production) and 7-GLL (reference) runs on the same mesh, per
time window and per frequency band (dispersion error of the production resolution); energy fraction above 2.5 Hz;
energy fraction after 8 s and 10 s; peak velocity relative to the database rise time (0.56 s).
"""
import argparse, os
import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('--rows', type=int, nargs='+', required=True)
ap.add_argument('--rises', type=int, nargs='+', default=[560, 280, 130])
a = ap.parse_args()


def load(tag, r):
    p = f'{a.dir}/{tag}_{r}.h5'
    if not os.path.exists(p):
        p = f'{a.dir}/rejected/{tag}_{r}.h5'
        if not os.path.exists(p):
            return None, None
    with h5py.File(p, 'r') as f:
        return np.stack([f[c][:].astype(np.float64) for c in ('uE', 'uN', 'uZ')]), dict(f.attrs)


def rel_l1(x, ref, sl):
    return float(sum(np.abs(x[c][..., sl] - ref[c][..., sl]).sum() / np.abs(ref[c][..., sl]).sum() for c in range(3)))


def band(u, lo, hi, dt):
    U = np.fft.rfft(u, axis=-1); f = np.fft.rfftfreq(u.shape[-1], dt)
    U[..., (f < lo) | (f >= hi)] = 0
    return np.fft.irfft(U, n=u.shape[-1], axis=-1)


rows = {}
for rise in a.rises:
    acc = dict(l1_0_64=[], l1_64_128=[], l1_lo=[], l1_hi=[], hf=[], hf5=[], late8=[], late10=[], pgv=[], qc=[])
    for r in a.rows:
        g5, at5 = load(f'rise{rise}_g5', r); g7, at7 = load(f'rise{rise}_g7', r)
        if g5 is None or g7 is None:
            print(f'rise {rise} ms row {r}: missing'); continue
        dt = float(at5['dt']); t = np.arange(g5.shape[-1]) * dt
        acc['l1_0_64'].append(rel_l1(g5, g7, slice(0, int(6.4 / dt))))
        acc['l1_64_128'].append(rel_l1(g5, g7, slice(int(6.4 / dt), None)))
        acc['l1_lo'].append(rel_l1(band(g5, 0, 2.5, dt), band(g7, 0, 2.5, dt), slice(None)))
        acc['l1_hi'].append(rel_l1(band(g5, 2.5, 6, dt), band(g7, 2.5, 6, dt), slice(None)))
        e = (g7 ** 2).sum(); eh = (band(g7, 2.5, 50, dt) ** 2).sum(); acc['hf'].append(eh / e)
        acc['hf5'].append((band(g7, 5, 50, dt) ** 2).sum() / e)
        et = (g7 ** 2).sum(axis=(0, 1, 2))
        acc['late8'].append(et[t >= 8].sum() / et.sum()); acc['late10'].append(et[t >= 10].sum() / et.sum())
        acc['pgv'].append(np.abs(g7).max()); acc['qc'].append(bool(at5['qc_ok']) and bool(at7['qc_ok']))
    rows[rise] = acc

ref_pgv = np.array(rows[a.rises[0]]['pgv']) if a.rises[0] == 560 else None
print(f"{'rise':>6} {'5 vs 7 GLL rel L1':>34} {'by band':>22} {'energy >2.5 Hz':>15} {'>5 Hz':>7} {'after 8 s':>10} {'after 10 s':>11} {'PGV/0.56 s':>11} qc")
print(f"{'':>6} {'0-6.4 s':>16} {'6.4-12.8 s':>17} {'<2.5 Hz':>11} {'2.5-6 Hz':>10}")
for rise, acc in rows.items():
    m = lambda k: np.mean(acc[k])
    pg = np.mean(np.array(acc['pgv']) / ref_pgv) if ref_pgv is not None else float('nan')
    print(f"{rise / 1000:>5.2f}s {m('l1_0_64'):>16.4f} {m('l1_64_128'):>17.4f} {m('l1_lo'):>11.4f} {m('l1_hi'):>10.4f} "
          f"{m('hf'):>15.3f} {m('hf5'):>7.4f} {m('late8'):>10.4f} {m('late10'):>11.4f} {pg:>11.2f} {all(acc['qc'])}")
