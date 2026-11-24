#!/usr/bin/env python3
"""Relative L1 between two SEM3D sample files of the same geology (gen_sample.py output), per time window.

    python compare_runs.py REF.h5 OTHER.h5 [OTHER2.h5 ...] --windows 0:6.2 6.2:12.8

Metric: sum over E, N, Z of ||u_other - u_ref||_1 / ||u_ref||_1 on the window (MIFNO's summed relative L1).
Both files must have the same t_start and dt (no alignment is done).
"""
import argparse

import h5py
import numpy as np


def load(p):
    with h5py.File(p, 'r') as f:
        return {c: f[c][:].astype(np.float64) for c in ('uE', 'uN', 'uZ')}, dict(f.attrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref'); ap.add_argument('others', nargs='+')
    ap.add_argument('--windows', nargs='+', default=['0:6.2', '6.2:12.8'])
    a = ap.parse_args()
    u0, at0 = load(a.ref)
    dt = float(at0['dt'])
    for p in a.others:
        u1, at1 = load(p)
        assert abs(float(at1['dt']) - dt) < 1e-9 and abs(float(at1['t_start']) - float(at0['t_start'])) < 1e-9
        out = []
        for w in a.windows:
            t0, t1 = (float(x) for x in w.split(':'))
            s = slice(int(round(t0 / dt)), int(round(t1 / dt)))
            e = sum(np.abs(u1[c][..., s] - u0[c][..., s]).sum() / np.abs(u0[c][..., s]).sum() for c in u0)
            out.append(f'{w}s={e:.3g}')
        print(f'{p.split("/")[-1]} vs {a.ref.split("/")[-1]}: ' + ' '.join(out)
              + f' (qc {bool(at1.get("qc_ok"))}/{bool(at0.get("qc_ok"))})')


if __name__ == '__main__':
    main()
