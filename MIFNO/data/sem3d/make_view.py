#!/usr/bin/env python3
"""Write a windowed / resampled view of SEM3D samples (gen_sample.py output) as plain MIFNO sample files.

    python make_view.py SRC_DIR DST_DIR --t0 0.14 --duration 6.4 --decim 2

Keeps samples with qc_ok only. The traces of SRC start at simulation time attrs['t_start'] (0.1 s,
G.OUTPUT_T0) at 100 Hz; the view starts T0 seconds later, is decimated by DECIM (the traces are already
low-passed at fmax, so decimation by 2 to 50 Hz is alias-free for fmax = 5 Hz) and keeps DURATION seconds.
Used to evaluate HEMEWS-trained models on the new data (6.4 s at 50 Hz) and to build the time-study windows.
"""
import argparse
import os
import re

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--t0', type=float, default=0.0, help='start of the view after the first stored sample (s); < 0 pads zeros')
    ap.add_argument('--duration', type=float, default=6.4)
    ap.add_argument('--decim', type=int, default=2)
    ap.add_argument('--n', type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    files = sorted((f for f in os.listdir(a.src) if re.fullmatch(r'sample\d+\.h5', f)),
                   key=lambda f: int(re.search(r'\d+', f).group()))[:a.n]
    n_ok = 0
    for name in files:
        with h5py.File(os.path.join(a.src, name), 'r') as f:
            if not bool(f.attrs.get('qc_ok', True)):
                continue
            dt = float(f.attrs['dt'])
            i0 = int(round(a.t0 / dt)); nt = int(round(a.duration / (dt * a.decim)))
            pad = max(0, -i0)    # t0 < 0: the view starts before the first stored sample (zeros: before any arrival)
            u = {c: np.pad(f[c][:], ((0, 0), (0, 0), (pad, 0)))[:, :, max(i0, 0)::a.decim][:, :, :nt]
                 for c in ('uE', 'uN', 'uZ')}
            if u['uE'].shape[-1] < nt:
                raise SystemExit(f'{name}: only {u["uE"].shape[-1]} samples for a {a.duration} s view')
            with h5py.File(os.path.join(a.dst, name), 'w') as g:
                for k in ('a', 's', 'angle', 'moment'):
                    g.create_dataset(k, data=f[k][:])
                for c, v in u.items():
                    g.create_dataset(c, data=v.astype(np.float32))
                g.attrs.update({k: v for k, v in f.attrs.items()})
                g.attrs['dt'] = dt * a.decim
                g.attrs['view_t0'] = a.t0
        n_ok += 1
    print(f'{n_ok}/{len(files)} samples -> {a.dst} (t0 +{a.t0} s, {a.duration} s, decim {a.decim})')


if __name__ == '__main__':
    main()
