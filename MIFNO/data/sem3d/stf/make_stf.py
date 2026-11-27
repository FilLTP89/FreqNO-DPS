#!/usr/bin/env python3
"""Shorter-rise versions of the database source time function (ramp.txt), same shape compressed in time.

    python make_stf.py RAMP OUT_DIR --rise 0.28 0.13

The ramp starts at t0 = OUTPUT_T0 = 0.1 s (onset kept); s_k(t) = s(t0 + (t - t0) * k) with k = rise(ramp) / rise
(5-95 % rise of the database ramp: 0.56 s). Rise-time scaling with the moment (Somerville et al. 1999):
tau_R = 2.03e-9 * M0[dyne cm]^(1/3), i.e. 0.13 s for the database M0 = 2.47e16 N m (Mw 4.86).
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('ramp'); ap.add_argument('out_dir')
ap.add_argument('--rise', type=float, nargs='+', required=True); ap.add_argument('--t0', type=float, default=0.1)
a = ap.parse_args()
r = np.loadtxt(a.ramp); t, s = r[:, 0], r[:, 1]
rise0 = t[np.argmax(s >= 0.95)] - t[np.argmax(s >= 0.05)]
for rise in a.rise:
    k = rise0 / rise
    sk = np.interp(a.t0 + (t - a.t0) * k, t, s, left=0.0, right=1.0)
    sk[t < a.t0] = 0.0
    out = os.path.join(a.out_dir, f'ramp_rise{int(round(rise * 1000)):03d}ms.txt')
    np.savetxt(out, np.column_stack([t, sk]), fmt='%.3f %.8f')
    d = np.gradient(sk, t); F = np.abs(np.fft.rfft(d)); f = np.fft.rfftfreq(len(d), t[1] - t[0])
    print(f'{out}: rise {t[np.argmax(sk >= 0.95)] - t[np.argmax(sk >= 0.05)]:.3f} s; moment-rate spectrum / DC at 3, 5, 7 Hz:',
          ' '.join(f'{F[np.argmin(abs(f - x))] / F[0]:.3f}' for x in (3, 5, 7)))
