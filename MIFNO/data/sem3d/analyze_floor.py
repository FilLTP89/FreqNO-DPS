#!/usr/bin/env python3
"""Information floor of a 32^3-geology model: the same events simulated with the database random fields (rf, what
the data contain) and with the 32^3 node array the network sees (det: trilinear; sharp: one material per layer).

    python analyze_floor.py --rf $SCRATCH/SEM3D_T1000_r130_g7/test --other $SCRATCH/SEM3D_floor_test --tags det sharp

Relative L1 summed over E, N, Z (the MIFNO metric), on the full 10 s, per 2.5 s window and per frequency band
(band-passed traces), plus the energy ratio per band. rf is the reference ("truth").
"""
import argparse, glob, os, re
import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--rf', required=True); ap.add_argument('--other', required=True)
ap.add_argument('--tags', nargs='+', default=['det', 'sharp'])
a = ap.parse_args()
DT = 0.01


def load(p):
    with h5py.File(p, 'r') as h:
        return np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)


def rl1(x, t):
    return float(sum(np.abs(x[c] - t[c]).sum() / np.abs(t[c]).sum() for c in range(3)))


def band(u, lo, hi):
    U = np.fft.rfft(u, axis=-1); f = np.fft.rfftfreq(u.shape[-1], DT)
    U[..., (f < lo) | (f >= hi)] = 0
    return np.fft.irfft(U, n=u.shape[-1], axis=-1)


WIN = [(0, 2.5), (2.5, 5), (5, 7.5), (7.5, 10)]
BANDS = [(0, 1), (1, 2), (2, 3), (3, 5)]
for tag in a.tags:
    files = sorted(glob.glob(f'{a.other}/{tag}_*.h5'))
    R = {'all': [], **{f'win {w}': [] for w in WIN}, **{f'band {b}': [] for b in BANDS}, **{f'eratio {b}': [] for b in BANDS}}
    for f in files:
        row = int(re.search(r'_(\d+)\.h5$', f).group(1))
        prf = f'{a.rf}/sample{row - 100000}.h5'
        if not os.path.exists(prf):
            continue
        t, x = load(prf), load(f)
        n = min(t.shape[-1], x.shape[-1]); t, x = t[..., :n], x[..., :n]
        R['all'].append(rl1(x, t))
        for w in WIN:
            sl = slice(int(w[0] / DT), int(w[1] / DT))
            R[f'win {w}'].append(rl1(x[..., sl], t[..., sl]))
        for b in BANDS:
            xb, tb = band(x, *b), band(t, *b)
            R[f'band {b}'].append(rl1(xb, tb)); R[f'eratio {b}'].append(float((xb ** 2).sum() / (tb ** 2).sum()))
    if not R['all']:
        print(tag, ': no pairs yet'); continue
    print(f'== {tag} vs rf: {len(R["all"])} events')
    print(f'   full 10 s: rel L1 mean {np.mean(R["all"]):.3f}, median {np.median(R["all"]):.3f}')
    print('   by window: ' + '  '.join(f'{w[0]:g}-{w[1]:g} s {np.mean(R[f"win {w}"]):.3f}' for w in WIN))
    print('   by band:   ' + '  '.join(f'{b[0]}-{b[1]} Hz {np.mean(R[f"band {b}"]):.3f}' for b in BANDS))
    print('   energy ratio by band: ' + '  '.join(f'{b[0]}-{b[1]} Hz {np.median(R[f"eratio {b}"]):.2f}' for b in BANDS))
