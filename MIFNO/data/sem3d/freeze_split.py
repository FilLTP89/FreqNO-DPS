#!/usr/bin/env python3
"""Freeze a training / validation set of gen_sample.py outputs as a folder of symlinks.

    python freeze_split.py $SCRATCH/SEM3D_T1280/train $SCRATCH/SEM3D_T1280/frozen/train_n6000 --n 6000

Takes the N lowest-index samples that pass QC (sorted by HEMEWS index) so that every job of a chained run sees
the same files while production continues. A sample rejected by the generator's QC (late_ratio > 3) is
re-admitted when its late energy stays small (last second < LATE_FRAC of the strongest second, late_ratio <
MAX_RATIO): those are late physical arrivals, not PML blow-ups, which grow by 1e2-1e5 per second.
Writes DST/manifest.tsv (index, path, readmitted).
"""
import argparse
import os
import re

import h5py
import numpy as np

LATE_FRAC, MAX_RATIO = 0.01, 10.0


def admitted(path):
    with h5py.File(path, 'r') as f:
        if bool(f.attrs.get('qc_ok', False)):
            return True, False
        w = np.asarray(f.attrs['energy_per_s'], dtype=np.float64)
        ok = bool(f.attrs.get('qc_finite', True)) and w[-1] < LATE_FRAC * w.max() \
            and float(f.attrs['qc_late_ratio']) < MAX_RATIO
        return ok, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--n', type=int, required=True)
    a = ap.parse_args()
    idx = lambda f: int(re.search(r'\d+', f).group())
    cand = [(idx(f), os.path.join(a.src, f)) for f in os.listdir(a.src) if re.fullmatch(r'sample\d+\.h5', f)]
    rej = os.path.join(a.src, 'rejected')
    if os.path.isdir(rej):
        cand += [(idx(f), os.path.join(rej, f)) for f in os.listdir(rej) if re.fullmatch(r'sample\d+\.h5', f)]
    kept = []
    for i, p in sorted(cand):
        ok, re_adm = admitted(p)
        if ok:
            kept.append((i, p, re_adm))
        if len(kept) == a.n:
            break
    if len(kept) < a.n:
        raise SystemExit(f'only {len(kept)} admitted samples in {a.src} (asked {a.n}); nothing written')
    os.makedirs(a.dst, exist_ok=False)
    with open(os.path.join(a.dst, 'manifest.tsv'), 'w') as m:
        for i, p, r in kept:
            os.symlink(os.path.realpath(p), os.path.join(a.dst, f'sample{i}.h5'))
            m.write(f'{i}\t{p}\t{int(r)}\n')
    print(f'{len(kept)} samples (indices {kept[0][0]}..{kept[-1][0]}, {sum(r for *_, r in kept)} re-admitted) -> {a.dst}')


if __name__ == '__main__':
    main()
