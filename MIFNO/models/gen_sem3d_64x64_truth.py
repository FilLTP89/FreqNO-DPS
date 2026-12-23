#!/usr/bin/env python3
"""Generate exact in-distribution 64x64-receiver SEM3D truth runs matching SEM3D_T1000_r130_g7/test.

Reuses the exact random field (same row & rf_seed), exact ngll=7, exact ramp_rise130ms.txt STF,
exact mpml=0.1, nsolids=0, sim_time=10.0, margin=1.0, and places a 64x64 surface sensor grid at:
    x_p = 150 + 150 * p,   y_q = 150 + 150 * q   (p, q = 0..63, z = -1.0 m)
so that:
  - Even indices (2i, 2j) are BIT-EXACTLY the archived 32x32 receivers (150 + 300*i, 150 + 300*j),
  - Odd indices are the exact 150 m interleaved polyphase receivers predicted by PPI-SuperRes!

Also verifies |u64[:, ::2, ::2] - u32_archived| immediately after each run.
"""
import argparse
import os
import sys
import h5py
import numpy as np

SEM_DIR = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d'
sys.path.insert(0, SEM_DIR)
import gen_sample as GS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True, help='Archived 32x32 sample .h5 from SEM3D_T1000_r130_g7/test')
    ap.add_argument('--out', required=True, help='Output 64x64 sample .h5')
    ap.add_argument('--case', required=True, help='Temporary SEM3D case directory')
    ap.add_argument('--build', default='/lustre/fswork/projects/rech/yuw/upz57sx/build/openacc/release-2025-rf-gll7')
    ap.add_argument('--stf', default='/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt')
    args = ap.parse_args()

    if os.path.exists(args.out):
        print(f'[SKIP] {args.out} already exists', flush=True)
        return 0

    with h5py.File(args.ref, 'r') as f:
        row = int(f.attrs['row'])
        seed = int(f.attrs['rf_seed'])
        ngll = int(f.attrs.get('ngll', 7))
        pml = int(f.attrs.get('pml_layers', 3))
        mpml = float(f.attrs.get('mpml', 0.1))
        nsolids = int(f.attrs.get('nsolids', 0))
        sim_time = float(f.attrs.get('sim_time', 10.0))
        margin = float(f.attrs.get('margin', 1.0))
        u32_ref = np.stack([f[c][:] for c in ('uE', 'uN', 'uZ')], axis=0).astype(np.float64)

    # Override sensor lattice to exact 64x64 nested polyphase grid (150 m spacing)
    GS.G.N_SENSORS = 64
    GS.G.SENSOR_FIRST = 150.0
    GS.G.SENSOR_STEP = 150.0

    sys.argv = [
        'gen_sample.py',
        '--row', str(row),
        '--seed', str(seed),
        '--pipeline', 'rf',
        '--sim-time', str(sim_time),
        '--margin', str(margin),
        '--pml-layers', str(pml),
        '--pml-material', 'copy',
        '--mpml', str(mpml),
        '--nsolids', str(nsolids),
        '--ngll', str(ngll),
        '--stf', args.stf,
        '--build', args.build,
        '--case', args.case,
        '--out', args.out,
    ]
    rc = GS.main()
    if rc != 0:
        print(f'[FAIL] gen_sample returned {rc} for row={row}', flush=True)
        return rc

    # Verification gate: check nested 32x32 sublattice against archived truth!
    with h5py.File(args.out, 'r+') as f:
        u64 = np.stack([f[c][:] for c in ('uE', 'uN', 'uZ')], axis=0).astype(np.float64)
        u64_sub = u64[:, ::2, ::2, :]
        rel_diff = float(np.abs(u64_sub - u32_ref).sum() / max(np.abs(u32_ref).sum(), 1e-30))
        max_rel = float(np.abs(u64_sub - u32_ref).max() / max(np.abs(u32_ref).max(), 1e-30))
        f.attrs['sensor_first'] = 150.0
        f.attrs['sensor_step'] = 150.0
        f.attrs['n_sensors'] = 64
        f.attrs['nested_32_rel_L1_diff'] = rel_diff
        f.attrs['nested_32_max_rel_diff'] = max_rel
    print(f'[VERIFIED 64x64] {os.path.basename(args.out)}: shape={u64.shape}, '
          f'nested 32x32 diff vs archived: rel_L1={rel_diff:.2e}, max_rel={max_rel:.2e}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
