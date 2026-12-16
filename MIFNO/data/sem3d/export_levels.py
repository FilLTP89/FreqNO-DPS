#!/usr/bin/env python3
"""Multi-level geology of existing SEM3D samples, without new SEM3D runs (MLMC levels, Rowbottom, Fresca et al.).

For every sample .h5 written by gen_sample.py (pipeline rf), the random field of the SAME realisation is
redrawn from the stored metadata row and `rf_seed` (mesher + randomField, ~10 s, no solver run), and the
Vs node array is exported at several resolutions over the same 9.6 km cube:

  N = 32   step 300 m   must reproduce the stored `a` (the gate: proves the realisation is the same)
  N = 64   step 150 m   nested: a64[::2, ::2, ::2] == a32 (point sampling, same convention as export_nodes)
  N = 128  step  75 m   nested: a128[::4, ::4, ::4] == a32

Node convention of gen_sample.export_nodes, generalised: x, y = i L/N (i = 0..N-1), z = -L + k L/N, values
clipped to [VS_MIN, VS_MAX], a node lying on a layer interface holds the mean of the two layers.
The native grid of the random field (randomField `xStep`) is stored, so the information content of each
level is known (a level finer than the field grid is only interpolation).

Output: one file per sample, same name, in --out/<split>/: datasets a32, a64, a128 [x, y, z bottom->top]
(float32), attrs row, rf_seed, src (the sample path), a32_maxabs (|a32 - a| max, m/s), rf_step (m, x y z).

Run inside an allocation (randomField is launched with srun). Restartable: existing outputs are skipped.
"""
import argparse
import glob
import os
import shutil
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_sample as GS            # noqa: E402  (imports the v2 modules and sets their paths)
G, W, M = GS.G, GS.W, GS.M


def node_axes(n):
    """Node coordinates of an n^3 array over the sample cube (n = 32 gives G.material_axes())."""
    hx, hy, hz = (G.XMAX - G.XMIN) / n, (G.YMAX - G.YMIN) / n, (G.ZMAX - G.ZMIN) / n
    return G.XMIN + hx * np.arange(n), G.YMIN + hy * np.arange(n), G.ZMIN + hz * np.arange(n)


def export(case, layers, n, interps):
    """gen_sample.export_nodes on an n^3 grid."""
    xs, ys, zs = node_axes(n)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    acc = np.zeros(pts.shape[0]); cnt = np.zeros(pts.shape[0])
    for i, row in layers.iterrows():
        inside = (pts[:, 2] <= row.z_top + 1e-6) & (pts[:, 2] >= row.z_bot - 1e-6)
        if i == len(layers) - 1:
            vals = np.full(inside.sum(), G.VS_MAX)
        else:
            vals = np.clip(interps[i](pts[inside]), G.VS_MIN, G.VS_MAX)
        acc[inside] += vals; cnt[inside] += 1
    assert cnt.min() >= 1, 'node outside every layer'
    return (acc / cnt).reshape(X.shape).astype(np.float32)


def regenerate(row, seed, case, build, pml_layers):
    """Case files as gen_sample.main, then mesher + randomField only. Returns the layers table."""
    if os.path.exists(case):
        shutil.rmtree(case)
    os.makedirs(os.path.join(case, 'logs'))
    layers = W.read_layers(os.path.join(GS.DATA, 'metadata_materials.tab'), row)
    source = W.read_source(os.path.join(GS.DATA, 'source_properties.tab'), row)
    W.write_mat_dat(os.path.join(case, 'mat.dat'), layers, pml_layers)
    W.write_mater_in(os.path.join(case, 'mater.in'), layers, 'fixed')
    W.write_mesh_input(os.path.join(case, 'mesh.input'), 1)
    W.write_random_spec(os.path.join(case, 'random.spec'), layers, seed)
    W.write_sensors(os.path.join(case, 'sensors.txt'))
    shutil.copyfile(os.path.join(GS.V2, G.SOURCE_FILE), os.path.join(case, G.SOURCE_FILE))
    W.write_input_spec(os.path.join(case, 'input.spec'), f'row{row}_levels', source, False)
    GS.sem(f'{build}/MESH/mesher < mesh.input && mkdir -p sem && mv mesh4spec* sem/', case, 'mesher.log')
    GS.sem(f'{GS.LAUNCH} {build}/randomField/randomField', case, 'randomfield.log')
    nb_layers, steps = M.read_mat_dat(case)
    n_mat, n_solid, _ = M.read_material_input(case)
    assert n_solid == nb_layers == len(layers), (n_solid, nb_layers, len(layers))
    M.from_random_fields(case, n_solid, steps)
    return layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='dataset root with train/ val/ test/ (gen_sample.py outputs)')
    ap.add_argument('--out', required=True, help='output root (same split layout)')
    ap.add_argument('--splits', nargs='+', default=['test', 'val', 'train'])
    ap.add_argument('--levels', nargs='+', type=int, default=[32, 64, 128])
    ap.add_argument('--build', default=os.path.join(GS.WORK, 'build/openacc/release-2025-rf'),
                    help='A100 build (the H100 builds stop with an illegal instruction on the A100 nodes\' CPUs); the\n'
                         'random fields are drawn on the CPU and reproduce the H100-generated samples exactly')
    ap.add_argument('--task', type=int, default=0, help='this worker (0..ntasks-1): takes every ntasks-th file')
    ap.add_argument('--ntasks', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0, help='first LIMIT files per split only (pilots)')
    ap.add_argument('--tmp', default=os.environ.get('JOBSCRATCH', '/tmp'))
    ap.add_argument('--tol', type=float, default=1e-2, help='a32 gate: max |a32 - a| in m/s')
    args = ap.parse_args()

    jobs = []
    for sp in args.splits:
        files = sorted(glob.glob(os.path.join(args.data, sp, 'sample*.h5')))
        if args.limit:
            files = files[:args.limit]
        jobs += [(sp, f) for f in files]
    jobs = jobs[args.task::args.ntasks]
    print(f'task {args.task}/{args.ntasks}: {len(jobs)} samples, levels {args.levels}', flush=True)
    n_ok = n_bad = n_skip = 0
    for sp, src in jobs:
        dst = os.path.join(args.out, sp, os.path.basename(src))
        if os.path.exists(dst):
            n_skip += 1
            continue
        t0 = time.time()
        with h5py.File(src, 'r') as f:
            a_ref = f['a'][:]
            row, seed = int(f.attrs['row']), int(f.attrs['rf_seed'])
            pml = int(f.attrs.get('pml_layers', G.PML_LAYERS))
            assert str(f.attrs.get('pipeline', 'rf')) == 'rf', f'{src}: levels need the rf pipeline'
        case = os.path.join(args.tmp, f'levels_{os.getpid()}_{row}')
        try:
            layers = regenerate(row, seed, case, args.build, pml)
            h5dir = os.path.join(case, 'mat', 'h5')
            interps = {i: GS.read_rf_layer(os.path.join(h5dir, f'Mat_{i}_Vs.h5')) for i in range(len(layers) - 1)}
            with h5py.File(os.path.join(h5dir, 'Mat_0_Vs.h5'), 'r') as f:
                rf_step = np.asarray(f.attrs['xStep'], dtype=np.float64)
            arrs = {n: export(case, layers, n, interps) for n in args.levels}
        finally:
            shutil.rmtree(case, ignore_errors=True)
        err = float(np.abs(arrs[32] - a_ref).max()) if 32 in arrs else float('nan')
        nest = {n: float(np.abs(arrs[n][::n // 32, ::n // 32, ::n // 32] - arrs[32]).max())
                for n in args.levels if n > 32 and 32 in arrs}
        ok = err <= args.tol
        n_ok += ok; n_bad += (not ok)
        out = dst if ok else os.path.join(args.out, 'rejected', sp, os.path.basename(src))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = os.path.join(os.path.dirname(out), '.tmp_' + os.path.basename(out))
        with h5py.File(tmp, 'w') as f:
            for n, v in arrs.items():
                f.create_dataset(f'a{n}', data=v)
            f.attrs.update(dict(row=row, rf_seed=seed, src=os.path.abspath(src), a32_maxabs=err,
                                rf_step=rf_step, build=args.build, levels=np.array(args.levels)))
        os.replace(tmp, out)
        print(f'{sp}/{os.path.basename(src)} row {row} seed {seed}: |a32-a|max {err:.3g} m/s '
              f'nested {nest} rf_step {rf_step} ok={ok} {time.time() - t0:.1f}s', flush=True)
    print(f'done: ok {n_ok} rejected {n_bad} skipped {n_skip}', flush=True)
    return 0 if n_bad == 0 else 3


if __name__ == '__main__':
    sys.exit(main())
