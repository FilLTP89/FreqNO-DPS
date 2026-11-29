#!/usr/bin/env python3
"""Simulate one HEMEW^S-3D-like sample with SEM3D and write it in the MIFNO format.

Wraps the reproduction chain of HEMEW3D-main/simulation/v2 (write_case_v2, write_material_v2,
traces_to_sample_v2, globalvars_v2) without modifying it: its constants are overridden here
(duration, number of PML layers) before its writers are called.

Layers, Vs means, CVs, correlation lengths and the source of metadata row ROW (100000..129999)
are reused. The random field is redrawn with a new seed, so the geology is new but follows
the database statistics.

Pipelines (how SEM3D sees the geology; the network always sees the 32^3 node array `a`):
  rf     the random fields themselves, one material per layer: the process of the database
  det    the 32^3 array, trilinearly interpolated by SEM3D (interfaces smeared over 300 m)
  sharp  the 32^3 array, one material per layer: interfaces kept sharp, the interface nodes
         (which hold the average of the two layers) replaced by one-sided values

Output (MIFNO layout, as MIFNO/data/create_data_*.py):
  a (32,32,32) [x, y, z bottom->top] Vs node values; s (3) source position (m); angle (3)
  strike/dip/rake; moment (6) unit moment tensor (M0 = 1); uE/uN/uZ (32,32,T) [y, x, t]
  velocity low-passed at fmax (Butterworth order 4, filtfilt) at 100 Hz from t = 0.
  Attributes Lx, Ly, Lz, dt, fmax (read by MIFNO/models/scaling.read_meta) and provenance.

Run inside a GPU allocation. Python runs with the pytorch-gpu module; SEM3D steps run in a
sub-shell that sources ENV_SEM (default $WORK/hkt/scripts/env-a100.sh).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import butter, filtfilt

V2 = os.environ.get('HEMEW_V2', '/lustre/fswork/projects/rech/yuw/upz57sx/flehmann/HEMEW3D-main/simulation/v2')
sys.path.insert(0, V2)
import globalvars_v2 as G          # noqa: E402  (shared by the three modules below)
import write_case_v2 as W          # noqa: E402
import write_material_v2 as M      # noqa: E402
import traces_to_sample_v2 as T    # noqa: E402

DATA = os.path.join(V2, 'examples', 'data_v2')
WORK = os.environ.get('WORK', '/lustre/fswork/projects/rech/yuw/upz57sx')
ENV_SEM = os.environ.get('ENV_SEM', f'{WORK}/hkt/scripts/env-a100.sh')
LAUNCH = os.environ.get('SEM_LAUNCH', 'srun --ntasks=1')


def sem(cmd, case, log):
    """Run a SEM3D tool in its own module environment."""
    full = f'source {ENV_SEM} >/dev/null 2>&1; export TMPDIR=${{JOBSCRATCH:-/tmp}}; cd {case}; {{ {cmd} ; }} > {log} 2>&1'
    r = subprocess.run(['bash', '-c', full])
    if r.returncode != 0:
        tail = open(os.path.join(case, log)).read()[-2000:] if os.path.exists(os.path.join(case, log)) else ''
        raise RuntimeError(f'{cmd} failed ({r.returncode}) in {case}\n{tail}')


# ----------------------------------------------------------------------------- geology
def read_rf_layer(path):
    """Interpolator of a randomField property file (samples[z, y, x] on a regular grid)."""
    with h5py.File(path, 'r') as f:
        v = f['samples'][:]
        x0, st = f.attrs['xMinGlob'], f.attrs['xStep']
    axes = [x0[d] + st[d] * np.arange(v.shape[2 - d]) for d in range(3)]   # x, y, z
    return RegularGridInterpolator(axes, v.transpose(2, 1, 0), bounds_error=False, fill_value=None)


def export_nodes(case, layers):
    """32^3 node array as archived in the database: Vs (clipped) at x, y = 0..9300 m and
    z = -9600..-300 m; a node on an interface holds the mean of the two layers."""
    xs, ys, zs = G.material_axes()
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    acc = np.zeros(pts.shape[0]); cnt = np.zeros(pts.shape[0])
    for i, row in layers.iterrows():
        inside = (pts[:, 2] <= row.z_top + 1e-6) & (pts[:, 2] >= row.z_bot - 1e-6)
        if i == len(layers) - 1:                       # constant bottom layer
            vals = np.full(inside.sum(), G.VS_MAX)
        else:
            vals = np.clip(read_rf_layer(os.path.join(case, 'mat', 'h5', f'Mat_{i}_Vs.h5'))(pts[inside]),
                           G.VS_MIN, G.VS_MAX)
        acc[inside] += vals; cnt[inside] += 1
    assert cnt.min() >= 1, 'node outside every layer'
    return (acc / cnt).reshape(X.shape).astype(np.float32)


def write_sharp(case, a, layers, n_mat, n_solid, pml_copy):
    """One property-file set per layer from the node array, interfaces kept sharp."""
    xs, ys, zs = G.material_axes()
    n = int(round(M.MARGIN / G.DX))
    xg = np.arange(xs[0] - n * G.DX, G.XMAX + M.MARGIN + G.DX / 2, G.DX)
    yg = np.arange(ys[0] - n * G.DY, G.YMAX + M.MARGIN + G.DY / 2, G.DY)
    ix = np.clip(np.round((xg - xs[0]) / G.DX).astype(int), 0, G.NX - 1)
    iy = np.clip(np.round((yg - ys[0]) / G.DY).astype(int), 0, G.NY - 1)
    h5dir = os.path.join(case, 'mat', 'h5'); os.makedirs(h5dir, exist_ok=True)
    for i, row in layers.iterrows():
        k_in = [k for k, z in enumerate(zs) if row.z_bot + 1e-6 < z < row.z_top - 1e-6]   # interior nodes
        if i == len(layers) - 1:
            prof = lambda k: np.full((G.NX, G.NY), G.VS_MAX)
        elif k_in:
            kmin, kmax = min(k_in), max(k_in)
            prof = lambda k, kmin=kmin, kmax=kmax: a[:, :, min(max(k, kmin), kmax)]
        else:                                          # 300 m layer: no interior node, use its interface means
            kk = [k for k, z in enumerate(zs) if row.z_bot - 1e-6 <= z <= row.z_top + 1e-6]
            prof = lambda k, kk=kk: a[:, :, min(max(k, min(kk)), max(kk))]
        zg = np.arange(row.z_bot - M.MARGIN, row.z_top + M.MARGIN + G.DZ / 2, G.DZ)   # covers the PMLs
        kz = np.round((zg - zs[0]) / G.DZ).astype(int)
        vs = np.stack([prof(k)[np.ix_(ix, iy)] for k in kz])          # [z, x, y]
        vs = np.clip(vs.transpose(0, 2, 1), G.VS_MIN, G.VS_MAX)        # -> [z, y, x]
        vp = G.VP_VS * vs
        for name, val in (('Vp', vp), ('Vs', vs), ('Density', G.density_from_vp(vp))):
            M.write_property_file(os.path.join(h5dir, f'Mat_{i}_{name}.h5'), val, xg, yg, zg)
    with open(os.path.join(case, 'material.spec'), 'w') as f:
        for i in range(n_solid):
            f.write(f'material {i} {{ \n\tdomain = solid;\n\tdeftype = Vp_Vs_Rho;\n\tspacedef = file;\n')
            for k, name in enumerate(('Vp', 'Vs', 'Density')):
                f.write(f'\tfilename{k} = "./mat/h5/Mat_{i}_{name}.h5";\n')
            f.write('};\n\n')
        for j, copy in enumerate(pml_copy):
            f.write(f'material {n_solid + j} {{domain=solidpml; copy={copy};}};\n')


def set_pml_profile(path, npow=None, apow=None):
    """Rewrite npow / Apow of every PML line of material.input (after the '# PML properties' header)."""
    lines = open(path).read().splitlines()
    k = next(i for i, l in enumerate(lines) if l.strip().startswith('# PML properties'))
    for i in range(k + 1, len(lines)):
        f = lines[i].split()
        if not f or lines[i].lstrip().startswith('#'):
            continue
        if npow is not None:
            f[0] = str(int(npow))
        if apow is not None:
            f[1] = f'{apow:g}'
        lines[i] = ' '.join(f)
    open(path, 'w').write('\n'.join(lines) + '\n')


def database_moment_tensor():
    """compute_moment_tensor of MIFNO/data/utils_data.py (the one used to format the database), loaded alone:
    that module needs torch at import time."""
    import ast
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils_data.py')).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'compute_moment_tensor')
    ns = {'np': np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'utils_data.py', 'exec'), ns)
    return ns['compute_moment_tensor']


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--row', type=int, required=True, help='metadata row (100000..129999)')
    ap.add_argument('--seed', type=int, default=None, help='randomField seedStart (default 1_000_000 + row)')
    ap.add_argument('--pipeline', choices=['rf', 'det', 'sharp'], default='rf')
    ap.add_argument('--sim-time', type=float, default=12.8, help='output duration (s), from t = 0')
    ap.add_argument('--margin', type=float, default=1.0,
                    help='extra simulated time (s) after the output window, cut after the low-pass filter: the record end\n'
                         'otherwise carries an edge artefact (last samples ramp up; 0 = former behaviour)')
    ap.add_argument('--pml-layers', type=int, default=G.PML_LAYERS)
    ap.add_argument('--build', default=f'{WORK}/build/openacc/release-2025-rf')
    ap.add_argument('--case', required=True, help='work directory (created, deleted unless --keep)')
    ap.add_argument('--out', required=True, help='output sample .h5')
    ap.add_argument('--rf-from', default=None, help='reuse mat/h5 random fields of an existing case')
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--fmax', type=float, default=G.FMAX)
    ap.add_argument('--pml-material', choices=['copy', 'mean'], default='copy',
                    help='copy: PML elements read the layer property files (database); mean: homogeneous PML\n'
                         'with the layer means of material.input (split-field PMLs are unstable in heterogeneous media)')
    ap.add_argument('--pml-npow', type=int, default=None, help='override the PML profile exponent (mesher: 2)')
    ap.add_argument('--pml-apow', type=float, default=None, help='override the PML strength Apow (mesher: 10)')
    ap.add_argument('--mpml', type=float, default=0.0,
                    help='multi-axial PML coefficient (SEM3D mpml_atn_param; 0 = classic PML)')
    ap.add_argument('--nsolids', type=int, default=None, help='relaxation mechanisms for attenuation (database: 3; 0 = elastic)')
    ap.add_argument('--stf', default=None, help='source time function file (two columns: t [s], s(t), onset at\n'
                    'OUTPUT_T0); default: the database ramp.txt (5-95 %% rise 0.56 s)')
    ap.add_argument('--src-wide', action='store_true',
                    help='redraw the source position uniformly over x, y in [450, 9150] m and depth in [150, 9300] m\n'
                         '(seeded by --seed; the mechanism stays that of the metadata row): covers where finite faults lie')
    ap.add_argument('--src-xyz', type=float, nargs=3, default=None, help='source position override (m, z < 0)')
    ap.add_argument('--force', action='store_true',
                    help='point force at the free surface instead of the moment tensor (FWI-type sources): position\n'
                         'uniform over x, y in [150, 9450] m at z = -1 m (receiver depth), direction uniform on the sphere,\n'
                         'amplitude FORCE_AMP N, same source time function (seeded by --seed); --src-xyz / --force-dir override')
    ap.add_argument('--force-dir', type=float, nargs=3, default=None, help='force direction (normalised)')
    ap.add_argument('--fault', default=None,
                    help='directory written by fault/make_rik_event.py: the point source is replaced by the RIK extended\n'
                         'source (fault_kine.h5, fault_moment.h5); use the row, --seed and --pipeline of the sample it was built on')
    ap.add_argument('--ngll', type=int, default=G.NGLL, help='GLL points per element and direction (database: 5;\n'
                    '7 needs a build with OPT_MAX_GLL >= 7, e.g. release-2025-rf-gll7)')
    args = ap.parse_args()
    seed = 1_000_000 + args.row if args.seed is None else args.seed
    t0 = time.time(); timing = {}

    # constants of the run (shared module: the three v2 modules see these values)
    G.SIM_TIME = args.sim_time + args.margin          # simulated; the stored window is the first sim_time seconds
    if args.nsolids is not None:
        G.NSOLIDS = args.nsolids
    G.OUT_NT = int(round((args.sim_time + args.margin) * G.OUT_FS))
    n_keep = int(round(args.sim_time * G.OUT_FS))
    case = os.path.abspath(args.case)
    if os.path.exists(case):
        shutil.rmtree(case)
    os.makedirs(os.path.join(case, 'logs'))

    layers = W.read_layers(os.path.join(DATA, 'metadata_materials.tab'), args.row)
    source = W.read_source(os.path.join(DATA, 'source_properties.tab'), args.row)
    FORCE_AMP = 1.0e10            # N: velocities of the same order as the moment-tensor data
    force_dir = None
    if args.force:
        rs = np.random.default_rng(seed + 54321)
        source['x'], source['y'] = (float(v) for v in rs.uniform(150.0, 9450.0, 2))
        source['z'] = -1.0
        v = np.array(args.force_dir, dtype=float) if args.force_dir is not None else rs.normal(size=3)
        force_dir = v / np.linalg.norm(v)
    if args.src_xyz is not None:
        source['x'], source['y'], source['z'] = args.src_xyz
    elif args.src_wide and not args.force:
        rs = np.random.default_rng(seed + 12345)
        source['x'], source['y'] = (float(v) for v in rs.uniform(450.0, 9150.0, 2))
        source['z'] = -float(rs.uniform(150.0, 9300.0))
    W.write_mat_dat(os.path.join(case, 'mat.dat'), layers, args.pml_layers)
    W.write_mater_in(os.path.join(case, 'mater.in'), layers, 'fixed')
    W.write_mesh_input(os.path.join(case, 'mesh.input'), 1)
    W.write_random_spec(os.path.join(case, 'random.spec'), layers, seed)
    W.write_sensors(os.path.join(case, 'sensors.txt'))
    shutil.copyfile(args.stf or os.path.join(V2, G.SOURCE_FILE), os.path.join(case, G.SOURCE_FILE))
    W.write_input_spec(os.path.join(case, 'input.spec'), f'row{args.row}_{args.pipeline}', source, False, args.ngll)
    if args.force:              # moment tensor -> point force (SEM3D type impulse, direction dir, amplitude in N)
        import re
        spec = open(os.path.join(case, 'input.spec')).read()
        spec, n1 = re.subn(r'type\s*=\s*moment;', 'type = impulse;', spec, count=1)
        spec, n2 = re.subn(r'\n\s*moment\s*=[^;]*;', (f'\n\tdir = {force_dir[0]:.8f} {force_dir[1]:.8f} {force_dir[2]:.8f};'
                                                     f'\n\tamplitude = {FORCE_AMP:.6e};'), spec, count=1)
        assert n1 == 1 and n2 == 1, 'moment source block not found in input.spec'
        open(os.path.join(case, 'input.spec'), 'w').write(spec)
    fault_ev = None
    if args.fault:              # extended source: drop the point-source block, point SEM3D to the fault files
        import re, json as _json
        fault_ev = _json.load(open(os.path.join(args.fault, 'event.json')))
        spec = open(os.path.join(case, 'input.spec')).read()
        spec, nsub = re.subn(r'\nsource\s*\{.*?\};\n', '\n', spec, count=1, flags=re.S)
        assert nsub == 1, 'point-source block not found in input.spec'
        spec += '\nextended_source {\n\tkine_file = "fault_kine.h5";\n\tslip_file = "fault_moment.h5";\n};\n'
        open(os.path.join(case, 'input.spec'), 'w').write(spec)
        for fn in ('fault_kine.h5', 'fault_moment.h5'):
            shutil.copyfile(os.path.join(args.fault, fn), os.path.join(case, fn))
        source['x'], source['y'], source['z'] = fault_ev['hypocentre_m']
    if args.mpml:
        with open(os.path.join(case, 'input.spec'), 'a') as fs:
            fs.write(f'mpml_atn_param = {args.mpml:g};\t# multi-axial PML (Meza-Fajardo & Papageorgiou 2008)\n')

    sem(f'{args.build}/MESH/mesher < mesh.input && mkdir -p sem && mv mesh4spec* sem/', case, 'mesher.log')
    if args.pml_npow is not None or args.pml_apow is not None:
        set_pml_profile(os.path.join(case, 'material.input'), args.pml_npow, args.pml_apow)
    timing['mesh'] = time.time() - t0

    if args.rf_from:
        shutil.copytree(os.path.join(args.rf_from, 'mat'), os.path.join(case, 'mat'))
    else:
        sem(f'{LAUNCH} {args.build}/randomField/randomField', case, 'randomfield.log')
    nb_layers, steps = M.read_mat_dat(case)
    n_mat, n_solid, pml_copy = M.read_material_input(case)
    assert n_solid == nb_layers == len(layers), (n_solid, nb_layers, len(layers))
    if args.pml_material == 'mean':
        pml_copy = []          # PML materials keep the constant layer means of material.input
    M.from_random_fields(case, n_solid, steps)       # clip Vs, derive Vp and rho (in place)
    a = export_nodes(case, layers)
    timing['rf'] = time.time() - t0 - sum(timing.values())

    if args.pipeline == 'rf':
        with open(os.path.join(case, 'material.spec'), 'w') as f:
            for i in range(n_solid):
                f.write(f'material {i} {{ \n\tdomain = solid;\n\tdeftype = Vp_Vs_Rho;\n\tspacedef = file;\n')
                for k, name in enumerate(('Vp', 'Vs', 'Density')):
                    f.write(f'\tfilename{k} = "./mat/h5/Mat_{i}_{name}.h5";\n')
                f.write('};\n\n')
            for j, copy in enumerate(pml_copy):
                f.write(f'material {n_solid + j} {{domain=solidpml; copy={copy};}};\n')
    else:
        shutil.rmtree(os.path.join(case, 'mat'))
        npy = os.path.join(case, 'a.npy'); np.save(npy, a)
        if args.pipeline == 'det':
            M.from_database(case, npy)
            M.write_material_spec(case, n_mat, n_solid, pml_copy)
        else:
            write_sharp(case, a, layers, n_mat, n_solid, pml_copy)

    os.makedirs(os.path.join(case, 'traces')); os.makedirs(os.path.join(case, 'res'))
    t1 = time.time()
    sem(f'{LAUNCH} {args.build}/SEM3D/sem3d.exe', case, 'sem3d.log')
    timing['sem3d'] = time.time() - t1

    # traces -> (y, x, t) at 100 Hz from OUTPUT_T0, then low-pass at fmax as the database formatting
    raw = os.path.join(case, 'raw.h5')
    sys.argv = ['traces_to_sample_v2', '--case', case, '--out', raw]
    T.main()
    b, a_f = butter(4, args.fmax / (0.5 * G.OUT_FS), btype='low')
    with h5py.File(raw, 'r') as f:
        u = {c: filtfilt(b, a_f, f[c][:].astype(np.float64), axis=-1)[..., :n_keep].astype(np.float32) for c in ('uE', 'uN', 'uZ')}

    # quality: finite, and no late growth (classic-PML instability)
    e = sum((v.astype(np.float64) ** 2).sum(axis=(0, 1)) for v in u.values())
    n1 = int(G.OUT_FS)
    w = e[:len(e) // n1 * n1].reshape(-1, n1).sum(-1)              # energy per 1 s window
    finite = all(np.isfinite(v).all() for v in u.values())
    late_ratio = float(w[-1] / max(w[-2], 1e-300))
    ok = bool(finite and late_ratio < 3.0 and w[-1] < 0.5 * w.max())

    compute_moment_tensor = database_moment_tensor()
    m = np.array(compute_moment_tensor(source['strike'], source['dip'], source['rake'], 1), dtype=np.float32)
    out = os.path.abspath(args.out)
    if not ok:     # keep failed samples for diagnosis, out of the dataset folder (the loader reads every sample*)
        out = os.path.join(os.path.dirname(out), 'rejected', os.path.basename(out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = os.path.join(os.path.dirname(out), '.tmp_' + os.path.basename(out))
    with h5py.File(tmp, 'w') as f:
        f.create_dataset('a', data=a)
        f.create_dataset('s', data=np.array([source['x'], source['y'], source['z']], dtype=np.float32))
        f.create_dataset('angle', data=np.array([source['strike'], source['dip'], source['rake']], dtype=np.float32))
        f.create_dataset('moment', data=m if not args.force else np.zeros(6, np.float32))
        if args.force:
            f.create_dataset('force', data=force_dir.astype(np.float32))      # unit direction; amplitude in attrs
        for c, v in u.items():
            f.create_dataset(c, data=v)
        f.attrs.update(dict(Lx=G.XMAX - G.XMIN, Ly=G.YMAX - G.YMIN, Lz=G.ZMAX - G.ZMIN, dt=1.0 / G.OUT_FS,
                            fmax=args.fmax, row=args.row, rf_seed=seed, pipeline=args.pipeline,
                            sim_time=args.sim_time, margin=args.margin, pml_layers=args.pml_layers, build=args.build,
                            pml_material=args.pml_material, pml_npow=args.pml_npow or 2, pml_apow=args.pml_apow or 10.,
                            t_start=G.OUTPUT_T0, nsolids=G.NSOLIDS, mpml=args.mpml, ngll=args.ngll,
                            stf=os.path.basename(args.stf) if args.stf else G.SOURCE_FILE,
                            src_wide=bool(args.src_wide),
                            source_type='force' if args.force else ('fault' if args.fault else 'moment'),
                            force_amplitude=FORCE_AMP if args.force else 0.0,
                            fault=bool(args.fault), fault_mw=float(fault_ev['mw']) if fault_ev else 0.0,
                            fault_M0=float(fault_ev['M0']) if fault_ev else 0.0, fault_dir=os.path.abspath(args.fault) if args.fault else '',
                            qc_ok=ok, qc_late_ratio=late_ratio, qc_finite=finite,
                            energy_per_s=w.astype(np.float64)))
        for k, v in timing.items():
            f.attrs[f'time_{k}'] = v
    os.replace(tmp, out)
    if not args.keep:
        shutil.rmtree(case)
    print(f'row {args.row} seed {seed} {args.pipeline}: qc_ok={ok} late_ratio={late_ratio:.2g} '
          f'times ' + ' '.join(f'{k}={v:.0f}s' for k, v in timing.items()) + f' total={time.time() - t0:.0f}s')
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
