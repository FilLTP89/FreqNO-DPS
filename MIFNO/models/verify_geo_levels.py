"""Gates for @geo_levels (multi-level geology, MLMC pilot). Run from MIFNO/models on one GPU.

 1 flag off: the current code reproduces the pre-patch code (copy in --orig) exactly on real samples
 2 flag on, base weights zero-padded to --geo_modes, 32^3 input: exactly the base model
 3 64^3 / 128^3 inputs of the same realisations (export_levels.py): finite, right shape, nested arrays
Writes the padded base model (checkpoint + architecture with 'geo levels') for the zero-shot level test.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np, h5py, torch
from scaling import read_meta, model_inputs
from nd_io import load_nd

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True); p.add_argument('--arch', required=True)
p.add_argument('--test', default='/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_T1000_r130_g7/test')
p.add_argument('--levels', default='/lustre/fsn1/projects/rech/yuw/upz57sx/SEM3D_T1000_r130_g7_levels/test')
p.add_argument('--orig', required=True); p.add_argument('--out', required=True)
p.add_argument('--geo_modes', type=int, default=32); p.add_argument('--n', type=int, default=4)
p.add_argument('--child', action='store_true')
a = p.parse_args()
dev = 'cuda'
files = sorted(f for f in glob.glob(a.test + '/sample*.h5') if os.path.exists(os.path.join(a.levels, os.path.basename(f))))[:a.n]


def inputs(m, c_ref):
    B = []
    for f in files:
        with h5py.File(f) as h:
            meta = read_meta(h); meta['dt'] = 0.02
            mi = model_inputs(h['a'][:], h['s'][:].astype(float), meta, moment=h['moment'][:].astype(float),
                              c_ref=c_ref, fixed=m.fixed_scales, source_basis=m.source_basis)
        with h5py.File(os.path.join(a.levels, os.path.basename(f))) as h:
            lv = {n: h[f'a{n}'][:] for n in (32, 64, 128)}
        mi['lv'] = lv; mi['a32'] = h5py.File(f)['a'][:]
        B.append(mi)
    t = lambda k: torch.as_tensor(np.stack([b[k] for b in B]), dtype=torch.float32, device=dev)
    return B, t


def run(m, t, a_in):
    with torch.no_grad():
        o = m(a_in, t('s_vec'), t('cond'), t('L_over_lam'), t('dt_hat'), T_out=500)
    return torch.stack([x[..., 0] for x in o], 1).double().cpu().numpy()


if a.child:      # pre-patch code: imported from --orig
    m, c = load_nd(a.ckpt, a.arch, dev)       # pre-patch nd_io sets fixed_scales and source_basis from the json
    B, t = inputs(m, c)
    np.save(os.path.join(a.out, 'orig_out.npy'), run(m, t, t('a_in')))
    sys.exit(0)

os.makedirs(a.out, exist_ok=True)
R = {}
import shutil
shutil.copy(os.path.abspath(__file__), os.path.join(a.orig, 'verify_geo_levels.py'))   # the child must import from --orig
r = subprocess.run([sys.executable, os.path.join(a.orig, 'verify_geo_levels.py'), '--child', '--ckpt', a.ckpt, '--arch', a.arch, '--orig', a.orig,
                    '--out', a.out, '--n', str(a.n), '--test', a.test, '--levels', a.levels],
                   cwd=a.orig, env=dict(os.environ, PYTHONPATH=a.orig), capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
o_orig = np.load(os.path.join(a.out, 'orig_out.npy'))
m0, c_ref = load_nd(a.ckpt, a.arch, dev)
B, t = inputs(m0, c_ref)
o_new = run(m0, t, t('a_in'))
R['1_flag_off_vs_prepatch_maxabs'] = float(np.abs(o_new - o_orig).max())
R['1_scale'] = float(np.abs(o_orig).max())

# padded multi-level model
A = json.load(open(a.arch)); ar = dict(A['architecture']); bi = int(ar['branching index'])
for k in ('list M1', 'list M2', 'list M3'):
    ar[k] = [float(a.geo_modes) if i < bi else v for i, v in enumerate(ar[k])]
ar['geo levels'] = True
arch2 = os.path.join(a.out, 'architecture-geo.json'); json.dump(dict(A, architecture=ar), open(arch2, 'w'), indent=1)
st = torch.load(a.ckpt, map_location='cpu')
if isinstance(st, dict) and 'model' in st:
    st = st.get('ema') or st['model']
st = {k.replace('module.', ''): v for k, v in st.items()}
for k, v in list(st.items()):        # zero-pad the geology Fourier weights (in, out, modes, 2) to geo_modes
    parts = k.split('.')
    if parts[0] == 'spectral_layers' and int(parts[1]) < bi and 'fourier_weight' in k and v.shape[2] < a.geo_modes:
        w = torch.zeros(v.shape[0], v.shape[1], a.geo_modes, 2, dtype=v.dtype); w[:, :, :v.shape[2]] = v; st[k] = w
ck2 = os.path.join(a.out, 'bestmodel-geo.pt'); torch.save(st, ck2)
m1, _ = load_nd(ck2, arch2, dev)
o_geo32 = run(m1, t, t('a_in'))
R['2_geo_flag_32_vs_base_maxabs'] = float(np.abs(o_geo32 - o_new).max())

# 3: finer levels of the same realisations
logV0 = np.array([np.log(b['a32'][0, 0, 0]) - b['a_in'][0, 0, 0, 0] for b in B])
for n in (64, 128):
    nest = max(float(np.abs(b['lv'][n][::n // 32, ::n // 32, ::n // 32] - b['a32']).max()) for b in B)
    a_in = torch.as_tensor(np.stack([np.log(b['lv'][n]) - lv0 for b, lv0 in zip(B, logV0)])[..., None], dtype=torch.float32, device=dev)
    o = run(m1, t, a_in)
    R[f'3_n{n}_nested_maxabs'] = nest
    R[f'3_n{n}_finite'] = bool(np.isfinite(o).all()); R[f'3_n{n}_shape'] = list(o.shape)
    R[f'3_n{n}_rel_change_vs_32'] = float(np.abs(o - o_geo32).sum() / np.abs(o_geo32).sum())
    try:
        o_base = run(m0, t, a_in); R[f'3_n{n}_base_model_rel_change'] = float(np.abs(o_base - o_new).sum() / np.abs(o_new).sum())
    except Exception as e:      # the unflagged model is not built for other input sizes
        R[f'3_n{n}_base_model'] = f'fails: {type(e).__name__}: {str(e)[:120]}'
ok = R['1_flag_off_vs_prepatch_maxabs'] == 0 and R['2_geo_flag_32_vs_base_maxabs'] == 0 and all(
    R[f'3_n{n}_finite'] and R[f'3_n{n}_nested_maxabs'] == 0 for n in (64, 128))
R['PASS'] = bool(ok)
print(json.dumps(R, indent=1)); json.dump(R, open(os.path.join(a.out, 'gates.json'), 'w'), indent=1)
