"""Gates for the Step 3 opt-in upgrades, before any training is launched.

  @source_phys  8 dimensionless source-geometry fields (v3_source_phys) added to the source embedding at the
                branching index through a zero-initialised projection.
  @grid_fix     get_grid samples i/n like the archived nodes, and @augment mirrors the geology with the
                registration-exact shift-by-1 instead of a plain flip.

  1.  OFF is bit-identical: a checkpoint loaded into a source_phys=True model must give EXACTLY the same
      output as the same checkpoint in a source_phys=False model (0.000e+00, not "small").
  2.  travel_times(return_cube=True) must not move the surface slice the running chains use.
  3.  The layer acts once phys_proj is non-zero.
  4.  ND invariance: (Vs, L) x 0.1 leaves the inputs -- and so the output -- unchanged.
  5.  M0 linearity (exactly 2.0) and superposition, with both flags on.
  6.  dt gate: 100 Hz decimated vs 50 Hz, < 0.5 %.
  7.  Resolution: the same weights accept a 64^3 geology and a 640-sample window. NOTE the receiver grid of
      the OUTPUT is set by list_D1/list_D2 (32 in every v3 config), not by the input, so this gate shows the
      input path and the time axis are resolution-free; the 64^3 OUTPUT check is train.py's self-test 2,
      which rebuilds the D-lists (it printed (2, 64, 64, 640, 1) in the B13 smoke).
  8.  grid_fix acts, and the exact mirror is registration-correct on every plane but the one the node
      convention cannot hold (D4 gate).
  9.  THE BUNDLE: all four opt-in flags at once (@arrival_features + @moveout_spread + @source_phys +
      @grid_fix) on a from-scratch model. The invariants are architectural, not weight-dependent, so random
      weights are a valid test -- and this is the only configuration in which arrival features and the
      moveout alignment coexist, which is the case the aligned-frame fix exists for.
"""
import glob, json, os
import numpy as np, h5py, torch
from scaling import read_meta, model_inputs
from nd_io import load_nd
from v3_ops import travel_times
from v3_source_phys import source_phys_feats, source_phys_from_cube, N_PHYS, NAMES
from augment import d4_transform

ARCH = ('../logs/models/architecture-MIFNO_ND3D-moment-dv32-12layers-S32-T320-'
        'learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B9-epochs60.json')
CKPT = ARCH.replace('architecture-', 'bestmodel-').replace('.json', '.pt')
TDIR = os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/test')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)   # gates 3 and 5 randomise a projection and a mechanism: seeded, so a rerun is a
                       # regression test on exact numbers and not only on the exact-zero gates
c_ref = json.load(open(ARCH))['scaling']['c_ref']

files = sorted(glob.glob(f'{TDIR}/sample*.h5'))[:4]
mis, raw = [], []
for fp in files:
    with h5py.File(fp, 'r') as h:
        meta = read_meta(h); meta['dt'] = 0.02
        raw.append((h['a'][:].astype(np.float32), h['s'][:].astype(np.float64),
                    h['moment'][:].astype(np.float64), meta))
        mis.append(model_inputs(raw[-1][0], raw[-1][1], meta, moment=raw[-1][2], c_ref=c_ref))
t = lambda k: torch.as_tensor(np.stack([q[k] for q in mis]), dtype=torch.float32, device=dev)
a_in, s_vec, Ll, dth, cond = t('a_in'), t('s_vec').reshape(len(files), -1), t('L_over_lam'), t('dt_hat'), t('cond')
B = len(files)
rel = lambda x, y: max(float((p - q).abs().max()) for p, q in zip(x, y))
nrm = lambda x: max(float(p.abs().max()) for p in x)

print('=' * 74)
print(f'Step 3 gates -- {dev}, {B} real samples, geology {tuple(a_in.shape[1:4])}')

m_off, _ = load_nd(CKPT, ARCH, dev)
m_on, _ = load_nd(CKPT, ARCH, dev, strict=False, arch_overrides={'source phys': True})
m_gf, _ = load_nd(CKPT, ARCH, dev, strict=False, arch_overrides={'source phys': True, 'grid fix': True})
n_new = sum(p.numel() for p in m_on.phys_proj.parameters())
print(f'   phys_proj adds {n_new:,} parameters ({100 * n_new / sum(p.numel() for p in m_off.parameters()):.2f} % of the trunk)')

with torch.no_grad():
    o_off = m_off(a_in, s_vec, cond, Ll, dth, T_out=500)
    o_on = m_on(a_in, s_vec, cond, Ll, dth, T_out=500)
d1 = rel(o_off, o_on)
print('=' * 74)
print(f'1. @source_phys ON with a zero-init projection vs OFF: max |diff| = {d1:.3e}'
      f'   [gate: exactly 0]   {"PASS" if d1 == 0.0 else "FAIL"}')

src = torch.stack([s_vec[:, 0] * Ll[:, 0], s_vec[:, 1] * Ll[:, 1], -s_vec[:, 2] * Ll[:, 2]], -1)
vs = torch.exp(a_in[..., 0])
tp0, ts0 = travel_times(vs, src, L=Ll, rec_order='yx')
tp1, ts1, cube = travel_times(vs, src, L=Ll, rec_order='yx', return_cube=True)
d2 = max(float((tp0 - tp1).abs().max()), float((ts0 - ts1).abs().max()))
print(f'2. travel_times(return_cube=True) vs the running call: max |diff| = {d2:.3e}'
      f'   [gate: exactly 0]   {"PASS" if d2 == 0.0 else "FAIL"}')

# 3. the layer acts once the projection is not zero
with torch.no_grad():
    torch.nn.init.normal_(m_on.phys_proj[-1].weight, std=0.02)
    o_act = m_on(a_in, s_vec, cond, Ll, dth, T_out=500)
    torch.nn.init.zeros_(m_on.phys_proj[-1].weight)
print(f'3. the fields reach the output once phys_proj is non-zero: max |diff| = {rel(o_off, o_act):.3e}'
      f'   (relative {rel(o_off, o_act) / nrm(o_off):.3e})   [gate: > 0]'
      f'   {"PASS" if rel(o_off, o_act) > 0 else "FAIL"}')

# from here on the gated model carries BOTH flags and a trained-looking projection
with torch.no_grad():
    torch.nn.init.normal_(m_gf.phys_proj[-1].weight, std=0.02)

print('=' * 74)
f_ref = source_phys_feats(a_in[..., 0], s_vec, Ll, m_gf.n_lambda_ref, m_gf.t_hat_ref)
f_nd = source_phys_feats(torch.log(torch.exp(a_in[..., 0]) * 0.1 / 0.1), s_vec, Ll, m_gf.n_lambda_ref, m_gf.t_hat_ref)
s_mech = s_vec.clone(); s_mech[:, 3:] = torch.randn(B, s_vec.shape[1] - 3, device=dev) * 7.
f_mech = source_phys_feats(a_in[..., 0], s_mech, Ll, m_gf.n_lambda_ref, m_gf.t_hat_ref)
print(f'4. ND invariance of the fields under (Vs, L) x 0.1: max |diff| = {(f_ref - f_nd).abs().max():.3e}')
print(f'   mechanism independence (s[3:] randomised):        max |diff| = {(f_ref - f_mech).abs().max():.3e}'
      f'   [gate: exactly 0]   {"PASS" if float((f_ref - f_mech).abs().max()) == 0.0 else "FAIL"}')
print(f'   shared-eikonal path vs the self-contained one:    max |diff| = '
      f'{(f_ref - source_phys_from_cube(a_in[..., 0], src, Ll, cube, m_gf.n_lambda_ref, m_gf.t_hat_ref)).abs().max():.3e}')

print('=' * 74)
s2 = s_vec.clone(); s2[:, 3:] *= 2.0
with torch.no_grad():
    oa = m_gf(a_in, s_vec, cond, Ll, dth, T_out=500)
    ob = m_gf(a_in, s2, cond, Ll, dth, T_out=500)
r = [float((y / (x + 1e-30)).abs().median()) for x, y in zip(oa, ob)]
print(f'5. 2x moment -> output ratio (median per component): {[round(v, 6) for v in r]}   [gate: 2.0]')
sA = s_vec.clone(); sA[:, 3:] = 0; sA[:, 3] = 1.
sB = s_vec.clone(); sB[:, 3:] = 0; sB[:, 5] = 1.
sC = s_vec.clone(); sC[:, 3:] = 0; sC[:, 3] = 1.; sC[:, 5] = 1.
with torch.no_grad():
    uA, uB, uC = (m_gf(a_in, q, cond, Ll, dth, T_out=500) for q in (sA, sB, sC))
sup = max(float((x + y - z).abs().max() / max(float(z.abs().max()), 1e-30)) for x, y, z in zip(uA, uB, uC))
print(f'   superposition |G(A)+G(B)-G(A+B)| / |G(A+B)| = {sup:.3e}')

with torch.no_grad():
    o50 = m_gf(a_in, s_vec, cond, Ll, dth, T_out=500)
    o100 = m_gf(a_in, s_vec, cond, Ll, dth * 0.5, T_out=1000)
num = sum(float((x[..., ::2, :] - y).abs().sum()) for x, y in zip(o100, o50))
den = sum(float(y.abs().sum()) for y in o50)
print(f'6. dt gate (100 Hz decimated vs 50 Hz): {100 * num / den:.3f} %   [gate: < 0.5 %]'
      f'   {"PASS" if 100 * num / den < 0.5 else "FAIL"}')

up = lambda q: torch.nn.functional.interpolate(q[..., 0].unsqueeze(1), scale_factor=2, mode='trilinear',
                                               align_corners=False)[:, 0].unsqueeze(-1)
try:
    with torch.no_grad():
        o64 = m_gf(up(a_in), s_vec, cond, Ll, dth, T_out=640)
    print(f'7. same weights on a 64^3 geology / 640 samples: output {tuple(o64[0].shape)}   PASS'
          f'   (receiver grid comes from list_D, not the input -- see the docstring)')
except Exception as e:
    print(f'7. 64^3 / 640 FAILED: {type(e).__name__}: {e}')

print('=' * 74)
with torch.no_grad():
    o_gf0 = m_off(a_in, s_vec, cond, Ll, dth, T_out=500)
    m_off.grid_fix = True
    o_gf1 = m_off(a_in, s_vec, cond, Ll, dth, T_out=500)
    m_off.grid_fix = False
print(f'8. @grid_fix acts on get_grid: max |diff| = {rel(o_gf0, o_gf1):.3e} (relative '
      f'{rel(o_gf0, o_gf1) / nrm(o_gf0):.3e})   [gate: > 0]   {"PASS" if rel(o_gf0, o_gf1) > 0 else "FAIL"}')

a0, s0, M0, meta0 = raw[0]
L0 = (meta0['Lx'], meta0['Ly'])
n = a0.shape[0]
zz = np.zeros((32, 32, 8), dtype=np.float32)
for name, kw in (('augment.py as it ships', {}), ('@grid_fix exact mirror', {'exact_mirror': True})):
    ap, sp, Mp, *_ = d4_transform(a0, s0, M0, zz, zz, zz, flipE=True, L=L0, **kw)
    # the registration test: the mirrored geology must equal the geology sampled at L - x, which for the
    # archived nodes x_i = i L / n is node n - i. Plane 0 needs the node at x = L, which does not exist.
    want = np.stack([a0[(n - j) % n] for j in range(n)])
    per_plane = [float(np.abs(ap[j] - want[j]).max()) for j in range(n)]
    exact = sum(1 for v in per_plane[1:] if v == 0.0)
    print(f'   {name:24s}: planes 1..{n - 1} exact {exact}/{n - 1}, '
          f'max |diff| off those planes {max(per_plane[1:]):.3e}, plane 0 {per_plane[0]:.3e}')
print('=' * 74)

print('=' * 74)
print('9. the bundle: @arrival_features + @moveout_spread + @source_phys + @grid_fix, from scratch')
from mifno_nd_model import MIFNO_ND_3D
A = json.load(open(ARCH))['architecture']
iv = lambda k: [int(v) for v in A[k]]
torch.manual_seed(0)
mb = MIFNO_ND_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                 int(A['dv']), output_dim=1, source_dim=int(A['source dim']),
                 branching_index=int(A['branching index']), n_layers=int(A['nlayers']),
                 n_time_freqs=int(A['n time freqs']), n_coord_freqs=int(A['n coord freqs']),
                 use_film=bool(A['film']), time_features=A.get('time features') is not False,
                 t_hat_ref=float(json.load(open(ARCH))['scaling'].get('t_hat_ref') or 32.0),
                 geo_yx=True, arrival_feats=True, moveout_spread=True, source_phys=True, grid_fix=True,
                 spectral_head=True, f_cut=float(A.get('f cut') or 1.2), green_heads=6).to(dev).eval()
with torch.no_grad():
    torch.nn.init.normal_(mb.phys_proj[-1].weight, std=0.02)   # a trained-looking projection, not the zero-init
    ob = mb(a_in, s_vec, cond, Ll, dth, T_out=500)
    s2b = s_vec.clone(); s2b[:, 3:] *= 2.0
    ob2 = mb(a_in, s2b, cond, Ll, dth, T_out=500)
    uA, uB, uC = (mb(a_in, q, cond, Ll, dth, T_out=500) for q in (sA, sB, sC))
    o50b = mb(a_in, s_vec, cond, Ll, dth, T_out=500)
    o100b = mb(a_in, s_vec, cond, Ll, dth * 0.5, T_out=1000)
rb = [float((y / (x + 1e-30)).abs().median()) for x, y in zip(ob, ob2)]
supb = max(float((x + y - z).abs().max() / max(float(z.abs().max()), 1e-30)) for x, y, z in zip(uA, uB, uC))
numb = sum(float((x[..., ::2, :] - y).abs().sum()) for x, y in zip(o100b, o50b))
denb = sum(float(y.abs().sum()) for y in o50b)
print(f'   output {tuple(ob[0].shape)}   2x moment ratio {[round(v, 6) for v in rb]}   [gate: 2.0]')
print(f'   superposition {supb:.3e}')
print(f'   dt gate {100 * numb / denb:.3f} %   [gate: < 0.5 %]   {"PASS" if 100 * numb / denb < 0.5 else "FAIL"}')
# the aligned-frame arithmetic, checked directly on the expression the forward now uses
srcb = torch.stack([s_vec[:, 0] * Ll[:, 0], s_vec[:, 1] * Ll[:, 1], -s_vec[:, 2] * Ll[:, 2]], -1)
tpb, tsb = travel_times(torch.exp(a_in[..., 0]), srcb, L=Ll, rec_order='yx')
tsh = (0.92 * tpb - 0.75).clamp_min(0.0)
print(f'   t_shift spans {float(tsh.min()):.2f} to {float(tsh.max()):.2f} periods of fmax '
      f'({float(tsh.max()) / 5.0:.2f} s at 5 Hz) -- the error the aligned frame removes')
print(f'   aligned P arrival after the shift: min {float((tpb - tsh).min()):.3f}, '
      f'max {float((tpb - tsh).max()):.3f} periods (was {float(tpb.min()):.3f} to {float(tpb.max()):.3f})')
print('=' * 74)
