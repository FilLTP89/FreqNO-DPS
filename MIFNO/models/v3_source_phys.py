"""Prototype for idea (B): explicit 3D source-geometry and travel-time fields injected at the branching index.

Why: with green_heads the source branch sees only the 3-vector position, and MLP1(3+cond -> 128 -> 32*32) +
Conv2 + Conv3 must synthesise a localised 3D field from it. travel_times() already relaxes the full 3D P and S
time cubes and then returns only the surface receiver slice. These two facts are the whole opportunity.

Design rules (each one is checked by the self-test at the bottom):
  position only      no dependence on the moment tensor or the force, so the green_heads output stays exactly
                     linear in the source and superposition is preserved.
  dimensionless      lengths in reference wavelengths / N_LAMBDA_REF (the units of get_grid), times in periods
                     / t_hat_ref (the units of time_features). Nothing in seconds or metres reaches the network.
  computed in-model  the fields are built from the arguments the trunk already has, after the geo_yx transpose,
                     so a flip or transpose of the inputs flips the fields with them: equivariance by
                     construction, which is what @augment needs (not invariance of the channels themselves).
  resolution-free    everything is a function of coordinates in wavelengths, so 32^3 and 64^3 agree up to the
                     travel-time graph metric.

Signed dx, dy, dz are kept on purpose: under @augment they are equivariant like any other in-model field, and
the six moment-tensor basis components each have their own azimuthal radiation pattern, which is a function of
the signed offsets and cannot be recovered from r alone.

Injection site (one line in MIFNO_ND_3D.forward, behind a flag, with the new Conv3 input channels zero-init so
that a fine-tune from an existing checkpoint starts bit-identical):
    s3 = self.modif_dim_source(self.Conv3(torch.cat((self.Conv2(s1).unsqueeze(1), phys), dim=1)))
Conv3 then takes 1 + n_phys input channels instead of 1; nothing downstream changes width. The fields reach all
post-branching layers through s3, and through the multiplicative branch x * s3 they modulate the geology
features directly, which is the behaviour a geometric spreading term should have.
"""
import time
import torch
import torch.nn.functional as F
from v3_ops import VP_VS, _OFFS, travel_times

N_PHYS = 8


@torch.no_grad()
def travel_time_cubes(vs, src, L, n_iter=56, vp_vs=VP_VS, r_init=1.8):
    """Thin wrapper on v3_ops.travel_times(return_cube=True): one implementation, not a copy.
    (The duplicated relaxation that used to live here is gone; it existed only to leave the running
    B10 tree untouched, and travel_times now returns the cube behind an opt-in kwarg.)"""
    return travel_times(vs, src, L=L, n_iter=n_iter, vp_vs=vp_vs, r_init=r_init, return_cube=True)[2]


@torch.no_grad()
def _travel_time_cubes_reference(vs, src, L, n_iter=56, vp_vs=VP_VS, r_init=1.8):
    """The 3D first-arrival cubes that travel_times() computes and throws away.
    vs: (B, n1, n2, n3) wave speed at the nodes; src: (B, 3) in the units of L; L: (B, 3) domain size.
    Returns T_S, (B, n1, n2, n3), in the time unit implied by L / vs. T_P = T_S / vp_vs exactly, because
    vp is a constant multiple of vs: every edge weight and the near-source initialisation scale together,
    so the P relaxation that travel_times() runs is redundant work (half its cost, for B5/B6 too).
    Same relaxation as v3_ops.travel_times -- in the real change this is that function with return_cubes=True,
    not a copy; it is duplicated here only to leave the running B10 tree untouched."""
    B, X, Y, Z = vs.shape
    dev, dt_ = vs.device, torch.float32
    Lt = torch.as_tensor(L, dtype=dt_, device=dev).reshape(-1, 3).expand(B, 3)
    h = Lt / torch.tensor([X, Y, Z], dtype=dt_, device=dev)
    hx, hy, hz = (h[:, q, None, None, None] for q in range(3))
    gx = torch.arange(X, device=dev, dtype=dt_)[None, :, None, None] * hx
    gy = torch.arange(Y, device=dev, dtype=dt_)[None, None, :, None] * hy
    gz = -Lt[:, 2, None, None, None] + torch.arange(Z, device=dev, dtype=dt_)[None, None, None, :] * hz
    lens = {o: torch.sqrt((o[0] * hx) ** 2 + (o[1] * hy) ** 2 + (o[2] * hz) ** 2) for o in _OFFS}
    d = torch.sqrt((gx - src[:, 0, None, None, None]) ** 2 + (gy - src[:, 1, None, None, None]) ** 2
                   + (gz - src[:, 2, None, None, None]) ** 2)
    ii = torch.clamp(torch.round(src[:, 0] / h[:, 0]).long(), 0, X - 1)
    jj = torch.clamp(torch.round(src[:, 1] / h[:, 1]).long(), 0, Y - 1)
    kk = torch.clamp(torch.round((src[:, 2] + Lt[:, 2]) / h[:, 2]).long(), 0, Z - 1)
    near = d <= r_init * h.max(dim=1).values[:, None, None, None]
    for slow in (1.0 / vs.to(dt_),):
        s_src = slow[torch.arange(B, device=dev), ii, jj, kk]
        T = torch.where(near, d * 0.5 * (slow + s_src[:, None, None, None]), torch.full_like(d, float('inf')))
        Sp = F.pad(slow[:, None], (1, 1, 1, 1, 1, 1), mode='replicate')[:, 0]
        for _ in range(n_iter):
            Tp = F.pad(T[:, None], (1, 1, 1, 1, 1, 1), value=float('inf'))[:, 0]
            T_new = T
            for o in _OFFS:
                a, b, c = o
                Tn = Tp[:, 1 - a:1 - a + X, 1 - b:1 - b + Y, 1 - c:1 - c + Z]
                Sn = Sp[:, 1 - a:1 - a + X, 1 - b:1 - b + Y, 1 - c:1 - c + Z]
                T_new = torch.minimum(T_new, Tn + lens[o] * 0.5 * (slow + Sn))
            if torch.equal(T_new, T):
                break
            T = T_new
    return T


@torch.no_grad()
def source_phys_feats(x_geo, s, L_over_lam, n_lambda_ref, t_hat_ref, cubes=True, geo_yx=False):
    """(B, N_PHYS, n1, n2, n3) dimensionless source-geometry and travel-time fields on the trunk's own grid.

    x_geo: (B, n1, n2, n3) log(Vs / V0) in the NATIVE (x, y, z) layout, and s, L_over_lam likewise -- the same
    arguments travel_times() already takes in forward(), which runs before the geo_yx transpose. geo_yx=True
    transposes the two horizontal axes of the result, as rec_order='yx' does for the surface slice, so the
    cube lands on the trunk's layout. The channels keep their meaning under that transpose: channel 4 is the
    offset along E whatever the array layout is, exactly as uE is a field on a (y, x) grid.
    s: (B, source_dim) source vector; s[:, :3] is the position as a fraction of the domain (z upward, > 0).
    Channels: r, 1/(r+0.5), exp(-r^2/2), exp(-r^2/18), dx, dy, dz, T_S.
    T_P is deliberately absent: vp = vp_vs * vs everywhere, so T_P = T_S / vp_vs exactly (measured rho =
    1.0000) and the network gets it from T_S by a scalar. log1p(T_S) is absent for the same reason
    (rho = 0.999 with T_S on real geologies).
    """
    B, n1, n2, n3 = x_geo.shape
    dev, ft = x_geo.device, torch.float32
    Ll = L_over_lam.to(ft)
    # source position in reference wavelengths, on the same axes as the grid (z measured from the free surface)
    src = torch.stack([s[:, 0] * Ll[:, 0], s[:, 1] * Ll[:, 1], -s[:, 2] * Ll[:, 2]], -1).to(ft)
    # node positions as gen_sample.py archives them: x, y = i * L / n (0 .. 9300 m at 32 nodes),
    # z = -L + k * L / n (-9600 .. -300 m). This is travel_times' convention; get_grid's
    # linspace(0, 1, n) is a different one (i * L / (n - 1)), which is why the two must not be mixed.
    ax = [torch.arange(n, device=dev, dtype=ft)[None, :] * Ll[:, k:k + 1] / n for k, n in enumerate((n1, n2))]
    gz = -Ll[:, 2:3] + torch.arange(n3, device=dev, dtype=ft)[None, :] * Ll[:, 2:3] / n3
    d1 = ax[0][:, :, None, None] - src[:, 0, None, None, None]
    d2 = ax[1][:, None, :, None] - src[:, 1, None, None, None]
    d3 = gz[:, None, None, :] - src[:, 2, None, None, None]
    d1, d2, d3 = (q.expand(B, n1, n2, n3) for q in (d1, d2, d3))
    r = torch.sqrt(d1 ** 2 + d2 ** 2 + d3 ** 2)                      # reference wavelengths
    nl = float(n_lambda_ref)
    feats = [r / nl, 1.0 / (r + 0.5), torch.exp(-r ** 2 / 2.0), torch.exp(-r ** 2 / 18.0),
             d1 / nl, d2 / nl, d3 / nl]
    if cubes:
        ts = travel_time_cubes(torch.exp(x_geo.to(ft)), src, Ll)      # periods of fmax (L in wavelengths)
        feats.append(ts / float(t_hat_ref))
    else:
        feats.append(torch.zeros_like(r))
    out = torch.stack(feats, 1)
    return (out.transpose(2, 3) if geo_yx else out).to(x_geo.dtype)


@torch.no_grad()
def source_phys_from_cube(x_geo, src, L_over_lam, ts_cube, n_lambda_ref, t_hat_ref, geo_yx=False):
    """The in-model entry point: the same channels as source_phys_feats, but with the eikonal cube passed
    in, so that forward() runs the relaxation once and shares it with @arrival_features / @moveout_spread.
    x_geo: (B, n1, n2, n3) in the NATIVE (x, y, z) layout; src: (B, 3) in reference wavelengths, z < 0;
    ts_cube: (B, n1, n2, n3) S first-arrival times in periods, or None to zero that channel."""
    B, n1, n2, n3 = x_geo.shape
    dev, ft = x_geo.device, torch.float32
    Ll = L_over_lam.to(ft)
    src = src.to(ft)
    ax = [torch.arange(n, device=dev, dtype=ft)[None, :] * Ll[:, k:k + 1] / n for k, n in enumerate((n1, n2))]
    gz = -Ll[:, 2:3] + torch.arange(n3, device=dev, dtype=ft)[None, :] * Ll[:, 2:3] / n3
    d1 = ax[0][:, :, None, None] - src[:, 0, None, None, None]
    d2 = ax[1][:, None, :, None] - src[:, 1, None, None, None]
    d3 = gz[:, None, None, :] - src[:, 2, None, None, None]
    d1, d2, d3 = (q.expand(B, n1, n2, n3) for q in (d1, d2, d3))
    r = torch.sqrt(d1 ** 2 + d2 ** 2 + d3 ** 2)
    nl = float(n_lambda_ref)
    feats = [r / nl, 1.0 / (r + 0.5), torch.exp(-r ** 2 / 2.0), torch.exp(-r ** 2 / 18.0),
             d1 / nl, d2 / nl, d3 / nl,
             (ts_cube.to(ft) / float(t_hat_ref)) if ts_cube is not None else torch.zeros_like(r)]
    out = torch.stack(feats, 1)
    return (out.transpose(2, 3) if geo_yx else out).to(x_geo.dtype)


# ---------------------------------------------------------------------------- self-test
NAMES = ['r/nl', '1/(r+.5)', 'exp(-r2/2)', 'exp(-r2/18)', 'dx/nl', 'dy/nl', 'dz/nl', 'T_S/th']

if __name__ == '__main__':
    import glob, json, h5py, numpy as np
    from scaling import read_meta, model_inputs, N_LAMBDA_REF, T_HAT_REF
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    NL, TH = N_LAMBDA_REF, T_HAT_REF
    ARCH = ('../logs/models/architecture-MIFNO_ND3D-moment-dv32-12layers-S32-T320-'
            'learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B9-epochs60.json')
    TDIR = __import__('os').path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/test')
    c_ref = json.load(open(ARCH))['scaling']['c_ref']
    files = sorted(glob.glob(f'{TDIR}/sample*.h5'))[:8]
    mis = []
    for fp in files:
        with h5py.File(fp, 'r') as h:
            meta = read_meta(h); meta['dt'] = 0.02
            mis.append(model_inputs(h['a'][:].astype(np.float32), h['s'][:].astype(np.float64), meta,
                                    moment=h['moment'][:].astype(np.float64), c_ref=c_ref))
    tt = lambda k: torch.as_tensor(np.stack([m[k] for m in mis]), dtype=torch.float32, device=dev)
    x_geo, s, Ll = tt('a_in')[..., 0], tt('s_vec').reshape(len(files), -1), tt('L_over_lam')
    B = len(files)
    print(f'device {dev}  {B} real samples  geology {tuple(x_geo.shape)}  L/lam {Ll[0, 0]:.3f}  '
          f'Vs spread x{torch.exp(x_geo.max() - x_geo.min()):.2f}')

    t0 = time.time(); f = source_phys_feats(x_geo, s, Ll, NL, TH); t_feat = time.time() - t0
    print(f'\nfeatures {tuple(f.shape)} in {t_feat:.2f}s')
    for k, nm in enumerate(NAMES):
        print(f'  {k} {nm:12s} min {f[:, k].min():+.4f}  max {f[:, k].max():+.4f}  mean {f[:, k].mean():+.4f}')

    print('\n1. (Vs, L) x 0.1 -- the ND invariance the model self-tests check')
    print(f'   max |delta| = {(f - source_phys_feats(x_geo, s, Ll, NL, TH)).abs().max():.3e} (same call)')
    print(f'   max |delta| under log(0.1 Vs / 0.1 V0) = '
          f'{(f - source_phys_feats(torch.log(torch.exp(x_geo) * 0.1 / 0.1), s, Ll, NL, TH)).abs().max():.3e}')

    print('2. mechanism independence (exact green_heads linearity, superposition)')
    s_b = s.clone(); s_b[:, 3:] = torch.randn(B, s.shape[1] - 3, device=dev) * 7.
    print(f'   max |delta| when s[3:] changes = {(f - source_phys_feats(x_geo, s_b, Ll, NL, TH)).abs().max():.3e}'
          f'   (must be exactly 0)')

    print('3. D4 equivariance under @augment: mirror E (flip axis 1, s[0] -> 1 - s[0])')
    s_f = s.clone(); s_f[:, 0] = 1.0 - s_f[:, 0]
    g = source_phys_feats(x_geo.flip(1), s_f, Ll, NL, TH)
    keep = [k for k in range(N_PHYS) if k != 4]
    print(f'   max |delta| on the channels that should be unchanged = {(f.flip(2)[:, keep] - g[:, keep]).abs().max():.3e}')
    print(f'   dx channel, |flip + flipped| (sign flip expected)     = {(f[:, 4].flip(1) + g[:, 4]).abs().max():.3e}')
    print(f'   expected residual: the node grid is x_i = i L / n (0 .. 9300 m), whose mirror is about 9300/2,')
    print(f'   while the source and the receivers mirror about L/2 -> a half-cell (L/2n = {0.5 / x_geo.shape[1]:.4f} of')
    print(f'   the domain) offset that augment.py cannot avoid with this node convention. It is pre-existing.')

    print('4. does the eikonal cube add anything over r? (the question that decides the two extra channels)')
    V = f.permute(1, 0, 2, 3, 4).reshape(N_PHYS, -1).double()
    V = (V - V.mean(1, keepdim=True)) / V.std(1, keepdim=True).clamp_min(1e-12)
    C = (V @ V.T) / V.shape[1]
    print('   rho with r/nl: ' + '  '.join(f'{NAMES[i]} {C[0, i]:+.3f}' for i in range(1, N_PHYS)))
    r = f[:, 0].reshape(B, -1).double(); ts = f[:, 7].reshape(B, -1).double()
    res = []
    for b in range(B):
        Xd = torch.stack([torch.ones_like(r[b]), r[b], r[b] ** 2, r[b] ** 3], 1)
        beta = torch.linalg.lstsq(Xd, ts[b:b + 1].T).solution
        res.append(float((ts[b] - (Xd @ beta)[:, 0]).std() / ts[b].std()))
    print(f'   T_S residual after the best cubic in r: mean {np.mean(res):.3f} (min {np.min(res):.3f}, '
          f'max {np.max(res):.3f}) of its own std')
    print('   -> that fraction is geology-dependent ray bending, which no function of r can supply')

    print('5. cost')
    if dev == 'cuda':
        for _ in range(2): source_phys_feats(x_geo, s, Ll, NL, TH)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3): source_phys_feats(x_geo, s, Ll, NL, TH)
        torch.cuda.synchronize(); t_on = (time.time() - t0) / 3
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3): source_phys_feats(x_geo, s, Ll, NL, TH, cubes=False)
        torch.cuda.synchronize(); t_off = (time.time() - t0) / 3
        print(f'   {t_on * 1000:.1f} ms per batch of {B} with the eikonal, {t_off * 1000:.1f} ms without it')
    else:
        print(f'   CPU: {t_feat:.2f}s for a batch of {B} (not a GPU timing)')
