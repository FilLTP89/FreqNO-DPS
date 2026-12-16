"""Phase T1-A Complete Zero-Training Diagnostic & Pre-Launch Gate Suite.

Runs on 1 A100 (~20 min):
  Part 0 — Architectural & Bit-Identity Gates (G0a, G0b, G1-arch):
    - G0a: @geo_caps at 32^3 is bit-identical (0.0) to v3final-nd
    - G0b: @time_film & @latent_pst are bit-identical (0.0) at init, have non-zero grads, and pass R3 < 1e-6
    - G1-arch: @geo_caps + @geo_alias_free (+ grid_fix) achieves exact (<1e-4) invariance on synthetic periodic
               band-limited fields across 32^3, 64^3, and 128^3!
  Part 1 — Stage S0 Population Counterfactual (n = 50 paired on SEM3D_T1000_r130_g7/test):
    - Models: v3final-nd (ep 100), v3final-vanilla (ep 100), B14 (ep 60)
    - Inputs: 32^3, 64^3 FFT, 64^3 DCT-z (even extension), 64^3 trilinear, 64^3 real, 128^3 trilinear, 128^3 real
    - Toggles: none / skip_only (k_z <= 8) / geo_caps (k_z <= 8 + ortho <= 16)
    - Metrics: per-sample drift mean +/- 95% bootstrap CI (overall + per band), paired Delta rel_L1 vs SEM3D
  Part 2 — Timing-Jitter & Radial Lateral PGV Spectrum Diagnostic (n = 200 on SEM3D_T1000_r130_g7/test):
    - Models: v3final-nd, v3final-vanilla (ep 100), B14
    - Windowed [T_P - 0.5 s, T_S + 3.0 s] per-band (0-1, 1-2, 2-3, 3-5 Hz) lag tau_hat, sigma_tau = 1.4826*MAD,
      A_raw = ||p||/||u||, A_proj_raw, A_proj_al (time-aligned), corr_raw, corr_al, vs exp(-0.5 * w^2 * sigma_tau^2)
    - Radial 2D lateral FFT spectrum of predicted vs SEM3D PGV maps per band.
"""
import glob
import json
import math
import os
import re
import sys
import time
import h5py
import numpy as np
from scipy.fft import dct, idct
from scipy.signal import butter, filtfilt
import torch
import torch.nn.functional as F

sys.path.insert(0, '/lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track1/MIFNO/models')
from scaling import read_meta, model_inputs, HEMEWS_DEFAULTS
from nd_io import load_nd, apply_stf
from utils_ffno import resample3d
from v3_ops import travel_times

OUT = '/lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs'
os.makedirs(OUT, exist_ok=True)
S_ROOT = '/lustre/fsn1/projects/rech/yuw/upz57sx'
PT_DIR = f'{S_ROOT}/SEM3D_T1000_r130_g7/test'
LV_DIR = f'{S_ROOT}/SEM3D_T1000_r130_g7_levels/test'
M_DIR = f'{S_ROOT}/MIFNO_logs/models'
PF = 'MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film'
PA = 'MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3'

MODELS = {
    'v3final-nd': (f'{S_ROOT}/mlmc_gate/out_nd/bestmodel-geo.pt', f'{S_ROOT}/mlmc_gate/out_nd/architecture-geo.json'),
    'v3final-vanilla': (f'{M_DIR}/bestmodel-{PF}-v3final-vanilla-epochs100.pt', f'{M_DIR}/architecture-{PF}-v3final-vanilla-epochs100.json'),
    'B14': (f'{S_ROOT}/mlmc_gate/out/bestmodel-geo.pt', f'{S_ROOT}/mlmc_gate/out/architecture-geo.json'),
}


def bootstrap_ci(vals, n_boot=2000, seed=42):
    a = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def upsample_dct_z(a32, n=64):
    """Upsample 32^3 -> n^3 using periodic FFT in (x, y) and even-symmetric DCT-II in z (no z-wrap Gibbs!)."""
    t = torch.as_tensor(a32, dtype=torch.float32)[None, None]  # (1, 1, 32, 32, 32)
    # Periodic FFT along x, y to (n, n, 32)
    xy = resample3d(t, (n, n, 32))[0, 0].numpy()
    # DCT-II along z (even extension at z=0 and z=-9600), zero-pad to n, IDCT-II
    cz = dct(xy, type=2, axis=-1, norm='ortho')
    cz_pad = np.zeros((n, n, n), dtype=np.float64)
    cz_pad[..., :32] = cz * math.sqrt(n / 32.0)
    out = idct(cz_pad, type=2, axis=-1, norm='ortho')
    return out.astype(np.float32)


def upsample_fft_3d(a32, n=64):
    t = torch.as_tensor(a32, dtype=torch.float32)[None, None]
    return resample3d(t, (n, n, n))[0, 0].numpy().astype(np.float32)


def upsample_trilinear(a32, n=64):
    t = torch.as_tensor(a32, dtype=torch.float32)[None, None]
    return F.interpolate(t, size=(n, n, n), mode='trilinear', align_corners=False)[0, 0].numpy().astype(np.float32)


def set_geo_mode(model, mode):
    """Configure geo_levels / geo_caps toggles in-place on a loaded model."""
    for i in range(model.branching_index):
        sl, ml = model.spectral_layers[i], model.modif_layers[i]
        sl.same_size = True
        ml.same_size = True
        if mode == 'none':
            sl.geo_caps = False; ml.geo_caps = False
        elif mode == 'skip_only':
            sl.geo_caps = False; ml.geo_caps = True
        elif mode == 'geo_caps':
            sl.geo_caps = True; ml.geo_caps = True
        else:
            raise ValueError(mode)
    model.geo_levels = True


def run_gates(dev):
    print('=== PART 0: Pre-Launch Architectural & Bit-Identity Gates (G0a, G0b, G1-arch) ===', flush=True)
    ckpt, arch = MODELS['v3final-nd']
    m_base, c_ref = load_nd(ckpt, arch, device=dev)
    m_caps, _ = load_nd(ckpt, arch, device=dev, arch_overrides={'geo caps': True})
    m_tfilm, _ = load_nd(ckpt, arch, device=dev, strict=False, arch_overrides={'time film': True})
    m_pst, _ = load_nd(ckpt, arch, device=dev, strict=False, arch_overrides={'latent pst': True})

    # Synthetic in-dist test input
    rng = np.random.default_rng(0)
    a32 = np.clip(2400.0 + 300.0 * rng.standard_normal((32, 32, 32)), 1200.0, 4500.0).astype(np.float32)
    s = np.array([4800.0, 4800.0, -3500.0])
    M1 = np.array([0., 0., 0., 1., 0., 0.])
    M2 = np.array([0.5, -0.5, 0., 0., 0.7, 0.])

    def mk(a_arr, M_arr):
        mi = model_inputs(a_arr, s, dict(HEMEWS_DEFAULTS, dt=0.02), moment=M_arr, c_ref=c_ref,
                          fixed=False, source_basis=True)
        tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
        return tt(mi['a_in']), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']), torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev)

    inp1 = mk(a32, M1)
    inp2 = mk(a32, M2)
    inp12 = mk(a32, M1 + M2)

    with torch.no_grad():
        o_base = torch.stack(m_base(*inp1, T_out=500))
        o_caps = torch.stack(m_caps(*inp1, T_out=500))
        o_tfilm = torch.stack(m_tfilm(*inp1, T_out=500))
        o_pst = torch.stack(m_pst(*inp1, T_out=500))

    d_caps = float((o_caps - o_base).abs().max())
    d_tfilm = float((o_tfilm - o_base).abs().max())
    d_pst = float((o_pst - o_base).abs().max())

    # Check non-zero initial gradient on new modules (LatentPST difference trick & time_film_net)
    m_pst.train(); m_pst.zero_grad()
    loss_pst = sum(x.pow(2).mean() for x in m_pst(*inp1, T_out=500))
    loss_pst.backward()
    g_pst = float(m_pst.pst.net[-1].weight.grad.abs().max())

    m_tfilm.train(); m_tfilm.zero_grad()
    loss_tf = sum(x.pow(2).mean() for x in m_tfilm(*inp1, T_out=500))
    loss_tf.backward()
    g_tfilm = float(m_tfilm.time_film_net[-1].weight.grad.abs().max())

    # Check exact R3 superposition on perturbed (non-zero) LatentPST & Timewise FiLM!
    with torch.no_grad():
        m_pst.pst.net[-1].weight.fill_(0.05)
        m_tfilm.time_film_net[-1].weight.fill_(0.05)
        m_pst.eval(); m_tfilm.eval()
        r3_pst = float((torch.stack(m_pst(*inp1, T_out=500)) + torch.stack(m_pst(*inp2, T_out=500)) -
                        torch.stack(m_pst(*inp12, T_out=500))).abs().sum() /
                       torch.stack(m_pst(*inp12, T_out=500)).abs().sum())
        r3_tf = float((torch.stack(m_tfilm(*inp1, T_out=500)) + torch.stack(m_tfilm(*inp2, T_out=500)) -
                       torch.stack(m_tfilm(*inp12, T_out=500))).abs().sum() /
                      torch.stack(m_tfilm(*inp12, T_out=500)).abs().sum())

    # G1-arch: synthetic periodic band-limited field (modes k <= 6) across 32^3, 64^3, 128^3!
    m_af, _ = load_nd(ckpt, arch, device=dev, arch_overrides={
        'geo caps': True, 'geo alias free': True, 'geo alias grid': 64, 'grid fix': True
    })
    def synth_periodic(n):
        g = np.arange(n, dtype=np.float64) / n
        X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
        f = (2600.0 + 400.0 * np.cos(2*np.pi*(2*X + Z)) + 300.0 * np.sin(2*np.pi*(3*Y - 2*Z))
             + 200.0 * np.cos(2*np.pi*(4*X - 3*Y + 3*Z)))
        return f.astype(np.float32)

    a_p32, a_p64, a_p128 = synth_periodic(32), synth_periodic(64), synth_periodic(128)
    mi32 = model_inputs(a_p32, s, dict(HEMEWS_DEFAULTS, dt=0.02), moment=M1, c_ref=c_ref, fixed=False, source_basis=True)
    V0 = float(1.0 / np.mean(1.0 / a_p32.astype(np.float64)))
    tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        def eval_af(a_n):
            a_in = np.log(a_n.astype(np.float64) / V0)[..., None].astype(np.float32)
            return torch.stack(m_af(tt(a_in), tt(mi32['s_vec']), tt(mi32['cond']), tt(mi32['L_over_lam']),
                                    torch.tensor([mi32['dt_hat']], dtype=torch.float32, device=dev), T_out=500))
        o32 = eval_af(a_p32)
        o64 = eval_af(a_p64)
        o128 = eval_af(a_p128)
    g1_64 = float((o64 - o32).abs().sum() / o32.abs().sum())
    g1_128 = float((o128 - o32).abs().sum() / o32.abs().sum())

    gates = dict(
        G0a_geo_caps_32_maxdiff=d_caps,
        G0b_time_film_init_maxdiff=d_tfilm, G0b_time_film_init_grad=g_tfilm, G0b_time_film_R3=r3_tf,
        G0b_latent_pst_init_maxdiff=d_pst, G0b_latent_pst_init_grad=g_pst, G0b_latent_pst_R3=r3_pst,
        G1_alias_free_periodic_64_vs_32=g1_64, G1_alias_free_periodic_128_vs_32=g1_128,
    )
    print(json.dumps(gates, indent=2), flush=True)
    return gates


def run_s0_and_timing(dev, n_s0=50, n_jit=200):
    files = sorted(
        [f for f in glob.glob(f'{PT_DIR}/sample*.h5') if os.path.exists(f'{LV_DIR}/{os.path.basename(f)}')],
        key=lambda q: int(re.search(r'sample(\d+)', q).group(1))
    )
    print(f'\nFound {len(files)} paired test samples with exported 64/128 levels.', flush=True)
    s0_files = files[:n_s0]
    jit_files = files[:n_jit]

    # Pre-load S0 samples
    s0_data = []
    for fp in s0_files:
        bn = os.path.basename(fp)
        with h5py.File(fp, 'r') as h:
            meta = read_meta(h)
            a32 = h['a'][:].astype(np.float32)
            s = h['s'][:].astype(np.float64)
            M = h['moment'][:].astype(np.float64)
            u_gt = np.stack([h[c][:, :, ::2].astype(np.float32) for c in ('uE', 'uN', 'uZ')], axis=0)  # (3, 32, 32, 500)
        with h5py.File(f'{LV_DIR}/{bn}', 'r') as hl:
            a64_r = hl['a64'][:].astype(np.float32)
            a128_r = hl['a128'][:].astype(np.float32)
        s0_data.append(dict(
            bn=bn, meta=meta, s=s, M=M, u_gt=u_gt,
            a32=a32, a64_fft=upsample_fft_3d(a32, 64), a64_dct=upsample_dct_z(a32, 64),
            a64_tri=upsample_trilinear(a32, 64), a64_real=a64_r,
            a128_tri=upsample_trilinear(a32, 128), a128_real=a128_r,
        ))

    print('\n=== PART 1: Stage S0 Counterfactual Audit (n=50 paired, 3 models x 3 toggles x 7 inputs) ===', flush=True)
    s0_results = {}
    inputs_list = ('a64_fft', 'a64_dct', 'a64_tri', 'a64_real', 'a128_tri', 'a128_real')
    toggles = ('none', 'skip_only', 'geo_caps')
    bands = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)]
    f_500 = np.fft.rfftfreq(500, d=0.02)
    b_masks = [(f_500 >= lo) & (f_500 < hi) for lo, hi in bands]

    for mname, (ckpt, arch) in MODELS.items():
        t0 = time.time()
        # Load model with geo_levels enabled (note v3final-vanilla has 16 modes -> pad? Wait: geo_caps caps at 16!)
        m, c_ref = load_nd(ckpt, arch, device=dev, arch_overrides={'geo levels': True})
        fixed = bool(getattr(m, 'fixed_scales', False))
        sb = bool(getattr(m, 'source_basis', False))
        s0_results[mname] = {}

        # Compute 32^3 baseline predictions once (identical across all 3 toggles!)
        set_geo_mode(m, 'none')
        pred32 = []
        rl1_32 = []
        for d in s0_data:
            meta = dict(d['meta'], dt=0.02)
            mi = model_inputs(d['a32'], d['s'], meta, moment=d['M'], c_ref=c_ref, fixed=fixed, source_basis=sb)
            tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
            with torch.no_grad():
                out = m(tt(mi['a_in']), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                        torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=500)
                out = apply_stf(m, out, torch.tensor([mi['dt_hat']], device=dev))
                p = torch.stack([o[0, ..., 0] for o in out], 0).cpu().numpy() * float(mi['U'])
            pred32.append(p)
            rl1 = sum(np.abs(p[c] - d['u_gt'][c]).sum() / (np.abs(d['u_gt'][c]).sum() + 1e-30) for c in range(3))
            rl1_32.append(float(rl1))
        s0_results[mname]['rl1_32'] = bootstrap_ci(rl1_32)
        print(f'[{mname}] 32^3 rel_L1 = {s0_results[mname]["rl1_32"][0]:.4f} '
              f'[{s0_results[mname]["rl1_32"][1]:.4f}, {s0_results[mname]["rl1_32"][2]:.4f}]', flush=True)

        for tog in toggles:
            set_geo_mode(m, tog)
            s0_results[mname][tog] = {}
            for in_key in inputs_list:
                drifts, d_rl1s = [], []
                band_drifts = [[] for _ in bands]
                for idx, d in enumerate(s0_data):
                    meta = dict(d['meta'], dt=0.02)
                    mi = model_inputs(d['a32'], d['s'], meta, moment=d['M'], c_ref=c_ref, fixed=fixed, source_basis=sb)
                    V0 = 2600.0 if fixed else float(1.0 / np.mean(1.0 / d['a32'].astype(np.float64)))
                    a_in = np.log(d[in_key].astype(np.float64) / V0)[..., None].astype(np.float32)
                    tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
                    with torch.no_grad():
                        out = m(tt(a_in), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                                torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=500)
                        out = apply_stf(m, out, torch.tensor([mi['dt_hat']], device=dev))
                        p = torch.stack([o[0, ..., 0] for o in out], 0).cpu().numpy() * float(mi['U'])
                    p32 = pred32[idx]
                    dr = float(np.abs(p - p32).sum() / (np.abs(p32).sum() + 1e-30))
                    rl1 = float(sum(np.abs(p[c] - d['u_gt'][c]).sum() / (np.abs(d['u_gt'][c]).sum() + 1e-30) for c in range(3)))
                    drifts.append(dr)
                    d_rl1s.append(rl1 - rl1_32[idx])
                    # Band drift
                    Fp = np.fft.rfft(p, axis=-1); F32 = np.fft.rfft(p32, axis=-1)
                    for bi, bm in enumerate(b_masks):
                        band_drifts[bi].append(float(np.abs(Fp[..., bm] - F32[..., bm]).sum() / (np.abs(F32[..., bm]).sum() + 1e-30)))
                dr_ci = bootstrap_ci(drifts)
                dl_ci = bootstrap_ci(d_rl1s)
                s0_results[mname][tog][in_key] = dict(
                    drift_pct=[100 * x for x in dr_ci],
                    delta_rl1=list(dl_ci),
                    band_drift_pct=[round(100 * float(np.mean(bd)), 2) for bd in band_drifts],
                )
            print(f'  {mname:15s} | {tog:9s} | ' + ' | '.join(
                f'{k}:{s0_results[mname][tog][k]["drift_pct"][0]:5.1f}% (dL1 {s0_results[mname][tog][k]["delta_rl1"][0]:+.3f})'
                for k in ('a64_fft', 'a64_dct', 'a64_tri', 'a64_real', 'a128_real')
            ), flush=True)
        print(f'  ({mname} S0 done in {time.time()-t0:.1f}s)', flush=True)

    # =========================================================================
    # PART 2: Timing-Jitter (sigma_tau, A_raw vs A_al) + Radial Lateral PGV Spectrum (n = 200)
    # =========================================================================
    print(f'\n=== PART 2: Timing-Jitter & Lateral PGV Spectrum Diagnostic (n={len(jit_files)}) ===', flush=True)
    b_filters = []
    for lo, hi in bands:
        if lo == 0.0:
            b_filters.append(butter(4, hi / 25.0, btype='low'))
        else:
            b_filters.append(butter(4, [lo / 25.0, hi / 25.0], btype='band'))

    # Radial wavenumber bins on 32x32 receiver grid (cycles per 9.6 km box, kh in 0..16)
    kx = np.fft.fftfreq(32) * 32
    ky = np.fft.fftfreq(32) * 32
    KH = np.sqrt(kx[:, None]**2 + ky[None, :]**2)
    k_bins = np.arange(0.0, 16.5, 1.0)
    k_idx = np.digitize(KH, k_bins) - 1  # 0..15

    jit_results = {}
    for mname, (ckpt, arch) in MODELS.items():
        t0 = time.time()
        m, c_ref = load_nd(ckpt, arch, device=dev)
        fixed = bool(getattr(m, 'fixed_scales', False))
        sb = bool(getattr(m, 'source_basis', False))

        taus_band = [[] for _ in bands]
        a_raw_band = [[] for _ in bands]
        a_proj_raw_band = [[] for _ in bands]
        a_proj_al_band = [[] for _ in bands]
        corr_raw_band = [[] for _ in bands]
        corr_al_band = [[] for _ in bands]
        lat_p_band = [np.zeros(16, dtype=np.float64) for _ in bands]
        lat_t_band = [np.zeros(16, dtype=np.float64) for _ in bands]

        for fp in jit_files:
            with h5py.File(fp, 'r') as h:
                meta = read_meta(h)
                a32 = h['a'][:].astype(np.float32)
                s = h['s'][:].astype(np.float64)
                M = h['moment'][:].astype(np.float64)
                u_gt = np.stack([h[c][:, :, ::2].astype(np.float64) for c in ('uE', 'uN', 'uZ')], axis=0)
            mi = model_inputs(a32, s, dict(meta, dt=0.02), moment=M, c_ref=c_ref, fixed=fixed, source_basis=sb)
            tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
            with torch.no_grad():
                out = m(tt(mi['a_in']), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                        torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=500)
                out = apply_stf(m, out, torch.tensor([mi['dt_hat']], device=dev))
                p = torch.stack([o[0, ..., 0] for o in out], 0).cpu().numpy().astype(np.float64) * float(mi['U'])
                # Eikonal arrival times in seconds
                tp_s, ts_s = travel_times(torch.as_tensor(a32[None], device=dev),
                                          torch.as_tensor(s[None], dtype=torch.float32, device=dev),
                                          L=(9600., 9600., 9600.), rec_order='yx')
                tp_np = tp_s[0].cpu().numpy()  # (32, 32)
                ts_np = ts_s[0].cpu().numpy()

            # Subsample 64 receivers (8x8 stride-4) for fast exact cross-correlation per band
            iy_sub, ix_sub = np.meshgrid(np.arange(1, 32, 4), np.arange(1, 32, 4), indexing='ij')
            iy_sub, ix_sub = iy_sub.ravel(), ix_sub.ravel()

            for bi, (bf, af) in enumerate(b_filters):
                pf = filtfilt(bf, af, p, axis=-1)
                uf = filtfilt(bf, af, u_gt, axis=-1)
                # Radial 2D lateral spectrum of PGV map (per band)
                pgv_p = np.sqrt(np.sum(pf**2, axis=0)).max(axis=-1)  # (32, 32)
                pgv_t = np.sqrt(np.sum(uf**2, axis=0)).max(axis=-1)
                # Subtract spatial mean so DC doesn't dominate low k
                Fp2 = np.abs(np.fft.fft2(pgv_p - pgv_p.mean()))**2
                Ft2 = np.abs(np.fft.fft2(pgv_t - pgv_t.mean()))**2
                for kb in range(16):
                    mk = (k_idx == kb)
                    if mk.any():
                        lat_p_band[bi][kb] += Fp2[mk].mean()
                        lat_t_band[bi][kb] += Ft2[mk].mean()

                # Windowed timing jitter & aligned vs raw amplitude on 64 receivers x 3 comps
                max_lag = 15  # +/- 0.30 s at 50 Hz
                for iy, ix in zip(iy_sub, ix_sub):
                    i0 = max(0, int(round((tp_np[iy, ix] - 0.5) / 0.02)))
                    i1 = min(500, int(round((ts_np[iy, ix] + 3.0) / 0.02)))
                    if i1 - i0 < 40:
                        continue
                    pw = pf[:, iy, ix, i0:i1]  # (3, L)
                    uw = uf[:, iy, ix, i0:i1]
                    nu = np.linalg.norm(uw)
                    np_ = np.linalg.norm(pw)
                    if nu < 1e-12 or np_ < 1e-12:
                        continue
                    # 3-comp summed cross-correlation across lags [-max_lag, +max_lag]
                    best_lag, best_dot = 0, -1e30
                    for lag in range(-max_lag, max_lag + 1):
                        if lag >= 0:
                            d_ = float(np.sum(pw[:, lag:] * uw[:, :pw.shape[1] - lag]))
                        else:
                            d_ = float(np.sum(pw[:, :pw.shape[1] + lag] * uw[:, -lag:]))
                        if d_ > best_dot:
                            best_dot, best_lag = d_, lag
                    dot0 = float(np.sum(pw * uw))
                    taus_band[bi].append(best_lag * 0.02)  # seconds
                    a_raw_band[bi].append(np_ / nu)
                    a_proj_raw_band[bi].append(dot0 / (nu * nu))
                    a_proj_al_band[bi].append(best_dot / (nu * nu))
                    corr_raw_band[bi].append(dot0 / (np_ * nu))
                    corr_al_band[bi].append(best_dot / (np_ * nu))

        m_res = {}
        print(f'[{mname}] Timing-jitter & shrinkage audit ({time.time()-t0:.1f}s):', flush=True)
        for bi, (lo, hi) in enumerate(bands):
            taus = np.array(taus_band[bi])
            med_tau = float(np.median(taus))
            sigma_tau = float(1.4826 * np.median(np.abs(taus - med_tau)))
            f_mid = 0.5 * (lo + hi)
            theo_shrink = float(math.exp(-0.5 * (2 * math.pi * f_mid * sigma_tau) ** 2))
            ar = float(np.median(a_raw_band[bi]))
            apr = float(np.median(a_proj_raw_band[bi]))
            apa = float(np.median(a_proj_al_band[bi]))
            cr = float(np.median(corr_raw_band[bi]))
            ca = float(np.median(corr_al_band[bi]))
            lat_ratio = (lat_p_band[bi] / (lat_t_band[bi] + 1e-30)).tolist()
            m_res[f'{lo:g}-{hi:g}'] = dict(
                sigma_tau_ms=1e3 * sigma_tau, med_tau_ms=1e3 * med_tau,
                A_raw_med=ar, A_proj_raw_med=apr, A_proj_al_med=apa,
                corr_raw_med=cr, corr_al_med=ca, theo_exp_shrink=theo_shrink,
                lat_pgv_ratio_k0_15=[round(x, 4) for x in lat_ratio],
            )
            print(f'  {lo:g}-{hi:g} Hz: sigma_tau={1e3*sigma_tau:5.1f} ms | A_raw={ar:.3f} | '
                  f'A_proj(raw->al)={apr:.3f}->{apa:.3f} | corr(raw->al)={cr:.3f}->{ca:.3f} | '
                  f'theo_shrink={theo_shrink:.3f} | lat_PGV(k=1,4,8,12)={[round(lat_ratio[k],2) for k in (1,4,8,12)]}',
                  flush=True)
        jit_results[mname] = m_res

    return s0_results, jit_results


if __name__ == '__main__':
    dev = torch.device('cuda')
    gates = run_gates(dev)
    s0, jit = run_s0_and_timing(dev, n_s0=50, n_jit=200)
    out_path = f'{OUT}/t1a_s0_and_timing.json'
    json.dump({'gates': gates, 's0': s0, 'timing_and_lat_spec': jit}, open(out_path, 'w'), indent=2)
    print(f'\nSAVED {out_path}', flush=True)
