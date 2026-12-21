"""Comprehensive FreqNO-DPS Benchmark: Champion MIFNO (nd48_arm12_unified) vs Vanilla MIFNO
(both original 2024 MIFNO_3D and v3final-vanilla) + DPS_sensor_only baseline.

Protocol (100% controlled & fair):
  1. Calibrate per-mode spectral observation model (H_real, sigma2_real, P_u) on HEMEWS3D_val (n=400, disjoint from test)
     independently for EACH surrogate:
       - mifno_orig          : original Lehmann et al. (2024) MIFNO_3D (trained natively on 27k HEMEWS-3D)
       - v3final_vanilla     : v3 fixed-scale dv=32 twin (convolved with ramp_rise560ms.txt via OutputLayer)
       - nd48_arm12_unified  : unified dv=48 champion (convolved with ramp_rise560ms.txt via OutputLayer)
     (For v3 models on HEMEWS-3D, geology a is resampled from HEMEWS linspace(0,9600,32) onto v3's arange(32)*300 grid.)
  2. Run identical 64-step ODE FreqNO-DPS (GenCFD prior checkpoint_430000.pth, KEEP_FRAC=0.05 sparse sensors,
     identical masks & seeds across all arms) on TWO testbeds:
       - Testbed A: HEMEWS3D_test (n=64, 5% sensors, 0-6.4s)
       - Testbed B: SEM3D_rise_test rise560 (n=23, 5% sensors, 0-6.4s, native v3 NGLL=7 3-PML physics + 0.56s STF)
  3. Compute ALL FreqNO-DPS & MIFNO metrics + paired bootstrap 95% CIs + lateral PGV wavenumber spectra
     + generate fig_nr5_freqno_dps_sensors_and_spectra.png (including 2D sensor map + unobserved-sensor FFTs!).
"""
import glob, json, os, re, sys, time
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS'
sys.path.insert(0, REPO)
sys.path.append(f'{REPO}/MIFNO/models')

from utils.parser_utils import inference_args
from utils.gencfd_utils import create_denoiser
from utils.diffusion_utils import get_diffusion_scheme, get_time_step_scheduler
from train.train_states import DenoisingModelTrainState
from train.trainers import DenoisingTrainer
from dataloader.dataset import MIFNOGenCFDDataset, norm_constant_distance_Vs, Normalization
from dps.likelihoods import CombinedLikelihood, SparseSensorLikelihood, SpectralNOLikelihood
from dps.measurements import SparseSensorOperator
from diffusion.samplers import DPSOdeSampler
from solvers.ode import ExplicitEuler
from eval.mifno_helpers import build_mifno_model, mifno_prior_from_cond
from eval.sensor_utils import random_sensor_mask
from eval.metrics import myL1, myL2, significant_duration_maps_all_sensors
from nd_io import load_nd, apply_stf
from scaling import model_inputs, HEMEWS_DEFAULTS

S = '/lustre/fsn1/projects/rech/yuw/upz57sx'
OUT = f'{S}/freqno_dps_eval'
CK_DIR = f'{OUT}/checkpoints'
H_VAL = f'{S}/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0_val'
H_TEST = f'{S}/HEMEWS3D/HEMEWS3D_S32_Z32_T320_fmax5_rot0_test'
RISE_DIR = f'{S}/SEM3D_rise_test'
STF_560 = f'{REPO}/MIFNO/data/sem3d/stf/ramp_rise560ms.txt'
WM = f'{REPO}/MIFNO/logs/models'
BRAIN_FIGS = '/linkhome/rech/genuqo01/upz57sx/.gemini/antigravity-cli/brain/1881f584-bb27-42dd-a18f-bb53a772de2f/figures'

N_CAL = 400
N_HEMEWS_TEST = 64
KEEP_FRAC = 0.05
BATCH_SIZE = 4
SEED = 100
DT = 0.02

_G_LIN = np.linspace(0.0, 9600.0, 32)
_G_AR = np.arange(32) * (9600.0 / 32)
_X_AR, _Y_AR, _Z_AR = np.meshgrid(_G_AR, _G_AR, _G_AR, indexing='ij')
_PTS_AR = np.stack([_X_AR.ravel(), _Y_AR.ravel(), _Z_AR.ravel()], -1)
_X_LIN, _Y_LIN, _Z_LIN = np.meshgrid(_G_LIN, _G_LIN, _G_LIN, indexing='ij')
_PTS_LIN = np.stack([_X_LIN.ravel(), _Y_LIN.ravel(), _Z_LIN.ravel()], -1)


def resamp_lin_to_ar(a):
    return RegularGridInterpolator((_G_LIN, _G_LIN, _G_LIN), a.astype(np.float64))(_PTS_AR).reshape(32, 32, 32).astype(np.float32)


def resamp_ar_to_lin(a):
    return RegularGridInterpolator((_G_AR, _G_AR, _G_AR), a.astype(np.float64), bounds_error=False, fill_value=None)(_PTS_LIN).reshape(32, 32, 32).astype(np.float32)


def boot_diff(a, b, n_boot=5000, seed=42):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return dict(mean=float(d.mean()), ci95=[float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
                p_better=float((ms < 0).mean()))


def load_sample_raw(fp, decim=1):
    with h5py.File(fp, 'r') as h:
        a = h['a'][:32, :32, :32].astype(np.float32)
        s = h['s'][:].astype(np.float64)
        M = h['moment'][:].astype(np.float64)
        u = np.stack([h[c][:32, :32, ::decim][..., :320].astype(np.float32) for c in ('uE', 'uN', 'uZ')], 0)
    nc = norm_constant_distance_Vs(s, a)
    return a, s, M, u, float(nc)


def predict_surrogates_batch(samples, is_hemews, m_orig, a_norm_orig, m_van, cr_van, m_uni, cr_uni, dev):
    """Return physical (N, 3, 32, 32, 320) velocity predictions for all 3 surrogates."""
    N = len(samples)
    out = {k: np.empty((N, 3, 32, 32, 320), dtype=np.float32) for k in ('mifno_orig', 'v3final_vanilla', 'nd48_unified')}
    tt = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)

    # Batched forward passes (bs=8)
    for i0 in range(0, N, 8):
        sub = samples[i0:i0 + 8]
        # 1. mifno_orig (expects a on linspace(0,9600,32) normalized by ANorm, outputs u * nc)
        a_orig_b, s_orig_b, nc_b = [], [], []
        for a, s, M, _, nc in sub:
            a_use = a if is_hemews else resamp_ar_to_lin(a)
            a_orig_b.append(a_norm_orig.forward(a_use)[None])
            s_pos = s.astype(np.float32) / np.array([9600.0, 9600.0, -9600.0], dtype=np.float32)
            s_orig_b.append(np.concatenate([s_pos, M.astype(np.float32)], 0))
            nc_b.append(nc)
        cond_b = {
            'a': tt(np.stack(a_orig_b, 0)),
            's_mifno': tt(np.stack(s_orig_b, 0)),
            'angle': torch.zeros((len(sub), 3), device=dev),
        }
        with torch.no_grad():
            po = mifno_prior_from_cond(m_orig, cond_b, dev, torch.float32).cpu().numpy()
        out['mifno_orig'][i0:i0 + len(sub)] = po / np.array(nc_b, dtype=np.float32)[:, None, None, None, None]

        # 2 & 3. v3final_vanilla and nd48_unified (expect a on arange(32)*300, T_out=500 -> convolve r560 -> :320)
        for key, m_obj, cr_obj in (('v3final_vanilla', m_van, cr_van), ('nd48_unified', m_uni, cr_uni)):
            mis = []
            for a, s, M, _, _ in sub:
                a_use = resamp_lin_to_ar(a) if is_hemews else a
                mis.append(model_inputs(a_use, s, dict(HEMEWS_DEFAULTS, dt=0.02), moment=M, c_ref=cr_obj,
                                        fixed=m_obj.fixed_scales, source_basis=True))
            a_in = tt(np.stack([mi['a_in'] for mi in mis], 0))
            s_v = tt(np.stack([mi['s_vec'] for mi in mis], 0))
            c_v = tt(np.stack([mi['cond'] for mi in mis], 0))
            L_v = tt(np.stack([mi['L_over_lam'] for mi in mis], 0))
            dt_v = tt(np.array([mi['dt_hat'] for mi in mis], dtype=np.float32))
            U_v = np.array([mi['U'] for mi in mis], dtype=np.float32)[:, None, None, None, None]
            with torch.no_grad():
                o = m_obj(a_in, s_v, c_v, L_v, dt_v, T_out=500)
                o = apply_stf(m_obj, o, dt_v, stf=STF_560)
                p = torch.stack([x[..., 0] for x in o], 1).cpu().numpy() * U_v
            out[key][i0:i0 + len(sub)] = p[..., :320]
    return out


def calibrate_spectral_model(u_true_phys, u_no_phys, ncs, vel_mean, vel_std, dev):
    """Exact two-pass FreqNO-DPS spectral observation model (H_real, sigma2_real, P_u) in z-score space."""
    N = len(ncs)
    shape = (3, 32, 32, 161)
    cross = torch.zeros(shape, dtype=torch.complex128)
    auto = torch.zeros(shape, dtype=torch.float64)
    vm = torch.as_tensor(vel_mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1, 1)
    vs = torch.as_tensor(vel_std, dtype=torch.float32, device=dev).view(1, 3, 1, 1, 1)
    eps = 1e-8

    for i0 in range(0, N, 16):
        nc = torch.as_tensor(ncs[i0:i0 + 16], dtype=torch.float32, device=dev).view(-1, 1, 1, 1, 1)
        u = (torch.as_tensor(u_true_phys[i0:i0 + 16], dtype=torch.float32, device=dev) * nc - vm) / (vs + eps)
        un = (torch.as_tensor(u_no_phys[i0:i0 + 16], dtype=torch.float32, device=dev) * nc - vm) / (vs + eps)
        Fu = torch.fft.rfftn(u, dim=(-3, -2, -1), norm='ortho')
        Fun = torch.fft.rfftn(un, dim=(-3, -2, -1), norm='ortho')
        cross += (Fun * torch.conj(Fu)).sum(0).cpu().to(torch.complex128)
        auto += (torch.abs(Fu) ** 2).sum(0).cpu().double()
    P_u = (auto / N).to(torch.float32)
    valid = auto > 1e-12
    H_real = torch.zeros(shape, dtype=torch.float64)
    H_real[valid] = cross[valid].real / auto[valid]
    H_real = H_real.to(torch.float32)

    resid_sq = torch.zeros(shape, dtype=torch.float64)
    H_dev = H_real.to(dev)
    for i0 in range(0, N, 16):
        nc = torch.as_tensor(ncs[i0:i0 + 16], dtype=torch.float32, device=dev).view(-1, 1, 1, 1, 1)
        u = (torch.as_tensor(u_true_phys[i0:i0 + 16], dtype=torch.float32, device=dev) * nc - vm) / (vs + eps)
        un = (torch.as_tensor(u_no_phys[i0:i0 + 16], dtype=torch.float32, device=dev) * nc - vm) / (vs + eps)
        Fu = torch.fft.rfftn(u, dim=(-3, -2, -1), norm='ortho')
        Fun = torch.fft.rfftn(un, dim=(-3, -2, -1), norm='ortho')
        r = Fun - H_dev.unsqueeze(0) * Fu
        resid_sq += (torch.abs(r) ** 2).sum(0).cpu().double()
    sigma2_real = (resid_sq / N).to(torch.float32)
    return dict(H_real=H_real, sigma2_real=sigma2_real, P_u=P_u)


def compute_all_metrics(pred_phys, targ_phys, ncs):
    """Compute both FreqNO-DPS metrics (rMAE, rRMSE, rFFT bands, D5-95) AND MIFNO metrics (rel_L1, PGV, lateral PGV)."""
    N = pred_phys.shape[0]
    nc_arr = np.asarray(ncs, dtype=np.float64)[:, None, None, None, None]
    pred_sc = pred_phys.astype(np.float64) * nc_arr
    targ_sc = targ_phys.astype(np.float64) * nc_arr

    # rMAE / rRMSE (FreqNO-DPS eval/generate.py exact formula, eps=1e-2 in norm_cst space)
    p_flat = pred_sc.reshape(N, 3, -1); t_flat = targ_sc.reshape(N, 3, -1)
    rel = (p_flat - t_flat) / (np.abs(t_flat) + 1e-2)
    rmae_ps = myL1(rel, axis=2).mean(axis=1)
    rrmse_ps = myL2(rel, axis=2).mean(axis=1)

    # 3-comp rel_L1 (MIFNO metric) + PGV bias
    rl1_ps, pgv_bias_ps, pgv_abs_ps = [], [], []
    for i in range(N):
        rl1_ps.append(float(sum(np.abs(pred_phys[i, c] - targ_phys[i, c]).sum() / (np.abs(targ_phys[i, c]).sum() + 1e-30) for c in range(3))))
        pgv_p = np.sqrt(np.sum(pred_phys[i] ** 2, 0)).max(-1)
        pgv_t = np.sqrt(np.sum(targ_phys[i] ** 2, 0)).max(-1)
        lr = np.log10((pgv_p + 1e-12) / (pgv_t + 1e-12))
        pgv_bias_ps.append(float(lr.mean())); pgv_abs_ps.append(float(np.median(np.abs(lr))))

    # rFFT bands (0-1, 1-2, 2-5 Hz) matching eval/generate.py
    freqs = np.fft.rfftfreq(320, d=DT)
    def band_mags(x5d):
        m_lo = (freqs >= 0.0) & (freqs <= 1.0)
        m_mi = (freqs > 1.0) & (freqs <= 2.0)
        m_hi = (freqs > 2.0) & (freqs <= 5.0)
        mag = np.abs(np.fft.rfft(x5d, axis=-1))
        return mag[..., m_lo].mean(-1).mean(1), mag[..., m_mi].mean(-1).mean(1), mag[..., m_hi].mean(-1).mean(1)
    t_lo, t_mi, t_hi = band_mags(targ_phys)
    p_lo, p_mi, p_hi = band_mags(pred_phys)
    rfft_lo = ((p_lo - t_lo) / (t_lo + 1e-12)).mean(axis=(1, 2))
    rfft_mi = ((p_mi - t_mi) / (t_mi + 1e-12)).mean(axis=(1, 2))
    rfft_hi = ((p_hi - t_hi) / (t_hi + 1e-12)).mean(axis=(1, 2))

    # Significant duration D5-95
    D_t, _, _ = significant_duration_maps_all_sensors(targ_phys, dt=DT)
    D_p, _, _ = significant_duration_maps_all_sensors(pred_phys, dt=DT)
    sd_err = np.abs(np.nanmean(D_p.reshape(N, -1), axis=1) - np.nanmean(D_t.reshape(N, -1), axis=1))

    # Lateral PGV wavenumber power ratio (k=1..14)
    kx = np.fft.fftfreq(32) * 32; ky = np.fft.fftfreq(32) * 32
    k_idx = np.digitize(np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2), np.arange(0., 16.5, 1.)) - 1
    lp, lt = np.zeros(16), np.zeros(16)
    for i in range(N):
        pp = np.sqrt(np.sum(pred_phys[i] ** 2, 0)).max(-1)
        pt = np.sqrt(np.sum(targ_phys[i] ** 2, 0)).max(-1)
        Fp2 = np.abs(np.fft.fft2(pp - pp.mean())) ** 2
        Ft2 = np.abs(np.fft.fft2(pt - pt.mean())) ** 2
        for kb in range(16):
            mk = (k_idx == kb)
            if mk.any():
                lp[kb] += Fp2[mk].mean(); lt[kb] += Ft2[mk].mean()
    lat_ratio = (lp / (lt + 1e-30)).tolist()

    return dict(
        rel_L1=float(np.mean(rl1_ps)),
        rMAE=float(np.mean(rmae_ps)),
        rRMSE=float(np.mean(rrmse_ps)),
        rFFT_low=float(np.mean(rfft_lo)),
        rFFT_mid=float(np.mean(rfft_mi)),
        rFFT_high=float(np.mean(rfft_hi)),
        SD595_err=float(np.mean(sd_err)),
        log10_pgv=float(np.mean(pgv_bias_ps)),
        abs_pgv_med=float(np.mean(pgv_abs_ps)),
        lat_pgv_ratio=[round(x, 4) for x in lat_ratio],
        per_sample=dict(
            rel_L1=[float(x) for x in rl1_ps],
            rMAE=[float(x) for x in rmae_ps],
            rFFT_high=[float(x) for x in rfft_hi],
            SD595_err=[float(x) for x in sd_err],
        ),
    )


def run_dps_arms(test_name, files, decim, is_hemews, m_orig, a_norm_orig, m_van, cr_van, m_uni, cr_uni,
                 spec_models, denoise_fn, scheme, tspan, vel_mean, vel_std, dev):
    print(f'\n================ TESTBED: {test_name} (N={len(files)}, keep={KEEP_FRAC}) ================', flush=True)
    samples = [load_sample_raw(fp, decim=decim) for fp in files]
    u_true = np.stack([x[3] for x in samples], 0)
    ncs = np.array([x[4] for x in samples], dtype=np.float32)

    t0 = time.time()
    preds_no = predict_surrogates_batch(samples, is_hemews, m_orig, a_norm_orig, m_van, cr_van, m_uni, cr_uni, dev)
    print(f'  Deterministic NO forward passes done in {time.time()-t0:.1f}s', flush=True)

    # Pre-generate IDENTICAL sparse 5% masks for every sample (fixed seed)
    rng_mask = torch.Generator(device='cpu').manual_seed(SEED + (0 if is_hemews else 777))
    masks_all = []
    for i in range(len(files)):
        flat = torch.zeros(32 * 32, dtype=torch.float32)
        n_keep = max(1, int(round(KEEP_FRAC * 32 * 32)))
        perm = torch.randperm(32 * 32, generator=rng_mask)[:n_keep]
        flat[perm] = 1.0
        masks_all.append(flat.view(1, 1, 32, 32, 1).expand(1, 3, 32, 32, 1).clone())
    masks_all = torch.cat(masks_all, 0)  # (N, 3, 32, 32, 1)

    vm = torch.as_tensor(vel_mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1, 1)
    vs = torch.as_tensor(vel_std, dtype=torch.float32, device=dev).view(1, 3, 1, 1, 1)
    eps = 1e-8

    results = {'n': len(files), 'keep_frac': KEEP_FRAC, 'deterministic': {}, 'dps': {}}
    for k in ('mifno_orig', 'v3final_vanilla', 'nd48_unified'):
        results['deterministic'][k] = compute_all_metrics(preds_no[k], u_true, ncs)
        m = results['deterministic'][k]
        print(f'  [DET] {k:18s}: relL1={m["rel_L1"]:.4f} rMAE={m["rMAE"]:.4f} rFFT(lo/mi/hi)={m["rFFT_low"]:+.3f}/{m["rFFT_mid"]:+.3f}/{m["rFFT_high"]:+.3f} D595={m["SD595_err"]:.3f}s PGV={m["log10_pgv"]:+.3f} lat_k8={m["lat_pgv_ratio"][8]:.2f}', flush=True)

    # Run 4 DPS arms with IDENTICAL masks and IDENTICAL initial diffusion seeds
    dps_arms = [
        ('DPS_sensor_only', 'mifno_orig', 0.0),
        ('FreqNO_DPS_orig', 'mifno_orig', 0.35),
        ('FreqNO_DPS_v3van', 'v3final_vanilla', 0.35),
        ('FreqNO_DPS_champ', 'nd48_unified', 0.35),
    ]
    gen_store = {}
    dummy_mask = torch.ones((1, 3, 32, 32, 1), device=dev)
    sensor_op = SparseSensorOperator(mask=dummy_mask).to(dev)
    lk_obs = SparseSensorLikelihood(operator=sensor_op, sigma_obs=0.01)

    for arm_name, no_key, lam_no in dps_arms:
        sm = spec_models[no_key]
        lk_NO = SpectralNOLikelihood(H=sm['H_real'].to(dev), sigma2_NO=sm['sigma2_real'].to(dev), P_u=sm['P_u'].to(dev))
        likelihood = CombinedLikelihood(likelihood_NO=lk_NO, likelihood_obs=lk_obs)
        dps = DPSOdeSampler(
            input_shape=(3, 32, 32, 320), scheme=scheme, denoise_fn=denoise_fn, tspan=tspan,
            likelihood=likelihood, apply_denoise_at_end=True, device=dev, dtype=torch.float32,
            lambda_sensor=23000.0, lambda_NO=lam_no, integrator=ExplicitEuler(terminal_only=True),
        )
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        t_arm = time.time()
        gen_phys_list = []
        for i0 in range(0, len(files), BATCH_SIZE):
            B = min(BATCH_SIZE, len(files) - i0)
            nc_b = torch.as_tensor(ncs[i0:i0 + B], dtype=torch.float32, device=dev).view(B, 1, 1, 1, 1)
            targ_z = (torch.as_tensor(u_true[i0:i0 + B], dtype=torch.float32, device=dev) * nc_b - vm) / (vs + eps)
            uno_z = (torch.as_tensor(preds_no[no_key][i0:i0 + B], dtype=torch.float32, device=dev) * nc_b - vm) / (vs + eps)
            sensor_op.set_mask(masks_all[i0:i0 + B].to(dev))
            y_obs = sensor_op(targ_z)
            with torch.enable_grad():
                gen_z = dps.generate(num_samples=B, y=(uno_z, y_obs), cond=None).detach()
            gen_phys = ((gen_z * (vs + eps) + vm) / nc_b).cpu().numpy()
            gen_phys_list.append(gen_phys)
            del gen_z, targ_z, uno_z, y_obs
            torch.cuda.empty_cache()
        gen_all = np.concatenate(gen_phys_list, 0)
        gen_store[arm_name] = gen_all
        results['dps'][arm_name] = compute_all_metrics(gen_all, u_true, ncs)
        m = results['dps'][arm_name]
        print(f'  [DPS] {arm_name:18s}: relL1={m["rel_L1"]:.4f} rMAE={m["rMAE"]:.4f} rFFT(lo/mi/hi)={m["rFFT_low"]:+.3f}/{m["rFFT_mid"]:+.3f}/{m["rFFT_high"]:+.3f} D595={m["SD595_err"]:.3f}s PGV={m["log10_pgv"]:+.3f} lat_k8={m["lat_pgv_ratio"][8]:.2f} ({time.time()-t_arm:.0f}s)', flush=True)

    # Paired bootstrap CIs (Champion DPS vs Vanilla DPS, Sensor-only, and Deterministic Champion)
    p_ch = results['dps']['FreqNO_DPS_champ']['per_sample']
    p_v3 = results['dps']['FreqNO_DPS_v3van']['per_sample']
    p_or = results['dps']['FreqNO_DPS_orig']['per_sample']
    p_so = results['dps']['DPS_sensor_only']['per_sample']
    p_dc = results['deterministic']['nd48_unified']['per_sample']
    results['paired_ci'] = {
        'dps_champ_vs_v3van_relL1': boot_diff(p_ch['rel_L1'], p_v3['rel_L1']),
        'dps_champ_vs_orig_relL1': boot_diff(p_ch['rel_L1'], p_or['rel_L1']),
        'dps_champ_vs_sensor_relL1': boot_diff(p_ch['rel_L1'], p_so['rel_L1']),
        'dps_champ_vs_det_champ_relL1': boot_diff(p_ch['rel_L1'], p_dc['rel_L1']),
        'dps_champ_vs_v3van_rMAE': boot_diff(p_ch['rMAE'], p_v3['rMAE']),
        'dps_champ_vs_orig_rMAE': boot_diff(p_ch['rMAE'], p_or['rMAE']),
        'dps_champ_vs_det_champ_rFFThi_abs': boot_diff(np.abs(p_ch['rFFT_high']), np.abs(p_dc['rFFT_high'])),
    }
    for k, d in results['paired_ci'].items():
        print(f'  CI {k:34s}: d={d["mean"]:+.4f} {np.round(d["ci95"],4).tolist()} P={d["p_better"]:.3f}', flush=True)

    # Save sample 0 visualization bundle
    vis = dict(
        a=samples[0][0], s=samples[0][1], u_true=u_true[0], mask=masks_all[0, 0, :, :, 0].numpy(),
        det_orig=preds_no['mifno_orig'][0], det_v3van=preds_no['v3final_vanilla'][0], det_champ=preds_no['nd48_unified'][0],
        dps_sensor=gen_store['DPS_sensor_only'][0], dps_orig=gen_store['FreqNO_DPS_orig'][0],
        dps_v3van=gen_store['FreqNO_DPS_v3van'][0], dps_champ=gen_store['FreqNO_DPS_champ'][0],
    )
    return results, vis


def main():
    dev = torch.device('cuda')
    os.makedirs(OUT, exist_ok=True)

    # 1. Load GenCFD unconditional prior
    sys.argv = ['cmp']
    args = inference_args()
    args.compile = False; args.task = 'superresolver'; args.sampling_steps = 64
    prior = create_denoiser(
        args=args, input_channels=3, out_channels=3, spatial_resolution=(32, 32, 320),
        time_cond=False, device=dev, dtype=torch.float32, buffer_dict=None,
    )
    trainer = DenoisingTrainer(
        model=prior, optimizer=None, device=dev, ema_decay=args.ema_decay,
        store_ema=True, track_memory=False, use_mixed_precision=False, is_compiled=False,
    )
    state = DenoisingModelTrainState.restore_from_checkpoint(
        f'{CK_DIR}/checkpoint_430000.pth', model=prior.denoiser, optimizer=None,
    )
    denoise_fn = trainer.inference_fn_from_state_dict(
        state, use_ema=True, denoiser=prior.denoiser, task='superresolver', lead_time=False,
    )
    scheme = get_diffusion_scheme(args, dev)
    tspan = get_time_step_scheduler(args=args, scheme=scheme, device=dev, dtype=torch.float32)

    # Stats + original MIFNO geology normalizer
    zs = np.load(f'{CK_DIR}/vel_zscore_stats_train.npz')
    vel_mean, vel_std = zs['mean'].astype(np.float32), zs['std'].astype(np.float32)
    a_mean = np.load(f'{H_TEST}/a_mean.npy')[:32, :32, :32]
    a_std = np.load(f'{H_TEST}/a_std.npy')[:32, :32, :32]
    a_norm_orig = Normalization(1, norm_type='normal', x_mean=a_mean, x_std=4 * a_std)

    # 2. Load all 3 MIFNO surrogates
    m_orig = build_mifno_model(dev, torch.float32, ckpt_path=f'{REPO}/checkpoints/mifno_3d_S32_T320.pt').eval()
    m_van, cr_van = load_nd(
        f'{WM}/bestmodel-MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film-v3final-vanilla-epochs100.pt',
        f'{WM}/architecture-MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film-v3final-vanilla-epochs100.json',
        device=dev,
    )
    m_uni, cr_uni = load_nd(
        f'{S}/track1_outputs/unified/bestmodel-mlmc-nd48_arm12_unified.pt',
        f'{S}/track1_outputs/unified/architecture-mlmc-nd48_arm12_unified.json',
        device=dev,
    )

    # 3. Calibrate per-mode spectral observation models on HEMEWS3D_val (n=400, disjoint from test!)
    print(f'=== Step 1: Calibrating Spectral Models on HEMEWS3D_val (N={N_CAL}) ===', flush=True)
    val_files = sorted(glob.glob(f'{H_VAL}/sample*.h5'), key=lambda q: int(re.search(r'sample(\d+)', q).group(1)))[:N_CAL]
    val_samples = [load_sample_raw(fp, decim=1) for fp in val_files]
    val_u = np.stack([x[3] for x in val_samples], 0)
    val_ncs = np.array([x[4] for x in val_samples], dtype=np.float32)
    val_preds = predict_surrogates_batch(val_samples, True, m_orig, a_norm_orig, m_van, cr_van, m_uni, cr_uni, dev)

    spec_models = {}
    spec_curves = {'freqs_hz': np.fft.rfftfreq(320, d=DT).tolist()}
    for k in ('mifno_orig', 'v3final_vanilla', 'nd48_unified'):
        sm = calibrate_spectral_model(val_u, val_preds[k], val_ncs, vel_mean, vel_std, dev)
        spec_models[k] = sm
        torch.save(sm, f'{OUT}/spectral_model_{k}.pt')
        # Frequency-averaged H(f) and SNR(f) = |H|^2 P_u / sigma2_NO
        H_f = sm['H_real'].mean(dim=(0, 1, 2)).numpy()
        Pu_f = sm['P_u'].mean(dim=(0, 1, 2)).numpy()
        s2_f = sm['sigma2_real'].mean(dim=(0, 1, 2)).numpy()
        snr_f = (H_f ** 2 * Pu_f) / (s2_f + 1e-12)
        spec_curves[k] = dict(H_f=H_f.tolist(), snr_f=snr_f.tolist(), s2_f=s2_f.tolist(), Pu_f=Pu_f.tolist())
        f_hz = np.fft.rfftfreq(320, d=DT)
        m1 = (f_hz >= 0.2) & (f_hz <= 1.0); m2 = (f_hz > 1.0) & (f_hz <= 2.0); m3 = (f_hz > 2.0) & (f_hz <= 5.0)
        print(f'  Calibrated {k:16s}: mean H(0-1/1-2/2-5 Hz) = {H_f[m1].mean():.3f} / {H_f[m2].mean():.3f} / {H_f[m3].mean():.3f} | SNR = {snr_f[m1].mean():.2f} / {snr_f[m2].mean():.2f} / {snr_f[m3].mean():.2f}', flush=True)
    del val_samples, val_u, val_preds

    # 4. Run Testbed A (HEMEWS3D_test, n=64) and Testbed B (SEM3D_rise_test rise560, n=23)
    h_test_files = sorted(glob.glob(f'{H_TEST}/sample*.h5'), key=lambda q: int(re.search(r'sample(\d+)', q).group(1)))[:N_HEMEWS_TEST]
    r560_files = sorted(glob.glob(f'{RISE_DIR}/rise560_*.h5'))

    res_hem, vis_hem = run_dps_arms('HEMEWS3D_test', h_test_files, 1, True, m_orig, a_norm_orig, m_van, cr_van, m_uni, cr_uni,
                                    spec_models, denoise_fn, scheme, tspan, vel_mean, vel_std, dev)
    res_r560, vis_r560 = run_dps_arms('SEM3D_rise560', r560_files, 2, False, m_orig, a_norm_orig, m_van, cr_van, m_uni, cr_uni,
                                      spec_models, denoise_fn, scheme, tspan, vel_mean, vel_std, dev)

    all_out = dict(spectral_curves=spec_curves, HEMEWS3D_test=res_hem, SEM3D_rise560=res_r560)
    # Strip bulky per_sample only for compact print, keep full in json!
    json.dump(all_out, open(f'{OUT}/freqno_dps_cmp_results.json', 'w'), indent=2)
    np.savez(f'{OUT}/vis_hemews0.npz', **vis_hem)
    np.savez(f'{OUT}/vis_rise560_0.npz', **vis_r560)
    print(f'\nSAVED {OUT}/freqno_dps_cmp_results.json + vis npz files', flush=True)

    # 5. Generate Publication Figure (fig_nr5_freqno_dps_sensors_and_spectra.png)
    # Show native v3 SEM3D_rise560 sample 0 (and quantitative panels for BOTH HEMEWS3D_test & SEM3D_rise560!)
    # WITH 2D sensor map (all 5% observed sensors + 3 unobserved test sensors U1, U2, U3) + time traces + |FFT(f)|!
    vis = vis_r560
    mask = vis['mask']  # (32, 32), 1=observed
    sx, sy = vis['s'][0] / 1000.0, vis['s'][1] / 1000.0
    xs = (np.arange(32) + 0.5) * (9.6 / 32)
    ys = (np.arange(32) + 0.5) * (9.6 / 32)
    XX, YY = np.meshgrid(xs, ys)
    dist = np.sqrt((XX - sx) ** 2 + (YY - sy) ** 2)

    # Pick 3 UNOBSERVED sensors (mask == 0) at near (~1.8 km), mid (~4.2 km), far (~6.8 km)
    def pick_unobs(target_d):
        cand = np.where(mask == 0)
        ds_ = np.abs(dist[cand] - target_d)
        idx = int(np.argmin(ds_))
        return int(cand[0][idx]), int(cand[1][idx]), float(dist[cand[0][idx], cand[1][idx]])
    u_sensors = [
        ('U1 (Near)', *pick_unobs(1.8), '#d32f2f'),
        ('U2 (Mid)', *pick_unobs(4.2), '#1565c0'),
        ('U3 (Far)', *pick_unobs(6.8), '#2e7d32'),
    ]

    plt.rcParams.update({'font.size': 8.2, 'axes.titlesize': 9.0, 'axes.labelsize': 8.0,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'})
    fig = plt.figure(figsize=(15.6, 13.6), dpi=190)
    gs_top = GridSpec(2, 4, figure=fig, left=0.06, right=0.98, top=0.915, bottom=0.52, wspace=0.28, hspace=0.30)
    gs_bot = GridSpec(2, 3, figure=fig, left=0.06, right=0.98, top=0.43, bottom=0.055, wspace=0.25, hspace=0.34)
    fig.suptitle('FreqNO-DPS (5% Sparse Sensors + GenCFD Prior): Champion MIFNO (nd48_arm12_unified) vs. Vanilla MIFNO',
                 fontsize=12.0, fontweight='bold', y=0.972)

    # Top Row Col 0: 2D Sensor Location Map (surface Vs + 5% observed dots + epicenter + U1, U2, U3!)
    ax = fig.add_subplot(gs_top[:, 0])
    vs_top = vis['a'][:, :, -1].T / 1000.0  # [y, x] km/s
    im = ax.imshow(vs_top, origin='lower', extent=[0, 9.6, 0, 9.6], cmap='terrain', alpha=0.82)
    oy, ox = np.where(mask > 0.5)
    ax.scatter(xs[ox], ys[oy], s=18, c='white', edgecolor='k', lw=0.7, label='Observed (5%, 51/1024)', zorder=4)
    ax.scatter([sx], [sy], marker='*', s=130, c='gold', edgecolor='k', lw=0.8, label='Epicenter', zorder=6)
    for lbl, iy, ix, col in u_sensors:
        ax.scatter([xs[ix]], [ys[iy]], marker='D', s=70, c=col, edgecolor='white', lw=1.0, zorder=7)
        ax.text(xs[ix] + 0.22, ys[iy] + 0.18, f'{lbl.split()[0]}\n({dist[iy,ix]:.1f} km)', fontsize=7.2, fontweight='bold',
                color='k', bbox=dict(boxstyle='round,pad=0.14', fc='white', ec=col, lw=0.9, alpha=0.9))
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('Surface Vs (km/s)', fontsize=7.5)
    ax.set_xlabel('East x (km)'); ax.set_ylabel('North y (km)')
    ax.set_title('A. Sensor Map & Unobserved Targets\n(SEM3D rise560_129004, 5% cov.)', fontweight='bold')
    ax.legend(fontsize=6.9, loc='lower left', framealpha=0.92)

    # Top Row Cols 1-3: Time traces (row 0) & Fourier amplitude spectra |FFT(f)| (row 1) at U1, U2, U3!
    t_ax = np.arange(320) * DT
    f_ax = np.fft.rfftfreq(320, d=DT)
    f_mk = f_ax <= 5.0
    curves = [
        ('SEM3D Truth', vis['u_true'][2], 'k', '-', 1.7),
        ('Det. Vanilla (v3)', vis['det_v3van'][2], '#9e9e9e', ':', 1.2),
        ('Det. Champion', vis['det_champ'][2], '#ef6c00', '--', 1.3),
        ('FreqNO-DPS + Vanilla', vis['dps_v3van'][2], '#1565c0', '-', 1.25),
        ('FreqNO-DPS + Champion', vis['dps_champ'][2], '#004d40', '-', 1.45),
    ]
    for ci, (lbl, iy, ix, col) in enumerate(u_sensors):
        ax_t = fig.add_subplot(gs_top[0, ci + 1])
        ax_f = fig.add_subplot(gs_top[1, ci + 1])
        for cname, arr, cc, ls, lw in curves:
            tr = arr[iy, ix]
            ax_t.plot(t_ax, tr, color=cc, ls=ls, lw=lw, label=cname if ci == 0 else None, alpha=0.92)
            spec = np.abs(np.fft.rfft(tr)) * DT
            ax_f.semilogy(f_ax[f_mk], spec[f_mk] + 1e-6, color=cc, ls=ls, lw=lw, alpha=0.92)
        ax_t.set_title(f'{lbl} — r = {dist[iy, ix]:.1f} km (uZ)', fontweight='bold', color=col)
        ax_t.set_xlabel('Time (s)'); ax_t.grid(True, alpha=0.3)
        if ci == 0:
            ax_t.set_ylabel('Velocity uZ (m/s)')
            ax_t.legend(fontsize=6.4, loc='upper right', ncol=1, framealpha=0.9)
        ax_f.set_xlabel('Frequency (Hz)'); ax_f.set_xlim(0, 5.0); ax_f.grid(True, alpha=0.3, which='both')
        ax_f.axvspan(2.0, 5.0, color='#fff3e0', alpha=0.45, zorder=0)
        if ci == 0:
            ax_f.set_ylabel('|FFT(uZ)| (m/s·Hz⁻¹)')
        ax_f.set_title(f'Fourier Spectrum |FFT| at {lbl.split()[0]} (2–5 Hz shaded)', fontsize=8.2)

    # Bottom Row: Quantitative Comparison Panels!
    # Panel B: Spectral Calibration SNR(f) & H(f) on HEMEWS3D_val
    ax = fig.add_subplot(gs_bot[0, 0])
    f_hz = np.array(spec_curves['freqs_hz']); mk = (f_hz >= 0.1) & (f_hz <= 5.0)
    for k, lbl, cc, ls in [
        ('mifno_orig', 'MIFNO_orig (2024, native)', '#7b1fa2', '--'),
        ('v3final_vanilla', 'v3final-vanilla (0-shot)', '#1565c0', ':'),
        ('nd48_unified', 'Champion nd48_uni (0-shot)', '#004d40', '-'),
    ]:
        ax.plot(f_hz[mk], np.array(spec_curves[k]['H_f'])[mk], color=cc, ls=ls, lw=2.0, label=lbl)
    ax.axhline(1.0, color='k', ls=':', lw=0.8)
    ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Transfer Function H(f)')
    ax.set_title('B. Spectral Transfer H(f) (HEMEWS3D_val, n=400)', fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=6.8)

    # Panel C: Spectral Bias rFFT_high (2-5 Hz) — Deterministic Collapse vs FreqNO-DPS Recovery!
    ax = fig.add_subplot(gs_bot[0, 1])
    cats = ['Det.\nOrig', 'Det.\nv3-Van', 'Det.\nChamp', 'DPS\nSens.', 'DPS+\nOrig', 'DPS+\nv3-Van', 'DPS+\nChamp']
    def get_vals(res_d, met):
        return [
            res_d['deterministic']['mifno_orig'][met],
            res_d['deterministic']['v3final_vanilla'][met],
            res_d['deterministic']['nd48_unified'][met],
            res_d['dps']['DPS_sensor_only'][met],
            res_d['dps']['FreqNO_DPS_orig'][met],
            res_d['dps']['FreqNO_DPS_v3van'][met],
            res_d['dps']['FreqNO_DPS_champ'][met],
        ]
    xb = np.arange(len(cats)); wb = 0.36
    ax.bar(xb - wb/2, get_vals(res_hem, 'rFFT_high'), wb, color='#5c6bc0', label='HEMEWS3D_test (n=64)')
    ax.bar(xb + wb/2, get_vals(res_r560, 'rFFT_high'), wb, color='#00796b', label='SEM3D rise560 (n=23, v3)')
    ax.axhline(0.0, color='k', lw=1.0)
    ax.set_xticks(xb); ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel('2–5 Hz Spectral Bias rFFT_high (0=exact)')
    ax.set_title('C. 2–5 Hz Spectral Bias: Deterministic vs. FreqNO-DPS', fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=6.8)

    # Panel D: Lateral PGV Wavenumber Power (k=1..14) breaking the 0.35x deterministic ceiling!
    ax = fig.add_subplot(gs_bot[0, 2])
    ks = np.arange(1, 14)
    ax.plot(ks, [res_r560['deterministic']['v3final_vanilla']['lat_pgv_ratio'][k] for k in ks], ':', color='#1565c0', lw=1.8, label='Det. v3-Vanilla')
    ax.plot(ks, [res_r560['deterministic']['nd48_unified']['lat_pgv_ratio'][k] for k in ks], '--', color='#ef6c00', lw=2.0, label='Det. Champion')
    ax.plot(ks, [res_r560['dps']['DPS_sensor_only']['lat_pgv_ratio'][k] for k in ks], 'o:', color='#757575', lw=1.5, ms=4, label='DPS Sensor-Only')
    ax.plot(ks, [res_r560['dps']['FreqNO_DPS_v3van']['lat_pgv_ratio'][k] for k in ks], 's-', color='#1565c0', lw=1.9, ms=4.5, label='FreqNO-DPS + v3-Van')
    ax.plot(ks, [res_r560['dps']['FreqNO_DPS_champ']['lat_pgv_ratio'][k] for k in ks], 'D-', color='#004d40', lw=2.2, ms=5, label='FreqNO-DPS + Champ')
    ax.axhline(1.0, color='k', ls=':', lw=0.9, label='SEM3D Truth (1.0×)')
    ax.set_xlabel('Lateral Wavenumber k (cycles / 9.6 km)'); ax.set_ylabel('Pred / SEM3D Lateral PGV Power')
    ax.set_title('D. Breaking the Deterministic High-k Ceiling (rise560)', fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=6.4, ncol=2)

    # Bottom Row Row 1: Overall Accuracy (rel_L1 & rMAE) + Significant Duration D5-95 Error!
    ax = fig.add_subplot(gs_bot[1, 0])
    ax.bar(xb - wb/2, get_vals(res_hem, 'rel_L1'), wb, color='#5c6bc0', label='HEMEWS3D_test (n=64)')
    ax.bar(xb + wb/2, get_vals(res_r560, 'rel_L1'), wb, color='#00796b', label='SEM3D rise560 (n=23)')
    ax.set_xticks(xb); ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel('3-Comp Rel. L1 (lower better)')
    ax.set_title('E. Waveform Accuracy (Rel. L1, 5% Sensors)', fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=6.8)

    ax = fig.add_subplot(gs_bot[1, 1])
    ax.bar(xb - wb/2, get_vals(res_hem, 'rMAE'), wb, color='#5c6bc0', label='HEMEWS3D_test (n=64)')
    ax.bar(xb + wb/2, get_vals(res_r560, 'rMAE'), wb, color='#00796b', label='SEM3D rise560 (n=23)')
    ax.set_xticks(xb); ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel('FreqNO-DPS rMAE (lower better)')
    ax.set_title('F. FreqNO-DPS Pointwise rMAE (5% Sensors)', fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=6.8)

    ax = fig.add_subplot(gs_bot[1, 2])
    ax.bar(xb - wb/2, get_vals(res_hem, 'SD595_err'), wb, color='#5c6bc0', label='HEMEWS3D_test (n=64)')
    ax.bar(xb + wb/2, get_vals(res_r560, 'SD595_err'), wb, color='#00796b', label='SEM3D rise560 (n=23)')
    ax.set_xticks(xb); ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel('|Δ D5–95| Significant Duration Error (s)')
    ax.set_title('G. Significant Duration D5–95 Error (s)', fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=6.8)

    plt.savefig(f'{OUT}/fig_nr5_freqno_dps_sensors_and_spectra.png', dpi=190)
    plt.savefig(f'{BRAIN_FIGS}/fig_nr5_freqno_dps_sensors_and_spectra.png', dpi=190)
    plt.close(fig)
    print(f'SAVED {BRAIN_FIGS}/fig_nr5_freqno_dps_sensors_and_spectra.png', flush=True)
    print('=== FREQNO_DPS_CMP_DONE ===', flush=True)


if __name__ == '__main__':
    main()
