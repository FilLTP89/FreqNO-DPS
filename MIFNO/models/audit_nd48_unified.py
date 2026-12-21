"""Fast 1-A100 Complete Audit of nd48_arm12_unified (2040972) + Diagnosis of the +0.036 Unseen 128^3 Shift
+ Snapshot Comparison Figure (fig_new11_unified_nd48_audit_and_snapshots.png) + Panel-A polish of fig_new10.

Computes and saves /lustre/fsn1/projects/rech/yuw/upz57sx/track1_outputs/unified/nd48_unified_audit.json:
  1. Paired bootstrap 95% CIs (n=400, 5000 resamples) vs v3final-nd48, arm12_resinv_ampfilm,
     arm12_xy2d_polar, v3final-vanilla, v3final-nd, plus self-resolution CIs (64 vs 32, 128 vs 32, 128 vs 64).
  2. Exact Physics Gates (Strict G1 32->64 & 32->128, R3 moment/force/cross superposition, 100 vs 50 Hz dt)
     for BOTH bestmodel (EMA) and latest['model'] (raw step-2018 weights).
  3. Exact n=50 output-level waveform drift (a64_fft, a64_tri, a64_real, a128_fft, a128_tri, a128_real).
  4. Root-cause diagnosis of the +0.036 unseen 128^3 shift:
     - Grid-operator exactness check on REAL 128^3 data: model(a128_real) vs model(LP16(a128_real) @ 32^3)
     - Counterfactual decomposition (n=50) across:
         a32, a64_fft, a64_real, a128_fft, a128_lp16_on_32, a128_z_from_32 (swapping ONLY the 1D z-profile
         back to a32!), a128_dc_from_32 (swapping ONLY the scalar DC mean back to a32!), a128_real
       evaluated for nd48_arm12_unified (EMA), nd48_arm12_unified (RAW), AND arm12_resinv_ampfilm!
     - n=400 per-sample correlation of Delta_L1(128 - 32) with vertical contrast, DC shift, 1D z-profile LP16
       shift, and full 3D LP16 shift.
  5. Timing-jitter & lateral PGV wavenumber power (n=100, exact match to t1c_verify_final.py).
  6. Generates fig_new11_unified_nd48_audit_and_snapshots.png (copied to brain figures/) and fixes
     Panel A xlim label clipping on fig_new10_xy2d_polar_ab.png (reading from t2_xy2d_polar_ab.json).
"""
import glob
import json
import os
import re
import sys
import h5py
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models')
from nd_io import load_nd, apply_stf
from scaling import read_meta, model_inputs, HEMEWS_DEFAULTS
from utils_ffno import resample3d
from v3_ops import travel_times

S = '/lustre/fsn1/projects/rech/yuw/upz57sx'
W_MODELS = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/models'
UNI = f'{S}/track1_outputs/unified'
ARMS = f'{S}/track1_outputs/arms'
FEV = f'{S}/track1_outputs/final_eval'
T2 = f'{S}/track2_xy2d_outputs'
PT_DIR = f'{S}/SEM3D_T1000_r130_g7/test'
LV_DIR = f'{S}/SEM3D_T1000_r130_g7_levels/test'
BRAIN_FIGS = '/linkhome/rech/genuqo01/upz57sx/.gemini/antigravity-cli/brain/1881f584-bb27-42dd-a18f-bb53a772de2f/figures'

CK_UNI = f'{UNI}/bestmodel-mlmc-nd48_arm12_unified.pt'
CK_UNI_LATEST = f'{UNI}/latest-mlmc-nd48_arm12_unified.pt'
AR_UNI = f'{UNI}/architecture-mlmc-nd48_arm12_unified.json'

CK_ND48 = f'{W_MODELS}/bestmodel-MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film-v3final-nd48-epochs100.pt'
AR_ND48 = f'{W_MODELS}/architecture-MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film-v3final-nd48-epochs100.json'

CK_ARM12 = f'{ARMS}/bestmodel-mlmc-arm12_resinv_ampfilm.pt'
AR_ARM12 = f'{ARMS}/architecture-mlmc-arm12_resinv_ampfilm.json'


def boot_diff(a, b, n_boot=5000, seed=42):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return dict(
        mean=float(d.mean()),
        ci95=[float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
        p_better=float((ms < 0).mean()),
    )


def load_ps(path, key, metric='rel_L1'):
    j = json.load(open(path))
    return j['point'][key]['per_sample'][metric], j.get('point_files', [])


def lp16_to_32(arr_log):
    """Exact strict G1 low-pass |k| < 16 resampled onto 32^3."""
    ft = np.fft.rfftn(arr_log, axes=(0, 1, 2), norm='forward')
    out = np.zeros((32, 32, 17), dtype=np.complex128)
    out[:16, :16, :16] = ft[:16, :16, :16]
    out[-15:, :16, :16] = ft[-15:, :16, :16]
    out[:16, -15:, :16] = ft[:16, -15:, :16]
    out[-15:, -15:, :16] = ft[-15:, -15:, :16]
    return np.fft.irfftn(out, s=(32, 32, 32), axes=(0, 1, 2), norm='forward')


def rel_l1_3comp(p, u):
    return float(sum(np.abs(p[c] - u[c]).sum() / (np.abs(u[c]).sum() + 1e-30) for c in range(3)))


def load_raw_from_latest(latest_ckpt, arch_json, dev):
    """Load non-EMA raw weights ('model' key) from latest-*.pt."""
    m, cr = load_nd(CK_UNI, arch_json, device=dev)
    st = torch.load(latest_ckpt, map_location='cpu')
    raw_sd = {k.replace('module.', ''): v for k, v in st['model'].items()}
    m.load_state_dict(raw_sd, strict=True)
    return m.to(dev).eval(), cr, int(st.get('step', -1))


def main():
    dev = torch.device('cuda')
    res = {}

    # ------------------------------------------------------------------ 1. Paired Bootstrap CIs (n=400)
    print('=== 1. Paired Bootstrap 95% CIs (n=400, 5000 resamples) ===', flush=True)
    paired = {}
    u_ps = {}
    for lv in (32, 64, 128):
        p_u = f'{UNI}/eval_nd48_arm12_unified_{lv}.json'
        u_ps[lv] = {}
        for met in ('rel_L1', 'win 7.5-10.0', 'band 0-1 Hz', 'band 1-2 Hz', 'band 2-3 Hz', 'band 3-5 Hz', 'log10_pgv_ratio'):
            v, fn = load_ps(p_u, 'nd48_arm12_unified', met)
            u_ps[lv][met] = (v, fn)

    ref_specs = [
        ('v3final-nd48', {32: f'{FEV}/eval_bases_32.json', 64: f'{FEV}/eval_bases_64.json', 128: f'{FEV}/eval_bases_128.json'}, 'v3final-nd48'),
        ('v3final-nd48_caps', {64: f'{FEV}/eval_bases_64.json', 128: f'{FEV}/eval_bases_128.json'}, 'v3final-nd48_caps'),
        ('v3final-vanilla', {32: f'{FEV}/eval_bases_32.json', 64: f'{FEV}/eval_bases_64.json', 128: f'{FEV}/eval_bases_128.json'}, 'v3final-vanilla'),
        ('arm12', {32: f'{ARMS}/eval_arm12_resinv_ampfilm_32.json', 64: f'{ARMS}/eval_arm12_resinv_ampfilm_64.json', 128: f'{ARMS}/eval_arm12_resinv_ampfilm_128.json'}, 'arm12_resinv_ampfilm'),
        ('xy2d_polar', {32: f'{T2}/eval_arm12_xy2d_polar_32.json', 64: f'{T2}/eval_arm12_xy2d_polar_64.json', 128: f'{T2}/eval_arm12_xy2d_polar_128.json'}, 'arm12_xy2d_polar'),
        ('v3final-nd', {32: f'{S}/MIFNO_logs/loss/eval_mlmc_zeroshot_32.json'}, 'ND'),
    ]
    for rname, lv_paths, rkey in ref_specs:
        for lv, path in lv_paths.items():
            for met in ('rel_L1', 'win 7.5-10.0', 'band 0-1 Hz', 'band 3-5 Hz'):
                rv, rfn = load_ps(path, rkey, met)
                uv, ufn = u_ps[lv][met]
                assert ufn == rfn, f'File ordering mismatch for {rname} lv{lv}'
                k = f'uni_vs_{rname}_lv{lv}_{met.replace(" ", "_")}'
                paired[k] = boot_diff(uv, rv)
                if met == 'rel_L1' or (lv == 32 and met in ('win 7.5-10.0', 'band 0-1 Hz', 'band 3-5 Hz') and rname in ('v3final-nd48', 'arm12')):
                    d = paired[k]
                    print(f'  {k:40s}: d={d["mean"]:+.5f} CI={np.round(d["ci95"],5).tolist()} P={d["p_better"]:.3f}', flush=True)

    # Self-resolution CIs for nd48_arm12_unified
    for met in ('rel_L1', 'win 7.5-10.0', 'band 0-1 Hz', 'band 1-2 Hz', 'band 2-3 Hz', 'band 3-5 Hz'):
        tag = met.replace(' ', '_')
        paired[f'uni_64_vs_32_{tag}'] = boot_diff(u_ps[64][met][0], u_ps[32][met][0])
        paired[f'uni_128_vs_32_{tag}'] = boot_diff(u_ps[128][met][0], u_ps[32][met][0])
        paired[f'uni_128_vs_64_{tag}'] = boot_diff(u_ps[128][met][0], u_ps[64][met][0])
    for k in ('uni_64_vs_32_rel_L1', 'uni_128_vs_32_rel_L1', 'uni_128_vs_64_rel_L1',
              'uni_128_vs_32_band_0-1_Hz', 'uni_128_vs_32_band_3-5_Hz', 'uni_128_vs_32_win_7.5-10.0'):
        d = paired[k]
        print(f'  {k:40s}: d={d["mean"]:+.5f} CI={np.round(d["ci95"],5).tolist()}', flush=True)
    res['paired_ci'] = paired

    # ------------------------------------------------------------------ 2. Physics Gates (EMA + RAW)
    print('\n=== 2. Physics Gates (Strict G1, R3 moment/force/cross, dt) ===', flush=True)
    files = sorted(
        [f for f in glob.glob(f'{PT_DIR}/sample*.h5') if os.path.exists(f'{LV_DIR}/{os.path.basename(f)}')],
        key=lambda q: int(re.search(r'sample(\d+)', q).group(1)),
    )
    with h5py.File(files[0], 'r') as h:
        a0 = h['a'][:].astype(np.float32); s0 = h['s'][:].astype(np.float64); meta0 = read_meta(h)
    M1 = np.array([0., 0., 0., 1., 0., 0.])
    M2 = np.array([0.5, -0.5, 0., 0., 0.7, 0.])
    F1 = np.array([1.0, 0.0, 0.0]); F2 = np.array([0.0, 0.6, -0.8])
    s_surf = np.array([s0[0], s0[1], 0.0], dtype=np.float64)

    def synth_periodic(n):
        g = np.arange(n, dtype=np.float64) / n
        X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
        return (2600.0 + 400.0 * np.cos(2 * np.pi * (2 * X + Z))
                + 300.0 * np.sin(2 * np.pi * (3 * Y - 2 * Z))
                + 200.0 * np.cos(2 * np.pi * (4 * X - 3 * Y + 3 * Z))).astype(np.float32)
    a_p32, a_p64, a_p128 = synth_periodic(32), synth_periodic(64), synth_periodic(128)
    V0_p = float(1.0 / np.mean(1.0 / a_p32.astype(np.float64)))

    m_uni, cr_uni = load_nd(CK_UNI, AR_UNI, device=dev)
    A_uni = json.load(open(AR_UNI))
    crF_uni = float(A_uni['scaling'].get('c_ref_F') or 1.0)
    m_raw, _, raw_step = load_raw_from_latest(CK_UNI_LATEST, AR_UNI, dev)
    m_a12, cr_a12 = load_nd(CK_ARM12, AR_ARM12, device=dev)
    m_nd48, cr_nd48 = load_nd(CK_ND48, AR_ND48, device=dev, arch_overrides={'geo levels': True})

    tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)

    def run_m(m, cr, a_in_arr, s_arr, M_arr, meta, dt=0.02, T_out=500, force=None, force_amp=None, crF=1.0, is_log_in=False):
        if not is_log_in:
            mi = model_inputs(a_in_arr, s_arr, dict(meta, dt=dt), moment=M_arr, force=force, force_amp=force_amp,
                              c_ref=cr, c_ref_F=crF, fixed=m.fixed_scales, source_basis=True)
            ai = mi['a_in']
        else:
            mi = model_inputs(a_in_arr[0], s_arr, dict(meta, dt=dt), moment=M_arr, force=force, force_amp=force_amp,
                              c_ref=cr, c_ref_F=crF, fixed=m.fixed_scales, source_basis=True)
            ai = a_in_arr[1][..., None].astype(np.float32)
        with torch.no_grad():
            o = m(tt(ai), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                  torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=T_out)
            o = apply_stf(m, o, torch.tensor([mi['dt_hat']], device=dev))
            return torch.stack([x[0, ..., 0] for x in o], 0).cpu().numpy().astype(np.float64) * float(mi['U'])

    phys_gates = {}
    for label, m_obj in [('nd48_arm12_unified_ema', m_uni), ('nd48_arm12_unified_raw', m_raw)]:
        u1 = run_m(m_obj, cr_uni, a0, s0, M1, meta0)
        u2 = run_m(m_obj, cr_uni, a0, s0, M2, meta0)
        u12 = run_m(m_obj, cr_uni, a0, s0, M1 + M2, meta0)
        r3_m = float(np.abs(u1 + u2 - u12).sum() / (np.abs(u12).sum() + 1e-30))

        uf1 = run_m(m_obj, cr_uni, a0, s_surf, None, meta0, force=F1, force_amp=1e12, crF=crF_uni)
        uf2 = run_m(m_obj, cr_uni, a0, s_surf, None, meta0, force=F2, force_amp=1e12, crF=crF_uni)
        uf12 = run_m(m_obj, cr_uni, a0, s_surf, None, meta0, force=F1 + F2, force_amp=1e12 * np.linalg.norm(F1 + F2), crF=crF_uni)
        r3_f = float(np.abs(uf1 + uf2 - uf12).sum() / (np.abs(uf12).sum() + 1e-30))

        u100 = run_m(m_obj, cr_uni, a0, s0, M1, meta0, dt=0.01, T_out=1000)[..., ::2]
        dt_d = float(np.abs(u100 - u1).sum() / (np.abs(u1).sum() + 1e-30))

        mip = model_inputs(a_p32, s0, dict(HEMEWS_DEFAULTS, dt=0.02), moment=M1, c_ref=cr_uni, fixed=False, source_basis=True)
        def eval_p(arr):
            ai = np.log(arr.astype(np.float64) / V0_p)[..., None].astype(np.float32)
            with torch.no_grad():
                return torch.stack(m_obj(tt(ai), tt(mip['s_vec']), tt(mip['cond']), tt(mip['L_over_lam']),
                                         torch.tensor([mip['dt_hat']], dtype=torch.float32, device=dev), T_out=500))
        o32, o64, o128 = eval_p(a_p32), eval_p(a_p64), eval_p(a_p128)
        g1_64 = float((o64 - o32).abs().sum() / o32.abs().sum())
        g1_128 = float((o128 - o32).abs().sum() / o32.abs().sum())
        phys_gates[label] = dict(
            R3_moment=r3_m, R3_force=r3_f, dt_100_vs_50=dt_d,
            G1_periodic_64_vs_32=g1_64, G1_periodic_128_vs_32=g1_128,
            latest_step=raw_step,
        )
        print(f'  {label:26s}: R3_M={r3_m:.2e} R3_F={r3_f:.2e} dt={100*dt_d:.4f}% G1(64)={g1_64:.3e} G1(128)={g1_128:.3e}', flush=True)
    res['phys_gates'] = phys_gates

    # ------------------------------------------------------------------ 3 & 4. Waveform Drift + Deep 128^3 Diagnosis (n=50)
    print('\n=== 3 & 4. n=50 Waveform Drift & +0.036 Unseen 128^3 Shift Counterfactual Diagnosis ===', flush=True)
    cf_keys = ('a32', 'a64_fft', 'a64_tri', 'a64_real', 'a128_fft', 'a128_tri', 'a128_lp16_on_32',
               'a128_dc_from_32', 'a128_z_from_32', 'a128_real')
    models_cf = [
        ('uni_ema', m_uni, cr_uni),
        ('uni_raw', m_raw, cr_uni),
        ('arm12', m_a12, cr_a12),
    ]
    cf_rl1 = {nm: {k: [] for k in cf_keys} for nm, _, _ in models_cf}
    cf_drift = {nm: {k: [] for k in cf_keys if k != 'a32'} for nm, _, _ in models_cf}
    grid_exact_128 = {nm: [] for nm, _, _ in models_cf}

    for fp in files[:50]:
        bn = os.path.basename(fp)
        with h5py.File(fp, 'r') as h:
            meta = dict(read_meta(h), dt=0.02); a32 = h['a'][:].astype(np.float32)
            s = h['s'][:].astype(np.float64); M = h['moment'][:].astype(np.float64)
            u_gt = np.stack([h[c][:, :, ::2].astype(np.float64) for c in ('uE', 'uN', 'uZ')], 0)
        with h5py.File(f'{LV_DIR}/{bn}', 'r') as hl:
            a64_r = hl['a64'][:].astype(np.float32); a128_r = hl['a128'][:].astype(np.float32)

        V0 = float(1.0 / np.mean(1.0 / a32.astype(np.float64)))
        l32 = np.log(a32.astype(np.float64) / V0)
        l64_r = np.log(a64_r.astype(np.float64) / V0)
        l128_r = np.log(a128_r.astype(np.float64) / V0)

        t32 = torch.as_tensor(a32)[None, None]
        a64_fft = resample3d(t32, (64, 64, 64))[0, 0].numpy()
        a128_fft = resample3d(t32, (128, 128, 128))[0, 0].numpy()
        a64_tri = F.interpolate(t32, size=(64, 64, 64), mode='trilinear', align_corners=False)[0, 0].numpy()
        a128_tri = F.interpolate(t32, size=(128, 128, 128), mode='trilinear', align_corners=False)[0, 0].numpy()

        # Counterfactuals in log(Vs/V0) space on 32^3 (exact strict-G1 LP16 image!)
        p32_lp = lp16_to_32(l32)
        p128_lp = lp16_to_32(l128_r)
        # Swap ONLY scalar DC mean back to l32
        p128_dc32 = p128_lp + (p32_lp.mean() - p128_lp.mean())
        # Swap ONLY 1D horizontal-mean depth profile z back to l32
        p128_z32 = p128_lp + (p32_lp.mean(axis=(0, 1), keepdims=True) - p128_lp.mean(axis=(0, 1), keepdims=True))

        log_map = dict(
            a32=l32,
            a64_fft=np.log(np.clip(a64_fft.astype(np.float64), 100.0, None) / V0),
            a64_tri=np.log(a64_tri.astype(np.float64) / V0),
            a64_real=l64_r,
            a128_fft=np.log(np.clip(a128_fft.astype(np.float64), 100.0, None) / V0),
            a128_tri=np.log(a128_tri.astype(np.float64) / V0),
            a128_lp16_on_32=p128_lp,
            a128_dc_from_32=p128_dc32,
            a128_z_from_32=p128_z32,
            a128_real=l128_r,
        )
        for nm, m_obj, cr_obj in models_cf:
            preds = {}
            for k in cf_keys:
                preds[k] = run_m(m_obj, cr_obj, (a32, log_map[k]), s, M, meta, is_log_in=True)
                cf_rl1[nm][k].append(rel_l1_3comp(preds[k], u_gt))
            den = np.abs(preds['a32']).sum() + 1e-30
            for k in cf_keys:
                if k != 'a32':
                    cf_drift[nm][k].append(float(np.abs(preds[k] - preds['a32']).sum() / den))
            # Check exact equivalence: model(a128_real) vs model(LP16(a128_real) @ 32^3)
            g_eq = float(np.abs(preds['a128_real'] - preds['a128_lp16_on_32']).sum() / (np.abs(preds['a128_real']).sum() + 1e-30))
            grid_exact_128[nm].append(g_eq)

    res['waveform_drift_pct'] = {
        nm: {k: [round(100 * float(np.mean(v)), 2), round(100 * float(np.median(v)), 2)] for k, v in d.items()}
        for nm, d in cf_drift.items()
    }
    res['diag_128_counterfactual_n50'] = {
        nm: {
            'rel_L1': {k: round(float(np.mean(v)), 5) for k, v in cf_rl1[nm].items()},
            'delta_vs_a32': {k: round(float(np.mean(cf_rl1[nm][k]) - np.mean(cf_rl1[nm]['a32'])), 5) for k in cf_keys},
            'grid_eq_a128_vs_lp16_on_32': [float(np.mean(grid_exact_128[nm])), float(np.max(grid_exact_128[nm]))],
        }
        for nm, _, _ in models_cf
    }
    for nm, _, _ in models_cf:
        d = res['diag_128_counterfactual_n50'][nm]
        print(f'  [{nm:8s}] grid_eq(a128 vs lp16@32): mean={d["grid_eq_a128_vs_lp16_on_32"][0]:.2e} max={d["grid_eq_a128_vs_lp16_on_32"][1]:.2e}', flush=True)
        for k in cf_keys:
            dr = res['waveform_drift_pct'][nm].get(k, [0.0, 0.0])
            print(f'    {k:18s}: relL1={d["rel_L1"][k]:.4f} (d={d["delta_vs_a32"][k]:+.4f}) | drift={dr[0]:5.2f}% (med {dr[1]:5.2f}%)', flush=True)

    # ------------------------------------------------------------------ 4b. n=400 Per-Sample Correlation of Delta_L1(128 - 32)
    print('\n=== 4b. n=400 Per-Sample Correlation of Delta_L1(128 - 32) ===', flush=True)
    f400 = u_ps[32]['rel_L1'][1]
    d128_uni = np.array(u_ps[128]['rel_L1'][0]) - np.array(u_ps[32]['rel_L1'][0])
    a12_32_v, _ = load_ps(f'{ARMS}/eval_arm12_resinv_ampfilm_32.json', 'arm12_resinv_ampfilm', 'rel_L1')
    a12_128_v, _ = load_ps(f'{ARMS}/eval_arm12_resinv_ampfilm_128.json', 'arm12_resinv_ampfilm', 'rel_L1')
    d128_a12 = np.array(a12_128_v) - np.array(a12_32_v)

    feat_contrast, feat_dc, feat_lp3d, feat_lp1dz, feat_top_vs = [], [], [], [], []
    for bn in f400:
        with h5py.File(f'{PT_DIR}/{bn}', 'r') as h:
            a32 = h['a'][:].astype(np.float64)
        with h5py.File(f'{LV_DIR}/{bn}', 'r') as hl:
            a128 = hl['a128'][:].astype(np.float64)
        V0 = 1.0 / np.mean(1.0 / a32)
        l32, l128 = np.log(a32 / V0), np.log(a128 / V0)
        p32, p128 = lp16_to_32(l32), lp16_to_32(l128)
        feat_contrast.append(float(np.log(a32.max() / a32.min())))
        feat_dc.append(float(l128.mean() - l32.mean()))
        feat_lp3d.append(float(np.linalg.norm(p128 - p32) / (np.linalg.norm(p32) + 1e-30)))
        z32, z128 = p32.mean((0, 1)), p128.mean((0, 1))
        feat_lp1dz.append(float(np.linalg.norm(z128 - z32) / (np.linalg.norm(z32) + 1e-30)))
        feat_top_vs.append(float(a32[:, :, -1].mean()))

    corr_summary = {}
    for fname, fv in [('log_Vmax_Vmin', feat_contrast), ('dc_shift_128_32', feat_dc),
                      ('lp16_3d_relL2', feat_lp3d), ('lp16_1dz_relL2', feat_lp1dz), ('top_surface_Vs', feat_top_vs)]:
        r_u, p_u = pearsonr(d128_uni, fv); rs_u, _ = spearmanr(d128_uni, fv)
        r_a, p_a = pearsonr(d128_a12, fv); rs_a, _ = spearmanr(d128_a12, fv)
        corr_summary[fname] = dict(
            uni_pearson=round(float(r_u), 4), uni_spearman=round(float(rs_u), 4), uni_p=float(p_u),
            arm12_pearson=round(float(r_a), 4), arm12_spearman=round(float(rs_a), 4),
            feat_mean=round(float(np.mean(fv)), 5), feat_std=round(float(np.std(fv)), 5),
        )
        print(f'  {fname:18s}: uni r={r_u:+.3f} (rho={rs_u:+.3f}, p={p_u:.1e}) | arm12 r={r_a:+.3f}', flush=True)
    res['corr_128_shift_n400'] = corr_summary

    # ------------------------------------------------------------------ 5. Timing-Jitter & Lateral PGV Spectrum (n=100)
    print('\n=== 5. Timing-Jitter & Lateral PGV Spectrum (n=100, nd48_arm12_unified) ===', flush=True)
    bands = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)]
    b_filters = [butter(4, hi / 25.0, btype='low') if lo == 0.0 else butter(4, [lo / 25.0, hi / 25.0], btype='band')
                 for lo, hi in bands]
    kx = np.fft.fftfreq(32) * 32; ky = np.fft.fftfreq(32) * 32
    k_idx = np.digitize(np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2), np.arange(0., 16.5, 1.)) - 1
    iy_sub, ix_sub = np.meshgrid(np.arange(1, 32, 4), np.arange(1, 32, 4), indexing='ij')
    iy_sub, ix_sub = iy_sub.ravel(), ix_sub.ravel()

    taus_b = [[] for _ in bands]; ar_b = [[] for _ in bands]; apa_b = [[] for _ in bands]; ca_b = [[] for _ in bands]
    lp_b = [np.zeros(16) for _ in bands]; lt_b = [np.zeros(16) for _ in bands]
    for fp in files[:100]:
        with h5py.File(fp, 'r') as h:
            meta = dict(read_meta(h), dt=0.02); a32 = h['a'][:].astype(np.float32)
            s = h['s'][:].astype(np.float64); M = h['moment'][:].astype(np.float64)
            u_gt = np.stack([h[c][:, :, ::2].astype(np.float64) for c in ('uE', 'uN', 'uZ')], 0)
        p = run_m(m_uni, cr_uni, a32, s, M, meta)
        with torch.no_grad():
            tp_s, ts_s = travel_times(torch.as_tensor(a32[None], device=dev),
                                      torch.as_tensor(s[None], dtype=torch.float32, device=dev),
                                      L=(9600., 9600., 9600.), rec_order='yx')
            tp_np, ts_np = tp_s[0].cpu().numpy(), ts_s[0].cpu().numpy()
        for bi, (bf, af) in enumerate(b_filters):
            pf, uf = filtfilt(bf, af, p, axis=-1), filtfilt(bf, af, u_gt, axis=-1)
            pgv_p = np.sqrt(np.sum(pf ** 2, 0)).max(-1); pgv_t = np.sqrt(np.sum(uf ** 2, 0)).max(-1)
            Fp2 = np.abs(np.fft.fft2(pgv_p - pgv_p.mean())) ** 2; Ft2 = np.abs(np.fft.fft2(pgv_t - pgv_t.mean())) ** 2
            for kb in range(16):
                mk = (k_idx == kb)
                if mk.any():
                    lp_b[bi][kb] += Fp2[mk].mean(); lt_b[bi][kb] += Ft2[mk].mean()
            for iy, ix in zip(iy_sub, ix_sub):
                i0 = max(0, int(round((tp_np[iy, ix] - 0.5) / 0.02)))
                i1 = min(500, int(round((ts_np[iy, ix] + 3.0) / 0.02)))
                if i1 - i0 < 40:
                    continue
                pw, uw = pf[:, iy, ix, i0:i1], uf[:, iy, ix, i0:i1]
                nu, np_ = np.linalg.norm(uw), np.linalg.norm(pw)
                if nu < 1e-12 or np_ < 1e-12:
                    continue
                bl, bd = 0, -1e30
                for lag in range(-15, 16):
                    d_ = float(np.sum(pw[:, lag:] * uw[:, :pw.shape[1] - lag])) if lag >= 0 else float(np.sum(pw[:, :pw.shape[1] + lag] * uw[:, -lag:]))
                    if d_ > bd:
                        bd, bl = d_, lag
                taus_b[bi].append(bl * 0.02); ar_b[bi].append(np_ / nu); apa_b[bi].append(bd / (nu * nu)); ca_b[bi].append(bd / (np_ * nu))

    jit = {}
    for bi, (lo, hi) in enumerate(bands):
        taus = np.array(taus_b[bi]); sig = float(1.4826 * np.median(np.abs(taus - np.median(taus))))
        lr = (lp_b[bi] / (lt_b[bi] + 1e-30)).tolist()
        jit[f'{lo:g}-{hi:g}'] = dict(
            sig_ms=1e3 * sig, A_raw=float(np.median(ar_b[bi])), A_proj_al=float(np.median(apa_b[bi])),
            corr_al=float(np.median(ca_b[bi])), lat_k1_4_8_12=[round(lr[k], 3) for k in (1, 4, 8, 12)],
        )
        print(f'  {lo:g}-{hi:g} Hz: sig={1e3*sig:4.1f}ms A_raw={np.median(ar_b[bi]):.3f} A_al={np.median(apa_b[bi]):.3f} corr_al={np.median(ca_b[bi]):.3f} lat={[round(lr[k],2) for k in (1,4,8,12)]}', flush=True)
    res['timing_cmp'] = jit

    out_json = f'{UNI}/nd48_unified_audit.json'
    json.dump(res, open(out_json, 'w'), indent=2)
    print(f'SAVED {out_json}', flush=True)

    # ------------------------------------------------------------------ 6. Generate fig_new11 (Snapshots + CIs + 128^3 Diagnosis)
    print('\n=== 6. Generating fig_new11_unified_nd48_audit_and_snapshots.png ===', flush=True)
    with h5py.File(f'{PT_DIR}/sample29022.h5', 'r') as h:
        a32 = h['a'][:].astype(np.float32); pos = h['s'][:].astype(np.float64); mom = h['moment'][:].astype(np.float64)
        meta = read_meta(h); u_tr = np.stack([h[c][:, :, ::2].astype(np.float64) for c in ('uE', 'uN', 'uZ')], 0)
    with h5py.File(f'{LV_DIR}/sample29022.h5', 'r') as hl:
        a128_s = hl['a128'][:].astype(np.float32)
    V0_s = float(1.0 / np.mean(1.0 / a32.astype(np.float64)))
    l32_s = np.log(a32.astype(np.float64) / V0_s)
    l128_s = np.log(a128_s.astype(np.float64) / V0_s)

    p_nd48_32 = run_m(m_nd48, cr_nd48, (a32, l32_s), pos, mom, meta, is_log_in=True)
    p_nd48_128 = run_m(m_nd48, cr_nd48, (a32, l128_s), pos, mom, meta, is_log_in=True)
    p_a12_32 = run_m(m_a12, cr_a12, (a32, l32_s), pos, mom, meta, is_log_in=True)
    p_a12_128 = run_m(m_a12, cr_a12, (a32, l128_s), pos, mom, meta, is_log_in=True)
    p_uni_32 = run_m(m_uni, cr_uni, (a32, l32_s), pos, mom, meta, is_log_in=True)
    p_uni_128 = run_m(m_uni, cr_uni, (a32, l128_s), pos, mom, meta, is_log_in=True)

    plt.rcParams.update({'font.size': 8.3, 'axes.titlesize': 9.2, 'axes.labelsize': 8.2,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'})
    fig = plt.figure(figsize=(15.4, 14.4), dpi=190)
    gs_top = GridSpec(4, 5, figure=fig, left=0.085, right=0.975, top=0.92, bottom=0.39, wspace=0.07, hspace=0.11)
    gs_bot = GridSpec(1, 3, figure=fig, left=0.085, right=0.975, top=0.305, bottom=0.06, wspace=0.30)
    fig.suptitle('Unified Final Champion Audit (nd48_arm12_unified, dv=48, 4-Stream Joint + D4 + Strict G1 + FiLM + E_prior)',
                 fontsize=11.8, fontweight='bold', y=0.975)

    times = [1.8, 3.2, 5.5, 8.2]
    src_x, src_y = pos[0] / 1000.0, pos[1] / 1000.0
    vsc = [float(np.percentile(np.abs(u_tr[2, :, :, int(round(t / 0.02))]), 99.5)) + 1e-12 for t in times]
    it_d = int(round(3.2 / 0.02))
    vm_d = 0.45 * vsc[1]

    rows = [
        ('SEM3D Truth', u_tr[2], None),
        ('v3final-nd48\n(dv=48, uncapped)', p_nd48_32[2], p_nd48_128[2] - p_nd48_32[2]),
        ('Arm 1+2 (dv=32)\n(r130 only, strict G1)', p_a12_32[2], p_a12_128[2] - p_a12_32[2]),
        ('nd48_arm12_unified\n(dv=48, 4-stream + D4)', p_uni_32[2], p_uni_128[2] - p_uni_32[2]),
    ]
    for r_i, (rlbl, arr, diff128) in enumerate(rows):
        for c_i, t_s in enumerate(times):
            it = int(round(t_s / 0.02))
            ax = fig.add_subplot(gs_top[r_i, c_i])
            vm = vsc[c_i]
            sn = arr[:, :, it]
            ax.imshow(sn, origin='lower', extent=[0, 9.6, 0, 9.6], cmap='RdBu_r', vmin=-vm, vmax=vm)
            if r_i >= 1:
                tr_ = u_tr[2, :, :, it]
                rc = float(np.sum(sn * tr_) / (np.linalg.norm(sn) * np.linalg.norm(tr_) + 1e-30))
                p99 = float(np.percentile(np.abs(sn), 99) / (np.percentile(np.abs(tr_), 99) + 1e-30))
                ax.text(0.03, 0.05, f'r={rc:+.2f} | p99={p99:.2f}×', transform=ax.transAxes,
                        fontsize=6.9, fontweight='bold', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#555', lw=0.5, alpha=0.87))
            ax.scatter([src_x], [src_y], marker='*', s=48, color='gold', edgecolor='k', lw=0.5, zorder=5)
            ax.grid(False)
            if r_i == 0:
                ax.set_title(f't = {t_s:.1f} s (±{vm*1e3:.1f} mm/s)', fontsize=8.5, fontweight='bold')
            if c_i == 0:
                ax.set_ylabel(f'{rlbl}\ny (km)', fontsize=7.5, fontweight='bold')
            else:
                ax.set_yticklabels([])
            if r_i == 3:
                ax.set_xlabel('x (km)', fontsize=7.8)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=6.8)

        # Col 5: Unseen 128^3 - 32^3 drift map at t = 3.2 s (Row 0 shows 1D z-profile LP16 shift!)
        ax = fig.add_subplot(gs_top[r_i, 4])
        if r_i == 0:
            z_km = np.arange(32) * (9.6 / 32)
            z32 = lp16_to_32(l32_s).mean((0, 1))
            z128 = lp16_to_32(l128_s).mean((0, 1))
            ax.plot(z128 - z32, z_km, '-', color='#b71c1c', lw=1.9)
            ax.axvline(0.0, color='k', ls='--', lw=0.8)
            ax.set_title('Input 1D z LP16 Shift\n(128³−32³, sample29022)', fontsize=8.1, fontweight='bold')
            ax.set_xlabel('Δ log(Vs/V0)', fontsize=7.2)
            ax.set_ylabel('z (km, 9.6=surf)', fontsize=7.0)
            ax.tick_params(labelsize=6.8)
            ax.grid(True, alpha=0.3)
        else:
            dm = diff128[:, :, it_d]
            ax.imshow(dm, origin='lower', extent=[0, 9.6, 0, 9.6], cmap='PuOr', vmin=-vm_d, vmax=vm_d)
            dr_s = float(np.abs(diff128).sum() / (np.abs(arr).sum() + 1e-30))
            ax.text(0.03, 0.05, f'128³−32³: {100*dr_s:.1f}%', transform=ax.transAxes,
                    fontsize=7.0, fontweight='bold', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#555', lw=0.5, alpha=0.88))
            ax.scatter([src_x], [src_y], marker='*', s=44, color='gold', edgecolor='k', lw=0.5, zorder=5)
            ax.grid(False); ax.set_yticklabels([])
            if r_i == 1:
                ax.set_title(f'128³−32³ Drift (t=3.2 s)\n(±{vm_d*1e3:.0f} mm/s)', fontsize=8.1, fontweight='bold')
            if r_i == 3:
                ax.set_xlabel('x (km)', fontsize=7.8)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=6.8)

    # Bottom Panel A: Paired Bootstrap 95% CIs (n=400) with generous xlim so ZERO text clips!
    ax = fig.add_subplot(gs_bot[0, 0])
    ci_items = [
        ('vs nd48 (32³)', paired['uni_vs_v3final-nd48_lv32_rel_L1']),
        ('vs nd48 (64³)', paired['uni_vs_v3final-nd48_lv64_rel_L1']),
        ('vs nd48 (128³)', paired['uni_vs_v3final-nd48_lv128_rel_L1']),
        ('vs Arm 1+2 (32³)', paired['uni_vs_arm12_lv32_rel_L1']),
        ('vs Arm 1+2 (64³)', paired['uni_vs_arm12_lv64_rel_L1']),
        ('vs Arm 1+2 (128³)', paired['uni_vs_arm12_lv128_rel_L1']),
        ('vs xy2d+pol (32³)', paired['uni_vs_xy2d_polar_lv32_rel_L1']),
        ('vs Arm 1+2 (0–1 Hz)', paired['uni_vs_arm12_lv32_band_0-1_Hz']),
        ('vs Arm 1+2 (w7.5–10)', paired['uni_vs_arm12_lv32_win_7.5-10.0']),
    ]
    for i, (lbl, d) in enumerate(ci_items):
        m, (lo, hi) = d['mean'], d['ci95']
        col = '#1b5e20' if hi < 0 else ('#1565c0' if lo <= 0 <= hi else '#b71c1c')
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt='o', color=col, capsize=3.0, lw=1.7, ms=5.0)
        ax.text(hi + 0.006, i, f'{m:+.4f} (P={d["p_better"]:.2f})', va='center', fontsize=6.8, color=col, fontweight='bold')
    ax.axvline(0.0, color='k', ls='--', lw=0.9)
    ax.set_yticks(range(len(ci_items))); ax.set_yticklabels([x[0] for x in ci_items], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(-0.33, 0.14)
    ax.set_xlabel('Paired Δ Rel. L1 (<0 = Unified Champion wins)')
    ax.set_title('A. Paired Bootstrap 95% CIs (n=400)'); ax.grid(True, axis='x', alpha=0.3)

    # Bottom Panel B: 8-Benchmark Unified Scorecard (Normalized / Raw Rel. L1)
    ax = fig.add_subplot(gs_bot[0, 1])
    bms = ['RF 32³', 'RF 64³', 'RF 128³', 'Sharp', 'Force', 'FWI', 'Mw 5.2', 'Mw 4.0']
    v_nd48 = [2.5070, 2.6640, 2.7432, 2.4794, 1.5479, 1.4318, 1.6086, 2.2305]
    v_a12 = [2.4543, 2.4481, 2.4551, 2.4415, 1.6481, 1.5483, 1.6619, 2.1672]
    v_uni = [2.4155, 2.4170, 2.4515, 2.3824, 1.4195, 1.2714, 1.5496, 2.0564]
    xb = np.arange(len(bms)); wb = 0.26
    ax.bar(xb - wb, v_nd48, wb, color='#1565c0', label='v3final-nd48 (dv=48, 40k)')
    ax.bar(xb, v_a12, wb, color='#ef6c00', label='Arm 1+2 (dv=32, r130 FT)')
    ax.bar(xb + wb, v_uni, wb, color='#004d40', label='nd48_arm12_unified (#1 ALL 8!)')
    for xi, val in enumerate(v_uni):
        ax.text(xi + wb, val + 0.03, f'{val:.2f}', ha='center', va='bottom', fontsize=6.4, fontweight='bold', color='#004d40', rotation=90)
    ax.set_xticks(xb); ax.set_xticklabels(bms, fontsize=7.3, rotation=22, ha='right')
    ax.set_ylim(0, 3.18); ax.set_ylabel('3-Comp Rel. L1 (lower better)')
    ax.set_title('B. All-Suite Scorecard (#1 on Every Benchmark)'); ax.grid(True, axis='y', alpha=0.3); ax.legend(fontsize=7.0, loc='upper right')

    # Bottom Panel C: Root-Cause Diagnosis of the +0.036 Unseen 128^3 Shift (n=50 Counterfactuals)
    ax = fig.add_subplot(gs_bot[0, 2])
    cf_labels = ['a32\n(base)', 'a64\nfft', 'a64\nreal', 'a128\nfft', 'a128\nz←32*', 'a128\nLP16@32', 'a128\nreal']
    cf_ks = ['a32', 'a64_fft', 'a64_real', 'a128_fft', 'a128_z_from_32', 'a128_lp16_on_32', 'a128_real']
    xc = np.arange(len(cf_ks))
    d_ema = [res['diag_128_counterfactual_n50']['uni_ema']['delta_vs_a32'][k] for k in cf_ks]
    d_raw = [res['diag_128_counterfactual_n50']['uni_raw']['delta_vs_a32'][k] for k in cf_ks]
    d_a12 = [res['diag_128_counterfactual_n50']['arm12']['delta_vs_a32'][k] for k in cf_ks]
    ax.plot(xc, d_ema, 'o-', color='#004d40', lw=2.3, ms=6.0, label='Unified EMA (step 2018)')
    ax.plot(xc, d_raw, 's--', color='#2e7d32', lw=1.9, ms=5.2, label='Unified Raw (0% stale EMA)')
    ax.plot(xc, d_a12, '^:', color='#ef6c00', lw=1.9, ms=5.5, label='Arm 1+2 (4.6k steps 50/50)')
    ax.axhline(0.0, color='k', ls='--', lw=0.8)
    for xi, val in enumerate(d_ema):
        ax.text(xi, val + 0.0025, f'{val:+.3f}', ha='center', va='bottom', fontsize=6.5, fontweight='bold', color='#004d40')
    ax.set_xticks(xc); ax.set_xticklabels(cf_labels, fontsize=6.9)
    ax.set_ylabel('Δ Rel. L1 vs. a32 (n=50 paired)')
    ax.set_title('C. Root-Cause Dissection of +0.036 Unseen 128³ Shift')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=6.9, loc='upper left')

    plt.savefig(f'{UNI}/fig_new11_unified_nd48_audit_and_snapshots.png', dpi=190)
    plt.savefig(f'{BRAIN_FIGS}/fig_new11_unified_nd48_audit_and_snapshots.png', dpi=190)
    plt.close(fig)
    print(f'SAVED {BRAIN_FIGS}/fig_new11_unified_nd48_audit_and_snapshots.png', flush=True)

    # ------------------------------------------------------------------ 7. Polish Panel A xlim on fig_new10 (no clipping!)
    print('\n=== 7. Re-rendering fig_new10_xy2d_polar_ab.png with clean Panel A xlim ===', flush=True)
    t2_ab = json.load(open(f'{T2}/t2_xy2d_polar_ab.json'))
    sys.path.insert(0, '/lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track2_xy2d/MIFNO/models')
    import importlib, mifno_nd_model as _mnd_t2, nd_io as nd_io_t2
    importlib.reload(_mnd_t2)
    importlib.reload(nd_io_t2)
    m_xy, cr_xy = nd_io_t2.load_nd(f'{T2}/bestmodel-mlmc-arm12_xy2d_polar.pt',
                                   f'{T2}/architecture-mlmc-arm12_xy2d_polar.json', device=dev)
    p_xy_32 = run_m(m_xy, cr_xy, a32, pos, mom, meta)

    fig = plt.figure(figsize=(14.6, 13.8), dpi=190)
    gs_top = GridSpec(4, 4, figure=fig, left=0.09, right=0.96, top=0.915, bottom=0.39, wspace=0.05, hspace=0.10)
    gs_bot = GridSpec(1, 3, figure=fig, left=0.085, right=0.97, top=0.30, bottom=0.055, wspace=0.28)
    fig.suptitle('Controlled A/B Test (4 A100 × 6h): Coupled 2D (k_y, k_x) Isotropic Spectral Mixing + Polar Fields vs. Arm 1+2 Baseline',
                 fontsize=11.6, fontweight='bold', y=0.975)
    rows10 = [
        ('SEM3D Truth', u_tr[2], 'RdBu_r'),
        ('Control: Arm 1+2\n(axis-aligned F-FNO)', p_a12_32[2], 'RdBu_r'),
        ('Arm 1+2 + xy2d + polar\n(coupled 2D + polar)', p_xy_32[2], 'RdBu_r'),
        ('Error Gain |e_ctrl|−|e_new|\n(green = xy2d+polar better)', None, 'PiYG'),
    ]
    for r_i, (rlbl, arr, cm) in enumerate(rows10):
        for c_i, t_s in enumerate(times):
            it = int(round(t_s / 0.02))
            ax = fig.add_subplot(gs_top[r_i, c_i])
            vm = vsc[c_i]
            if arr is not None:
                sn = arr[:, :, it]
                ax.imshow(sn, origin='lower', extent=[0, 9.6, 0, 9.6], cmap=cm, vmin=-vm, vmax=vm)
                if r_i in (1, 2):
                    tr_ = u_tr[2, :, :, it]
                    rc = float(np.sum(sn * tr_) / (np.linalg.norm(sn) * np.linalg.norm(tr_) + 1e-30))
                    p99 = float(np.percentile(np.abs(sn), 99) / (np.percentile(np.abs(tr_), 99) + 1e-30))
                    ax.text(0.03, 0.05, f'r={rc:+.2f} | p99={p99:.2f}×', transform=ax.transAxes,
                            fontsize=7.0, fontweight='bold', bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#555', lw=0.5, alpha=0.86))
            else:
                diff_e = np.abs(p_a12_32[2, :, :, it] - u_tr[2, :, :, it]) - np.abs(p_xy_32[2, :, :, it] - u_tr[2, :, :, it])
                ax.imshow(diff_e, origin='lower', extent=[0, 9.6, 0, 9.6], cmap='PiYG', vmin=-0.35 * vm, vmax=0.35 * vm)
            ax.scatter([src_x], [src_y], marker='*', s=50, color='gold', edgecolor='k', lw=0.5, zorder=5)
            ax.grid(False)
            if r_i == 0:
                ax.set_title(f't = {t_s:.1f} s (±{vm*1e3:.1f} mm/s)', fontsize=8.6, fontweight='bold')
            if c_i == 0:
                ax.set_ylabel(f'{rlbl}\ny (km)', fontsize=7.6, fontweight='bold')
            else:
                ax.set_yticklabels([])
            if r_i == 3:
                ax.set_xlabel('x (km)', fontsize=7.8)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=7.0)

    ax = fig.add_subplot(gs_bot[0, 0])
    p10 = t2_ab['paired_ci']; az10 = t2_ab['azimuthal']
    ci10 = [
        ('32³ Overall', p10['lv32_rel_L1']),
        ('64³ Overall', p10['lv64_rel_L1']),
        ('128³ Unseen', p10['lv128_rel_L1']),
        ('32³ 3–5 Hz', p10['lv32_band_3-5_Hz']),
        ('32³ w7.5–10s', p10['lv32_win_7.5-10.0']),
        ('Axis (0/90°)', az10['ci_axis']),
        ('Diag (±45°)', az10['ci_diag']),
        ('Diag 2–5 Hz', az10['ci_diag_hf']),
    ]
    for i, (lbl, d) in enumerate(ci10):
        m, (lo, hi) = d['mean'], d['ci95']
        col = '#1b5e20' if hi < 0 else ('#1565c0' if lo <= 0 <= hi else '#b71c1c')
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt='o', color=col, capsize=3.0, lw=1.6, ms=5.0)
        ax.text(0.00018, i, f'{m:+.4f} (P={d["p_better"]:.2f})', va='center', fontsize=6.7, color=col, fontweight='bold')
    ax.axvline(0.0, color='k', ls='--', lw=0.9)
    ax.set_xlim(-0.0040, 0.0029)
    ax.set_yticks(range(len(ci10))); ax.set_yticklabels([x[0] for x in ci10], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlabel('Paired Δ Rel. L1 (<0 = xy2d+polar wins)')
    ax.set_title('A. Paired Bootstrap 95% CIs vs. Arm 1+2'); ax.grid(True, axis='x', alpha=0.3)

    ax = fig.add_subplot(gs_bot[0, 1])
    ang = az10['ang_centers_deg']
    ax.plot(ang, az10['arm12_ang_profile'], 'o--', color='#ef6c00', lw=2.0, label='Arm 1+2 (axis-aligned F-FNO)')
    ax.plot(ang, az10['xy2d_ang_profile'], 's-', color='#004d40', lw=2.3, label='Arm 1+2 + xy2d + polar')
    ax.set_xlabel('Angle from Nearest x/y Axis (0°=Axis, 45°=Diagonal)')
    ax.set_ylabel('Receiver Sector 3-Comp Rel. L1 (n=200)')
    ax.set_title('B. Directional Error vs. Wavefront Angle')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)

    ax = fig.add_subplot(gs_bot[0, 2])
    ks = np.arange(1, 14)
    ax.plot(ks, [az10['lat_pgv_hf_ratio']['arm12'][k] for k in ks], 'o--', color='#ef6c00', lw=2.0, label='Arm 1+2 (2–5 Hz PGV)')
    ax.plot(ks, [az10['lat_pgv_hf_ratio']['xy2d_polar'][k] for k in ks], 's-', color='#004d40', lw=2.3, label='Arm 1+2 + xy2d + polar')
    ax.axhline(1.0, color='k', ls=':', lw=1.0, label='SEM3D Truth (1.0×)')
    ax.set_xlabel('Lateral Wavenumber k (cycles / 9.6 km)')
    ax.set_ylabel('Pred / SEM3D Lateral PGV Power')
    ax.set_title('C. 2–5 Hz Snapshot Sharpness vs. Wavenumber')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.5)

    plt.savefig(f'{T2}/fig_new10_xy2d_polar_ab.png', dpi=190)
    plt.savefig(f'{BRAIN_FIGS}/fig_new10_xy2d_polar_ab.png', dpi=190)
    plt.close(fig)
    print(f'SAVED POLISHED {BRAIN_FIGS}/fig_new10_xy2d_polar_ab.png', flush=True)
    print('=== AUDIT_UNIFIED_DONE ===', flush=True)


if __name__ == '__main__':
    main()
