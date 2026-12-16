"""Post-training verification suite for Track 1 Arms 1, 2, 3 (paired CIs, exact drift, R3, dt, timing, faults)."""
import glob
import json
import math
import os
import re
import sys
import time
import h5py
import numpy as np
from scipy.signal import butter, filtfilt
import torch
import torch.nn.functional as F

sys.path.insert(0, '/lustre/fsn1/projects/rech/yuw/upz57sx/FreqNO-DPS-track1/MIFNO/models')
from scaling import read_meta, model_inputs, HEMEWS_DEFAULTS
from nd_io import load_nd, apply_stf
from utils_ffno import resample3d
from v3_ops import travel_times

S_ROOT = '/lustre/fsn1/projects/rech/yuw/upz57sx'
OUT = f'{S_ROOT}/track1_outputs'
ARMS_DIR = f'{OUT}/arms'
PT_DIR = f'{S_ROOT}/SEM3D_T1000_r130_g7/test'
LV_DIR = f'{S_ROOT}/SEM3D_T1000_r130_g7_levels/test'


def boot_diff(a, b, n_boot=5000, seed=42):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return dict(mean=float(d.mean()), ci95=[float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
                p_better=float((ms < 0).mean()))


def main():
    dev = torch.device('cuda')
    res = {}

    # 1. Paired bootstrap CIs vs p32 / p64 / m3264 (n = 400 exact per-sample arrays!)
    print('=== 1. Paired Bootstrap CIs vs p32 / p64 / m3264 (n = 400) ===', flush=True)
    ref32 = json.load(open(f'{S_ROOT}/MIFNO_logs/loss/eval_mlmc_arms_32.json'))['point']
    ref64 = json.load(open(f'{S_ROOT}/MIFNO_logs/loss/eval_mlmc_arms_64.json'))['point']
    p32_ps = ref32['p32']['per_sample']['rel_L1']
    p64_64_ps = ref64['p64']['per_sample']['rel_L1']
    m3264_32_ps = ref32['m3264']['per_sample']['rel_L1']
    m3264_64_ps = ref64['m3264']['per_sample']['rel_L1']

    paired = {}
    for arm in ('arm1_resinv', 'arm2_ampfilm', 'arm3_pst'):
        e32 = json.load(open(f'{ARMS_DIR}/eval_{arm}_32.json'))['point'][arm]['per_sample']['rel_L1']
        paired[f'{arm}_32_vs_p32'] = boot_diff(e32, p32_ps)
        paired[f'{arm}_32_vs_m3264'] = boot_diff(e32, m3264_32_ps)
        print(f'  {arm:14s} (32) vs p32  : d={paired[f"{arm}_32_vs_p32"]["mean"]:+.5f} CI={np.round(paired[f"{arm}_32_vs_p32"]["ci95"],5).tolist()} P(better)={paired[f"{arm}_32_vs_p32"]["p_better"]:.3f}', flush=True)
    e1_32 = json.load(open(f'{ARMS_DIR}/eval_arm1_resinv_32.json'))['point']['arm1_resinv']['per_sample']['rel_L1']
    e1_64 = json.load(open(f'{ARMS_DIR}/eval_arm1_resinv_64.json'))['point']['arm1_resinv']['per_sample']['rel_L1']
    e1_128 = json.load(open(f'{ARMS_DIR}/eval_arm1_resinv_128.json'))['point']['arm1_resinv']['per_sample']['rel_L1']
    paired['arm1_64_vs_p64'] = boot_diff(e1_64, p64_64_ps)
    paired['arm1_64_vs_m3264'] = boot_diff(e1_64, m3264_64_ps)
    paired['arm1_128_vs_32'] = boot_diff(e1_128, e1_32)
    paired['arm1_64_vs_32'] = boot_diff(e1_64, e1_32)
    print(f'  arm1_resinv (64) vs m3264: d={paired["arm1_64_vs_m3264"]["mean"]:+.5f} CI={np.round(paired["arm1_64_vs_m3264"]["ci95"],5).tolist()}', flush=True)
    print(f'  arm1_resinv (128 vs 32)  : d={paired["arm1_128_vs_32"]["mean"]:+.5f} CI={np.round(paired["arm1_128_vs_32"]["ci95"],5).tolist()}', flush=True)
    res['paired_ci'] = paired

    # 2. Exact R3 superposition (properly multiplied by U!) & 100 Hz vs 50 Hz dt invariance
    print('\n=== 2. Exact R3 Superposition & 100 Hz vs 50 Hz dt Invariance ===', flush=True)
    files = sorted([f for f in glob.glob(f'{PT_DIR}/sample*.h5') if os.path.exists(f'{LV_DIR}/{os.path.basename(f)}')],
                   key=lambda q: int(re.search(r'sample(\d+)', q).group(1)))
    with h5py.File(files[0], 'r') as h:
        a0 = h['a'][:].astype(np.float32); s0 = h['s'][:].astype(np.float64); meta0 = read_meta(h)
    M1 = np.array([0., 0., 0., 1., 0., 0.])
    M2 = np.array([0.5, -0.5, 0., 0., 0.7, 0.])

    phys_gates = {}
    for arm in ('arm1_resinv', 'arm2_ampfilm', 'arm3_pst'):
        m, c_ref = load_nd(f'{ARMS_DIR}/bestmodel-mlmc-{arm}.pt', f'{ARMS_DIR}/architecture-mlmc-{arm}.json', device=dev)
        def eval_phys(a_arr, M_arr, dt=0.02, T_out=500):
            mi = model_inputs(a_arr, s0, dict(meta0, dt=dt), moment=M_arr, c_ref=c_ref, fixed=False, source_basis=True)
            tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
            with torch.no_grad():
                o = m(tt(mi['a_in']), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                      torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=T_out)
                o = apply_stf(m, o, torch.tensor([mi['dt_hat']], device=dev))
                return torch.stack([x[0, ..., 0] for x in o], 0).cpu().numpy() * float(mi['U'])
        u1 = eval_phys(a0, M1); u2 = eval_phys(a0, M2); u12 = eval_phys(a0, M1 + M2)
        r3 = float(np.abs(u1 + u2 - u12).sum() / (np.abs(u12).sum() + 1e-30))
        u50 = u1
        u100 = eval_phys(a0, M1, dt=0.01, T_out=1000)[..., ::2]
        dt_drift = float(np.abs(u100 - u50).sum() / (np.abs(u50).sum() + 1e-30))
        # Also inspect learned LatentPST warp amplitude for arm3_pst!
        pst_info = {}
        if arm == 'arm3_pst':
            mi = model_inputs(a0, s0, dict(meta0, dt=0.02), moment=M1, c_ref=c_ref, fixed=False, source_basis=True)
            sc = torch.cat([torch.as_tensor(mi['s_vec'][:, :3], device=dev),
                            torch.as_tensor(mi['cond'][None], device=dev)], -1)
            with torch.no_grad():
                raw_p = (torch.tanh(m.pst.net(sc)) * m.pst.lim)[0].cpu().numpy()
            pst_info = dict(tx=float(raw_p[0]), ty=float(raw_p[1]), phi_deg=float(np.rad2deg(raw_p[2])), log_scale=float(raw_p[3]))
        phys_gates[arm] = dict(R3_superpos=r3, dt_100_vs_50=dt_drift, **pst_info)
        print(f'  {arm:14s}: R3={r3:.2e} | dt_100_vs_50={100*dt_drift:.3f}% {pst_info if pst_info else ""}', flush=True)
    res['phys_gates'] = phys_gates

    # 3. Exact output waveform drift of arm1_resinv vs p32 across 32 / 64fft / 64tri / 64real / 128tri / 128real (n=50)!
    print('\n=== 3. Exact Output-Level Waveform Drift of arm1_resinv (n = 50 paired) ===', flush=True)
    m1, cr1 = load_nd(f'{ARMS_DIR}/bestmodel-mlmc-arm1_resinv.pt', f'{ARMS_DIR}/architecture-mlmc-arm1_resinv.json', device=dev)
    drift_keys = ('a64_fft', 'a64_tri', 'a64_real', 'a128_tri', 'a128_real')
    drifts = {k: [] for k in drift_keys}
    for fp in files[:50]:
        bn = os.path.basename(fp)
        with h5py.File(fp, 'r') as h:
            meta = dict(read_meta(h), dt=0.02); a32 = h['a'][:].astype(np.float32)
            s = h['s'][:].astype(np.float64); M = h['moment'][:].astype(np.float64)
        with h5py.File(f'{LV_DIR}/{bn}', 'r') as hl:
            a64_r = hl['a64'][:].astype(np.float32); a128_r = hl['a128'][:].astype(np.float32)
        t32 = torch.as_tensor(a32)[None, None]
        a_map = dict(
            a32=a32,
            a64_fft=resample3d(t32, (64, 64, 64))[0, 0].numpy(),
            a64_tri=F.interpolate(t32, size=(64, 64, 64), mode='trilinear', align_corners=False)[0, 0].numpy(),
            a64_real=a64_r,
            a128_tri=F.interpolate(t32, size=(128, 128, 128), mode='trilinear', align_corners=False)[0, 0].numpy(),
            a128_real=a128_r,
        )
        mi = model_inputs(a32, s, meta, moment=M, c_ref=cr1, fixed=False, source_basis=True)
        V0 = float(1.0 / np.mean(1.0 / a32.astype(np.float64)))
        tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
        def pred(arr):
            a_in = np.log(arr.astype(np.float64) / V0)[..., None].astype(np.float32)
            with torch.no_grad():
                o = m1(tt(a_in), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                       torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=500)
                o = apply_stf(m1, o, torch.tensor([mi['dt_hat']], device=dev))
                return torch.stack([x[0, ..., 0] for x in o], 0).cpu().numpy() * float(mi['U'])
        p32_o = pred(a_map['a32'])
        den = np.abs(p32_o).sum() + 1e-30
        for k in drift_keys:
            pk = pred(a_map[k])
            drifts[k].append(float(np.abs(pk - p32_o).sum() / den))
    res['arm1_drift_pct'] = {k: [round(100*float(np.mean(v)), 2), round(100*float(np.median(v)), 2)] for k, v in drifts.items()}
    print('  arm1_resinv waveform drift % (mean, median) vs 32^3:', res['arm1_drift_pct'], flush=True)

    # 4. Timing jitter & lateral PGV spectrum on arm2_ampfilm vs p32 (n = 100)
    print('\n=== 4. Timing-Jitter & Lateral PGV Spectrum: arm2_ampfilm vs p32 (n = 100) ===', flush=True)
    bands = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)]
    b_filters = [butter(4, hi / 25.0, btype='low') if lo == 0.0 else butter(4, [lo / 25.0, hi / 25.0], btype='band')
                 for lo, hi in bands]
    kx = np.fft.fftfreq(32) * 32; ky = np.fft.fftfreq(32) * 32
    k_idx = np.digitize(np.sqrt(kx[:, None]**2 + ky[None, :]**2), np.arange(0., 16.5, 1.)) - 1
    iy_sub, ix_sub = np.meshgrid(np.arange(1, 32, 4), np.arange(1, 32, 4), indexing='ij')
    iy_sub, ix_sub = iy_sub.ravel(), ix_sub.ravel()

    jit_cmp = {}
    for label, ck, ar in [
        ('p32', f'{S_ROOT}/mlmc_pilot/bestmodel-mlmc-p32.pt', f'{S_ROOT}/mlmc_pilot/architecture-mlmc-p32.json'),
        ('arm2_ampfilm', f'{ARMS_DIR}/bestmodel-mlmc-arm2_ampfilm.pt', f'{ARMS_DIR}/architecture-mlmc-arm2_ampfilm.json'),
        ('arm3_pst', f'{ARMS_DIR}/bestmodel-mlmc-arm3_pst.pt', f'{ARMS_DIR}/architecture-mlmc-arm3_pst.json'),
    ]:
        m, cr = load_nd(ck, ar, device=dev)
        taus_b = [[] for _ in bands]; ar_b = [[] for _ in bands]; apa_b = [[] for _ in bands]; ca_b = [[] for _ in bands]
        lp_b = [np.zeros(16) for _ in bands]; lt_b = [np.zeros(16) for _ in bands]
        for fp in files[:100]:
            with h5py.File(fp, 'r') as h:
                meta = dict(read_meta(h), dt=0.02); a32 = h['a'][:].astype(np.float32)
                s = h['s'][:].astype(np.float64); M = h['moment'][:].astype(np.float64)
                u_gt = np.stack([h[c][:, :, ::2].astype(np.float64) for c in ('uE', 'uN', 'uZ')], 0)
            mi = model_inputs(a32, s, meta, moment=M, c_ref=cr, fixed=False, source_basis=True)
            tt = lambda v: torch.as_tensor(v[None], dtype=torch.float32, device=dev)
            with torch.no_grad():
                o = m(tt(mi['a_in']), tt(mi['s_vec']), tt(mi['cond']), tt(mi['L_over_lam']),
                      torch.tensor([mi['dt_hat']], dtype=torch.float32, device=dev), T_out=500)
                o = apply_stf(m, o, torch.tensor([mi['dt_hat']], device=dev))
                p = torch.stack([x[0, ..., 0] for x in o], 0).cpu().numpy().astype(np.float64) * float(mi['U'])
                tp_s, ts_s = travel_times(torch.as_tensor(a32[None], device=dev),
                                          torch.as_tensor(s[None], dtype=torch.float32, device=dev),
                                          L=(9600., 9600., 9600.), rec_order='yx')
                tp_np, ts_np = tp_s[0].cpu().numpy(), ts_s[0].cpu().numpy()
            for bi, (bf, af) in enumerate(b_filters):
                pf, uf = filtfilt(bf, af, p, axis=-1), filtfilt(bf, af, u_gt, axis=-1)
                pgv_p = np.sqrt(np.sum(pf**2, 0)).max(-1); pgv_t = np.sqrt(np.sum(uf**2, 0)).max(-1)
                Fp2 = np.abs(np.fft.fft2(pgv_p - pgv_p.mean()))**2; Ft2 = np.abs(np.fft.fft2(pgv_t - pgv_t.mean()))**2
                for kb in range(16):
                    mk = (k_idx == kb)
                    if mk.any(): lp_b[bi][kb] += Fp2[mk].mean(); lt_b[bi][kb] += Ft2[mk].mean()
                for iy, ix in zip(iy_sub, ix_sub):
                    i0 = max(0, int(round((tp_np[iy, ix] - 0.5) / 0.02)))
                    i1 = min(500, int(round((ts_np[iy, ix] + 3.0) / 0.02)))
                    if i1 - i0 < 40: continue
                    pw, uw = pf[:, iy, ix, i0:i1], uf[:, iy, ix, i0:i1]
                    nu, np_ = np.linalg.norm(uw), np.linalg.norm(pw)
                    if nu < 1e-12 or np_ < 1e-12: continue
                    bl, bd = 0, -1e30
                    for lag in range(-15, 16):
                        d_ = float(np.sum(pw[:, lag:] * uw[:, :pw.shape[1]-lag])) if lag >= 0 else float(np.sum(pw[:, :pw.shape[1]+lag] * uw[:, -lag:]))
                        if d_ > bd: bd, bl = d_, lag
                    taus_b[bi].append(bl * 0.02); ar_b[bi].append(np_ / nu); apa_b[bi].append(bd / (nu*nu)); ca_b[bi].append(bd / (np_*nu))
        jit_cmp[label] = {}
        print(f'  [{label}]', flush=True)
        for bi, (lo, hi) in enumerate(bands):
            taus = np.array(taus_b[bi]); sig = float(1.4826 * np.median(np.abs(taus - np.median(taus))))
            lr = (lp_b[bi] / (lt_b[bi] + 1e-30)).tolist()
            jit_cmp[label][f'{lo:g}-{hi:g}'] = dict(
                sig_ms=1e3*sig, A_raw=float(np.median(ar_b[bi])), A_proj_al=float(np.median(apa_b[bi])),
                corr_al=float(np.median(ca_b[bi])), lat_k1_4_8_12=[round(lr[k], 3) for k in (1, 4, 8, 12)]
            )
            print(f'    {lo:g}-{hi:g} Hz: sig={1e3*sig:4.1f}ms A_raw={np.median(ar_b[bi]):.3f} A_al={np.median(apa_b[bi]):.3f} corr_al={np.median(ca_b[bi]):.3f} lat={[round(lr[k],2) for k in (1,4,8,12)]}', flush=True)
    res['timing_cmp'] = jit_cmp
    json.dump(res, open(f'{OUT}/t1b_verify_arms.json', 'w'), indent=2)
    print(f'SAVED {OUT}/t1b_verify_arms.json', flush=True)


if __name__ == '__main__':
    main()
