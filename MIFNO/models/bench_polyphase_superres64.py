"""Regime 3 A100 Benchmark: True 32x32 -> 64x64 (300 m -> 150 m) Surface Wavefield Super-Resolution.

Evaluates translation-equivariant elastodynamic Polyphase Inference (PPI-SuperRes) against:
  - Low+Pad         (3D Fourier truncation to 32^3 -> G_32 -> 2D Fourier zero-pad to 64x64)
  - Stride+Bilinear (a64[::2,::2,::2] -> G_32 -> 2D Bilinear interp to 64x64)
  - Stride+Bicubic  (a64[::2,::2,::2] -> G_32 -> 2D Bicubic interp to 64x64)
  - PPI-SuperRes    (source-shifted horizontal polyphase, raw smooth=0, both z_mode='mean' & 'k0')
  - PPI-SR+Smooth3  (Appendix N 3x3 uniform averaging after P^{-1} recomposition)
  - PPI-SR+Smooth5  (Appendix N 5x5 uniform averaging after P^{-1} recomposition)

Measured against EXACT in-distribution ngll=7 64x64 SEM3D surface wavefield truth
($SCRATCH/SEM3D_r130_64x64_truth/sample*.h5, x_p = 150 + 150*p, y_q = 150 + 150*q):
  1. Full 64x64 grid rel_L1, rel_L2, per-band (0-1, 1-2, 2-3, 3-5 Hz) rel_L1, log10 PGV ratio
  2. Strict interior 63x63 (150..9450 m, eliminating the x/y=9600 boundary line)
  3. Unseen interleaved fine receivers ONLY (odd p or odd q: 3,072/4,096 stations never predicted by 32x32!)
  4. High-wavenumber radial 2D spatial PSD (k=1..31, specifically k > 16 sub-300 m energy recovery!)
  5. Saves complete 64x64 snapshots & sensor traces for 2 showcase events for publication figures.
"""
import argparse
import glob
import json
import os
import sys
import time
import h5py
import numpy as np
import torch

sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS')
sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models')
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf
from polyphase import (
    ParallelPolyphaseMIFNO,
    LowPadMIFNO,
    StrideInterpMIFNO,
)

S = '/lustre/fsn1/projects/rech/yuw/upz57sx'
TRUTH_DIR = f'{S}/SEM3D_r130_64x64_truth'
LV_DIR = f'{S}/SEM3D_T1000_r130_g7_levels/test'
M_DIR = f'{S}/MIFNO_logs/models'
STF_TRAIN = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
OUT_DIR = f'{S}/polyphase_outputs'

PF32 = 'MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film'
PF48 = 'MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film'

MODELS = {
    'p32': (
        f'{S}/mlmc_pilot/bestmodel-mlmc-p32.pt',
        f'{S}/mlmc_pilot/architecture-mlmc-p32.json',
    ),
    'v3final-vanilla': (
        f'{M_DIR}/bestmodel-{PF32}-v3final-vanilla-epochs100.pt',
        f'{M_DIR}/architecture-{PF32}-v3final-vanilla-epochs100.json',
    ),
    'v3final-nd48': (
        f'{M_DIR}/bestmodel-{PF48}-v3final-nd48-epochs100.pt',
        f'{M_DIR}/architecture-{PF48}-v3final-nd48-epochs100.json',
    ),
    'nd48_arm12_unified_p2': (
        f'{S}/track1_outputs/unified_p2/bestmodel-mlmc-nd48_arm12_unified_p2.pt',
        f'{S}/track1_outputs/unified_p2/architecture-mlmc-nd48_arm12_unified_p2.json',
    ),
}

DT, N_OUT = 0.02, 500
BANDS = [(0, 1), (1, 2), (2, 3), (3, 5)]


def rl1_mask(x, t, mask=None):
    # x, t: (3, Y, X, T)
    if mask is None:
        return float(sum(np.abs(x[c] - t[c]).sum() / max(np.abs(t[c]).sum(), 1e-30) for c in range(3)))
    return float(sum(np.abs(x[c][mask] - t[c][mask]).sum() / max(np.abs(t[c][mask]).sum(), 1e-30) for c in range(3)))


def rl2_mask(x, t, mask=None):
    if mask is None:
        return float(sum(np.linalg.norm(x[c] - t[c]) / max(np.linalg.norm(t[c]), 1e-30) for c in range(3)) / 3.0)
    return float(sum(np.linalg.norm(x[c][mask] - t[c][mask]) / max(np.linalg.norm(t[c][mask]), 1e-30) for c in range(3)) / 3.0)


def band(u, lo, hi):
    U = np.fft.rfft(u, axis=-1)
    f = np.fft.rfftfreq(u.shape[-1], DT)
    U[..., (f < lo) | (f >= hi)] = 0
    return np.fft.irfft(U, n=u.shape[-1], axis=-1)


def radial_psd_2d(u):
    """Isotropic radial 2D wavenumber power spectrum of surface velocity snapshots (3, S, S, T).
    Works on 63x63 or 64x64; returns array of length 32 for integer radial wavenumber bins k = 0..31."""
    S = u.shape[1]
    F2 = np.fft.fft2(u, axes=(1, 2), norm='ortho')
    P = (np.abs(F2) ** 2).mean(axis=-1).sum(axis=0)
    ky = np.fft.fftfreq(S) * float(S)
    kx = np.fft.fftfreq(S) * float(S)
    KY, KX = np.meshgrid(ky, kx, indexing='ij')
    KR = np.round(np.sqrt(KX ** 2 + KY ** 2)).astype(int)
    psd = np.zeros(32, dtype=np.float64)
    for k in range(32):
        m = (KR == k)
        psd[k] = float(P[m].mean()) if m.any() else 0.0
    return psd


def eval_superres_metrics(preds, samples):
    # Exact aligned interior 63x63 grid: x_p = 150 + 150*p, y_q = 150 + 150*q (p, q = 0..62 -> 150..9450 m)
    YY, XX = np.meshgrid(np.arange(63), np.arange(63), indexing='ij')
    mask_int63 = np.ones((63, 63), dtype=bool)
    mask_even = ((YY % 2) == 0) & ((XX % 2) == 0)
    mask_odd = ~mask_even  # 2,945 unseen interleaved fine receivers inside [150, 9450]^2

    agg = {k: [] for k in (
        'rel_L1_int63', 'rel_L2_int63', 'rel_L1_even32', 'rel_L1_odd_unseen',
        'rel_L2_odd_unseen', 'corr_int63', 'corr_odd_unseen', 'rms_ratio_odd',
        'log10_pgv_ratio', 'hf_k17_31_power_ratio',
        *[f'band {lo}-{hi} Hz' for lo, hi in BANDS],
        *[f'odd_band {lo}-{hi} Hz' for lo, hi in BANDS],
    )}
    psd_pred_list, psd_true_list = [], []

    for x_full, b in zip(preds, samples):
        x = x_full[:, :63, :63, :]
        t = b['u63']
        agg['rel_L1_int63'].append(rl1_mask(x, t, mask_int63))
        agg['rel_L2_int63'].append(rl2_mask(x, t, mask_int63))
        agg['rel_L1_even32'].append(rl1_mask(x, t, mask_even))
        agg['rel_L1_odd_unseen'].append(rl1_mask(x, t, mask_odd))
        agg['rel_L2_odd_unseen'].append(rl2_mask(x, t, mask_odd))
        agg['corr_int63'].append(float(np.sum(x * t) / (np.linalg.norm(x) * np.linalg.norm(t) + 1e-30)))
        xo, to = x[:, mask_odd], t[:, mask_odd]
        agg['corr_odd_unseen'].append(float(np.sum(xo * to) / (np.linalg.norm(xo) * np.linalg.norm(to) + 1e-30)))
        agg['rms_ratio_odd'].append(float(np.linalg.norm(xo) / max(np.linalg.norm(to), 1e-30)))
        agg['log10_pgv_ratio'].append(float(np.log10(max(np.abs(x).max(), 1e-30) / max(np.abs(t).max(), 1e-30))))
        for lo, hi in BANDS:
            xb, tb = band(x, lo, hi), band(t, lo, hi)
            agg[f'band {lo}-{hi} Hz'].append(rl1_mask(xb, tb, mask_int63))
            agg[f'odd_band {lo}-{hi} Hz'].append(rl1_mask(xb, tb, mask_odd))
        pp, pt = radial_psd_2d(x), radial_psd_2d(t)
        psd_pred_list.append(pp); psd_true_list.append(pt)
        agg['hf_k17_31_power_ratio'].append(float(pp[17:].sum() / max(pt[17:].sum(), 1e-30)))

    out = {k: float(np.mean(v)) for k, v in agg.items()}
    out['n'] = len(samples)
    out['per_sample_rel_L1_int63'] = [round(v, 5) for v in agg['rel_L1_int63']]
    out['per_sample_rel_L1_odd'] = [round(v, 5) for v in agg['rel_L1_odd_unseen']]
    out['radial_psd_pred'] = np.mean(psd_pred_list, axis=0).tolist()
    out['radial_psd_true'] = np.mean(psd_true_list, axis=0).tolist()
    return out


def align_sem3d_63(u64_raw):
    """Correct SEM3D's exact -300 m element-face snapping at x, y = 300*(i+1):
    In SEM3D's 300 m mesh, sensors placed exactly on element faces x = 300*(i+1) (odd raw index 2i+1)
    are recorded at the left face x = 300*i (verified to 5 decimal places on 0-1 Hz waveforms).
    Therefore, on the exact uniform 63x63 interior lattice x_p = 150 + 150*p (p=0..62 -> 150..9450 m):
      - even p = 2i   (150 + 300*i) comes from raw index 2i   (element center, exact)
      - odd  p = 2i+1 (300 + 300*i) comes from raw index 2i+3 (labeled 300*(i+2), recorded at 300*(i+1)!)
    """
    idx = np.empty(63, dtype=int)
    idx[0::2] = np.arange(0, 64, 2)  # 0, 2, ..., 62 -> 150, 450, ..., 9450 m
    idx[1::2] = np.arange(3, 64, 2)  # 3, 5, ..., 63 -> 300, 600, ..., 9300 m
    u63 = u64_raw[:, idx, :, :][:, :, idx, :]
    # Sanity gate: 150 m adjacent correlation must exceed 300 m skip-1 correlation!
    c150 = float(np.sum(u63[:, ::2, 0:62:2] * u63[:, ::2, 1:63:2]) /
                 (np.linalg.norm(u63[:, ::2, 0:62:2]) * np.linalg.norm(u63[:, ::2, 1:63:2]) + 1e-30))
    c300 = float(np.sum(u63[:, ::2, 0:62:2] * u63[:, ::2, 2:63:2]) /
                 (np.linalg.norm(u63[:, ::2, 0:62:2]) * np.linalg.norm(u63[:, ::2, 2:63:2]) + 1e-30))
    assert c150 > c300 + 0.10, f'Aligned 63x63 sanity gate failed: c150={c150:.3f} vs c300={c300:.3f}'
    return u63


def load_truth_64(truth_dir):
    files = sorted(glob.glob(f'{truth_dir}/sample*.h5'))
    samples = []
    for f in files:
        name = os.path.basename(f)
        lv_path = os.path.join(LV_DIR, name)
        if not os.path.exists(lv_path):
            continue
        with h5py.File(f, 'r') as h:
            meta = read_meta(h)
            meta['dt'] = DT
            u64_raw = np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::2][..., :N_OUT]
            d = dict(
                name=name,
                meta=meta,
                a32=h['a'][:].astype(np.float32),
                s=h['s'][:].astype(np.float64),
                M=h['moment'][:].astype(np.float64),
                u63=align_sem3d_63(u64_raw),
                nested_diff=float(h.attrs.get('nested_32_rel_L1_diff', -1.0)),
            )
        with h5py.File(lv_path, 'r') as h:
            d['a64'] = h['a64'][:].astype(np.float32)
        samples.append(d)
    return samples


@torch.no_grad()
def predict_all(wrapper, base_model, samples, c_ref, dev):
    preds = []
    for b in samples:
        mi = model_inputs(b['a32'], b['s'], b['meta'], moment=b['M'],
                          c_ref=c_ref, fixed=base_model.fixed_scales, source_basis=base_model.source_basis)
        logV0 = float(np.log(b['a32'][0, 0, 0]) - mi['a_in'][0, 0, 0, 0])
        a64_in = (np.log(b['a64'].astype(np.float64)) - logV0)[..., None].astype(np.float32)
        x = torch.as_tensor(a64_in[None], dtype=torch.float32, device=dev)
        s = torch.as_tensor(mi['s_vec'][None], dtype=torch.float32, device=dev)
        c = torch.as_tensor(mi['cond'][None], dtype=torch.float32, device=dev)
        L = torch.as_tensor(mi['L_over_lam'][None], dtype=torch.float32, device=dev)
        dt_hat = torch.as_tensor(np.array([mi['dt_hat']]), dtype=torch.float32, device=dev)
        o = wrapper(x, s, c, L, dt_hat, T_out=N_OUT)
        o = apply_stf(base_model, o, dt_hat, STF_TRAIN)
        u = torch.stack([t[..., 0] for t in o], 1)[0].cpu().numpy().astype(np.float64) * float(mi['U'])
        preds.append(u)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth_dir', default=TRUTH_DIR)
    ap.add_argument('--out', default=f'{OUT_DIR}/superres64_results.json')
    ap.add_argument('--snap_out', default=f'{OUT_DIR}/superres64_showcase.npz')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    samples = load_truth_64(args.truth_dir)
    assert len(samples) > 0, f'No 64x64 truth files found in {args.truth_dir}'
    print(f'Loaded {len(samples)} exact 64x64 SEM3D truth runs: {[b["name"] for b in samples]}', flush=True)
    print(f'Nested 32x32 verification diffs: {[round(b["nested_diff"], 8) for b in samples]}', flush=True)

    results = {
        'n': len(samples),
        'files': [b['name'] for b in samples],
        'nested_32_diffs': [b['nested_diff'] for b in samples],
        'models': {},
    }

    showcase = {
        'sample_names': np.array([b['name'] for b in samples[:2]]),
        's_xyz': np.stack([b['s'] for b in samples[:2]]),
        'a64': np.stack([b['a64'] for b in samples[:2]]),
        'u63_true': np.stack([b['u63'].astype(np.float32) for b in samples[:2]]),
    }

    for label, (ckpt, arch) in MODELS.items():
        print(f'\n================ SUPERRES 64x64: {label} ================', flush=True)
        m_base, c_ref = load_nd(ckpt, arch, device=dev)
        methods = {
            'Low+Pad': LowPadMIFNO(m_base, coarse_size=32, superres=True),
            'Stride+Bilinear': StrideInterpMIFNO(m_base, coarse_size=32, superres=True, interp_mode='bilinear'),
            'Stride+Bicubic': StrideInterpMIFNO(m_base, coarse_size=32, superres=True, interp_mode='bicubic'),
            'PPI_SR_raw': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='superres', smooth_kernel=0, z_mode='mean'),
            'PPI_SR_k0z': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='superres', smooth_kernel=0, z_mode='k0'),
            'PPI_SR_Sm3': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='superres', smooth_kernel=3, z_mode='mean'),
            'PPI_SR_Sm5': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='superres', smooth_kernel=5, z_mode='mean'),
        }
        res_m = {}
        for mname, w in methods.items():
            preds = predict_all(w, m_base, samples, c_ref, dev)
            res_m[mname] = eval_superres_metrics(preds, samples)
            r = res_m[mname]
            print(f'  {mname:16s} | int63={r["rel_L1_int63"]:.4f} | odd={r["rel_L1_odd_unseen"]:.4f} '
                  f'| ev32={r["rel_L1_even32"]:.4f} | corr_odd={r["corr_odd_unseen"]:.3f} | rms_odd={r["rms_ratio_odd"]:.3f} '
                  f'| k>16={r["hf_k17_31_power_ratio"]:.3f} '
                  f'| bands=({r["odd_band 0-1 Hz"]:.3f}/{r["odd_band 1-2 Hz"]:.3f}/'
                  f'{r["odd_band 2-3 Hz"]:.3f}/{r["odd_band 3-5 Hz"]:.3f})', flush=True)
            if label == 'nd48_arm12_unified_p2' and mname in ('Low+Pad', 'Stride+Bilinear', 'Stride+Bicubic', 'PPI_SR_raw', 'PPI_SR_k0z', 'PPI_SR_Sm3'):
                showcase[f'pred_{mname}'] = np.stack([p[:, :63, :63, :].astype(np.float32) for p in preds[:2]])
            if label == 'v3final-nd48' and mname in ('Low+Pad', 'Stride+Bilinear', 'PPI_SR_raw', 'PPI_SR_k0z', 'PPI_SR_Sm3'):
                showcase[f'nd48_{mname}'] = np.stack([p[:, :63, :63, :].astype(np.float32) for p in preds[:2]])

        results['models'][label] = res_m
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)
        del m_base
        torch.cuda.empty_cache()

    np.savez_compressed(args.snap_out, **showcase)
    print(f'\nSAVED {args.out} & {args.snap_out}', flush=True)


if __name__ == '__main__':
    main()
