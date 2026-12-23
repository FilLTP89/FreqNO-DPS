"""Regime 1 A100 Benchmark: Zero-Shot Resolution Adaptation via Polyphase Inference (PPI) on MIFNO.

Memory-optimized streaming edition (<4 GB CPU RAM, never OOMs on 400 samples!):
  Dataset: SEM3D_T1000_r130_g7/test + SEM3D_T1000_r130_g7_levels/test (n = 400 paired samples)
  Resolutions: 32^3 (native r=32), 64^3 (m=2, q=8), 128^3 (m=4, q=64)

Methods evaluated:
  - Native 32^3               (reference on archived a32, n=400)
  - Direct Zero-Shot          (fine a_R directly into G with geo_levels=True -> Prop. 1/7 aliasing, n=400)
  - Low+Pad                   (3D Fourier truncation to 32^3 -> G_32 -> Prop. 2/9 compressed baseline, n=400)
  - Stride_k0 / Stride_kmid   (single sublattice k=(0,0,0) vs non-zero phase k_mid -> phase bias, n=400)
  - PPI_Geo                   (MIFNO branch-aware geology-encoder 3D polyphase -> 1 trunk pass, n=400 at 64^3 & 128^3!)
  - PPI_Z                     (m vertical phases kx=ky=0 averaged -> m trunk passes, n=400 at 64^3 & 128^3!)
  - PPI_3D_Mean               (verbatim OHC78ch1GT §4.1 q=m^3 black-box average: n=400 at 64^3, n=n_q64 at 128^3)
  - PPI_3D_Aligned + Smooth3  (fused single-pass source-shifted horizontal polyphase: exact sub-pixel shift
                               AND Appendix N 3x3 uniform smoothing on 32m^2 -> [::m,::m])
"""
import argparse
import gc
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
    SequentialPolyphaseMIFNO,
    GeoEncoderPolyphaseMIFNO,
    LowPadMIFNO,
    StrideInterpMIFNO,
    polyphase_decompose_3d,
    polyphase_indices_2d,
    polyphase_recompose_2d,
    fourier_shift_2d,
    smooth_surface_2d,
    _shift_source_xy,
    _repeat_batch,
    _model_layout,
)

S = '/lustre/fsn1/projects/rech/yuw/upz57sx'
PT_DIR = f'{S}/SEM3D_T1000_r130_g7/test'
LV_DIR = f'{S}/SEM3D_T1000_r130_g7_levels/test'
M_DIR = f'{S}/MIFNO_logs/models'
STF_TRAIN = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
OUT_DIR = f'{S}/polyphase_outputs'

PF32 = 'MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film'
PF48 = 'MIFNO_ND3D-moment-dv48-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-normedsource-nd-tf16-cf0-film'
PB14 = 'MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3'

MODELS = {
    'p32': (
        f'{S}/mlmc_pilot/bestmodel-mlmc-p32.pt',
        f'{S}/mlmc_pilot/architecture-mlmc-p32.json',
        'uncapped',
    ),
    'B14': (
        f'{M_DIR}/bestmodel-{PB14}-B14-t256-epochs60.pt',
        f'{M_DIR}/architecture-{PB14}-B14-t256-epochs60.json',
        'uncapped',
    ),
    'v3final-nd': (
        f'{M_DIR}/bestmodel-{PF32}-v3final-nd-epochs100.pt',
        f'{M_DIR}/architecture-{PF32}-v3final-nd-epochs100.json',
        'uncapped',
    ),
    'v3final-vanilla': (
        f'{M_DIR}/bestmodel-{PF32}-v3final-vanilla-epochs100.pt',
        f'{M_DIR}/architecture-{PF32}-v3final-vanilla-epochs100.json',
        'uncapped',
    ),
    'v3final-nd48': (
        f'{M_DIR}/bestmodel-{PF48}-v3final-nd48-epochs100.pt',
        f'{M_DIR}/architecture-{PF48}-v3final-nd48-epochs100.json',
        'uncapped',
    ),
    'arm12_resinv_ampfilm': (
        f'{S}/track1_outputs/arms/bestmodel-mlmc-arm12_resinv_ampfilm.pt',
        f'{S}/track1_outputs/arms/architecture-mlmc-arm12_resinv_ampfilm.json',
        'strict_g1',
    ),
    'nd48_arm12_unified_p2': (
        f'{S}/track1_outputs/unified_p2/bestmodel-mlmc-nd48_arm12_unified_p2.pt',
        f'{S}/track1_outputs/unified_p2/architecture-mlmc-nd48_arm12_unified_p2.json',
        'strict_g1',
    ),
}

DT, N_OUT = 0.02, 500
BANDS = [(0, 1), (1, 2), (2, 3), (3, 5)]


def rl1(x, t):
    return float(sum(np.abs(x[c] - t[c]).sum() / max(np.abs(t[c]).sum(), 1e-30) for c in range(3)))


def band(u, lo, hi):
    U = np.fft.rfft(u, axis=-1)
    f = np.fft.rfftfreq(u.shape[-1], DT)
    U[..., (f < lo) | (f >= hi)] = 0
    return np.fft.irfft(U, n=u.shape[-1], axis=-1)


class StreamingMetrics:
    """Zero-bloat streaming evaluator matching eval_v3.py identically without storing 5 GB pred arrays."""

    def __init__(self):
        self.R = dict(rel_L1=[], **{f'band {lo}-{hi} Hz': [] for lo, hi in BANDS}, log10_pgv_ratio=[])

    def update(self, pred_batch, sample_batch):
        for x, b in zip(pred_batch, sample_batch):
            t = b['u'].astype(np.float64, copy=False)
            self.R['rel_L1'].append(rl1(x, t))
            for lo, hi in BANDS:
                self.R[f'band {lo}-{hi} Hz'].append(rl1(band(x, lo, hi), band(t, lo, hi)))
            self.R['log10_pgv_ratio'].append(float(np.log10(max(np.abs(x).max(), 1e-30) / max(np.abs(t).max(), 1e-30))))

    def finalize(self):
        out = {k: float(np.mean(v)) for k, v in self.R.items()}
        out['log10_pgv_ratio_abs_median'] = float(np.median(np.abs(self.R['log10_pgv_ratio'])))
        out['n'] = len(self.R['rel_L1'])
        out['per_sample_rel_L1'] = [round(v, 6) for v in self.R['rel_L1']]
        return out


def boot_diff(a, b, n_boot=5000, seed=42):
    n = min(len(a), len(b))
    d = np.asarray(a[:n], dtype=np.float64) - np.asarray(b[:n], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ms = d[idx].mean(axis=1)
    return dict(
        n=n,
        mean=float(d.mean()),
        ci95=[float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
        p_better=float((ms < 0).mean()),
    )


def load_dataset_light(n):
    """Load 32^3 geology + float32 targets only (~2.5 GB total for n=400); a64/a128 loaded lazily per batch!"""
    files = sorted(glob.glob(f'{PT_DIR}/sample*.h5'))
    files = [f for f in files if os.path.exists(os.path.join(LV_DIR, os.path.basename(f)))][:n]
    samples = []
    for f in files:
        name = os.path.basename(f)
        with h5py.File(f, 'r') as h:
            meta = read_meta(h)
            meta['dt'] = DT
            d = dict(
                name=name,
                lv_path=os.path.join(LV_DIR, name),
                meta=meta,
                a32=h['a'][:].astype(np.float32),
                s=h['s'][:].astype(np.float64),
                M=h['moment'][:].astype(np.float64),
                u=np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float32)[..., ::2][..., :N_OUT],
            )
        samples.append(d)
    return samples


def build_batch_mis(chunk, level, c_ref, fixed_scales, source_basis):
    mis = []
    for b in chunk:
        mi = model_inputs(b['a32'], b['s'], b['meta'], moment=b['M'],
                          c_ref=c_ref, fixed=fixed_scales, source_basis=source_basis)
        if level != 32:
            with h5py.File(b['lv_path'], 'r') as h:
                alvl = h[f'a{level}'][:].astype(np.float64)
            logV0 = float(np.log(b['a32'][0, 0, 0]) - mi['a_in'][0, 0, 0, 0])
            mi['a_in'] = (np.log(alvl) - logV0)[..., None].astype(np.float32)
        mis.append(mi)
    return mis


@torch.no_grad()
def eval_streaming(wrapper, base_model, samples, level, c_ref, dev, bs=8, T_out=N_OUT):
    sm = StreamingMetrics()
    for i0 in range(0, len(samples), bs):
        chunk = samples[i0:i0 + bs]
        mis = build_batch_mis(chunk, level, c_ref, base_model.fixed_scales, base_model.source_basis)
        t = lambda k: torch.as_tensor(np.stack([mi[k] for mi in mis]), dtype=torch.float32, device=dev)
        dt_hat = t('dt_hat')
        o = wrapper(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), dt_hat, T_out=T_out)
        o = apply_stf(base_model, o, dt_hat, STF_TRAIN)
        U = np.array([mi['U'] for mi in mis], dtype=np.float64)
        pred = torch.stack([x[..., 0] for x in o], 1).cpu().numpy().astype(np.float64) * U[:, None, None, None, None]
        sm.update(pred, chunk)
    return sm.finalize()


@torch.no_grad()
def eval_stride_phase_streaming(base_model, samples, level, phase, c_ref, dev, bs=8):
    m = level // 32
    kx, ky, kz = phase
    sm = StreamingMetrics()
    for i0 in range(0, len(samples), bs):
        chunk = samples[i0:i0 + bs]
        mis = build_batch_mis(chunk, level, c_ref, base_model.fixed_scales, base_model.source_basis)
        t = lambda k: torch.as_tensor(np.stack([mi[k] for mi in mis]), dtype=torch.float32, device=dev)
        a_sub = t('a_in')[:, kx::m, ky::m, kz::m, :].contiguous()
        dt_hat = t('dt_hat')
        o = base_model(a_sub, t('s_vec'), t('cond'), t('L_over_lam'), dt_hat, T_out=N_OUT)
        o = apply_stf(base_model, o, dt_hat, STF_TRAIN)
        U = np.array([mi['U'] for mi in mis], dtype=np.float64)
        pred = torch.stack([x[..., 0] for x in o], 1).cpu().numpy().astype(np.float64) * U[:, None, None, None, None]
        sm.update(pred, chunk)
    return sm.finalize()


@torch.no_grad()
def eval_aligned_fused_streaming(base_model, samples, level, c_ref, dev, max_phase_batch=16, also_smooth3=False):
    m = level // 32
    R = level
    layout = _model_layout(base_model)
    hz_order = polyphase_indices_2d(m)
    phases = [(kx, ky, kz) for (kx, ky) in hz_order for kz in range(m)]
    sm_sh = StreamingMetrics()
    sm_s3 = StreamingMetrics() if also_smooth3 else None

    for b in samples:
        mi = build_batch_mis([b], level, c_ref, base_model.fixed_scales, base_model.source_basis)[0]
        x = torch.as_tensor(mi['a_in'][None], dtype=torch.float32, device=dev)
        s = torch.as_tensor(mi['s_vec'][None], dtype=torch.float32, device=dev)
        cond = torch.as_tensor(mi['cond'][None], dtype=torch.float32, device=dev)
        L = torch.as_tensor(mi['L_over_lam'][None], dtype=torch.float32, device=dev)
        dt_hat = torch.as_tensor(np.array([mi['dt_hat']]), dtype=torch.float32, device=dev)

        x_all = polyphase_decompose_3d(x, m)
        outs = []
        for p0 in range(0, len(phases), max_phase_batch):
            chunk_p = phases[p0:p0 + max_phase_batch]
            kn = len(chunk_p)
            x_cat = torch.cat([x_all[:, kx * m * m + ky * m + kz] for (kx, ky, kz) in chunk_p], dim=0)
            s_cat = torch.cat([_shift_source_xy(s, -float(kx) / R, -float(ky) / R) for (kx, ky, kz) in chunk_p], dim=0)
            o_cat = base_model(x_cat, s_cat, _repeat_batch(cond, kn), _repeat_batch(L, kn), _repeat_batch(dt_hat, kn), T_out=N_OUT)
            for j in range(kn):
                outs.append((o_cat[0][j:j+1], o_cat[1][j:j+1], o_cat[2][j:j+1]))

        hz_avg = []
        inv_z = 1.0 / float(m)
        for h_idx in range(len(hz_order)):
            grp = outs[h_idx * m:(h_idx + 1) * m]
            hz_avg.append(tuple(sum(g[c] for g in grp) * inv_z for c in range(3)))

        U = float(mi['U'])
        inv_h = 1.0 / float(len(hz_order))
        acc = [None, None, None]
        for (kx, ky), o in zip(hz_order, hz_avg):
            sx, sy = float(kx) / m, float(ky) / m
            s1, s2 = (sy, sx) if layout == 'yx' else (sx, sy)
            for c in range(3):
                sh = fourier_shift_2d(o[c], s1, s2) * inv_h
                acc[c] = sh if acc[c] is None else (acc[c] + sh)
        o_sh = apply_stf(base_model, tuple(acc), dt_hat, STF_TRAIN)
        p_sh = torch.stack([t[..., 0] for t in o_sh], 1)[0].cpu().numpy().astype(np.float64) * U
        sm_sh.update([p_sh], [b])

        if also_smooth3:
            sm_list = []
            for c in range(3):
                stacked = torch.stack([o[c] for o in hz_avg], dim=1)
                sr = polyphase_recompose_2d(stacked, m, layout=layout)
                sr = smooth_surface_2d(sr, 3, 'uniform')[:, ::m, ::m, :, :].contiguous()
                sm_list.append(sr)
            o_sm = apply_stf(base_model, tuple(sm_list), dt_hat, STF_TRAIN)
            p_sm = torch.stack([t[..., 0] for t in o_sm], 1)[0].cpu().numpy().astype(np.float64) * U
            sm_s3.update([p_sm], [b])

    return sm_sh.finalize(), (sm_s3.finalize() if also_smooth3 else None)


@torch.no_grad()
def benchmark_latency_memory(label, ckpt, arch, sample, dev):
    m_base, c_ref = load_nd(ckpt, arch, device=dev)
    m_direct, _ = load_nd(ckpt, arch, device=dev, arch_overrides={'geo levels': True})
    dv = int(m_base.width)
    mpb_safe = 16 if dv <= 32 else 8
    prof = {}
    for lvl in (32, 64, 128):
        mi = build_batch_mis([sample], lvl, c_ref, m_base.fixed_scales, m_base.source_basis)[0]
        x = torch.as_tensor(mi['a_in'][None], dtype=torch.float32, device=dev)
        s = torch.as_tensor(mi['s_vec'][None], dtype=torch.float32, device=dev)
        c = torch.as_tensor(mi['cond'][None], dtype=torch.float32, device=dev)
        L = torch.as_tensor(mi['L_over_lam'][None], dtype=torch.float32, device=dev)
        dt = torch.as_tensor(np.array([mi['dt_hat']]), dtype=torch.float32, device=dev)

        methods = [('Direct', m_direct)]
        if lvl > 32:
            methods += [
                ('Low+Pad', LowPadMIFNO(m_base, coarse_size=32, superres=False)),
                ('PPI-Geo-Par', GeoEncoderPolyphaseMIFNO(m_base, coarse_size=32, sequential=False, max_phase_batch=64)),
                ('PPI-Geo-Seq', GeoEncoderPolyphaseMIFNO(m_base, coarse_size=32, sequential=True)),
                ('PPI-Z-Par', ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='input_z', max_phase_batch=8)),
                ('PPI-3D-Par', ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='input_mean', max_phase_batch=mpb_safe)),
                ('PPI-3D-Seq', SequentialPolyphaseMIFNO(m_base, coarse_size=32, mode='input_mean')),
            ]
            if lvl == 64:
                methods += [
                    ('PPI-SR-Par', ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='superres', max_phase_batch=8)),
                    ('PPI-SR-Seq', SequentialPolyphaseMIFNO(m_base, coarse_size=32, mode='superres')),
                ]
        prof[str(lvl)] = {}
        for mname, fn in methods:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                for _ in range(2):
                    _ = fn(x, s, c, L, dt, T_out=N_OUT)
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                base_mem = torch.cuda.memory_allocated(dev)
                n_rep = 8 if (lvl <= 64 or 'Geo' in mname or 'Direct' in mname or 'Low' in mname or 'Z-' in mname) else 2
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(n_rep):
                    _ = fn(x, s, c, L, dt, T_out=N_OUT)
                t1.record()
                torch.cuda.synchronize(dev)
                ms = t0.elapsed_time(t1) / n_rep
                peak_mib = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
                act_mib = (torch.cuda.max_memory_allocated(dev) - base_mem) / (1024 ** 2)
                prof[str(lvl)][mname] = dict(ms_per_sample=round(ms, 2), peak_mib=round(peak_mib, 1), act_mib=round(act_mib, 1))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                prof[str(lvl)][mname] = dict(oom=True)
        print(f'  [PROFILE {label} @ {lvl}^3] {prof[str(lvl)]}', flush=True)
    del m_base, m_direct
    torch.cuda.empty_cache()
    return prof


@torch.no_grad()
def check_symmetry_gates(label, ckpt, arch, samples_2, dev):
    m_base, c_ref = load_nd(ckpt, arch, device=dev)
    b0, b1 = samples_2[0], samples_2[1]
    mi_a = build_batch_mis([b0], 64, c_ref, m_base.fixed_scales, m_base.source_basis)[0]
    mi_b = build_batch_mis([dict(b0, M=b1['M'])], 64, c_ref, m_base.fixed_scales, m_base.source_basis)[0]
    mi_ab = build_batch_mis([dict(b0, M=b0['M'] + b1['M'])], 64, c_ref, m_base.fixed_scales, m_base.source_basis)[0]

    gates = {}
    wrappers = {
        'PPI_Geo': GeoEncoderPolyphaseMIFNO(m_base, coarse_size=32, sequential=False),
        'PPI_3D_Mean': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='input_mean'),
        'PPI_3D_Aligned': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='aligned_shift'),
        'PPI_SuperRes': ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='superres', smooth_kernel=3),
    }
    for name, w in wrappers.items():
        def _eval(mi, dt_s=DT, T_out=N_OUT):
            x = torch.as_tensor(mi['a_in'][None], dtype=torch.float32, device=dev)
            s = torch.as_tensor(mi['s_vec'][None], dtype=torch.float32, device=dev)
            c = torch.as_tensor(mi['cond'][None], dtype=torch.float32, device=dev)
            L = torch.as_tensor(mi['L_over_lam'][None], dtype=torch.float32, device=dev)
            dt_hat = torch.as_tensor(np.array([dt_s * b0['meta']['fmax']]), dtype=torch.float32, device=dev)
            o = w(x, s, c, L, dt_hat, T_out=T_out)
            o = apply_stf(m_base, o, dt_hat, STF_TRAIN)
            return torch.stack([t[..., 0] for t in o], 1)[0].cpu().numpy().astype(np.float64) * float(mi['U'])
        ua, ub, uab = _eval(mi_a), _eval(mi_b), _eval(mi_ab)
        r3_err = float(np.abs(uab - ua - ub).sum() / max(np.abs(uab).sum(), 1e-30))
        u100 = _eval(mi_a, dt_s=DT / 2, T_out=2 * N_OUT)
        dt_err = float(np.abs(u100[..., ::2] - ua).max() / max(np.abs(ua).max(), 1e-30))
        gates[name] = dict(r3_superpos_err=r3_err, dt_100vs50_max_rel=dt_err)
    print(f'  [SYMMETRY {label}] {gates}', flush=True)
    del m_base
    torch.cuda.empty_cache()
    return gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--n_q64', type=int, default=64)
    ap.add_argument('--models', nargs='+', default=list(MODELS.keys()))
    ap.add_argument('--levels', nargs='+', type=int, default=[64, 128])
    ap.add_argument('--do_profile', action='store_true')
    ap.add_argument('--do_symmetry', action='store_true')
    ap.add_argument('--out', default=f'{OUT_DIR}/zero_shot_n400.json')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading {args.n} lightweight r130 samples on {dev} (n_q64={args.n_q64})...', flush=True)
    t_load = time.time()
    samples = load_dataset_light(args.n)
    print(f'Loaded {len(samples)} samples in {time.time() - t_load:.1f}s', flush=True)

    results = {
        'n': len(samples),
        'n_q64': min(args.n_q64, len(samples)),
        'files': [b['name'] for b in samples],
        'levels': args.levels,
        'benchmarks': {},
        'bootstrap_ci': {},
        'profile': {},
        'symmetry_gates': {},
    }

    if args.do_profile:
        for prof_name in ('p32', 'v3final-nd48'):
            if prof_name in args.models:
                ckpt, arch, _ = MODELS[prof_name]
                results['profile'][prof_name] = benchmark_latency_memory(prof_name, ckpt, arch, samples[0], dev)

    if args.do_symmetry:
        for sym_name in ('v3final-nd48', 'nd48_arm12_unified_p2'):
            if sym_name in args.models:
                ckpt, arch, _ = MODELS[sym_name]
                results['symmetry_gates'][sym_name] = check_symmetry_gates(sym_name, ckpt, arch, samples[:2], dev)

    for label in args.models:
        ckpt, arch, family = MODELS[label]
        t_m = time.time()
        print(f'\n================ {label} ({family}) ================', flush=True)
        m_base, c_ref = load_nd(ckpt, arch, device=dev)
        m_direct, _ = load_nd(ckpt, arch, device=dev, arch_overrides={'geo levels': True})
        dv = int(m_base.width)
        mpb_q = 16 if dv <= 32 else 8

        bm = {'family': family, 'dv': dv}
        cis = {}

        bm['native_32'] = eval_streaming(m_base, m_base, samples, 32, c_ref, dev, bs=8)
        print(f'  [32^3] Native: rel_L1={bm["native_32"]["rel_L1"]:.4f} '
              f'bands=({bm["native_32"]["band 0-1 Hz"]:.3f}/{bm["native_32"]["band 1-2 Hz"]:.3f}/'
              f'{bm["native_32"]["band 2-3 Hz"]:.3f}/{bm["native_32"]["band 3-5 Hz"]:.3f}) '
              f'logPGV={bm["native_32"]["log10_pgv_ratio"]:+.3f}', flush=True)

        for lvl in args.levels:
            m_fac = lvl // 32
            lv_res = {}
            lv_ci = {}

            bs_dir = 4 if (lvl == 64) else (2 if dv <= 32 else 1)
            lv_res['Direct'] = eval_streaming(m_direct, m_direct, samples, lvl, c_ref, dev, bs=bs_dir)
            lv_res['Low+Pad'] = eval_streaming(LowPadMIFNO(m_base, coarse_size=32, superres=False), m_base, samples, lvl, c_ref, dev, bs=8)
            lv_res['Stride_k0'] = eval_streaming(StrideInterpMIFNO(m_base, coarse_size=32, superres=False), m_base, samples, lvl, c_ref, dev, bs=8)
            kmid = (m_fac // 2, m_fac // 2, m_fac // 2)
            lv_res['Stride_kmid'] = eval_stride_phase_streaming(m_base, samples, lvl, kmid, c_ref, dev, bs=8)
            is_strict = bool(getattr(m_base, 'geo_strict_g1', False))
            mpb_pgeo = (8 if dv <= 32 else 4) if is_strict else 64
            bs_pgeo = (2 if lvl == 64 else 1) if is_strict else (8 if lvl == 64 else 4)
            lv_res['PPI_Geo'] = eval_streaming(GeoEncoderPolyphaseMIFNO(m_base, coarse_size=32, sequential=False, max_phase_batch=mpb_pgeo),
                                               m_base, samples, lvl, c_ref, dev, bs=bs_pgeo)
            lv_res['PPI_Z'] = eval_streaming(ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='input_z', max_phase_batch=8),
                                             m_base, samples, lvl, c_ref, dev, bs=(4 if lvl == 64 else 2))

            n_bb = len(samples) if lvl == 64 else min(args.n_q64, len(samples))
            samp_bb = samples[:n_bb]
            lv_res['PPI_3D_Mean'] = eval_streaming(ParallelPolyphaseMIFNO(m_base, coarse_size=32, mode='input_mean', max_phase_batch=mpb_q),
                                                   m_base, samp_bb, lvl, c_ref, dev, bs=1)
            res_sh, res_s3 = eval_aligned_fused_streaming(m_base, samp_bb, lvl, c_ref, dev, max_phase_batch=mpb_q,
                                                          also_smooth3=(lvl == 64))
            lv_res['PPI_3D_Aligned'] = res_sh
            if res_s3 is not None:
                lv_res['PPI_3D_Aligned_Sm3'] = res_s3

            for mname, md in lv_res.items():
                if mname != 'Direct':
                    lv_ci[f'{mname}_vs_Direct'] = boot_diff(md['per_sample_rel_L1'], lv_res['Direct']['per_sample_rel_L1'])
                if mname != 'Low+Pad':
                    lv_ci[f'{mname}_vs_LowPad'] = boot_diff(md['per_sample_rel_L1'], lv_res['Low+Pad']['per_sample_rel_L1'])
                lv_ci[f'{mname}_vs_Native32'] = boot_diff(md['per_sample_rel_L1'], bm['native_32']['per_sample_rel_L1'])

            bm[f'lvl_{lvl}'] = lv_res
            cis[f'lvl_{lvl}'] = lv_ci
            summary = ' | '.join(f'{k}={v["rel_L1"]:.4f}(n={v["n"]})' for k, v in lv_res.items())
            print(f'  [{lvl}^3] {summary}', flush=True)
            gc.collect()

        results['benchmarks'][label] = bm
        results['bootstrap_ci'][label] = cis
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)
        print(f'  Finished {label} in {time.time() - t_m:.1f}s (saved {args.out})', flush=True)
        del m_base, m_direct
        gc.collect()
        torch.cuda.empty_cache()

    print(f'\nALL ZERO-SHOT BENCHMARKS COMPLETE -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
