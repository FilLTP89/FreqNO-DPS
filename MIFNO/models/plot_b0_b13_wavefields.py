"""Generate wavefield snapshots and 3-component / distance time histories for EVERY B0-B13 + v3final-nd
(plus surface-force Stage 1 vs Stage 2 wavefields), saved straight to --out_dir for the comparison artifact.

Outputs:
  fig5_wavefield_snapshots.png      15 rows (SEM3D, B0..B13, v3final-nd) x 5 cols (4 uZ snapshots + peak-time error)
  fig6_waveforms_components.png     14 rows (B0..B13, v3final-nd) x 3 cols (E, N, Z at median receiver)
  fig7_waveforms_distance.png       14 rows (B0..B13, v3final-nd) x 3 cols (Z at nearest, median, farthest receiver)
  fig8_force_stage2_wavefields.png  Surface force: SEM3D vs Stage 1 (v3final-nd) vs Stage 1+2 (s4f) snapshots + traces
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplconfig')
import argparse
import glob
import json
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf
from v3_stage2 import Stage2Green, build_stage2, FORCE_SLICE

M = '../logs/models'
PA = ('MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain9700-batchsize8-'
      'normedsource-nd-tf16-cf0-film-v3')
PF = ('MIFNO_ND3D-moment-dv32-12layers-S32-T320-learningrate0p0016-Ntrain40000-batchsize8-'
      'normedsource-nd-tf16-cf0-film')
STF = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
DT, N_OUT, L, COMP = 0.02, 500, 9600.0, ('E', 'N', 'Z')

CASES = [
    ('B0', 'baseline (no geo_yx)'),
    ('B1', '+ geo_yx'),
    ('B2', '+ spectral_head + STF'),
    ('B3', '+ band loss'),
    ('B4', '+ AGC loss'),
    ('B5', '+ arrival features'),
    ('B6', '+ band + AGC + arr'),
    ('B7', '+ green_heads 6'),
    ('B8', '+ 60 modes tail'),
    ('B9', '+ 128 latent (best B0–10)'),
    ('B10', 'B9 + fft_fix'),
    ('B11', 'B9 + B6 losses (LF/fault)'),
    ('B13', 'B9 + moveout_spread (HF/PGV)'),
    ('v3final-nd', '40k joint (9 heads)'),
]

p = argparse.ArgumentParser()
p.add_argument('--point_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_sharp/test'))
p.add_argument('--force_dir', default=os.path.expandvars('$SCRATCH/SEM3D_v3_force/test'))
p.add_argument('--out_dir', required=True)
p.add_argument('--n', type=int, default=24)
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(args.out_dir, exist_ok=True)

ACCENT, ACCENT2, INK, INK2, MUTED, GRID, SURF = '#1f6feb', '#d62728', '#0b0b0b', '#444444', '#767676', '#e2e2dd', '#ffffff'
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.edgecolor': '#888888',
    'axes.labelcolor': INK2,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'text.color': INK,
    'axes.titlecolor': INK,
    'figure.facecolor': SURF,
    'axes.facecolor': SURF,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#cccccc',
})


def load_sample(path, is_force=False):
    with h5py.File(path, 'r') as h:
        d = dict(
            path=path, meta=read_meta(h),
            a=h['a'][:].astype(np.float32),
            s=h['s'][:].astype(np.float64),
            M=h['moment'][:].astype(np.float64),
            u=np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::2][..., :N_OUT],
        )
        if is_force and 'force' in h:
            d['F'] = h['force'][:].astype(np.float64)
            d['F0'] = float(h.attrs['force_amplitude'])
    d['meta']['dt'] = DT
    return d


def ckpt_arch_for(case):
    if case == 'v3final-nd':
        return f'{M}/bestmodel-{PF}-v3final-nd-epochs100.pt', f'{M}/architecture-{PF}-v3final-nd-epochs100.json'
    return f'{M}/bestmodel-{PA}-{case}-epochs60.pt', f'{M}/architecture-{PA}-{case}-epochs60.json'


# ------------------------------------------------------------------------------ 1. Load median-PGV moment event
files = sorted(glob.glob(f'{args.point_dir}/sample*.h5'))[:args.n]
S = [load_sample(f) for f in files]
pk = np.array([np.abs(b['u']).max() for b in S])
ev = int(np.argsort(pk)[len(pk) // 2])
b = S[ev]
ev_name = os.path.basename(b['path'])
print(f'Moment event ({len(S)} scanned): idx={ev} ({ev_name}), src=({b["s"][0]:.0f}, {b["s"][1]:.0f}, {b["s"][2]:.0f}) m', flush=True)

cgrid = (np.arange(32) + 0.5) * L / 32.0
yy, xx = np.meshgrid(cgrid, cgrid, indexing='ij')
sx, sy, sz = b['s']
dist = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2 + sz ** 2)
flat = np.argsort(dist.ravel())
picks = [('nearest', flat[0]), ('median', flat[len(flat) // 2]), ('farthest', flat[-1])]
picks = [(nm, int(k // 32), int(k % 32)) for nm, k in picks]
print('Receivers:', ', '.join(f'{nm} r={dist[iy, ix]/1000:.2f} km ({iy},{ix})' for nm, iy, ix in picks), flush=True)

# Predict full 3D wavefields (3, 32, 32, 500) for all 14 models
preds = {}
ev_stats = {}
for case, _ in CASES:
    ck, ar = ckpt_arch_for(case)
    m, c_ref = load_nd(ck, ar, dev)
    mi = model_inputs(b['a'], b['s'], b['meta'], moment=b['M'], c_ref=c_ref,
                      fixed=m.fixed_scales, source_basis=m.source_basis)
    t = lambda k: torch.as_tensor(mi[k][None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        o = m(t('a_in'), t('s_vec'), t('cond'), t('L_over_lam'), t('dt_hat'), T_out=N_OUT)
        o = apply_stf(m, o, t('dt_hat'), STF)
    pr = torch.stack([q[..., 0] for q in o], 1)[0].cpu().numpy().astype(np.float64) * mi['U']
    preds[case] = pr
    rel = sum(np.abs(pr[c] - b['u'][c]).sum() / max(np.abs(b['u'][c]).sum(), 1e-30) for c in range(3))
    pgv_t = np.sqrt((b['u'] ** 2).sum(0)).max(-1)
    pgv_p = np.sqrt((pr ** 2).sum(0)).max(-1)
    pgv_log = float(np.mean(np.log10(np.maximum(pgv_p, 1e-30) / np.maximum(pgv_t, 1e-30))))
    ev_stats[case] = (float(rel), pgv_log)
    print(f'  {case:11s}: event rel_L1={rel:.3f}  log10_PGV={pgv_log:+.3f}', flush=True)
    del m
    torch.cuda.empty_cache()

tt = np.arange(N_OUT) * DT

# ------------------------------------------------------------------------------ 2. FIGURE 5: 2D Surface Snapshots
# Pick 4 informative snapshot times from true Z surface RMS energy curve
uZ_true = b['u'][2]  # (32, 32, 500)
rms_t = np.sqrt((uZ_true ** 2).mean(axis=(0, 1)))
t_peak_idx = int(np.argmax(rms_t))
t_peak = t_peak_idx * DT
# Choose 4 well-spaced snapshots: onset/early wavefront, peak wavefront, scattered body/surface wave, late coda
snap_times = [
    max(0.8, round(t_peak - 0.7, 1)),
    round(t_peak, 1),
    min(8.0, round(t_peak + 1.5, 1)),
    min(9.0, round(t_peak + 3.5, 1)),
]
snap_idx = [min(N_OUT - 1, int(round(ts / DT))) for ts in snap_times]
print('Snapshot times (s):', snap_times, 'indices:', snap_idx, flush=True)

# 15 rows (SEM3D + 14 models) x 5 cols (4 uZ snapshots + peak-time absolute error map)
rows_snap = [('SEM3D\n(truth)', 'reference')] + CASES
nr, nc = len(rows_snap), 5
fig, axes = plt.subplots(nr, nc, figsize=(11.5, 1.25 * nr + 1.1),
                         gridspec_kw=dict(hspace=0.14, wspace=0.08))

# Shared per-column color scale = 98th percentile of |SEM3D| at each snapshot time
vlims = [max(float(np.percentile(np.abs(uZ_true[:, :, idx]), 99.0)), 1e-30) for idx in snap_idx]
err_vmax = vlims[1] * 0.9

for i, (case, note) in enumerate(rows_snap):
    field = uZ_true if i == 0 else preds[case][2]
    for j in range(4):
        ax = axes[i, j]
        idx = snap_idx[j]
        im = ax.imshow(field[:, :, idx], origin='lower', extent=[0, L/1000, 0, L/1000],
                       cmap='RdBu_r', vmin=-vlims[j], vmax=vlims[j], interpolation='bilinear')
        ax.plot(sx/1000, sy/1000, marker='*', color='#ffd700', markeredgecolor='black', markersize=6, mew=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color('#444444' if i in (0, 11, 12, 13, 14) else '#cccccc')
            sp.set_linewidth(1.2 if i in (0, 12, 13, 14) else 0.5)
        if i == 0:
            ax.set_title(f'$u_Z$ at $t = {snap_times[j]:.1f}$ s', fontsize=9.5, fontweight='bold', pad=6)
        if j == 0:
            if i == 0:
                ax.set_ylabel('SEM3D\n(truth)', fontsize=8.8, fontweight='bold', rotation=0, ha='right', va='center', labelpad=8)
            else:
                rl, pgv = ev_stats[case]
                lbl = f'{case}\nL1 {rl:.2f} | PGV {pgv:+.2f}'
                fw = 'bold' if case in ('B9', 'B11', 'B13', 'v3final-nd') else 'normal'
                col = '#b5179e' if case == 'v3final-nd' else ('#d62728' if case == 'B13' else ('#1f6feb' if case == 'B11' else INK))
                ax.set_ylabel(lbl, fontsize=7.8, fontweight=fw, color=col, rotation=0, ha='right', va='center', labelpad=8)

    # 5th column: Peak-time residual |pred - SEM3D| (or true PGV map on row 0)
    ax = axes[i, 4]
    if i == 0:
        pgv_map = np.sqrt((b['u'] ** 2).sum(0)).max(-1)
        im_p = ax.imshow(np.log10(np.maximum(pgv_map, 1e-12)), origin='lower', extent=[0, L/1000, 0, L/1000],
                         cmap='viridis', interpolation='bilinear')
        ax.plot(sx/1000, sy/1000, marker='*', color='#ffd700', markeredgecolor='black', markersize=6, mew=0.6)
        ax.set_title(f'Row 0: log10 PGV\nRows 1–14: |Err| @ {snap_times[1]:.1f} s', fontsize=8.3, fontweight='bold', pad=6)
    else:
        err = np.abs(field[:, :, snap_idx[1]] - uZ_true[:, :, snap_idx[1]])
        im_e = ax.imshow(err, origin='lower', extent=[0, L/1000, 0, L/1000],
                         cmap='magma_r', vmin=0, vmax=err_vmax, interpolation='bilinear')
        ax.plot(sx/1000, sy/1000, marker='*', color='#00d4ff', markeredgecolor='black', markersize=5.5, mew=0.5)
        e_rel = err.sum() / max(np.abs(uZ_true[:, :, snap_idx[1]]).sum(), 1e-30)
        ax.text(0.96, 0.05, f'{e_rel:.2f}', transform=ax.transAxes, ha='right', va='bottom',
                fontsize=7, fontweight='bold', color='black',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('#444444' if i in (0, 12, 13, 14) else '#cccccc')
        sp.set_linewidth(1.2 if i in (0, 12, 13, 14) else 0.5)

fig.suptitle(f'Surface Wavefield Snapshots ($u_Z$, 9.6×9.6 km) — SEM3D vs B0–B13 & v3final-nd ({ev_name})',
             fontsize=12, fontweight='bold', y=0.995)
fig.text(0.5, 0.004,
         'Cols 1–4: uZ normalized to 99th-pct |SEM3D| at each snapshot time (RdBu_r, shared scale per column); star = epicenter. '
         'Col 5: peak-time residual |pred − SEM3D| (darker = larger error, inset = snapshot rel L1).',
         ha='center', fontsize=7.5, color=MUTED)
out5 = f'{args.out_dir}/fig5_wavefield_snapshots.png'
fig.savefig(out5, dpi=180, bbox_inches='tight', facecolor=SURF)
plt.close(fig)
print('Wrote', out5, flush=True)


# ------------------------------------------------------------------------------ 3. FIGURES 6 & 7: Time Histories
def waveform_grid(fname, cols, title):
    nr_w, nc_w = len(CASES), len(cols)
    fig, ax = plt.subplots(nr_w, nc_w, figsize=(3.9 * nc_w, 0.96 * nr_w + 0.9), sharex=True,
                           gridspec_kw=dict(hspace=0.44, wspace=0.14))
    for i, (case, note) in enumerate(CASES):
        rl_ev, pgv_ev = ev_stats[case]
        col_line = '#b5179e' if case == 'v3final-nd' else ('#d62728' if case == 'B13' else ('#0d6efd' if case == 'B11' else ACCENT))
        for j, (ctitle, ci, iy, ix) in enumerate(cols):
            a = ax[i, j]
            truth = b['u'][ci, iy, ix]
            pred = preds[case][ci, iy, ix]
            sc = max(np.abs(truth).max(), 1e-30)
            a.axhline(0, color=GRID, lw=0.5, zorder=1)
            for s_ in (1, -1):
                a.axhline(s_, color=GRID, lw=0.5, ls=(0, (3, 3)), zorder=1)
            a.plot(tt, truth / sc, color=INK, lw=0.95, zorder=3, label='SEM3D' if (i == 0 and j == 0) else None)
            a.plot(tt, pred / sc, color=col_line, lw=1.35, alpha=0.92, zorder=4, label='MIFNO' if (i == 0 and j == 0) else None)
            r = np.abs(pred - truth).sum() / max(np.abs(truth).sum(), 1e-30)
            pk_r = np.abs(pred).max() / sc
            a.text(0.99, 0.06, f'L1 {r:.2f} | pk {pk_r:.2f}', transform=a.transAxes,
                   ha='right', va='bottom', fontsize=6.6, color='#555555',
                   bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.75))
            a.set_ylim(-2.1, 2.1); a.set_yticks([-1, 0, 1]); a.tick_params(length=2, labelsize=7)
            if i == 0:
                a.set_title(ctitle, fontsize=9, fontweight='bold', pad=6)
            if j == 0:
                fw = 'bold' if case in ('B9', 'B11', 'B13', 'v3final-nd') else 'normal'
                a.set_ylabel(case, fontsize=8.8, fontweight=fw, color=col_line if fw == 'bold' else INK,
                             rotation=0, ha='right', va='center', labelpad=26, y=0.68)
                a.text(-0.10, 0.26, f'{note}\nev L1 {rl_ev:.2f}', transform=a.transAxes,
                       ha='right', va='top', fontsize=6.2, color=MUTED, linespacing=1.25)
            if i == nr_w - 1:
                a.set_xlabel('Time (s)', fontsize=8.5)
    ax[0, 0].legend(loc='upper left', bbox_to_anchor=(0, 1.85), ncol=2, fontsize=8)
    fig.suptitle(title, x=0.02, y=0.996, ha='left', fontsize=11, fontweight='bold')
    fig.text(0.02, 0.003,
             'Each trace normalized by true peak at that receiver/component; dashed lines at ±1 mark true peak amplitude.',
             ha='left', fontsize=7, color=MUTED)
    out = f'{args.out_dir}/{fname}'
    fig.savefig(out, dpi=180, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('Wrote', out, flush=True)


nm_m, iy_m, ix_m = picks[1]
waveform_grid(
    'fig6_waveforms_components.png',
    [(f'{c_} — {nm_m} receiver ({dist[iy_m, ix_m]/1000:.1f} km)', k, iy_m, ix_m) for k, c_ in enumerate(COMP)],
    f'3-Component Time Histories (E, N, Z) Across B0–B13 & v3final-nd vs SEM3D ({ev_name})'
)
waveform_grid(
    'fig7_waveforms_distance.png',
    [(f'Z — {nm_} receiver ({dist[iy_, ix_]/1000:.1f} km)', 2, iy_, ix_) for nm_, iy_, ix_ in picks],
    f'Vertical Time Histories with Epicentral Distance Across B0–B13 & v3final-nd vs SEM3D ({ev_name})'
)


# ------------------------------------------------------------------------------ 4. FIGURE 8: Surface Force Stage 1 vs Stage 2
SNAP_DIR = os.path.expandvars('$SCRATCH/step4_stage1')
s1_ck, s1_ar = f'{SNAP_DIR}/stage1_ckpt.pt', f'{SNAP_DIR}/stage1_arch.json'
s2_ck = f'{M}/bestmodel-stage2-s4force-tail256-dv32.pt'
if os.path.exists(s1_ck) and os.path.exists(s2_ck):
    f_files = sorted(glob.glob(f'{args.force_dir}/sample*.h5'))[:32]
    Sf = [load_sample(f, is_force=True) for f in f_files]
    # Pick a representative vertical/oblique surface force with median PGV
    fpk = np.array([np.abs(q['u']).max() for q in Sf])
    bf = Sf[int(np.argsort(fpk)[len(fpk) // 2])]
    bf_name = os.path.basename(bf['path'])
    s1, c_ref = load_nd(s1_ck, s1_ar, dev)
    A1 = json.load(open(s1_ar))
    c_ref_F = float(A1['scaling'].get('c_ref_F') or 1.0)
    s2, _ = build_stage2(s1_ar, tail=256)
    bundle = Stage2Green(s1, s2.to(dev), basis_slice=FORCE_SLICE, zero_init=False).to(dev).eval()
    bundle.load_state_dict(torch.load(s2_ck, map_location=dev), strict=False)
    mi = model_inputs(bf['a'], bf['s'], bf['meta'], moment=bf['M'], force_amp=bf['F0'], force=bf['F'],
                      c_ref=c_ref, c_ref_F=c_ref_F, fixed=s1.fixed_scales, source_basis=True)
    tf = lambda k: torch.as_tensor(mi[k][None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        o1 = apply_stf(s1, s1(tf('a_in'), tf('s_vec'), tf('cond'), tf('L_over_lam'), tf('dt_hat'), T_out=N_OUT), tf('dt_hat'), STF)
        o2 = apply_stf(s1, bundle(tf('a_in'), tf('s_vec'), tf('cond'), tf('L_over_lam'), tf('dt_hat'), T_out=N_OUT), tf('dt_hat'), STF)
    pr1 = torch.stack([q[..., 0] for q in o1], 1)[0].cpu().numpy().astype(np.float64) * mi['U']
    pr2 = torch.stack([q[..., 0] for q in o2], 1)[0].cpu().numpy().astype(np.float64) * mi['U']
    rl1 = sum(np.abs(pr1[c] - bf['u'][c]).sum() / max(np.abs(bf['u'][c]).sum(), 1e-30) for c in range(3))
    rl2 = sum(np.abs(pr2[c] - bf['u'][c]).sum() / max(np.abs(bf['u'][c]).sum(), 1e-30) for c in range(3))
    print(f'Force event ({bf_name}): Stage 1 rel_L1={rl1:.3f}, Stage 1+2 rel_L1={rl2:.3f}', flush=True)

    # Pick 4 chronological snapshot times showing expanding surface-wave rings across the 9.6 km domain
    fZ = bf['u'][2]
    f_times = [0.8, 1.8, 3.2, 5.2]
    f_idx = [min(N_OUT - 1, int(round(ts / DT))) for ts in f_times]
    fvlims = [max(float(np.percentile(np.abs(fZ[:, :, idx]), 99.0)), 1e-30) for idx in f_idx]

    fig = plt.figure(figsize=(14.5, 8.6), dpi=200)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.35, 1.0], hspace=0.30)
    gs_top = gridspec.GridSpecFromSubplotSpec(3, 5, subplot_spec=gs[0], hspace=0.14, wspace=0.08)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], wspace=0.18)

    fsx, fsy = bf['s'][0] / 1000.0, bf['s'][1] / 1000.0
    f_rows = [
        ('SEM3D\n(force truth)', fZ),
        (f'Stage 1\n(v3-nd ep50)\nL1 {rl1:.2f}', pr1[2]),
        (f'Stage 1 + 2\n(s4f current)\nL1 {rl2:.2f}', pr2[2]),
    ]
    for r_i, (rlab, fld) in enumerate(f_rows):
        for c_j in range(4):
            ax = fig.add_subplot(gs_top[r_i, c_j])
            idx = f_idx[c_j]
            ax.imshow(fld[:, :, idx], origin='lower', extent=[0, L/1000, 0, L/1000],
                      cmap='RdBu_r', vmin=-fvlims[c_j], vmax=fvlims[c_j], interpolation='bilinear')
            ax.plot(fsx, fsy, marker='*', color='#ffd700', markeredgecolor='black', markersize=6, mew=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color('#444444'); sp.set_linewidth(0.8)
            if r_i == 0:
                ax.set_title(f'$u_Z$ at $t = {f_times[c_j]:.1f}$ s', fontsize=9, fontweight='bold')
            if c_j == 0:
                ax.set_ylabel(rlab, fontsize=8.2, fontweight='bold', rotation=0, ha='right', va='center', labelpad=8)
        ax = fig.add_subplot(gs_top[r_i, 4])
        if r_i == 0:
            diff_s2 = np.abs(pr2[2, :, :, f_idx[1]] - pr1[2, :, :, f_idx[1]])
            ax.imshow(diff_s2, origin='lower', extent=[0, L/1000, 0, L/1000], cmap='viridis', interpolation='bilinear')
            ax.set_title(f'Row 0: |G2 correction|\nRows 1–2: |Err| @ {f_times[1]:.1f} s', fontsize=8, fontweight='bold')
        else:
            err = np.abs(fld[:, :, f_idx[1]] - fZ[:, :, f_idx[1]])
            ax.imshow(err, origin='lower', extent=[0, L/1000, 0, L/1000], cmap='magma_r',
                      vmin=0, vmax=fvlims[1] * 0.65, interpolation='bilinear')
            er = err.sum() / max(np.abs(fZ[:, :, f_idx[1]]).sum(), 1e-30)
            ax.text(0.95, 0.06, f'{er:.2f}', transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=7.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.82))
        ax.plot(fsx, fsy, marker='*', color='#00d4ff', markeredgecolor='black', markersize=5.5, mew=0.5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color('#444444'); sp.set_linewidth(0.8)

    # Bottom row: nearest, median, farthest receiver Z time histories comparing SEM3D vs Stage 1 vs Stage 1+2
    fdist = np.sqrt((xx - bf['s'][0]) ** 2 + (yy - bf['s'][1]) ** 2 + bf['s'][2] ** 2)
    fflat = np.argsort(fdist.ravel())
    fpicks = [('nearest', fflat[0]), ('median', fflat[len(fflat) // 2]), ('farthest', fflat[-1])]
    fpicks = [(nm, int(k // 32), int(k % 32)) for nm, k in fpicks]
    for j, (nm_, iy_, ix_) in enumerate(fpicks):
        ax = fig.add_subplot(gs_bot[0, j])
        tr = bf['u'][2, iy_, ix_]
        p1 = pr1[2, iy_, ix_]
        p2 = pr2[2, iy_, ix_]
        sc = max(np.abs(tr).max(), 1e-30)
        ax.plot(tt, tr / sc, color=INK, lw=1.2, label='SEM3D' if j == 0 else None, zorder=3)
        ax.plot(tt, p1 / sc, color='#1f77b4', lw=1.3, alpha=0.85, ls='--', label='Stage 1 (v3-nd)' if j == 0 else None, zorder=4)
        ax.plot(tt, p2 / sc, color='#d62728', lw=1.4, alpha=0.92, label='Stage 1 + 2 (s4f)' if j == 0 else None, zorder=5)
        e1 = np.abs(p1 - tr).sum() / max(np.abs(tr).sum(), 1e-30)
        e2 = np.abs(p2 - tr).sum() / max(np.abs(tr).sum(), 1e-30)
        ax.text(0.98, 0.06, f'S1 {e1:.2f} → S1+S2 {e2:.2f}', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=7.8, fontweight='bold', color='#a50f15',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#cccccc', alpha=0.9))
        ax.set_title(f'Surface-Force $u_Z$ — {nm_} ({fdist[iy_, ix_]/1000:.1f} km)', fontsize=9, fontweight='bold')
        ax.set_xlabel('Time (s)')
        if j == 0:
            ax.set_ylabel('Normalized Velocity')
            ax.legend(loc='upper right', fontsize=8)
        ax.set_ylim(-1.6, 1.6)
        ax.grid(True)

    fig.suptitle(f'Surface-Force Wavefield Snapshots & Time Histories — SEM3D vs Stage 1 vs Stage 1+2 ({bf_name})',
                 fontsize=12, fontweight='bold', y=0.985)
    out8 = f'{args.out_dir}/fig8_force_stage2_wavefields.png'
    fig.savefig(out8, dpi=180, bbox_inches='tight', facecolor=SURF)
    plt.close(fig)
    print('Wrote', out8, flush=True)
else:
    print('Skipping fig8 (stage2 checkpoint missing):', s1_ck, s2_ck)
