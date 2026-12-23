"""Generate publication-grade Figure 2: True 32x32 -> 63x63 (150 m) Elastodynamic Polyphase Super-Resolution.

Reads:
  - /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/superres64_results.json
  - /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/superres64_showcase.npz
Writes:
  - /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/figures/fig_polyphase_2_superres64_snapshots_psd.png
  - /linkhome/rech/genuqo01/upz57sx/.gemini/antigravity-cli/brain/1881f584-bb27-42dd-a18f-bb53a772de2f/figures/fig_polyphase_2_superres64_snapshots_psd.png
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT_ROOT = '/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs'
FIG_DIR = f'{OUT_ROOT}/figures'
BRAIN_FIGS = '/linkhome/rech/genuqo01/upz57sx/.gemini/antigravity-cli/brain/1881f584-bb27-42dd-a18f-bb53a772de2f/figures'
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(BRAIN_FIGS, exist_ok=True)

plt.rcParams.update({
    'font.size': 9.2,
    'axes.titlesize': 10.0,
    'axes.labelsize': 9.2,
    'xtick.labelsize': 8.3,
    'ytick.labelsize': 8.3,
    'legend.fontsize': 7.8,
    'figure.dpi': 180,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

res = json.load(open(f'{OUT_ROOT}/superres64_results.json'))
sh = np.load(f'{OUT_ROOT}/superres64_showcase.npz')

ev_idx = 0
ev_name = str(sh['sample_names'][ev_idx])
s_xyz = sh['s_xyz'][ev_idx] / 1000.0
u_true = sh['u63_true'][ev_idx]
p_lp = sh['pred_Low+Pad'][ev_idx]
p_bc = sh['pred_Stride+Bicubic'][ev_idx]
p_k0 = sh['pred_PPI_SR_k0z'][ev_idx]

DT = 0.02
t_vec = np.arange(500) * DT
coords_km = (150.0 + 150.0 * np.arange(63)) / 1000.0
extent = [coords_km[0], coords_km[-1], coords_km[0], coords_km[-1]]

e_t = np.sum(u_true ** 2, axis=(0, 1, 2))
t_idx = int(np.argmax(e_t))
t_snap = t_idx * DT
comp_idx = int(np.argmax([np.linalg.norm(u_true[c, :, :, t_idx]) for c in range(3)]))
comp_lbl = ['v_E', 'v_N', 'v_Z'][comp_idx]

YY_km, XX_km = np.meshgrid(coords_km, coords_km, indexing='ij')
dist_km = np.sqrt((XX_km - s_xyz[0]) ** 2 + (YY_km - s_xyz[1]) ** 2)
odd_mask = np.zeros((63, 63), dtype=bool)
odd_mask[1::2, 1::2] = True
iy1, ix1 = np.unravel_index(np.argmin(np.where(odd_mask, np.abs(dist_km - 1.8), 1e9)), dist_km.shape)
iy2, ix2 = np.unravel_index(np.argmin(np.where(odd_mask, np.abs(dist_km - 3.8), 1e9)), dist_km.shape)

vmax = float(np.percentile(np.abs(u_true[comp_idx, :, :, t_idx]), 99.3))

fig = plt.figure(figsize=(17.2, 11.6))
gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[1.12, 1.05, 0.98], hspace=0.38)

# =============================================================================
# ROW 1: 4 Equal-Sized Snapshot Panels + Dedicated Colorbar Axis
# =============================================================================
gs1 = gs_outer[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.055], wspace=0.16)
snap_items = [
    (f'SEM3D Truth (63x63, 150 m)\n{ev_name}, {comp_lbl} @ t={t_snap:.2f} s', u_true[comp_idx, :, :, t_idx], None),
    ('Low+Pad (FFT Zero-Pad)', p_lp[comp_idx, :, :, t_idx], res['models']['nd48_arm12_unified_p2']['Low+Pad']),
    ('Stride + Bicubic', p_bc[comp_idx, :, :, t_idx], res['models']['nd48_arm12_unified_p2']['Stride+Bicubic']),
    ('PPI-SR (k_z=0, 4 Phases, Raw)', p_k0[comp_idx, :, :, t_idx], res['models']['nd48_arm12_unified_p2']['PPI_SR_k0z']),
]
im_last = None
for j, (title, field, mdict) in enumerate(snap_items):
    ax = fig.add_subplot(gs1[0, j])
    im_last = ax.imshow(field, origin='lower', extent=extent, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
    ax.plot(s_xyz[0], s_xyz[1], marker='*', color='gold', markeredgecolor='black', markersize=10, zorder=5)
    ax.plot(coords_km[ix1], coords_km[iy1], marker='^', color='#00cc66', markeredgecolor='black', markersize=7.5, zorder=5)
    ax.plot(coords_km[ix2], coords_km[iy2], marker='s', color='#ff9900', markeredgecolor='black', markersize=6.5, zorder=5)
    if j == 0:
        ax.text(coords_km[ix1] + 0.28, coords_km[iy1] + 0.15, 'S1', color='black', fontweight='bold', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.16', fc='#d8f8e6', ec='black', lw=0.6))
        ax.text(coords_km[ix2] + 0.28, coords_km[iy2] + 0.15, 'S2', color='black', fontweight='bold', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.16', fc='#fff0d4', ec='black', lw=0.6))
        ax.set_ylabel('North y (km)')
    else:
        ax.set_yticklabels([])
    if mdict is not None:
        title += f"\nodd L1={mdict['rel_L1_odd_unseen']:.3f} | 3-5Hz={mdict['odd_band 3-5 Hz']:.3f} | r={mdict['corr_odd_unseen']:.3f}"
    ax.set_title(title, fontsize=9.2, fontweight=('bold' if j in (0, 3) else 'normal'))
    ax.set_xlabel('East x (km)')
cax = fig.add_subplot(gs1[0, 4])
cb = fig.colorbar(im_last, cax=cax)
cb.set_label(f'{comp_lbl} (m/s)', fontsize=8.8)

# =============================================================================
# ROW 2: 3 Cleanly Spaced Quantitative Panels (A, B, C)
# =============================================================================
gs2 = gs_outer[1].subgridspec(1, 3, width_ratios=[1.55, 0.95, 1.20], wspace=0.28)

# Panel A
ax2a = fig.add_subplot(gs2[0, 0])
model_order = ['p32', 'v3final-vanilla', 'v3final-nd48', 'nd48_arm12_unified_p2']
model_labels = ['p32\n(32³ uncapped)', 'v3-vanilla\n(32³ dim.)', 'v3-nd48\n(32³ dv=48)', 'nd48_uni_p2\n(Strict G1 + PPI)']
methods_plot = [
    ('Low+Pad', 'Low+Pad (FFT)', '#94a3b8'),
    ('Stride+Bilinear', 'Stride+Bilinear', '#f59e0b'),
    ('Stride+Bicubic', 'Stride+Bicubic', '#3b82f6'),
    ('PPI_SR_raw', 'PPI-SR (8-ph z-avg)', '#a855f7'),
    ('PPI_SR_k0z', 'PPI-SR (k_z=0, 4-ph)', '#10b981'),
    ('PPI_SR_Sm3', 'PPI-SR + 3x3 Sm.', '#ef4444'),
]
x_m = np.arange(len(model_order))
w_bar = 0.13
for k_i, (mkey, mlbl, col) in enumerate(methods_plot):
    vals = [res['models'][m][mkey]['rel_L1_odd_unseen'] for m in model_order]
    offset = (k_i - (len(methods_plot) - 1) / 2.0) * w_bar
    ax2a.bar(x_m + offset, vals, width=w_bar * 0.90, label=mlbl, color=col,
             edgecolor=('black' if mkey == 'PPI_SR_k0z' else 'none'), linewidth=(1.0 if mkey == 'PPI_SR_k0z' else 0))
    if mkey == 'PPI_SR_k0z':
        for bx, v in zip(x_m + offset, vals):
            ax2a.text(bx, v + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#047857')
ev_vals = [res['models'][m]['PPI_SR_k0z']['rel_L1_even32'] for m in model_order]
ax2a.scatter(x_m + (4 - 2.5) * w_bar, ev_vals, marker='_', s=110, color='black', linewidths=2.2, zorder=6, label='Native 32x32 even L1')
ax2a.set_xticks(x_m)
ax2a.set_xticklabels(model_labels, fontsize=8.3)
ax2a.set_ylim(2.05, 2.86)
ax2a.set_ylabel('Unseen 150 m Station rel L1')
ax2a.set_title('A. Unseen 150 m rel L1 Across 4 Models (n=8 SEM3D)', fontweight='bold')
ax2a.grid(axis='y', alpha=0.25)
ax2a.legend(ncol=2, loc='upper right', frameon=True, fontsize=7.2)

# Panel B
ax2b = fig.add_subplot(gs2[0, 1])
bands = ['0-1 Hz', '1-2 Hz', '2-3 Hz', '3-5 Hz']
xb = np.arange(len(bands))
m_champ = res['models']['nd48_arm12_unified_p2']
for mkey, mlbl, col, mk in [
    ('Low+Pad', 'Low+Pad', '#64748b', 's'),
    ('Stride+Bilinear', 'Stride+Bilinear', '#f59e0b', '^'),
    ('Stride+Bicubic', 'Stride+Bicubic', '#3b82f6', 'D'),
    ('PPI_SR_Sm3', 'PPI-SR + 3x3 Sm.', '#ef4444', 'v'),
    ('PPI_SR_k0z', 'PPI-SR (k_z=0)', '#10b981', 'o'),
]:
    yv = [m_champ[mkey][f'odd_band {b}'] for b in bands]
    ax2b.plot(xb, yv, marker=mk, linewidth=(2.4 if mkey == 'PPI_SR_k0z' else 1.5),
              markersize=(6.5 if mkey == 'PPI_SR_k0z' else 5), color=col, label=mlbl)
ax2b.set_xticks(xb)
ax2b.set_xticklabels(bands)
ax2b.set_ylabel('Unseen Odd Band rel L1')
ax2b.set_title('B. Band Scaling (nd48_uni_p2)', fontweight='bold')
ax2b.grid(alpha=0.25)
ax2b.legend(loc='upper left', fontsize=7.5)

# Panel C
ax2c = fig.add_subplot(gs2[0, 2])
ks = np.arange(1, 31)
psd_true = np.array(m_champ['PPI_SR_k0z']['radial_psd_true'])[1:31]
ax2c.semilogy(ks, psd_true, 'k-', lw=2.3, label='SEM3D 63x63 Truth')
for mkey, mlbl, col, ls in [
    ('PPI_SR_k0z', 'PPI-SR k_z=0 (k>16: 0.47x)', '#10b981', '-'),
    ('Stride+Bicubic', 'Stride+Bicubic (0.34x)', '#3b82f6', '--'),
    ('Low+Pad', 'Low+Pad FFT (0.26x)', '#64748b', '-.'),
    ('PPI_SR_Sm3', 'PPI-SR+Sm3 (0.11x)', '#ef4444', ':'),
]:
    pp = np.array(m_champ[mkey]['radial_psd_pred'])[1:31]
    ax2c.semilogy(ks, np.maximum(pp, 1e-12), color=col, linestyle=ls, lw=(2.2 if mkey == 'PPI_SR_k0z' else 1.6), label=mlbl)
ax2c.axvline(16, color='#dc2626', linestyle='--', lw=1.2, alpha=0.8)
ax2c.axvspan(16, 30.5, color='#fee2e2', alpha=0.30)
ax2c.text(16.8, psd_true[0] * 0.22, 'Sub-300 m\n(k > 16,\nbeyond 32x32\nNyquist!)', color='#991b1b', fontsize=7.7, fontweight='bold')
ax2c.set_xlabel('Radial Lateral Wavenumber k (cycles / 9.6 km)')
ax2c.set_ylabel('Mean 2D Surface Velocity PSD')
ax2c.set_title('C. 2D Wavenumber PSD (Sub-300 m Energy)', fontweight='bold')
ax2c.grid(True, which='both', alpha=0.22)
ax2c.legend(loc='lower left', fontsize=7.3)

# =============================================================================
# ROW 3: Cleanly Spaced Unseen Odd-Station Waveforms + Spectra (S1 & S2)
# =============================================================================
gs3 = gs_outer[2].subgridspec(1, 4, width_ratios=[1.85, 0.95, 1.85, 0.95], wspace=0.28)
stations = [
    ('S1 Near-Field', iy1, ix1, dist_km[iy1, ix1]),
    ('S2 Mid-Field', iy2, ix2, dist_km[iy2, ix2]),
]
for s_i, (slbl, sy, sx, dkm) in enumerate(stations):
    ax_t = fig.add_subplot(gs3[0, 2 * s_i])
    ax_f = fig.add_subplot(gs3[0, 2 * s_i + 1])

    tr_gt = u_true[comp_idx, sy, sx, :]
    tr_lp = p_lp[comp_idx, sy, sx, :]
    tr_bc = p_bc[comp_idx, sy, sx, :]
    tr_k0 = p_k0[comp_idx, sy, sx, :]

    ax_t.plot(t_vec, tr_gt, 'k-', lw=1.6, label='SEM3D Truth', zorder=4)
    ax_t.plot(t_vec, tr_lp, color='#94a3b8', lw=1.1, ls='--', label='Low+Pad', alpha=0.9)
    ax_t.plot(t_vec, tr_bc, color='#3b82f6', lw=1.1, ls='-.', label='Stride+Bicubic', alpha=0.85)
    ax_t.plot(t_vec, tr_k0, color='#10b981', lw=1.55, label='PPI-SR (k_z=0)', zorder=5)
    ax_t.set_xlim(0.0, 9.0)
    ax_t.set_xlabel('Time (s)')
    ax_t.set_ylabel(f'{comp_lbl} (m/s)')
    c_k0 = float(np.corrcoef(tr_gt, tr_k0)[0, 1])
    c_lp = float(np.corrcoef(tr_gt, tr_lp)[0, 1])
    ax_t.set_title(f'D{s_i + 1}. {slbl} Odd Node (r={dkm:.2f} km) | r={c_k0:.3f} vs {c_lp:.3f}', fontsize=9.3, fontweight='bold')
    ax_t.grid(alpha=0.22)
    if s_i == 0:
        ax_t.legend(loc='upper right', ncol=2, fontsize=7.4)

    freqs = np.fft.rfftfreq(500, DT)
    fmask = freqs <= 5.2
    ax_f.plot(freqs[fmask], np.abs(np.fft.rfft(tr_gt))[fmask], 'k-', lw=1.5)
    ax_f.plot(freqs[fmask], np.abs(np.fft.rfft(tr_lp))[fmask], color='#94a3b8', lw=1.1, ls='--')
    ax_f.plot(freqs[fmask], np.abs(np.fft.rfft(tr_bc))[fmask], color='#3b82f6', lw=1.1, ls='-.')
    ax_f.plot(freqs[fmask], np.abs(np.fft.rfft(tr_k0))[fmask], color='#10b981', lw=1.55)
    ax_f.set_xlim(0.0, 5.2)
    ax_f.set_xlabel('Freq. (Hz)')
    ax_f.set_ylabel('|FFT|')
    ax_f.set_title(f'E{s_i + 1}. {slbl[:2]} Spectrum', fontsize=9.3, fontweight='bold')
    ax_f.grid(alpha=0.22)

fig.suptitle('Elastodynamic Polyphase Super-Resolution (32x32 -> 63x63 at 150 m Spacing, Zero Retraining)\n'
             'Translation-Equivariant Horizontal Polyphase (k_z=0, m^2=4) Verified Against Exact ngll=7 SEM3D Truth',
             fontsize=12.5, fontweight='bold', y=0.985)

out_p = f'{FIG_DIR}/fig_polyphase_2_superres64_snapshots_psd.png'
fig.savefig(out_p, dpi=180, bbox_inches='tight', facecolor='white')
shutil.copy2(out_p, f'{BRAIN_FIGS}/fig_polyphase_2_superres64_snapshots_psd.png')
print('Saved', out_p)
