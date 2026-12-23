"""Generate publication-grade Figure 1: Zero-Shot PPI (64^3 & 128^3), Systems Pareto, & Few-Shot PPFT.

Merges all per-model zero-shot JSONs and PPFT JSONs into a unified summary JSON
(`/lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/polyphase_all_merged.json`),
and generates:
  - /lustre/fsn1/projects/rech/yuw/upz57sx/polyphase_outputs/figures/fig_polyphase_1_zeroshot_ppft_pareto.png
  - /linkhome/rech/genuqo01/upz57sx/.gemini/antigravity-cli/brain/1881f584-bb27-42dd-a18f-bb53a772de2f/figures/fig_polyphase_1_zeroshot_ppft_pareto.png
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
    'axes.titlesize': 10.3,
    'axes.labelsize': 9.3,
    'xtick.labelsize': 8.3,
    'ytick.labelsize': 8.3,
    'legend.fontsize': 7.7,
    'figure.dpi': 180,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def load_merged():
    merged = {'benchmarks': {}, 'bootstrap_ci': {}, 'profile': {}, 'symmetry_gates': {}, 'ppft': {}}
    sources = [
        f'{OUT_ROOT}/zero_shot_partA.json',
        f'{OUT_ROOT}/zero_shot_B14.json',
        f'{OUT_ROOT}/zero_shot_v3final-nd.json',
        f'{OUT_ROOT}/zero_shot_v3final-vanilla.json',
        f'{OUT_ROOT}/zero_shot_v3final-nd48.json',
        f'{OUT_ROOT}/zero_shot_arm12_resinv_ampfilm.json',
        f'{OUT_ROOT}/zero_shot_nd48_arm12_unified_p2.json',
    ]
    for path in sources:
        if not os.path.exists(path):
            print(f'[WARN] Missing {path}')
            continue
        d = json.load(open(path))
        for k in ('benchmarks', 'bootstrap_ci', 'profile', 'symmetry_gates'):
            merged[k].update(d.get(k, {}))
    for pp_path in (f'{OUT_ROOT}/ppft/ppft_p32.json', f'{OUT_ROOT}/ppft/ppft_nd48.json'):
        if os.path.exists(pp_path):
            d = json.load(open(pp_path))
            merged['ppft'].update(d.get('runs', {}))
    with open(f'{OUT_ROOT}/polyphase_all_merged.json', 'w') as f:
        json.dump(merged, f, indent=1)
    print(f'Merged {len(merged["benchmarks"])} zero-shot models and {len(merged["ppft"])} PPFT runs.')
    return merged


def main():
    M = load_merged()
    bm = M['benchmarks']
    pp = M['ppft']
    prof = M['profile']

    model_order = [
        'B14', 'v3final-nd', 'v3final-vanilla', 'v3final-nd48', 'p32',
        'arm12_resinv_ampfilm', 'nd48_arm12_unified_p2',
    ]
    model_order = [m for m in model_order if m in bm]
    short_lbl = {
        'B14': 'B14\n(32³)',
        'v3final-nd': 'v3-nd\n(32³)',
        'v3final-vanilla': 'v3-van\n(32³)',
        'v3final-nd48': 'v3-nd48\n(32³)',
        'p32': 'p32\n(32³)',
        'arm12_resinv_ampfilm': 'arm12\n(Strict G1)',
        'nd48_arm12_unified_p2': 'nd48_uni_p2\n(Strict G1)',
    }

    fig = plt.figure(figsize=(17.0, 11.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.24)

    # =========================================================================
    # PANEL A: Zero-Shot 32^3 -> 64^3 (n=400) Across All 7 Models + PPFT Stars
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    xm = np.arange(len(model_order))
    if len(model_order) >= 6:
        axA.axvspan(4.5, len(model_order) - 0.45, color='#f1f5f9', alpha=0.75, zorder=0)
        axA.axvline(4.5, color='#64748b', ls='--', lw=1.1, alpha=0.8, zorder=1)
    bars_cfg = [
        ('Direct', 'Direct Zero-Shot', '#ef4444'),
        ('Low+Pad', 'Low+Pad (FFT)', '#94a3b8'),
        ('PPI_Geo', 'PPI-Geo (1 trunk pass)', '#2563eb'),
        ('PPI_3D_Mean', 'PPI-3D-Mean (q=8)', '#10b981'),
        ('PPI_Z', 'PPI-Z (m=2)', '#f59e0b'),
    ]
    w = 0.155
    for idx_b, (k, lbl, col) in enumerate(bars_cfg):
        vals = [bm[m]['lvl_64'][k]['rel_L1'] for m in model_order]
        off = (idx_b - 2.0) * w
        axA.bar(xm + off, vals, width=w * 0.90, label=lbl, color=col, zorder=3,
                edgecolor=('black' if k in ('PPI_Geo', 'PPI_3D_Mean') else 'none'), linewidth=0.65)
    nat_vals = [bm[m]['native_32']['rel_L1'] for m in model_order]
    axA.scatter(xm, nat_vals, marker='_', s=290, color='black', linewidths=2.2, zorder=6, label='Native 32³ ref.')

    ppft_pts = []
    if 'nd48_geo_10pct_dw' in pp and 'v3final-nd48' in model_order:
        ppft_pts.append((model_order.index('v3final-nd48'), pp['nd48_geo_10pct_dw']['test_64']['rel_L1'], '2.425'))
    if 'p32_geo_10pct_dw' in pp and 'p32' in model_order:
        ppft_pts.append((model_order.index('p32'), pp['p32_geo_10pct_dw']['test_64']['rel_L1'], '2.450'))
    if ppft_pts:
        axA.scatter([p[0] for p in ppft_pts], [p[1] for p in ppft_pts], marker='*', s=210,
                    color='#facc15', edgecolor='black', linewidth=0.9, zorder=8, label='PPFT-Geo 10% (161p)')
        for px, py, txt in ppft_pts:
            axA.annotate(f'PPFT {txt}', (px, py), xytext=(0, -18), textcoords='offset points',
                         ha='center', va='top', fontsize=7.4, fontweight='bold', color='#854d0e',
                         bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#ca8a04', lw=0.7, alpha=0.95), zorder=9)

    axA.text(2.0, 2.935, 'Uncapped 32³-Only Pretrained', ha='center', fontsize=8.4, fontweight='bold', color='#1e293b')
    if len(model_order) >= 6:
        axA.text(4.5 + (len(model_order) - 5) * 0.5, 2.935, 'Strict G1\n(Multi-Level)', ha='center', va='center',
                 fontsize=8.1, fontweight='bold', color='#334155')
    axA.set_xticks(xm)
    axA.set_xticklabels([short_lbl[m] for m in model_order], fontsize=7.9)
    axA.set_ylim(2.31, 3.16)
    axA.set_ylabel('Held-Out Test rel L1 at 64³ (n=400, lower is better)')
    axA.set_title('A. Zero-Shot 32³ -> 64³ Adaptation & 161-Param PPFT Across All 7 Models', fontweight='bold')
    axA.grid(axis='y', alpha=0.25)
    axA.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 0.995), fontsize=7.1, frameon=True)

    # =========================================================================
    # PANEL B: Resolution-Scaling Trajectories 32^3 -> 64^3 -> 128^3
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    xs = [0, 1, 2]
    x_lbls = ['32³ (Native)\n300 m', '64³ (m=2, q=8)\n150 m', '128³ (m=4, q=64)\n75 m']
    showcase_models = [
        ('B14', '#dc2626', 'o'),
        ('v3final-nd48', '#2563eb', 's'),
        ('v3final-vanilla', '#7c3aed', '^'),
        ('p32', '#059669', 'D'),
    ]
    for m, col, mk in showcase_models:
        if m not in bm or 'lvl_128' not in bm[m]:
            continue
        y_dir = [bm[m]['native_32']['rel_L1'], bm[m]['lvl_64']['Direct']['rel_L1'], bm[m]['lvl_128']['Direct']['rel_L1']]
        y_geo = [bm[m]['native_32']['rel_L1'], bm[m]['lvl_64']['PPI_Geo']['rel_L1'], bm[m]['lvl_128']['PPI_Geo']['rel_L1']]
        axB.plot(xs, y_dir, color=col, marker=mk, ls='--', lw=1.45, alpha=0.65, label=f'{m} Direct')
        axB.plot(xs, y_geo, color=col, marker=mk, ls='-', lw=2.3, label=f'{m} PPI-Geo')
    if 'nd48_arm12_unified_p2' in bm and 'lvl_128' in bm['nd48_arm12_unified_p2']:
        m = 'nd48_arm12_unified_p2'
        y_dir = [bm[m]['native_32']['rel_L1'], bm[m]['lvl_64']['Direct']['rel_L1'], bm[m]['lvl_128']['Direct']['rel_L1']]
        axB.plot(xs, y_dir, color='black', marker='P', markersize=7.5, ls='-', lw=2.1, label='nd48_uni_p2 (Strict G1 Direct)')
    if 'nd48_geo_10pct_dw' in pp:
        y_pf = [bm['v3final-nd48']['native_32']['rel_L1'], pp['nd48_geo_10pct_dw']['test_64']['rel_L1'],
                pp['nd48_geo_10pct_dw']['test_128']['rel_L1']]
        axB.plot(xs, y_pf, color='#f59e0b', marker='*', markersize=11, ls='-', lw=2.5,
                 markeredgecolor='black', label='v3-nd48 + PPFT-Geo 10% (161p)')
    axB.set_xticks(xs)
    axB.set_xticklabels(x_lbls)
    axB.set_ylim(2.36, 3.08)
    axB.set_ylabel('Held-Out Test rel L1 (n=400)')
    axB.set_title('B. Resolution Scaling 32³ -> 64³ -> 128³: Direct Blow-Up vs PPI-Geo & PPFT', fontweight='bold')
    axB.grid(alpha=0.25)
    axB.legend(ncol=2, loc='upper left', fontsize=7.25, frameon=True)

    # =========================================================================
    # PANEL C: Systems Pareto — Latency (ms) vs Peak GPU Memory (GiB) on A100
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    prof_src = prof.get('p32') or next(iter(prof.values()))
    # Explicit non-overlapping leader-line label anchors (x_txt, y_txt, ha)
    pts_cfg = [
        ('64',  'Low+Pad',     'Low+Pad 64³',     '#94a3b8', 's', 65,  (125,  1.40, 'left')),
        ('64',  'Direct',      'Direct 64³',      '#ef4444', 'o', 75,  (118,  4.10, 'left')),
        ('64',  'PPI-Geo-Par', 'PPI-Geo-Par 64³', '#2563eb', '*', 190, (240,  1.40, 'left')),
        ('128', 'Direct',      'Direct 128³',     '#b91c1c', 'o', 90,  (210,  6.20, 'left')),
        ('128', 'PPI-Geo-Par', 'PPI-Geo-Par 128³','#1d4ed8', '*', 230, (365,  4.30, 'left')),
        ('128', 'PPI-Geo-Seq', 'PPI-Geo-Seq 128³','#60a5fa', 'P', 90,  (550,  1.42, 'left')),
        ('128', 'PPI-Z-Par',   'PPI-Z-Par 128³',  '#f59e0b', 'D', 85,  (230, 11.20, 'left')),
        ('64',  'PPI-3D-Par',  'PPI-3D-Par 64³',  '#10b981', '^', 95,  (1120, 21.5, 'left')),
        ('64',  'PPI-3D-Seq',  'PPI-3D-Seq 64³',  '#059669', 'v', 90,  (1450, 1.42, 'left')),
        ('128', 'PPI-3D-Par',  'PPI-3D-Par 128³', '#047857', '^', 120, (7000, 41.0, 'right')),
        ('128', 'PPI-3D-Seq',  'PPI-3D-Seq 128³', '#065f46', 'v', 115, (6800, 1.42, 'center')),
    ]
    for lvl_s, k, lbl, col, mk, sz, (tx, ty, ha) in pts_cfg:
        if lvl_s in prof_src and k in prof_src[lvl_s] and 'ms_per_sample' in prof_src[lvl_s][k]:
            d = prof_src[lvl_s][k]
            px, py = d['ms_per_sample'], d['peak_mib'] / 1024.0
            axC.scatter(px, py, color=col, marker=mk, s=sz, edgecolor='black', linewidth=0.7, zorder=6)
            axC.annotate(f'{lbl}\n({px:.0f}ms, {py:.1f}GB)',
                         xy=(px, py), xytext=(tx, ty), textcoords='data', ha=ha, va='center',
                         fontsize=7.0, fontweight=('bold' if 'PPI-Geo-Par' in lbl else 'normal'),
                         color=('#1e3a8a' if 'PPI-Geo-Par' in lbl else '#1e293b'),
                         arrowprops=dict(arrowstyle='-', color='#64748b', lw=0.75, shrinkA=2, shrinkB=4),
                         zorder=7)
    if '128' in prof_src and 'PPI-3D-Par' in prof_src['128'] and 'PPI-Geo-Par' in prof_src['128']:
        p_par = prof_src['128']['PPI-3D-Par']
        p_geo = prof_src['128']['PPI-Geo-Par']
        p_seq = prof_src['128']['PPI-3D-Seq']
        axC.annotate('', xy=(p_geo['ms_per_sample'], p_geo['peak_mib'] / 1024.0),
                     xytext=(p_par['ms_per_sample'], p_par['peak_mib'] / 1024.0),
                     arrowprops=dict(arrowstyle='->', color='#1d4ed8', lw=1.7, ls='--'), zorder=4)
        axC.text(1450, 10.5, '25.4x faster\n13.5x less VRAM\n(PPI-Geo vs PPI-3D)', color='#1d4ed8',
                 fontsize=7.7, fontweight='bold', bbox=dict(fc='white', ec='#bfdbfe', pad=2.0, alpha=0.9))
        axC.annotate('', xy=(p_seq['ms_per_sample'], p_seq['peak_mib'] / 1024.0),
                     xytext=(p_par['ms_per_sample'], p_par['peak_mib'] / 1024.0),
                     arrowprops=dict(arrowstyle='->', color='#065f46', lw=1.5, ls=':'), zorder=4)
        axC.text(4400, 6.2, '15.1x less VRAM\n(Seq vs Par)', color='#065f46',
                 fontsize=7.6, fontweight='bold', bbox=dict(fc='white', ec='#bbf7d0', pad=2.0, alpha=0.9))
    axC.set_xscale('log')
    axC.set_yscale('log')
    axC.set_xlim(105, 19500)
    axC.set_ylim(1.12, 58)
    axC.set_xlabel('A100 Wall-Clock Latency (ms / sample, log scale)')
    axC.set_ylabel('Peak GPU Memory (GiB, log scale)')
    axC.set_title('C. A100 Systems Pareto (p32, dv=32): Parallel vs Sequential vs PPI-Geo', fontweight='bold')
    axC.grid(True, which='both', alpha=0.22)

    # =========================================================================
    # PANEL D: Few-Shot PPFT Scaling (0% -> 1% -> 10%) + Bottom-Left Phase Inset
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    stages = ['Direct\n(0%)', 'PPI-Geo\n(0% ZS)', 'PPFT-Geo\n1% (98)', 'PPFT-Geo\n10% (978)', 'PPFT-Res\n10% (1.2k p)']
    xd = np.arange(len(stages))

    if 'v3final-nd48' in bm and 'nd48_geo_1pct_dw' in pp and 'nd48_geo_10pct_dw' in pp:
        y64_nd = [
            bm['v3final-nd48']['lvl_64']['Direct']['rel_L1'],
            bm['v3final-nd48']['lvl_64']['PPI_Geo']['rel_L1'],
            pp['nd48_geo_1pct_dw']['test_64']['rel_L1'],
            pp['nd48_geo_10pct_dw']['test_64']['rel_L1'],
            pp['nd48_geo_10pct_res']['test_64']['rel_L1'] if 'nd48_geo_10pct_res' in pp else np.nan,
        ]
        axD.plot(xd, y64_nd, 'o-', color='#2563eb', lw=2.4, markersize=7, label='v3final-nd48 @ 64³ (frozen 33.3M + 161p)')
        axD.axhline(bm['v3final-nd48']['native_32']['rel_L1'], color='#2563eb', ls=':', lw=1.2, alpha=0.75, label='v3final-nd48 Native 32³ (2.507)')
        if 'lvl_128' in bm['v3final-nd48']:
            y128_nd = [
                bm['v3final-nd48']['lvl_128']['Direct']['rel_L1'],
                bm['v3final-nd48']['lvl_128']['PPI_Geo']['rel_L1'],
                pp['nd48_geo_1pct_dw']['test_128']['rel_L1'],
                pp['nd48_geo_10pct_dw']['test_128']['rel_L1'],
                pp['nd48_geo_10pct_res']['test_128']['rel_L1'] if 'nd48_geo_10pct_res' in pp else np.nan,
            ]
            axD.plot(xd, y128_nd, 's--', color='#60a5fa', lw=1.7, markersize=6, label='v3final-nd48 @ 128³ (unseen 2x transfer)')
        for xi, yi in zip(xd, y64_nd):
            if np.isfinite(yi):
                dy = -14 if xi in (2, 3, 4) else 8
                va = 'top' if dy < 0 else 'bottom'
                axD.annotate(f'{yi:.3f}', (xi, yi), xytext=(0, dy), textcoords='offset points',
                             ha='center', va=va, fontsize=7.6, fontweight='bold', color='#1d4ed8')

    if 'p32' in bm and 'p32_geo_1pct_dw' in pp and 'p32_geo_10pct_dw' in pp:
        y64_p = [
            bm['p32']['lvl_64']['Direct']['rel_L1'],
            bm['p32']['lvl_64']['PPI_Geo']['rel_L1'],
            pp['p32_geo_1pct_dw']['test_64']['rel_L1'],
            pp['p32_geo_10pct_dw']['test_64']['rel_L1'],
            pp['p32_geo_10pct_res']['test_64']['rel_L1'] if 'p32_geo_10pct_res' in pp else np.nan,
        ]
        axD.plot(xd, y64_p, 'D-', color='#059669', lw=2.2, markersize=6.5, label='p32 @ 64³ (frozen 15.4M + 161p)')
        if 'p32_full_1pct_dw' in pp:
            axD.scatter([2], [pp['p32_full_1pct_dw']['test_64']['rel_L1']], marker='*', s=180, color='#f59e0b',
                        edgecolor='black', zorder=8, label=f'p32 Full-PPFT 1% ({pp["p32_full_1pct_dw"]["test_64"]["rel_L1"]:.3f})')

    axD.set_xticks(xd)
    axD.set_xticklabels(stages, fontsize=8.3)
    axD.set_ylim(2.33, 2.79)
    axD.set_ylabel('Held-Out Test rel L1 (n=400)')
    axD.set_title('D. Few-Shot Polyphase Fine-Tuning (PPFT, 0.0005% Trainable Params)', fontweight='bold')
    axD.grid(alpha=0.25)
    axD.legend(loc='upper right', fontsize=7.25, frameon=True)

    # Clean bottom-left inset completely below all curves (y < 2.48)
    if 'nd48_geo_10pct_dw' in pp and '8' in pp['nd48_geo_10pct_dw'].get('learned_phase_weights', {}):
        ins = axD.inset_axes([0.055, 0.095, 0.36, 0.255])
        pw = pp['nd48_geo_10pct_dw']['learned_phase_weights']['8']
        plbls = ['000', '001', '010', '011', '100', '101', '110', '111']
        cols = ['#2563eb' if i % 2 == 0 else '#cbd5e1' for i in range(8)]
        ins.bar(np.arange(8), pw, color=cols, edgecolor='black', linewidth=0.5)
        ins.axhline(0.125, color='#dc2626', ls='--', lw=0.9)
        ins.set_xticks(np.arange(8))
        ins.set_xticklabels(plbls, fontsize=6.2, rotation=45)
        ins.set_ylim(0.08, 0.16)
        ins.set_title('Phase Weights (k_z=0: 54.4%)', fontsize=7.0, fontweight='bold')
        ins.tick_params(axis='y', labelsize=6.3)
        ins.set_facecolor('white')

    fig.suptitle('Polyphase Resolution Adaptation (PPI & PPFT) for 3D Elastodynamic MIFNO (OHC78ch1GT)\n'
                 'Zero-Shot Fine-Grid Accuracy (64³ & 128³), Branch-Aware Speedup, and 161-Parameter Few-Shot Fine-Tuning',
                 fontsize=12.5, fontweight='bold', y=0.985)

    out_p = f'{FIG_DIR}/fig_polyphase_1_zeroshot_ppft_pareto.png'
    fig.savefig(out_p, dpi=180, bbox_inches='tight', facecolor='white')
    shutil.copy2(out_p, f'{BRAIN_FIGS}/fig_polyphase_1_zeroshot_ppft_pareto.png')
    print('Saved', out_p)


if __name__ == '__main__':
    main()
