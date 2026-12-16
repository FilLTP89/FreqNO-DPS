"""Step time and peak memory of the v3 trunk with the 500-sample tail (as trained: ... 256 500 500) against
Antigravity's proposal to end at 256 (... 256 256 256), at dv32 and dv48. The grids and every other option are
read from an architecture file (default: B9) so the comparison is the trained configuration with one change.
    python bench_tail.py [architecture.json]
Random weights: this measures cost, not accuracy."""
import json, sys, time, torch
from mifno_nd_model import MIFNO_ND_3D, COND_DIM

ARCH = sys.argv[1] if len(sys.argv) > 1 else (
    '../logs/models/architecture-MIFNO_ND3D-moment-dv32-12layers-S32-T320-'
    'learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B9-epochs60.json')
A = json.load(open(ARCH)); ar, sc = A['architecture'], A['scaling']
iv = lambda k: [int(v) for v in ar[k]]
D1, D2, M1, M2, M3 = iv('list D1'), iv('list D2'), iv('list M1'), iv('list M2'), iv('list M3')
D3_500 = iv('list D3')
D3_256 = [min(d, 256) for d in D3_500]
B, T_OUT, DEV = 8, 500, 'cuda'
print(f'arch {ARCH.split("/")[-1]}\n  tail 500: {D3_500}  (sum {sum(D3_500)})\n  tail 256: {D3_256}  (sum {sum(D3_256)})', flush=True)
print(f'  modes M3: {M3}   nlayers {ar["nlayers"]} branching {ar["branching index"]} green_heads {ar.get("green heads")}', flush=True)

def build(D3, dv):
    return MIFNO_ND_3D(D1, D2, D3, M1, M2, M3, dv, output_dim=1, source_dim=int(ar['source dim']),
                       branching_index=int(ar['branching index']), n_layers=int(ar['nlayers']),
                       n_time_freqs=int(ar['n time freqs']), n_coord_freqs=int(ar['n coord freqs']),
                       use_film=bool(ar['film']), cond_duration=bool(ar.get('cond duration') or False),
                       time_features=ar.get('time features') is not False,
                       time_norm=ar.get('time norm') or 'ref', amp_head=bool(ar.get('amp head') or False),
                       hfs_patch=int(ar.get('hfs patch') or 0),
                       time_modes_physical=bool(ar.get('time modes physical') or False),
                       t_hat_ref=float(sc.get('t_hat_ref') or 32.0),
                       geo_yx=bool(ar.get('geo yx') or False), arrival_feats=bool(ar.get('arrival features') or False),
                       fft_fix=bool(ar.get('fft fix') or False),
                       spectral_head=bool(ar.get('spectral head') or False), f_cut=float(ar.get('f cut') or 1.2),
                       green_heads=int(ar.get('green heads') or 0))

res = {}
for dv in (32, 48):
    for name, D3 in (('500', D3_500), ('256', D3_256)):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            m = build(D3, dv).to(DEV).train(); m.grad_ckpt = True
            opt = torch.optim.Adam(m.parameters(), lr=1e-4)
            x = torch.randn(B, D1[0], D2[0], D3[0], 1, device=DEV)
            s = torch.randn(B, 1, int(ar['source dim']), device=DEV)
            c = torch.randn(B, m.cond_dim, device=DEV)
            lo = torch.full((B, 3), 18., device=DEV); dt = torch.full((B,), 0.1, device=DEV)
            for it in range(8):
                if it == 3: torch.cuda.synchronize(); t0 = time.time()
                out = m(x, s, c, lo, dt, T_out=T_OUT)
                loss = sum(o.abs().mean() for o in out)
                opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize(); st = (time.time() - t0) / 5
            npar = sum(p.numel() for p in m.parameters()); pk = torch.cuda.max_memory_allocated() / 2**30
            res[(dv, name)] = (st, pk, npar)
            print(f'dv={dv} tail={name:3s} params={npar/1e6:6.2f}M peak={pk:6.2f} GiB step={st:.4f}s', flush=True)
            del m, opt, out, loss
        except torch.OutOfMemoryError:
            res[(dv, name)] = None; print(f'dv={dv} tail={name:3s} OOM', flush=True)

print('\n=== summary ===', flush=True)
for dv in (32, 48):
    a, b = res.get((dv, '500')), res.get((dv, '256'))
    if a and b:
        print(f'dv={dv}: 256 tail is {a[0]/b[0]:.3f}x faster per step, {a[1]/b[1]:.3f}x the peak memory; '
              f'epochs per 20 h slot {29*a[0]/b[0]:.0f} vs 29', flush=True)
a32, b48 = res.get((32, '500')), res.get((48, '256'))
if a32 and b48:
    print(f'dv48 with the 256 tail vs dv32 with the 500 tail (as trained): step {b48[0]/a32[0]:.3f}x, '
          f'peak {b48[1]/a32[1]:.3f}x, params {b48[2]/a32[2]:.3f}x', flush=True)
