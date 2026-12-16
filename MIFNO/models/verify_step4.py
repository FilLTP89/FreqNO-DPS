"""Gates for the Step 4 stage-2 Green-basis residual, before any training is launched.

    u = (G1 + G2) . w      stage 1 frozen, stage 2 conditioned on G1 (never on u1)

  1.  The shipped path is untouched: return_basis=True must not move uE/uN/uZ, an identity inject must not
      move them, and the bundle at init must equal stage 1 EXACTLY (zero-initialised stage-2 Q heads).
  2.  The injected basis actually reaches the output: with the heads randomised the bundle moves, and zeroing
      basis_proj / skip_proj moves it again -- otherwise stage 2 would simply be ignoring G1.
  3.  Exact linearity in the mechanism survives the bundle: w -> 2 w gives exactly 2 u, u(wA + wB) =
      u(wA) + u(wB) (extended faults), and w -> -w reproduces -u. Measured with the stage-2 heads RANDOMISED,
      because at the zero init stage 2 would pass the gate by doing nothing.
  4.  Exact dt invariance: 100 Hz decimated vs 50 Hz. G1 is resampled onto the latent's own fixed length, so
      nothing stage 2 sees depends on the query step and the gate should read 0.000 %, not "small".
  5.  Mechanism blindness: randomising s[3:] must leave G1 AND G2 bit-identical. This is the leak test -- the
      one failure mode that would silently reintroduce the 24-39 % superposition error Step 0 measured.
  6.  Stage 1 stays frozen: no gradients, bit-identical parameters after an optimizer step on the bundle, and
      still in eval mode after .train().
  7.  Cost: trainable parameters, peak memory and step time against stage 1 alone, with the 500 and 256 tails.
"""
import glob, json, os, time

import numpy as np
import h5py
import torch

from scaling import read_meta, model_inputs
from nd_io import load_nd
from v3_stage2 import Stage2Green, build_stage2, FORCE_SLICE

# a frozen SNAPSHOT of v3final-nd (the green_heads 9 moment+force final, epoch 50 of 100): its checkpoint is
# rewritten every epoch by the running chain, so the gates read a copy and stay reproducible.
SNAP = os.environ.get('S1_DIR', os.path.expandvars('$SCRATCH/step4_stage1'))
ARCH = os.environ.get('S1_ARCH', f'{SNAP}/stage1_arch.json')
CKPT = os.environ.get('S1_CKPT', f'{SNAP}/stage1_ckpt.pt')
FDIR = os.path.expandvars('$SCRATCH/SEM3D_v3_force/test')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
A = json.load(open(ARCH))
c_ref_F = A['scaling']['c_ref_F']
T_OUT = int(A['architecture']['list D3'][-1])

torch.manual_seed(0)
files = sorted(glob.glob(f'{FDIR}/sample*.h5'))[:4]
mis = []
for fp in files:
    with h5py.File(fp, 'r') as h:
        meta = read_meta(h); meta['dt'] = 0.02
        mis.append(model_inputs(h['a'][:].astype(np.float32), h['s'][:].astype(np.float64), meta,
                                force=h['force'][:].astype(np.float64), source_basis=True,
                                force_amp=float(h.attrs['force_amplitude']), c_ref_F=c_ref_F))
t = lambda k: torch.as_tensor(np.stack([q[k] for q in mis]), dtype=torch.float32, device=dev)
B = len(files)
a_in, s_vec, Ll, dth, cond = t('a_in'), t('s_vec').reshape(B, -1), t('L_over_lam'), t('dt_hat'), t('cond')
mx = lambda x, y: max(float((p - q).abs().max()) for p, q in zip(x, y))
nm = lambda x: max(float(p.abs().max()) for p in x)
fwd = lambda m, s, **kw: m(a_in, s, cond, Ll, dth, T_out=T_OUT, **kw)

print('=' * 78)
print(f'Step 4 gates -- {dev}, {B} real force samples, geology {tuple(a_in.shape[1:4])}, T_out {T_OUT}')

s1, _ = load_nd(CKPT, ARCH, dev)
s2_full, _ = build_stage2(ARCH)
s2_256, ar256 = build_stage2(ARCH, tail=256)
print(f'   stage 1: green_heads {s1.green_heads}, spectral_head {s1.spectral_head}, tail {int(s1.list_D3[-1])}')
print(f'   stage 2: tail {int(s2_256.list_D3[-1])} (TAIL256)   basis slice {FORCE_SLICE} = the 3 force columns')

bundle = Stage2Green(s1, s2_256.to(dev), basis_slice=FORCE_SLICE).to(dev).eval()
print(f'   inject after layer {bundle.inject_at} (D3 {bundle.n_inject}), skip at layer {bundle.skip_at} '
      f'(D3 {bundle.n_skip}); basis -> {3 * bundle.n_sel} channels')

# ---------------------------------------------------------------------------- 1. the shipped path is untouched
with torch.no_grad():
    o_ref = fwd(s1, s_vec)
    o_bas = fwd(s1, s_vec, return_basis=True)
    o_inj = fwd(s1, s_vec, inject=lambda i, y: y)
    o_bun = fwd(bundle, s_vec)
G1 = o_bas[3]
d_bas, d_inj, d_bun = mx(o_ref, o_bas[:3]), mx(o_ref, o_inj), mx(o_ref, o_bun)
print('=' * 78)
print(f'1. return_basis=True vs the shipped call : max |diff| = {d_bas:.3e}   [gate: exactly 0]   '
      f'{"PASS" if d_bas == 0.0 else "FAIL"}')
print(f'   identity inject vs the shipped call   : max |diff| = {d_inj:.3e}   [gate: exactly 0]   '
      f'{"PASS" if d_inj == 0.0 else "FAIL"}')
print(f'   bundle at init vs stage 1 alone       : max |diff| = {d_bun:.3e}   [gate: exactly 0]   '
      f'{"PASS" if d_bun == 0.0 else "FAIL"}')
print(f'   basis G1 {tuple(G1.shape)}  |G1| max {float(G1.abs().max()):.3e}')

# ---------------------------------------------------------------------------- 2. the basis reaches the output
for h in (bundle.stage2.QE, bundle.stage2.QN, bundle.stage2.QZ):   # undo the zero init: a live stage 2
    for p in h.fc2.parameters():
        torch.nn.init.normal_(p, std=0.05)
with torch.no_grad():
    o_live = fwd(bundle, s_vec)
    projs = [q for q in (bundle.basis_proj, bundle.skip_proj) if q is not None]
    keep = [(q.weight.detach().clone(), q.bias.detach().clone()) for q in projs]
    for q in projs:
        q.weight.zero_(); q.bias.zero_()
    o_noG = fwd(bundle, s_vec)
    for q, (w, b) in zip(projs, keep):
        q.weight.copy_(w); q.bias.copy_(b)
    o_back = fwd(bundle, s_vec)
d_live, d_noG, d_back = mx(o_ref, o_live), mx(o_live, o_noG), mx(o_live, o_back)
print('=' * 78)
print(f'2. live stage 2 moves the output      : max |diff| = {d_live:.3e} (relative {d_live / nm(o_ref):.3e})'
      f'   [gate: > 0]   {"PASS" if d_live > 0 else "FAIL"}')
print(f'   zeroing the basis projections moves it: max |diff| = {d_noG:.3e}   [gate: > 0]   '
      f'{"PASS" if d_noG > 0 else "FAIL"}  -- stage 2 is using G1, not ignoring it')
print(f'   restoring them is exact               : max |diff| = {d_back:.3e}   [gate: exactly 0]   '
      f'{"PASS" if d_back == 0.0 else "FAIL"}')

# ---------------------------------------------------------------------------- 3. exact linearity in the mechanism
b0, b1 = FORCE_SLICE
mech = lambda w: torch.cat((s_vec[:, :3], w), dim=1)
wz = torch.zeros(B, s1.green_heads, device=dev)
wA, wB = wz.clone(), wz.clone()
wA[:, b0:b1] = torch.randn(B, 3, device=dev)
wB[:, b0:b1] = torch.randn(B, 3, device=dev)
with torch.no_grad():
    uA = fwd(bundle, mech(wA))
    u2A = fwd(bundle, mech(2 * wA))
    umA = fwd(bundle, mech(-wA))
    uB = fwd(bundle, mech(wB))
    uAB = fwd(bundle, mech(wA + wB))
ratio = [float(torch.nanmedian(u2 / torch.where(u.abs() > 1e-12, u, torch.full_like(u, float('nan')))))
         for u, u2 in zip(uA, u2A)]
sup = max(float((a + b - c).abs().max() / c.abs().max()) for a, b, c in zip(uA, uB, uAB))
flip = max(float((a + m).abs().max() / a.abs().max()) for a, m in zip(uA, umA))
print('=' * 78)
print(f'3. w -> 2 w output ratio (median per component): {[round(r, 6) for r in ratio]}   [gate: 2.0]   '
      f'{"PASS" if all(abs(r - 2) < 1e-4 for r in ratio) else "FAIL"}')
print(f'   superposition |u(A)+u(B)-u(A+B)| / |u(A+B)| = {sup:.3e}   [gate: < 1e-5]   '
      f'{"PASS" if sup < 1e-5 else "FAIL"}')
print(f'   sign flip     |u(w)+u(-w)| / |u(w)|         = {flip:.3e}   [gate: < 1e-5]   '
      f'{"PASS" if flip < 1e-5 else "FAIL"}')

# ---------------------------------------------------------------------------- 4. exact dt invariance
with torch.no_grad():
    u50 = fwd(bundle, mech(wA))
    u100 = bundle(a_in, mech(wA), cond, Ll, dth / 2, T_out=2 * T_OUT)
dec = max(float((a[..., 0] - b[..., ::2, 0]).abs().max() / a.abs().max()) for a, b in zip(u50, u100))
print('=' * 78)
print(f'4. dt gate (100 Hz decimated vs 50 Hz): {100 * dec:.3f} %   [gate: < 0.5 %]   '
      f'{"PASS" if dec < 5e-3 else "FAIL"}')

# ---------------------------------------------------------------------------- 5. mechanism blindness
s_rand = s_vec.clone()
s_rand[:, 3:] = torch.randn_like(s_rand[:, 3:])
with torch.no_grad():
    _, _, _, G1b = fwd(s1, s_rand, return_basis=True)
    _, _, _, G1a = fwd(s1, s_vec, return_basis=True)
    G2a = fwd(bundle, s_vec, return_parts=True)[2]
    G2b = fwd(bundle, s_rand, return_parts=True)[2]
dG1 = float((G1a - G1b).abs().max())
dG2 = float((G2a - G2b).abs().max())
print('=' * 78)
print(f'5. randomise s[3:]  ->  stage-1 basis G1: max |diff| = {dG1:.3e}   [gate: exactly 0]   '
      f'{"PASS" if dG1 == 0.0 else "FAIL"}')
print(f'                        stage-2 basis G2: max |diff| = {dG2:.3e}   [gate: exactly 0]   '
      f'{"PASS" if dG2 == 0.0 else "FAIL"}')

# ---------------------------------------------------------------------------- 6. stage 1 stays frozen
before = {k: v.detach().clone() for k, v in bundle.stage1.state_dict().items()}
bundle.train()
in_eval = not bundle.stage1.training
opt = torch.optim.Adam(bundle.trainable_parameters(), lr=1e-3)
out = bundle(a_in, s_vec, cond, Ll, dth, T_out=T_OUT)
loss = sum(o.abs().mean() for o in out)
loss.backward()
n_grad = sum(1 for p in bundle.stage1.parameters() if p.grad is not None)
opt.step()
moved = max(float((v - before[k]).abs().max()) for k, v in bundle.stage1.state_dict().items())
n_moved2 = sum(1 for p in bundle.stage2.parameters() if p.grad is not None and float(p.grad.abs().max()) > 0)
print('=' * 78)
print(f'6. stage 1 in eval() while the bundle trains : {in_eval}   [gate: True]   '
      f'{"PASS" if in_eval else "FAIL"}')
print(f'   stage-1 parameters with a gradient        : {n_grad}   [gate: 0]   {"PASS" if n_grad == 0 else "FAIL"}')
print(f'   stage-1 weights after an optimizer step   : max |diff| = {moved:.3e}   [gate: exactly 0]   '
      f'{"PASS" if moved == 0.0 else "FAIL"}')
print(f'   stage-2 tensors with a non-zero gradient  : {n_moved2} (the zero-init start gives the head scale '
      f'the first step; the trunk picks up gradient from the second)')

# ---------------------------------------------------------------------------- 7. cost
opt.zero_grad(set_to_none=True)
n1 = sum(p.numel() for p in s1.parameters())
n2 = sum(p.numel() for p in bundle.trainable_parameters())
nproj = sum(p.numel() for q in (bundle.basis_proj, bundle.skip_proj) if q is not None for p in q.parameters())


def timed(fn, n=3):
    if dev == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    fn()
    if dev == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    if dev == 'cuda':
        torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else float('nan')
    return (time.time() - t0) / n, mem


def step(model):
    def go():
        o = model(a_in, s_vec, cond, Ll, dth, T_out=T_OUT)
        sum(q.abs().mean() for q in (o if isinstance(o, tuple) else o)).backward()
        model.zero_grad(set_to_none=True)
    return go


def fwd_only(model):
    def go():
        with torch.no_grad():
            model(a_in, s_vec, cond, Ll, dth, T_out=T_OUT)
    return go


t_s1, m_s1 = timed(fwd_only(s1))
t_bu, m_bu = timed(step(bundle))
bundle_full = Stage2Green(s1, s2_full.to(dev), basis_slice=FORCE_SLICE).to(dev).train()
t_bf, m_bf = timed(step(bundle_full))
print('=' * 78)
print(f'7. stage 1 parameters {n1 / 1e6:.2f} M; stage-2 trainable {n2 / 1e6:.2f} M '
      f'({100 * n2 / n1:.0f} % of stage 1), of which the basis projections {nproj / 1e3:.1f} k')
print(f'   forward only, stage 1 alone   : {1000 * t_s1:6.1f} ms   peak {m_s1:5.2f} GB   (B = {B})')
print(f'   forward+backward, 256 tail    : {1000 * t_bu:6.1f} ms   peak {m_bu:5.2f} GB   '
      f'({t_bu / t_s1:.1f} x the stage-1 forward)')
print(f'   forward+backward, 500 tail    : {1000 * t_bf:6.1f} ms   peak {m_bf:5.2f} GB   '
      f'({t_bf / t_bu:.2f} x the 256 tail)')
print('=' * 78)
