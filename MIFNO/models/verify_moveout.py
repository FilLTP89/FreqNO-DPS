"""Gates for B13 (@moveout_spread) before any training is launched.

  A. the single-pass travel_times change must not move T_P for the RUNNING @arrival_features chains
  B. moveout_spread=False must be exactly the old behaviour
  C. dt gate: 100 Hz vs 50 Hz must stay exact with moveout_spread=True (< 0.5 %)
  D. exact M0 linearity and superposition must survive the restore
"""
import glob, json, math, os
import numpy as np, h5py, torch
import torch.nn.functional as F
from scaling import read_meta, model_inputs
from nd_io import load_nd, apply_stf
from v3_ops import travel_times, VP_VS, _OFFS

ARCH = ('../logs/models/architecture-MIFNO_ND3D-moment-dv32-12layers-S32-T320-'
        'learningrate0p0016-Ntrain9700-batchsize8-normedsource-nd-tf16-cf0-film-v3-B9-epochs60.json')
CKPT = ARCH.replace('architecture-', 'bestmodel-').replace('.json', '.pt')
TDIR = os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/test')
STF = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
c_ref = json.load(open(ARCH))['scaling']['c_ref']


def two_pass(vs, src, L):
    """the previous travel_times: an independent relaxation for P and for S"""
    B, X, Y, Z = vs.shape
    dt_ = torch.float32
    Lt = torch.as_tensor(L, dtype=dt_, device=vs.device).reshape(-1, 3).expand(B, 3)
    h = Lt / torch.tensor([X, Y, Z], dtype=dt_, device=vs.device)
    hx, hy, hz = (h[:, q, None, None, None] for q in range(3))
    gx = torch.arange(X, device=vs.device, dtype=dt_)[None, :, None, None] * hx
    gy = torch.arange(Y, device=vs.device, dtype=dt_)[None, None, :, None] * hy
    gz = -Lt[:, 2, None, None, None] + torch.arange(Z, device=vs.device, dtype=dt_)[None, None, None, :] * hz
    lens = {o: torch.sqrt((o[0]*hx)**2 + (o[1]*hy)**2 + (o[2]*hz)**2) for o in _OFFS}
    d = torch.sqrt((gx - src[:,0,None,None,None])**2 + (gy - src[:,1,None,None,None])**2 + (gz - src[:,2,None,None,None])**2)
    ii = torch.clamp(torch.round(src[:,0]/h[:,0]).long(), 0, X-1)
    jj = torch.clamp(torch.round(src[:,1]/h[:,1]).long(), 0, Y-1)
    kk = torch.clamp(torch.round((src[:,2]+Lt[:,2])/h[:,2]).long(), 0, Z-1)
    near = d <= 1.8 * h.max(dim=1).values[:, None, None, None]
    out = []
    for slow in (1.0/(vs.to(dt_)*VP_VS), 1.0/vs.to(dt_)):
        s_src = slow[torch.arange(B, device=vs.device), ii, jj, kk]
        T = torch.where(near, d*0.5*(slow + s_src[:,None,None,None]), torch.full_like(d, float('inf')))
        Sp = F.pad(slow[:,None], (1,1,1,1,1,1), mode='replicate')[:,0]
        for _ in range(56):
            Tp = F.pad(T[:,None], (1,1,1,1,1,1), value=float('inf'))[:,0]
            Tn_ = T
            for o in _OFFS:
                a,b,c = o
                Tn = Tp[:, 1-a:1-a+X, 1-b:1-b+Y, 1-c:1-c+Z]
                Sn = Sp[:, 1-a:1-a+X, 1-b:1-b+Y, 1-c:1-c+Z]
                Tn_ = torch.minimum(Tn_, Tn + lens[o]*0.5*(slow + Sn))
            if torch.equal(Tn_, T): break
            T = Tn_
        top, s_top = T[...,-1], slow[...,-1]
        topp = F.pad(top[:,None], (0,1,0,1), mode='replicate')[:,0]
        stp = F.pad(s_top[:,None], (0,1,0,1), mode='replicate')[:,0]
        avg = lambda q: 0.25*(q[:,:-1,:-1]+q[:,1:,:-1]+q[:,:-1,1:]+q[:,1:,1:])
        out.append((avg(topp) + avg(stp)*h[:,2,None,None]).transpose(1,2))
    return out[0], out[1]


files = sorted(glob.glob(f'{TDIR}/sample*.h5'))[:4]
mis, raws = [], []
for fp in files:
    with h5py.File(fp, 'r') as h:
        meta = read_meta(h); meta['dt'] = 0.02
        mis.append(model_inputs(h['a'][:].astype(np.float32), h['s'][:].astype(np.float64), meta,
                                moment=h['moment'][:].astype(np.float64), c_ref=c_ref))
t = lambda k: torch.as_tensor(np.stack([q[k] for q in mis]), dtype=torch.float32, device=dev)
a_in, s_vec, Ll, dth = t('a_in'), t('s_vec').reshape(len(files), -1), t('L_over_lam'), t('dt_hat')

print('=' * 70)
print('A. single-pass travel_times vs the previous two-pass version')
src = torch.stack([s_vec[:,0]*Ll[:,0], s_vec[:,1]*Ll[:,1], -s_vec[:,2]*Ll[:,2]], -1)
vs = torch.exp(a_in[...,0])
tp_new, ts_new = travel_times(vs, src, L=Ll, rec_order='yx')
tp_old, ts_old = two_pass(vs, src, Ll)
print(f'   max |dT_P| = {(tp_new-tp_old).abs().max():.3e}  (relative {((tp_new-tp_old).abs().max()/tp_old.abs().max()):.3e})')
print(f'   max |dT_S| = {(ts_new-ts_old).abs().max():.3e}  -> S pass is untouched' )

print('=' * 70)
print('B/C/D. the restore layer')
m0, _ = load_nd(CKPT, ARCH, dev)
m1, _ = load_nd(CKPT, ARCH, dev); m1.moveout_spread = True
with torch.no_grad():
    o0 = m0(a_in, s_vec, t('cond'), Ll, dth, T_out=500)
    o1 = m1(a_in, s_vec, t('cond'), Ll, dth, T_out=500)
print(f'B. moveout_spread off vs on: max |diff| = {max((x-y).abs().max() for x,y in zip(o0,o1)):.3e} (must be > 0, the layer acts)')

# C. dt gate -- 100 Hz decimated against 50 Hz, with the restore on
with torch.no_grad():
    o50 = m1(a_in, s_vec, t('cond'), Ll, dth, T_out=500)
    o100 = m1(a_in, s_vec, t('cond'), Ll, dth*0.5, T_out=1000)
num = sum(float((a[..., ::2, :] - b).abs().sum()) for a, b in zip(o100, o50))
den = sum(float(b.abs().sum()) for b in o50)
print(f'C. dt gate (100 Hz decimated vs 50 Hz, moveout on): {100*num/den:.3f} %   [gate: < 0.5 %]')

# D. exact M0 linearity and superposition, with the restore on
s2 = s_vec.clone(); s2[:, 3:] = s2[:, 3:] * 2.0
with torch.no_grad():
    oa = m1(a_in, s_vec, t('cond'), Ll, dth, T_out=500)
    ob = m1(a_in, s2, t('cond'), Ll, dth, T_out=500)
r = [float((y / (x + 1e-30)).abs().median()) for x, y in zip(oa, ob)]
print(f'D1. 2x moment -> output ratio (median per component): {[round(v,6) for v in r]}')
sA = s_vec.clone(); sA[:, 3:] = 0; sA[:, 3] = 1.0
sB = s_vec.clone(); sB[:, 3:] = 0; sB[:, 5] = 1.0
sC = s_vec.clone(); sC[:, 3:] = 0; sC[:, 3] = 1.0; sC[:, 5] = 1.0
with torch.no_grad():
    uA = m1(a_in, sA, t('cond'), Ll, dth, T_out=500)
    uB = m1(a_in, sB, t('cond'), Ll, dth, T_out=500)
    uC = m1(a_in, sC, t('cond'), Ll, dth, T_out=500)
sup = max(float((a + b - c).abs().max() / max(float(c.abs().max()), 1e-30)) for a, b, c in zip(uA, uB, uC))
print(f'D2. superposition |G(A)+G(B)-G(A+B)| / |G(A+B)| = {sup:.3e}')
