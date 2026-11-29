import os, numpy as np, torch
from dataloaders import GeologyTracesSourceDatasetND
from mifno_nd_model import MIFNO_ND_3D
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0)
ds = GeologyTracesSourceDatasetND([os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/val')], T_out=1000, N=2)
b = [torch.as_tensor(np.stack([ds[i][k] for i in range(2)])).to(dev) for k in range(9)]
a, s, cond, L, dt = b[0], b[4], b[6], b[7], b[8] * 2
NL = 8; D12 = [32] * NL; M12 = [8] * NL; D3 = [32] * (NL - 4) + [64, 128, 256, 500]; M3 = [8] * (NL - 4) + [16, 32, 60, 60]
m = MIFNO_ND_3D(D12, D12, D3, M12, M12, M3, 8, n_layers=NL, time_features=False, geo_yx=True, arrival_feats=True,
                spectral_head=True, green_heads=6).to(dev).eval()
with torch.no_grad():
    s1, s2 = s.clone(), s.clone(); s2[..., 3:] = torch.roll(s[..., 3:], 1, dims=0)       # two mechanisms, same positions
    s12 = s1.clone(); s12[..., 3:] = s1[..., 3:] + s2[..., 3:]
    sm = s1.clone(); sm[..., 3:] = -s1[..., 3:]
    f = lambda q: torch.cat(m(a, q, cond, L, dt, T_out=500), -1)
    u1, u2, u12, um = f(s1), f(s2), f(s12), f(sm)
    print('superposition error %.2e, sign-flip error %.2e (relative, max)' %
          (float((u12 - u1 - u2).abs().max() / u12.abs().max()), float((um + u1).abs().max() / u1.abs().max())))
