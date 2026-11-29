import sys, os, numpy as np, torch
sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models')
from dataloaders import GeologyTracesSourceDatasetND
from mifno_nd_model import MIFNO_ND_3D
from v3_ops import OutputLayer
from losses_nd import objective
torch.manual_seed(0); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
D = os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/val')
ds = GeologyTracesSourceDatasetND([D], T_out=1000, N=2)
b = [torch.as_tensor(np.stack([ds[i][k] for i in range(2)])) for k in range(9)]
b = [x.to(dev) for x in b]
a, uE, s, U, cond, L, dth = b[0], b[1], b[4], b[5], b[6], b[7], b[8]
uE = uE[:, :, :, ::2]; dt_hat = dth * 2                                  # 50 Hz, 500 samples
NL = 8
D12 = [32] * NL; M12 = [8] * NL; D3 = [32] * (NL - 4) + [64, 128, 256, 500]; M3 = [8] * (NL - 4) + [16, 32, 60, 60]
m = MIFNO_ND_3D(D12, D12, D3, M12, M12, M3, 8, n_layers=NL, time_features=False, geo_yx=True, arrival_feats=True,
                spectral_head=True, f_cut=1.2).to(dev)
out = m(a, s, cond, L, dt_hat, T_out=500)
print('output', tuple(out[0].shape), 'target', tuple(uE.shape))
out2 = m(a, s, cond, L, dt_hat / 2, T_out=1000)                          # same window, 100 Hz
diff = (out2[0][..., ::2, :] - out[0]).abs().max() / out[0].abs().max()
print('100 Hz output decimated vs 50 Hz output, max rel diff: %.2e' % float(diff))
OL = OutputLayer()
stf = '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/stf/ramp_rise130ms.txt'
dt_s = float(dt_hat[0]) / 5.0
y = tuple(OL(o[..., 0], stf, dt_s)[..., None] for o in out)
tot, terms = objective(y, (uE, b[2][:, :, :, ::2], b[3][:, :, :, ::2]), 0.5, 0.5, 0.25, dt_hat=float(dt_hat[0]),
                       w_band=1.0, w_agc=0.5)
print('objective %.3f' % float(tot), {k: round(float(v), 3) for k, v in terms.items() if torch.is_tensor(v)})
tot.backward(); print('backward ok; grad norm %.3e' % float(sum(p.grad.norm() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5))
# output layer check: a unit impulse at t=0 through the layer = moment rate x filter
g = torch.zeros(1, 500, device=dev); g[0, 0] = 1.0 / dt_s
r = OL(g, stf, dt_s)[0].cpu().numpy()
print('impulse response: area %.3f (expect ~1), peak at %.2f s' % (r.sum() * dt_s, r.argmax() * dt_s))
