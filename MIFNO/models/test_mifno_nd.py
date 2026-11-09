"""Quick checks of MIFNO_ND (run on a GPU node; used by the smoke job).
  1. shapes on real samples, |u_hat| ~ 1
  2. resolution / time-length agnosticism: same weights on 64^3 input with 640 time samples
  3. input invariance: Vs x0.1 and L x0.1 together give identical network inputs (except U)
  4. magnitude: doubling the moment doubles U, the physical output doubles exactly
usage: python test_mifno_nd.py <dir_data> <scale_stats.npz>
"""
import sys, numpy as np, torch, h5py
from dataloaders import GeologyTracesSourceDatasetND
from mifno_nd_model import MIFNO_ND_3D
from scaling import compute_scales, HEMEWS_DEFAULTS, to_physical

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
c_ref = float(np.load(sys.argv[2])['c_ref'])
ds = GeologyTracesSourceDatasetND([sys.argv[1]], N=4, c_ref=c_ref)
b = [x.to(dev) for x in torch.utils.data.default_collate([ds[i] for i in range(2)])]
print('1. batch shapes', [tuple(x.shape) for x in b])
print('   mean|u_hat| E/N/Z', [round(float(x.abs().mean()), 3) for x in b[1:4]])

n = 16
M3 = [16] * 12 + [16, 32, 32, 32]
torch.manual_seed(0)
m = MIFNO_ND_3D([32] * n, [32] * n, [32] * 12 + [64, 128, 256, 320], [16] * n, [16] * n, M3, 16).to(dev).eval()
m2 = MIFNO_ND_3D([64] * n, [64] * n, [64] * 12 + [128, 256, 512, 640], [16] * n, [16] * n, M3, 16).to(dev).eval()
m2.load_state_dict(m.state_dict())
with torch.no_grad():
    out = m(b[0], b[4], b[6], b[7], b[8])
    a64 = torch.nn.functional.interpolate(b[0].permute(0, 4, 1, 2, 3), size=(64, 64, 64), mode='trilinear').permute(0, 2, 3, 4, 1)
    out2 = m2(a64, b[4], b[6], b[7], b[8] / 2)
print('2. output 32^3/320:', tuple(out[0].shape), ' 64^3/640 (same weights):', tuple(out2[0].shape))

with h5py.File(ds.all_files[0]) as f:
    a, s, mo = f['a'][:], f['s'][:].astype(float), f['moment'][:].astype(float)
meta = dict(HEMEWS_DEFAULTS)
s1 = compute_scales(a, s, mo, meta, c_ref)
s2 = compute_scales(a * 0.1, s * 0.1, mo, dict(meta, Lx=960., Ly=960., Lz=960.), c_ref)
same = np.allclose(s1['cond'], s2['cond'], atol=1e-5) and np.allclose(s1['L_over_lam'], s2['L_over_lam']) \
    and np.allclose(np.log(a / s1['V0']), np.log(a * 0.1 / s2['V0']), atol=1e-5)
print('3. identical inputs for (Vs, L) x 0.1:', same)
s3 = compute_scales(a, s, 2 * mo, meta, c_ref)
uh = out[0][:1]
r = to_physical(uh, torch.tensor([s3['U']], device=dev)) / to_physical(uh, torch.tensor([s1['U']], device=dev))
print('4. physical output ratio for 2x moment:', float(r.mean()), '(unit mechanism identical:', np.allclose(mo / s1['M0'], 2 * mo / s3['M0']), ')')
if torch.cuda.is_available():
    print('   peak GPU memory %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9))
