import os, numpy as np, torch
from dataloaders import GeologyTracesSourceDatasetND
from mifno_nd_model import MIFNO_ND_3D
dev = 'cuda'
ds = GeologyTracesSourceDatasetND([os.path.expandvars('$SCRATCH/SEM3D_T1000_r130_g7/val')], T_out=1000, N=2)
b = [torch.as_tensor(np.stack([ds[i][k] for i in range(2)])).to(dev) for k in range(9)]
a, s, cond, L, dt, uE = b[0], b[4], b[6], b[7], b[8] * 2, b[1][:, :, :, ::2]
cfgs = {'B7': ([32] * 8 + [64, 128, 256, 500], [16] * 8 + [16, 32, 60, 60]),
        'B8': ([32] * 8 + [128, 256, 500, 500], [16] * 8 + [16, 60, 60, 60]),
        'B9': ([32] * 4 + [128] * 5 + [256, 500, 500], [16] * 4 + [60] * 8)}
for k, (D3, M3) in cfgs.items():
    torch.cuda.reset_peak_memory_stats()
    m = MIFNO_ND_3D([32] * 12, [32] * 12, D3, [16] * 12, [16] * 12, M3, 32, n_layers=12, time_features=False, geo_yx=True,
                    spectral_head=True, green_heads=6).to(dev)
    m.grad_ckpt = True; m.train()
    out = m(a, s, cond, L, dt, T_out=500)
    loss = sum((o - uE).abs().mean() for o in out); loss.backward()
    print(f'{k}: ok, params {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M, peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB for 2 samples')
    del m, out, loss; torch.cuda.empty_cache()
