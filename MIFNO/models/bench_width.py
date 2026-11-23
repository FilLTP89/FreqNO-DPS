"""Peak GPU memory and time per training step of MIFNO_ND_3D (HEMEWS architecture, batch 8 per GPU)
for several widths, with and without activation checkpointing. usage: python bench_width.py"""
import time, torch
from mifno_nd_model import MIFNO_ND_3D, COND_DIM
dev = 'cuda'
D12 = [32] * 16; M12 = [16] * 16; D3 = [32] * 12 + [64, 128, 256, 320]; M3 = [16] * 13 + [32, 32, 32]
B = 8
for dv, ck, hfs in [(32, False, 0), (32, True, 0), (32, True, 4), (48, True, 4), (64, True, 4)]:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        m = MIFNO_ND_3D(D12, D12, D3, M12, M12, M3, dv, branching_index=4, n_layers=16, hfs_patch=hfs).to(dev).train()
        m.grad_ckpt = ck
        opt = torch.optim.Adam(m.parameters(), lr=1e-4)
        x = torch.randn(B, 32, 32, 32, 1, device=dev); s = torch.randn(B, 1, 9, device=dev)
        c = torch.randn(B, COND_DIM, device=dev); lo = torch.full((B, 3), 18., device=dev); dt = torch.full((B,), 0.1, device=dev)
        for it in range(8):
            if it == 3: torch.cuda.synchronize(); t0 = time.time()
            out = m(x, s, c, lo, dt); loss = sum(o.abs().mean() for o in out)
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize(); dt_step = (time.time() - t0) / 5
        npar = sum(p.numel() for p in m.parameters())
        print(f'dv={dv:3d} ckpt={ck!s:5s} hfs={hfs} params={npar/1e6:6.2f}M  peak={torch.cuda.max_memory_allocated()/2**30:6.1f} GiB  step={dt_step:.3f}s', flush=True)
        del m, opt, out, loss
    except torch.OutOfMemoryError:
        print(f'dv={dv:3d} ckpt={ck!s:5s} hfs={hfs} OOM', flush=True)
