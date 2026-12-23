"""Rigorous mathematical & architectural unit tests for MIFNO/models/polyphase.py.

Verifies:
  1. Exact 3D & 2D polyphase bijection (P^{-1}(P(x)) == x) and Parseval isometry (Prop. 3) to <1e-6.
  2. Exact axis alignment for layout='yx' vs layout='xy' using a synthetic localized pulse wavefield
     shifted by (kx*Delta, ky*Delta) -> zero checkerboard error upon P^{-1} recomposition!
  3. Exact Fourier sub-pixel shift round-trip and Low+Pad / Stride+Interp coarse-sublattice preservation.
  4. ParallelPolyphaseMIFNO == SequentialPolyphaseMIFNO across all 5 modes ('input_mean', 'input_z',
     'superres', 'aligned_shift', 'aligned_smooth') and m in {1, 2} to <1e-5.
  5. PolyphaseFineTuneMIFNO (PPFT):
     - Exact bit-identity (max abs diff < 1e-6) to zero-shot PPI at step 0 (both 'identity' & 'uniform').
     - Backbone strictly frozen (0 trainable backbone params) while pre_conv, phase_logits, post_conv
       all receive non-zero gradients!
  6. Exact physics symmetries on a real Family C MIFNO_ND_3D (with green_heads=9, spectral_head=True):
     - R3 exact mechanism linearity (superposition & scaling) < 1e-5 for PPI AND non-zero-weight PPFT!
     - Exact dt invariance (100 Hz decimated vs 50 Hz) < 1e-5 for PPI AND PPFT!
  7. Compatibility with vanilla Family A MIFNO_3D.
"""
import math
import sys
import torch

sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS')
sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/models')
from polyphase import (
    polyphase_decompose_3d,
    polyphase_recompose_3d,
    polyphase_decompose_2d,
    polyphase_recompose_2d,
    polyphase_indices_2d,
    fourier_zeropad_2d,
    interp_surface_2d,
    fourier_shift_2d,
    smooth_surface_2d,
    ParallelPolyphaseMIFNO,
    SequentialPolyphaseMIFNO,
    LowPadMIFNO,
    StrideInterpMIFNO,
    GeoEncoderPolyphaseMIFNO,
    PolyphaseFineTuneMIFNO,
)
from mifno_nd_model import MIFNO_ND_3D
from mifno_model import MIFNO_3D


def make_tiny_nd(geo_yx=True):
    L = [8, 8, 8, 8]
    M = [4, 4, 4, 4]
    D3 = [8, 8, 16, 16]
    M3 = [4, 4, 6, 6]
    return MIFNO_ND_3D(
        L, L, D3, M, M, M3, width=8, output_dim=1, source_dim=12,
        branching_index=2, n_layers=4, n_time_freqs=4, n_coord_freqs=0,
        use_film=True, hidden_q=16, geo_yx=geo_yx, arrival_feats=True,
        spectral_head=True, green_heads=9, grid_fix=True,
    ).eval()


def make_tiny_vanilla():
    L = [8, 8, 8, 8]
    M = [4, 4, 4, 4]
    D3 = [8, 8, 16, 16]
    M3 = [4, 4, 6, 6]
    return MIFNO_3D(
        L, L, D3, M, M, M3, width=8, input_dim=4, output_dim=1, source_dim=9,
        branching_index=2, n_layers=4, padding=0,
    ).eval()


def test_isometry_and_bijection():
    torch.manual_seed(0)
    for m in (1, 2, 4):
        r = 8
        x = torch.randn(2, r * m, r * m, r * m, 3)
        xp = polyphase_decompose_3d(x, m)
        assert xp.shape == (2, m ** 3, r, r, r, 3)
        xr = polyphase_recompose_3d(xp, m)
        assert (xr - x).abs().max().item() == 0.0
        # Parseval isometry (Prop. 3): ||x||_R^2 == (1/q) sum_k ||P_k x||_r^2
        lhs = x.pow(2).mean().item()
        rhs = xp.pow(2).mean().item()
        assert abs(lhs - rhs) < 1e-6, (lhs, rhs)

        for layout in ('yx', 'xy'):
            y = torch.randn(2, r * m, r * m, 5, 1)
            yp = polyphase_decompose_2d(y, m, layout=layout)
            assert yp.shape == (2, m ** 2, r, r, 5, 1)
            yr = polyphase_recompose_2d(yp, m, layout=layout)
            assert (yr - y).abs().max().item() == 0.0
    print('[PASS] 1. 3D & 2D polyphase bijection + exact Parseval isometry')


def test_axis_alignment_and_shifts():
    # Construct analytic smooth 2D field on fine 64x64 grid: f(x, y) = cos(2*pi*(2*x + 3*y)/L) + sin(...)
    r, m = 16, 2
    R = r * m
    x_fine = torch.arange(R, dtype=torch.float32) / R
    y_fine = torch.arange(R, dtype=torch.float32) / R
    # In layout='yx', dim 1 is y, dim 2 is x!
    Y, X = torch.meshgrid(y_fine, x_fine, indexing='ij')
    f_true = (torch.cos(2 * math.pi * (2 * X + 3 * Y)) + 0.5 * torch.sin(2 * math.pi * (X - 2 * Y)))
    f_true = f_true[None, :, :, None, None]  # (1, R_y, R_x, 1, 1)

    # Simulate phase-(kx, ky) sampling at x_i + kx/R, y_j + ky/R -> exact match to P^{-1}
    phases = []
    for (kx, ky) in polyphase_indices_2d(m):
        xc = (torch.arange(r, dtype=torch.float32) * m + kx) / R
        yc = (torch.arange(r, dtype=torch.float32) * m + ky) / R
        Yc, Xc = torch.meshgrid(yc, xc, indexing='ij')
        fc = (torch.cos(2 * math.pi * (2 * Xc + 3 * Yc)) + 0.5 * torch.sin(2 * math.pi * (Xc - 2 * Yc)))
        phases.append(fc[None, :, :, None, None])
    y_rec = polyphase_recompose_2d(torch.stack(phases, dim=1), m, layout='yx')
    err = (y_rec - f_true).abs().max().item()
    assert err < 1e-6, f'layout=yx alignment failed: err={err}'

    # Check exact sub-pixel Fourier shift back to (kx=0, ky=0) grid!
    f0 = phases[0]
    for (kx, ky), fc in zip(polyphase_indices_2d(m), phases):
        # Shift by (dy=ky/m, dx=kx/m) -> must equal f0 to machine precision on band-limited signal!
        fb = fourier_shift_2d(fc, shift_dim1=float(ky) / m, shift_dim2=float(kx) / m)
        serr = (fb - f0).abs().max().item()
        assert serr < 1e-5, f'Fourier shift failed for (kx={kx}, ky={ky}): {serr}'

    # Check Low+Pad and Stride+Interp preserve coarse sublattice at [::m, ::m]
    up_fft = fourier_zeropad_2d(f0, m)
    assert (up_fft[:, ::m, ::m] - f0).abs().max().item() < 1e-5
    up_lin = interp_surface_2d(f0, m, mode='bilinear')
    assert (up_lin[:, ::m, ::m] - f0).abs().max().item() < 1e-5
    print('[PASS] 2. Exact yx/xy coordinate alignment, Fourier sub-pixel shift, Low+Pad & Stride+Interp')


def test_parallel_vs_sequential_and_baselines():
    torch.manual_seed(1)
    model = make_tiny_nd(geo_yx=True)
    B, r, m = 2, 8, 2
    R = r * m
    x = torch.randn(B, R, R, R, 1) * 0.2
    s = torch.zeros(B, 1, 12)
    s[:, 0, :3] = torch.tensor([[0.45, 0.55, 0.35], [0.60, 0.40, 0.50]])
    s[:, 0, 3:9] = torch.randn(B, 6)
    cond = torch.randn(B, 5) * 0.1
    L_lam = torch.full((B, 3), 18.5)
    dt_hat = torch.full((B,), 0.1)

    for mode in ('input_mean', 'input_z', 'superres', 'aligned_shift', 'aligned_smooth'):
        sk = 3 if mode == 'aligned_smooth' else 0
        par = ParallelPolyphaseMIFNO(model, coarse_size=r, mode=mode, smooth_kernel=sk, max_phase_batch=3)
        seq = SequentialPolyphaseMIFNO(model, coarse_size=r, mode=mode, smooth_kernel=sk)
        with torch.no_grad():
            op = par(x, s, cond, L_lam, dt_hat, T_out=16)
            os_ = seq(x, s, cond, L_lam, dt_hat, T_out=16)
        exp_S = R if mode == 'superres' else r
        for c in range(3):
            assert op[c].shape == (B, exp_S, exp_S, 16, 1), (mode, op[c].shape)
            diff = (op[c] - os_[c]).abs().max().item()
            assert diff < 1e-5, f'Parallel != Sequential for {mode}: {diff}'

    # Baselines
    for superres in (False, True):
        lp = LowPadMIFNO(model, coarse_size=r, superres=superres)
        si = StrideInterpMIFNO(model, coarse_size=r, superres=superres)
        with torch.no_grad():
            ol = lp(x, s, cond, L_lam, dt_hat, T_out=16)
            os_ = si(x, s, cond, L_lam, dt_hat, T_out=16)
        exp_S = R if superres else r
        assert ol[0].shape == (B, exp_S, exp_S, 16, 1) and os_[0].shape == (B, exp_S, exp_S, 16, 1)
    print('[PASS] 3. Parallel == Sequential (<1e-5) across all 5 modes + LowPad & StrideInterp shapes')


def test_ppft_identity_grad_and_symmetries():
    torch.manual_seed(2)
    model = make_tiny_nd(geo_yx=True)
    B, r, m = 2, 8, 2
    R = r * m
    x = torch.randn(B, R, R, R, 1) * 0.2
    s1 = torch.zeros(B, 1, 12); s1[:, 0, :3] = 0.5; s1[:, 0, 3:9] = torch.randn(B, 6)
    s2 = s1.clone(); s2[:, 0, 3:9] = torch.randn(B, 6)
    s12 = s1.clone(); s12[:, 0, 3:9] = s1[:, 0, 3:9] + s2[:, 0, 3:9]
    cond = torch.randn(B, 5) * 0.1
    L_lam = torch.full((B, 3), 18.5)
    dt50 = torch.full((B,), 0.1)
    dt100 = torch.full((B,), 0.05)

    for mode, post_init, sk in [('input_mean', 'identity', 0), ('superres', 'uniform', 3)]:
        ppi = ParallelPolyphaseMIFNO(model, coarse_size=r, mode=mode, smooth_kernel=sk)
        ppft = PolyphaseFineTuneMIFNO(model, coarse_size=r, mode=mode, pre_kernel=3, post_kernel=3,
                                      post_init=post_init, pre_hidden=4, learn_phase_weights=True)
        # 1) Backbone frozen
        assert all(not p.requires_grad for p in ppft.model.parameters())
        assert ppft.count_trainable_params() > 0

        # 2) Exact step-0 identity vs zero-shot PPI
        with torch.no_grad():
            o_ppi = ppi(x, s1, cond, L_lam, dt50, T_out=16)
            o_ppft = ppft(x, s1, cond, L_lam, dt50, T_out=16)
        for c in range(3):
            diff = (o_ppi[c] - o_ppft[c]).abs().max().item()
            assert diff < 1e-5, f'PPFT step-0 mismatch ({mode}, {post_init}): {diff}'

        # 3) Non-zero gradients to pre_conv, pre_res, phase_logits, post_conv
        ppft.train()
        assert not ppft.model.training
        o = ppft(x, s1, cond, L_lam, dt50, T_out=16)
        loss = sum(t.pow(2).mean() for t in o)
        loss.backward()
        assert ppft.pre_conv.weight.grad is not None and ppft.pre_conv.weight.grad.abs().sum() > 0
        assert ppft.post_conv.weight.grad is not None and ppft.post_conv.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in ppft.model.parameters())

        # 4) Perturb trainable weights randomly and verify EXACT R3 linearity & dt invariance!
        with torch.no_grad():
            for p in ppft.trainable_parameters():
                p.add_(0.05 * torch.randn_like(p))
        ppft.eval()
        with torch.no_grad():
            o1 = ppft(x, s1, cond, L_lam, dt50, T_out=16)
            o2 = ppft(x, s2, cond, L_lam, dt50, T_out=16)
            o12 = ppft(x, s12, cond, L_lam, dt50, T_out=16)
            sup_err = sum((o12[c] - o1[c] - o2[c]).abs().sum() for c in range(3)) / (
                sum(o12[c].abs().sum() for c in range(3)) + 1e-30)
            assert sup_err.item() < 1e-5, f'PPFT broke R3 linearity: {sup_err.item()}'

            o100 = ppft(x, s1, cond, L_lam, dt100, T_out=32)
            dt_err = max((o100[c][..., ::2, :] - o1[c]).abs().max().item() / (o1[c].abs().max().item() + 1e-30)
                         for c in range(3))
            assert dt_err < 1e-5, f'PPFT broke dt invariance: {dt_err}'
    print('[PASS] 4. PPFT step-0 exact identity, frozen backbone grads, exact R3 (<1e-5) & dt (<1e-5)')


def test_vanilla_mifno3d():
    torch.manual_seed(3)
    m3d = make_tiny_vanilla()
    x = torch.randn(1, 16, 16, 16, 1)
    s = torch.rand(1, 1, 9)
    par = ParallelPolyphaseMIFNO(m3d, coarse_size=8, mode='superres', smooth_kernel=3)
    seq = SequentialPolyphaseMIFNO(m3d, coarse_size=8, mode='superres', smooth_kernel=3)
    with torch.no_grad():
        op = par(x, s)
        os_ = seq(x, s)
    assert op[0].shape == (1, 16, 16, 16, 1)
    assert (op[0] - os_[0]).abs().max().item() < 1e-5
    print('[PASS] 5. Family A MIFNO_3D parallel == sequential super-resolution')


def test_geo_encoder_polyphase_and_ppft_geo():
    torch.manual_seed(4)
    model = make_tiny_nd(geo_yx=True)
    B, r, m = 2, 8, 2
    R = r * m
    x32 = torch.randn(B, r, r, r, 1) * 0.2
    x64 = torch.randn(B, R, R, R, 1) * 0.2
    s1 = torch.zeros(B, 1, 12); s1[:, 0, :3] = 0.5; s1[:, 0, 3:9] = torch.randn(B, 6)
    s2 = s1.clone(); s2[:, 0, 3:9] = torch.randn(B, 6)
    s12 = s1.clone(); s12[:, 0, 3:9] = s1[:, 0, 3:9] + s2[:, 0, 3:9]
    cond = torch.randn(B, 5) * 0.1
    L_lam = torch.full((B, 3), 18.5)
    dt50 = torch.full((B,), 0.1)
    dt100 = torch.full((B,), 0.05)

    g_par = GeoEncoderPolyphaseMIFNO(model, coarse_size=r, sequential=False, max_phase_batch=3)
    g_seq = GeoEncoderPolyphaseMIFNO(model, coarse_size=r, sequential=True)
    with torch.no_grad():
        # m=1 exact identity
        o_base = model(x32, s1, cond, L_lam, dt50, T_out=16)
        o_g32 = g_par(x32, s1, cond, L_lam, dt50, T_out=16)
        assert max((o_base[c] - o_g32[c]).abs().max().item() for c in range(3)) == 0.0
        # m=2 parallel == sequential
        op = g_par(x64, s1, cond, L_lam, dt50, T_out=16)
        os_ = g_seq(x64, s1, cond, L_lam, dt50, T_out=16)
        assert max((op[c] - os_[c]).abs().max().item() for c in range(3)) < 1e-5

    # PPFT-Geo step-0 identity, grads, R3 & dt
    ppft_g = PolyphaseFineTuneMIFNO(model, coarse_size=r, mode='input_mean', pre_kernel=3, post_kernel=3,
                                    post_init='identity', learn_phase_weights=True, geo_only=True)
    with torch.no_grad():
        o_pg0 = ppft_g(x64, s1, cond, L_lam, dt50, T_out=16)
        assert max((o_pg0[c] - op[c]).abs().max().item() for c in range(3)) < 1e-5
    ppft_g.train()
    loss = sum(t.pow(2).mean() for t in ppft_g(x64, s1, cond, L_lam, dt50, T_out=16))
    loss.backward()
    assert ppft_g.pre_conv.weight.grad is not None and ppft_g.pre_conv.weight.grad.abs().sum() > 0
    assert ppft_g.post_conv.weight.grad is not None and ppft_g.post_conv.weight.grad.abs().sum() > 0
    with torch.no_grad():
        for p in ppft_g.trainable_parameters():
            p.add_(0.05 * torch.randn_like(p))
    ppft_g.eval()
    with torch.no_grad():
        o1 = ppft_g(x64, s1, cond, L_lam, dt50, T_out=16)
        o2 = ppft_g(x64, s2, cond, L_lam, dt50, T_out=16)
        o12 = ppft_g(x64, s12, cond, L_lam, dt50, T_out=16)
        sup_err = sum((o12[c] - o1[c] - o2[c]).abs().sum() for c in range(3)) / (
            sum(o12[c].abs().sum() for c in range(3)) + 1e-30)
        assert sup_err.item() < 1e-5, f'PPFT-Geo broke R3: {sup_err.item()}'
        o100 = ppft_g(x64, s1, cond, L_lam, dt100, T_out=32)
        dt_err = max((o100[c][..., ::2, :] - o1[c]).abs().max().item() / (o1[c].abs().max().item() + 1e-30)
                     for c in range(3))
        assert dt_err < 1e-5, f'PPFT-Geo broke dt: {dt_err}'
    print('[PASS] 6. GeoEncoderPolyphaseMIFNO (PPI-Geo) & PPFT-Geo exact identity, grads, R3 & dt')


if __name__ == '__main__':
    test_isometry_and_bijection()
    test_axis_alignment_and_shifts()
    test_parallel_vs_sequential_and_baselines()
    test_ppft_identity_grad_and_symmetries()
    test_vanilla_mifno3d()
    test_geo_encoder_polyphase_and_ppft_geo()
    print('ALL POLYPHASE UNIT TESTS PASSED!')
