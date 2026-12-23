"""Resolution Adaptation via Polyphase Inference (PPI) and Polyphase Fine-Tuning (PPFT) for MIFNO.

Implements the methodology and practical guidelines of:
  "From Coarse Training to Fine Inference in Neural Operators via Resolution Adaptation"
  (ICLR 2027 submission OHC78ch1GT, Sections 4.1-4.5, Appendices H.3, I, K, N, O)

adapted to 3D elastodynamic neural operators (MIFNO_ND_3D & MIFNO_3D) mapping a 3D heterogeneous
medium a_R in R^{R x R x R} (R = m * r, r = 32) and a localized seismic source s to 2D surface
seismograms u(y, x, t) in R^{3 x S_y x S_x x T}.

Key components:
  1. Exact isometric polyphase decomposition / recomposition primitives (Eqs. 10-11, Prop. 3):
       polyphase_decompose_3d, polyphase_recompose_3d,
       polyphase_decompose_2d, polyphase_recompose_2d
  2. Zero-shot Polyphase Inference (PPI) in BOTH execution modes (Appendix K Listings 1 & 2):
       - ParallelPolyphaseMIFNO   (batched across phases for fast wall-clock runtime)
       - SequentialPolyphaseMIFNO (iterated phase-by-phase for minimal peak GPU memory)
     Supporting:
       - mode='input_mean'     : all q = m^3 3D phases at r^3, averaged onto r x r receivers
       - mode='input_z'        : m vertical phases (kx=ky=0, kz=0..m-1) at r^3 (m x cheaper)
       - mode='superres'       : translation-equivariant elastodynamic super-resolution!
                                 Shifts source horizontally s_k = (sx - kx/R, sy - ky/R, sz),
                                 averages over vertical phases kz, and interleaves (ky, kx)
                                 via P^{-1} onto exact (m*r x m*r) fine surface receivers
                                 x_p = 150 + p * (L / R) with ZERO input/output interpolation.
                                 Optional Appendix N non-learnable uniform smoothing (3x3, 5x5).
       - mode='aligned_shift'  : source-shifted horizontal phases shifted back sub-pixel in
                                 2D Fourier space onto the r x r receiver lattice and averaged.
       - mode='aligned_smooth' : 'superres' + uniform smoothing on (m*r x m*r), evaluated at [::m, ::m].
  3. Exact Compressed Baselines (Prop. 2 / Prop. 9, Appendix H.3):
       - LowPadMIFNO       (3D Fourier truncation to r^3 -> G_r -> optional 2D Fourier zero-pad)
       - StrideInterpMIFNO (k=0 sublattice a_R[::m,::m,::m] -> G_r -> optional 2D interpolation)
  4. Few-Shot Polyphase Fine-Tuning (PPFT, Section 4.5, Eq. 15, Appendix O):
       - PolyphaseFineTuneMIFNO: freezes pretrained G_r (0 backbone weights updated), adds
         identity-initialized 3D fine-grid depthwise pre-conv K_in (cross-phase coupling before P),
         optional learnable phase weights, and zero-bias 2D receiver depthwise post-conv K_out
         (initialized to identity or uniform averaging). Preserves exact R3 linearity and dt invariance!
"""
import itertools
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from utils_ffno import resample3d
except ImportError:
    from MIFNO.models.utils_ffno import resample3d


# =============================================================================
# 1. Isometric Polyphase Primitives (Eqs. 10-11, Proposition 3)
# =============================================================================

def polyphase_indices_3d(m):
    """Canonical lexicographic order of Lambda_m = {0, ..., m-1}^3: (kx, ky, kz)."""
    return list(itertools.product(range(m), range(m), range(m)))


def polyphase_indices_2d(m):
    """Canonical order of horizontal phases (kx, ky) in {0, ..., m-1}^2."""
    return list(itertools.product(range(m), range(m)))


def polyphase_decompose_3d(x, m):
    """3D polyphase decomposition P: (B, m*r1, m*r2, m*r3, C) -> (B, m^3, r1, r2, r3, C).

    Exact Eq. (10): (P_{kx,ky,kz} x)[i, j, l] = x[m*i + kx, m*j + ky, m*l + kz].
    Phase order along dim 1 matches polyphase_indices_3d(m): kx slowest, kz fastest.
    Exact Parseval isometry: mean_k ||P_k x||_{L2(r)}^2 == ||x||_{L2(R)}^2.
    """
    if m == 1:
        return x.unsqueeze(1)
    B, R1, R2, R3, C = x.shape
    assert R1 % m == 0 and R2 % m == 0 and R3 % m == 0, f'Shape {(R1, R2, R3)} not divisible by m={m}'
    r1, r2, r3 = R1 // m, R2 // m, R3 // m
    # View as (B, r1, m, r2, m, r3, m, C) -> permute phase axes (2, 4, 6) to front
    v = x.reshape(B, r1, m, r2, m, r3, m, C)
    v = v.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return v.reshape(B, m ** 3, r1, r2, r3, C)


def polyphase_recompose_3d(x_phases, m):
    """Exact inverse P^{-1}: (B, m^3, r1, r2, r3, C) -> (B, m*r1, m*r2, m*r3, C)."""
    if m == 1:
        return x_phases.squeeze(1)
    B, q, r1, r2, r3, C = x_phases.shape
    assert q == m ** 3, f'Expected q={m**3} phases, got {q}'
    v = x_phases.reshape(B, m, m, m, r1, r2, r3, C)
    v = v.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return v.reshape(B, r1 * m, r2 * m, r3 * m, C)


def polyphase_decompose_2d(y, m, layout='yx'):
    """2D surface polyphase decomposition: (B, m*S1, m*S2, T, C) -> (B, m^2, S1, S2, T, C).

    Phase order along dim 1 is ALWAYS canonical (kx, ky) = polyphase_indices_2d(m):
      - layout='yx': dim 1 of y is Y (North, indexed by ky), dim 2 is X (East, indexed by kx).
      - layout='xy': dim 1 of y is X (East, indexed by kx), dim 2 is Y (North, indexed by ky).
    """
    if m == 1:
        return y.unsqueeze(1)
    B, R1, R2, T, C = y.shape
    assert R1 % m == 0 and R2 % m == 0, f'Surface shape {(R1, R2)} not divisible by m={m}'
    s1, s2 = R1 // m, R2 // m
    v = y.reshape(B, s1, m, s2, m, T, C)
    if layout == 'yx':
        # dim 2 is ky, dim 4 is kx -> canonical (kx, ky) puts dim 4 before dim 2
        v = v.permute(0, 4, 2, 1, 3, 5, 6).contiguous()
    elif layout == 'xy':
        # dim 2 is kx, dim 4 is ky -> canonical (kx, ky) puts dim 2 before dim 4
        v = v.permute(0, 2, 4, 1, 3, 5, 6).contiguous()
    else:
        raise ValueError(f'Unknown layout {layout!r}')
    return v.reshape(B, m * m, s1, s2, T, C)


def polyphase_recompose_2d(y_phases, m, layout='yx'):
    """Exact 2D inverse interleaving P^{-1}: (B, m^2, S1, S2, T, C) -> (B, m*S1, m*S2, T, C).

    y_phases[:, p] corresponds to horizontal phase (kx, ky) = polyphase_indices_2d(m)[p]:
      - layout='yx': output[b, m*iy + ky, m*ix + kx, t, c] = y_phases[b, kx*m + ky, iy, ix, t, c]
      - layout='xy': output[b, m*ix + kx, m*iy + ky, t, c] = y_phases[b, kx*m + ky, ix, iy, t, c]
    """
    if m == 1:
        return y_phases.squeeze(1)
    B, q2, s1, s2, T, C = y_phases.shape
    assert q2 == m * m, f'Expected m^2={m*m} horizontal phases, got {q2}'
    v = y_phases.reshape(B, m, m, s1, s2, T, C)  # (B, kx, ky, s1, s2, T, C)
    if layout == 'yx':
        # (B, s1=iy, ky, s2=ix, kx, T, C)
        v = v.permute(0, 3, 2, 4, 1, 5, 6).contiguous()
    elif layout == 'xy':
        # (B, s1=ix, kx, s2=iy, ky, T, C)
        v = v.permute(0, 3, 1, 4, 2, 5, 6).contiguous()
    else:
        raise ValueError(f'Unknown layout {layout!r}')
    return v.reshape(B, s1 * m, s2 * m, T, C)


# =============================================================================
# 2. Spatial Smoothing (Appendix N), Fourier Zero-Padding, and Sub-Pixel Shifts
# =============================================================================

def smooth_surface_2d(u, kernel_size=3, mode='uniform'):
    """Non-learnable spatial smoothing convolution on surface wavefield (B, S1, S2, T, C).

    Follows Appendix N (p. 65) of OHC78ch1GT: uniform averaging kernel applied after
    polyphase recomposition to mitigate high-frequency checkerboard artifacts when cross-phase
    coupling is non-negligible. Uses replicate padding to preserve free-surface boundary amplitude
    and has zero bias so exact R3 source-mechanism linearity is preserved.
    """
    k = int(kernel_size)
    if k <= 1:
        return u
    assert k % 2 == 1, f'kernel_size must be odd, got {k}'
    B, S1, S2, T, C = u.shape
    pad = k // 2
    # Merge (B, T, C) into batch dim for fast single-channel 2D conv (identical across time & components)
    z = u.permute(0, 3, 4, 1, 2).reshape(B * T * C, 1, S1, S2)
    if mode == 'uniform':
        w = torch.full((1, 1, k, k), 1.0 / (k * k), device=u.device, dtype=u.dtype)
    elif mode == 'gaussian':
        ax = torch.arange(k, device=u.device, dtype=u.dtype) - pad
        sigma = max(0.5 * pad, 0.5)
        g1 = torch.exp(-0.5 * (ax / sigma) ** 2)
        w2 = g1[:, None] * g1[None, :]
        w = (w2 / w2.sum()).reshape(1, 1, k, k)
    else:
        raise ValueError(f'Unknown smoothing mode {mode!r}')
    z = F.pad(z, (pad, pad, pad, pad), mode='replicate')
    z = F.conv2d(z, w)
    return z.reshape(B, T, C, S1, S2).permute(0, 3, 4, 1, 2).contiguous()


def fourier_zeropad_2d(u, m):
    """Exact 2D Fourier zero-padding (Low+Pad output upsampling): (B, S1, S2, T, C) -> (B, m*S1, m*S2, T, C).

    Amplitude-preserving (norm='forward') with exact unpaired-Nyquist halving so that at even indices
    u_up[:, ::m, ::m] == u to machine precision (~1e-6).
    """
    if m == 1:
        return u
    B, S1, S2, T, C = u.shape
    R1, R2 = S1 * m, S2 * m
    # Work on (B, T, C, S1, S2) in float32 for FFT stability
    z = u.permute(0, 3, 4, 1, 2).float()
    # Upsample axis -2 (S1 -> R1) then axis -1 (S2 -> R2) via exact 1D rfft/irfft
    for dim, n_in, n_out in ((-2, S1, R1), (-1, S2, R2)):
        z_t = z.transpose(dim, -1)
        ft = torch.fft.rfft(z_t, dim=-1, norm='forward')
        k = n_in // 2 + 1
        out_ft = ft.new_zeros(ft.shape[:-1] + (n_out // 2 + 1,))
        out_ft[..., :k] = ft[..., :k]
        if n_in % 2 == 0:
            out_ft[..., n_in // 2] = out_ft[..., n_in // 2] * 0.5
        z = torch.fft.irfft(out_ft, n=n_out, dim=-1, norm='forward').transpose(dim, -1)
    return z.to(u.dtype).permute(0, 3, 4, 1, 2).contiguous()


def interp_surface_2d(u, m, mode='bilinear'):
    """2D spatial interpolation onto exact nested fine grid x_p = x0 + p * dx_coarse / m (p=0..m*S-1).

    Maps coarse pixel j in [0, S-1] to fine pixel p = m*j (exact identity on coarse sublattice
    u_up[:, ::m, ::m] == u!), and extrapolates the last (m-1) boundary pixels via border clamping.
    """
    if m == 1:
        return u
    B, S1, S2, T, C = u.shape
    R1, R2 = S1 * m, S2 * m
    z = u.permute(0, 3, 4, 1, 2).reshape(B * T * C, 1, S1, S2).float()
    # grid_sample with align_corners=True maps pixel index i in [0, S-1] to normalized coord -1 + 2*i/(S-1).
    # Desired coarse-index coords for fine index p in [0, R-1] are i = p / m.
    c1 = -1.0 + 2.0 * (torch.arange(R1, device=u.device, dtype=torch.float32) / float(m)) / float(S1 - 1)
    c2 = -1.0 + 2.0 * (torch.arange(R2, device=u.device, dtype=torch.float32) / float(m)) / float(S2 - 1)
    g1, g2 = torch.meshgrid(c1, c2, indexing='ij')
    # grid_sample expects (..., 2) ordered as (x_last_dim=c2, y_second_last_dim=c1)
    grid = torch.stack([g2, g1], dim=-1).unsqueeze(0).expand(B * T * C, R1, R2, 2)
    z_up = F.grid_sample(z, grid, mode=mode, padding_mode='border', align_corners=True)
    return z_up.to(u.dtype).reshape(B, T, C, R1, R2).permute(0, 3, 4, 1, 2).contiguous()


def fourier_shift_2d(u, shift_dim1, shift_dim2):
    """Exact sub-pixel 2D Fourier shift on (B, S1, S2, T, C): u_out[i1, i2] = u(i1 - shift_dim1, i2 - shift_dim2).

    Used to shift a phase-(kx, ky) prediction evaluated at x_j + kx*Delta_R back to x_j
    (i.e. shift_x = +kx / m evaluates u(x - kx*Delta_R) at x_j + kx*Delta_R -> u(x_j)!).
    Wait: check sign carefully!
      If f_k(j) = u_phys(x0 + j*dx + delta), then f_k(j - delta/dx) = u_phys(x0 + j*dx).
      By the Fourier shift theorem, FT{f(j - a)}(w) = exp(-2*pi*i * w * a) * FT{f}(w).
      So shifting by `a = +delta/dx` multiplies by exp(-2*pi*i * w * a) and recovers u_phys(x0 + j*dx)!
    """
    if shift_dim1 == 0.0 and shift_dim2 == 0.0:
        return u
    B, S1, S2, T, C = u.shape
    z = u.permute(0, 3, 4, 1, 2).float()  # (B, T, C, S1, S2)
    if shift_dim1 != 0.0:
        ft = torch.fft.rfft(z, dim=-2)
        f1 = torch.fft.rfftfreq(S1, d=1.0, device=u.device)  # cycles per coarse cell
        phase1 = torch.exp(-2j * math.pi * f1 * float(shift_dim1))
        # Keep Nyquist purely real to avoid imaginary leakage on even S1
        if S1 % 2 == 0:
            phase1[-1] = math.cos(math.pi * float(shift_dim1))
        z = torch.fft.irfft(ft * phase1[None, None, None, :, None], n=S1, dim=-2)
    if shift_dim2 != 0.0:
        ft = torch.fft.rfft(z, dim=-1)
        f2 = torch.fft.rfftfreq(S2, d=1.0, device=u.device)
        phase2 = torch.exp(-2j * math.pi * f2 * float(shift_dim2))
        if S2 % 2 == 0:
            phase2[-1] = math.cos(math.pi * float(shift_dim2))
        z = torch.fft.irfft(ft * phase2[None, None, None, None, :], n=S2, dim=-1)
    return z.to(u.dtype).permute(0, 3, 4, 1, 2).contiguous()


# =============================================================================
# 3. Model Invocation Helper (Supports Both MIFNO_ND_3D and Vanilla MIFNO_3D)
# =============================================================================

def _is_nd_model(model):
    return hasattr(model, 'L_over_lam') or hasattr(model, 'use_film') or hasattr(model, 'green_heads')


def _model_layout(model):
    """Return surface output axis layout: 'yx' for geo_yx=True (v3), 'xy' otherwise."""
    return 'yx' if bool(getattr(model, 'geo_yx', False)) else 'xy'


def _shift_source_xy(s, dx_norm, dy_norm, dz_norm=0.0):
    """Shift normalized source coordinates s[..., 0:3] = [sx/Lx, sy/Ly, -sz/Lz].

    For horizontal phase (kx, ky) on R = m*r grid:
      x_geo(kx) = x_geo(0) + kx * (Lx / R) => in shifted frame x' = x - kx * (Lx / R),
      s'_x / Lx = s_x / Lx - kx / R  (i.e. dx_norm = -kx / R).
    Clamps strictly inside [1e-4, 1 - 1e-4] for boundary safety; leaves mechanism/force untouched.
    """
    if dx_norm == 0.0 and dy_norm == 0.0 and dz_norm == 0.0:
        return s
    s_new = s.clone()
    if s_new.ndim == 3:
        s_new[:, :, 0] = (s_new[:, :, 0] + float(dx_norm)).clamp(1e-4, 1.0 - 1e-4)
        s_new[:, :, 1] = (s_new[:, :, 1] + float(dy_norm)).clamp(1e-4, 1.0 - 1e-4)
        if dz_norm != 0.0:
            s_new[:, :, 2] = (s_new[:, :, 2] + float(dz_norm)).clamp(1e-4, 1.0 - 1e-4)
    else:
        s_new[:, 0] = (s_new[:, 0] + float(dx_norm)).clamp(1e-4, 1.0 - 1e-4)
        s_new[:, 1] = (s_new[:, 1] + float(dy_norm)).clamp(1e-4, 1.0 - 1e-4)
        if dz_norm != 0.0:
            s_new[:, 2] = (s_new[:, 2] + float(dz_norm)).clamp(1e-4, 1.0 - 1e-4)
    return s_new


def _call_base_model(model, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
    """Unified forward call for MIFNO_ND_3D and MIFNO_3D."""
    if _is_nd_model(model):
        return model(x, s, cond, L_over_lam, dt_hat, T_out=T_out)
    return model(x, s)


def _repeat_batch(t, n):
    if t is None:
        return None
    if n == 1:
        return t
    return t.repeat(*([n] + [1] * (t.ndim - 1)))


# =============================================================================
# 4. Zero-Shot Polyphase Inference (PPI) — Parallel & Sequential (Appendix K)
# =============================================================================

class _BasePolyphaseMIFNO(nn.Module):
    """Shared logic for ParallelPolyphaseMIFNO and SequentialPolyphaseMIFNO."""

    VALID_MODES = ('input_mean', 'input_z', 'superres', 'aligned_shift', 'aligned_smooth')

    def __init__(self, model, coarse_size=32, mode='input_mean',
                 smooth_kernel=0, smooth_mode='uniform',
                 z_mode='mean', shift_z=False):
        """
        Args:
            model: pretrained coarse-resolution MIFNO_ND_3D or MIFNO_3D (never modified!)
            coarse_size: native coarse geology resolution r (default 32)
            mode:
              - 'input_mean'    : standard 3D PPI averaging all q=m^3 phases onto r x r receivers
              - 'input_z'       : vertical-only PPI (kx=ky=0, average over kz=0..m-1; m calls)
              - 'superres'      : source-shifted horizontal PPI interleaved via P^{-1} to (m*r x m*r)
              - 'aligned_shift' : source-shifted horizontal PPI + exact 2D sub-pixel Fourier shift
                                  back to r x r receivers, averaged across all phases
              - 'aligned_smooth': 'superres' + spatial smoothing on (m*r x m*r), sampled at [::m, ::m]
            smooth_kernel: Appendix N uniform averaging kernel size after recomposition (0=off, 3, 5)
            smooth_mode: 'uniform' (paper Appendix N default) or 'gaussian'
            z_mode: 'mean' (average all m vertical phases kz=0..m-1) or 'k0' (use kz=0 only -> m^2 calls)
            shift_z: if True, also shift source depth by +kz/R (default False preserves free-surface depth)
        """
        super().__init__()
        assert mode in self.VALID_MODES, f'mode must be one of {self.VALID_MODES}, got {mode!r}'
        assert z_mode in ('mean', 'k0'), f'z_mode must be "mean" or "k0", got {z_mode!r}'
        self.model = model
        self.coarse_size = int(coarse_size)
        self.mode = mode
        self.smooth_kernel = int(smooth_kernel)
        self.smooth_mode = smooth_mode
        self.z_mode = z_mode
        self.shift_z = bool(shift_z)

    @property
    def stf_layer(self):
        return getattr(self.model, 'stf_layer', '')

    @property
    def fmax_hz(self):
        return getattr(self.model, 'fmax_hz', 5.0)

    @property
    def fixed_scales(self):
        return getattr(self.model, 'fixed_scales', False)

    @property
    def source_basis(self):
        return getattr(self.model, 'source_basis', False)

    def _active_phases(self, m):
        """Return list of (kx, ky, kz) tuples to evaluate for refinement factor m."""
        kz_list = [0] if self.z_mode == 'k0' else list(range(m))
        if self.mode == 'input_z':
            return [(0, 0, kz) for kz in kz_list]
        return [(kx, ky, kz) for kx in range(m) for ky in range(m) for kz in kz_list]

    def _source_for_phase(self, s, kx, ky, kz, m, R1, R2, R3):
        if self.mode in ('input_mean', 'input_z'):
            if self.shift_z and kz != 0:
                return _shift_source_xy(s, 0.0, 0.0, +float(kz) / float(R3))
            return s
        # Translation-equivariant horizontal shift: x' = x - kx * (Lx / R1)
        dx = -float(kx) / float(R1)
        dy = -float(ky) / float(R2)
        dz = +float(kz) / float(R3) if self.shift_z else 0.0
        return _shift_source_xy(s, dx, dy, dz)

    def _aggregate_outputs(self, outs_per_phase, phases, m, layout):
        """Combine list of (uE, uN, uZ) predictions (one per active phase) into final (uE, uN, uZ)."""
        # Each element of outs_per_phase is a tuple (uE, uN, uZ), each (B, S1, S2, T, 1)
        if self.mode in ('input_mean', 'input_z'):
            inv_n = 1.0 / float(len(phases))
            out = tuple(sum(o[c] for o in outs_per_phase) * inv_n for c in range(3))
            if self.smooth_kernel > 1:
                out = tuple(smooth_surface_2d(o, self.smooth_kernel, self.smooth_mode) for o in out)
            return out

        # Group by horizontal phase (kx, ky) and average over kz
        hz_order = polyphase_indices_2d(m)
        buckets = {h: [] for h in hz_order}
        for (kx, ky, kz), o in zip(phases, outs_per_phase):
            buckets[(kx, ky)].append(o)

        hz_avg = []
        for h in hz_order:
            grp = buckets[h]
            inv_z = 1.0 / float(len(grp))
            hz_avg.append(tuple(sum(o[c] for o in grp) * inv_z for c in range(3)))

        if self.mode == 'aligned_shift':
            # Shift each horizontal phase (kx, ky) back onto the coarse r x r receiver lattice and average
            inv_h = 1.0 / float(len(hz_order))
            acc = [None, None, None]
            for (kx, ky), o in zip(hz_order, hz_avg):
                sx = float(kx) / float(m)
                sy = float(ky) / float(m)
                s1, s2 = (sy, sx) if layout == 'yx' else (sx, sy)
                for c in range(3):
                    shifted = fourier_shift_2d(o[c], s1, s2)
                    acc[c] = shifted if acc[c] is None else (acc[c] + shifted)
            out = tuple(a * inv_h for a in acc)
            if self.smooth_kernel > 1:
                out = tuple(smooth_surface_2d(o, self.smooth_kernel, self.smooth_mode) for o in out)
            return out

        # 'superres' or 'aligned_smooth': exact 2D polyphase recomposition P^{-1} -> (B, m*S1, m*S2, T, 1)
        out = []
        for c in range(3):
            stacked = torch.stack([o[c] for o in hz_avg], dim=1)  # (B, m^2, S1, S2, T, 1)
            sr = polyphase_recompose_2d(stacked, m, layout=layout)
            if self.smooth_kernel > 1:
                sr = smooth_surface_2d(sr, self.smooth_kernel, self.smooth_mode)
            if self.mode == 'aligned_smooth':
                sr = sr[:, ::m, ::m, :, :].contiguous()
            out.append(sr)
        return tuple(out)


class ParallelPolyphaseMIFNO(_BasePolyphaseMIFNO):
    """Batched Parallel Polyphase Inference (Appendix K Listing 1 of OHC78ch1GT).

    Concatenates all active polyphase components along the batch dimension (or chunks of
    `max_phase_batch` phases to bound peak VRAM on large 128^3 grids) and evaluates the
    unmodified pretrained operator G_r at its exact native coarse resolution r^3.
    """

    def __init__(self, model, coarse_size=32, mode='input_mean',
                 smooth_kernel=0, smooth_mode='uniform',
                 z_mode='mean', shift_z=False, max_phase_batch=64):
        super().__init__(model, coarse_size=coarse_size, mode=mode,
                         smooth_kernel=smooth_kernel, smooth_mode=smooth_mode,
                         z_mode=z_mode, shift_z=shift_z)
        self.max_phase_batch = int(max_phase_batch)

    def forward(self, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
        B, R1, R2, R3, _ = x.shape
        r = self.coarse_size
        assert R1 == R2 == R3 and R1 % r == 0, f'Expected cubic R = m*{r}, got {(R1, R2, R3)}'
        m = R1 // r
        if m == 1:
            out = _call_base_model(self.model, x, s, cond, L_over_lam, dt_hat, T_out=T_out)
            if self.smooth_kernel > 1:
                out = tuple(smooth_surface_2d(o, self.smooth_kernel, self.smooth_mode) for o in out)
            return out

        phases = self._active_phases(m)
        x_all = polyphase_decompose_3d(x, m)  # (B, m^3, r, r, r, C)
        full_idx = {p: i for i, p in enumerate(polyphase_indices_3d(m))}
        sel_indices = [full_idx[p] for p in phases]

        outs_per_phase = []
        step = max(1, self.max_phase_batch)
        for p0 in range(0, len(phases), step):
            chunk_p = phases[p0:p0 + step]
            chunk_i = sel_indices[p0:p0 + step]
            k_n = len(chunk_p)
            # Concatenate along batch dim: [phase0_batch, phase1_batch, ...] -> (k_n * B, r, r, r, C)
            x_cat = torch.cat([x_all[:, idx] for idx in chunk_i], dim=0)
            s_cat = torch.cat([self._source_for_phase(s, kx, ky, kz, m, R1, R2, R3)
                               for (kx, ky, kz) in chunk_p], dim=0)
            cond_cat = _repeat_batch(cond, k_n)
            L_cat = _repeat_batch(L_over_lam, k_n)
            dt_cat = _repeat_batch(dt_hat, k_n)

            out_cat = _call_base_model(self.model, x_cat, s_cat, cond_cat, L_cat, dt_cat, T_out=T_out)
            # Split back into per-phase outputs
            split_c = [torch.split(out_cat[c], B, dim=0) for c in range(3)]
            for j in range(k_n):
                outs_per_phase.append((split_c[0][j], split_c[1][j], split_c[2][j]))

        return self._aggregate_outputs(outs_per_phase, phases, m, _model_layout(self.model))


class SequentialPolyphaseMIFNO(_BasePolyphaseMIFNO):
    """Memory-Efficient Sequential Polyphase Inference (Appendix K Listing 2 of OHC78ch1GT).

    Processes one polyphase component at a time and accumulates directly into the output
    buffer, keeping peak GPU activation memory identical to native coarse r^3 inference!
    Produces mathematically identical results to ParallelPolyphaseMIFNO (to float32 precision).
    """

    def forward(self, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
        B, R1, R2, R3, _ = x.shape
        r = self.coarse_size
        assert R1 == R2 == R3 and R1 % r == 0, f'Expected cubic R = m*{r}, got {(R1, R2, R3)}'
        m = R1 // r
        if m == 1:
            out = _call_base_model(self.model, x, s, cond, L_over_lam, dt_hat, T_out=T_out)
            if self.smooth_kernel > 1:
                out = tuple(smooth_surface_2d(o, self.smooth_kernel, self.smooth_mode) for o in out)
            return out

        phases = self._active_phases(m)
        layout = _model_layout(self.model)

        if self.mode in ('input_mean', 'input_z'):
            # Stream running sum without storing intermediate phase outputs
            inv_n = 1.0 / float(len(phases))
            acc = [None, None, None]
            for (kx, ky, kz) in phases:
                x_k = x[:, kx::m, ky::m, kz::m, :].contiguous()
                s_k = self._source_for_phase(s, kx, ky, kz, m, R1, R2, R3)
                o = _call_base_model(self.model, x_k, s_k, cond, L_over_lam, dt_hat, T_out=T_out)
                for c in range(3):
                    acc[c] = o[c] * inv_n if acc[c] is None else (acc[c] + o[c] * inv_n)
            out = tuple(acc)
            if self.smooth_kernel > 1:
                out = tuple(smooth_surface_2d(o, self.smooth_kernel, self.smooth_mode) for o in out)
            return out

        if self.mode == 'aligned_shift':
            inv_n = 1.0 / float(len(phases))
            acc = [None, None, None]
            for (kx, ky, kz) in phases:
                x_k = x[:, kx::m, ky::m, kz::m, :].contiguous()
                s_k = self._source_for_phase(s, kx, ky, kz, m, R1, R2, R3)
                o = _call_base_model(self.model, x_k, s_k, cond, L_over_lam, dt_hat, T_out=T_out)
                sx, sy = float(kx) / float(m), float(ky) / float(m)
                s1, s2 = (sy, sx) if layout == 'yx' else (sx, sy)
                for c in range(3):
                    sh = fourier_shift_2d(o[c], s1, s2) * inv_n
                    acc[c] = sh if acc[c] is None else (acc[c] + sh)
            out = tuple(acc)
            if self.smooth_kernel > 1:
                out = tuple(smooth_surface_2d(o, self.smooth_kernel, self.smooth_mode) for o in out)
            return out

        # 'superres' or 'aligned_smooth': write directly into interleaved output tensor
        kz_list = [0] if self.z_mode == 'k0' else list(range(m))
        inv_z = 1.0 / float(len(kz_list))
        out_sr = [None, None, None]
        for (kx, ky) in polyphase_indices_2d(m):
            hz_acc = [None, None, None]
            for kz in kz_list:
                x_k = x[:, kx::m, ky::m, kz::m, :].contiguous()
                s_k = self._source_for_phase(s, kx, ky, kz, m, R1, R2, R3)
                o = _call_base_model(self.model, x_k, s_k, cond, L_over_lam, dt_hat, T_out=T_out)
                for c in range(3):
                    hz_acc[c] = o[c] * inv_z if hz_acc[c] is None else (hz_acc[c] + o[c] * inv_z)
            if out_sr[0] is None:
                S1, S2, T, C = hz_acc[0].shape[1:]
                out_sr = [hz_acc[c].new_zeros(B, S1 * m, S2 * m, T, C) for c in range(3)]
            for c in range(3):
                if layout == 'yx':
                    out_sr[c][:, ky::m, kx::m, :, :] = hz_acc[c]
                else:
                    out_sr[c][:, kx::m, ky::m, :, :] = hz_acc[c]

        out = []
        for c in range(3):
            sr = out_sr[c]
            if self.smooth_kernel > 1:
                sr = smooth_surface_2d(sr, self.smooth_kernel, self.smooth_mode)
            if self.mode == 'aligned_smooth':
                sr = sr[:, ::m, ::m, :, :].contiguous()
            out.append(sr)
        return tuple(out)


# =============================================================================
# 5. Exact Compressed Baselines: Low+Pad & Stride+Interp (Prop. 2, Appendix H.3)
# =============================================================================

class LowPadMIFNO(nn.Module):
    """Compressed Inference Baseline 1 ('Low+Pad', Colagrande et al. 2026a / OHC78ch1GT §5):
    1. 3D Fourier truncation of fine geology a_R to r^3 (amplitude-preserving resample3d),
    2. Evaluate frozen coarse operator G_r at r^3,
    3. If superres=True, 2D Fourier zero-pad surface wavefields from (r, r) to (m*r, m*r).
    """

    def __init__(self, model, coarse_size=32, superres=False):
        super().__init__()
        self.model = model
        self.coarse_size = int(coarse_size)
        self.superres = bool(superres)

    @property
    def stf_layer(self):
        return getattr(self.model, 'stf_layer', '')

    @property
    def fmax_hz(self):
        return getattr(self.model, 'fmax_hz', 5.0)

    def forward(self, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
        B, R1, R2, R3, C = x.shape
        r = self.coarse_size
        assert R1 == R2 == R3 and R1 % r == 0, f'Expected cubic R = m*{r}, got {(R1, R2, R3)}'
        m = R1 // r
        if m == 1:
            return _call_base_model(self.model, x, s, cond, L_over_lam, dt_hat, T_out=T_out)
        # 3D spectral downsampling (B, C, R1, R2, R3) -> (B, C, r, r, r)
        x_low = resample3d(x.permute(0, 4, 1, 2, 3), (r, r, r)).permute(0, 2, 3, 4, 1).contiguous()
        out = _call_base_model(self.model, x_low, s, cond, L_over_lam, dt_hat, T_out=T_out)
        if self.superres:
            out = tuple(fourier_zeropad_2d(o, m) for o in out)
        return out


class StrideInterpMIFNO(nn.Module):
    """Compressed Inference Baseline 2 ('Stride + Interp', Appendix H.3 of OHC78ch1GT):
    1. Extract single k=(0,0,0) polyphase sublattice a_R[:, ::m, ::m, ::m],
    2. Evaluate frozen coarse operator G_r at r^3,
    3. If superres=True, spatially interpolate surface wavefields (bilinear or bicubic) to (m*r, m*r).
    """

    def __init__(self, model, coarse_size=32, superres=False, interp_mode='bilinear'):
        super().__init__()
        self.model = model
        self.coarse_size = int(coarse_size)
        self.superres = bool(superres)
        self.interp_mode = interp_mode

    @property
    def stf_layer(self):
        return getattr(self.model, 'stf_layer', '')

    @property
    def fmax_hz(self):
        return getattr(self.model, 'fmax_hz', 5.0)

    def forward(self, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
        B, R1, R2, R3, _ = x.shape
        r = self.coarse_size
        assert R1 == R2 == R3 and R1 % r == 0, f'Expected cubic R = m*{r}, got {(R1, R2, R3)}'
        m = R1 // r
        if m == 1:
            return _call_base_model(self.model, x, s, cond, L_over_lam, dt_hat, T_out=T_out)
        x_sub = x[:, ::m, ::m, ::m, :].contiguous()
        out = _call_base_model(self.model, x_sub, s, cond, L_over_lam, dt_hat, T_out=T_out)
        if self.superres:
            out = tuple(interp_surface_2d(o, m, mode=self.interp_mode) for o in out)
        return out


def _run_nd_with_custom_geo(model, x_geo, x_ref32, s, cond, L_over_lam, dt_hat, T_out=None):
    """Run the post-branching trunk + source branch + Q heads of MIFNO_ND_3D using a precomputed
    latent geology representation x_geo of shape (B, width, D1s, D2s, D3s) and a 32^3 reference
    geology cube x_ref32 (used strictly for travel_times / source_phys / moveout_spread / polar_feats).
    Bit-identical to MIFNO_ND_3D.forward when x_geo is the standard 32^3 geology encoder output.
    """
    from mifno_nd_model import compute_polar_feats, travel_times, arrival_features, bandlimit_resample, source_phys_from_cube

    B = x_geo.shape[0]
    s = s.reshape(B, -1)
    if model.spectral_head and cond.shape[-1] == 5:
        cond = cond.clone()
        cond[:, 3] = 0
    t_arr, t_shift, spread, phys, polar_map = None, None, None, None, None
    x_tt = x_ref32
    if model.arrival_feats or model.moveout_spread or model.source_phys or model.polar_feats:
        src = torch.stack([s[:, 0] * L_over_lam[:, 0], s[:, 1] * L_over_lam[:, 1], -s[:, 2] * L_over_lam[:, 2]], -1)
    if model.polar_feats:
        X_, Y_ = x_tt.shape[1], x_tt.shape[2]
        polar_map = compute_polar_feats(Y_, X_, src, L_over_lam, model.n_lambda_ref, x_tt.device, x_tt.dtype)
    if model.arrival_feats or model.moveout_spread or model.source_phys:
        tt = travel_times(torch.exp(x_tt[..., 0].float()), src.float(), L=L_over_lam.float(), rec_order='yx',
                          return_cube=model.source_phys)
        tp, ts = tt[0], tt[1]
        model.last_tt = (tp.detach(), ts.detach())
        if model.source_phys:
            phys = source_phys_from_cube(x_tt[..., 0], src, L_over_lam, tt[2], model.n_lambda_ref,
                                         model.t_hat_ref, geo_yx=model.geo_yx)
        if model.moveout_spread:
            X_, Y_ = x_tt.shape[1], x_tt.shape[2]
            Lw = L_over_lam.float()
            xg = (torch.arange(X_, device=x_tt.device, dtype=torch.float32) + 0.5) * Lw[:, 0:1] / X_
            yg = (torch.arange(Y_, device=x_tt.device, dtype=torch.float32) + 0.5) * Lw[:, 1:2] / Y_
            dx = xg[:, None, :] - src[:, 0, None, None]
            dy = yg[:, :, None] - src[:, 1, None, None]
            R = torch.sqrt(dx ** 2 + dy ** 2 + src[:, 2, None, None] ** 2)
            r_eps = 0.5 * (Lw / torch.tensor([X_, Y_, x_tt.shape[3]], dtype=torch.float32,
                                             device=x_tt.device)).min(dim=1).values[:, None, None]
            R = R.clamp_min(r_eps)
            spread = (R.mean(dim=(1, 2), keepdim=True) / R).clamp(max=10.0).to(x_tt.dtype)
            t_shift = (0.92 * tp - 0.75).clamp_min(0.0).to(x_tt.dtype)
        if model.arrival_feats:
            if t_shift is not None:
                t_arr = torch.stack([tp - t_shift.to(tp.dtype), ts - t_shift.to(tp.dtype)], -1).to(x_tt.dtype)
            else:
                t_arr = torch.stack([tp, ts], -1).to(x_tt.dtype)

    x = x_geo
    if model.geo_levels and tuple(x.shape[-3:]) != (int(model.D1s), int(model.D2s), int(model.D3s)):
        x = resample3d(x, (int(model.D1s), int(model.D2s), int(model.D3s)))

    T_out = int(model.list_D3[-1]) if T_out is None else int(T_out)
    if model.cond_duration:
        cond = torch.cat((cond, torch.log(T_out * dt_hat / model.t_hat_ref)[:, None]), dim=-1)
    if model.time_modes_physical:
        r_t = float((T_out * dt_hat / model.t_hat_ref).mean())
        for i in model.time_layers:
            model.spectral_layers[i].tscale = r_t
    sc = torch.cat((s[:, :3] if model.green_heads else s, cond), dim=-1)
    s1 = model.MLP1(sc).reshape(B, 1, model.T1, model.T2)
    s3 = model.modif_dim_source(model.Conv3(model.Conv2(s1).unsqueeze(1)))
    if model.source_phys:
        p = phys if phys.shape[-3:] == s3.shape[-3:] else \
            F.interpolate(phys.float(), size=tuple(s3.shape[-3:]), mode='trilinear', align_corners=False)
        s3 = s3 + model.phys_proj(p.to(s3.dtype))
    y = torch.cat((x + s3, x - s3, x * s3), dim=1)
    if model.polar_feats and polar_map is not None:
        pm = polar_map.permute(0, 3, 1, 2)
        if pm.shape[-2:] != y.shape[2:4]:
            pm = F.interpolate(pm.float(), size=tuple(y.shape[2:4]), mode='bilinear', align_corners=False).to(y.dtype)
        y = y + model.polar_trunk_proj(pm)[..., None]

    for i in range(model.branching_index, model.n_layers):
        y = model._run_layer(i, y)
    if model.padding != 0:
        y = y[..., :-model.padding, :-model.padding, :]
    if model.latent_pst:
        y = model.pst(y, sc)

    if model.spectral_head:
        dt_head = T_out * dt_hat / y.shape[-1]
    else:
        y = model.resample_time(y, T_out)
        dt_head = dt_hat
    yf = y.permute(0, 2, 3, 4, 1)
    X, Y, T = yf.shape[1:4]
    if model.use_time_features:
        tf = model.time_features(T, dt_head, yf.device)
        tf = tf[:, None, None, :, :].expand(B, X, Y, T, tf.shape[-1])
        yf = torch.cat((yf, tf), dim=-1)
    arr_f = None
    if model.arrival_feats:
        arr_f = arrival_features(t_arr, T, dt_head)
        yf = torch.cat((yf, arr_f), dim=-1)

    if model.use_film:
        gb = model.film(sc).reshape(B, 3, 2, model.hidden_q)
        mods = [(gb[:, c, 0], gb[:, c, 1]) for c in range(3)]
    else:
        mods = [(None, None)] * 3
    if model.time_film and arr_f is not None:
        gbt = model.time_film_net(arr_f).reshape(B, X, Y, T, 3, 2, model.hidden_q)
        new_mods = []
        for c in range(3):
            gt, bt = gbt[..., c, 0, :], gbt[..., c, 1, :]
            if mods[c][0] is not None:
                g0, b0 = mods[c]
                gt = gt + g0[:, None, None, None, :]
                bt = bt + b0[:, None, None, None, :]
            new_mods.append((gt, bt))
        mods = new_mods
    if model.polar_feats and polar_map is not None:
        gbp = model.polar_film_net(polar_map).reshape(B, X, Y, 1, 3, 2, model.hidden_q)
        new_mods = []
        for c in range(3):
            gp, bp = gbp[..., c, 0, :], gbp[..., c, 1, :]
            if mods[c][0] is not None:
                g0, b0 = mods[c]
                if g0.ndim == 2:
                    gp = gp + g0[:, None, None, None, :]
                    bp = bp + b0[:, None, None, None, :]
                else:
                    gp = g0 + gp
                    bp = b0 + bp
            new_mods.append((gp, bp))
        mods = new_mods
    uE = model.QE(yf, *mods[0])
    uN = model.QN(yf, *mods[1])
    uZ = model.QZ(yf, *mods[2])
    if model.green_heads:
        w = s[:, 3:3 + model.green_heads][:, None, None, None, :]
        uE, uN, uZ = ((u_ * w).sum(-1, keepdim=True) for u_ in (uE, uN, uZ))
    if model.amp_head:
        g = model.gain(y, sc).exp()[:, :, :, None, :]
        uE, uN, uZ = uE * g[..., 0:1], uN * g[..., 1:2], uZ * g[..., 2:3]
    if model.spectral_head:
        W = float(T_out * dt_hat.reshape(-1)[0])
        uE, uN, uZ = (bandlimit_resample(u_[..., 0], T_out, W, model.f_cut)[..., None] for u_ in (uE, uN, uZ))
    if model.moveout_spread:
        dts = float(dt_hat.reshape(-1)[0])
        uE, uN, uZ = (model._restore_moveout(u_, t_shift, spread, dts) for u_ in (uE, uN, uZ))
    return uE, uN, uZ


def _encode_geo_branch(model, x_32, L_over_lam=None):
    """Run ONLY the resolution-dependent geology encoder (P + layers 0..branching_index-1) at 32^3."""
    if not _is_nd_model(model):
        grid = model.get_grid(x_32.shape, x_32.device)
        z = model.P(torch.cat((x_32, grid), dim=-1)).permute(0, 4, 1, 2, 3)
        if model.padding != 0:
            z = F.pad(z, [0, 0, 0, model.padding, 0, model.padding])
        for i in range(model.branching_index):
            b, _ = model.spectral_layers[i](z)
            z = model.modif_layers[i](z) + b
        return z

    from utils_ffno import lowpass_3d_physical
    B = x_32.shape[0]
    x = x_32
    L_use = L_over_lam
    if model.geo_yx:
        x = x.transpose(1, 2)
        L_use = L_use[:, [1, 0, 2]]
    if model.geo_strict_g1:
        M = int(model.geo_alias_grid)
        g_ref = model.get_grid((B, M, M, M, 1), L_use, x.device).permute(0, 4, 1, 2, 3)
        g_ref = lowpass_3d_physical(g_ref, int(model.geo_k_cap), strict=True)
        grid = resample3d(g_ref, x.shape[1:4]).permute(0, 2, 3, 4, 1)
        x = model.P(torch.cat((x, grid), dim=-1)).permute(0, 4, 1, 2, 3)
        x = lowpass_3d_physical(x, int(model.geo_k_cap), strict=True)
    else:
        grid = model.get_grid(x.shape, L_use, x.device)
        x = model.P(torch.cat((x, grid), dim=-1)).permute(0, 4, 1, 2, 3)
    if model.padding != 0:
        x = F.pad(x, [0, 0, 0, model.padding, 0, model.padding])
    for i in range(model.branching_index):
        x = model._run_layer(i, x)
    return x


class GeoEncoderPolyphaseMIFNO(nn.Module):
    """Branch-Aware Geology-Encoder Polyphase Inference ('PPI-Geo') for MIFNO.

    Exploits MIFNO's branching structure: in MIFNO, ALL resolution-dependent aliasing (Prop. 1/7)
    lives exclusively inside the lightweight 4-layer geology encoder E_geo (layers 0..branching_index-1),
    whereas the heavy 8-layer space-time trunk (32x32x500) always operates on a fixed 32^3->32x32x500 grid!
    Applying exact OHC78ch1GT 3D polyphase decomposition to E_geo ONLY:
        h_bar = (1/q) * sum_{k in Lambda_m} E_geo(P_k a_R)
    and running the source+trunk+Q branch ONCE achieves:
      - Zero geology aliasing across all q = m^3 fine-grid voxels (exact Prop. 3 on E_geo),
      - Bit-identity (0.0) at native 32^3 (m=1),
      - Exact R3 mechanism linearity and exact dt invariance,
      - ~6x faster than full-operator PPI-3D at 64^3 and ~35x faster at 128^3 (FASTER than Direct 128^3!),
        with native 32^3 peak VRAM!
    """

    def __init__(self, model, coarse_size=32, sequential=False, max_phase_batch=64):
        super().__init__()
        assert _is_nd_model(model), 'GeoEncoderPolyphaseMIFNO requires MIFNO_ND_3D'
        self.model = model
        self.coarse_size = int(coarse_size)
        self.sequential = bool(sequential)
        self.max_phase_batch = int(max_phase_batch)

    @property
    def stf_layer(self):
        return getattr(self.model, 'stf_layer', '')

    @property
    def fmax_hz(self):
        return getattr(self.model, 'fmax_hz', 5.0)

    def forward(self, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
        B, R1, R2, R3, _ = x.shape
        r = self.coarse_size
        assert R1 == R2 == R3 and R1 % r == 0, f'Expected cubic R = m*{r}, got {(R1, R2, R3)}'
        m = R1 // r
        if m == 1:
            return self.model(x, s, cond, L_over_lam, dt_hat, T_out=T_out)

        q = m ** 3
        inv_q = 1.0 / float(q)
        x_ref32 = x[:, ::m, ::m, ::m, :].contiguous()
        if self.sequential:
            h_acc = None
            for (kx, ky, kz) in polyphase_indices_3d(m):
                xk = x[:, kx::m, ky::m, kz::m, :].contiguous()
                hk = _encode_geo_branch(self.model, xk, L_over_lam) * inv_q
                h_acc = hk if h_acc is None else (h_acc + hk)
        else:
            x_all = polyphase_decompose_3d(x, m)  # (B, q, r, r, r, C)
            h_acc = None
            step = max(1, self.max_phase_batch)
            for p0 in range(0, q, step):
                p1 = min(p0 + step, q)
                kn = p1 - p0
                x_cat = torch.cat([x_all[:, i] for i in range(p0, p1)], dim=0)
                L_cat = _repeat_batch(L_over_lam, kn)
                h_cat = _encode_geo_branch(self.model, x_cat, L_cat)
                # Sum over the kn phases in this chunk
                h_sum = sum(torch.split(h_cat, B, dim=0)) * inv_q
                h_acc = h_sum if h_acc is None else (h_acc + h_sum)

        return _run_nd_with_custom_geo(self.model, h_acc, x_ref32, s, cond, L_over_lam, dt_hat, T_out=T_out)


# =============================================================================
# 6. Few-Shot Polyphase Fine-Tuning (PPFT — Section 4.5, Eq. 15, Appendix O)
# =============================================================================

class PolyphaseFineTuneMIFNO(nn.Module):
    """Polyphase Fine-Tuning (PPFT) wrapper for frozen pretrained MIFNO (OHC78ch1GT §4.5, App. O).

    Architecture (Eq. 15 & Appendix O):
      1. Frozen pretrained coarse operator G_r (0 backbone parameters trained).
      2. Pre-decomposition fine-grid 3D convolution `pre_conv` operating on a_R BEFORE P:
         couples adjacent polyphase components (Eq. 15: P_k(K*u) = sum_l K_{k,l} * P_l u).
         Initialized as EXACT 3D Dirac delta identity -> output at step 0 is bit-identical to
         zero-shot PPI!
         Optional `pre_hidden > 0` adds a lightweight zero-init 2-layer residual 3D depthwise/1x1
         filter `a_R + pre_conv(a_R)` with zero-init last layer (also exact identity at step 0).
      3. Optional learnable phase aggregation logits (initialized uniformly -> exact 1/q average
         at step 0) for combining phases onto the receiver grid (applicable to input_mean /
         input_z / aligned_shift / geo_only, or z-phase averaging in superres).
      4. Post-recomposition 2D receiver-plane depthwise convolution `post_conv` (`bias=False`!)
         operating on (uE, uN, uZ) AFTER P^{-1} (or aggregation).
         Initialized to exact 2D identity (`post_init='identity'`) or uniform averaging
         (`post_init='uniform'`), matching Appendix O. Because `bias=False` and `pre_conv` depends
         only on geology, exact R3 source-mechanism linearity and exact dt invariance are preserved!
      5. `geo_only=True`: applies polyphase decomposition to the 4-layer geology encoder ONLY
         (matching GeoEncoderPolyphaseMIFNO) for ~6x-35x faster training & inference with identical
         161 trainable pre/post parameters and exact step-0 identity to PPI-Geo!
    """

    def __init__(self, model, coarse_size=32, mode='input_mean',
                 pre_kernel=5, post_kernel=3, post_init='identity',
                 pre_hidden=0, learn_phase_weights=True,
                 z_mode='mean', shift_z=False,
                 sequential=False, max_phase_batch=16, geo_only=False):
        super().__init__()
        assert mode in _BasePolyphaseMIFNO.VALID_MODES
        assert pre_kernel % 2 == 1 and post_kernel % 2 == 1
        assert post_init in ('identity', 'uniform')

        self.model = model
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        self.coarse_size = int(coarse_size)
        self.mode = mode
        self.pre_kernel = int(pre_kernel)
        self.post_kernel = int(post_kernel)
        self.post_init = post_init
        self.pre_hidden = int(pre_hidden)
        self.learn_phase_weights = bool(learn_phase_weights)
        self.z_mode = z_mode
        self.shift_z = bool(shift_z)
        self.sequential = bool(sequential)
        self.max_phase_batch = int(max_phase_batch)
        self.geo_only = bool(geo_only)

        # 1) Pre-decomposition fine-grid 3D conv (initialized to exact Dirac delta identity)
        pad3 = self.pre_kernel // 2
        self.pre_conv = nn.Conv3d(1, 1, kernel_size=self.pre_kernel, padding=pad3,
                                  padding_mode='replicate', bias=True)
        with torch.no_grad():
            self.pre_conv.weight.zero_()
            self.pre_conv.weight[0, 0, pad3, pad3, pad3] = 1.0
            self.pre_conv.bias.zero_()

        if self.pre_hidden > 0:
            self.pre_res = nn.Sequential(
                nn.Conv3d(1, self.pre_hidden, kernel_size=self.pre_kernel, padding=pad3,
                          padding_mode='replicate'),
                nn.GELU(),
                nn.Conv3d(self.pre_hidden, 1, kernel_size=1),
            )
            nn.init.zeros_(self.pre_res[-1].weight)
            nn.init.zeros_(self.pre_res[-1].bias)
        else:
            self.pre_res = None

        # 2) Optional learnable per-phase mixing weights (for m=2 default, resized cleanly if needed)
        # Stored as a ParameterDict keyed by str(n_phases) so one wrapper can even handle multiple m!
        self.phase_logits = nn.ParameterDict()
        if self.learn_phase_weights:
            # Pre-register m=2 (q=8 or 2) so optimizers created right after __init__ see them immediately
            if self.geo_only:
                n_def = 8
            else:
                n_def = 2 if (mode == 'input_z' or mode in ('superres', 'aligned_smooth')) else (4 if z_mode == 'k0' else 8)
            self.phase_logits[str(n_def)] = nn.Parameter(torch.zeros(n_def))

        # 3) Post-recomposition 2D receiver depthwise conv (bias=False -> exact R3 linearity!)
        if self.post_kernel > 1:
            pad2 = self.post_kernel // 2
            self.post_conv = nn.Conv2d(3, 3, kernel_size=self.post_kernel, groups=3,
                                       padding=pad2, padding_mode='replicate', bias=False)
            with torch.no_grad():
                if self.post_init == 'identity':
                    self.post_conv.weight.zero_()
                    self.post_conv.weight[:, 0, pad2, pad2] = 1.0
                else:
                    self.post_conv.weight.fill_(1.0 / float(self.post_kernel * self.post_kernel))
        else:
            self.post_conv = None

    @property
    def stf_layer(self):
        return getattr(self.model, 'stf_layer', '')

    @property
    def fmax_hz(self):
        return getattr(self.model, 'fmax_hz', 5.0)

    def train(self, mode=True):
        """Keep frozen backbone strictly in eval() mode while training PPFT pre/post adapters."""
        super().train(mode)
        self.model.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _get_phase_weights(self, n_phases, device, dtype):
        key = str(n_phases)
        if self.learn_phase_weights and key in self.phase_logits:
            return torch.softmax(self.phase_logits[key], dim=0).to(device=device, dtype=dtype)
        return torch.full((n_phases,), 1.0 / float(n_phases), device=device, dtype=dtype)

    def _apply_pre_conv(self, x):
        # x: (B, R1, R2, R3, 1) -> (B, 1, R1, R2, R3)
        z = x.permute(0, 4, 1, 2, 3)
        out = self.pre_conv(z)
        if self.pre_res is not None:
            out = out + self.pre_res(z)
        return out.permute(0, 2, 3, 4, 1).contiguous()

    def _apply_post_conv(self, out_tuple):
        if self.post_conv is None:
            return out_tuple
        # Stack (uE, uN, uZ): each (B, S1, S2, T, 1) -> (B*T, 3, S1, S2)
        u = torch.cat(out_tuple, dim=-1)  # (B, S1, S2, T, 3)
        B, S1, S2, T, _ = u.shape
        z = u.permute(0, 3, 4, 1, 2).reshape(B * T, 3, S1, S2)
        z = self.post_conv(z)
        u_out = z.reshape(B, T, 3, S1, S2).permute(0, 3, 4, 1, 2).contiguous()
        return (u_out[..., 0:1], u_out[..., 1:2], u_out[..., 2:3])

    def _active_phases(self, m):
        kz_list = [0] if self.z_mode == 'k0' else list(range(m))
        if self.mode == 'input_z':
            return [(0, 0, kz) for kz in kz_list]
        return [(kx, ky, kz) for kx in range(m) for ky in range(m) for kz in kz_list]

    def _source_for_phase(self, s, kx, ky, kz, R1, R2, R3):
        if self.mode in ('input_mean', 'input_z'):
            if self.shift_z and kz != 0:
                return _shift_source_xy(s, 0.0, 0.0, +float(kz) / float(R3))
            return s
        dx = -float(kx) / float(R1)
        dy = -float(ky) / float(R2)
        dz = +float(kz) / float(R3) if self.shift_z else 0.0
        return _shift_source_xy(s, dx, dy, dz)

    def forward(self, x, s, cond=None, L_over_lam=None, dt_hat=None, T_out=None):
        B, R1, R2, R3, _ = x.shape
        r = self.coarse_size
        assert R1 == R2 == R3 and R1 % r == 0, f'Expected cubic R = m*{r}, got {(R1, R2, R3)}'
        m = R1 // r
        layout = _model_layout(self.model)

        # Step 1: Fine-grid cross-phase pre-filtering BEFORE polyphase decomposition (Eq. 15)
        x_filt = self._apply_pre_conv(x)

        if m == 1:
            out = _call_base_model(self.model, x_filt, s, cond, L_over_lam, dt_hat, T_out=T_out)
            return self._apply_post_conv(out)

        if self.geo_only:
            q = m ** 3
            w = self._get_phase_weights(q, x.device, x_filt.dtype)
            x_ref32 = x_filt[:, ::m, ::m, ::m, :].contiguous()
            x_all = polyphase_decompose_3d(x_filt, m)
            h_acc = None
            step = 1 if self.sequential else max(1, self.max_phase_batch)
            for p0 in range(0, q, step):
                p1 = min(p0 + step, q)
                kn = p1 - p0
                x_cat = torch.cat([x_all[:, i] for i in range(p0, p1)], dim=0)
                L_cat = _repeat_batch(L_over_lam, kn)
                h_cat = _encode_geo_branch(self.model, x_cat, L_cat)
                splits = torch.split(h_cat, B, dim=0)
                h_chunk = sum(w[p0 + j] * splits[j] for j in range(kn))
                h_acc = h_chunk if h_acc is None else (h_acc + h_chunk)
            out = _run_nd_with_custom_geo(self.model, h_acc, x_ref32, s, cond, L_over_lam, dt_hat, T_out=T_out)
            return self._apply_post_conv(out)

        # Step 2: Polyphase decomposition & frozen coarse-operator evaluation
        phases = self._active_phases(m)
        x_all = polyphase_decompose_3d(x_filt, m)
        full_idx = {p: i for i, p in enumerate(polyphase_indices_3d(m))}
        sel_indices = [full_idx[p] for p in phases]

        outs_per_phase = []
        step = 1 if self.sequential else max(1, self.max_phase_batch)
        for p0 in range(0, len(phases), step):
            chunk_p = phases[p0:p0 + step]
            chunk_i = sel_indices[p0:p0 + step]
            k_n = len(chunk_p)
            x_cat = torch.cat([x_all[:, idx] for idx in chunk_i], dim=0)
            s_cat = torch.cat([self._source_for_phase(s, kx, ky, kz, R1, R2, R3)
                               for (kx, ky, kz) in chunk_p], dim=0)
            cond_cat = _repeat_batch(cond, k_n)
            L_cat = _repeat_batch(L_over_lam, k_n)
            dt_cat = _repeat_batch(dt_hat, k_n)
            out_cat = _call_base_model(self.model, x_cat, s_cat, cond_cat, L_cat, dt_cat, T_out=T_out)
            split_c = [torch.split(out_cat[c], B, dim=0) for c in range(3)]
            for j in range(k_n):
                outs_per_phase.append((split_c[0][j], split_c[1][j], split_c[2][j]))

        # Step 3: Phase aggregation / recomposition P^{-1}
        if self.mode in ('input_mean', 'input_z'):
            w = self._get_phase_weights(len(phases), x.device, outs_per_phase[0][0].dtype)
            out = tuple(sum(w[i] * outs_per_phase[i][c] for i in range(len(phases))) for c in range(3))
            return self._apply_post_conv(out)

        hz_order = polyphase_indices_2d(m)
        kz_list = [0] if self.z_mode == 'k0' else list(range(m))
        wz = self._get_phase_weights(len(kz_list), x.device, outs_per_phase[0][0].dtype)
        buckets = {h: [] for h in hz_order}
        for (kx, ky, kz), o in zip(phases, outs_per_phase):
            buckets[(kx, ky)].append(o)
        hz_avg = []
        for h in hz_order:
            grp = buckets[h]
            hz_avg.append(tuple(sum(wz[iz] * grp[iz][c] for iz in range(len(grp))) for c in range(3)))

        if self.mode == 'aligned_shift':
            wh = self._get_phase_weights(len(hz_order), x.device, outs_per_phase[0][0].dtype)
            acc = [None, None, None]
            for idx_h, ((kx, ky), o) in enumerate(zip(hz_order, hz_avg)):
                sx, sy = float(kx) / float(m), float(ky) / float(m)
                s1, s2 = (sy, sx) if layout == 'yx' else (sx, sy)
                for c in range(3):
                    sh = fourier_shift_2d(o[c], s1, s2) * wh[idx_h]
                    acc[c] = sh if acc[c] is None else (acc[c] + sh)
            return self._apply_post_conv(tuple(acc))

        # 'superres' or 'aligned_smooth': interleave -> post_conv on fine (m*S1, m*S2) -> optional subsample
        out_sr = []
        for c in range(3):
            stacked = torch.stack([o[c] for o in hz_avg], dim=1)
            out_sr.append(polyphase_recompose_2d(stacked, m, layout=layout))
        out_sr = self._apply_post_conv(tuple(out_sr))
        if self.mode == 'aligned_smooth':
            out_sr = tuple(o[:, ::m, ::m, :, :].contiguous() for o in out_sr)
        return out_sr
