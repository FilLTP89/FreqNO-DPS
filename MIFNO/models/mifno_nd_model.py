"""Dimensionless MIFNO (MIFNO_ND), following ch. 14 of the FWI report.

Differences with MIFNO_3D (same trunk, same source branch):
  * P-net coordinates are built on the fly from the physical domain size, in units of the
    reference wavelength lambda0 = V0 / fmax, divided by N_LAMBDA_REF so that HEMEWS-3D
    stays in [0, 1] and larger domains (in wavelengths) map beyond 1.
  * The source branch receives the unit mechanism and the conditioning vector
    (velocity contrast, wavelengths per domain, aspect ratio, dt in periods, Vs_src/V0;
    all dimensionless, V0 itself is not an input).
  * Time is indexed explicitly at the Q projection: t_hat = n * dt_hat (periods of fmax),
    computed on the fly from the output length, encoded with sin/cos features.
  * Q heads are FiLM-conditioned two-layer perceptrons (with a nonlinearity) whose
    modulation is computed from the conditioning vector and the source.
  * The output is dimensionless; multiply by U (scaling.to_physical) to get m/s.
  * Variable time sampling (step 2 of the evaluation plan): the trunk always produces its native
    number of samples (list_D3[-1]) over the output window, which is Fourier-resampled to T_out
    before the Q heads. With cond_duration=True the window length in periods,
    log(T_out * dt_hat / t_hat_ref), is appended to the conditioning, so the trunk can adapt to
    windows of different physical duration. time_features=False removes the explicit time index
    at Q (ablation). time_norm='window' indexes time by the fraction of the window, t / duration,
    instead of absolute time in periods (ablation of the time normalisation).
  * hfs_patch=p > 0: high-frequency scaling (HFS) after every Fourier layer, patches p x p x p.
  * amp_head=True: learned per-receiver gain (GainHead), the output is Q(y, t) * exp(g(x, y)); a spatial FiLM
    on the output amplitude, to be trained with a phase-free amplitude term (losses_nd.env_loss).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from v3_ops import travel_times, arrival_features, bandlimit_resample
    from v3_source_phys import source_phys_from_cube, N_PHYS
except ImportError:
    from MIFNO.models.v3_ops import travel_times, arrival_features, bandlimit_resample
    from MIFNO.models.v3_source_phys import source_phys_from_cube, N_PHYS
try:
    from utils_ffno import WNLinear, FactorizedSpectralConv3d, ModifyDimensions3d, resample3d, lowpass_3d_physical
    from scaling import COND_DIM, N_LAMBDA_REF, T_HAT_REF
except ImportError:
    from MIFNO.models.utils_ffno import WNLinear, FactorizedSpectralConv3d, ModifyDimensions3d, resample3d, lowpass_3d_physical
    from MIFNO.models.scaling import COND_DIM, N_LAMBDA_REF, T_HAT_REF


class FiLMHead(nn.Module):
    ''' Q head: Linear -> FiLM(gamma, beta) -> GELU -> Linear '''
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = WNLinear(in_dim, hidden, wnorm=True)
        self.fc2 = WNLinear(hidden, out_dim, wnorm=True)

    def forward(self, y, gamma=None, beta=None):
        h = self.fc1(y)
        if gamma is not None:
            if gamma.ndim == h.ndim:
                h = h * (1 + gamma) + beta
            else:
                shape = (h.shape[0],) + (1,) * (h.ndim - 2) + (h.shape[-1],)
                h = h * (1 + gamma.reshape(shape)) + beta.reshape(shape)
        return self.fc2(F.gelu(h))


class CoupledXY2DSpectral(nn.Module):
    """Zero-init coupled 2D (k_y, k_x) isotropic-disk spectral + local 3x3 (y, x) depthwise conv residual
    for post-branching receiver-plane trunk layers (B, C, Y, X, T).
    Couples k_y and k_x non-separably across ALL propagation azimuths (including +-45 deg diagonals) inside
    a circular Fourier disk sqrt(k_y^2 + k_x^2) <= modes, while keeping time T untouched (exact dt invariance),
    leaving geology layers untouched (exact G1 invariance), and remaining mechanism-blind (exact R3 linearity).
    Zero-init proj_out ensures bit-exact 0.0 at init with strictly non-zero initial gradient."""
    def __init__(self, channels, bottleneck=16, modes=12):
        super().__init__()
        self.bottleneck = int(bottleneck)
        self.modes = int(modes)
        self.proj_in = nn.Conv3d(channels, self.bottleneck, kernel_size=1)
        scale = 1.0 / math.sqrt(self.bottleneck * self.modes)
        self.w_pos = nn.Parameter(scale * torch.randn(self.modes, self.modes, self.bottleneck, self.bottleneck, 2))
        self.w_neg = nn.Parameter(scale * torch.randn(self.modes, self.modes, self.bottleneck, self.bottleneck, 2))
        ky_p = torch.arange(self.modes, dtype=torch.float32)[:, None]
        ky_n = torch.arange(self.modes, 0, -1, dtype=torch.float32)[:, None]
        kx = torch.arange(self.modes, dtype=torch.float32)[None, :]
        self.register_buffer('mask_pos', ((ky_p ** 2 + kx ** 2) <= self.modes ** 2).float()[None, None, :, :, None])
        self.register_buffer('mask_neg', ((ky_n ** 2 + kx ** 2) <= self.modes ** 2).float()[None, None, :, :, None])
        self.dw3x3 = nn.Conv3d(self.bottleneck, self.bottleneck, kernel_size=(3, 3, 1),
                               padding=(1, 1, 0), groups=self.bottleneck)
        self.proj_out = nn.Conv3d(self.bottleneck, channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        B, C, Y, X, T = x.shape
        z = self.proj_in(x)
        Zf = torch.fft.rfft2(z.float(), dim=(2, 3), norm='ortho')
        m = min(self.modes, Y // 2, X // 2)
        out_f = torch.zeros_like(Zf)
        wp = torch.view_as_complex(self.w_pos[:m, :m].float())
        wn = torch.view_as_complex(self.w_neg[-m:, :m].float())
        out_f[:, :, :m, :m, :] = torch.einsum('biyxt,yxio->boyxt', Zf[:, :, :m, :m, :], wp) * self.mask_pos[:, :, :m, :m, :]
        out_f[:, :, -m:, :m, :] = torch.einsum('biyxt,yxio->boyxt', Zf[:, :, -m:, :m, :], wn) * self.mask_neg[:, :, -m:, :m, :]
        spec = torch.fft.irfft2(out_f, s=(Y, X), dim=(2, 3), norm='ortho').to(x.dtype)
        loc = self.dw3x3(z)
        return self.proj_out(F.gelu(spec + loc))


N_POLAR = 9


def compute_polar_feats(Y, X, src, L_over_lam, n_lambda_ref, device, dtype):
    """Dimensionless source-centered cylindrical/polar receiver fields (B, Y, X, 9):
    [r_h/n_lam, R/n_lam, 1/(1+r_h), |sz|/R, r_h/R, w*cos(phi), w*sin(phi), w^2*cos(2phi), w^2*sin(2phi)]
    in receiver layout [Y, X] (geo_yx=True). Mechanism-blind -> exact R3, dt, and G1 invariance."""
    Lw = L_over_lam.float()
    xg = (torch.arange(X, device=device, dtype=torch.float32) + 0.5) * Lw[:, 0:1] / X   # (B, X) East
    yg = (torch.arange(Y, device=device, dtype=torch.float32) + 0.5) * Lw[:, 1:2] / Y   # (B, Y) North
    dx = xg[:, None, :] - src[:, 0, None, None].float()                                 # (B, 1, X)
    dy = yg[:, :, None] - src[:, 1, None, None].float()                                 # (B, Y, 1)
    sz = src[:, 2, None, None].float()                                                  # (B, 1, 1) <= 0
    h_cell = (Lw[:, :2].min(dim=1).values / min(X, Y))[:, None, None]
    eps = 0.25 * h_cell
    rh = torch.sqrt(dx * dx + dy * dy + eps * eps)                                      # (B, Y, X)
    R = torch.sqrt(dx * dx + dy * dy + sz * sz + eps * eps)                             # (B, Y, X)
    wr = rh / torch.sqrt(rh * rh + (0.5 * h_cell) ** 2)
    c1 = dx / rh
    s1 = dy / rh
    c2 = c1 * c1 - s1 * s1
    s2 = 2.0 * c1 * s1
    feats = torch.stack([
        rh / float(n_lambda_ref),
        R / float(n_lambda_ref),
        1.0 / (1.0 + rh),
        sz.abs() / R,
        rh / R,
        wr * c1,
        wr * s1,
        (wr * wr) * c2,
        (wr * wr) * s2,
    ], dim=-1)
    return feats.to(dtype)


class LatentPST(nn.Module):
    """Opt-in latent parametric spatial transformer (after Granados et al. 2023) on the trunk's receiver-plane
    features, before the Green heads. Driven by source position + conditioning only, one warp for all channels and
    times -> exact linearity in M/F. Zero-init difference trick: theta = identity and output equals y bit for bit,
    with non-zero d/dtheta at init."""
    def __init__(self, in_dim, hidden=64, lim=(0.1, 0.1, 0.26, 0.1)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('lim', torch.tensor(lim, dtype=torch.float32))

    def theta(self, p):
        tx, ty, phi, ls = (torch.tanh(self.net(p)) * self.lim).unbind(-1)
        c, s, k = torch.cos(phi), torch.sin(phi), torch.exp(ls)
        return torch.stack([torch.stack([k * c, -k * s, tx], -1),
                            torch.stack([k * s,  k * c, ty], -1)], -2)

    def forward(self, y, p):
        B, C, X, Y, T = y.shape
        z = y.permute(0, 1, 4, 2, 3).reshape(B, C * T, X, Y)
        th = self.theta(p)
        eye = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=y.device, dtype=th.dtype).expand(B, 2, 3)
        warp = lambda t_: F.grid_sample(z, F.affine_grid(t_, list(z.shape), align_corners=False),
                                        mode='bicubic', padding_mode='reflection', align_corners=False)
        z = z + (warp(th) - warp(eye))
        return z.reshape(B, C, T, X, Y).permute(0, 1, 3, 4, 2)


class HFS(nn.Module):
    ''' High-frequency scaling (Khodakarami et al., Neural Networks 2026, arXiv:2503.13695), for 3D feature maps.
    The map is cut into non-overlapping patches; DC = mean patch (over all patches), HFC = patch - DC;
    output = lambda_DC * DC + lambda_HFC * HFC, one pair of learnable scalars per channel, initialised at 1
    (identity, so a checkpoint without HFS starts unchanged). '''
    def __init__(self, channels, patch=(4, 4, 4)):
        super().__init__()
        self.patch = tuple(int(q) for q in patch)
        self.l_dc = nn.Parameter(torch.ones(channels))
        self.l_hf = nn.Parameter(torch.ones(channels))

    def forward(self, x):
        B, C, X, Y, Z = x.shape
        px, py, pz = self.patch
        xr = x.reshape(B, C, X // px, px, Y // py, py, Z // pz, pz)
        dc = xr.mean(dim=(2, 4, 6), keepdim=True)
        shp = (1, C, 1, 1, 1, 1, 1, 1)
        return (self.l_dc.view(shp) * dc + self.l_hf.view(shp) * (xr - dc)).reshape(B, C, X, Y, Z)


class GainHead(nn.Module):
    ''' learned per-receiver, per-component log-gain g(x, y): output = Q(y, t) * exp(g). Input: time-pooled trunk
    features (mean and RMS over t) of each receiver, FiLM-modulated by (conditioning, source). Last layer
    zero-initialised: exp(g) = 1, so a model fine-tuned from a checkpoint without gain starts unchanged. '''
    def __init__(self, in_dim, hidden, film_in, g_max=4.):
        super().__init__()
        self.fc1 = WNLinear(2 * in_dim, hidden, wnorm=True)
        self.fc2 = nn.Linear(hidden, 3)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
        self.film = nn.Sequential(nn.Linear(film_in, 128), nn.GELU(), nn.Linear(128, 2 * hidden))
        nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
        self.g_max = g_max

    def forward(self, y, sc):
        ''' y: (B, C, X, Y, T) trunk output; sc: (B, film_in) -> g: (B, X, Y, 3) '''
        feat = torch.cat((y.mean(-1), y.pow(2).mean(-1).add(1e-8).sqrt()), dim=1).permute(0, 2, 3, 1)
        gam, bet = self.film(sc).chunk(2, dim=-1)
        h = self.fc1(feat) * (1 + gam[:, None, None]) + bet[:, None, None]
        return self.g_max * torch.tanh(self.fc2(F.gelu(h)) / self.g_max)


class MIFNO_ND_3D(nn.Module):
    def __init__(self, list_D1, list_D2, list_D3, list_M1, list_M2, list_M3,
                 width, output_dim=1, source_dim=9, cond_dim=COND_DIM,
                 branching_index=4, n_layers=16, padding=0,
                 n_time_freqs=16, n_coord_freqs=0, use_film=True, hidden_q=128,
                 n_lambda_ref=N_LAMBDA_REF, t_hat_ref=T_HAT_REF, cond_duration=False, time_features=True, time_norm='ref', amp_head=False, hfs_patch=0,
                 time_modes_physical=False, geo_yx=False, arrival_feats=False, spectral_head=False, f_cut=1.2, fft_fix=False,
                 green_heads=0, moveout_spread=False, source_phys=False, grid_fix=False, geo_levels=False,
                 geo_caps=False, geo_k_cap=16, geo_skip_z=8, geo_alias_free=False, geo_alias_grid=64,
                 geo_strict_g1=False, time_film=False, latent_pst=False,
                 xy_coupled_2d=False, xy_modes=12, xy_bottleneck=16, polar_feats=False):
        super().__init__()
        self.geo_caps = bool(geo_caps)
        self.geo_k_cap = int(geo_k_cap)
        self.geo_skip_z = int(geo_skip_z)
        self.geo_alias_free = bool(geo_alias_free)
        self.geo_alias_grid = int(geo_alias_grid)
        self.geo_strict_g1 = bool(geo_strict_g1)
        self.time_film = bool(time_film)
        self.latent_pst = bool(latent_pst)
        self.xy_coupled_2d = bool(xy_coupled_2d)
        self.xy_modes = int(xy_modes)
        self.xy_bottleneck = int(xy_bottleneck)
        self.polar_feats = bool(polar_feats)
        self.last_tt = None
        # geo_levels (multi-level geology, MLMC training after Rowbottom, Fresca et al. 2026): the geology layers
        # (before the branching index) run on the grid of the input, n^3 with n = 32 r, with at most n/2 modes per
        # axis (list M of those layers sets the cap for the finest level), and the result is resampled spectrally
        # to the trunk grid (D1s, D2s, D3s) before the source enters. Travel times, @source_phys and
        # @moveout_spread use the nested 32^3 sub-grid x[:, ::r, ::r, ::r] (the archived node array), so they do
        # not change between levels. At n = 32 the forward is exactly that of the model without the flag.
        self.geo_levels = bool(geo_levels)
        # v3 options. geo_yx: the geology arrays are [x, y, z] but the receiver grids [y, x] (HEMEWS convention,
        # verified with travel times): transpose the geology to the receiver layout before the first layer.
        # arrival_feats: P and S first-arrival times (periods of fmax) computed from the inputs, given to the Q heads
        # as time measured from each receiver's arrivals. spectral_head: heads on the native time grid, then exact
        # band-limited resampling (below f_cut periods^-1) to the requested length: any dt / shorter window is exact.
        self.geo_yx, self.arrival_feats, self.spectral_head, self.f_cut = geo_yx, arrival_feats, spectral_head, f_cut
        # fft_fix: opt-in repair of the third-axis band in the skip path and of the Y/X branch alignment
        self.fft_fix = bool(fft_fix)
        # moveout_spread: the heads predict the moveout-aligned, spreading-normalised Green's function and this
        # layer restores both. Measured on 16 real SEM3D samples, the alignment more than doubles the share of
        # the field in the low (k_y, k_x) modes a factorized layer can represent (0.2564 -> 0.5352, every sample
        # improving), and cuts the near/far peak spread 8.5 -> 5.9. Both factors depend on the source POSITION
        # and the geology only, never on the mechanism, so the green_heads output stays exactly linear in the
        # source: the restore is a linear operator L with L(G . w) = L(G) . w. Both are dimensionless (times in
        # periods of fmax, lengths in reference wavelengths), so the (Vs, L) scaling invariance is untouched.
        # Applied after bandlimit_resample: a phase ramp and a per-receiver scalar add no frequency content, so
        # the exact band-limitation -- and with it the 100 Hz vs 50 Hz dt exactness -- survives. A time-domain
        # onset taper would NOT, which is why there is none.
        self.moveout_spread = bool(moveout_spread)
        # green_heads = n > 0: neural Green's function, linear in the source. The source branch and FiLM see the source
        # position (+ conditioning) only; each head returns n basis channels (6 unit moment-tensor components, then 3
        # force directions) and the output is their combination with the source vector s[3:3+n]: exact superposition and
        # sign symmetry, any mechanism (or force) from one evaluation of the trunk.
        # source_phys: the source branch is given the 8 dimensionless source-geometry fields of
        # v3_source_phys (r, 1/(r+.5), two Gaussians, the signed offsets, and the eikonal S-time cube) on the
        # trunk's own grid at the branching index, through a projection whose last layer is zero-initialised,
        # so a model built with the flag on starts bit-identical to one built with it off. With green_heads the
        # source branch otherwise sees only the 3-vector position and MLP1 -> Conv2 -> Conv3 must synthesise a
        # localised 3D field from it; the eikonal cube is the part no function of the position can supply
        # (measured: 30.6 % of T_S's own std survives the best cubic in r on real geologies).
        # The fields depend on the source POSITION and the geology only, so green_heads stays exactly linear
        # in the mechanism, and every channel is dimensionless, so the (Vs, L) invariance is untouched.
        # Injected AFTER modif_dim_source on purpose: the volume that enters Conv3 is laid out (T3, T1, T2)
        # and ModifyDimensions3d maps T3 -> D1s, T1 -> D2s, T2 -> D3s, so physical fields fed to Conv3 would
        # arrive on scrambled axes AND be low-passed by its FFT resample (the fft_fix bug). After it, s3 is on
        # (D1s, D2s, D3s) -- exactly the grid the trunk's x lives on at the branching point.
        self.source_phys = bool(source_phys)
        # grid_fix: get_grid samples i / n like the archived nodes (gen_sample.py: x_i = i L / n) instead of
        # linspace(0, 1, n) = i / (n - 1), a +3.2 % resolution-dependent stretch at 32 nodes. Opt-in because it
        # changes the coordinate features every existing checkpoint was trained with.
        self.grid_fix = bool(grid_fix)
        self.green_heads = int(green_heads)
        self.grad_ckpt = False   # runtime option (train.py @grad_ckpt): recompute each Fourier layer in backward
        self.hfs_patch = int(hfs_patch)
        self.amp_head = amp_head
        assert time_norm in ('ref', 'window')
        self.time_norm = time_norm
        self.cond_duration = cond_duration
        self.use_time_features = time_features
        # time-axis spectral weights indexed by physical frequency: in the layers whose input third axis is
        # already time (input longer than the depth axis), the number of time modes follows the window length
        self.time_modes_physical = time_modes_physical
        self.time_layers = [i for i in range(1, n_layers) if list_D3[i - 1] > list_D3[0]]
        cond_dim = cond_dim + int(cond_duration)
        self.width = width
        self.output_dim = output_dim
        self.source_dim = source_dim
        self.cond_dim = cond_dim
        self.list_D1 = np.array(list_D1) + padding
        self.list_D2 = np.array(list_D2) + padding
        self.list_D3 = np.array(list_D3)
        self.n_layers = n_layers
        self.branching_index = branching_index
        self.padding = padding
        self.n_time_freqs = n_time_freqs
        self.n_coord_freqs = n_coord_freqs
        self.use_film = use_film
        self.register_buffer('n_lambda_ref', torch.tensor(float(n_lambda_ref)))
        self.register_buffer('t_hat_ref', torch.tensor(float(t_hat_ref)))

        # P: geology + 3 coordinates (+ sin/cos features per axis)
        coord_dim = 3 * (1 + 2 * n_coord_freqs)
        self.P = WNLinear(1 + coord_dim, width, wnorm=True)

        self.spectral_layers = nn.ModuleList([])
        self.modif_layers = nn.ModuleList([])
        for i in range(n_layers):
            w = width if i < branching_index else 3 * width
            self.spectral_layers.append(FactorizedSpectralConv3d(
                in_dim=w, out_dim=w, D1=self.list_D1[i], D2=self.list_D2[i], D3=self.list_D3[i],
                modes_x=list_M1[i], modes_y=list_M2[i], modes_z=list_M3[i],
                forecast_ff=None, backcast_ff=None, fourier_weight=None, factor=4,
                ff_weight_norm=True, n_ff_layers=2, layer_norm=False, use_fork=False, dropout=0.0, fft_fix=self.fft_fix))
            self.modif_layers.append(ModifyDimensions3d(self.list_D1[i], self.list_D2[i], self.list_D3[i], w, w, fft_fix=self.fft_fix))
            if self.geo_levels and i < branching_index:
                self.spectral_layers[i].same_size = True
                self.modif_layers[i].same_size = True
                self.spectral_layers[i].geo_caps = self.geo_caps
                self.spectral_layers[i].geo_k_cap = self.geo_k_cap
                self.spectral_layers[i].geo_alias_free = self.geo_alias_free
                self.spectral_layers[i].geo_alias_grid = self.geo_alias_grid
                self.spectral_layers[i].geo_strict_g1 = self.geo_strict_g1
                self.modif_layers[i].geo_caps = self.geo_caps
                self.modif_layers[i].geo_k_cap = self.geo_k_cap
                self.modif_layers[i].geo_skip_z = self.geo_skip_z
                self.modif_layers[i].geo_strict_g1 = self.geo_strict_g1
        if self.hfs_patch > 0:     # one HFS after every Fourier layer (patch along x, y and the third axis)
            P_ = self.hfs_patch
            self.hfs = nn.ModuleList([HFS(width if i < branching_index else 3 * width, (P_, P_, P_))
                                      for i in range(n_layers)])

        # Source branch (as MIFNO_3D) fed with [unit mechanism, conditioning]
        bi = branching_index - 1
        self.D1s, self.D2s, self.D3s = self.list_D1[bi], self.list_D2[bi], self.list_D3[bi]
        self.T1, self.T2, self.T3 = 2 * list_M1[bi], 2 * list_M2[bi], 2 * list_M3[bi]
        if self.geo_levels:   # the source branch lives on the trunk grid: its size must not follow the geology mode cap
            self.T1, self.T2, self.T3 = (2 * min(int(m), int(d) // 2) for m, d in
                                         ((list_M1[bi], self.D1s), (list_M2[bi], self.D2s), (list_M3[bi], self.D3s)))
        src_in = 3 if self.green_heads else source_dim
        self.MLP1 = nn.Sequential(nn.Linear(src_in + cond_dim, 128), nn.ReLU(),
                                  nn.Linear(128, self.T1 * self.T2))
        self.Conv2 = nn.Sequential(nn.Conv2d(1, 8, kernel_size=3, padding='same'), nn.ReLU(),
                                   nn.Conv2d(8, self.T3, kernel_size=3, padding='same'))
        self.Conv3 = nn.Sequential(nn.Conv3d(1, width // 2, kernel_size=3, padding='same'), nn.ReLU(),
                                   nn.Conv3d(width // 2, width, kernel_size=3, padding='same'))
        self.modif_dim_source = ModifyDimensions3d(self.D1s, self.D2s, self.D3s, width, width, fft_fix=self.fft_fix)

        # Q heads with time index and FiLM
        q_in = 3 * width + ((1 + 2 * n_time_freqs) if time_features else 0) + (20 if arrival_feats else 0)
        head_out = self.green_heads if self.green_heads else output_dim
        self.QE = FiLMHead(q_in, hidden_q, head_out)
        self.QN = FiLMHead(q_in, hidden_q, head_out)
        self.QZ = FiLMHead(q_in, hidden_q, head_out)
        if use_film:
            self.film = nn.Sequential(nn.Linear(cond_dim + src_in, 128), nn.GELU(),
                                      nn.Linear(128, 3 * 2 * hidden_q))
            nn.init.zeros_(self.film[-1].weight)   # identity modulation at initialisation
            nn.init.zeros_(self.film[-1].bias)
        self.hidden_q = hidden_q
        if amp_head:
            self.gain = GainHead(3 * width, hidden_q, cond_dim + src_in)
        if self.source_phys:
            # built LAST on purpose: every other parameter then draws from the same RNG stream as a model with
            # the flag off, so a from-scratch run with @source_phys is bit-identical to one without it until
            # phys_proj's zero-initialised last layer starts to move.
            self.phys_proj = nn.Sequential(nn.Conv3d(N_PHYS, max(width // 2, 1), 1), nn.GELU(),
                                           nn.Conv3d(max(width // 2, 1), width, 1))
            nn.init.zeros_(self.phys_proj[-1].weight)
            nn.init.zeros_(self.phys_proj[-1].bias)
        if self.time_film:
            # Arrival-relative timewise FiLM at Q-heads: built last, zero-init -> exact 0.0 at init, exact R3!
            self.time_film_net = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 3 * 2 * hidden_q))
            nn.init.zeros_(self.time_film_net[-1].weight)
            nn.init.zeros_(self.time_film_net[-1].bias)
        if self.latent_pst:
            # Granados et al. (2023) latent pST on trunk receiver plane: built last, zero-init -> exact 0.0 at init!
            self.pst = LatentPST(cond_dim + src_in, hidden=64)
        if self.xy_coupled_2d:
            # Coupled 2D (k_y, k_x) isotropic-disk spectral + 3x3 depthwise residual on post-branching trunk layers
            bn = int(self.xy_bottleneck) if int(self.xy_bottleneck) > 0 else max(width // 2, 16)
            self.xy2d = nn.ModuleList([
                CoupledXY2DSpectral(3 * width, bottleneck=bn, modes=self.xy_modes)
                for _ in range(branching_index, n_layers)
            ])
        if self.polar_feats:
            # Source-centered cylindrical/polar fields injected via zero-init residual into trunk & Q-head FiLM
            self.polar_trunk_proj = nn.Sequential(nn.Conv2d(N_POLAR, 32, 1), nn.GELU(), nn.Conv2d(32, 3 * width, 1))
            nn.init.zeros_(self.polar_trunk_proj[-1].weight)
            nn.init.zeros_(self.polar_trunk_proj[-1].bias)
            self.polar_film_net = nn.Sequential(nn.Linear(N_POLAR, 64), nn.GELU(), nn.Linear(64, 3 * 2 * hidden_q))
            nn.init.zeros_(self.polar_film_net[-1].weight)
            nn.init.zeros_(self.polar_film_net[-1].bias)

    # ---------------------------------------------------------------- encodings
    def get_grid(self, shape, L_over_lam, device):
        ''' coordinates in wavelengths / n_lambda_ref, per sample. L_over_lam: (B, 3) '''
        B, n1, n2, n3 = shape[0], shape[1], shape[2], shape[3]
        axes = []
        for k, n in enumerate((n1, n2, n3)):
            # grid_fix: the archived nodes are x_i = i L / n, not i L / (n - 1) (gen_sample.py); linspace(0, 1, n)
            # stretches the domain by n / (n - 1) = +3.2 % at 32 nodes, and by a different factor at any other
            # resolution, which is exactly the kind of error a resolution-free operator must not have.
            lin = (torch.arange(n, device=device, dtype=torch.float32) / n) if self.grid_fix \
                else torch.linspace(0, 1, n, device=device)
            axes.append(lin[None, :] * L_over_lam[:, k:k + 1])          # (B, n) in wavelengths
        g1 = axes[0][:, :, None, None].expand(B, n1, n2, n3)
        g2 = axes[1][:, None, :, None].expand(B, n1, n2, n3)
        g3 = axes[2][:, None, None, :].expand(B, n1, n2, n3)
        feats = []
        for g in (g1, g2, g3):
            feats.append(g / self.n_lambda_ref)
            for k in range(1, self.n_coord_freqs + 1):
                ang = 2 * math.pi * g * k / self.n_coord_freqs          # up to 1 cycle per wavelength
                feats += [torch.sin(ang), torch.cos(ang)]
        return torch.stack(feats, dim=-1)

    def time_features(self, T, dt_hat, device):
        ''' gamma(t_hat) with t_hat in periods of fmax. dt_hat: (B,) -> (B, T, 1+2K)
        time_norm='window': the time index is the fraction of the output window, n/T, written in
        HEMEWS periods (n/T * t_hat_ref) so that on the full HEMEWS window it equals the 'ref' features '''
        n = torch.arange(T, device=device, dtype=torch.float32)
        if self.time_norm == 'window':
            t = (n[None, :] / T * self.t_hat_ref).expand(dt_hat.shape[0], T)
        else:
            t = n[None, :] * dt_hat[:, None]                             # (B, T)
        feats = [t / self.t_hat_ref]
        for k in range(1, self.n_time_freqs + 1):
            ang = 2 * math.pi * t * k / self.n_time_freqs                 # k/K cycles per period, up to fmax
            feats += [torch.sin(ang), torch.cos(ang)]
        return torch.stack(feats, dim=-1)

    # ---------------------------------------------------------------- forward
    @staticmethod
    def resample_time(y, T_out):
        ''' Fourier resampling of the last axis to T_out samples over the same window (amplitude-preserving) '''
        T = y.shape[-1]
        if T_out == T:
            return y
        ft = torch.fft.rfft(y, dim=-1, norm='forward')
        n = min(T, T_out) // 2 + 1
        out = ft.new_zeros(ft.shape[:-1] + (T_out // 2 + 1,))
        out[..., :n] = ft[..., :n]
        return torch.fft.irfft(out, n=T_out, dim=-1, norm='forward')

    def _layer(self, i, x):
        b, _ = self.spectral_layers[i](x)
        x = self.modif_layers[i](x) + b
        if self.xy_coupled_2d and i >= self.branching_index:
            x = x + self.xy2d[i - self.branching_index](x)
        if self.hfs_patch > 0:
            x = self.hfs[i](x)
        return x

    def _run_layer(self, i, x):
        ''' Fourier layer i, with activation checkpointing when enabled (memory for wider models) '''
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(self._layer, i, x, use_reentrant=False)
        return self._layer(i, x)

    def forward(self, x, s, cond, L_over_lam, dt_hat, T_out=None, return_basis=False, inject=None):
        ''' x: (B, X, Y, Z, 1) log(Vs/V0); s: (B, 1, source_dim); cond: (B, cond_dim);
        L_over_lam: (B, 3) domain size in reference wavelengths; dt_hat: (B,) output time step in periods
        return_basis (Step 4, opt-in): also return the PRE-CONTRACTION Green's basis on the trunk's own
            native time grid, (B, 3, X, Y, T_native, green_heads). It depends on the geology, the source
            POSITION and the conditioning only -- never on the mechanism -- and its grid is fixed by
            list_D3[-1], so it is also independent of the query dt. That is what makes it safe to feed to
            a stage-2 residual (v3_stage2) without losing exact linearity in the source.
        inject (Step 4, opt-in): callable (layer_index, y) -> y applied after each post-branching layer,
            so stage 2 can add the projected basis inside the trunk without this forward being duplicated
            there. Both default to the no-op, so every running chain is bit-identical. '''
        B = x.shape[0]
        s = s.reshape(B, -1)
        if self.spectral_head and cond.shape[-1] == 5:
            # the output step is handled by the band-limited resampling: log(dt_hat / 0.1) (scaling.compute_scales,
            # entry 3) is not an input, so that any dt gives samples of the same continuous prediction. Training
            # at 50 Hz had this entry at 0, so trained checkpoints are unchanged at 50 Hz.
            cond = cond.clone()
            cond[:, 3] = 0
        t_arr, t_shift, spread, phys, polar_map = None, None, None, None, None
        x_full = x
        if self.geo_levels and x.shape[1] != int(self.D1s):
            r = x.shape[1] // int(self.D1s)
            assert x.shape[1] == r * int(self.D1s) and x.shape[2] == r * int(self.D2s), x.shape
            x = x[:, ::r, ::r, ::r]           # nested node sub-grid: the 32^3 array of the same realisation
        if self.arrival_feats or self.moveout_spread or self.source_phys or self.polar_feats:
            src = torch.stack([s[:, 0] * L_over_lam[:, 0], s[:, 1] * L_over_lam[:, 1], -s[:, 2] * L_over_lam[:, 2]], -1)
        if self.polar_feats:
            X_, Y_ = x.shape[1], x.shape[2]
            polar_map = compute_polar_feats(Y_, X_, src, L_over_lam, self.n_lambda_ref, x.device, x.dtype)
        if self.arrival_feats or self.moveout_spread or self.source_phys:   # dimensionless travel times: lengths in reference wavelengths, slowness in 1/V0
            tt = travel_times(torch.exp(x[..., 0].float()), src.float(), L=L_over_lam.float(), rec_order='yx',
                              return_cube=self.source_phys)     # one relaxation for all three options
            tp, ts = tt[0], tt[1]
            self.last_tt = (tp.detach(), ts.detach())
            if self.source_phys:
                phys = source_phys_from_cube(x[..., 0], src, L_over_lam, tt[2], self.n_lambda_ref,
                                             self.t_hat_ref, geo_yx=self.geo_yx)   # (B, N_PHYS, n1, n2, n3)
            if self.moveout_spread:
                X_, Y_ = x.shape[1], x.shape[2]
                Lw = L_over_lam.float()
                xg = (torch.arange(X_, device=x.device, dtype=torch.float32) + 0.5) * Lw[:, 0:1] / X_   # (B, X)
                yg = (torch.arange(Y_, device=x.device, dtype=torch.float32) + 0.5) * Lw[:, 1:2] / Y_   # (B, Y)
                dx = xg[:, None, :] - src[:, 0, None, None]                                  # (B, 1, X)
                dy = yg[:, :, None] - src[:, 1, None, None]                                  # (B, Y, 1)
                R = torch.sqrt(dx ** 2 + dy ** 2 + src[:, 2, None, None] ** 2)               # (B, Y, X) wavelengths
                # floor at half the smallest cell so a surface force directly under a receiver cannot divide by 0
                r_eps = 0.5 * (Lw / torch.tensor([X_, Y_, x.shape[3]], dtype=torch.float32,
                                                 device=x.device)).min(dim=1).values[:, None, None]
                R = R.clamp_min(r_eps)
                spread = (R.mean(dim=(1, 2), keepdim=True) / R).clamp(max=10.0).to(x.dtype)  # (B, Y, X)
                # 0.92 covers the ~4 % graph overestimate of travel_times; 0.75 periods of buffer before P
                t_shift = (0.92 * tp - 0.75).clamp_min(0.0).to(x.dtype)                      # (B, Y, X) periods
            if self.arrival_feats:
                # the heads predict in the MOVEOUT-ALIGNED frame when moveout_spread is on, so the arrivals they
                # are told about must be in that frame too: t_shift is removed from the trunk's time axis and
                # restored only after bandlimit_resample. Giving the heads unaligned arrivals would point them at
                # a sample index the aligned trace does not have the P onset at -- off by up to t_shift periods,
                # which is the whole moveout of the array. (arrival_feats and moveout_spread have never been on
                # together: B5/B6/B11 have no moveout, B13 has no arrival features. This makes the bundle safe.)
                if t_shift is not None:
                    t_arr = torch.stack([tp - t_shift.to(tp.dtype), ts - t_shift.to(tp.dtype)], -1).to(x.dtype)
                else:
                    t_arr = torch.stack([tp, ts], -1).to(x.dtype)                            # (B, Y, X, 2) periods
        x = x_full
        if self.geo_yx:
            x = x.transpose(1, 2)
            L_over_lam = L_over_lam[:, [1, 0, 2]]
        if self.geo_strict_g1:
            # Build band-limited continuous coordinates on fixed geo_alias_grid -> lowpass |k|<K -> resample to x.shape!
            M = int(self.geo_alias_grid)
            g_ref = self.get_grid((B, M, M, M, 1), L_over_lam, x.device).permute(0, 4, 1, 2, 3)
            g_ref = lowpass_3d_physical(g_ref, int(self.geo_k_cap), strict=True)
            grid = resample3d(g_ref, x.shape[1:4]).permute(0, 2, 3, 4, 1)
            x = self.P(torch.cat((x, grid), dim=-1)).permute(0, 4, 1, 2, 3)
            x = lowpass_3d_physical(x, int(self.geo_k_cap), strict=True)
        else:
            grid = self.get_grid(x.shape, L_over_lam, x.device)
            x = self.P(torch.cat((x, grid), dim=-1)).permute(0, 4, 1, 2, 3)
        if self.padding != 0:
            x = F.pad(x, [0, 0, 0, self.padding, 0, self.padding])

        for i in range(self.branching_index):
            x = self._run_layer(i, x)
        if self.geo_levels:
            x = resample3d(x, (int(self.D1s), int(self.D2s), int(self.D3s)))

        T_out = int(self.list_D3[-1]) if T_out is None else int(T_out)
        if self.cond_duration:   # window length in periods of fmax, relative to HEMEWS (6.4 s at 5 Hz)
            cond = torch.cat((cond, torch.log(T_out * dt_hat / self.t_hat_ref)[:, None]), dim=-1)
        if self.time_modes_physical:
            r = float((T_out * dt_hat / self.t_hat_ref).mean())     # one window length per batch
            for i in self.time_layers:
                self.spectral_layers[i].tscale = r
        sc = torch.cat((s[:, :3] if self.green_heads else s, cond), dim=-1)
        s1 = self.MLP1(sc).reshape(B, 1, self.T1, self.T2)
        s3 = self.modif_dim_source(self.Conv3(self.Conv2(s1).unsqueeze(1)))
        if self.source_phys:
            p = phys if phys.shape[-3:] == s3.shape[-3:] else \
                F.interpolate(phys.float(), size=tuple(s3.shape[-3:]), mode='trilinear', align_corners=False)
            s3 = s3 + self.phys_proj(p.to(s3.dtype))
        y = torch.cat((x + s3, x - s3, x * s3), dim=1)
        if self.polar_feats and polar_map is not None:
            pm = polar_map.permute(0, 3, 1, 2)                               # (B, 9, Y, X)
            if pm.shape[-2:] != y.shape[2:4]:
                pm = F.interpolate(pm.float(), size=tuple(y.shape[2:4]), mode='bilinear', align_corners=False).to(y.dtype)
            y = y + self.polar_trunk_proj(pm)[..., None]                     # broadcast across D3s

        for i in range(self.branching_index, self.n_layers):
            y = self._run_layer(i, y)
            if inject is not None:
                y = inject(i, y)
        if self.padding != 0:
            y = y[..., :-self.padding, :-self.padding, :]
        if self.latent_pst:
            y = self.pst(y, sc)

        if self.spectral_head:      # heads on the native grid of the trunk, resampled at the end
            dt_head = T_out * dt_hat / y.shape[-1]
        else:
            y = self.resample_time(y, T_out)
            dt_head = dt_hat
        yf = y.permute(0, 2, 3, 4, 1)                                    # (B, X, Y, T, 3w)
        X, Y, T = yf.shape[1:4]
        if self.use_time_features:
            tf = self.time_features(T, dt_head, yf.device)               # (B, T, F)
            tf = tf[:, None, None, :, :].expand(B, X, Y, T, tf.shape[-1])
            yf = torch.cat((yf, tf), dim=-1)
        arr_f = None
        if self.arrival_feats:
            arr_f = arrival_features(t_arr, T, dt_head)
            yf = torch.cat((yf, arr_f), dim=-1)

        if self.use_film:
            gb = self.film(sc).reshape(B, 3, 2, self.hidden_q)
            mods = [(gb[:, c, 0], gb[:, c, 1]) for c in range(3)]
        else:
            mods = [(None, None)] * 3
        if self.time_film and arr_f is not None:
            gbt = self.time_film_net(arr_f).reshape(B, X, Y, T, 3, 2, self.hidden_q)
            new_mods = []
            for c in range(3):
                gt, bt = gbt[..., c, 0, :], gbt[..., c, 1, :]
                if mods[c][0] is not None:
                    g0, b0 = mods[c]
                    gt = gt + g0[:, None, None, None, :]
                    bt = bt + b0[:, None, None, None, :]
                new_mods.append((gt, bt))
            mods = new_mods
        if self.polar_feats and polar_map is not None:
            gbp = self.polar_film_net(polar_map).reshape(B, X, Y, 1, 3, 2, self.hidden_q)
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
        uE = self.QE(yf, *mods[0])
        uN = self.QN(yf, *mods[1])
        uZ = self.QZ(yf, *mods[2])
        G = torch.stack((uE, uN, uZ), 1) if return_basis else None   # (B, 3, X, Y, T, n_basis), pre-contraction
        if self.green_heads:        # combine the basis Green's functions with the unit source vector
            w = s[:, 3:3 + self.green_heads][:, None, None, None, :]
            uE, uN, uZ = ((u_ * w).sum(-1, keepdim=True) for u_ in (uE, uN, uZ))
        if self.amp_head:
            g = self.gain(y, sc).exp()[:, :, :, None, :]                 # (B, X, Y, 1, 3)
            uE, uN, uZ = uE * g[..., 0:1], uN * g[..., 1:2], uZ * g[..., 2:3]
            if G is not None:   # the gain is mechanism-independent, so scaling the basis by it and then
                G = G * g.permute(0, 4, 1, 2, 3)[..., None]   # contracting is the same as the other order
        if self.spectral_head:      # exact band-limited resampling to T_out over the same window (periods)
            W = float(T_out * dt_hat.reshape(-1)[0])
            uE, uN, uZ = (bandlimit_resample(u_[..., 0], T_out, W, self.f_cut)[..., None] for u_ in (uE, uN, uZ))
        if self.moveout_spread:
            # the output step is the window over T_out, i.e. dt_hat -- NOT dt_head, which is the native
            # trunk step and differs from it whenever T_out is not the trunk length (the 100 Hz case).
            dts = float(dt_hat.reshape(-1)[0])
            uE, uN, uZ = (self._restore_moveout(u_, t_shift, spread, dts) for u_ in (uE, uN, uZ))
        return (uE, uN, uZ, G) if return_basis else (uE, uN, uZ)

    @staticmethod
    def _restore_moveout(u, t_shift, spread, dt_hat):
        ''' delay each receiver by its own t_shift and restore geometric spreading. Zero padded to 2 T so the
        circular shift cannot wrap; a pure phase ramp plus a per-receiver scalar, so no frequency content is
        created and an exactly band-limited input stays exactly band-limited. '''
        T = u.shape[-2]
        U = torch.fft.rfft(u[..., 0].float(), n=2 * T, dim=-1)
        f = torch.fft.rfftfreq(2 * T, dt_hat, device=u.device)                      # 1 / period
        U = U * torch.exp(-2j * math.pi * f * t_shift[..., None].float())
        y = torch.fft.irfft(U, n=2 * T, dim=-1)[..., :T]
        return (y * spread[..., None].float()).to(u.dtype)[..., None]
