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
except ImportError:
    from MIFNO.models.v3_ops import travel_times, arrival_features, bandlimit_resample
try:
    from utils_ffno import WNLinear, FactorizedSpectralConv3d, ModifyDimensions3d
    from scaling import COND_DIM, N_LAMBDA_REF, T_HAT_REF
except ImportError:
    from MIFNO.models.utils_ffno import WNLinear, FactorizedSpectralConv3d, ModifyDimensions3d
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
            shape = (h.shape[0],) + (1,) * (h.ndim - 2) + (h.shape[-1],)
            h = h * (1 + gamma.reshape(shape)) + beta.reshape(shape)
        return self.fc2(F.gelu(h))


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
                 time_modes_physical=False, geo_yx=False, arrival_feats=False, spectral_head=False, f_cut=1.2,
                 green_heads=0):
        super().__init__()
        # v3 options. geo_yx: the geology arrays are [x, y, z] but the receiver grids [y, x] (HEMEWS convention,
        # verified with travel times): transpose the geology to the receiver layout before the first layer.
        # arrival_feats: P and S first-arrival times (periods of fmax) computed from the inputs, given to the Q heads
        # as time measured from each receiver's arrivals. spectral_head: heads on the native time grid, then exact
        # band-limited resampling (below f_cut periods^-1) to the requested length: any dt / shorter window is exact.
        self.geo_yx, self.arrival_feats, self.spectral_head, self.f_cut = geo_yx, arrival_feats, spectral_head, f_cut
        # green_heads = n > 0: neural Green's function, linear in the source. The source branch and FiLM see the source
        # position (+ conditioning) only; each head returns n basis channels (6 unit moment-tensor components, then 3
        # force directions) and the output is their combination with the source vector s[3:3+n]: exact superposition and
        # sign symmetry, any mechanism (or force) from one evaluation of the trunk.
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
                ff_weight_norm=True, n_ff_layers=2, layer_norm=False, use_fork=False, dropout=0.0))
            self.modif_layers.append(ModifyDimensions3d(self.list_D1[i], self.list_D2[i], self.list_D3[i], w, w))
        if self.hfs_patch > 0:     # one HFS after every Fourier layer (patch along x, y and the third axis)
            P_ = self.hfs_patch
            self.hfs = nn.ModuleList([HFS(width if i < branching_index else 3 * width, (P_, P_, P_))
                                      for i in range(n_layers)])

        # Source branch (as MIFNO_3D) fed with [unit mechanism, conditioning]
        bi = branching_index - 1
        self.D1s, self.D2s, self.D3s = self.list_D1[bi], self.list_D2[bi], self.list_D3[bi]
        self.T1, self.T2, self.T3 = 2 * list_M1[bi], 2 * list_M2[bi], 2 * list_M3[bi]
        src_in = 3 if self.green_heads else source_dim
        self.MLP1 = nn.Sequential(nn.Linear(src_in + cond_dim, 128), nn.ReLU(),
                                  nn.Linear(128, self.T1 * self.T2))
        self.Conv2 = nn.Sequential(nn.Conv2d(1, 8, kernel_size=3, padding='same'), nn.ReLU(),
                                   nn.Conv2d(8, self.T3, kernel_size=3, padding='same'))
        self.Conv3 = nn.Sequential(nn.Conv3d(1, width // 2, kernel_size=3, padding='same'), nn.ReLU(),
                                   nn.Conv3d(width // 2, width, kernel_size=3, padding='same'))
        self.modif_dim_source = ModifyDimensions3d(self.D1s, self.D2s, self.D3s, width, width)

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

    # ---------------------------------------------------------------- encodings
    def get_grid(self, shape, L_over_lam, device):
        ''' coordinates in wavelengths / n_lambda_ref, per sample. L_over_lam: (B, 3) '''
        B, n1, n2, n3 = shape[0], shape[1], shape[2], shape[3]
        axes = []
        for k, n in enumerate((n1, n2, n3)):
            lin = torch.linspace(0, 1, n, device=device)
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
        if self.hfs_patch > 0:
            x = self.hfs[i](x)
        return x

    def _run_layer(self, i, x):
        ''' Fourier layer i, with activation checkpointing when enabled (memory for wider models) '''
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(self._layer, i, x, use_reentrant=False)
        return self._layer(i, x)

    def forward(self, x, s, cond, L_over_lam, dt_hat, T_out=None):
        ''' x: (B, X, Y, Z, 1) log(Vs/V0); s: (B, 1, source_dim); cond: (B, cond_dim);
        L_over_lam: (B, 3) domain size in reference wavelengths; dt_hat: (B,) output time step in periods '''
        B = x.shape[0]
        s = s.reshape(B, -1)
        if self.spectral_head and cond.shape[-1] == 5:
            # the output step is handled by the band-limited resampling: log(dt_hat / 0.1) (scaling.compute_scales,
            # entry 3) is not an input, so that any dt gives samples of the same continuous prediction. Training
            # at 50 Hz had this entry at 0, so trained checkpoints are unchanged at 50 Hz.
            cond = cond.clone()
            cond[:, 3] = 0
        t_arr = None
        if self.arrival_feats:    # dimensionless travel times: lengths in reference wavelengths, slowness in 1/V0
            src = torch.stack([s[:, 0] * L_over_lam[:, 0], s[:, 1] * L_over_lam[:, 1], -s[:, 2] * L_over_lam[:, 2]], -1)
            tp, ts = travel_times(torch.exp(x[..., 0].float()), src.float(), L=L_over_lam.float(), rec_order='yx')
            t_arr = torch.stack([tp, ts], -1).to(x.dtype)                                    # (B, Y, X, 2) periods
        if self.geo_yx:
            x = x.transpose(1, 2)
            L_over_lam = L_over_lam[:, [1, 0, 2]]
        grid = self.get_grid(x.shape, L_over_lam, x.device)
        x = self.P(torch.cat((x, grid), dim=-1)).permute(0, 4, 1, 2, 3)
        if self.padding != 0:
            x = F.pad(x, [0, 0, 0, self.padding, 0, self.padding])

        for i in range(self.branching_index):
            x = self._run_layer(i, x)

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
        y = torch.cat((x + s3, x - s3, x * s3), dim=1)

        for i in range(self.branching_index, self.n_layers):
            y = self._run_layer(i, y)
        if self.padding != 0:
            y = y[..., :-self.padding, :-self.padding, :]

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
        if self.arrival_feats:
            yf = torch.cat((yf, arrival_features(t_arr, T, dt_head)), dim=-1)

        if self.use_film:
            gb = self.film(sc).reshape(B, 3, 2, self.hidden_q)
            mods = [(gb[:, c, 0], gb[:, c, 1]) for c in range(3)]
        else:
            mods = [(None, None)] * 3
        uE = self.QE(yf, *mods[0])
        uN = self.QN(yf, *mods[1])
        uZ = self.QZ(yf, *mods[2])
        if self.green_heads:        # combine the basis Green's functions with the unit source vector
            w = s[:, 3:3 + self.green_heads][:, None, None, None, :]
            uE, uN, uZ = ((u_ * w).sum(-1, keepdim=True) for u_ in (uE, uN, uZ))
        if self.amp_head:
            g = self.gain(y, sc).exp()[:, :, :, None, :]                 # (B, X, Y, 1, 3)
            uE, uN, uZ = uE * g[..., 0:1], uN * g[..., 1:2], uZ * g[..., 2:3]
        if self.spectral_head:      # exact band-limited resampling to T_out over the same window (periods)
            W = float(T_out * dt_hat.reshape(-1)[0])
            uE, uN, uZ = (bandlimit_resample(u_[..., 0], T_out, W, self.f_cut)[..., None] for u_ in (uE, uN, uZ))
        return uE, uN, uZ
