"""Training objective and frequency diagnostics for MIFNO_ND (fit of the late, small, high-frequency wiggles).

All tensors are (B, X, Y, T, 1), in dimensionless units u/U.

  objective = sum over E, N, Z of
        rel_global                     relative L1, normalised by the sample mean |u|   (original MIFNO loss)
      + w_trace * rel_trace            relative L1 per trace, scale floored at floor * sample mean
                                       -> weak receivers and late coda are not drowned by the main pulse
      + w_dt    * rel_global(du/dt)    relative L1 of the time derivative: weights the error by ~2 pi f
      + w_stft  * multi-resolution STFT loss (spectral convergence + log-magnitude), phase-free:
                                       penalises missing energy, i.e. smoothed-out wiggles
      + w_env   * log-envelope loss    |log env(p) - log env(t)|, env = RMS over short windows, floored at
                                       env_floor * RMS of the true trace: phase-free and the same weight for
                                       every receiver whatever its amplitude. A pointwise loss rewards damping
                                       what cannot be timed exactly (far receivers, coda); this term does not.
      + w_bsp   * log binned spectral power (BSP; Chakraborty et al. 2025, arXiv:2502.00472, log variant of
                                       Khodakarami et al. 2026, arXiv:2602.19265): RMS over (frequency x horizontal
                                       wavenumber) bins of log E_pred - log E_true, E = energy of the 3D FFT
                                       (receivers x, y and time) averaged in each bin. Phase-free, scale-free.
      + w_corr  * cross-correlation regularisation of the surface snapshots (Genuist, Savin, Gatti & Clouteau
                                       2025, arXiv:2505.24145, Eq. 21): || u'(tau) (x) u'(tau-lag) - same for the
                                       prediction ||_F^2 over all receiver pairs and components, summed over tau and
                                       divided by the same sum for the truth. centre='pair': u' = u - mean of the two
                                       snapshots (as in the paper) -> snapshot increments; 'none': raw snapshots.
      + w_causal* causal weighting along each trace (Wang, Sankaran & Perdikaris 2024, CMAME 421, 116813):
                                       per-trace relative L1 in time chunks, chunk k weighted by
                                       exp(-eps * mean error of the chunks before k) (no gradient through the
                                       weights) -> the onset of each trace is fitted before what follows it.
      + w_h1    * relative H1: mean of ||D(p - t)|| / ||D t|| (L2) for D = identity, d/dx, d/dy, d/dt
                                       (finite differences over the receiver grid and time).
"""
import torch.nn.functional as F
import torch

BANDS_HZ = (0., 1., 2., 3., 4., 5., 25.)


def _scale(t, eps=1e-6):
    return t.abs().mean(dim=(1, 2, 3, 4), keepdim=True) + eps


def _ext(scale, t):
    ''' per-sample scale (B,) given from outside (e.g. full-window mean |u| for cropped windows) '''
    return scale.reshape(-1, *([1] * (t.ndim - 1))) + 1e-6


def rel_global(p, t, scale=None):
    sc = _scale(t) if scale is None else _ext(scale, t)
    return ((p - t).abs() / sc).mean()


def rel_trace(p, t, floor=0.1, scale=None):
    ref = _scale(t) if scale is None else _ext(scale, t)
    sc = torch.maximum(t.abs().mean(dim=(3, 4), keepdim=True), floor * ref)
    return ((p - t).abs() / sc).mean()


def rel_dt(p, t):
    return rel_global(p.diff(dim=3), t.diff(dim=3))


def stft_loss(p, t, n_ffts=(32, 64, 128), floor=1e-2):
    B, X, Y, T, _ = t.shape
    p2, t2 = p[..., 0].reshape(-1, T), t[..., 0].reshape(-1, T)
    loss = 0.
    for n in n_ffts:
        w = torch.hann_window(n, device=t.device, dtype=t.dtype)
        Sp = torch.stft(p2, n, hop_length=n // 4, window=w, return_complex=True).abs()
        St = torch.stft(t2, n, hop_length=n // 4, window=w, return_complex=True).abs()
        Sp, St = Sp.reshape(B, -1), St.reshape(B, -1)
        sc = (torch.linalg.vector_norm(St - Sp, dim=1) / (torch.linalg.vector_norm(St, dim=1) + 1e-12)).mean()
        eps = floor * St.mean(dim=1, keepdim=True) + 1e-12
        lm = (torch.log(St + eps) - torch.log(Sp + eps)).abs().mean()
        loss = loss + sc + lm
    return loss / len(n_ffts)


def env_loss(p, t, win=16, floor=0.03):
    ''' mean over traces and windows of |log env_p - log env_t| (env: RMS over windows of win samples, hop win/2) '''
    B, X, Y, T, _ = t.shape
    p2, t2 = p[..., 0].reshape(-1, 1, T), t[..., 0].reshape(-1, 1, T)
    ep = F.avg_pool1d(p2 ** 2, win, stride=win // 2).clamp_min(0).sqrt()
    et = F.avg_pool1d(t2 ** 2, win, stride=win // 2).clamp_min(0).sqrt()
    fl = floor * t2.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6 * t2.abs().mean()
    return (torch.log(ep + fl) - torch.log(et + fl)).abs().mean()


F_EDGES = tuple(0.1 * i for i in range(13))          # temporal frequency in units of fmax: 0 ... 1.2 fmax
K_EDGES = (0., 1., 2., 3., 4., 6., 8., 11., 16., 23.)   # horizontal wavenumber, in cycles per receiver line


def _bsp_bins(X, Y, T, dt_hat, device):
    ''' bin index (or -1) of every coefficient of rfftn over (x, y, t), and the number of bins '''
    key = (X, Y, T, round(float(dt_hat), 8), str(device))
    if key not in _bsp_bins.cache:
        kx = torch.fft.fftfreq(X, device=device) * X
        ky = torch.fft.fftfreq(Y, device=device) * Y
        f = torch.fft.rfftfreq(T, d=float(dt_hat), device=device)          # cycles per period of fmax
        kh = torch.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
        ik = torch.bucketize(kh, torch.tensor(K_EDGES, device=device), right=True) - 1
        jf = torch.bucketize(f, torch.tensor(F_EDGES, device=device), right=True) - 1
        nk, nf = len(K_EDGES) - 1, len(F_EDGES) - 1
        ok = (ik[:, :, None] >= 0) & (ik[:, :, None] < nk) & (jf[None, None, :] >= 0) & (jf[None, None, :] < nf)
        idx = torch.where(ok, ik[:, :, None] * nf + jf[None, None, :], torch.full_like(ok, -1, dtype=torch.long))
        idx = idx.reshape(-1)
        cnt = torch.bincount(idx[idx >= 0], minlength=nk * nf).clamp_min(1)
        _bsp_bins.cache[key] = (idx, cnt, nk * nf)
    return _bsp_bins.cache[key]


_bsp_bins.cache = {}


def binned_spectrum(u, dt_hat):
    ''' u: (B, X, Y, T, 1) -> (B, n_bins) mean energy |rfftn(u)|^2 in each (wavenumber, frequency) bin '''
    B, X, Y, T, _ = u.shape
    E = torch.fft.rfftn(u[..., 0].float(), dim=(1, 2, 3)).abs().pow(2).reshape(B, -1)
    idx, cnt, n = _bsp_bins(X, Y, T, dt_hat, u.device)
    m = idx >= 0
    out = torch.zeros(B, n, device=u.device, dtype=E.dtype).index_add_(1, idx[m], E[:, m])
    return out / cnt


def bsp_loss(p, t, dt_hat=0.1, floor=1e-4):
    ''' RMS over bins of log(E_p + eps) - log(E_t + eps), eps = floor * mean bin energy of the target (per sample);
    mean over the batch '''
    Ep, Et = binned_spectrum(p, dt_hat), binned_spectrum(t, dt_hat)
    eps = floor * Et.mean(dim=1, keepdim=True) + 1e-30
    return (torch.log(Ep + eps) - torch.log(Et + eps)).pow(2).mean(dim=1).sqrt().mean()


def corr_loss(P, Tt, lag=1, centre='pair'):
    ''' P, Tt: (B, X, Y, T, C). ||a (x) b - c (x) d||_F^2 = |a|^2|b|^2 + |c|^2|d|^2 - 2 (a.c)(b.d) (no N^2 tensor);
    a, b: true snapshots at tau, tau - lag (flattened over receivers and components), c, d: predicted '''
    B, T = Tt.shape[0], Tt.shape[3]
    p = P.permute(0, 3, 1, 2, 4).reshape(B, T, -1)
    t = Tt.permute(0, 3, 1, 2, 4).reshape(B, T, -1)
    if centre == 'pair':        # u' = u - (u(tau) + u(tau - lag)) / 2: +/- half the increment
        a = 0.5 * (t[:, lag:] - t[:, :-lag]); c = 0.5 * (p[:, lag:] - p[:, :-lag])
        b, d = -a, -c
    else:
        a, b, c, d = t[:, lag:], t[:, :-lag], p[:, lag:], p[:, :-lag]
    aa, bb, cc, dd = (a * a).sum(-1), (b * b).sum(-1), (c * c).sum(-1), (d * d).sum(-1)
    D = aa * bb + cc * dd - 2 * (a * c).sum(-1) * (b * d).sum(-1)              # (B, T - lag), >= 0
    return (D.sum(1) / (aa * bb).sum(1).clamp_min(1e-30)).mean()


def causal_loss(p, t, chunks=32, eps=5., floor=0.1, scale=None):
    ''' per-trace relative L1 (scale as rel_trace) in `chunks` time chunks, causal weights per trace '''
    ref = _scale(t) if scale is None else _ext(scale, t)
    sc = torch.maximum(t.abs().mean(dim=(3, 4), keepdim=True), floor * ref)
    e = ((p - t).abs() / sc)[..., 0]                                             # (B, X, Y, T)
    B, X, Y, T = e.shape
    n = T // chunks
    L = e[..., :chunks * n].reshape(B, X, Y, chunks, n).mean(-1)                  # (B, X, Y, K)
    w = torch.exp(-eps * (torch.cumsum(L, -1) - L) / chunks).detach()
    return (w * L).mean()


def h1_loss(p, t):
    e, u = (p - t)[..., 0], t[..., 0]                                             # (B, X, Y, T)
    floor = 1e-2 * u.pow(2).sum(dim=(1, 2, 3)).sqrt() + 1e-12                     # a derivative of ~0 (uniform field)
    out = 0.
    for D in (lambda z: z, lambda z: z.diff(dim=1), lambda z: z.diff(dim=2), lambda z: z.diff(dim=3)):
        num = D(e).pow(2).sum(dim=(1, 2, 3)).sqrt()
        den = D(u).pow(2).sum(dim=(1, 2, 3)).sqrt() + floor
        out = out + (num / den).mean()
    return out / 4


def band_loss(p, t, dt_hat=0.1, df=0.1, f_top=1.0, rel_floor=1e-3):
    ''' v3: per-band relative complex spectral error. Bands of width df (periods^-1, 0.1 = 0.5 Hz at fmax 5 Hz) up to
    f_top: sqrt(sum |P - T|^2 / sum |T|^2) over the receivers and frequencies of a band, averaged over the bands that
    hold at least rel_floor of the strongest band's energy. Phase-aware, and every band counts equally, so the
    relative error after convolution with any source time function stays the same. '''
    n = p.shape[3]
    P = torch.fft.rfft(p[..., 0].float(), dim=3)
    Tf = torch.fft.rfft(t[..., 0].float(), dim=3)
    f = torch.arange(P.shape[3], device=p.device, dtype=torch.float32) / (n * dt_hat)
    e = (P - Tf).abs() ** 2
    r = Tf.abs() ** 2
    E, R = [], []
    lo = 0.0
    while lo < f_top - 1e-9:
        m = (f >= lo) & (f < lo + df)
        if m.any():
            E.append(e[..., m].sum(dim=(1, 2, 3)))
            R.append(r[..., m].sum(dim=(1, 2, 3)))
        lo += df
    E, R = torch.stack(E, 1), torch.stack(R, 1)
    valid = (R > rel_floor * R.max(dim=1, keepdim=True).values).float()
    return (torch.sqrt(E / (R + 1e-30)) * valid).sum() / valid.sum().clamp(min=1.)


def prior_env_loss(p, t, tp, ts, src_norm, dt_hat=0.1, Lx=9600.0, fmax=5.0, T_src_s=0.5, floor=0.05):
    ''' Filippo's physics-based stochastic ground-motion envelope prior weight (zero wavefield knowledge):
        E(x_r, t) = max(floor, H(t - 0.92 * T_P) * (R_bar / R) * exp(-max(0, t - T_S) / tau_d))
        with tau_d = T_src + 0.05 * R_km (Boore/Saragoni-Hart duration), normalised to mean 1 per sample.
        Returns mean over batch of (|p - t| / E) / _scale(t). '''
    B, Y, X, T, _ = t.shape
    dev = t.device
    # Receiver coordinates in meters [y, x]
    xr = (torch.arange(X, device=dev, dtype=torch.float32) + 0.5) * (Lx / X)
    yr = (torch.arange(Y, device=dev, dtype=torch.float32) + 0.5) * (Lx / Y)
    sx = src_norm[:, 0].float() * Lx
    sy = src_norm[:, 1].float() * Lx
    sz = -src_norm[:, 2].float() * Lx
    dx = xr[None, None, :] - sx[:, None, None]
    dy = yr[None, :, None] - sy[:, None, None]
    R = torch.sqrt(dx ** 2 + dy ** 2 + sz[:, None, None] ** 2).clamp_min(150.0)  # (B, Y, X) meters
    R_bar = R.mean(dim=(1, 2), keepdim=True)
    spread = (R_bar / R).clamp(max=10.0)
    # Time axis in periods of fmax (matching tp, ts from travel_times!)
    dt_h = dt_hat.float().reshape(-1, 1, 1, 1) if torch.is_tensor(dt_hat) else float(dt_hat)
    t_ax = torch.arange(T, device=dev, dtype=torch.float32)[None, None, None, :] * dt_h  # (B or 1, 1, 1, T)
    tau_d_s = T_src_s + 0.05 * (R / 1000.0)  # seconds (Boore/Saragoni-Hart duration)
    tau_d_hat = (tau_d_s * fmax).unsqueeze(-1)  # periods of fmax
    onset = (t_ax >= 0.92 * tp.float().unsqueeze(-1)).float()
    decay = torch.exp(-(t_ax - ts.float().unsqueeze(-1)).clamp_min(0.0) / tau_d_hat.clamp_min(0.5))
    E = torch.clamp(onset * spread.unsqueeze(-1) * decay, min=floor)
    E = E / E.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    sc = _scale(t)
    w = (1.0 / E).unsqueeze(-1).to(t.dtype)
    # Normalise weight so mean(w) == 1 per sample -> clean comparable magnitude to rel_global!
    w = w / w.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return (((p - t).abs() * w) / sc).mean()


def agc_loss(p, t, win=25, floor=0.1):
    ''' v3: relative L1 after automatic gain control. The error at each time is divided by the running RMS of the
    true trace (window win samples, odd), floored at floor x the trace's largest running RMS: late arrivals and far
    receivers count as much as the main pulse. Mean over samples of sum(|p - t| w) / sum(|t| w). '''
    tt, pp = t[..., 0], p[..., 0]
    B, X, Y, n = tt.shape
    env = torch.sqrt(F.avg_pool1d((tt.float() ** 2).reshape(-1, 1, n), win, stride=1, padding=win // 2,
                                  count_include_pad=False)).reshape(B, X, Y, -1)[..., :n]
    w = 1.0 / (env + floor * env.amax(dim=-1, keepdim=True) + 1e-12)
    num = ((pp - tt).abs() * w).sum(dim=(1, 2, 3))
    den = (tt.abs() * w).sum(dim=(1, 2, 3)) + 1e-12
    return (num / den).mean()


def objective(pred, targ, w_trace=0., w_dt=0., w_stft=0., trace_floor=0.1, scales=None, w_env=0., env_win=16,
              w_global=1., w_bsp=0., dt_hat=0.1, w_corr=0., corr_lag=1, corr_centre='pair',
              w_causal=0., causal_eps=5., causal_chunks=32, w_h1=0., w_band=0., band_df=0.1, w_agc=0., agc_win=25,
              agc_floor=0.1):
    ''' pred, targ: tuples (E, N, Z). scales: optional (B, 3) per-sample, per-component amplitude used instead
    of the mean |targ| of the window (time-cropped training: a window that ends before the main arrivals
    must not get an enormous weight). Returns (total, dict of the four terms summed over components) '''
    terms = {'global': 0., 'trace': 0., 'dt': 0., 'stft': 0., 'env': 0., 'bsp': 0., 'corr': 0., 'causal': 0., 'h1': 0.,
             'band': 0., 'agc': 0.}
    for c, (p, t) in enumerate(zip(pred, targ)):
        sc = None if scales is None else scales[:, c]
        terms['global'] = terms['global'] + rel_global(p, t, sc)
        if w_trace > 0:
            terms['trace'] = terms['trace'] + rel_trace(p, t, trace_floor, sc)
        if w_dt > 0:
            terms['dt'] = terms['dt'] + rel_dt(p, t)
        if w_stft > 0:
            terms['stft'] = terms['stft'] + stft_loss(p, t)
        if w_env > 0:
            terms['env'] = terms['env'] + env_loss(p, t, env_win)
        if w_bsp > 0:
            terms['bsp'] = terms['bsp'] + bsp_loss(p, t, dt_hat)
        if w_causal > 0:
            terms['causal'] = terms['causal'] + causal_loss(p, t, causal_chunks, causal_eps, trace_floor, sc)
        if w_h1 > 0:
            terms['h1'] = terms['h1'] + h1_loss(p, t)
        if w_band > 0:
            terms['band'] = terms['band'] + band_loss(p, t, dt_hat, band_df)
        if w_agc > 0:
            terms['agc'] = terms['agc'] + agc_loss(p, t, agc_win, agc_floor)
    if w_corr > 0:                  # all components together: the snapshot is the 3-component surface wavefield
        terms['corr'] = corr_loss(torch.cat(pred, -1), torch.cat(targ, -1), corr_lag, corr_centre)
    total = (w_global * terms['global'] + w_trace * terms['trace'] + w_dt * terms['dt'] + w_stft * terms['stft']
             + w_env * terms['env'] + w_bsp * terms['bsp'] + w_corr * terms['corr'] + w_causal * terms['causal']
             + w_h1 * terms['h1'] + w_band * terms['band'] + w_agc * terms['agc'])
    return total, terms


class BandStats:
    ''' Accumulates, per frequency band and over a dataset:
          nrmse  = sqrt( sum |F(p - t)|^2 / sum |F(t)|^2 )    relative error energy in the band
          ratio  = sum |F(p)|^2 / sum |F(t)|^2                  < 1: the band is under-predicted (smoothing)
        sums are over samples (each sample normalised by its own mean |t|), receivers and components. '''

    def __init__(self, dt=0.02, bands=BANDS_HZ):
        self.dt, self.bands = dt, bands
        self.err = torch.zeros(len(bands) - 1, dtype=torch.float64)
        self.pp = torch.zeros_like(self.err)
        self.tt = torch.zeros_like(self.err)

    @torch.no_grad()
    def update(self, pred, targ):
        for p, t in zip(pred, targ):
            s = _scale(t)
            p, t = (p / s)[..., 0].float(), (t / s)[..., 0].float()
            T = t.shape[-1]
            f = torch.fft.rfftfreq(T, self.dt).to(t.device)
            Fp, Ft = torch.fft.rfft(p, dim=-1), torch.fft.rfft(t, dim=-1)
            e = (Fp - Ft).abs().pow(2).sum(dim=(0, 1, 2))
            pp, tt = Fp.abs().pow(2).sum(dim=(0, 1, 2)), Ft.abs().pow(2).sum(dim=(0, 1, 2))
            for b, (lo, hi) in enumerate(zip(self.bands[:-1], self.bands[1:])):
                m = (f >= lo) & (f < hi)
                self.err[b] += e[m].sum().item()
                self.pp[b] += pp[m].sum().item()
                self.tt[b] += tt[m].sum().item()

    def result(self):
        lab = [f'{lo:g}-{hi:g}' for lo, hi in zip(self.bands[:-1], self.bands[1:])]
        lab[-1] = f'>{self.bands[-2]:g}'
        nrmse = (self.err / self.tt.clamp_min(1e-30)).sqrt().tolist()
        ratio = (self.pp / self.tt.clamp_min(1e-30)).tolist()
        frac = (self.tt / self.tt.sum()).tolist()
        return {'bands_hz': lab, 'nrmse': nrmse, 'energy_ratio': ratio, 'energy_fraction': frac}
