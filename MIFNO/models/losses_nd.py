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


def objective(pred, targ, w_trace=0., w_dt=0., w_stft=0., trace_floor=0.1, scales=None, w_env=0., env_win=16,
              w_global=1.):
    ''' pred, targ: tuples (E, N, Z). scales: optional (B, 3) per-sample, per-component amplitude used instead
    of the mean |targ| of the window (time-cropped training: a window that ends before the main arrivals
    must not get an enormous weight). Returns (total, dict of the four terms summed over components) '''
    terms = {'global': 0., 'trace': 0., 'dt': 0., 'stft': 0., 'env': 0.}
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
    total = (w_global * terms['global'] + w_trace * terms['trace'] + w_dt * terms['dt'] + w_stft * terms['stft']
             + w_env * terms['env'])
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
