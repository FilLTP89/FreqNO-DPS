"""MIFNO v3 operations.

  travel_times          first-arrival P and S times at the surface receivers, from the 3D geology (GPU, batched)
  arrival_features      time features measured from each receiver's predicted P and S arrivals
  stf_spectrum          moment-rate spectrum of a source time function file (ramp family of gen_sample.py)
  output_layer          known linear output layer: Green's function x source spectrum x 5 Hz Butterworth (filtfilt)
  bandlimit_resample    exact band-limited resampling of a time series to any length over the same window

Geometry (HEMEWS-3D conventions, see HEMEW3D-main/simulation/v2/globalvars_v2.py):
  geology nodes  x_i = i * Lx / X,  y_j = j * Ly / Y,  z_k = -Lz + k * Lz / Z   (k = 0 at the bottom; the free
                 surface z = 0 lies half... one node spacing above the top node)
  receivers      x = (i + 1/2) Lx / X, y = (j + 1/2) Ly / Y, z = 0
Receiver grids returned here are indexed [i_x, i_y] in the geology frame; `rec_order='yx'` transposes them to the
trace layout [i_y, i_x] (uE/uN/uZ of the MIFNO samples).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

VP_VS = 1.7
_OFFS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]


@torch.no_grad()
def travel_times(vs, src, L=(9600., 9600., 9600.), n_iter=56, vp_vs=VP_VS, rec_order='yx', r_init=1.8,
                 return_cube=False):
    ''' vs: (B, X, Y, Z) wave speed at the geology nodes; src: (B, 3) source (x, y, z), z < 0; L: domain size (x, y, z),
    a tuple or a (B, 3) tensor, in the length unit of src (m with vs in m/s -> seconds; reference wavelengths with
    vs / V0 -> periods of fmax). Returns (T_P, T_S): (B, 32, 32) first-arrival times at the surface receivers.
    Shortest paths on the 26-neighbour node graph (Bellman-Ford relaxation; edge time = length x mean slowness of
    its two nodes), started from straight rays to the nodes within r_init cells of the source. Accuracy: the
    graph metric overestimates straight distances by at most ~4 % between stencil directions.
    return_cube: also return the full 3D S cube (B, X, Y, Z) that the relaxation already computes and the
    surface slice throws away -- the field @source_phys injects. Off by default, so every existing caller
    is bit-identical. '''
    B, X, Y, Z = vs.shape
    dev, dt_ = vs.device, torch.float32
    Lt = torch.as_tensor(L, dtype=dt_, device=dev).reshape(-1, 3).expand(B, 3)
    h = Lt / torch.tensor([X, Y, Z], dtype=dt_, device=dev)                       # (B, 3) node spacing
    hx, hy, hz = (h[:, q, None, None, None] for q in range(3))
    gx = torch.arange(X, device=dev, dtype=dt_)[None, :, None, None] * hx
    gy = torch.arange(Y, device=dev, dtype=dt_)[None, None, :, None] * hy
    gz = -Lt[:, 2, None, None, None] + torch.arange(Z, device=dev, dtype=dt_)[None, None, None, :] * hz
    lens = {o: torch.sqrt((o[0] * hx) ** 2 + (o[1] * hy) ** 2 + (o[2] * hz) ** 2) for o in _OFFS}   # (B, 1, 1, 1)
    d = torch.sqrt((gx - src[:, 0, None, None, None]) ** 2 + (gy - src[:, 1, None, None, None]) ** 2
                   + (gz - src[:, 2, None, None, None]) ** 2)
    ii = torch.clamp(torch.round(src[:, 0] / h[:, 0]).long(), 0, X - 1)
    jj = torch.clamp(torch.round(src[:, 1] / h[:, 1]).long(), 0, Y - 1)
    kk = torch.clamp(torch.round((src[:, 2] + Lt[:, 2]) / h[:, 2]).long(), 0, Z - 1)
    near = d <= r_init * h.max(dim=1).values[:, None, None, None]
    out = []
    for slow in (1.0 / vs.to(dt_),):          # S only: vp = vp_vs * vs everywhere, so T_P = T_S / vp_vs
        s_src = slow[torch.arange(B, device=dev), ii, jj, kk]
        T = torch.where(near, d * 0.5 * (slow + s_src[:, None, None, None]), torch.full_like(d, float('inf')))
        Sp = F.pad(slow[:, None], (1, 1, 1, 1, 1, 1), mode='replicate')[:, 0]
        for _ in range(n_iter):
            Tp = F.pad(T[:, None], (1, 1, 1, 1, 1, 1), value=float('inf'))[:, 0]
            T_new = T
            for o in _OFFS:
                a, b, c = o
                Tn = Tp[:, 1 - a:1 - a + X, 1 - b:1 - b + Y, 1 - c:1 - c + Z]
                Sn = Sp[:, 1 - a:1 - a + X, 1 - b:1 - b + Y, 1 - c:1 - c + Z]
                T_new = torch.minimum(T_new, Tn + lens[o] * 0.5 * (slow + Sn))
            if torch.equal(T_new, T):
                break
            T = T_new
        # receivers: bilinear in (x, y) between the top nodes, plus the vertical time from the top node to z = 0
        top, s_top = T[..., -1], slow[..., -1]                                     # (B, X, Y)
        topp = F.pad(top[:, None], (0, 1, 0, 1), mode='replicate')[:, 0]
        stp = F.pad(s_top[:, None], (0, 1, 0, 1), mode='replicate')[:, 0]
        avg = lambda q: 0.25 * (q[:, :-1, :-1] + q[:, 1:, :-1] + q[:, :-1, 1:] + q[:, 1:, 1:])
        t_rec = avg(topp) + avg(stp) * h[:, 2, None, None]                           # receivers (i + 1/2, j + 1/2)
        out.append(t_rec.transpose(1, 2) if rec_order == 'yx' else t_rec)
    if return_cube:
        return out[0] / vp_vs, out[0], T   # T_P, T_S at the receivers and the 3D S cube at the nodes
    return out[0] / vp_vs, out[0]        # (T_P, T_S); measured rho(T_P, T_S) = 1.0000, so one pass suffices


def arrival_features(t_arr, T, dt_hat, freqs=(0.125, 0.25, 0.5, 1.0), width=0.5, span=32.0):
    ''' t_arr: (B, X, Y, 2) P and S arrival times in periods of fmax; T samples of step dt_hat (periods).
    Returns (B, X, Y, T, 2 * (2 + 2 * len(freqs))): for each phase, with tau = t - t_arrival:
    a soft onset sigmoid(tau / width), clamp(tau, -4, span) / span, and sin/cos(2 pi f tau) x onset. '''
    t = torch.arange(T, device=t_arr.device, dtype=t_arr.dtype)[None, None, None, :] * dt_hat[:, None, None, None]
    feats = []
    for p in range(t_arr.shape[-1]):
        tau = t - t_arr[..., p:p + 1]
        on = torch.sigmoid(tau / width)
        feats += [on, tau.clamp(-4.0, span) / span]
        for f in freqs:
            ang = 2 * math.pi * f * tau
            feats += [torch.sin(ang) * on, torch.cos(ang) * on]
    return torch.stack(feats, dim=-1)


def stf_spectrum(path, f_hz, t_max=8.0):
    ''' moment-rate spectrum (complex, unit area) of a source time function file (t [s], s(t)) at f_hz (array, Hz).
    The phase reference is the file's time origin (OUTPUT_T0 of the simulations = onset of the ramp). '''
    r = np.loadtxt(path)
    t, s = r[:, 0], r[:, 1]
    keep = t < t_max
    t, d = t[keep], np.gradient(s, t)[keep]
    dt = t[1] - t[0]
    f_hz = np.asarray(f_hz, dtype=np.float64)
    out = np.empty(f_hz.shape, complex)
    for i0 in range(0, f_hz.size, 256):
        ff = f_hz.ravel()[i0:i0 + 256]
        out.ravel()[i0:i0 + 256] = (d[None, :] * np.exp(-2j * np.pi * ff[:, None] * (t[None, :] - 0.1))).sum(1) * dt
    return out


def butter_filtfilt_gain(f_hz, fc=5.0, order=4):
    ''' |H(f)|^2 of a Butterworth low-pass applied forward and backward (zero phase) '''
    return 1.0 / (1.0 + (np.asarray(f_hz) / fc) ** (2 * order))


class OutputLayer:
    ''' u = Green's function (*) source moment rate, low-passed as the data (zero-phase Butterworth), for a window
    of T samples of step dt (s). Linear convolution: zero padding to 2T. Cached per (stf, T, dt). '''
    def __init__(self, fmax=5.0, order=4):
        self.fmax, self.order, self.cache = fmax, order, {}

    def kernel(self, stf, T, dt, device):
        key = (stf, T, round(dt, 9), str(device))
        if key not in self.cache:
            f = np.fft.rfftfreq(2 * T, dt)
            k = stf_spectrum(stf, f) * butter_filtfilt_gain(f, self.fmax, self.order)
            self.cache[key] = torch.as_tensor(np.stack([k.real, k.imag], -1), dtype=torch.float32, device=device)
        return self.cache[key]

    def __call__(self, g, stf, dt):
        ''' g: (..., T) Green's function samples; returns the same shape '''
        T = g.shape[-1]
        k = torch.view_as_complex(self.kernel(stf, T, dt, g.device).contiguous())
        G = torch.fft.rfft(g, n=2 * T, dim=-1)
        return torch.fft.irfft(G * k, n=2 * T, dim=-1)[..., :T]


def bandlimit_resample(y, T_out, window, f_cut, taper=0.15):
    ''' y: (..., T) samples over a window of `window` (any unit); keep frequencies below f_cut (same unit^-1), with a
    raised-cosine taper over the last `taper` fraction, and return T_out samples over the same window (exact for
    signals band-limited below f_cut). Amplitude preserving. '''
    T = y.shape[-1]
    Yf = torch.fft.rfft(y, dim=-1, norm='forward')
    f = torch.arange(Yf.shape[-1], device=y.device, dtype=y.dtype) / window
    f0 = f_cut * (1 - taper)
    w = torch.where(f <= f0, torch.ones_like(f),
                    torch.where(f >= f_cut, torch.zeros_like(f), 0.5 + 0.5 * torch.cos(math.pi * (f - f0) / (f_cut - f0))))
    Yf = Yf * w
    n = T_out // 2 + 1
    out = Yf.new_zeros(Yf.shape[:-1] + (n,))
    m = min(n, Yf.shape[-1])
    out[..., :m] = Yf[..., :m]
    return torch.fft.irfft(out, n=T_out, dim=-1, norm='forward')
