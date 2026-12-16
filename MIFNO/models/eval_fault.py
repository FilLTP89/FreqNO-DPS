"""Finite faults with a point-source MIFNO, without retraining: superposition of the RIK subfaults.

    u(x, t) = sum_k  G(x; x_k, mechanism) (*) Mdot_k(t)        (linearity in the source)

For each subfault k (subfaults.npz of fault/make_rik_event.py: position, moment M0_k, unit-area moment rate at 100 Hz),
MIFNO predicts the point source of moment M0_k at x_k with the fault mechanism, and the prediction is turned into the
response to the subfault's own moment rate:
  - v3 models (architecture 'stf layer'): the network predicts the Green's function -> convolution with the moment
    rate and the data's 5 Hz zero-phase Butterworth, in the frequency domain (zero padding);
  - older models (trained with one source time function BASE_STF): filtering by Mdot_k(f) / S_base(f), tapered to 0
    between 6 and 8 Hz.
Compared with the SEM3D run of the same fault (gen_sample.py --fault), the SEM3D centroid point source with the total
source time function, and MIFNO's own centroid prediction.

    python eval_fault.py --events DIR1 DIR2 ... --model nd:label=ckpt,arch[,base_stf] ... --out_dir OUT
"""
import argparse, json, os, sys
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scaling import HEMEWS_DEFAULTS, compute_scales, model_inputs
from nd_io import load_nd
from v3_ops import stf_spectrum, butter_filtfilt_gain

sys.path.insert(0, '/lustre/fswork/projects/rech/yuw/upz57sx/flehmann/HEMEW3D-main/simulation')
from simulation_files import compute_moment_tensor

p = argparse.ArgumentParser()
p.add_argument('--events', nargs='+', required=True)
p.add_argument('--model', action='append', required=True, help='nd:label=ckpt,arch[,base_stf_file] (base needed for non-v3)')
p.add_argument('--out_dir', required=True)
p.add_argument('--t_out', type=float, default=10.0)
p.add_argument('--bs', type=int, default=16)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L, DT, M0_DB = 9600., 0.02, 2.47e16        # model step (50 Hz); database moment of the unit tensor (gen_sample.py)
N_OUT = int(round(args.t_out / DT))
F_BAND = (6.0, 8.0)


def taper(f):
    return np.where(f <= F_BAND[0], 1.0, np.where(f >= F_BAND[1], 0.0, 0.5 + 0.5 * np.cos(np.pi * (f - F_BAND[0]) / (F_BAND[1] - F_BAND[0]))))


def rate_spectrum(rate, dt_rate, f):
    ''' unit-area moment rate sampled at dt_rate from t = 0 -> its spectrum at f (Hz) '''
    t = np.arange(rate.size) * dt_rate
    return (rate[None, :] * np.exp(-2j * np.pi * f[:, None] * t[None, :])).sum(1) * dt_rate


def load_sem(path):
    with h5py.File(path, 'r') as h:
        return np.stack([h[c][:] for c in ('uE', 'uN', 'uZ')]).astype(np.float64)[..., ::2][..., :N_OUT]   # 50 Hz


class Model:
    def __init__(self, spec):
        kind, rest = spec.split(':', 1)
        self.label, paths = rest.split('=', 1)
        parts = paths.split(',')
        self.m, self.c_ref = load_nd(parts[0], parts[1], dev)
        self.v3 = bool(getattr(self.m, 'stf_layer', ''))
        self.base = parts[2] if len(parts) > 2 else None
        A = json.load(open(parts[1]))['architecture']
        self.T_native = int(A['list D3'][-1])            # output length the model was trained for (at 50 Hz)
        assert self.v3 or self.base, f'{self.label}: give the training source time function for a non-v3 model'

    @torch.no_grad()
    def raw(self, batch):
        ''' batch of dicts (a, s, M) -> (B, 3, 32, 32, T) raw outputs (Green's function for v3), physical units '''
        xs, ss, Us, cs, Ls, ds = [], [], [], [], [], []
        for b in batch:       # same inputs as training (ND or fixed scales, 9- or 12-entry source vector)
            mi = model_inputs(b['a'], b['s'], dict(HEMEWS_DEFAULTS, dt=DT), moment=b['M'], c_ref=self.c_ref,
                              fixed=getattr(self.m, 'fixed_scales', False), source_basis=getattr(self.m, 'source_basis', False))
            xs.append(mi['a_in']); ss.append(mi['s_vec'])
            Us.append(mi['U']); cs.append(mi['cond']); Ls.append(mi['L_over_lam']); ds.append(mi['dt_hat'])
        t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=dev)
        T_req = N_OUT if getattr(self.m, 'spectral_head', False) else self.T_native
        o = self.m(t(xs), t(ss), t(cs), t(Ls), t(ds), T_out=T_req)
        return torch.stack([x[..., 0] for x in o], 1).cpu().numpy().astype(np.float64) * np.array(Us)[:, None, None, None, None]

    def respond(self, raw, rate, dt_rate):
        ''' raw (B, 3, 32, 32, T) for the batch, rate (B, n) unit-area moment rates -> responses, first N_OUT samples '''
        T = raw.shape[-1]
        f = np.fft.rfftfreq(2 * T, DT)
        out = np.empty(raw.shape[:-1] + (N_OUT,))
        base = None if self.v3 else stf_spectrum(self.base, f)
        for i in range(raw.shape[0]):
            S = rate_spectrum(rate[i], dt_rate, f)
            K = S * butter_filtfilt_gain(f) if self.v3 else S / base * taper(f)
            y = np.fft.irfft(np.fft.rfft(raw[i], n=2 * T, axis=-1) * K, n=2 * T, axis=-1)[..., :T]
            out[i] = y[..., :N_OUT] if T >= N_OUT else np.pad(y, [(0, 0)] * 3 + [(0, N_OUT - T)])
        return out


def rl1(x, t, sl=slice(None)):
    return float(sum(np.abs(x[c][..., sl] - t[c][..., sl]).sum() / np.abs(t[c][..., sl]).sum() for c in range(3)))


models = [Model(s) for s in args.model]
results = {}
for evd in args.events:
    ev = json.load(open(f'{evd}/event.json')); name = os.path.basename(evd.rstrip('/'))
    sub = np.load(f'{evd}/subfaults.npz')
    with h5py.File(ev['sample'], 'r') as h:
        geo = h['a'][:].astype(np.float32)
        u_point_sample = None
    mech = np.array(compute_moment_tensor(ev['strike'], ev['dip'], ev['rake'], 1), dtype=np.float64)
    sem_f = load_sem(f'{os.path.dirname(evd.rstrip("/"))}/fault_{name}.h5')
    p_c = f'{os.path.dirname(evd.rstrip("/"))}/centroid_{name}.h5'
    sem_c = load_sem(p_c) * ev['M0'] / M0_DB if os.path.exists(p_c) else None   # unit tensor runs use M0_DB
    R = {'sem_centroid_vs_fault': rl1(sem_c, sem_f) if sem_c is not None else None}
    tot_rate = (sub['rate'] * sub['moment'][:, None]).sum(0) / sub['moment'].sum()
    preds = {}
    for m in models:
        u = np.zeros_like(sem_f)
        for i0 in range(0, len(sub['moment']), args.bs):
            sl = slice(i0, i0 + args.bs)
            batch = [dict(a=geo, s=sub['pos'][k], M=mech * sub['moment'][k] / M0_DB) for k in range(*sl.indices(len(sub['moment'])))]
            u += m.respond(m.raw(batch), sub['rate'][sl], float(sub['dt'])).sum(0)
        cen = m.respond(m.raw([dict(a=geo, s=np.array(ev['centroid_m']), M=mech * ev['M0'] / M0_DB)]),
                        tot_rate[None], float(sub['dt']))[0]
        preds[m.label] = (u, cen)
        R[m.label] = dict(superposition_vs_sem_fault=rl1(u, sem_f), centroid_vs_sem_fault=rl1(cen, sem_f),
                          centroid_vs_sem_centroid=rl1(cen, sem_c) if sem_c is not None else None,
                          superposition_by_window={f'{w0}-{w0 + 2.5}': rl1(u, sem_f, slice(int(w0 / DT), int((w0 + 2.5) / DT)))
                                                   for w0 in (0.0, 2.5, 5.0, 7.5)})
    results[name] = dict(event={k: ev[k] for k in ('mw', 'M0', 'L_km', 'W_km', 'strike', 'dip', 'rake', 'n_subfaults')}, **R)
    print(name, json.dumps(R, default=lambda x: round(x, 3) if isinstance(x, float) else x), flush=True)

    # figure: three receivers (nearest to the centroid, median, farthest), all models
    XR = (np.arange(32) + 0.5) * L / 32
    cxy = np.array(ev['centroid_m'][:2])
    rr = np.sqrt((XR[None, :] - cxy[0]) ** 2 + (XR[:, None] - cxy[1]) ** 2)     # [y, x] receiver layout
    order = np.argsort(rr.ravel()); recs = [np.unravel_index(q, rr.shape) for q in (order[0], order[len(order) // 2], order[-1])]
    t = np.arange(N_OUT) * DT
    for mode, (surf, ink, cols) in {'light': ('#ffffff', '#191919', ['#257de0', '#f47230', '#00b894', '#f2a600']),
                                    'dark': ('#191919', '#efefef', ['#338ced', '#e76624', '#00a888', '#d28e05'])}.items():
        plt.rcParams.update({'figure.facecolor': surf, 'axes.facecolor': surf, 'savefig.facecolor': surf, 'text.color': ink,
                             'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': ink,
                             'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9, 'legend.frameon': False})
        fig, axs = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
        for ax, (iy, ix) in zip(axs, recs):
            c = int(np.argmax(np.abs(sem_f[:, iy, ix]).max(-1)))
            ax.plot(t, sem_f[c, iy, ix], color=ink, lw=1.5, label='SEM3D, finite fault')
            if sem_c is not None:
                ax.plot(t, sem_c[c, iy, ix], color=ink, lw=1.0, ls='--', label='SEM3D, centroid point source')
            for j, (lab, (u, cen)) in enumerate(preds.items()):
                ax.plot(t, u[c, iy, ix], color=cols[j % 4], lw=1.2, label=f'{lab}: sum of {ev["n_subfaults"]} subfaults')
            ax.set_title(f'receiver at {rr[iy, ix] / 1e3:.1f} km from the centroid, u{"ENZ"[c]}', loc='left'); ax.set_ylabel('velocity (m/s)')
        axs[-1].set_xlabel('time (s)'); axs[0].legend(fontsize=7.5, loc='upper right')
        fig.suptitle(f'{name}: Mw {ev["mw"]:.2f}, {ev["L_km"]:.1f} x {ev["W_km"]:.1f} km fault, strike/dip/rake '
                     f'{ev["strike"]:.0f}/{ev["dip"]:.0f}/{ev["rake"]:.0f}', x=0.01, ha='left', fontsize=10)
        fig.tight_layout(); fig.savefig(f'{args.out_dir}/fault_{name}_{mode}.png', dpi=150); plt.close(fig)
json.dump(results, open(f'{args.out_dir}/fault_results.json', 'w'), indent=1, default=float)
print('saved', args.out_dir)
