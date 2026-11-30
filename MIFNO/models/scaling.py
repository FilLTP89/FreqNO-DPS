"""Per-sample physical scales for the dimensionless MIFNO (MIFNO_ND).

All the scales of a sample (domain size, reference velocity, band, source magnitude)
are taken out of the network and turned either into inputs (conditioning vector,
coordinates in wavelengths, time in periods) or into an analytical output factor U.

Conventions (HEMEWS-3D):
  - a: (Nx, Ny, Nz) shear-wave velocity, axis 2 goes from bottom (index 0) to surface (index Nz-1)
  - s: (3,) source position in metres, z negative downwards
  - moment: (6,) moment tensor components (Mxx, Myy, Mzz, Mxy, Mxz, Myz)
Optional HDF5 attributes override the HEMEWS defaults: Lx, Ly, Lz (m), dt (s), fmax (Hz), rho (kg/m3).
"""
import numpy as np

HEMEWS_DEFAULTS = dict(Lx=9600.0, Ly=9600.0, Lz=9600.0, dt=0.02, fmax=5.0, rho=1.0)

# Reference values (HEMEWS-3D) used to centre the coordinates and the time index.
V_REF = 2600.0          # m/s, typical harmonic-mean Vs in HEMEWS-3D
N_LAMBDA_REF = 9600.0 * 5.0 / V_REF   # wavelengths per domain side in HEMEWS (~18.5)
T_HAT_REF = 320 * 0.02 * 5.0          # duration in periods of fmax in HEMEWS (32)

COND_DIM = 5


def read_meta(h5file):
    """Domain/band metadata from HDF5 attributes, HEMEWS defaults otherwise."""
    meta = dict(HEMEWS_DEFAULTS)
    for k in meta:
        if k in h5file.attrs:
            meta[k] = float(h5file.attrs[k])
    return meta


def source_velocity(a, s, meta):
    """Vs at the source cell."""
    Nx, Ny, Nz = a.shape[:3]
    ix = int(np.clip(s[0] / meta['Lx'] * Nx, 0, Nx - 1))
    iy = int(np.clip(s[1] / meta['Ly'] * Ny, 0, Ny - 1))
    iz = int(np.clip(Nz - 1 + np.floor(s[2] / meta['Lz'] * Nz), 0, Nz - 1))
    return float(a[ix, iy, iz])


def compute_scales(a, s, moment, meta, c_ref=1.0):
    """Return the per-sample scales and the conditioning vector.

    U = c_ref * M0 * fmax / (rho * Vs_src^1.5 * V0^1.5 * R)
    is a velocity scale (m/s): dimensionally consistent, linear in M0. On HEMEWS-3D it
    reduces the log-amplitude spread from 0.75 to 0.33 (vs 0.38 for the former 1e-8 Vs^2 R).
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 4:
        a = a[..., 0]
    V0 = float(1.0 / np.mean(1.0 / a))                 # harmonic mean
    Vmin, Vmax = float(a.min()), float(a.max())
    Vsrc = source_velocity(a, s, meta)
    M0 = float(np.linalg.norm(moment)) if moment is not None else 1.0
    M0 = max(M0, 1e-30)
    Lx = meta['Lx']
    R = float(np.sqrt(s[2] ** 2 + (Lx / 4) ** 2))       # distance to a typical receiver
    lam0 = V0 / meta['fmax']                            # reference wavelength
    U = c_ref * M0 * meta['fmax'] / (meta['rho'] * Vsrc ** 1.5 * V0 ** 1.5 * R)

    L_over_lam = np.array([meta['Lx'], meta['Ly'], meta['Lz']]) / lam0
    dt_hat = meta['dt'] * meta['fmax']                  # time step in periods of fmax

    # Dimensionless only: V0 itself is deliberately NOT an input, so that a domain scaled
    # in size and velocity together (same f_hat) gives exactly the same network input.
    cond = np.array([
        np.log(Vmax / Vmin),
        np.log(L_over_lam[0] / N_LAMBDA_REF),
        np.log(meta['Lz'] / meta['Lx']),
        np.log(dt_hat / (0.02 * 5.0)),
        np.log(Vsrc / V0),
    ], dtype=np.float32)

    return dict(V0=V0, Vsrc=Vsrc, M0=M0, R=R, lam0=lam0, U=U,
                L_over_lam=L_over_lam.astype(np.float32),
                dt_hat=np.float32(dt_hat), cond=cond)


def compute_scales_force(a, s, F0, meta, c_ref_F=1.0):
    """Point force of amplitude F0 (N) at s: same conditioning as compute_scales, and the velocity scale
    U = c_ref_F * F0 * fmax / (rho * Vs_src^0.5 * V0^1.5 * R)   (far-field force amplitude ~ F0 fmax / (rho V^2 R)),
    linear in F0. For sources at the free surface R = Lx / 4."""
    sc = compute_scales(a, s, None, meta, c_ref=1.0)
    sc['U'] = c_ref_F * F0 * meta['fmax'] / (meta['rho'] * sc['Vsrc'] ** 0.5 * sc['V0'] ** 1.5 * sc['R'])
    sc['F0'] = float(F0)
    return sc


def to_physical(u_hat, U):
    """Dimensionless network output -> physical units. U: (B,) tensor or array."""
    shape = (-1,) + (1,) * (u_hat.ndim - 1)
    return u_hat * U.reshape(shape)


def model_inputs(a, s, meta, moment=None, force_amp=None, force=None, c_ref=1.0, c_ref_F=1.0, fixed=False,
                 source_basis=False):
    """Inputs of MIFNO_ND for one sample, in one place (datasets and evaluation scripts).
    fixed=False: non-dimensional (per-sample V0, wavelengths, conditioning, U from compute_scales / _force).
    fixed=True ("vanilla" twin): the same network with fixed dimensional normalisation: velocities relative to V_REF,
      coordinates relative to the HEMEWS wavelength, zero conditioning, U = c M0 fmax / (rho V_REF^3 Lx/4)
      (forces: c_F F0 fmax / (rho V_REF^2 Lx/4)), i.e. linear in the source but without similarity scaling.
    Returns dict(a_in (X,Y,Z,1), s_vec (1, 9 or 12), U, cond, L_over_lam, dt_hat)."""
    is_force = force is not None
    sc = compute_scales_force(a, s, force_amp, meta, c_ref_F) if is_force else compute_scales(a, s, moment, meta, c_ref)
    V0 = V_REF if fixed else sc['V0']
    a_in = np.log(np.asarray(a, dtype=np.float64) / V0)[..., None].astype(np.float32)
    pos = np.asarray(s, dtype=np.float64) / np.array([meta['Lx'], meta['Ly'], -meta['Lz']])
    if source_basis:
        m_part = np.zeros(6) if is_force else np.asarray(moment, dtype=np.float64) / sc['M0']
        f_part = np.asarray(force, dtype=np.float64) / np.linalg.norm(force) if is_force else np.zeros(3)
        s_vec = np.concatenate([pos, m_part, f_part])[None].astype(np.float32)
    else:
        s_vec = np.concatenate([pos, np.asarray(moment, dtype=np.float64) / sc['M0']])[None].astype(np.float32)
    if fixed:
        R = meta['Lx'] / 4
        if is_force:
            U = c_ref_F * force_amp * meta['fmax'] / (meta['rho'] * V_REF ** 2 * R)
        else:
            U = c_ref * sc['M0'] * meta['fmax'] / (meta['rho'] * V_REF ** 3 * R)
        cond = np.zeros_like(sc['cond'])
        L_over_lam = (np.array([meta['Lx'], meta['Ly'], meta['Lz']]) * meta['fmax'] / V_REF).astype(np.float32)
    else:
        U, cond, L_over_lam = sc['U'], sc['cond'], sc['L_over_lam']
    return dict(a_in=a_in, s_vec=s_vec, U=np.float32(U), cond=cond, L_over_lam=L_over_lam, dt_hat=sc['dt_hat'])
