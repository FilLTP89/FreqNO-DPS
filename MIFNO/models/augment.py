"""Exact data augmentation for HEMEWS-3D: the 8 symmetries of the square in the horizontal plane (group D4).

Elastodynamics is invariant under reflections, and the HEMEWS domain is a 9.6 km square with the
same absorbing conditions on all four sides, so a reflected/transposed sample is another valid
simulation. Every symmetry is a composition of: mirror E (x -> Lx - x), mirror N (y -> Ly - y),
and swap E<->N (reflection across the diagonal).

Array conventions (checked on the data, see check_d4.py):
  traces  uE, uN, uZ : (N index, E index, t)   -- axis 0 follows source y, axis 1 follows source x;
                       uE > 0 towards increasing E index, uN > 0 towards increasing N index
  geology a          : (x=E, y=N, z)           -- geo_order='xy' (repo convention, create_data_geologies.py)
  source  s          : (x=E, y=N, z up), sensors symmetric in [0, L]
  moment             : (Mxx, Myy, Mzz, Mxy, Mxz, Myz) with x along E (moment_E='x')
"""
import numpy as np


def _mirror_nodes(a, axis):
    """The exact mirror of an array sampled at the HEMEWS geology nodes x_i = i * L / n.

    np.flip maps node i to node n - 1 - i, i.e. position i*L/n to (n-1-i)*L/n, while the mirror
    x -> L - x maps it to (n - i)*L/n: a plain flip displaces the geology by exactly one cell
    (300 m here, 0.56 reference wavelengths at 5 Hz). a_new[j] = a[n - j] is the registration-exact
    mirror for j >= 1; j = 0 would need the node at x = L, which the grid does not hold, so it
    takes a[n-1] -- one plane of 32, the only one this node convention cannot mirror.
    Receivers are at (i + 1/2) L / n and the source is a continuous coordinate, so both mirror
    exactly under a plain flip and under L - x: only the geology needs this.
    """
    out = np.empty_like(a)
    f = np.flip(a, axis)
    hi, lo = [slice(None)] * a.ndim, [slice(None)] * a.ndim
    hi[axis], lo[axis] = slice(1, None), slice(0, -1)
    out[tuple(hi)] = f[tuple(lo)]
    hi[axis], lo[axis] = slice(0, 1), slice(a.shape[axis] - 1, a.shape[axis])
    out[tuple(hi)] = a[tuple(lo)]
    return out


def d4_transform(a, s, moment, uE, uN, uZ, flipE=False, flipN=False, swap=False,
                 L=(9600., 9600.), geo_order='xy', moment_E='x', exact_mirror=False):
    ''' apply mirror E, then mirror N, then swap E<->N. Returns new (a, s, moment, uE, uN, uZ).
    exact_mirror (@grid_fix): mirror the geology about x = L with _mirror_nodes instead of np.flip.
    Measured in output space the one-cell error is worth -0.0001 rel L1, so this is a correctness
    fix, not an accuracy one -- it is opt-in so that running chains stay bit-identical. '''
    a, s, M = a, np.array(s, dtype=np.float64), np.array(moment, dtype=np.float64)
    gE, gN = (0, 1) if geo_order == 'xy' else (1, 0)          # geology axes of E and N
    iEz, iNz = (4, 5) if moment_E == 'x' else (5, 4)          # moment indices of M_Ez and M_Nz
    if flipE:
        a = _mirror_nodes(a, gE) if exact_mirror else np.flip(a, gE)
        uE, uN, uZ = -np.flip(uE, 1), np.flip(uN, 1), np.flip(uZ, 1)
        s[0] = L[0] - s[0]
        M[3], M[iEz] = -M[3], -M[iEz]
    if flipN:
        a = _mirror_nodes(a, gN) if exact_mirror else np.flip(a, gN)
        uE, uN, uZ = np.flip(uE, 0), -np.flip(uN, 0), np.flip(uZ, 0)
        s[1] = L[1] - s[1]
        M[3], M[iNz] = -M[3], -M[iNz]
    if swap:
        a = np.swapaxes(a, 0, 1)
        uE, uN, uZ = np.swapaxes(uN, 0, 1), np.swapaxes(uE, 0, 1), np.swapaxes(uZ, 0, 1)
        s[0], s[1] = s[1], s[0]
        M[0], M[1] = M[1], M[0]
        M[4], M[5] = M[5], M[4]
    c = np.ascontiguousarray
    return c(a), s, M, c(uE), c(uN), c(uZ)


ALL_D4 = [(fe, fn, sw) for fe in (False, True) for fn in (False, True) for sw in (False, True)]


def d4_force(f, flipE=False, flipN=False, swap=False):
    """ the same symmetries for a force vector (x = E, y = N, z up): mirror E flips f_E, mirror N flips f_N,
    swap exchanges f_E and f_N (applied in that order, as d4_transform) """
    f = np.array(f, dtype=np.float64)
    if flipE:
        f[0] = -f[0]
    if flipN:
        f[1] = -f[1]
    if swap:
        f[0], f[1] = f[1], f[0]
    return f
