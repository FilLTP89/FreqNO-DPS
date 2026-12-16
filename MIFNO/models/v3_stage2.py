"""Step 4: a stage-2 residual on the Green's BASIS, not on the wavefield.

    u = (G1 + G2) . w

G1 is stage 1's pre-contraction Green's basis and G2 is stage 2's own, so the bundle is still exactly linear
in the source: the mechanism enters once, in the final contraction with w = s[3:], and nothing upstream of it
ever sees w.

Why not the paper's formulation. Kong et al. 2025 (arXiv:2503.02023) feed stage 2 stage-1's OUTPUT u1. u1 is
a contraction with the mechanism, so a stage 2 conditioned on it is a non-linear function of the mechanism and
the bundle loses exact M0 / mechanism linearity and extended-fault superposition. Step 0's moment test priced
that: the six models without @green_heads are wrong by 24-39 % on mechanism superposition, and they do not even
reproduce themselves under a sign flip, while every @green_heads model sits at 5e-07. Conditioning on G1 instead
of u1 gives stage 2 the same information content -- G1 determines u1 exactly, for every mechanism at once -- while
keeping every stage-2 input mechanism-blind.

Where G1 enters. The trunk's third axis only becomes time after the branching index (list_D3: 32 ... 32 | 128
... 128 | 256 | 500), so G1 is injected AFTER the first post-branching layer, band-limit resampled from stage 1's
native grid onto that layer's own fixed length (128), and again before the Q heads at the 256 layer. Two
consequences worth stating:
  * the resampling is onto a length fixed by the architecture, and stage 1's native grid is list_D3[-1] -- also
    fixed. Nothing in stage 2's input depends on the query dt, so the bundle keeps the exact dt invariance that
    the spectral head gives stage 1 (gate 3 measures 0.000 %, not "small").
  * bandlimit_resample truncates the spectrum, it does not fold it, so the projection is lossless up to the
    latent axis's own Nyquist and carries no alias. Above that the latent cannot represent the content anyway.

No epsilon. G = G1 + eps*G2 needs a value for eps that the paper does not give. Zero-initialising stage 2's Q
heads achieves the same thing with nothing to tune: the bundle starts at EXACTLY stage 1 (gate 1: 0.000e+00) and
learns its own residual scale. As with every exact-zero start, the first step moves only the head scale and bias;
the stage-2 trunk and the basis projections pick up gradient from the second step on.

Forces first. The force residual is small and well conditioned where the moment residual is not (Goal 5: 1.705
vs 2.615 relative L1, log10 PGV ratio -0.067 vs -0.359), and the force basis is 3-dimensional with 9883 training
samples spread over all three directions.

What this cannot learn. With one mechanism per sample, the residual is only observed along that sample's own w:
the target is rank-1 per sample, so each sample constrains one direction of the basis and leaves the other two
to the rest of the set. That is a real limitation of the formulation, not of the implementation.
"""
import json

import torch
import torch.nn as nn

try:
    from v3_ops import bandlimit_resample
    from mifno_nd_model import MIFNO_ND_3D
except ImportError:                                                   # package import
    from MIFNO.models.v3_ops import bandlimit_resample
    from MIFNO.models.mifno_nd_model import MIFNO_ND_3D

# the 9-column v3 basis is 6 moment + 3 force; s = [position(3), moment(6), force(3)]
MOMENT_SLICE = (0, 6)
FORCE_SLICE = (6, 9)


def zero_out_layer(lin):
    ''' make a (possibly weight-normalised) Linear output exactly 0 while it can still learn away from it '''
    with torch.no_grad():
        if hasattr(lin, 'weight_g'):                                  # torch.nn.utils.weight_norm, old API
            lin.weight_g.zero_()
        elif 'weight' in getattr(lin, 'parametrizations', {}):        # parametrizations.weight_norm: magnitude
            lin.parametrizations.weight.original0.zero_()
        else:
            lin.weight.zero_()
        if lin.bias is not None:
            lin.bias.zero_()


class Stage2Green(nn.Module):
    ''' stage 1 frozen, stage 2 trained; output = stage1(.) + stage2(. | G1). Both must be @green_heads models
    with the same green_heads, geo_yx, moveout_spread and receiver grid -- the basis is injected straight into
    stage 2's latent, which is the same (D1, D2) grid stage 1's heads live on, so there is no transpose here. '''

    def __init__(self, stage1, stage2, basis_slice=FORCE_SLICE, inject_at=None, skip_at='auto', zero_init=True):
        super().__init__()
        for m, nm in ((stage1, 'stage 1'), (stage2, 'stage 2')):
            if not m.green_heads:
                raise ValueError(f'{nm} must be a @green_heads model: the bundle is linear only through the basis')
        for attr in ('green_heads', 'geo_yx', 'moveout_spread'):
            if getattr(stage1, attr) != getattr(stage2, attr):
                raise ValueError(f'{attr} differs between the stages ({getattr(stage1, attr)} vs '
                                 f'{getattr(stage2, attr)}); the basis would not be in the same frame')
        if (stage1.list_D1[-1], stage1.list_D2[-1]) != (stage2.list_D1[stage2.branching_index],
                                                        stage2.list_D2[stage2.branching_index]):
            raise ValueError('the receiver grids of the two stages differ; the injection needs the same (D1, D2)')
        self.stage1, self.stage2 = stage1.eval(), stage2
        for p in self.stage1.parameters():
            p.requires_grad_(False)
        self.b0, self.b1 = int(basis_slice[0]), int(basis_slice[1])
        self.n_sel = self.b1 - self.b0
        self.f_cut = float(stage1.f_cut)
        self.t_native = int(stage1.list_D3[-1])

        D3 = [int(v) for v in stage2.list_D3]
        bi = int(stage2.branching_index)
        self.inject_at = bi if inject_at is None else int(inject_at)
        if skip_at == 'auto':   # the last layer whose third axis is still shorter than the output grid
            cands = [i for i in range(self.inject_at + 1, stage2.n_layers) if D3[i] == 256]
            skip_at = cands[0] if cands else None
        self.skip_at = None if skip_at is None else int(skip_at)
        self.n_inject = D3[self.inject_at]
        self.n_skip = None if self.skip_at is None else D3[self.skip_at]

        C = 3 * int(stage2.width)                                     # channels after the branching index
        self.basis_proj = nn.Conv3d(3 * self.n_sel, C, 1)
        self.skip_proj = nn.Conv3d(3 * self.n_sel, C, 1) if self.skip_at is not None else None
        if zero_init:
            for h in (stage2.QE, stage2.QN, stage2.QZ):
                zero_out_layer(h.fc2)

    # ------------------------------------------------------------------ plumbing
    def train(self, mode=True):
        super().train(mode)
        self.stage1.eval()                                            # frozen: never in training mode
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _to_channels(self, G, n, W):
        ''' (B, 3, X, Y, T, n_basis) -> (B, 3 n_sel, X, Y, n), band-limited onto the fixed latent length n '''
        g = G[..., self.b0:self.b1]
        B, three, X, Y, T, nb = g.shape
        g = g.permute(0, 1, 5, 2, 3, 4).reshape(B, three * nb, X, Y, T)
        return g if n == T else bandlimit_resample(g.float(), n, W, self.f_cut)

    # ------------------------------------------------------------------ forward
    def forward(self, x, s, cond, L_over_lam, dt_hat, T_out=None, return_parts=False):
        # one explicit T_out for both stages: their native tails may differ (a 256-tail stage 2 is the cheap recipe)
        T_out = self.t_native if T_out is None else int(T_out)
        with torch.no_grad():
            uE1, uN1, uZ1, G1 = self.stage1(x, s, cond, L_over_lam, dt_hat, T_out=T_out, return_basis=True)
        W = float(T_out * dt_hat.reshape(-1)[0])                      # window in periods of fmax
        g_in = self._to_channels(G1.detach(), self.n_inject, W)
        g_sk = None if self.skip_at is None else self._to_channels(G1.detach(), self.n_skip, W)
        del G1

        def inject(i, y):
            if i == self.inject_at:
                return y + self.basis_proj(g_in.to(y.dtype))
            if self.skip_at is not None and i == self.skip_at:
                return y + self.skip_proj(g_sk.to(y.dtype))
            return y

        out2 = self.stage2(x, s, cond, L_over_lam, dt_hat, T_out=T_out, inject=inject,
                           return_basis=return_parts)
        (uE2, uN2, uZ2), G2 = (out2[:3], out2[3]) if return_parts else (out2, None)
        u = (uE1 + uE2, uN1 + uN2, uZ1 + uZ2)
        return (u, (uE1, uN1, uZ1), G2) if return_parts else u


def build_stage2(arch_json, tail=None, dv=None, overrides=None):
    ''' a from-scratch stage 2 with stage 1's architecture, optionally with a cheaper tail (TAIL256: tail=256)
    or a different width. Returns the model and the architecture dict it was built from. '''
    ar = dict(json.load(open(arch_json))['architecture'])
    sc = json.load(open(arch_json))['scaling']
    if tail is not None:
        ar['list D3'] = [min(float(v), float(tail)) for v in ar['list D3']]
    if dv is not None:
        ar['dv'] = int(dv)
    if overrides:
        ar.update(overrides)
    iv = lambda k: [int(v) for v in ar[k]]
    m = MIFNO_ND_3D(iv('list D1'), iv('list D2'), iv('list D3'), iv('list M1'), iv('list M2'), iv('list M3'),
                    int(ar['dv']), output_dim=1, source_dim=int(ar['source dim']),
                    branching_index=int(ar['branching index']), n_layers=int(ar['nlayers']),
                    n_time_freqs=int(ar['n time freqs']), n_coord_freqs=int(ar['n coord freqs']),
                    use_film=bool(ar['film']), cond_duration=bool(ar.get('cond duration') or False),
                    time_features=ar.get('time features') is not False,
                    time_norm=ar.get('time norm') or 'ref', amp_head=bool(ar.get('amp head') or False),
                    hfs_patch=int(ar.get('hfs patch') or 0),
                    time_modes_physical=bool(ar.get('time modes physical') or False),
                    t_hat_ref=float(sc.get('t_hat_ref') or 32.0),
                    geo_yx=bool(ar.get('geo yx') or False), arrival_feats=bool(ar.get('arrival features') or False),
                    fft_fix=bool(ar.get('fft fix') or False),
                    moveout_spread=bool(ar.get('moveout spread') or False),
                    source_phys=bool(ar.get('source phys') or False), grid_fix=bool(ar.get('grid fix') or False),
                    spectral_head=bool(ar.get('spectral head') or False), f_cut=float(ar.get('f cut') or 1.2),
                    green_heads=int(ar.get('green heads') or 0))
    return m, ar
