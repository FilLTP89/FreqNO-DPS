"""
original authors: Zongyi Li and Daniel Zhengyu Huang https://github.com/alasdairtran/fourierflow/tree/main
modified by: Fanny Lehmann
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from torch.nn.utils.weight_norm import WeightNorm
import copy


class WNLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None, wnorm=False):
        super().__init__(in_features=in_features,
                         out_features=out_features,
                         bias=bias,
                         device=device,
                         dtype=dtype)
        if wnorm:
            weight_norm(self)

        self._fix_weight_norm_deepcopy()

    def _fix_weight_norm_deepcopy(self):
        # Fix bug where deepcopy doesn't work with weightnorm.
        # Taken from https://github.com/pytorch/pytorch/issues/28594#issuecomment-679534348
        orig_deepcopy = getattr(self, '__deepcopy__', None)

        def __deepcopy__(self, memo):
            # save and delete all weightnorm weights on self
            weights = {}
            for hook in self._forward_pre_hooks.values():
                if isinstance(hook, WeightNorm):
                    weights[hook.name] = getattr(self, hook.name)
                    delattr(self, hook.name)
            # remove this deepcopy method, restoring the object's original one if necessary
            __deepcopy__ = self.__deepcopy__
            if orig_deepcopy:
                self.__deepcopy__ = orig_deepcopy
            else:
                del self.__deepcopy__
            # actually do the copy
            result = copy.deepcopy(self)
            # restore weights and method on self
            for name, value in weights.items():
                setattr(self, name, value)
            self.__deepcopy__ = __deepcopy__
            return result
        # bind __deepcopy__ to the weightnorm'd layer
        self.__deepcopy__ = __deepcopy__.__get__(self, self.__class__)


class FeedForward(nn.Module):
    def __init__(self, dim, factor, ff_weight_norm, n_layers, layer_norm, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for i in range(n_layers):
            in_dim = dim if i == 0 else dim * factor
            out_dim = dim if i == n_layers - 1 else dim * factor
            self.layers.append(nn.Sequential(
                WNLinear(in_dim, out_dim, wnorm=ff_weight_norm),
                nn.Dropout(dropout),
                nn.ReLU(inplace=True) if i < n_layers - 1 else nn.Identity(),
                nn.LayerNorm(out_dim) if layer_norm and i == n_layers -
                1 else nn.Identity(),
            ))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class FactorizedSpectralConv3d(nn.Module):
    def __init__(self, in_dim, out_dim, D1, D2, D3, modes_x, modes_y, modes_z, forecast_ff, backcast_ff,
                 fourier_weight, factor, ff_weight_norm,
                 n_ff_layers, layer_norm, use_fork, dropout, fft_fix=False):
        super().__init__()
        self.fft_fix = bool(fft_fix)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.modes_x = modes_x
        self.modes_y = modes_y
        self.modes_z = modes_z
        self.tscale = None   # MIFNO_ND @time_modes_physical: window length / reference window, set per forward
        # MIFNO_ND @geo_levels (multi-level geology, opt-in): the layer keeps the size of its input (D1, D2, D3 are
        # ignored) and uses at most S//2 modes per axis, so one set of weights serves 32^3, 64^3, 128^3 geologies.
        # Stateless (read from the input shape), so activation checkpointing recomputes the same layer.
        self.same_size = False
        self.D1 = D1
        self.D2 = D2
        self.D3 = D3
        self.use_fork = use_fork

        self.fourier_weight = fourier_weight
        
        if not self.fourier_weight:
            self.fourier_weight = nn.ParameterList([])
            for n_modes in [self.modes_x, self.modes_y, self.modes_z]:
                weight = torch.FloatTensor(in_dim, out_dim, n_modes, 2)
                param = nn.Parameter(weight)
                nn.init.xavier_normal_(param)
                self.fourier_weight.append(param)

        if use_fork:
            self.forecast_ff = forecast_ff
            if not self.forecast_ff:
                self.forecast_ff = FeedForward(
                    out_dim, factor, ff_weight_norm, n_ff_layers, layer_norm, dropout)

        self.backcast_ff = backcast_ff
        if not self.backcast_ff:
            self.backcast_ff = FeedForward(
                out_dim, factor, ff_weight_norm, n_ff_layers, layer_norm, dropout)

    def forward(self, x):
        x = self.forward_fourier(x)

        x = x.permute(0, 2, 3, 4, 1)
        b = self.backcast_ff(x)
        b = b.permute(0, 4, 1, 2, 3)
        if self.use_fork:
            f = self.forecast_ff(x)
            f = f.permute(0, 4, 1, 2, 3)
        else:
            f = None
        return b, f

    def forward_fourier(self, x):
        B, I, S1, S2, S3 = x.shape
        if self.same_size:
            return self._forward_fourier_same(x)
        # fft_fix (opt-in): the Y and X branches transform along Y / X and leave the third axis in the
        # sample domain, then paste their S3 samples into a D3-long axis and zero the rest - so for S3 != D3
        # they contributed the window compressed into its first S3/D3 and nothing after, misaligned against
        # the Z branch, which does resample the third axis. Resample once up front so all three agree.
        xr = resample_last(x, self.D3) if (self.fft_fix and S3 != self.D3) else x
        S3r = xr.shape[-1]

        # Dimension Z
        x_ftz = torch.fft.rfft(x, dim=-1, norm='ortho')
        out_ft = x_ftz.new_zeros(B, self.out_dim, self.D1, self.D2, self.D3 // 2 + 1)
        wz, mz = torch.view_as_complex(self.fourier_weight[2]), self.modes_z
        if self.tscale is None or self.tscale == 1.0:
            # never use more modes than the input or the output resolves (e.g. 32-sample depth axis -> 17 frequencies)
            mz = min(self.modes_z, S3 // 2 + 1, self.D3 // 2 + 1)
            wz = wz[..., :mz]
        if self.tscale is not None and self.tscale != 1.0:
            # third axis = a time window r times the reference one: mode k is the physical frequency k / r
            # of the reference grid, so keep the same physical band (round(mz r) modes) and interpolate the
            # weights linearly along the mode index (identity for r = 1)
            r = float(self.tscale)
            mz = max(1, min(int(round(self.modes_z * r)), S3 // 2 + 1, self.D3 // 2 + 1))
            q = torch.arange(mz, device=x.device, dtype=torch.float32) / r
            i0 = q.floor().long().clamp(max=self.modes_z - 1)
            i1 = (i0 + 1).clamp(max=self.modes_z - 1)
            f = (q - i0.float()).clamp(0., 1.).to(wz.real.dtype)
            wz = wz[..., i0] * (1 - f) + wz[..., i1] * f

        out_ft[:, :, :min(S1,self.D1), :min(S2,self.D2), :mz] = torch.einsum(
            "bixyz,ioz->boxyz",
            x_ftz[:, :, :, :, :mz],
            wz)[:, :, :min(S1,self.D1), :min(S2,self.D2), :]

        xz = torch.fft.irfft(out_ft, n=self.D3, dim=-1, norm='ortho')

        # Dimension Y
        x_fty = torch.fft.rfft(xr, dim=-2, norm='ortho')
        out_ft = x_fty.new_zeros(B, self.out_dim, self.D1, self.D2 // 2 + 1, self.D3)
        
        out_ft[:, :, :min(S1,self.D1), :self.modes_y, :min(S3r,self.D3)] = torch.einsum(
            "bixyz,ioy->boxyz",
            x_fty[:, :, :, :self.modes_y, :],
            torch.view_as_complex(self.fourier_weight[1]))[:, :, :min(S1,self.D1), :, :min(S3r,self.D3)]

        xy = torch.fft.irfft(out_ft, n=self.D2, dim=-2, norm='ortho')
            
        # Dimension X
        x_ftx = torch.fft.rfft(xr, dim=-3, norm='ortho')
        out_ft = x_ftx.new_zeros(B, self.out_dim, self.D1 // 2 + 1, self.D2, self.D3)
        
        out_ft[:, :, :self.modes_x, :min(S2,self.D2), :min(S3r,self.D3)] = torch.einsum(
            "bixyz,iox->boxyz",
            x_ftx[:, :, :self.modes_x, :, :],
            torch.view_as_complex(self.fourier_weight[0]))[:, :, :, :min(S2,self.D2), :min(S3r,self.D3)]

        xx = torch.fft.irfft(out_ft, n=self.D1, dim=-3, norm='ortho')
        
        # Combining Dimensions
        x = xx + xy + xz

        return x


def _ff_same(self, x):
    ''' @geo_levels path of FactorizedSpectralConv3d: output on the input grid, modes min(M, S//2) per axis.
    At S = 32 and M >= 16 this is exactly the 32^3 path of a layer built with D = 32 and 16 modes. '''
    B, I, S1, S2, S3 = x.shape
    mx, my, mz = min(self.modes_x, S1 // 2), min(self.modes_y, S2 // 2), min(self.modes_z, S3 // 2)
    wx, wy, wz = (torch.view_as_complex(w) for w in self.fourier_weight)
    ft = torch.fft.rfft(x, dim=-1, norm='ortho')
    out = ft.new_zeros(B, self.out_dim, S1, S2, S3 // 2 + 1)
    out[..., :mz] = torch.einsum("bixyz,ioz->boxyz", ft[..., :mz], wz[..., :mz])
    xz = torch.fft.irfft(out, n=S3, dim=-1, norm='ortho')
    ft = torch.fft.rfft(x, dim=-2, norm='ortho')
    out = ft.new_zeros(B, self.out_dim, S1, S2 // 2 + 1, S3)
    out[:, :, :, :my, :] = torch.einsum("bixyz,ioy->boxyz", ft[:, :, :, :my, :], wy[..., :my])
    xy = torch.fft.irfft(out, n=S2, dim=-2, norm='ortho')
    ft = torch.fft.rfft(x, dim=-3, norm='ortho')
    out = ft.new_zeros(B, self.out_dim, S1 // 2 + 1, S2, S3)
    out[:, :, :mx, :, :] = torch.einsum("bixyz,iox->boxyz", ft[:, :, :mx, :, :], wx[..., :mx])
    xx = torch.fft.irfft(out, n=S1, dim=-3, norm='ortho')
    return xx + xy + xz


FactorizedSpectralConv3d._forward_fourier_same = _ff_same


def resample3d(x, size):
    ''' spectral resampling of the last three axes to `size` (Fourier truncation / zero padding per axis,
    amplitude preserving, Nyquist handled as resample_last). Identity when the size already matches. '''
    for ax, n in zip((-3, -2, -1), size):
        if x.shape[ax] != n:
            x = resample_last(x.transpose(ax, -1), int(n)).transpose(ax, -1)
    return x


def resample_last(x, n_out):
    ''' Fourier resampling of the last axis to n_out samples, amplitude preserving (norm="forward"):
    the same physical window on a different number of samples. Identity when the length already matches. '''
    n_in = x.shape[-1]
    if n_in == n_out:
        return x
    ft = torch.fft.rfft(x, dim=-1, norm='forward')
    N = min(n_in, n_out)
    k = N // 2 + 1
    out = ft.new_zeros(ft.shape[:-1] + (n_out // 2 + 1,))
    out[..., :k] = ft[..., :k]
    if N % 2 == 0:
        # The bin at N/2 is unpaired (its own conjugate) on an even grid of length N and paired on a longer
        # one, so copying it across changes the amplitude it stands for by 2x. Halve it when it stops being
        # the Nyquist (upsampling) and double it when it becomes one (downsampling): matches
        # scipy.signal.resample. Without this an input-Nyquist component comes out at twice its amplitude.
        out[..., N // 2] = out[..., N // 2] * (0.5 if n_out > n_in else 2.0)
    return torch.fft.irfft(out, n=n_out, dim=-1, norm='forward')


class ModifyDimensions3d(nn.Module):
    ''' Modify the shape of input from batch, in_width, S1, S2, S3, in_width to batch, out_width, dim1, dim2, dim3 '''
    def __init__(self, dim1, dim2, dim3, in_width, out_width, fft_fix=False):
        super(ModifyDimensions3d,self).__init__()
        self.fft_fix = bool(fft_fix)
        self.conv = nn.Conv3d(in_width, out_width, 1)
        self.dim1 = int(dim1)
        self.dim2 = int(dim2)
        self.dim3 = int(dim3)
        self.same_size = False   # MIFNO_ND @geo_levels: output on the input grid (see FactorizedSpectralConv3d)

    def forward(self, x):
        x = self.conv(x) # modify the number of channels
        if self.same_size:
            if self.fft_fix:
                return x
            # same low-pass as the D = S case of the original code below (third-axis band halved, as every
            # trained model has it), for any S
            ft = torch.fft.rfftn(x, dim=[-3, -2, -1], norm='forward')
            S1, S2, S3 = x.shape[-3:]
            d1, d2, d3 = S1 // 2, S2 // 2, max(ft.shape[4] // 2, 1)
            ft_u = torch.zeros_like(ft)
            ft_u[:, :, :d1, :d2, :d3] = ft[:, :, :d1, :d2, :d3]
            ft_u[:, :, -d1:, :d2, :d3] = ft[:, :, -d1:, :d2, :d3]
            ft_u[:, :, :d1, -d2:, :d3] = ft[:, :, :d1, -d2:, :d3]
            ft_u[:, :, -d1:, -d2:, :d3] = ft[:, :, -d1:, -d2:, :d3]
            return torch.fft.irfftn(ft_u, s=(S1, S2, S3), norm='forward')

        if self.fft_fix and x.shape[-3:] == (self.dim1, self.dim2, self.dim3):
            return x      # nothing to resample: the FFT pair below is not an identity but a low-pass

        ft = torch.fft.rfftn(x, dim=[-3,-2,-1], norm='forward')
        d1 = min(ft.shape[2]//2, self.dim1//2)
        d2 = min(ft.shape[3]//2, self.dim2//2)
        if self.fft_fix:
            # axis -1 is the rfft axis: ft.shape[4] IS its half spectrum (S3//2+1) and the output holds
            # dim3//2+1 of them, so halving again (below) cut the third-axis band to half its Nyquist.
            d3 = min(ft.shape[4], self.dim3//2 + 1)
        else:
            d3 = max(min(ft.shape[4]//2, self.dim3//2), 1)
        ft_u = torch.zeros((ft.shape[0], ft.shape[1], self.dim1, self.dim2, self.dim3//2+1), dtype=torch.cfloat, device=ft.device)
        ft_u[:, :, :d1, :d2, :d3] = ft[:, :, :d1, :d2, :d3]
        ft_u[:, :, -d1:, :d2, :d3] = ft[:, :, -d1:, :d2, :d3]
        ft_u[:, :, :d1, -d2:, :d3] = ft[:, :, :d1, -d2:, :d3]
        ft_u[:, :, -d1:, -d2:, :d3] = ft[:, :, -d1:, -d2:, :d3]
        if self.fft_fix:
            # third axis: same unpaired-Nyquist correction as resample_last (axes 1 and 2 are untouched
            # because D1 / D2 do not change across layers in any current configuration)
            S3 = x.shape[-1]
            if self.dim3 > S3 and S3 % 2 == 0 and d3 == S3 // 2 + 1:
                ft_u[..., S3 // 2] = ft_u[..., S3 // 2] * 0.5
            elif self.dim3 < S3 and self.dim3 % 2 == 0:
                ft_u[..., self.dim3 // 2] = ft_u[..., self.dim3 // 2] * 2.0
        x_out = torch.fft.irfftn(ft_u, s=(self.dim1, self.dim2, self.dim3), norm='forward')

        return x_out
