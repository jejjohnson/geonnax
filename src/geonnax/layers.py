"""Reusable convolutional neural-network building blocks (pure ``equinox.Module``).

These primitives back `geonnax.backbones` but are deliberately standalone so
other models can reuse them. Every layer operates on a *single* example with a
leading channel axis and ``num_spatial_dims`` trailing spatial axes — shape
``(C, *spatial)`` — and is meant to be ``jax.vmap``-ed over a batch. With
``num_spatial_dims=2`` (the common case) the input is a ``(C, H, W)`` field.

The layers, by family:

- convolution and resampling: `StandardizedConv`, `LocalConv`, `FFTConv`,
  `Downsample`, `Upsample`, `band_limited_resize`, `AntiAliasedActivation`;
- blocks and normalisation: `Block`, `ResnetBlock`, `ConvNeXtBlock`,
  `SqueezeExcitation`, `GlobalResponseNorm`, `SpectralNormalization`;
- recurrent cells: `ConvLSTMCell` with `ConvLSTMState`, `ConvGRUCell` and
  `scan_cell`;
- attention: `Attention`, `LinearAttention`, `WindowedAttention`,
  `WaveletAttention`;
- spectral mixing: `SpectralConv`, `BasisTransform`, `BasisSpectralConv`,
  `SphericalSpectralConv`, `SphericalWaveletConv`, `WaveletConv` with `dwt`
  and `idwt`;
- low-rank weights: `DenseTensor`, `CPTensor`, `TuckerTensor`, `TTTensor`,
  `init_factorized_tensor`;
- training: `trainable_filter`, the arrays an optimiser may update.

The code lives in ``geonnax._src.layers``, one private file per family.

The transforms these layers use (`SphericalHarmonicTransform`,
`SphericalWaveletTransform`, `nonuniform_rfft`, `nonuniform_irfft`) live in
`functax.transform`.
"""

from geonnax._src.layers._antialias import AntiAliasedActivation, band_limited_resize
from geonnax._src.layers._attention import (
    Attention,
    LinearAttention,
    WindowedAttention,
)
from geonnax._src.layers._basis_conv import BasisSpectralConv, BasisTransform
from geonnax._src.layers._blocks import (
    Block,
    ConvNeXtBlock,
    ResnetBlock,
    SqueezeExcitation,
)
from geonnax._src.layers._conv import Downsample, StandardizedConv, Upsample
from geonnax._src.layers._factorized import (
    CPTensor,
    DenseTensor,
    Factorization,
    TTTensor,
    TuckerTensor,
    init_factorized_tensor,
)
from geonnax._src.layers._fft_conv import FFTConv
from geonnax._src.layers._local_conv import LocalConv
from geonnax._src.layers._norm import GlobalResponseNorm
from geonnax._src.layers._recurrent import (
    ConvGRUCell,
    ConvLSTMCell,
    ConvLSTMState,
    scan_cell,
)
from geonnax._src.layers._spectral import SpectralConv
from geonnax._src.layers._spectral_norm import SpectralNormalization
from geonnax._src.layers._spherical_conv import SphericalSpectralConv
from geonnax._src.layers._spherical_wavelet import SphericalWaveletConv
from geonnax._src.layers._trainable import trainable_filter
from geonnax._src.layers._wavelet import Wavelet, WaveletConv, dwt, idwt
from geonnax._src.layers._wavelet_attention import WaveletAttention


__all__ = [
    "AntiAliasedActivation",
    "Attention",
    "BasisSpectralConv",
    "BasisTransform",
    "Block",
    "CPTensor",
    "ConvGRUCell",
    "ConvLSTMCell",
    "ConvLSTMState",
    "ConvNeXtBlock",
    "DenseTensor",
    "Downsample",
    "FFTConv",
    "Factorization",
    "GlobalResponseNorm",
    "LinearAttention",
    "LocalConv",
    "ResnetBlock",
    "SpectralConv",
    "SpectralNormalization",
    "SphericalSpectralConv",
    "SphericalWaveletConv",
    "SqueezeExcitation",
    "StandardizedConv",
    "TTTensor",
    "TuckerTensor",
    "Upsample",
    "Wavelet",
    "WaveletAttention",
    "WaveletConv",
    "WindowedAttention",
    "band_limited_resize",
    "dwt",
    "idwt",
    "init_factorized_tensor",
    "scan_cell",
    "trainable_filter",
]
