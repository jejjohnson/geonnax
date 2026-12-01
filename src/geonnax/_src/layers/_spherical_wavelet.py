"""Per-scale channel mixing in the spherical-wavelet domain.

The wavelet analogue of `SphericalSpectralConv`, built on
`functax.transform.SphericalWaveletTransform`.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from functax.transform import SphericalWaveletTransform
from jaxtyping import Array, Float


class SphericalWaveletConv(eqx.Module):
    """Mix channels with one matrix per needlet scale.

    The input is analysed into scale maps, each scale is mixed with its own
    matrix `Wₛ ∈ ℝ^(C_out×C_in)`, and the result is synthesised back. The shared
    transform is passed at call time so it can be reused across blocks.

        sₛ = 𝒲ₛ x
        ŷₛ = Wₛ sₛ
        y = 𝒲⁻¹(ŷ) + b

    Algorithm:
        1. Analyse: `s = 𝒲(x)`, one scale map per needlet scale.
        2. Mix each scale with its own matrix: `ŷₛ = Wₛ sₛ`.
        3. Synthesise: `y = 𝒲⁻¹(ŷ)`, then add the bias `b` if present.

    Args:
        weight: Per-scale mixing `W ∈ ℝ^(S×C_out×C_in)`.
        bias: Optional bias `b ∈ ℝ^(C_out×1×1)`, or `None`.
        in_channels: Number of input channels `C_in`.
        out_channels: Number of output channels `C_out`.
        n_scales: Number of scales `S`.

    Examples:
        Three input channels mapped to five on a 16 × 32 grid:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from functax.transform import (
        ...     SphericalHarmonicTransform, SphericalWaveletTransform)
        >>> from geonnax.layers import SphericalWaveletConv
        >>> sht = SphericalHarmonicTransform.init(16, 32, 12)
        >>> swt = SphericalWaveletTransform.init(sht)
        >>> conv = SphericalWaveletConv.init(3, 5, swt.n_scales, key=jr.PRNGKey(0))
        >>> conv(jnp.ones((3, 16, 32)), swt).shape
        (5, 16, 32)

        Without a bias the `bias` field is `None`:

        >>> conv_nb = SphericalWaveletConv.init(
        ...     3, 5, swt.n_scales, key=jr.PRNGKey(0), bias=False)
        >>> conv_nb.bias is None
        True

        Batch with `vmap`, with the transform held fixed:

        >>> batched = jax.vmap(lambda z: conv(z, swt))(jnp.ones((2, 3, 16, 32)))
        >>> batched.shape
        (2, 5, 16, 32)
    """

    weight: Float[Array, "S C_out C_in"]
    bias: Float[Array, "C_out 1 1"] | None
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    n_scales: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        n_scales: int,
        *,
        key: Array,
        bias: bool = True,
        init_scale: float | None = None,
    ) -> SphericalWaveletConv:
        """Construct a spherical wavelet convolution over `n_scales` scales.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            n_scales: Number of scales `S`.
            key: PRNG key for the weight draw.
            bias: Whether to include a bias `b`.
            init_scale: Standard deviation `s` of the weight draw. The default
                is `√(2 / (C_in + C_out))`.

        Returns:
            The convolution, with `W = s ε`, `ε ~ 𝒩(0, I)`, and `b = 0`.
        """
        # s = √(2 / (C_in + C_out)), unless given
        scale = (
            math.sqrt(2.0 / (in_channels + out_channels))
            if init_scale is None
            else init_scale
        )
        # W = s ε,  ε ~ 𝒩(0, I)
        weight = scale * jax.random.normal(key, (n_scales, out_channels, in_channels))
        # b = 0
        bias_arr = jnp.zeros((out_channels, 1, 1)) if bias else None
        return cls(
            weight=weight,
            bias=bias_arr,
            in_channels=in_channels,
            out_channels=out_channels,
            n_scales=n_scales,
        )

    def __call__(
        self,
        x: Float[Array, "C_in n_lat n_lon"],
        transform: SphericalWaveletTransform,
    ) -> Float[Array, "C_out n_lat n_lon"]:
        """Apply the per-scale channel mixing to a field on the grid.

        Args:
            x: The field `x ∈ ℝ^(C_in×n_lat×n_lon)`.
            transform: The spherical wavelet transform, shared with the network.

        Returns:
            The field `y ∈ ℝ^(C_out×n_lat×n_lon)`.
        """
        # s = 𝒲(x), one map per scale
        scales = transform.forward(x)
        # ŷₛ = Wₛ sₛ, one channel mix per scale
        mixed = jnp.einsum("soi,si...->so...", self.weight, scales)
        # y = 𝒲⁻¹(ŷ), then + b
        out = transform.inverse(mixed)
        if self.bias is not None:
            out = out + self.bias
        return out


__all__ = ["SphericalWaveletConv"]
