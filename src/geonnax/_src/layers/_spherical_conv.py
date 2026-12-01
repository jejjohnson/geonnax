"""Spherical spectral convolution, the channel mixing of the spherical FNO.

The network half of the Spherical Fourier Neural Operator (Bonev et al., 2023).
The transform is `functax.transform.SphericalHarmonicTransform`.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from functax.basis.sphere import harmonic_degrees
from functax.transform import SphericalHarmonicTransform
from jaxtyping import Array, Float


class SphericalSpectralConv(eqx.Module):
    """Mix channels with one matrix per spherical-harmonic degree.

    The rotation-equivariant analogue of the FNO's spectral mixing. Each degree
    `l` has its own matrix `W_l ∈ ℝ^(C_out×C_in)`, shared across the orders `m`.
    The shared transform is passed at call time rather than stored, so an `SFNO`
    can reuse one `SphericalHarmonicTransform` across all of its blocks.

        ĉ = SHT(x)
        ŷₗₘ = Wₗ ĉₗₘ
        y = SHT⁻¹(ŷ) + b

    Algorithm:
        1. Forward transform: `ĉ = SHT(x)`.
        2. Mix each coefficient with the matrix of its degree: `ŷₗₘ = Wₗ ĉₗₘ`.
        3. Inverse transform: `y = SHT⁻¹(ŷ)`, then add the bias `b` if present.

    Args:
        weight: Per-degree mixing `W ∈ ℝ^((l_max+1)×C_out×C_in)`.
        bias: Optional bias `b ∈ ℝ^(C_out×1×1)`, or `None`.
        degree_index: Degree `l` of each spherical-harmonic coefficient, used to
            gather the matrix `Wₗ` for it.
        in_channels: Number of input channels `C_in`.
        out_channels: Number of output channels `C_out`.
        l_max: Band limit `l_max`.

    Examples:
        Three input channels mapped to five on a 12 × 24 grid:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from functax.transform import SphericalHarmonicTransform
        >>> from geonnax.layers import SphericalSpectralConv
        >>> sht = SphericalHarmonicTransform.init(12, 24, 8)
        >>> conv = SphericalSpectralConv.init(3, 5, 8, key=jr.PRNGKey(0))
        >>> conv(jnp.ones((3, 12, 24)), sht).shape
        (5, 12, 24)

        Without a bias the `bias` field is `None`:

        >>> conv_nb = SphericalSpectralConv.init(3, 5, 8, key=jr.PRNGKey(0), bias=False)
        >>> conv_nb.bias is None
        True

        Batch with `vmap`, with the transform held fixed:

        >>> batched = jax.vmap(lambda z: conv(z, sht))(jnp.ones((2, 3, 12, 24)))
        >>> batched.shape
        (2, 5, 12, 24)
    """

    weight: Float[Array, "L C_out C_in"]
    bias: Float[Array, "C_out 1 1"] | None
    degree_index: Array
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    l_max: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        l_max: int,
        *,
        key: Array,
        bias: bool = True,
        init_scale: float | None = None,
    ) -> SphericalSpectralConv:
        """Construct a spherical spectral convolution for band limit `l_max`.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            l_max: Band limit `l_max`, which gives `l_max + 1` degrees.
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
        weight = scale * jax.random.normal(key, (l_max + 1, out_channels, in_channels))
        # b = 0
        bias_arr = jnp.zeros((out_channels, 1, 1)) if bias else None
        # each coefficient reads the matrix of its own degree
        degree_index = jnp.asarray(harmonic_degrees(l_max), dtype=jnp.int32)
        return cls(
            weight=weight,
            bias=bias_arr,
            degree_index=degree_index,
            in_channels=in_channels,
            out_channels=out_channels,
            l_max=l_max,
        )

    def __call__(
        self,
        x: Float[Array, "C_in n_lat n_lon"],
        sht: SphericalHarmonicTransform,
    ) -> Float[Array, "C_out n_lat n_lon"]:
        """Apply the per-degree channel mixing to a field on the grid.

        Args:
            x: The field `x ∈ ℝ^(C_in×n_lat×n_lon)`.
            sht: The spherical harmonic transform, shared with the network.

        Returns:
            The field `y ∈ ℝ^(C_out×n_lat×n_lon)`.
        """
        # ĉ = SHT(x)
        coeffs = sht.forward(x)
        # Wₗ for the degree l of each coefficient
        w_per_coeff = self.weight[self.degree_index]
        # ŷₗₘ = Wₗ ĉₗₘ
        out_coeffs = jnp.einsum("moi,im->om", w_per_coeff, coeffs)
        # y = SHT⁻¹(ŷ), then + b
        out = sht.inverse(out_coeffs)
        if self.bias is not None:
            out = out + self.bias
        return out


__all__ = ["SphericalSpectralConv"]
