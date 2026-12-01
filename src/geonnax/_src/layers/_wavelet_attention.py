"""Wavelet-domain self-attention, the MSWT core (Wang et al., 2026).

Holds `WaveletAttention`, which runs self-attention over the sub-bands of a
single-level DWT instead of over the physical grid, composed from existing layers.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geonnax._src.layers._attention import Attention, WindowedAttention
from geonnax._src.layers._conv import StandardizedConv
from geonnax._src.layers._wavelet import Wavelet, _flatten, _unflatten, dwt, idwt


class WaveletAttention(eqx.Module):
    """Self-attention performed inside the wavelet domain (Wang et al., 2026).

    The channels are compressed by `2**d`, a single-level DWT exposes the `2**d`
    sub-bands, which are stacked back to the full width at half resolution, and
    the sub-bands are mixed by a local convolution and then by global attention.
    The inverse DWT and the channel restoration then return the field:

        h = P_in x,    z = Band(𝒲(h)),    y = z + Attn(z),    out = P_out 𝒲⁻¹(y)

    The detail bands stay explicit in the attended representation, so they are
    not silently smoothed away. This is the inductive bias the paper uses against
    the spectral bias of grid-space attention. The map is shape-preserving,
    `(C, *spatial) -> (C, *spatial)`, and each spatial extent must be even.

    Args:
        proj_in: Channel compression `dim -> dim // 2**d`.
        proj_out: Channel restoration `dim // 2**d -> dim`.
        band_conv: Local `3×3` mixing across the stacked sub-bands.
        attention: Global `Attention`, or Swin `WindowedAttention` over the bands.
        wavelet: Wavelet family used for the sub-band split (static).
        num_spatial_dims: Number of spatial axes `d` (static).

    Examples:
        A 2-D field with 16 channels:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import WaveletAttention
        >>> wa = WaveletAttention.init(16, 2, key=jr.PRNGKey(0))
        >>> wa(jnp.ones((16, 32, 32))).shape
        (16, 32, 32)

        A one-dimensional field, with Swin-style windowed attention:

        >>> wa_1d = WaveletAttention.init(8, 1, key=jr.PRNGKey(0), window=4)
        >>> wa_1d(jnp.ones((8, 32))).shape
        (8, 32)

        Composition with `vmap` over a batch of fields:

        >>> import jax
        >>> jax.vmap(wa)(jnp.ones((2, 16, 16, 16))).shape
        (2, 16, 16, 16)
    """

    proj_in: StandardizedConv
    proj_out: StandardizedConv
    band_conv: StandardizedConv
    attention: Attention | WindowedAttention
    wavelet: Wavelet = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        dim: int,
        num_spatial_dims: int,
        *,
        key: Array,
        wavelet: Wavelet = "haar",
        heads: int = 4,
        dim_head: int = 32,
        groups: int = 8,
        window: int | None = None,
    ) -> WaveletAttention:
        """Construct a wavelet-attention layer.

        Args:
            dim: Channel width (must be divisible by `2**num_spatial_dims`).
            num_spatial_dims: Number of spatial axes (1, 2, or 3).
            key: PRNG key.
            wavelet: Wavelet family for the sub-band split (`"haar"` default,
                matching the paper; any `geonnax.layers.Wavelet` is accepted).
            heads: Attention heads.
            dim_head: Channels per attention head.
            groups: GroupNorm groups for the attention pre-norm.
            window: If given, use Swin-style `WindowedAttention` with this window
                side (`O(N * window**d)`); otherwise global `Attention`
                (`O(N**2)`, suitable for modest grids only).

        Raises:
            ValueError: If `num_spatial_dims < 1` or `dim` is not divisible
                by `2**num_spatial_dims`.
        """
        if num_spatial_dims < 1:
            raise ValueError(f"num_spatial_dims must be >= 1, got {num_spatial_dims}.")
        factor = 2**num_spatial_dims
        if dim % factor == 0:
            compressed = dim // factor
        else:
            raise ValueError(
                f"dim must be divisible by 2**num_spatial_dims ({factor}), "
                f"got dim={dim}."
            )
        k_in, k_band, k_attn, k_out = jax.random.split(key, 4)
        proj_in = StandardizedConv.init(num_spatial_dims, dim, compressed, 1, key=k_in)
        band_conv = StandardizedConv.init(
            num_spatial_dims, dim, dim, 3, key=k_band, padding=1
        )
        attention: Attention | WindowedAttention
        if window is None:
            attention = Attention.init(
                dim,
                num_spatial_dims,
                key=k_attn,
                heads=heads,
                dim_head=dim_head,
                groups=groups,
            )
        else:
            attention = WindowedAttention.init(
                dim,
                num_spatial_dims,
                window=window,
                key=k_attn,
                heads=heads,
                dim_head=dim_head,
                groups=groups,
            )
        proj_out = StandardizedConv.init(
            num_spatial_dims, compressed, dim, 1, key=k_out
        )
        return cls(
            proj_in=proj_in,
            proj_out=proj_out,
            band_conv=band_conv,
            attention=attention,
            wavelet=wavelet,
            num_spatial_dims=num_spatial_dims,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Attend over the wavelet sub-bands of a channel-first field.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)` with even spatial extents.

        Returns:
            The field of the same shape as `x`.

        Raises:
            ValueError: If a spatial extent is odd.
        """
        spatial = x.shape[1:]
        if any(s % 2 for s in spatial):
            raise ValueError(
                f"WaveletAttention needs even spatial extents, got {spatial}."
            )
        axes = tuple(range(1, self.num_spatial_dims + 1))
        factor = 2**self.num_spatial_dims

        # h = P_in x
        h = self.proj_in(x)
        bands, layout = _flatten(dwt(h, self.wavelet, 1, axes))
        # the list holds 2**d bands, which einx cannot concatenate in one pattern
        stacked = jnp.concatenate(bands, axis=0)

        # z = Band(stacked)
        y = self.band_conv(stacked)
        # y ← z + Attn(z), local then global mixing over the sub-bands
        y = y + self.attention(y)

        # the split returns a list of 2**d bands, which einx cannot name in one pattern
        coeffs = _unflatten(list(jnp.split(y, factor, axis=0)), layout)
        # out = 𝒲⁻¹(coeffs)
        out = idwt(coeffs, self.wavelet, axes)
        # y = P_out(out)
        return self.proj_out(out)


__all__ = ["WaveletAttention"]
