"""Spherical Fourier Neural Operator (Bonev et al., 2023) and its blocks.

Holds `SphericalFNOBlock` and `SFNO`. The FNO's planar FFT is replaced by a spherical
harmonic transform `𝓢`, so the operator acts on fields sampled on a latitude-longitude
grid of the sphere.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
from functax.transform import SphericalHarmonicTransform
from jaxtyping import Array, Float

from geonnax._src.layers._primitives import pointwise
from geonnax._src.layers._spherical_conv import SphericalSpectralConv


class SphericalFNOBlock(eqx.Module):
    """One spherical Fourier layer: a spherical spectral convolution plus a skip.

    The layer maps `v ∈ ℝ^(C×n_lat×n_lon)` to `σ(𝓚 v + W v)`. The global term is the
    spherical convolution `𝓚 = 𝓢⁻¹ R 𝓢`, and `W` is a local `1×1` channel mix. The
    shared transform `𝓢` is passed at call time (see `SFNO`).

    Args:
        spectral: Spherical spectral mixing `𝓚`, a `SphericalSpectralConv`.
        pointwise: Local `1×1` channel-mixing skip `W`.
        activation: Pointwise nonlinearity `σ`, static.
        use_activation: Whether to apply `σ`, static.

    Examples:
        A block keeps the channel width and the grid:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from functax.transform import SphericalHarmonicTransform
        >>> from geonnax.operators import SphericalFNOBlock
        >>> sht = SphericalHarmonicTransform.init(12, 24, 8)
        >>> blk = SphericalFNOBlock.init(4, 8, key=jr.PRNGKey(0))
        >>> blk(jnp.ones((4, 12, 24)), sht).shape
        (4, 12, 24)

        A coarser grid with a lower band limit keeps its shape too:

        >>> sht_small = SphericalHarmonicTransform.init(8, 16, 4)
        >>> blk_small = SphericalFNOBlock.init(4, 4, key=jr.PRNGKey(0))
        >>> blk_small(jnp.ones((4, 8, 16)), sht_small).shape
        (4, 8, 16)

        Composition with `jax.vmap` over a batch, with the transform held fixed:

        >>> import jax
        >>> jax.vmap(lambda v: blk(v, sht))(jnp.ones((2, 4, 12, 24))).shape
        (2, 4, 12, 24)
    """

    spectral: SphericalSpectralConv
    pointwise: eqx.nn.Conv
    activation: Callable[[Array], Array] = eqx.field(static=True)
    use_activation: bool = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        channels: int,
        l_max: int,
        *,
        key: Array,
        activation: Callable[[Array], Array] = jax.nn.gelu,
        use_activation: bool = True,
    ) -> SphericalFNOBlock:
        """Construct a spherical Fourier block at fixed channel width `C`.

        Args:
            channels: Channel width `C`, kept on input and output.
            l_max: Spherical-harmonic band limit of the spectral term.
            key: PRNG key, split between the spectral and the pointwise weights.
            activation: Pointwise nonlinearity `σ`.
            use_activation: Whether to apply `σ`.

        Returns:
            A `SphericalFNOBlock` on `C` channels.
        """
        k_sp, k_pw = jax.random.split(key)
        spectral = SphericalSpectralConv.init(channels, channels, l_max, key=k_sp)
        skip = pointwise(2, channels, channels, key=k_pw)
        return cls(
            spectral=spectral,
            pointwise=skip,
            activation=activation,
            use_activation=use_activation,
        )

    def __call__(
        self,
        x: Float[Array, "C n_lat n_lon"],
        sht: SphericalHarmonicTransform,
    ) -> Float[Array, "C n_lat n_lon"]:
        """Apply the spherical spectral and pointwise terms, then the activation."""
        # h = 𝓚 x + W x
        h = self.spectral(x, sht) + self.pointwise(x)
        # y = σ(h), or y = h for a linear block
        return self.activation(h) if self.use_activation else h


class SFNO(eqx.Module):
    """Spherical Fourier Neural Operator: lifting, spherical blocks, then projection.

    The operator maps `x ∈ ℝ^(C_in×n_lat×n_lon)` on the transform's Gauss–Legendre
    grid to `y ∈ ℝ^(C_out×n_lat×n_lon)` through the same steps as `FNO`, with every
    spherical block sharing one transform `𝓢`:

        v₀ = P x,    v_{l+1} = σ(𝓚_l v_l + W_l v_l),    y = Q₂ σ(Q₁ v_L),

    with `σ` omitted on the last block. The grid must resolve the band limit, so
    `n_lat > l_max` and `n_lon > 2 l_max` (Bonev et al., 2023).

    Args:
        sht: The shared spherical harmonic transform `𝓢`.
        lifting: Pointwise map `P`, from `C_in` to `C_hidden` channels.
        blocks: The spherical Fourier layers.
        proj1: First projection `Q₁`, from `C_hidden` to the projection width.
        proj2: Second projection `Q₂`, to `C_out` channels.
        activation: Pointwise nonlinearity `σ`, static.
        in_channels: Input channels `C_in`, static.
        out_channels: Output channels `C_out`, static.
        hidden_channels: Hidden channel width `C_hidden`, static.
        l_max: Spherical-harmonic band limit, static.

    Examples:
        Map a 3-channel field on a 16 × 32 lat/lon grid to 1 channel:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import SFNO
        >>> op = SFNO.init(3, 1, key=jr.PRNGKey(0), n_lat=16, n_lon=32,
        ...                l_max=10, hidden_channels=16, n_layers=3)
        >>> op(jnp.ones((3, 16, 32))).shape
        (1, 16, 32)

        A coarser grid with a lower band limit, from the same class:

        >>> op_small = SFNO.init(3, 1, key=jr.PRNGKey(0), n_lat=8, n_lon=16,
        ...                      l_max=4, hidden_channels=8, n_layers=2)
        >>> op_small(jnp.ones((3, 8, 16))).shape
        (1, 8, 16)

        Composition with `jax.vmap` over a batch:

        >>> jax.vmap(op)(jnp.ones((4, 3, 16, 32))).shape
        (4, 1, 16, 32)
    """

    sht: SphericalHarmonicTransform
    lifting: eqx.nn.Conv
    blocks: list[SphericalFNOBlock]
    proj1: eqx.nn.Conv
    proj2: eqx.nn.Conv
    activation: Callable[[Array], Array] = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)
    l_max: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        *,
        key: Array,
        n_lat: int,
        n_lon: int,
        l_max: int,
        hidden_channels: int = 32,
        n_layers: int = 4,
        projection_channels: int | None = None,
        activation: Callable[[Array], Array] = jax.nn.gelu,
    ) -> SFNO:
        """Construct an SFNO.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            key: PRNG key.
            n_lat: Number of Gauss–Legendre latitudes of the input grid.
            n_lon: Number of equispaced longitudes of the input grid.
            l_max: Spherical-harmonic band limit; use `l_max < n_lat`.
            hidden_channels: Channel width of the spherical blocks.
            n_layers: Number of spherical Fourier blocks.
            projection_channels: Hidden width of the projection MLP; defaults to
                `hidden_channels`.
            activation: Pointwise nonlinearity `σ`.

        Returns:
            An `SFNO` from `C_in` to `C_out` channels.

        Raises:
            ValueError: If `n_layers < 1`.
        """
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        projection_channels = projection_channels or hidden_channels

        # the transform checks that the grid resolves l_max
        sht = SphericalHarmonicTransform.init(n_lat, n_lon, l_max)
        k_lift, k_p1, k_p2, k_blocks = jax.random.split(key, 4)
        lifting = pointwise(2, in_channels, hidden_channels, key=k_lift)
        bkeys = jax.random.split(k_blocks, n_layers)
        blocks = [
            SphericalFNOBlock.init(
                hidden_channels,
                l_max,
                key=bkeys[i],
                activation=activation,
                use_activation=i < n_layers - 1,
            )
            for i in range(n_layers)
        ]
        proj1 = pointwise(2, hidden_channels, projection_channels, key=k_p1)
        proj2 = pointwise(2, projection_channels, out_channels, key=k_p2)
        return cls(
            sht=sht,
            lifting=lifting,
            blocks=blocks,
            proj1=proj1,
            proj2=proj2,
            activation=activation,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            l_max=l_max,
        )

    def __call__(
        self, x: Float[Array, "C_in n_lat n_lon"]
    ) -> Float[Array, "C_out n_lat n_lon"]:
        """Apply the lifting, the spherical blocks and the projection to one field."""
        # v₀ = P x
        x = self.lifting(x)
        for block in self.blocks:
            # vₗ₊₁ = blockₗ(vₗ), on the shared transform
            x = block(x, self.sht)
        # v ← σ(Q₁ v)
        x = self.activation(self.proj1(x))
        # y = Q₂ v
        x = self.proj2(x)
        return x
