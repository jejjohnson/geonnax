"""Wavelet Neural Operator (Tripura & Chakraborty, 2023) and its blocks.

Holds `WNOBlock` and `WNO`. The FNO's Fourier transform is replaced by a discrete
wavelet transform `𝓦`, so the spectral term is multi-resolution and captures localised
structure that global Fourier modes smear out.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
from jaxtyping import Array, Float

from geonnax._src.layers._primitives import pointwise
from geonnax._src.layers._wavelet import Wavelet, WaveletConv


class WNOBlock(eqx.Module):
    """One wavelet layer: a wavelet convolution plus a pointwise skip.

    The layer maps `v ∈ ℝ^(C×*spatial)` to `σ(𝓚 v + W v)`. The global term is the
    multi-resolution convolution `𝓚 = 𝓦⁻¹ R 𝓦`, where `𝓦` is the discrete wavelet
    transform over `level` levels, and `W` is a local `1×1` channel mix.

    Args:
        wavelet_conv: Global wavelet-domain mixing `𝓚`, a `WaveletConv`.
        pointwise: Local `1×1` channel-mixing skip `W`.
        activation: Pointwise nonlinearity `σ`, static.
        use_activation: Whether to apply `σ`, static; `False` for a linear block.

    Examples:
        A block keeps the channel width and the grid:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import WNOBlock
        >>> blk = WNOBlock.init(8, 2, key=jr.PRNGKey(0), wavelet="db4", level=2)
        >>> blk(jnp.ones((8, 32, 32))).shape
        (8, 32, 32)

        A one-dimensional block with a Haar wavelet:

        >>> blk_1d = WNOBlock.init(4, 1, key=jr.PRNGKey(0), wavelet="haar")
        >>> blk_1d(jnp.ones((4, 16))).shape
        (4, 16)

        Composition with `jax.vmap` over a batch:

        >>> import jax
        >>> jax.vmap(blk)(jnp.ones((4, 8, 32, 32))).shape
        (4, 8, 32, 32)
    """

    wavelet_conv: WaveletConv
    pointwise: eqx.nn.Conv
    activation: Callable[[Array], Array] = eqx.field(static=True)
    use_activation: bool = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        wavelet: Wavelet = "db4",
        level: int = 1,
        activation: Callable[[Array], Array] = jax.nn.gelu,
        use_activation: bool = True,
    ) -> WNOBlock:
        """Construct a wavelet block at fixed channel width `C`.

        Args:
            channels: Channel width `C`, kept on input and output.
            num_spatial_dims: Number of spatial axes `d`.
            key: PRNG key, split between the wavelet and the pointwise weights.
            wavelet: Wavelet name, as in `WNO`.
            level: Number of DWT levels in the block.
            activation: Pointwise nonlinearity `σ`.
            use_activation: Whether to apply `σ`.

        Returns:
            A `WNOBlock` on `C` channels.
        """
        k_w, k_pw = jax.random.split(key)
        wavelet_conv = WaveletConv.init(
            channels,
            channels,
            num_spatial_dims,
            key=k_w,
            wavelet=wavelet,
            level=level,
        )
        skip = pointwise(num_spatial_dims, channels, channels, key=k_pw)
        return cls(
            wavelet_conv=wavelet_conv,
            pointwise=skip,
            activation=activation,
            use_activation=use_activation,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply the wavelet and pointwise terms, then the activation."""
        # h = 𝓚 x + W x
        h = self.wavelet_conv(x) + self.pointwise(x)
        # y = σ(h), or y = h for a linear block
        return self.activation(h) if self.use_activation else h


class WNO(eqx.Module):
    """Wavelet Neural Operator: lifting, wavelet blocks, then projection.

    The operator maps `x ∈ ℝ^(C_in×*spatial)` to `y ∈ ℝ^(C_out×*spatial)` through the
    same steps as `FNO`, with each spectral term replaced by a wavelet convolution:

        v₀ = P x,    v_{l+1} = σ(𝓚_l v_l + W_l v_l),    y = Q₂ σ(Q₁ v_L),

    with `σ` omitted on the last block. Each spatial extent must be divisible by
    `2 ** level`. Wavelet mixing captures sharp or non-stationary structure that
    the FNO's global Fourier modes smear out (Tripura and Chakraborty, 2023).

    Args:
        lifting: Pointwise map `P`, from `C_in` to `C_hidden` channels.
        blocks: The wavelet layers.
        proj1: First projection `Q₁`, from `C_hidden` to the projection width.
        proj2: Second projection `Q₂`, to `C_out` channels.
        activation: Pointwise nonlinearity `σ`, static.
        num_spatial_dims: Number of spatial axes `d`, static.
        in_channels: Input channels `C_in`, static.
        out_channels: Output channels `C_out`, static.
        hidden_channels: Hidden channel width `C_hidden`, static.

    Examples:
        A 2D wavelet operator mapping a 3-channel field to 1 channel, with each axis
        divisible by `2 ** level`:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import WNO
        >>> op = WNO.init(3, 1, num_spatial_dims=2, key=jr.PRNGKey(0),
        ...               hidden_channels=16, n_layers=3, wavelet="db4", level=2)
        >>> op(jnp.ones((3, 64, 64))).shape
        (1, 64, 64)

        A one-dimensional operator with a Haar wavelet over two levels:

        >>> op_1d = WNO.init(2, 1, num_spatial_dims=1, key=jr.PRNGKey(0),
        ...                  hidden_channels=8, n_layers=2, wavelet="haar", level=2)
        >>> op_1d(jnp.ones((2, 16))).shape
        (1, 16)

        Composition with `jax.vmap` over a batch:

        >>> jax.vmap(op)(jnp.ones((4, 3, 64, 64))).shape
        (4, 1, 64, 64)
    """

    lifting: eqx.nn.Conv
    blocks: list[WNOBlock]
    proj1: eqx.nn.Conv
    proj2: eqx.nn.Conv
    activation: Callable[[Array], Array] = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        hidden_channels: int = 32,
        n_layers: int = 4,
        wavelet: Wavelet = "db4",
        level: int = 1,
        projection_channels: int | None = None,
        activation: Callable[[Array], Array] = jax.nn.gelu,
    ) -> WNO:
        """Construct a WNO.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            num_spatial_dims: Number of spatial axes `d`, one to three.
            key: PRNG key.
            hidden_channels: Channel width of the wavelet blocks.
            n_layers: Number of wavelet blocks.
            wavelet: Wavelet name: `"haar"`, Daubechies `"db2"` to `"db5"`, Symlets
                `"sym4"` to `"sym6"`, or Coiflets `"coif1"` and `"coif2"`.
            level: Number of DWT levels per block.
            projection_channels: Hidden width of the projection MLP; defaults to
                `hidden_channels`.
            activation: Pointwise nonlinearity `σ`.

        Returns:
            A `WNO` from `C_in` to `C_out` channels.

        Raises:
            ValueError: If `n_layers < 1` or `num_spatial_dims < 1`.
        """
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        if num_spatial_dims < 1:
            raise ValueError(f"num_spatial_dims must be >= 1, got {num_spatial_dims}.")
        d = num_spatial_dims
        projection_channels = projection_channels or hidden_channels

        k_lift, k_p1, k_p2, k_blocks = jax.random.split(key, 4)
        lifting = pointwise(d, in_channels, hidden_channels, key=k_lift)
        bkeys = jax.random.split(k_blocks, n_layers)
        blocks = [
            WNOBlock.init(
                hidden_channels,
                d,
                key=bkeys[i],
                wavelet=wavelet,
                level=level,
                activation=activation,
                # The last wavelet block stays linear before projection.
                use_activation=i < n_layers - 1,
            )
            for i in range(n_layers)
        ]
        proj1 = pointwise(d, hidden_channels, projection_channels, key=k_p1)
        proj2 = pointwise(d, projection_channels, out_channels, key=k_p2)
        return cls(
            lifting=lifting,
            blocks=blocks,
            proj1=proj1,
            proj2=proj2,
            activation=activation,
            num_spatial_dims=d,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *spatial"]:
        """Apply the lifting, the wavelet blocks and the projection to one field."""
        # v₀ = P x
        x = self.lifting(x)
        for block in self.blocks:
            # vₗ₊₁ = blockₗ(vₗ)
            x = block(x)
        # v ← σ(Q₁ v)
        x = self.activation(self.proj1(x))
        # y = Q₂ v
        x = self.proj2(x)
        return x


WaveletNeuralOperator = WNO
"""Verbose alias for `WNO`."""
