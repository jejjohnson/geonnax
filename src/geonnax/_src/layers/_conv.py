"""Weight-standardised convolution and factor-2 pixel-shuffle resampling layers."""

from __future__ import annotations

import einx
import equinox as eqx
import jax
from jaxtyping import Array, Float

from geonnax._src.layers._primitives import shuffle_kwargs, shuffle_patterns


class StandardizedConv(eqx.Module):
    """Convolution with optional on-the-fly weight standardisation.

    Wraps `equinox.nn.Conv`. When `standardize` is set, each output filter's
    weights are standardised at call time to zero mean and variance near `1/n` (Qiao
    et al., 2019, "Weight Standardization", with the fan-in scaling of Brock et al.,
    2021). Paired with GroupNorm, this stabilises training at the small effective
    batch sizes common in scientific workloads.

    For a kernel `W`, the standardised kernel is

        Ŵ = (W − μ_W) / √(n (σ²_W + ε)),

    with `μ_W` and `σ²_W` taken per output filter over its `n` weights, the fan-in
    (input channels per group times kernel points). Without the `1/√n`, every
    layer would multiply the scale of its input by about `√n`, which compounds
    with depth wherever no normalisation follows the convolution.

    Args:
        conv: The underlying Equinox convolution.
        standardize: Whether to standardise the weights before convolving.
        eps: Numerical floor `ε` added to the per-filter variance.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import StandardizedConv
        >>> conv = StandardizedConv.init(  # 2D, 3->8 channels, 3x3, same pad
        ...     2, 3, 8, 3, key=jr.PRNGKey(0), padding=1, standardize=True)
        >>> conv(jnp.ones((3, 16, 16))).shape
        (8, 16, 16)

        A one-dimensional convolution with the same weight standardisation:

        >>> conv_1d = StandardizedConv.init(
        ...     1, 3, 8, 3, key=jr.PRNGKey(0), padding=1, standardize=True)
        >>> conv_1d(jnp.ones((3, 16))).shape
        (8, 16)

        Composition with `vmap` over a batch of fields:

        >>> import jax
        >>> jax.vmap(conv)(jnp.ones((4, 3, 16, 16))).shape
        (4, 8, 16, 16)

    References:
        - Qiao et al. (2019), "Micro-Batch Training with Batch-Channel
          Normalization and Weight Standardization", arXiv:1903.10520.
        - Brock et al. (2021), "Characterizing signal propagation to close the
          performance gap in unnormalized ResNets", arXiv:2101.08692.
    """

    conv: eqx.nn.Conv
    standardize: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        num_spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        key: Array,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        use_bias: bool = True,
        standardize: bool = False,
        eps: float = 1e-5,
    ) -> StandardizedConv:
        """Construct a convolution, optionally with weight standardisation.

        Args:
            num_spatial_dims: Number of spatial axes the convolution acts on.
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            kernel_size: Side of the square kernel.
            key: PRNG key for the weights.
            stride: Convolution stride.
            padding: Zero padding on each side.
            groups: Number of channel groups.
            use_bias: Whether to add a learned bias.
            standardize: Whether to standardise the weights before convolving.
            eps: Numerical floor `ε` added to the per-filter variance.

        Returns:
            A `StandardizedConv` layer.
        """
        conv = eqx.nn.Conv(
            num_spatial_dims=num_spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            use_bias=use_bias,
            key=key,
        )
        return cls(conv=conv, standardize=standardize, eps=eps)

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *out_spatial"]:
        """Convolve one `(C_in, *spatial)` example.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`.

        Returns:
            The convolved field, with the output spatial shape of `conv`.
        """
        if not self.standardize:
            return self.conv(x)
        w = self.conv.weight
        # μ_W and σ²_W, per output filter
        mean = einx.mean("o [...]", w)
        var = einx.var("o [...]", w)
        # n, the fan-in: weights per output filter
        fan_in = w.size // w.shape[0]
        # Ŵ = (W − μ_W) / √(n (σ²_W + ε))
        centred = einx.subtract("o ..., o -> o ...", w, mean)
        inv_std = jax.lax.rsqrt(fan_in * (var + self.eps))
        w = einx.multiply("o ..., o -> o ...", centred, inv_std)
        conv = eqx.tree_at(lambda c: c.weight, self.conv, w)
        return conv(x)


class Downsample(eqx.Module):
    """Factor-2 downsample by space-to-depth, then a `1×1` convolution.

    Folding the spatial patches into channels, rather than using a strided
    convolution, keeps all information available to the channel mix and avoids
    aliasing. Each spatial extent must be even. With `S` the space-to-depth fold,
    the layer computes `y = W S(x)`, where `S(x)` has `2^d` times the channels at
    half the resolution.

    Args:
        conv: `1×1` convolution mapping `in · 2^d → out` channels.
        num_spatial_dims: Number of trailing spatial axes, `d`.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import Downsample
        >>> down = Downsample.init(4, 8, 2, key=jr.PRNGKey(0))
        >>> down(jnp.ones((4, 16, 16))).shape   # halves spatial, sets channels
        (8, 8, 8)

        A one-dimensional field halves its single spatial axis:

        >>> down_1d = Downsample.init(4, 8, 1, key=jr.PRNGKey(0))
        >>> down_1d(jnp.ones((4, 16))).shape
        (8, 8)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(down)(jnp.ones((2, 4, 16, 16))).shape
        (2, 8, 8, 8)
    """

    conv: StandardizedConv
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        weight_standardize: bool = False,
    ) -> Downsample:
        """Construct a downsample block.

        Args:
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            num_spatial_dims: Number of trailing spatial axes `d`.
            key: PRNG key for the `1×1` convolution.
            weight_standardize: Whether to standardise the convolution weights.

        Returns:
            A `Downsample` mapping `C_in` to `C_out` channels at half resolution.
        """
        folded = in_channels * (2**num_spatial_dims)
        conv = StandardizedConv.init(
            num_spatial_dims,
            folded,
            out_channels,
            1,
            key=key,
            standardize=weight_standardize,
        )
        return cls(conv=conv, num_spatial_dims=num_spatial_dims)

    def __call__(self, x: Float[Array, "C_in *spatial"]) -> Float[Array, "C_out *half"]:
        """Fold each 2-by-2 patch into channels, then mix them.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`, with even spatial extents.

        Returns:
            The field `y ∈ ℝ^(C_out×*half)`, with each spatial extent halved.
        """
        down, _ = shuffle_patterns(self.num_spatial_dims)
        # einx's keyword-only `backend` precedes **parameters, so unpacking a
        # dict of axis sizes trips ty's argument-type check; the keys are axes.
        sizes = shuffle_kwargs(self.num_spatial_dims)
        # S(x), space-to-depth
        x = einx.id(down, x, **sizes)  # ty: ignore[invalid-argument-type]
        # y = W S(x)
        return self.conv(x)


class Upsample(eqx.Module):
    """Factor-2 upsample by pixel shuffle: a `1×1` convolution, then depth-to-space.

    The sub-pixel convolution (Shi et al., 2016) avoids the checkerboard artefacts
    of transposed convolutions. With `D` the depth-to-space shuffle, the layer
    computes `y = D(W x)`.

    Args:
        conv: `1×1` convolution mapping `in → out · 2^d` channels.
        num_spatial_dims: Number of trailing spatial axes, `d`.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import Upsample
        >>> up = Upsample.init(8, 4, 2, key=jr.PRNGKey(0))
        >>> up(jnp.ones((8, 8, 8))).shape   # doubles spatial, sets channels
        (4, 16, 16)

        A one-dimensional field doubles its single spatial axis:

        >>> up_1d = Upsample.init(8, 4, 1, key=jr.PRNGKey(0))
        >>> up_1d(jnp.ones((8, 8))).shape
        (4, 16)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(up)(jnp.ones((2, 8, 8, 8))).shape
        (2, 4, 16, 16)
    """

    conv: StandardizedConv
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        weight_standardize: bool = False,
    ) -> Upsample:
        """Construct an upsample block.

        Args:
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            num_spatial_dims: Number of trailing spatial axes `d`.
            key: PRNG key for the `1×1` convolution.
            weight_standardize: Whether to standardise the convolution weights.

        Returns:
            An `Upsample` mapping `C_in` to `C_out` channels at double resolution.
        """
        expanded = out_channels * (2**num_spatial_dims)
        conv = StandardizedConv.init(
            num_spatial_dims,
            in_channels,
            expanded,
            1,
            key=key,
            standardize=weight_standardize,
        )
        return cls(conv=conv, num_spatial_dims=num_spatial_dims)

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *double"]:
        """Expand channels, then shuffle them into the spatial axes.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`.

        Returns:
            The field `y ∈ ℝ^(C_out×*double)`, with each spatial extent doubled.
        """
        _, up = shuffle_patterns(self.num_spatial_dims)
        # y = W x
        x = self.conv(x)
        sizes = shuffle_kwargs(self.num_spatial_dims)
        # y = D(y), depth-to-space
        return einx.id(up, x, **sizes)  # ty: ignore[invalid-argument-type]


__all__ = ["Downsample", "StandardizedConv", "Upsample"]
