"""The locally connected convolution: a separate kernel at every output location."""

from __future__ import annotations

import math

import einx
import equinox as eqx
import jax
from jaxtyping import Array, Float


# the dimension numbers of a batch-1, channel-first call, by spatial rank
_DIMENSION_NUMBERS = {
    1: ("NCH", "OIH", "NCH"),
    2: ("NCHW", "OIHW", "NCHW"),
    3: ("NCDHW", "OIDHW", "NCDHW"),
}


def _per_axis(value: int | tuple[int, ...], rank: int, name: str) -> tuple[int, ...]:
    """One positive integer per spatial axis, from one or from a tuple of `rank`."""
    values = (value,) * rank if isinstance(value, int) else tuple(value)
    if len(values) != rank or any(v < 1 for v in values):
        msg = f"{name} must be a positive int or {rank} of them, got {value}"
        raise ValueError(msg)
    return values


def _out_shape(
    in_shape: tuple[int, ...],
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    padding: str,
) -> tuple[int, ...]:
    """The output grid of a "SAME" (⌈n / s⌉) or "VALID" (⌊(n − k) / s⌋ + 1) window."""
    if padding == "SAME":
        return tuple(-(-n // s) for n, s in zip(in_shape, stride, strict=True))
    return tuple(
        (n - k) // s + 1 for n, k, s in zip(in_shape, kernel_size, stride, strict=True)
    )


class LocalConv(eqx.Module):
    """A locally connected layer: a convolution whose kernel differs at every location.

        y_o(p) = b_o(p) + ∑_c ∑_{q ∈ 𝒩(p)} W_p[o, c, q] x_c(p + q)

    with 𝒩(p) the window of kernel offsets at output location p and W_p the
    kernel that location owns; a convolution is the case where W_p is the same
    everywhere. It suits fields whose statistics change with position (a
    fixed domain with a coast, a mountain range, a sensor footprint), at the
    cost of translation equivariance and of the grid being fixed at `init`.

    The layer holds C_out · C_in · ∏k · ∏out weights, which grows with the
    grid: a 3×3 layer from 16 to 16 channels on a 256×256 grid holds about
    151 million (16 · 16 · 9 · 65 536). Use it on coarse grids or narrow
    channels.

    Args:
        weight: The kernels W, shape `(C_out, C_in · ∏k, *out)`, the middle
            axis channel-major (c, then the kernel offsets in row-major order).
        bias: The bias b, shape `(C_out, *out)`, or `None`.
        kernel_size: The kernel side k per spatial axis.
        stride: The stride s per spatial axis.
        padding: `"SAME"` or `"VALID"`.
        in_shape: The input grid the layer is built for.

    Examples:
        On a fixed 2-D grid:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import LocalConv
        >>> layer = LocalConv.init(4, 8, (12, 16), key=jr.PRNGKey(0))
        >>> layer(jnp.ones((4, 12, 16))).shape
        (8, 12, 16)

        A 1-D layer with stride 2 and no padding:

        >>> strided = LocalConv.init(
        ...     2, 3, (11,), key=jr.PRNGKey(1), stride=2, padding="VALID")
        >>> strided(jnp.ones((2, 11))).shape
        (3, 5)

        Batched with `vmap`:

        >>> import jax
        >>> jax.vmap(layer)(jnp.ones((5, 4, 12, 16))).shape
        (5, 8, 12, 16)

    References:
        Taigman, Y. et al. (2014), "DeepFace: closing the gap to human-level
        performance in face verification", CVPR.
    """

    weight: Float[Array, "C_out C_in_k *out"]
    bias: Float[Array, "C_out *out"] | None
    kernel_size: tuple[int, ...] = eqx.field(static=True)
    stride: tuple[int, ...] = eqx.field(static=True)
    padding: str = eqx.field(static=True)
    in_shape: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        in_shape: tuple[int, ...],
        *,
        key: Array,
        kernel_size: int | tuple[int, ...] = 3,
        stride: int | tuple[int, ...] = 1,
        padding: str = "SAME",
        use_bias: bool = True,
    ) -> LocalConv:
        """Build the layer for one input grid, with Equinox's convolution init.

        Every weight and bias is drawn from U(−a, a), a = 1/√(C_in · ∏k),
        independently at each location, as `equinox.nn.Conv` draws one kernel.

        Args:
            in_channels: The input channels C_in.
            out_channels: The output channels C_out.
            in_shape: The input grid, 1 to 3 axes.
            key: PRNG key for the weights and the bias.
            kernel_size: The kernel side k, one or one per axis.
            stride: The stride s, one or one per axis.
            padding: `"SAME"` (output grid ⌈n / s⌉) or `"VALID"`.
            use_bias: Whether to add a bias per location.

        Returns:
            A `LocalConv`.

        Raises:
            ValueError: If a channel count, a kernel side or a stride is not
                positive, the grid has not 1 to 3 axes, `padding` is unknown,
                or a `"VALID"` kernel is larger than the grid.
        """
        rank = len(in_shape)
        if rank not in _DIMENSION_NUMBERS:
            msg = f"in_shape must have 1 to 3 axes, got {in_shape}"
            raise ValueError(msg)
        if in_channels < 1 or out_channels < 1:
            msg = (
                "channel counts must be positive, got "
                f"in_channels={in_channels}, out_channels={out_channels}"
            )
            raise ValueError(msg)
        if padding not in ("SAME", "VALID"):
            msg = f"padding must be 'SAME' or 'VALID', got {padding!r}"
            raise ValueError(msg)
        kernel = _per_axis(kernel_size, rank, "kernel_size")
        strides = _per_axis(stride, rank, "stride")
        out_shape = _out_shape(tuple(in_shape), kernel, strides, padding)
        if any(n < 1 for n in out_shape):
            msg = f"kernel_size {kernel} is larger than the grid {in_shape}"
            raise ValueError(msg)
        fan_in = in_channels * math.prod(kernel)
        # a = 1/√(C_in · ∏k)
        limit = 1.0 / math.sqrt(fan_in)
        weight_key, bias_key = jax.random.split(key)
        weight = jax.random.uniform(
            weight_key,
            (out_channels, fan_in, *out_shape),
            minval=-limit,
            maxval=limit,
        )
        bias = None
        if use_bias:
            bias = jax.random.uniform(
                bias_key, (out_channels, *out_shape), minval=-limit, maxval=limit
            )
        return cls(
            weight=weight,
            bias=bias,
            kernel_size=kernel,
            stride=strides,
            padding=padding,
            in_shape=tuple(in_shape),
        )

    def __call__(self, x: Float[Array, "C_in *spatial"]) -> Float[Array, "C_out *out"]:
        """Apply the per-location kernels to one `(C_in, *spatial)` example.

        Args:
            x: The input field x on the grid `in_shape`.

        Returns:
            The output field y, shape `(C_out, *out)`.

        Raises:
            ValueError: If the grid of `x` is not `in_shape`.
        """
        if tuple(x.shape[1:]) != self.in_shape:
            msg = (
                f"LocalConv was built for the grid {self.in_shape}, "
                f"got {tuple(x.shape[1:])}"
            )
            raise ValueError(msg)
        batched = einx.id("c ... -> 1 c ...", x)
        # yₒ(p) = ∑_c ∑_q W_p[o, c, q] x_c(p + q)
        out = jax.lax.conv_general_dilated_local(
            batched,
            self.weight,
            self.stride,
            self.padding,
            self.kernel_size,
            dimension_numbers=_DIMENSION_NUMBERS[len(self.in_shape)],
        )
        y = einx.id("1 o ... -> o ...", out)
        if self.bias is None:
            return y
        # y ← y + b
        return y + self.bias
