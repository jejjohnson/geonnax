"""A full-kernel convolution through the FFT, zero-padded or periodic per axis."""

from __future__ import annotations

import math

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def _fast_size(n: int) -> int:
    """The smallest m ≥ n with no prime factor above 5, a fast FFT length."""
    m = max(n, 1)
    while True:
        rest = m
        for prime in (2, 3, 5):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return m
        m += 1


class FFTConv(eqx.Module):
    """A "same" convolution with a full kernel, computed as a product of spectra.

        yₒ(s) = bₒ + ∑_c ∑_q W[o, c, q] x_c(s + q)
        yₒ = bₒ + crop(𝓕⁻¹[∑_c 𝓕[x_c] · conj 𝓕[W_{o,c}]])

    the cross-correlation of `equinox.nn.Conv` with `padding="SAME"`, where 𝓕
    is the real FFT over the spatial axes and W is placed with its centre tap
    at index 0. A zero-padded axis is transformed at a fast length
    M ≥ N + r (r the kernel radius), so the circular product never reaches
    the kept samples; a periodic axis is transformed at N and gives the
    circular correlation, the convolution of the wrap-padded field.

    It costs O((C_in + C_out) M log M + C_out C_in M) instead of the
    O(C_out C_in N kᵈ) of a direct convolution, so it pays off for wide
    kernels. On a shared CPU (float32, 8 to 8 channels, 128×128, jitted) a
    direct convolution took 2.8, 8.7 and 18 ms for 9×9, 21×21 and 31×31
    kernels and this layer 8 to 10 ms for all three, so it overtakes between
    21×21 and 31×31; the crossover depends on the machine. Round-off grows like
    ε log M rather than ε kᵈ.

    Args:
        weight: The kernel W, shape `(C_out, C_in, *kernel)`, odd per axis.
        bias: The bias b, shape `(C_out,)`, or `None`.
        periodic: Per spatial axis, whether it wraps around.

    Examples:
        A wide kernel on a 2-D field, periodic in longitude:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import FFTConv
        >>> layer = FFTConv.init(3, 8, (15, 31), 2, key=jr.PRNGKey(0),
        ...                      periodic=(False, True))
        >>> layer(jnp.ones((3, 45, 90))).shape
        (8, 45, 90)

        A 1-D layer equals `equinox.nn.Conv` with "same" padding:

        >>> import equinox as eqx
        >>> conv = eqx.nn.Conv(1, 2, 2, 5, padding="SAME", key=jr.PRNGKey(1))
        >>> fft = FFTConv(weight=conv.weight, bias=conv.bias[:, 0], periodic=(False,))
        >>> x = jr.normal(jr.PRNGKey(2), (2, 20))
        >>> bool(jnp.allclose(fft(x), conv(x), atol=1e-5))
        True

        Gradients flow through the transforms:

        >>> import jax
        >>> grads = eqx.filter_grad(lambda m: m(jnp.ones((3, 45, 90))).sum())(layer)
        >>> grads.weight.shape
        (8, 3, 15, 31)
    """

    weight: Float[Array, "C_out C_in *kernel"]
    bias: Float[Array, " C_out"] | None
    periodic: tuple[bool, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Raise `ValueError` unless the kernel is odd and `periodic` fits its rank."""
        kernel = self.weight.shape[2:]
        if any(k % 2 == 0 for k in kernel):
            msg = f"the kernel must be odd on every axis, got {kernel}"
            raise ValueError(msg)
        if len(self.periodic) != len(kernel):
            msg = (
                f"periodic must have one flag per spatial axis ({len(kernel)}), "
                f"got {self.periodic}"
            )
            raise ValueError(msg)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        num_spatial_dims: int,
        *,
        key: Array,
        periodic: bool | tuple[bool, ...] = False,
        use_bias: bool = True,
    ) -> FFTConv:
        """Build the layer with Equinox's convolution init.

        Weights and bias are drawn from U(−a, a), a = 1/√(C_in · ∏k), as
        `equinox.nn.Conv` draws them.

        Args:
            in_channels: The input channels C_in.
            out_channels: The output channels C_out.
            kernel_size: The odd kernel side k, one or one per axis.
            num_spatial_dims: The number of spatial axes, 1 to 3.
            key: PRNG key for the weights and the bias.
            periodic: Whether each axis wraps around, one or one per axis.
            use_bias: Whether to add a bias per output channel.

        Returns:
            An `FFTConv`.

        Raises:
            ValueError: If a channel count is not positive, `num_spatial_dims`
                is not 1 to 3, or a kernel side is not a positive odd integer.
        """
        if num_spatial_dims not in (1, 2, 3):
            msg = f"num_spatial_dims must be 1, 2 or 3, got {num_spatial_dims}"
            raise ValueError(msg)
        if in_channels < 1 or out_channels < 1:
            msg = (
                "channel counts must be positive, got "
                f"in_channels={in_channels}, out_channels={out_channels}"
            )
            raise ValueError(msg)
        kernel = (
            (kernel_size,) * num_spatial_dims
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        if len(kernel) != num_spatial_dims or any(k < 1 or k % 2 == 0 for k in kernel):
            msg = (
                f"kernel_size must be a positive odd int or {num_spatial_dims} "
                f"of them, got {kernel_size}"
            )
            raise ValueError(msg)
        flags = (
            (periodic,) * num_spatial_dims
            if isinstance(periodic, bool)
            else tuple(periodic)
        )
        # a = 1/√(C_in · ∏k)
        limit = 1.0 / math.sqrt(in_channels * math.prod(kernel))
        weight_key, bias_key = jax.random.split(key)
        weight = jax.random.uniform(
            weight_key,
            (out_channels, in_channels, *kernel),
            minval=-limit,
            maxval=limit,
        )
        bias = None
        if use_bias:
            bias = jax.random.uniform(
                bias_key, (out_channels,), minval=-limit, maxval=limit
            )
        return cls(weight=weight, bias=bias, periodic=flags)

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *spatial"]:
        """Convolve one `(C_in, *spatial)` example; the grid keeps its shape.

        Args:
            x: The input field x.

        Returns:
            The output field y, shape `(C_out, *spatial)`.

        Raises:
            ValueError: If the rank of `x` does not match the kernel, or a
                kernel is longer than a periodic axis.
        """
        kernel = self.weight.shape[2:]
        spatial = x.shape[1:]
        rank = len(kernel)
        if len(spatial) != rank:
            msg = f"x must have {rank} spatial axes, got shape {x.shape}"
            raise ValueError(msg)
        radii = tuple(k // 2 for k in kernel)
        sizes = []
        for n, k, r, wraps in zip(spatial, kernel, radii, self.periodic, strict=True):
            if wraps and k > n:
                msg = f"a kernel of {k} is longer than a periodic axis of {n}"
                raise ValueError(msg)
            sizes.append(n if wraps else _fast_size(n + r))
        sizes = tuple(sizes)
        axes = tuple(range(1, rank + 1))
        weight = self.weight.astype(x.dtype)

        # --- the kernel spectrum, centre tap at index 0 ---
        widths = [(0, 0), (0, 0)] + [
            (0, m - k) for m, k in zip(sizes, kernel, strict=True)
        ]
        placed = jnp.pad(weight, widths)
        kernel_axes = tuple(range(2, rank + 2))
        shifts = tuple(-r for r in radii)
        # not einx: a cyclic shift of the kernel has no einx form
        placed = jnp.roll(placed, shifts, axis=kernel_axes)
        # conj 𝓕[W]
        kernel_spectrum = jnp.conj(jnp.fft.rfftn(placed, axes=kernel_axes))

        # --- the product of spectra, summed over input channels ---
        # 𝓕[x], zero-filled to M on each non-periodic axis
        field_spectrum = jnp.fft.rfftn(x, s=sizes, axes=axes)
        # ∑_c 𝓕[x_c] · conj 𝓕[W_{o,c}]
        product = einx.dot("i ..., o i ... -> o ...", field_spectrum, kernel_spectrum)
        out = jnp.fft.irfftn(product, s=sizes, axes=axes)
        crop = (slice(None), *(slice(0, n) for n in spatial))
        y = out[crop].astype(x.dtype)
        if self.bias is None:
            return y
        # y ← y + b
        return einx.add("o ..., o -> o ...", y, self.bias.astype(x.dtype))
