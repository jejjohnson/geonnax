"""Shared helpers for the `geonnax.layers` building blocks."""

from __future__ import annotations

import itertools
import math

import equinox as eqx
import jax
import numpy as np
from jaxtyping import Array


def act(x: Array) -> Array:
    """SiLU (swish) activation, the default nonlinearity across the layers.

    Args:
        x: Pre-activation array of any shape.

    Returns:
        The elementwise activation, of the same shape as `x`.

    Examples:
        Elementwise on a vector, which is zero at the origin:

        >>> import jax.numpy as jnp
        >>> from geonnax._src.layers._primitives import act
        >>> bool(act(jnp.zeros(3))[0] == 0.0)
        True

        Shape is preserved on a channel-first field:

        >>> act(jnp.ones((2, 4, 4))).shape
        (2, 4, 4)

        Composition with `grad`, which is finite at zero:

        >>> import jax
        >>> bool(jnp.isfinite(jax.grad(lambda t: act(t).sum())(jnp.zeros(3))).all())
        True
    """
    # y = x σ(x)
    return jax.nn.silu(x)


def group_count(channels: int, groups: int = 8) -> int:
    """Largest divisor of `channels` that does not exceed `groups`.

    `equinox.nn.GroupNorm` requires `channels % groups == 0`. Clamping with
    `gcd` yields a valid group count for any channel width without raising.

    Args:
        channels: Number of channels `C`.
        groups: Requested maximum group count `G`.

    Returns:
        The group count `gcd(C, G)`.

    Examples:
        A width divisible by the default eight gives eight groups:

        >>> from geonnax._src.layers._primitives import group_count
        >>> group_count(16)
        8

        A width of twelve only admits four groups:

        >>> group_count(12)
        4

        A prime width falls back to one group, which is layer norm:

        >>> group_count(7)
        1
    """
    # G' = gcd(C, G)
    return math.gcd(channels, groups)


def shuffle_patterns(num_spatial_dims: int) -> tuple[str, str]:
    """Return the einx patterns that fold a factor-2 patch into the channels.

    The space-to-depth pattern folds a size-2 patch from each spatial axis into
    the channel axis, so channels grow by `2**d` and each spatial extent halves.
    The depth-to-space pattern is its exact inverse.

    Args:
        num_spatial_dims: Number of spatial axes `d`.

    Returns:
        A pair `(down, up)` of einx expression strings.

    Examples:
        The two-dimensional patterns:

        >>> from geonnax._src.layers._primitives import shuffle_patterns
        >>> down, up = shuffle_patterns(2)
        >>> down
        'c (a0 p0) (a1 p1) -> (c p0 p1) a0 a1'
        >>> up
        '(c p0 p1) a0 a1 -> c (a0 p0) (a1 p1)'

        The one-dimensional pattern has a single patch axis:

        >>> shuffle_patterns(1)[0]
        'c (a0 p0) -> (c p0) a0'

        Composition: the round trip through einx restores the field:

        >>> import einx, jax.numpy as jnp
        >>> from geonnax._src.layers._primitives import shuffle_kwargs
        >>> x = jnp.arange(16.0).reshape(1, 4, 4)
        >>> folded = einx.id(down, x, **shuffle_kwargs(2))
        >>> folded.shape
        (4, 2, 2)
        >>> bool(jnp.all(einx.id(up, folded, **shuffle_kwargs(2)) == x))
        True
    """
    # the patch axes p_i and spatial axes a_i are named per dimension
    axes = " ".join(f"a{i}" for i in range(num_spatial_dims))
    grouped = " ".join(f"(a{i} p{i})" for i in range(num_spatial_dims))
    patches = " ".join(f"p{i}" for i in range(num_spatial_dims))
    down = f"c {grouped} -> (c {patches}) {axes}"
    up = f"(c {patches}) {axes} -> c {grouped}"
    return down, up


def shuffle_kwargs(num_spatial_dims: int) -> dict[str, int]:
    """Patch-size keyword arguments, all equal to two, for the shuffle patterns.

    Args:
        num_spatial_dims: Number of spatial axes `d`.

    Returns:
        A dict mapping each patch name `p_i` to the patch size `2`.

    Examples:
        Two spatial axes need two patch sizes:

        >>> from geonnax._src.layers._primitives import shuffle_kwargs
        >>> shuffle_kwargs(2)
        {'p0': 2, 'p1': 2}

        One spatial axis needs only one:

        >>> shuffle_kwargs(1)
        {'p0': 2}

        Three axes give three entries, one per patch:

        >>> len(shuffle_kwargs(3))
        3
    """
    return {f"p{i}": 2 for i in range(num_spatial_dims)}


def pointwise(
    num_spatial_dims: int, in_channels: int, out_channels: int, *, key: Array
) -> eqx.nn.Conv:
    """A `1x1` (pointwise) convolution, a per-position channel-wise linear map.

    Args:
        num_spatial_dims: Number of spatial axes `d`.
        in_channels: Input channels `C_in`.
        out_channels: Output channels `C_out`.
        key: PRNG key for the weight initialisation.

    Returns:
        An `eqx.nn.Conv` with kernel size one.

    Examples:
        A `(3, 8, 8)` field becomes `(5, 8, 8)`:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax._src.layers._primitives import pointwise
        >>> conv = pointwise(2, 3, 5, key=jr.key(0))
        >>> conv(jnp.ones((3, 8, 8))).shape
        (5, 8, 8)

        In one dimension the spatial extent is untouched:

        >>> pointwise(1, 3, 5, key=jr.key(0))(jnp.ones((3, 8))).shape
        (5, 8)

        Composition with `vmap` over a batch of fields:

        >>> import jax
        >>> jax.vmap(conv)(jnp.ones((2, 3, 8, 8))).shape
        (2, 5, 8, 8)
    """
    return eqx.nn.Conv(
        num_spatial_dims=num_spatial_dims,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=1,
        key=key,
    )


# --- rfft corner layout (shared by SpectralConv and the non-uniform transforms) ---


def _corner_slices(n_modes: tuple[int, ...]) -> list[tuple[slice, ...]]:
    """Slices selecting the `2**(d-1)` low-frequency corners of an rfft spectrum."""
    # the final axis is rfft-halved, so it keeps only the non-negative [0:m]
    d = len(n_modes)
    per_axis = [[slice(0, m), slice(-m, None)] for m in n_modes[:-1]]
    combos = itertools.product(*per_axis) if d > 1 else [()]
    last = slice(0, n_modes[-1])
    return [(*combo, last) for combo in combos]


def _corner_freqs(n_modes: tuple[int, ...]) -> list[tuple[np.ndarray, ...]]:
    """Integer wavenumbers of each corner block, in `_corner_slices` order."""
    # the wavenumbers 0..m-1 and -m..-1 match the slices selected by _corner_slices
    d = len(n_modes)
    per_axis = [[np.arange(m), np.arange(-m, 0)] for m in n_modes[:-1]]
    combos = itertools.product(*per_axis) if d > 1 else [()]
    last = np.arange(n_modes[-1])
    return [(*combo, last) for combo in combos]
