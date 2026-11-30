"""Weight initialisers and key splitting shared by the geonnax modules."""

from __future__ import annotations

import math

import jax
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray


def glorot_uniform(
    key: PRNGKeyArray, in_features: int, out_features: int
) -> Float[Array, "D_in D_out"]:
    """Glorot-uniform init for a dense kernel, U(−a, a) with a = √(6 / (D_in + D_out)).

    Examples:
        >>> import jax.random as jr
        >>> from geonnax._src._init import glorot_uniform
        >>> glorot_uniform(jr.key(0), 3, 4).shape
        (3, 4)
    """
    lim = math.sqrt(6.0 / (in_features + out_features))
    return jr.uniform(
        key,
        (in_features, out_features),
        minval=-lim,
        maxval=lim,
    )


def glorot_normal(
    key: PRNGKeyArray,
    fan_in: int,
    fan_out: int,
    scale: float = 1.0,
) -> Float[Array, "F_in F_out"]:
    """Glorot-normal init, N(0, s²) with s = scale · √(2 / (F_in + F_out)).

    Examples:
        >>> import jax.random as jr
        >>> from geonnax._src._init import glorot_normal
        >>> glorot_normal(jr.key(0), 3, 4).shape
        (3, 4)
    """
    std = scale * math.sqrt(2.0 / (fan_in + fan_out))
    return std * jr.normal(key, (fan_in, fan_out))


def rs_init(
    key: PRNGKeyArray,
    ensemble_size: int,
    feature_dim: int,
    init_scale: float,
) -> Float[Array, "M D"]:
    """Per-member rank-1-vector init: ``1 + init_scale * N(0, I)``.

    Centered on 1.0 so the rank-1 perturbation is the identity in
    expectation. ``init_scale`` controls per-member diversity.

    Examples:
        >>> import jax.random as jr
        >>> from geonnax._src._init import rs_init
        >>> rs_init(jr.key(0), 4, 3, 0.1).shape
        (4, 3)
    """
    return 1.0 + init_scale * jr.normal(key, (ensemble_size, feature_dim))


def split_keys(key: Array | None, n: int) -> list[Array | None]:
    """Split ``key`` into ``n`` subkeys, or return ``n`` ``None``s if no key.

    Lets a network thread per-block keys for dropout while staying callable
    without a key when dropout is disabled.

    Examples:
        >>> from geonnax._src._init import split_keys
        >>> split_keys(None, 2)
        [None, None]
    """
    if key is None:
        return [None] * n
    return list(jax.random.split(key, n))
