"""Weight initialisers and key splitting shared by the geonnax modules."""

from __future__ import annotations

import math

import jax
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray


def glorot_uniform(
    key: PRNGKeyArray, in_features: int, out_features: int
) -> Float[Array, "D_in D_out"]:
    """Glorot-uniform init for a dense kernel.

    Draws `W` from the uniform law on `[-a, a]`, with the Glorot bound
    `a = √(6 / (D_in + D_out))`, which keeps the variance of activations
    roughly constant from layer to layer (Glorot and Bengio, 2010).

    Args:
        key: PRNG key for the draw.
        in_features: Input width `D_in`.
        out_features: Output width `D_out`.

    Returns:
        The kernel `W ∈ ℝ^(D_in×D_out)`.

    Examples:
        A dense kernel of shape `(3, 4)`:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax._src._init import glorot_uniform
        >>> glorot_uniform(jr.key(0), 3, 4).shape
        (3, 4)

        Every entry lies inside the Glorot bound:

        >>> w = glorot_uniform(jr.key(0), 3, 4)
        >>> bool(jnp.max(jnp.abs(w)) <= (6.0 / 7.0) ** 0.5)
        True

        Composition with `vmap` over a stack of independent keys:

        >>> keys = jr.split(jr.key(1), 2)
        >>> jax.vmap(lambda k: glorot_uniform(k, 3, 4))(keys).shape
        (2, 3, 4)
    """
    # a = √(6 / (D_in + D_out))
    lim = math.sqrt(6.0 / (in_features + out_features))
    # W ~ U(-a, a)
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
    """Glorot-normal init for a dense kernel.

    Draws `W` from a centred normal law with standard deviation
    `s = scale · √(2 / (F_in + F_out))`, the Glorot variance scaled by `scale`.

    Args:
        key: PRNG key for the draw.
        fan_in: Input width `F_in`.
        fan_out: Output width `F_out`.
        scale: Multiplier `scale` on the Glorot standard deviation.

    Returns:
        The kernel `W ∈ ℝ^(F_in×F_out)`.

    Examples:
        A kernel of shape `(3, 4)`:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax._src._init import glorot_normal
        >>> glorot_normal(jr.key(0), 3, 4).shape
        (3, 4)

        A smaller `scale` shrinks the same draw by the factor `scale`:

        >>> full = glorot_normal(jr.key(0), 3, 4)
        >>> small = glorot_normal(jr.key(0), 3, 4, scale=0.1)
        >>> bool(jnp.allclose(small, 0.1 * full))
        True

        A zero-scale draw is identically zero:

        >>> bool(jnp.all(glorot_normal(jr.key(0), 3, 4, scale=0.0) == 0.0))
        True
    """
    # s = scale · √(2 / (F_in + F_out))
    std = scale * math.sqrt(2.0 / (fan_in + fan_out))
    # W = s · ε,  ε ~ 𝒩(0, I)
    return std * jr.normal(key, (fan_in, fan_out))


def rs_init(
    key: PRNGKeyArray,
    ensemble_size: int,
    feature_dim: int,
    init_scale: float,
) -> Float[Array, "M D"]:
    """Per-member rank-1 vector init, centred on the identity.

    Each member's vector is `1 + σ ε` with `ε ~ 𝒩(0, I)`, so the rank-1
    perturbation is the identity in expectation. `init_scale` sets how far the
    members differ from each other.

    Args:
        key: PRNG key for the draw.
        ensemble_size: Number of members `M`.
        feature_dim: Width of each member's vector `D`.
        init_scale: Standard deviation `σ` of the perturbation.

    Returns:
        The member vectors `r ∈ ℝ^(M×D)`.

    Examples:
        Four members of width three:

        >>> import jax.random as jr
        >>> from geonnax._src._init import rs_init
        >>> rs_init(jr.key(0), 4, 3, 0.1).shape
        (4, 3)

        With `init_scale=0` every member is exactly one:

        >>> import jax.numpy as jnp
        >>> bool(jnp.all(rs_init(jr.key(0), 4, 3, 0.0) == 1.0))
        True

        The members average to about one over many draws:

        >>> import jax
        >>> mean = jnp.mean(rs_init(jr.key(1), 4096, 8, 0.1))
        >>> bool(jnp.abs(mean - 1.0) < 0.01)
        True
    """
    # r = 1 + σ ε,  ε ~ 𝒩(0, I)
    return 1.0 + init_scale * jr.normal(key, (ensemble_size, feature_dim))


def split_keys(key: Array | None, n: int) -> list[Array | None]:
    """Split `key` into `n` subkeys, or return `n` `None`s if there is no key.

    Lets a network thread per-block keys for dropout while staying callable
    without a key when dropout is disabled.

    Args:
        key: A PRNG key, or `None` when no randomness is wanted.
        n: Number of subkeys to return.

    Returns:
        A list of `n` subkeys, or `n` `None` entries when `key` is `None`.

    Examples:
        Without a key every block receives `None`:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax._src._init import split_keys
        >>> split_keys(None, 2)
        [None, None]

        With a key each block gets its own subkey:

        >>> keys = split_keys(jr.key(0), 3)
        >>> len(keys)
        3

        The subkeys are distinct, so the blocks draw different masks:

        >>> bool(jnp.all(jr.key_data(keys[0]) != jr.key_data(keys[1])))
        True
    """
    if key is None:
        return [None] * n
    return list(jax.random.split(key, n))
