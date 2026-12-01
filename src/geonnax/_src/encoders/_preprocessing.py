"""Feature preprocessing: pairwise interactions and affine standardisation."""

from __future__ import annotations

import einx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


def interaction_features(
    x: Float[Array, "N D"],
    pairs: Int[Array, "K 2"],
) -> Float[Array, "N K"]:
    """Element-wise products on selected pairs of input columns.

    For each pair (i, j) and each row n, computes the product of the two
    columns, yₙₖ = xₙ,ᵢₖ · xₙ,ⱼₖ, where (iₖ, jₖ) is the k-th pair.

    Args:
        x: Input matrix `X`, shape `(N, D)`.
        pairs: Index pairs `P`, shape `(K, 2)`. Empty pairs yield an
            `(N, 0)` output.

    Returns:
        Array `Y` of shape `(N, K)` of pairwise products.

    Examples:
        Two pairs over three columns:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import interaction_features
        >>> x = jnp.arange(6.0).reshape(2, 3)
        >>> pairs = jnp.array([[0, 1], [0, 2]])
        >>> interaction_features(x, pairs).shape
        (2, 2)

        No pairs give an empty feature axis:

        >>> interaction_features(x, jnp.zeros((0, 2), dtype=jnp.int32)).shape
        (2, 0)

        Composition with `vmap` over a batch of matrices:

        >>> import jax
        >>> batch = jnp.ones((4, 2, 3))
        >>> jax.vmap(interaction_features, in_axes=(0, None))(batch, pairs).shape
        (4, 2, 2)
    """
    if pairs.shape[0] == 0:
        return jnp.zeros((x.shape[0], 0), dtype=x.dtype)
    # gather the paired columns, then reduce each pair with a product
    # Sₙₖₚ = xₙ,Pₖₚ
    selected = x[:, pairs]
    # yₙₖ = ∏ₚ Sₙₖₚ
    return einx.prod("n k [two]", selected)


def standardize(
    x: Float[Array, "*shape"],
    mu: Float[Array, "*shape"],
    std: Float[Array, "*shape"],
) -> Float[Array, "*shape"]:
    """Affine standardisation `z = (x − μ) / σ`.

    Broadcasts `μ` and `σ` against `x` per the JAX broadcasting rules. `σ` is
    not clamped; pass a positive value or guard upstream.

    Args:
        x: Input array `x`.
        mu: Mean `μ`, broadcastable against `x`.
        std: Scale `σ`, broadcastable against `x`; not clamped.

    Returns:
        The standardised array `z`, with the broadcast shape of the inputs.

    Examples:
        Scalar mean and scale:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import standardize
        >>> x = jnp.array([1.0, 3.0, 5.0])
        >>> bool(jnp.allclose(standardize(x, 3.0, 2.0), jnp.array([-1, 0, 1])))
        True

        Per-column statistics broadcast over the rows:

        >>> standardize(jnp.ones((2, 3)), jnp.zeros(3), jnp.ones(3)).shape
        (2, 3)

        Composition with `jit`:

        >>> import jax
        >>> f = jax.jit(standardize)
        >>> bool(jnp.allclose(f(x, 3.0, 2.0), jnp.array([-1, 0, 1])))
        True
    """
    # z = (x − μ) / σ
    return (x - mu) / std


def unstandardize(
    z: Float[Array, "*shape"],
    mu: Float[Array, "*shape"],
    std: Float[Array, "*shape"],
) -> Float[Array, "*shape"]:
    """Inverse of `standardize`: `x = z σ + μ`.

    Args:
        z: Standardised array `z`.
        mu: Mean `μ`, broadcastable against `z`.
        std: Scale `σ`, broadcastable against `z`.

    Returns:
        The array `x` on the original scale.

    Examples:
        `unstandardize` undoes `standardize` for the same `μ` and `σ`:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import standardize, unstandardize
        >>> x = jnp.array([1.0, 3.0, 5.0])
        >>> z = standardize(x, 3.0, 2.0)
        >>> bool(jnp.allclose(unstandardize(z, 3.0, 2.0), x))
        True

        A zero standardised value maps to the mean:

        >>> bool(jnp.allclose(unstandardize(jnp.zeros(3), 3.0, 2.0), 3.0))
        True

        Composition with `vmap` over a batch of rows:

        >>> import jax
        >>> batch = jnp.ones((4, 3))
        >>> jax.vmap(unstandardize, in_axes=(0, None, None))(batch, 0.0, 1.0).shape
        (4, 3)
    """
    # x = z σ + μ
    return z * std + mu
