"""Deterministic building blocks of the Noise Contrastive Prior.

Only the input-side stochastic perturbation lives here. The `DenseNCP` and
`NCPNormalOutput` layers register NumPyro sample sites, so they stay in the
consuming library as Bayesian wrappers.
"""

from __future__ import annotations

import equinox as eqx
import jax
from jaxtyping import Array, Float


class NCPContinuousPerturb(eqx.Module):
    """Input perturbation for the Noise Contrastive Prior pattern.

    Adds Gaussian noise of fixed positive scale to the input:

        x̃ = x + σ ε,    ε ~ 𝒩(0, I).

    Place it before a deterministic network to inject input uncertainty, and
    pair it with a Bayesian `DenseNCP` head for the full NCP architecture
    (Hafner et al., 2019). The randomness comes from the explicit `key`
    argument.

    Args:
        scale: Perturbation scale `σ`.

    Examples:
        A perturbed copy of a zero vector keeps its shape:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> perturb = NCPContinuousPerturb(scale=0.5)
        >>> x = jnp.zeros(3)
        >>> out = perturb(x, key=jr.PRNGKey(0))
        >>> out.shape
        (3,)

        The edge case `scale=0` returns the input unchanged:

        >>> still = NCPContinuousPerturb(scale=0.0)
        >>> bool(jnp.allclose(still(x, key=jr.PRNGKey(0)), x))
        True

        Composition with `vmap` over a batch of independent keys:

        >>> import jax
        >>> keys = jr.split(jr.PRNGKey(1), 4)
        >>> jax.vmap(lambda k: perturb(x, key=k))(keys).shape
        (4, 3)
    """

    scale: float | Float[Array, ""] = 1.0

    def __call__(
        self,
        x: Float[Array, " D"],
        *,
        key: Array,
    ) -> Float[Array, " D"]:
        """Perturb the input with Gaussian noise drawn from `key`.

        Args:
            x: Input vector `x ∈ ℝ^D`.
            key: PRNG key for the noise `ε`.

        Returns:
            The perturbed vector `x̃ ∈ ℝ^D`, with the dtype of `x`.
        """
        # ε ~ 𝒩(0, I), with the shape and dtype of x
        eps = jax.random.normal(key, x.shape, dtype=x.dtype)
        # x̃ = x + σ ε
        return x + self.scale * eps
