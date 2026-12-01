"""Mixture-density-network output head (Bishop, 1994).

`MixtureOfGaussiansDenseHead` maps a feature vector to the gate weights, means
and log standard deviations of a diagonal Gaussian mixture. It returns
parameters rather than a distribution object, so the head has no
probabilistic dependency; the mixture is built downstream, for example with
`numpyro.distributions.MixtureSameFamily`.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class MixtureOfGaussiansDenseHead(eqx.Module):
    """Deterministic mixture-density-network output head.

    For a feature vector `x ∈ ℝ^d` and `K` components the head parameterises

        p(y | x) = ∑ₖ₌₁ᴷ πₖ(x) 𝒩(y | μₖ(x), Σₖ(x)),

    with `π(x) = softmax(W_π x + b_π)`, `μₖ(x) = W_{μ,k} x + b_{μ,k}` and
    `log σₖ(x) = W_{σ,k} x + b_{σ,k}`. The covariances are diagonal,
    `Σₖ = diag(σₖ²)`; full covariance is out of scope for now.

    Each component owns independent mean and log-scale projections, matching
    the Edward2 `MixtureOfGaussiansDense` layout.

    Args:
        pi_proj: Gate projection, `in_features → num_components`.
        mu_projs: Per-component mean projections, `in_features → num_outputs`.
        log_sigma_projs: Per-component log-scale projections, with the same
            shapes as `mu_projs`.
        in_features: Input feature dimension `d`.
        num_components: Number of mixture components `K`.
        num_outputs: Output dimension `D`.

    Examples:
        Gates, means and log scales for a 64-feature input and 5 components:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.uncertainty import MixtureOfGaussiansDenseHead
        >>> head = MixtureOfGaussiansDenseHead.init(64, 5, 1, key=jr.PRNGKey(0))
        >>> pi, mu, log_sigma = head(jnp.ones(64))
        >>> pi.shape, mu.shape, log_sigma.shape
        ((5,), (5, 1), (5, 1))

        The gates are softmax-normalised, so they sum to one:

        >>> bool(jnp.abs(pi.sum() - 1.0) < 1e-6)
        True

        The edge case of one component gives a single gate equal to one:

        >>> single = MixtureOfGaussiansDenseHead.init(4, 1, 2, key=jr.PRNGKey(0))
        >>> pi_single, _, _ = single(jnp.ones(4))
        >>> pi_single.shape, bool(jnp.allclose(pi_single, 1.0))
        ((1,), True)

        Composition with `vmap` over a batch of features:

        >>> batch = jax.vmap(head)(jnp.ones((7, 64)))
        >>> [a.shape for a in batch]
        [(7, 5), (7, 5, 1), (7, 5, 1)]
    """

    pi_proj: eqx.nn.Linear
    mu_projs: tuple[eqx.nn.Linear, ...]
    log_sigma_projs: tuple[eqx.nn.Linear, ...]
    in_features: int = eqx.field(static=True)
    num_components: int = eqx.field(static=True)
    num_outputs: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        num_components: int,
        num_outputs: int,
        *,
        key: PRNGKeyArray,
    ) -> MixtureOfGaussiansDenseHead:
        """Build the gate projection plus per-component mean and log-scale heads.

        Args:
            in_features: Input feature dimension `d`, which must be positive.
            num_components: Number of components `K`, which must be positive.
            num_outputs: Output dimension `D`, which must be positive.
            key: PRNG key, split across the `2K + 1` projections.

        Returns:
            The initialised head.

        Raises:
            ValueError: If any of the three dimensions is not positive.

        Examples:
            One mean and one log-scale projection per component:

            >>> import jax.random as jr
            >>> from geonnax.uncertainty import MixtureOfGaussiansDenseHead
            >>> head = MixtureOfGaussiansDenseHead.init(8, 3, 2, key=jr.PRNGKey(0))
            >>> len(head.mu_projs), len(head.log_sigma_projs)
            (3, 3)
        """
        for name, value in (
            ("in_features", in_features),
            ("num_components", num_components),
            ("num_outputs", num_outputs),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}.")
        k_pi, k_mu, k_sigma = jax.random.split(key, 3)
        mu_keys = jax.random.split(k_mu, num_components)
        sigma_keys = jax.random.split(k_sigma, num_components)
        return cls(
            pi_proj=eqx.nn.Linear(in_features, num_components, key=k_pi),
            mu_projs=tuple(
                eqx.nn.Linear(in_features, num_outputs, key=k) for k in mu_keys
            ),
            log_sigma_projs=tuple(
                eqx.nn.Linear(in_features, num_outputs, key=k) for k in sigma_keys
            ),
            in_features=in_features,
            num_components=num_components,
            num_outputs=num_outputs,
        )

    def __call__(
        self,
        x: Float[Array, " in_features"],
    ) -> tuple[
        Float[Array, " K"],
        Float[Array, "K D"],
        Float[Array, "K D"],
    ]:
        """Map a feature vector to the mixture parameters `(π, μ, log σ)`.

        Args:
            x: Feature vector `x ∈ ℝ^d`.

        Returns:
            The tuple `(π, μ, log σ)`, with `π` of length `K`, and `μ` and
            `log σ` of shape `K × D`. `π` is softmax-normalised; `log σ` is
            unconstrained, so exponentiate it to get the standard deviations.

        Examples:
            A batch of features with `vmap`, one head call per row:

            >>> import jax, jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import MixtureOfGaussiansDenseHead
            >>> head = MixtureOfGaussiansDenseHead.init(4, 3, 2, key=jr.PRNGKey(0))
            >>> pi, mu, log_sigma = head(jnp.ones(4))
            >>> pi.shape, mu.shape, log_sigma.shape
            ((3,), (3, 2), (3, 2))
            >>> batched = jax.vmap(head)(jnp.ones((7, 4)))
            >>> [a.shape for a in batched]
            [(7, 3), (7, 3, 2), (7, 3, 2)]
        """
        # π = softmax(W_π x + b_π)
        pi = jax.nn.softmax(self.pi_proj(x))
        # μₖ = W_{μ,k} x + b_{μ,k}
        mu = jnp.stack([proj(x) for proj in self.mu_projs])
        # log σₖ = W_{σ,k} x + b_{σ,k}
        log_sigma = jnp.stack([proj(x) for proj in self.log_sigma_projs])
        return pi, mu, log_sigma
