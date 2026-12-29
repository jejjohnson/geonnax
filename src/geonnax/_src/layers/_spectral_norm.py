"""Spectral normalisation of a linear layer by power iteration."""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray


# The σ̂ divisor is floored at this value: an all-zero weight has σ̂ = 0, and
# flooring keeps c / σ̂ finite, so that 0 · (c / ε) = 0 rather than NaN.
_SIGMA_FLOOR = 1e-12


def _l2_normalize(x: Float[Array, " n"], eps: float = 1e-12) -> Float[Array, " n"]:
    """Return the unit vector along `x`, with the norm floored at `eps`."""
    # x̂ = x / max(‖x‖₂, ε)
    return x / jnp.maximum(jnp.linalg.norm(x), eps)


class SpectralNormalization(eqx.Module):
    """Wrap a linear layer so that it is approximately `c`-Lipschitz.

    For a weight `W ∈ ℝ^(m×n)` and a bound `c > 0`, the layer is evaluated with

        Ŵ = c W / σ(W),    σ(W) = sup_{‖x‖₂ = 1} ‖W x‖₂,

    so if `σ(W)` were exact, `‖Ŵ x‖₂ ≤ c ‖x‖₂`, and a stack of `L` such layers
    would be `c^L`-Lipschitz. Miyato et al. (2018) and the SNGP / DUE line of
    work use `c ≈ 0.95`. What is computed is an estimate `σ̂(W)` of `σ(W)`, as
    the note below explains.

    The estimate comes from power iteration on persistent state
    `u ∈ ℝ^m`, `v ∈ ℝ^n`, which the forward pass advances.

    Algorithm:
        1. Repeat `n_power_iterations` times: `v ← Wᵀ u / ‖Wᵀ u‖₂`, then
           `u ← W v / ‖W v‖₂`.
        2. Return `σ̂(W) = |uᵀ W v|`.

    Note: the bound is approximate, not enforced. Power iteration approaches
    `σ(W)` from below: for any unit `u`, `v`, `|uᵀ W v| ≤ σ(W)`. The realised
    spectral norm of `Ŵ` is therefore `σ(Ŵ) = c σ(W) / σ̂(W) ≥ c`, with
    equality only once the iterates converge. With the default
    `n_power_iterations = 1` and a weight that keeps moving under the
    optimiser, the layer is approximately, not provably, `c`-Lipschitz. This
    is the same contract as `torch.nn.utils.spectral_norm` and the reference
    SNGP / DUE implementations, and it is what keeps the recipe cheap enough to
    run every step. The gap closes at rate `(σ₂/σ₁)^(2k)` after `k`
    iterations, so it depends on the spectral gap of `W`. Raise
    `n_power_iterations` for a tighter estimate per step. For a hard guarantee,
    rescale by `jnp.linalg.svd(W, compute_uv=False)[0]` yourself, at a cost of
    `O(mn·min(m, n))` per forward pass.

    Note: rescaling is unconditional. `W` is multiplied by `c / σ̂(W)` whether
    or not `σ̂(W)` exceeds `c`, so the normalisation drives the norm to `c`
    rather than clipping it at `c`. A bias, if the wrapped layer has one, is
    left untouched: it shifts the output but does not change the Lipschitz
    constant. An all-zero weight is the one exception: it stays zero instead of
    producing `NaN`, since a zero map already satisfies every Lipschitz bound.

    The iterates are constants for autodiff, so gradients flow through `W`
    only, as in the reference implementation.

    Args:
        layer: The wrapped layer, which must expose `.weight` of shape `(m, n)`.
        u: Left singular-vector estimate `u ∈ ℝ^m`.
        v: Right singular-vector estimate `v ∈ ℝ^n`.
        coeff: Lipschitz bound `c`.
        n_power_iterations: Power iterations performed per forward call.

    Examples:
        A `Linear(8, 4)` layer, normalised and applied once. The forward pass
        returns the advanced module with new `(u, v)`, and the original module
        is unchanged:

        >>> import equinox as eqx, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import SpectralNormalization
        >>> k1, k2 = jr.split(jr.PRNGKey(0))
        >>> layer = eqx.nn.Linear(8, 4, use_bias=False, key=k1)
        >>> sn = SpectralNormalization.init(layer, coeff=0.95, key=k2)
        >>> new_sn, y = sn(jnp.ones(8))
        >>> y.shape
        (4,)
        >>> bool(jnp.any(new_sn.u != sn.u))
        True

        An all-zero weight stays zero, with no `NaN`:

        >>> zero_layer = eqx.nn.Linear(3, 2, use_bias=False, key=k1)
        >>> zero_layer = eqx.tree_at(
        ...     lambda m: m.weight, zero_layer, jnp.zeros((2, 3))
        ... )
        >>> sn0 = SpectralNormalization.init(zero_layer, key=k2)
        >>> _, y0 = sn0(jnp.ones(3))
        >>> bool(jnp.all(y0 == 0.0))
        True

        Composition with `jax.jit`, with the module passed as an argument:

        >>> import jax
        >>> step = jax.jit(lambda m, z: m(z)[1])
        >>> step(sn, jnp.ones(8)).shape
        (4,)
    """

    layer: eqx.Module
    u: Float[Array, " m"] = eqx.field(metadata={"trainable": False})
    v: Float[Array, " n"] = eqx.field(metadata={"trainable": False})
    coeff: float = eqx.field(static=True)
    n_power_iterations: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        layer: eqx.Module,
        *,
        coeff: float = 0.95,
        n_power_iterations: int = 1,
        key: PRNGKeyArray,
    ) -> SpectralNormalization:
        """Wrap `layer` and seed the power-iteration state from `key`.

        Args:
            layer: The layer to wrap. It must expose a 2-D `.weight` of shape
                `(m, n)`, the `equinox.nn.Linear` convention with
                `out_features` first.
            coeff: Lipschitz bound `c`, which must be positive.
            n_power_iterations: Iterations per forward call, which must be at
                least 1.
            key: PRNG key used to draw the initial `(u, v)`.

        Returns:
            The wrapped, spectrally normalised layer, with `(u, v)` drawn from
            `𝒩(0, I)` and normalised to unit length.

        Raises:
            ValueError: If `layer` has no `.weight`, the weight is not 2-D,
                `coeff <= 0`, or `n_power_iterations < 1`.

        Examples:
            >>> import equinox as eqx, jax.random as jr
            >>> from geonnax.layers import SpectralNormalization
            >>> k1, k2 = jr.split(jr.PRNGKey(0))
            >>> sn = SpectralNormalization.init(
            ...     eqx.nn.Linear(6, 3, key=k1), coeff=0.9, key=k2
            ... )
            >>> sn.u.shape, sn.v.shape
            ((3,), (6,))
        """
        weight = getattr(layer, "weight", None)
        if weight is None:
            raise ValueError(
                f"layer must expose a `.weight` attribute, got {type(layer).__name__}."
            )
        if jnp.ndim(weight) != 2:
            raise ValueError(
                f"layer.weight must be 2D of shape (m, n), got shape "
                f"{jnp.shape(weight)}."
            )
        if coeff <= 0:
            raise ValueError(f"coeff must be > 0, got {coeff}.")
        if n_power_iterations < 1:
            raise ValueError(
                f"n_power_iterations must be >= 1, got {n_power_iterations}."
            )
        m, n = jnp.shape(weight)
        k_u, k_v = jr.split(key)
        return cls(
            layer=layer,
            # u ~ 𝒩(0, I), normalised to unit length
            u=_l2_normalize(jr.normal(k_u, (m,))),
            # v ~ 𝒩(0, I), normalised to unit length
            v=_l2_normalize(jr.normal(k_v, (n,))),
            coeff=coeff,
            n_power_iterations=n_power_iterations,
        )

    @property
    def weight(self) -> Float[Array, "m n"]:
        """The wrapped layer's raw, un-normalised weight matrix `W`."""
        # the wrapped layer's weight is untyped; ty cannot see the attribute
        return self.layer.weight  # ty: ignore[unresolved-attribute]

    def _power_iterate(
        self,
    ) -> tuple[Float[Array, " m"], Float[Array, " n"]]:
        """Advance `(u, v)` by `n_power_iterations` steps, detached from autodiff."""
        # the iterates are constants for autodiff, so gradients flow through W only
        weight = jax.lax.stop_gradient(self.weight)
        u, v = jax.lax.stop_gradient(self.u), jax.lax.stop_gradient(self.v)
        for _ in range(self.n_power_iterations):
            # v ← Wᵀ u / ‖Wᵀ u‖₂
            v = _l2_normalize(einx.id("m n -> n m", weight) @ u)
            # u ← W v / ‖W v‖₂
            u = _l2_normalize(weight @ v)
        return u, v

    def estimated_sigma(self) -> Float[Array, ""]:
        """Return the current power-iteration estimate of `σ(W)`.

        The estimate is `σ̂(W) = |uᵀ W v|` for the stored `(u, v)`, which are not
        advanced, so repeated calls on the same module agree. The absolute value
        keeps the estimate non-negative for an unconverged pair, notably the
        random pair from `init` before any forward pass has run. It changes
        nothing at convergence, where `uᵀ W v > 0` already.

        This is a lower bound on `σ(W)` for any unit `u`, `v`, tight only once
        the iterates converge. The class docstring says what that means for the
        Lipschitz contract.

        Returns:
            The scalar estimate of the top singular value, always non-negative.

        Examples:
            >>> import equinox as eqx, jax.numpy as jnp, jax.random as jr
            >>> from geonnax.layers import SpectralNormalization
            >>> k1, k2 = jr.split(jr.PRNGKey(0))
            >>> sn = SpectralNormalization.init(
            ...     eqx.nn.Linear(5, 5, key=k1), key=k2
            ... )
            >>> for _ in range(30):
            ...     sn, _ = sn(jnp.ones(5))
            >>> true = jnp.linalg.svd(sn.weight, compute_uv=False)[0]
            >>> bool(jnp.abs(sn.estimated_sigma() - true) < 1e-3)
            True
        """
        # σ̂ = |uᵀ W v|
        return jnp.abs(self.u @ self.weight @ self.v)

    def normalized_layer(self) -> eqx.Module:
        """Return the wrapped layer with `W` replaced by `c W / σ̂(W)`.

        The rescaling uses the current `(u, v)`. Call `__call__`, or rebuild
        from the module it returns, to advance them first. The realised spectral
        norm is `c σ(W) / σ̂(W) ≥ c`, which reaches `c` as the iterates converge.
        See the class docstring.

        Returns:
            A copy of the wrapped layer whose weight has spectral norm
            approximately `c`, exactly `c` at convergence, or `0` for a zero
            weight.

        Examples:
            >>> import equinox as eqx, jax.numpy as jnp, jax.random as jr
            >>> from geonnax.layers import SpectralNormalization
            >>> k1, k2 = jr.split(jr.PRNGKey(0))
            >>> sn = SpectralNormalization.init(
            ...     eqx.nn.Linear(4, 4, use_bias=False, key=k1),
            ...     coeff=0.95, key=k2,
            ... )
            >>> for _ in range(30):
            ...     sn, _ = sn(jnp.ones(4))
            >>> sigma = jnp.linalg.svd(
            ...     sn.normalized_layer().weight, compute_uv=False
            ... )[0]
            >>> bool(jnp.abs(sigma - 0.95) < 1e-3)
            True
        """
        # σ̂ floored at ε, so an all-zero weight scales to 0 rather than NaN
        sigma = jnp.maximum(self.estimated_sigma(), _SIGMA_FLOOR)
        # Ŵ = c W / σ̂
        return eqx.tree_at(
            lambda m: m.weight,
            self.layer,
            self.weight * (self.coeff / sigma),
        )

    def __call__(
        self,
        x: Float[Array, " n"],
    ) -> tuple[SpectralNormalization, Float[Array, " m"]]:
        """Advance `(u, v)`, then apply the layer with `Ŵ = c W / σ̂(W)`.

        Args:
            x: The input vector `x ∈ ℝ^n`.

        Returns:
            A tuple `(updated_module, y)`. The updated module carries the
            advanced power-iteration state, and `self` is unchanged. Thread the
            updated module forward so the estimate keeps tracking `W` during
            training.
        """
        # (u, v) ← power iteration on W
        u, v = self._power_iterate()
        advanced = eqx.tree_at(lambda m: (m.u, m.v), self, (u, v))
        # y = Ŵ x  (+ b when the wrapped layer has a bias)
        return advanced, advanced.normalized_layer()(x)


__all__ = ["SpectralNormalization"]
