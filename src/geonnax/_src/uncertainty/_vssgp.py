"""Deterministic core of the deep variational sparse spectrum GP (Cutajar et al., 2017).

A stack of random Fourier feature (RFF) maps composed with linear projections.
The Bayesian wrapper in the consuming library swaps the stored `W_freqs`,
`W_projs` and `lengthscales` arrays for sample sites with priors.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from functax.basis.features import rff_forward
from jaxtyping import Array, Float


class DeepVSSGPCore(eqx.Module):
    """Deterministic deep RFF spectral core.

    Stacks `L` random Fourier feature layers, each an RFF map followed by a
    linear projection:

        φₗ(z) = √(1/M) [cos(z Ωₗ / ℓₗ), sin(z Ωₗ / ℓₗ)],    zₗ₊₁ = φₗ(zₗ) Wₗ,

    with `Wₗ ∈ ℝ^(2M×dₒᵤₜ,ₗ)`. The forward pass composes these layers without
    sampling.

    Args:
        W_freqs: Per-layer RFF frequency matrices `Ωₗ`. Layer `l` has shape
            `(d_in_l, n_features)`, where `d_in_0 = in_features` and
            `d_in_l = hidden_features` for `l ≥ 1`.
        W_projs: Per-layer projection matrices `Wₗ`. Layer `l` has shape
            `(2 * n_features, d_out_l)`, where `d_out_l = hidden_features` for
            `l < depth - 1` and `out_features` for the readout.
        lengthscales: Per-layer kernel lengthscale `ℓₗ`, shape `(depth,)`.
        in_features: Input dimension `D_in`.
        hidden_features: Inter-layer dimension.
        out_features: Output dimension `D_out`.
        n_features: Per-layer Fourier-feature pair count `M`.
        depth: Total number of stacked RFF layers `L`, at least 1.

    Examples:
        A two-dimensional input mapped to one output:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.uncertainty import DeepVSSGPCore
        >>> core = DeepVSSGPCore.init(
        ...     in_features=2,
        ...     hidden_features=4,
        ...     out_features=1,
        ...     depth=3,
        ...     key=jr.PRNGKey(0),
        ...     n_features=8,
        ... )
        >>> core(jnp.zeros(2)).shape
        (1,)

        The edge case `depth=1` is a single readout layer:

        >>> single = DeepVSSGPCore.init(
        ...     in_features=2,
        ...     hidden_features=4,
        ...     out_features=1,
        ...     depth=1,
        ...     key=jr.PRNGKey(0),
        ...     n_features=8,
        ... )
        >>> single(jnp.zeros(2)).shape
        (1,)

        Composition with `vmap` over a batch of inputs:

        >>> import jax
        >>> jax.vmap(core)(jnp.zeros((5, 2))).shape
        (5, 1)
    """

    W_freqs: list[Float[Array, "d_in n_features"]]
    W_projs: list[Float[Array, "d_rff d_out"]]
    lengthscales: Float[Array, " depth"]
    in_features: int = eqx.field(static=True)
    hidden_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    n_features: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        depth: int,
        key: Array,
        n_features: int = 64,
        lengthscale: float = 1.0,
        prior_std: float = 1.0,
    ) -> DeepVSSGPCore:
        """Construct a `DeepVSSGPCore`.

        Frequencies are drawn from `𝒩(0, 1)`, the RBF spectral density in
        lengthscale-1 units. Projections are drawn from `𝒩(0, σ_W²)` with
        `σ_W = prior_std`, and every layer's lengthscale is set to the scalar
        `lengthscale`.

        Args:
            in_features: Input dimension `D_in`, at least 1.
            hidden_features: Hidden dimension, at least 1.
            out_features: Output dimension `D_out`, at least 1.
            depth: Total stacked RFF layers including the readout, at least 1.
            key: PRNG key.
            n_features: Per-layer Fourier-feature pair count `M`, at least 1.
            lengthscale: Initial value `ℓ` of each layer's lengthscale, `ℓ > 0`.
            prior_std: Standard deviation `σ_W` that scales the initial
                projection weights, `σ_W > 0`.

        Returns:
            The initialised `DeepVSSGPCore`.

        Raises:
            ValueError: If `depth`, any feature dimension or `n_features` is
                below 1, or if `lengthscale` or `prior_std` is not positive.

        Examples:
            Each frequency matrix and projection matrix has its own shape:

            >>> import jax.random as jr
            >>> from geonnax.uncertainty import DeepVSSGPCore
            >>> core = DeepVSSGPCore.init(
            ...     in_features=2,
            ...     hidden_features=4,
            ...     out_features=1,
            ...     depth=3,
            ...     key=jr.PRNGKey(0),
            ...     n_features=8,
            ... )
            >>> core.W_freqs[0].shape
            (2, 8)
            >>> core.W_projs[0].shape
            (16, 4)
        """
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}.")
        if n_features < 1:
            raise ValueError(f"n_features must be >= 1, got {n_features}.")
        if lengthscale <= 0:
            raise ValueError(f"lengthscale must be > 0, got {lengthscale}.")
        if prior_std <= 0:
            raise ValueError(f"prior_std must be > 0, got {prior_std}.")
        for name, dim in (
            ("in_features", in_features),
            ("hidden_features", hidden_features),
            ("out_features", out_features),
        ):
            if dim < 1:
                raise ValueError(f"{name} must be >= 1, got {dim}.")

        W_freqs: list[Float[Array, "d_in n_features"]] = []
        W_projs: list[Float[Array, "d_rff d_out"]] = []
        for layer_idx in range(depth):
            in_dim = in_features if layer_idx == 0 else hidden_features
            out_dim = out_features if layer_idx == depth - 1 else hidden_features
            key, k_freq, k_proj = jax.random.split(key, 3)
            # Ωₗ ~ 𝒩(0, 1)
            W_freqs.append(jax.random.normal(k_freq, (in_dim, n_features)))
            # Wₗ ~ 𝒩(0, σ_W²)
            W_projs.append(
                prior_std * jax.random.normal(k_proj, (2 * n_features, out_dim))
            )
        lengthscales = jnp.full((depth,), lengthscale)
        return cls(
            W_freqs=W_freqs,
            W_projs=W_projs,
            lengthscales=lengthscales,
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            n_features=n_features,
            depth=depth,
        )

    def __call__(self, x: Float[Array, " D_in"]) -> Float[Array, " D_out"]:
        """Compose the `depth` RFF-then-project layers on a single input.

        Each layer maps `z ↦ φₗ(z) ↦ φₗ(z) Wₗ`, so the running activation
        flows from `D_in` through `hidden_features` to `D_out`.

        Args:
            x: Input vector `x ∈ ℝ^(D_in)`.

        Returns:
            The readout `y ∈ ℝ^(D_out)`.

        Examples:
            A single input through a one-layer core:

            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import DeepVSSGPCore
            >>> core = DeepVSSGPCore.init(
            ...     in_features=3,
            ...     hidden_features=5,
            ...     out_features=2,
            ...     depth=1,
            ...     key=jr.PRNGKey(1),
            ...     n_features=4,
            ... )
            >>> core(jnp.ones(3)).shape
            (2,)
        """
        z = x
        for layer_idx in range(self.depth):
            W_freq = self.W_freqs[layer_idx]
            W_proj = self.W_projs[layer_idx]
            ls = self.lengthscales[layer_idx]
            # φₗ = Φₗ(z)
            phi = rff_forward(W_freq, ls, self.n_features, z)
            # z ← φₗ Wₗ
            z = einx.dot("f, f o -> o", phi, W_proj)
        return z
