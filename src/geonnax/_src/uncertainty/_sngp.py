"""SNGP output head and the Laplace covariance it carries, as deterministic cores.

The probabilistic wrapper that promotes each weight array to a sample site
lives in pyrox. Spectral normalisation of the upstream dense layers is left to
the caller.
"""

from __future__ import annotations

from typing import Self

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src._init import glorot_normal as _glorot_normal


class LaplaceRandomFeatureCovariance(eqx.Module):
    """Laplace-approximation precision for an SNGP output head.

    Stores the precision matrix Λ̂ ∈ ℝ^(D×D) over the linear weights of the
    output layer. Training updates it as an exponential moving average of
    feature outer products:

    Λ̂ₜ₊₁ ← m Λ̂ₜ + (1 − m) (1/B) ∑_b φ(x_b) φ(x_b)ᵀ.

    At test time the predictive variance of a feature vector φ(x*) is

    σ²(x*) = φ(x*)ᵀ Σ̂ φ(x*),  Σ̂ = Λ̂⁻¹,

    computed stably via a Cholesky solve. The container is pure-functional:
    `update` returns a new instance rather than mutating `self`, matching how
    Equinox composes immutable PyTrees with optimisers.

    A small ridge λ initialises the precision at λI and is also added at solve
    time inside `covariance` and `variance_at`. This keeps the Cholesky
    well-conditioned after many EMA steps with low momentum, where the ridge
    contribution would otherwise decay geometrically and the precision would
    approach singularity. Equivalently Σ̂ = (Λ̂ + λI)⁻¹, the Bayesian
    linear-regression reading of SNGP in which λI is a Gaussian prior precision
    on the head weights.

    Args:
        precision: Current precision matrix Λ̂.
        momentum: EMA momentum m ∈ [0, 1]. Higher values give slower updates;
            `0.999` works well for most settings.
        ridge: Diagonal ridge λ. Used both as the initial value of `precision`
            and as a solve-time jitter that keeps the Cholesky defined.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.uncertainty import LaplaceRandomFeatureCovariance
        >>> cov = LaplaceRandomFeatureCovariance.init(4, ridge=1.0)
        >>> cov.precision.shape
        (4, 4)
        >>> cov.variance_at(jnp.eye(4)).shape
        (4,)

        A single feature is the scalar case:

        >>> scalar = LaplaceRandomFeatureCovariance.init(1)
        >>> scalar.covariance().shape
        (1, 1)

        Composition with `equinox.filter_jit`:

        >>> import equinox as eqx
        >>> eqx.filter_jit(cov.variance_at)(jnp.ones((2, 4))).shape
        (2,)
    """

    precision: Float[Array, "D D"] = eqx.field(metadata={"trainable": False})
    momentum: float = eqx.field(static=True, default=0.999)
    ridge: float = eqx.field(static=True, default=1.0)

    @classmethod
    def init(
        cls,
        num_features: int,
        *,
        momentum: float = 0.999,
        ridge: float = 1.0,
    ) -> LaplaceRandomFeatureCovariance:
        """Construct a fresh covariance container with precision λI.

        Args:
            num_features: Feature dimension D.
            momentum: EMA momentum m ∈ [0, 1].
            ridge: Initial diagonal value λ > 0.

        Returns:
            A covariance container whose precision is `ridge · I`.

        Raises:
            ValueError: If `num_features` is not positive, `momentum` lies outside
                [0, 1], or `ridge` is not positive.

        Examples:
            >>> from geonnax.uncertainty import LaplaceRandomFeatureCovariance
            >>> cov = LaplaceRandomFeatureCovariance.init(4, momentum=0.9)
            >>> cov.precision.shape
            (4, 4)
        """
        if num_features <= 0:
            raise ValueError(f"num_features must be > 0; got {num_features}.")
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum must lie in [0, 1]; got {momentum}.")
        if ridge <= 0:
            raise ValueError(f"ridge must be > 0; got {ridge}.")
        return cls(
            precision=ridge * jnp.eye(num_features),
            momentum=momentum,
            ridge=ridge,
        )

    def update(self, features: Float[Array, "B D"]) -> LaplaceRandomFeatureCovariance:
        """Return a new container with an EMA-updated precision.

        Λ̂ ← m Λ̂ + (1 − m) ΦᵀΦ / B

        Args:
            features: Feature batch Φ ∈ ℝ^(B×D), one row per example.

        Returns:
            A new `LaplaceRandomFeatureCovariance`; `self` is unchanged.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.uncertainty import LaplaceRandomFeatureCovariance
            >>> cov = LaplaceRandomFeatureCovariance.init(4)
            >>> new = cov.update(jnp.ones((8, 4)))
            >>> new is cov
            False
        """
        batch_size = features.shape[0]
        # ΦᵀΦ / B, contracting the batch axis
        outer = einx.dot("b d, b e -> d e", features, features) / batch_size
        # Λ̂ ← m Λ̂ + (1 − m) outer
        new_precision = self.momentum * self.precision + (1.0 - self.momentum) * outer
        return eqx.tree_at(lambda c: c.precision, self, new_precision)

    def _chol(self) -> Float[Array, "D D"]:
        """Lower Cholesky factor of the symmetrised, ridge-jittered precision."""
        # Symmetrise to absorb floating-point asymmetry in the EMA, then add ridge
        # jitter so the matrix stays positive-definite however the EMA has evolved.
        # sym = ½ (Λ̂ + Λ̂ᵀ)
        sym = 0.5 * (self.precision + einx.id("i j -> j i", self.precision))
        dim = sym.shape[0]
        # L Lᵀ = sym + λI
        return jnp.linalg.cholesky(sym + self.ridge * jnp.eye(dim, dtype=sym.dtype))

    def covariance(self) -> Float[Array, "D D"]:
        """Inverse of the ridged precision, Σ̂ = (Λ̂ + λI)⁻¹, by one Cholesky inversion.

        Returns:
            The covariance matrix Σ̂ ∈ ℝ^(D×D).

        Examples:
            >>> from geonnax.uncertainty import LaplaceRandomFeatureCovariance
            >>> cov = LaplaceRandomFeatureCovariance.init(4)
            >>> cov.covariance().shape
            (4, 4)
        """
        chol = self._chol()
        dim = self.precision.shape[0]
        # Σ̂ = (L Lᵀ)⁻¹
        return jax.scipy.linalg.cho_solve((chol, True), jnp.eye(dim))

    def variance_at(self, features: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Per-row predictive variance φ(xₙ)ᵀ Σ̂ φ(xₙ).

        A triangular solve computes this without forming the D×D covariance:

        y = L⁻¹ φᵀ,  σ²(xₙ) = ‖yₙ‖₂² = φ(xₙ)ᵀ (L Lᵀ)⁻¹ φ(xₙ).

        Args:
            features: Feature rows Φ ∈ ℝ^(N×D).

        Returns:
            The predictive variances σ² ∈ ℝ^N, one per row.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.uncertainty import LaplaceRandomFeatureCovariance
            >>> cov = LaplaceRandomFeatureCovariance.init(4)
            >>> cov.variance_at(jnp.eye(4)).shape
            (4,)
        """
        chol = self._chol()
        # y = L⁻¹ Φᵀ
        y = jax.scipy.linalg.solve_triangular(
            chol, einx.id("n d -> d n", features), lower=True
        )
        # σ²(xₙ) = ∑_d yₙ_d²
        return einx.sum("[d] n", y * y)


class RandomFeatureGaussianProcess(eqx.Module):
    """SNGP output layer (Liu et al., 2020), deterministic core.

    A random Fourier feature map followed by a learnable linear head, plus a
    Laplace covariance over the linear weights. The forward pass returns the
    mean prediction and, optionally, a per-input predictive variance that
    summarises distance from the training distribution.

    Forward (mean):

    φ(x) = √(2/D) cos(xᵀW / ℓ + b),  μ(x) = φ(x) H + b_H.

    The frequencies W and biases b of the RFF map are frozen, since they define the
    kernel approximation. They are stored as array fields and guarded with
    `jax.lax.stop_gradient` inside `feature_map`, so their gradient is zero. With
    weight decay, also leave them out of the optimiser with
    `geonnax.layers.trainable_filter`. The lengthscale ℓ, the head H and b_H, and the
    Laplace precision Λ̂ are the trainable or updated quantities.

    Predictive variance, with Λ̂ the current precision:

    σ²(x*) = φ(x*)ᵀ Λ̂⁻¹ φ(x*).

    The consuming probabilistic library can promote `W`, `bias`, `lengthscale`,
    `output_linear` and `output_bias` to parameter sites without changing the
    forward math.

    Algorithm:
        Training, one minibatch:

        1. `mean = layer(x)` gives the prediction. Compute the loss and take a
           gradient step on the trainable arrays.
        2. Evaluate `jax.vmap(layer.feature_map)(x)` with the updated parameters,
           then call `layer.update_precision(features)` to get a layer with an
           EMA-updated precision.

        At inference, `mean, var = layer(x, return_cov=True)` gives the mean and
        the Laplace per-input variance.

    Args:
        W: Frozen RFF frequencies W ∈ ℝ^(D_in×D), drawn from 𝒩(0, 1), the RBF
            spectral density.
        bias: Frozen RFF biases b ∈ ℝ^D, drawn from Uniform(0, 2π).
        lengthscale: RFF lengthscale ℓ, a trainable scalar.
        output_linear: Linear head H ∈ ℝ^(D×D_out).
        output_bias: Output bias b_H ∈ ℝ^(D_out).
        covariance: The `LaplaceRandomFeatureCovariance` container.
        in_features: Input dimension D_in.
        num_features: Number of random Fourier features D.
        out_features: Output dimension D_out.

    References:
        Liu, J. Z., et al. (2020). *Simple and Principled Uncertainty
        Estimation with Deterministic Deep Learning via Distance
        Awareness.* NeurIPS.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.uncertainty import RandomFeatureGaussianProcess
        >>> layer = RandomFeatureGaussianProcess.init(
        ...     in_features=3, num_features=16, out_features=2, key=jr.PRNGKey(0)
        ... )
        >>> layer(jnp.ones(3)).shape
        (2,)
        >>> mean, var = layer(jnp.ones(3), return_cov=True)
        >>> mean.shape, var.shape
        ((2,), ())

        A one-input, one-output head keeps the same call pattern:

        >>> scalar = RandomFeatureGaussianProcess.init(
        ...     in_features=1, num_features=4, out_features=1, key=jr.PRNGKey(0)
        ... )
        >>> scalar(jnp.ones(1)).shape
        (1,)

        Batch with `vmap`, one example per row:

        >>> import jax
        >>> jax.vmap(layer)(jnp.ones((5, 3))).shape
        (5, 2)
    """

    W: Float[Array, "D_in D"] = eqx.field(metadata={"trainable": False})
    bias: Float[Array, " D"] = eqx.field(metadata={"trainable": False})
    lengthscale: Float[Array, ""]
    output_linear: Float[Array, "D D_out"]
    output_bias: Float[Array, " D_out"]
    covariance: LaplaceRandomFeatureCovariance
    in_features: int = eqx.field(static=True)
    num_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        num_features: int,
        out_features: int,
        *,
        key: PRNGKeyArray,
        init_lengthscale: float = 1.0,
        momentum: float = 0.999,
        ridge: float = 1.0,
        head_scale: float = 0.01,
    ) -> Self:
        """Construct an SNGP head with frozen RFF frequencies and an empty precision.

        Frequencies W are drawn from 𝒩(0, 1), the RBF spectral density, and biases b
        from Uniform(0, 2π). Both are frozen. The linear head is Glorot-scaled and the
        Laplace precision starts at `ridge · I`.

        Args:
            in_features: Input dimension D_in.
            num_features: Number of random Fourier features D.
            out_features: Output dimension D_out.
            key: PRNG key, split into three for W, b and H.
            init_lengthscale: Initial RFF lengthscale ℓ > 0.
            momentum: EMA momentum m ∈ [0, 1] of the Laplace precision.
            ridge: Diagonal ridge λ > 0 of the Laplace precision.
            head_scale: Scale of the Glorot-normal head H.

        Returns:
            An `RandomFeatureGaussianProcess` layer.

        Raises:
            ValueError: If a dimension or `init_lengthscale` is not positive, or the
                covariance arguments are invalid.

        Examples:
            >>> import jax.random as jr
            >>> from geonnax.uncertainty import RandomFeatureGaussianProcess
            >>> layer = RandomFeatureGaussianProcess.init(
            ...     in_features=3, num_features=16, out_features=2, key=jr.PRNGKey(0)
            ... )
            >>> layer.W.shape
            (3, 16)
        """
        if in_features <= 0 or num_features <= 0 or out_features <= 0:
            raise ValueError(
                "in_features, num_features, out_features must all be > 0; "
                f"got {in_features=}, {num_features=}, {out_features=}."
            )
        if init_lengthscale <= 0:
            raise ValueError(f"init_lengthscale must be > 0; got {init_lengthscale}.")
        kw, kb, kh = jr.split(key, 3)
        # W ~ 𝒩(0, 1)
        W = jr.normal(kw, (in_features, num_features))
        # b ~ Uniform(0, 2π)
        bias = jr.uniform(kb, (num_features,), minval=0.0, maxval=2 * jnp.pi)
        # H ~ Glorot-normal, scaled by head_scale
        output_linear = _glorot_normal(kh, num_features, out_features, scale=head_scale)
        output_bias = jnp.zeros(out_features)
        cov = LaplaceRandomFeatureCovariance.init(
            num_features, momentum=momentum, ridge=ridge
        )
        return cls(
            W=W,
            bias=bias,
            lengthscale=jnp.asarray(init_lengthscale),
            output_linear=output_linear,
            output_bias=output_bias,
            covariance=cov,
            in_features=in_features,
            num_features=num_features,
            out_features=out_features,
        )

    def feature_map(self, x: Float[Array, " D_in"]) -> Float[Array, " D"]:
        """Random Fourier feature map φ(x) = √(2/D) cos(xᵀW / ℓ + b).

        Takes one input x ∈ ℝ^(D_in) and returns φ(x) ∈ ℝ^D. The frequencies and
        biases are guarded with `jax.lax.stop_gradient`, so their
        gradient is zero. The lengthscale is the active bandwidth
        control.

        Args:
            x: Input x ∈ ℝ^(D_in).

        Returns:
            The features φ(x) ∈ ℝ^D.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import RandomFeatureGaussianProcess
            >>> layer = RandomFeatureGaussianProcess.init(
            ...     in_features=3, num_features=16, out_features=2, key=jr.PRNGKey(0)
            ... )
            >>> layer.feature_map(jnp.ones(3)).shape
            (16,)
        """
        W = jax.lax.stop_gradient(self.W)
        b = jax.lax.stop_gradient(self.bias)
        # z = xᵀW / ℓ + b
        z = einx.dot("d, d f -> f", x, W) / self.lengthscale + b
        # φ(x) = √(2/D) cos(z)
        return jnp.sqrt(2.0 / self.num_features) * jnp.cos(z)

    def __call__(
        self,
        x: Float[Array, " D_in"],
        *,
        return_cov: bool = False,
    ) -> Float[Array, " D_out"] | tuple[Float[Array, " D_out"], Float[Array, ""]]:
        """Mean prediction μ(x), with the Laplace variance σ²(x) if requested.

        Args:
            x: Input x ∈ ℝ^(D_in).
            return_cov: Whether to also return the scalar predictive variance.

        Returns:
            The mean μ ∈ ℝ^(D_out), or the pair `(mean, var)` with a scalar `var`
            when `return_cov=True`.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import RandomFeatureGaussianProcess
            >>> layer = RandomFeatureGaussianProcess.init(
            ...     in_features=3, num_features=16, out_features=2, key=jr.PRNGKey(0)
            ... )
            >>> layer(jnp.ones(3)).shape
            (2,)
        """
        features = self.feature_map(x)
        # μ(x) = φ(x) H + b_H
        mean = einx.dot("f, f o -> o", features, self.output_linear) + self.output_bias
        if return_cov:
            # variance_at works on rows, so lift the single feature vector to one row
            var = self.covariance.variance_at(einx.id("f -> 1 f", features))[0]
            return mean, var
        return mean

    def update_precision(self, features: Float[Array, "B D"]) -> Self:
        """Return a new layer with an EMA-updated Laplace precision.

        Pure-functional: `self` is unchanged. Pass a batch of features computed on the
        current minibatch, for example with `jax.vmap(self.feature_map)(x_batch)`, and
        the update folds the empirical second moment into the EMA. Call this once per
        training batch, after the gradient step.

        Args:
            features: Feature batch Φ ∈ ℝ^(B×D).

        Returns:
            A new layer whose covariance has the EMA-updated precision.

        Examples:
            >>> import jax, jax.numpy as jnp, jax.random as jr
            >>> from geonnax.uncertainty import RandomFeatureGaussianProcess
            >>> layer = RandomFeatureGaussianProcess.init(
            ...     in_features=3, num_features=8, out_features=1, key=jr.PRNGKey(0)
            ... )
            >>> feats = jax.vmap(layer.feature_map)(jnp.ones((4, 3)))
            >>> new = layer.update_precision(feats)
            >>> new.covariance.precision.shape
            (8, 8)
        """
        new_cov = self.covariance.update(features)
        return eqx.tree_at(lambda layer: layer.covariance, self, new_cov)
