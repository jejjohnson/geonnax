"""Heteroscedastic classification heads and a Gaussian regression head.

The cores are deterministic `equinox` modules. Probabilistic wrappers that promote
their weights to sampled sites live in the consuming library and reuse
`hetero_noisy_logits` and `HeteroscedasticHead`.
"""

from __future__ import annotations

import math
from typing import Self

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src._init import glorot_uniform as _glorot_uniform


def hetero_noisy_logits(
    layer: HeteroscedasticHead,
    x: Float[Array, " D_in"],
    *,
    key: PRNGKeyArray,
) -> Float[Array, "S C"]:
    """Sample heteroscedastic logits for one example.

    The logit noise is low-rank plus diagonal, and its mean, low-rank factor
    and diagonal scale are each linear in the input `x`:

        η = μ + ε,    ε ~ 𝒩(0, V Vᵀ + diag(σ²)),
        μ = W_μᵀ x + b_μ,    V = reshape(W_Vᵀ x + b_V, C×r),    σ = exp(W_σᵀ x + b_σ).

    Algorithm:
        1. Compute the mean logits `μ` and the diagonal scale `σ` from `x`.
        2. Reshape the low-rank factor `V` from its `C·r` linear output.
        3. Draw `S` independent standard-normal pairs `(z_s, u_s)`.
        4. Return the `S` perturbed logit vectors `η_s = μ + V z_s + σ ⊙ u_s`.

    Args:
        layer: A `HeteroscedasticHead` (or subclass) carrying the weight and
            bias arrays.
        x: Input feature vector `x ∈ ℝ^D_in`.
        key: PRNG key used to draw the Gaussian noise samples.

    Returns:
        The `S` perturbed logit vectors, one per row, with the sample axis
        `S` first and the class axis `C` last. The data axis is stripped, so
        `vmap` batches over examples.

    Examples:
        Typical call, seven samples of three logits:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from geonnax.uncertainty import MCSoftmaxDenseFA
        >>> layer = MCSoftmaxDenseFA.init(
        ...     in_features=4, num_classes=3, rank=2, key=jr.PRNGKey(0),
        ...     num_mc_samples=7,
        ... )
        >>> logits = hetero_noisy_logits(layer, jnp.ones(4), key=jr.PRNGKey(2))
        >>> logits.shape
        (7, 3)

        A single Monte Carlo sample keeps the sample axis:

        >>> single = MCSoftmaxDenseFA.init(
        ...     in_features=4, num_classes=3, rank=2, key=jr.PRNGKey(0),
        ...     num_mc_samples=1,
        ... )
        >>> hetero_noisy_logits(single, jnp.ones(4), key=jr.PRNGKey(2)).shape
        (1, 3)

        A batch of inputs under `vmap`, with one key shared across the batch:

        >>> xs = jnp.ones((5, 4))
        >>> batched = jax.vmap(
        ...     lambda x: hetero_noisy_logits(layer, x, key=jr.PRNGKey(2))
        ... )
        >>> batched(xs).shape
        (5, 7, 3)
    """
    C = layer.num_classes
    r = layer.rank
    S = layer.num_mc_samples

    # --- linear factors ---
    # μ = W_μᵀ x + b_μ
    mu = einx.dot("d, d c -> c", x, layer.W_loc) + layer.b_loc
    # V = reshape(W_Vᵀ x + b_V, C×r)
    raw_scale = einx.dot("d, d k -> k", x, layer.W_scale) + layer.b_scale
    V = einx.id("(c r) -> c r", raw_scale, r=r)
    # σ = exp(W_σᵀ x + b_σ)
    sigma = jnp.exp(einx.dot("d, d c -> c", x, layer.W_diag) + layer.b_diag)

    # --- noise ---
    kz, ku = jr.split(key)
    # z_s ~ 𝒩(0, I_r) and u_s ~ 𝒩(0, I_C), i.i.d. over the sample axis
    z = jr.normal(kz, (S, r), dtype=x.dtype)
    u = jr.normal(ku, (S, C), dtype=x.dtype)
    # V z_s contracts the rank axis; σ ⊙ u_s is the diagonal part
    low_rank = einx.dot("c r, s r -> s c", V, z)
    diagonal = einx.multiply("c, s c -> s c", sigma, u)
    # ε_s = V z_s + σ ⊙ u_s
    eps = low_rank + diagonal
    # η_s = μ + ε_s
    return einx.add("c, s c -> s c", mu, eps)


class HeteroscedasticHead(eqx.Module):
    """Shared state and init for the FA-noise heteroscedastic layers.

    Stores the six deterministic linear-factor arrays (`W_loc` and `b_loc` for
    the mean logits, `W_scale` and `b_scale` for the low-rank factor, and
    `W_diag` and `b_diag` for the log-diagonal scale) as real `equinox` array
    fields. Subclasses override `__call__` to wrap `hetero_noisy_logits` with
    their link function (softmax or sigmoid).

    Args:
        W_loc: Mean-logit weight matrix `W_μ ∈ ℝ^(D_in×C)`.
        b_loc: Mean-logit bias `b_μ ∈ ℝ^C`.
        W_scale: Low-rank factor weight matrix `W_V ∈ ℝ^(D_in×(C·r))`.
        b_scale: Low-rank factor bias `b_V ∈ ℝ^(C·r)`.
        W_diag: Diagonal log-scale weight matrix `W_σ ∈ ℝ^(D_in×C)`.
        b_diag: Diagonal log-scale bias `b_σ ∈ ℝ^C`.
        in_features: Input dimension `D_in`.
        num_classes: Number of classes `C`.
        rank: Rank `r` of the low-rank factor `V(x)`.
        num_mc_samples: Number of Monte Carlo samples `S` per forward call.
        diag_init_bias: Initial value of the diagonal-scale bias `b_σ`; a small
            negative number keeps the initial noise small.

    Examples:
        Typical call, the Monte Carlo mean of the raw logits:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> head = HeteroscedasticHead.init(
        ...     in_features=4, num_classes=3, rank=2, key=jr.PRNGKey(0),
        ... )
        >>> head(jnp.ones(4), key=jr.PRNGKey(1)).shape
        (3,)

        A single class with a rank-one factor:

        >>> one = HeteroscedasticHead.init(
        ...     in_features=4, num_classes=1, rank=1, key=jr.PRNGKey(0),
        ... )
        >>> one(jnp.ones(4), key=jr.PRNGKey(1)).shape
        (1,)

        Composition with `vmap` over a batch of five inputs:

        >>> jax.vmap(lambda x: head(x, key=jr.PRNGKey(1)))(jnp.ones((5, 4))).shape
        (5, 3)
    """

    W_loc: Float[Array, "D_in C"]
    b_loc: Float[Array, " C"]
    W_scale: Float[Array, "D_in Cr"]
    b_scale: Float[Array, " Cr"]
    W_diag: Float[Array, "D_in C"]
    b_diag: Float[Array, " C"]
    in_features: int = eqx.field(static=True)
    num_classes: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    num_mc_samples: int = eqx.field(static=True, default=10)
    diag_init_bias: float = eqx.field(static=True, default=-3.0)

    @classmethod
    def init(
        cls,
        in_features: int,
        num_classes: int,
        rank: int,
        *,
        key: PRNGKeyArray,
        num_mc_samples: int = 10,
        diag_init_bias: float = -3.0,
        scale_init_factor: float = 0.1,
    ) -> Self:
        """Construct the layer with Glorot-init linear factors.

        Args:
            in_features: Input dimension `D_in`; must be > 0.
            num_classes: Number of classes `C`; must be > 0.
            rank: Rank `r` of the low-rank factor; must be > 0.
            key: PRNG key, split between the mean and low-rank weights.
            num_mc_samples: Number of Monte Carlo samples `S`; must be > 0.
            diag_init_bias: Initial diagonal-scale bias `b_σ`.
            scale_init_factor: Multiplier on the Glorot draw for `W_V`, which
                keeps the initial low-rank factor small.

        Returns:
            The initialised head.

        Raises:
            ValueError: If `in_features`, `num_classes` or `rank` is not
                positive, or `num_mc_samples` is not positive.
        """
        if in_features <= 0 or num_classes <= 0 or rank <= 0:
            raise ValueError(
                "in_features, num_classes, rank must all be > 0; "
                f"got {in_features=}, {num_classes=}, {rank=}."
            )
        if num_mc_samples <= 0:
            raise ValueError(f"num_mc_samples must be > 0; got {num_mc_samples}.")
        kl, ks = jr.split(key)
        W_loc = _glorot_uniform(kl, in_features, num_classes)
        # small init so the low-rank factor does not dominate the mean logits
        W_scale = scale_init_factor * _glorot_uniform(
            ks, in_features, num_classes * rank
        )
        W_diag = jnp.zeros((in_features, num_classes))
        b_loc = jnp.zeros(num_classes)
        b_scale = jnp.zeros(num_classes * rank)
        b_diag = jnp.full((num_classes,), float(diag_init_bias))
        return cls(
            W_loc=W_loc,
            b_loc=b_loc,
            W_scale=W_scale,
            b_scale=b_scale,
            W_diag=W_diag,
            b_diag=b_diag,
            in_features=in_features,
            num_classes=num_classes,
            rank=rank,
            num_mc_samples=num_mc_samples,
            diag_init_bias=diag_init_bias,
        )

    def __call__(
        self,
        x: Float[Array, " D_in"],
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, " C"]:
        """Return the Monte Carlo mean of the raw logits.

        Subclasses override this to apply a link function (softmax or sigmoid)
        before averaging.

        Args:
            x: Input feature vector `x ∈ ℝ^D_in`.
            key: PRNG key for the Monte Carlo samples.

        Returns:
            The mean logit vector `(1/S) ∑ₛ η_s`, of shape `(C,)`.
        """
        logits = hetero_noisy_logits(self, x, key=key)
        # (1/S) ∑ₛ η_s
        return einx.mean("[s] c -> c", logits)


class MCSoftmaxDenseFA(HeteroscedasticHead):
    r"""Heteroscedastic multi-class output layer (FA noise and softmax).

    Implements Collier et al. (2021): the logit covariance is input-dependent
    low-rank plus diagonal,

        η(x) = W_μᵀ x + b_μ + ε,    ε ~ 𝒩(0, Σ(x)),
        Σ(x) = V(x) V(x)ᵀ + diag(σ²(x)),

    where `V(x) = reshape(W_Vᵀ x + b_V, C×r)` and `σ(x) = exp(W_σᵀ x + b_σ)`.
    The output is the Monte Carlo average of softmaxed, perturbed logits,

        p̂_k(x) ≈ (1/S) ∑ₛ₌₁ˢ softmax_k(η(x) + ε_s).

    All linear factors are real `equinox` array fields, so the layer is
    heteroscedastic but not Bayesian over its weights. Use it as a drop-in head
    for classification when label noise is known to be input-dependent, such as
    label disagreement or fine-grained categories.

    The consuming probabilistic library can promote each array to a parameter
    site without changing the forward maths; geonnax exposes
    `hetero_noisy_logits` as the reusable pure helper.

    Args:
        in_features: Input dimension `D_in`.
        num_classes: Number of classes `C`.
        rank: Rank `r` of the low-rank factor `V(x)`.
        num_mc_samples: Number of Monte Carlo softmax samples `S` per forward
            call.
        diag_init_bias: Initial value of the diagonal-scale bias `b_σ`; a small
            negative number keeps the initial noise small.

    Examples:
        Typical call, a probability vector that sums to one:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> layer = MCSoftmaxDenseFA.init(
        ...     in_features=4, num_classes=3, rank=2, key=jr.PRNGKey(0),
        ... )
        >>> probs = layer(jnp.ones(4), key=jr.PRNGKey(1))
        >>> probs.shape
        (3,)
        >>> bool(jnp.allclose(jnp.sum(probs), 1.0))
        True

        Two classes with a rank-one factor, still a normalised vector:

        >>> binary = MCSoftmaxDenseFA.init(
        ...     in_features=4, num_classes=2, rank=1, key=jr.PRNGKey(0),
        ... )
        >>> binary(jnp.ones(4), key=jr.PRNGKey(1)).shape
        (2,)

        Batch with `vmap`, one probability vector per example:

        >>> jax.vmap(lambda x: layer(x, key=jr.PRNGKey(1)))(jnp.ones((5, 4))).shape
        (5, 3)

    References:
        Collier, M., Mustafa, B., Kokiopoulou, E., Jenatton, R., & Berent, J.
        (2021). *Correlated Input-Dependent Label Noise in Large-Scale Image
        Classification.* CVPR.
    """

    def __call__(
        self,
        x: Float[Array, " D_in"],
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, " C"]:
        """Return the Monte Carlo average of the softmaxed perturbed logits.

        Args:
            x: Input feature vector `x ∈ ℝ^D_in`.
            key: PRNG key for the Monte Carlo samples.

        Returns:
            The class probabilities `p̂ ∈ ℝ^C`, which sum to one.
        """
        logits = hetero_noisy_logits(self, x, key=key)
        # p_s = softmax(η_s), over the class axis
        probs = jax.nn.softmax(logits, axis=-1)
        # p̂ = (1/S) ∑ₛ p_s
        return einx.mean("[s] c -> c", probs)


class MCSigmoidDenseFA(HeteroscedasticHead):
    r"""Heteroscedastic multi-label output layer (FA noise and sigmoid).

    Identical low-rank plus diagonal logit-noise model as `MCSoftmaxDenseFA`,
    but the per-class outputs are independent Bernoullis, so the final
    probabilities are the Monte Carlo average of element-wise sigmoids rather
    than a softmax. Use this for multi-label classification or independent
    binary heads,

        p̂_k(x) ≈ (1/S) ∑ₛ₌₁ˢ σ(η(x) + ε_s)_k.

    See `MCSoftmaxDenseFA` for the noise model, the init API and the
    references.

    Args:
        in_features: Input dimension `D_in`.
        num_classes: Number of independent labels `C`.
        rank: Rank `r` of the low-rank factor `V(x)`.
        num_mc_samples: Number of Monte Carlo samples `S` per forward call.
        diag_init_bias: Initial value of the diagonal-scale bias `b_σ`.

    Examples:
        Typical call, three independent Bernoulli probabilities:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> layer = MCSigmoidDenseFA.init(
        ...     in_features=4, num_classes=3, rank=2, key=jr.PRNGKey(0),
        ... )
        >>> probs = layer(jnp.ones(4), key=jr.PRNGKey(1))
        >>> probs.shape
        (3,)
        >>> bool(jnp.all((probs >= 0.0) & (probs <= 1.0)))
        True

        A single label with a rank-one factor:

        >>> single = MCSigmoidDenseFA.init(
        ...     in_features=4, num_classes=1, rank=1, key=jr.PRNGKey(0),
        ... )
        >>> single(jnp.ones(4), key=jr.PRNGKey(1)).shape
        (1,)

        Batch with `vmap`, one probability vector per example:

        >>> jax.vmap(lambda x: layer(x, key=jr.PRNGKey(1)))(jnp.ones((5, 4))).shape
        (5, 3)
    """

    def __call__(
        self,
        x: Float[Array, " D_in"],
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, " C"]:
        """Return the Monte Carlo average of the element-wise sigmoids.

        Args:
            x: Input feature vector `x ∈ ℝ^D_in`.
            key: PRNG key for the Monte Carlo samples.

        Returns:
            The per-label probabilities `p̂ ∈ [0, 1]^C`.
        """
        logits = hetero_noisy_logits(self, x, key=key)
        # p_s = σ(η_s), element-wise
        probs = jax.nn.sigmoid(logits)
        # p̂ = (1/S) ∑ₛ p_s
        return einx.mean("[s] c -> c", probs)


# Clamp range of `GaussianRegressionHead`'s log standard deviation.
_LOG_SIGMA_MIN = -7.0
_LOG_SIGMA_MAX = 3.0


class GaussianRegressionHead(eqx.Module):
    r"""Heteroscedastic Gaussian regression head (mean and log-scale).

    Maps a feature vector `h ∈ ℝ^D_in` to the parameters of an input-dependent
    Gaussian observation model, with one output per target, `μ, log σ ∈ ℝ^K`
    (Nix and Weigend, 1994):

        y ~ 𝒩(μ(h), σ(h)²),
        μ = W_μᵀ h + b_μ,
        log σ = clip(W_sᵀ h + b_s, −7, 3).

    The clamp keeps `σ ∈ [e⁻⁷, e³] ≈ [9 × 10⁻⁴, 20]`, so the Gaussian negative
    log-likelihood cannot diverge by collapsing `σ` onto a fitted point. The hard
    clip is deliberate: it pins `σ` to exact, documented bounds, at the cost of a
    zero gradient through `log σ` while the pre-activation is outside the range.
    A saturated output then stops learning until the mean branch moves the
    residuals back. A soft clamp, such as `log σ_min + (log σ_max − log σ_min)
    · sigmoid(·)` or a softplus floor, keeps a gradient everywhere but no longer
    reproduces `σ_init` exactly from `b_s`; wrap the head if you need it.

    **Initialisation.** `W_μ` is Glorot-uniform and `b_μ = 0`. `W_s` is
    `scale_init_factor · Glorot`, zero by default, and `b_s = log σ_init`, so the
    head starts homoscedastic at `σ_init`. The variance branch departs from that
    only as the data ask. Nix and Weigend (1994) train in two phases, the mean
    first and the variance after; a flat variance at init approximates that
    schedule inside a single joint fit. Seitzer et al. (2022) show that the
    `1/σ²` weighting of the Gaussian NLL lets the mean underfit the regions the
    variance branch has already marked as noisy (they propose the β-NLL).
    Starting homoscedastic keeps that weighting uniform early on. The small-scale
    init follows the `scale_init_factor` knob of `HeteroscedasticHead`, with a
    different default: that head uses `0.1`, this one `0.0`, so the start is
    exactly homoscedastic. A zero `W_s` still receives gradient,
    `∂ log σ / ∂ W_s = h`.

    The head returns parameters, not a distribution: build the likelihood
    downstream. With a known per-observation error `σ_i`, combine the two as
    `σ_i² + σ(h)²`. A Bayesian wrapper samples the four array fields `W_loc`,
    `b_loc`, `W_log_scale` and `b_log_scale`.

    Args:
        W_loc: Mean weight matrix `W_μ ∈ ℝ^(D_in×K)`.
        b_loc: Mean bias `b_μ ∈ ℝ^K`.
        W_log_scale: Log-scale weight matrix `W_s ∈ ℝ^(D_in×K)`.
        b_log_scale: Log-scale bias `b_s ∈ ℝ^K`.
        in_features: Input dimension `D_in`.
        out_features: Number of targets `K`.
        log_sigma_min: Lower clamp of `log σ`, `−7.0`.
        log_sigma_max: Upper clamp of `log σ`, `3.0`.

    Examples:
        Typical head, homoscedastic at initialisation:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> head = GaussianRegressionHead.init(
        ...     in_features=8, out_features=2, sigma_init=0.5, key=jr.PRNGKey(0)
        ... )
        >>> mu, log_sigma = head(jnp.ones(8))
        >>> mu.shape, log_sigma.shape
        ((2,), (2,))
        >>> bool(jnp.allclose(jnp.exp(log_sigma), 0.5))
        True

        Batch with `vmap`:

        >>> mu_b, log_sigma_b = jax.vmap(head)(jnp.ones((5, 8)))
        >>> mu_b.shape
        (5, 2)

        Edge case, a log-scale above the upper clamp returns the bound:

        >>> import equinox as eqx
        >>> hot = eqx.tree_at(lambda h: h.b_log_scale, head, jnp.full((2,), 10.0))
        >>> _, log_sigma_hot = hot(jnp.ones(8))
        >>> bool(jnp.allclose(log_sigma_hot, 3.0))
        True

    References:
        Nix, D. A., & Weigend, A. S. (1994). *Estimating the mean and variance of
        the target probability distribution.* ICNN.

        Seitzer, M., Tavakoli, A., Antic, D., & Martius, G. (2022). *On the
        Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic
        Neural Networks.* ICLR.
    """

    W_loc: Float[Array, "D_in K"]
    b_loc: Float[Array, " K"]
    W_log_scale: Float[Array, "D_in K"]
    b_log_scale: Float[Array, " K"]
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    log_sigma_min: float = eqx.field(static=True, default=_LOG_SIGMA_MIN)
    log_sigma_max: float = eqx.field(static=True, default=_LOG_SIGMA_MAX)

    @classmethod
    def init(
        cls,
        in_features: int,
        out_features: int = 1,
        *,
        key: PRNGKeyArray,
        sigma_init: float = 1.0,
        scale_init_factor: float = 0.0,
    ) -> Self:
        r"""Build the head with a Glorot mean branch and a flat log-scale.

        Args:
            in_features: Input dimension `D_in`; must be > 0.
            out_features: Number of targets `K`; must be > 0.
            key: PRNG key, split between the mean and log-scale weights.
            sigma_init: Initial standard deviation `σ_init`. `log σ_init` must lie
                strictly inside `(−7, 3)`, so the head does not start on the clip.
            scale_init_factor: Multiplier on the Glorot draw for `W_s`. The default
                `0.0` makes the initial head exactly homoscedastic. Must be >= 0.

        Returns:
            The initialised head.

        Raises:
            ValueError: If a dimension is non-positive, `sigma_init` is not
                positive or not strictly inside `(e⁻⁷, e³)`, or
                `scale_init_factor` is negative.

        Examples:
            >>> import jax.random as jr
            >>> head = GaussianRegressionHead.init(4, 3, key=jr.PRNGKey(0))
            >>> head.W_loc.shape, head.W_log_scale.shape, head.b_log_scale.shape
            ((4, 3), (4, 3), (3,))
        """
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                "in_features and out_features must be > 0; "
                f"got {in_features=}, {out_features=}."
            )
        if not sigma_init > 0:
            raise ValueError(f"sigma_init must be > 0; got {sigma_init}.")
        log_sigma_init = math.log(sigma_init)
        # strict: at a tie jnp.clip splits the gradient (0.5 to b_s), so a head
        # initialised on the bound would start half-saturated
        if not _LOG_SIGMA_MIN < log_sigma_init < _LOG_SIGMA_MAX:
            raise ValueError(
                "log(sigma_init) must lie strictly inside "
                f"({_LOG_SIGMA_MIN}, {_LOG_SIGMA_MAX}); "
                f"got sigma_init={sigma_init} (log = {log_sigma_init:.3f})."
            )
        if scale_init_factor < 0:
            raise ValueError(
                f"scale_init_factor must be >= 0; got {scale_init_factor}."
            )
        k_loc, k_scale = jr.split(key)
        return cls(
            W_loc=_glorot_uniform(k_loc, in_features, out_features),
            b_loc=jnp.zeros(out_features),
            W_log_scale=scale_init_factor
            * _glorot_uniform(k_scale, in_features, out_features),
            b_log_scale=jnp.full((out_features,), log_sigma_init),
            in_features=in_features,
            out_features=out_features,
        )

    def __call__(
        self, h: Float[Array, " D_in"]
    ) -> tuple[Float[Array, " K"], Float[Array, " K"]]:
        r"""Map one feature vector to `(μ, log σ)`.

        Args:
            h: Feature vector `h ∈ ℝ^D_in`; `vmap` to batch.

        Returns:
            `(mu, log_sigma)`, each of shape `(K,)`. `log_sigma` is clamped to
            `[log_sigma_min, log_sigma_max]`.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> head = GaussianRegressionHead.init(4, key=jr.PRNGKey(0))
            >>> mu, log_sigma = head(jnp.ones(4))
            >>> mu.shape, log_sigma.shape
            ((1,), (1,))
            >>> bool(jnp.allclose(log_sigma, 0.0))
            True
        """
        # μ = W_μᵀ h + b_μ
        mu = einx.dot("d, d k -> k", h, self.W_loc) + self.b_loc
        # log σ = clip(W_sᵀ h + b_s, log σ_min, log σ_max)
        raw_log_sigma = einx.dot("d, d k -> k", h, self.W_log_scale) + self.b_log_scale
        log_sigma = jnp.clip(raw_log_sigma, self.log_sigma_min, self.log_sigma_max)
        return mu, log_sigma
