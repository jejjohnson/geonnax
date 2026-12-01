"""Deterministic BatchEnsemble and rank-1 layers for `geonnax.uncertainty`.

The module holds the rank-1 dense layer, the per-member LayerNorm and the multi-head
attention with per-member rank-1 projections. A probabilistic wrapper may swap their
perturbation vectors for sample sites.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src._init import glorot_uniform as _glorot_uniform, rs_init as _rs_init


class Rank1ProjInit(NamedTuple):
    """One rank-1 BatchEnsemble projection, bundled as a single pytree leaf.

    The projection computes `yᵢ = ((x ⊙ sᵢ) W) ⊙ rᵢ + bᵢ` for each member `i`.
    The four arrays travel together, so `MultiHeadAttentionBE` can carry one per
    Q, K, V and O.

    Args:
        W: Shared kernel `W ∈ ℝ^(D_in×D_out)`.
        r: Per-member output scales `rᵢ ∈ ℝ^(M×D_out)`, one row per member.
        s: Per-member input scales `sᵢ ∈ ℝ^(M×D_in)`, one row per member.
        b: Per-member biases `bᵢ ∈ ℝ^(M×D_out)`.

    Examples:
        >>> import jax.random as jr
        >>> proj = init_rank1_proj(
        ...     jr.PRNGKey(0), in_features=4, out_features=2,
        ...     ensemble_size=3, init_scale=0.5,
        ... )
        >>> isinstance(proj, Rank1ProjInit)
        True
        >>> proj.W.shape
        (4, 2)

        The member axis sits on the per-member fields:

        >>> proj.b.shape
        (3, 2)

        A single member keeps the same fields with a leading axis of one:

        >>> one = init_rank1_proj(
        ...     jr.PRNGKey(0), in_features=4, out_features=2,
        ...     ensemble_size=1, init_scale=0.5,
        ... )
        >>> one.s.shape
        (1, 4)
    """

    W: Float[Array, "D_in D_out"]
    r: Float[Array, "M D_out"]
    s: Float[Array, "M D_in"]
    b: Float[Array, "M D_out"]


def init_rank1_proj(
    key: PRNGKeyArray,
    in_features: int,
    out_features: int,
    ensemble_size: int,
    init_scale: float,
) -> Rank1ProjInit:
    """Draw a Glorot kernel, per-member rank-1 vectors and zero biases.

    The kernel is Glorot-uniform, the per-member vectors `rᵢ` and `sᵢ` come from
    `rs_init` at width `init_scale`, and every bias starts at `bᵢ = 0`.

    Args:
        key: PRNG key, split into three for the kernel and the two vectors.
        in_features: Input width `D_in`.
        out_features: Output width `D_out`.
        ensemble_size: Number of members `M`.
        init_scale: Scale of the per-member vectors `rᵢ` and `sᵢ`.

    Returns:
        The projection as a `Rank1ProjInit`.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> proj = init_rank1_proj(
        ...     jr.PRNGKey(0), in_features=4, out_features=2,
        ...     ensemble_size=3, init_scale=0.5,
        ... )
        >>> proj.r.shape, proj.s.shape
        ((3, 2), (3, 4))

        The biases start at zero for every member:

        >>> bool(jnp.all(proj.b == 0))
        True

        A single member gives per-member fields with a leading axis of one:

        >>> one = init_rank1_proj(
        ...     jr.PRNGKey(1), in_features=4, out_features=2,
        ...     ensemble_size=1, init_scale=0.5,
        ... )
        >>> one.r.shape
        (1, 2)
    """
    kw, kr, ks = jr.split(key, 3)
    return Rank1ProjInit(
        W=_glorot_uniform(kw, in_features, out_features),
        r=_rs_init(kr, ensemble_size, out_features, init_scale),
        s=_rs_init(ks, ensemble_size, in_features, init_scale),
        b=jnp.zeros((ensemble_size, out_features)),
    )


def apply_rank1_proj(
    x: Float[Array, ...],
    proj: Rank1ProjInit,
    ensemble_size: int,
    bias: bool,
    *,
    has_ensemble: bool,
) -> Float[Array, ...]:
    """Apply the per-member rank-1 projection `yᵢ = ((x ⊙ sᵢ) W) ⊙ rᵢ + bᵢ`.

    Two modes are selected by the explicit `has_ensemble` flag rather than a shape
    heuristic. A heuristic on `x.shape[0] == ensemble_size` silently misclassifies
    inputs whose sequence length happens to equal the ensemble size, as in
    self-attention with `T = M`.

    * With `has_ensemble=False`, `x` has shape `(..., D_in)` and no member axis. Any
      intrinsic axes such as a sequence axis stay, and the output gains a leading `M`
      axis, `(M, ..., D_out)`. The Q, K and V projections use this mode.
    * With `has_ensemble=True`, `x` already carries the member axis, `(M, ..., D_in)`,
      and the per-member projection flows through unchanged. The O projection uses
      this mode after attention has added the member axis.

    Args:
        x: Input `x`, shaped `(..., D_in)`, or `(M, ..., D_in)` when `has_ensemble` is
            set.
        proj: The projection arrays, as a `Rank1ProjInit`.
        ensemble_size: Number of members `M`, checked against `x.shape[0]` when
            `has_ensemble` is set.
        bias: Whether to add the per-member bias `bᵢ`.
        has_ensemble: Whether `x` already carries the member axis (keyword only).

    Returns:
        The per-member output `y`, shaped `(M, ..., D_out)`.

    Raises:
        ValueError: If `has_ensemble` is set and `x.shape[0]` is not `ensemble_size`.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> proj = init_rank1_proj(
        ...     jr.PRNGKey(0), in_features=4, out_features=2,
        ...     ensemble_size=3, init_scale=0.5,
        ... )
        >>> out = apply_rank1_proj(
        ...     jnp.ones(4), proj, ensemble_size=3, bias=True,
        ...     has_ensemble=False,
        ... )
        >>> out.shape
        (3, 2)

        With the member axis already on `x`, the leading axis is kept:

        >>> out_ens = apply_rank1_proj(
        ...     jnp.ones((3, 5, 4)), proj, ensemble_size=3, bias=True,
        ...     has_ensemble=True,
        ... )
        >>> out_ens.shape
        (3, 5, 2)

        Composition with `jax.vmap` over a data batch:

        >>> import jax
        >>> batched = jax.vmap(
        ...     lambda x: apply_rank1_proj(
        ...         x, proj, ensemble_size=3, bias=True, has_ensemble=False,
        ...     )
        ... )
        >>> batched(jnp.ones((6, 4))).shape
        (6, 3, 2)

        A leading axis that is not the member axis raises:

        >>> apply_rank1_proj(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     jnp.ones((2, 5, 4)), proj, ensemble_size=3, bias=True,
        ...     has_ensemble=True,
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Expected x.shape[0] == ensemble_size
    """
    if has_ensemble:
        if x.ndim < 2 or x.shape[0] != ensemble_size:
            raise ValueError(
                f"Expected x.shape[0] == ensemble_size ({ensemble_size}) when "
                f"has_ensemble=True; got x.shape = {x.shape}."
            )
        # x̃ᵢ = x ⊙ sᵢ, the member axis already on x
        x_scaled = einx.multiply("m ... d, m d -> m ... d", x, proj.s)
    else:
        # x̃ᵢ = x ⊙ sᵢ, the member axis introduced by the per-member scale
        x_scaled = einx.multiply("... d, m d -> m ... d", x, proj.s)
    # hᵢ = x̃ᵢ W
    h = einx.dot("m ... d, d o -> m ... o", x_scaled, proj.W)
    # yᵢ = hᵢ ⊙ rᵢ
    out = einx.multiply("m ... o, m o -> m ... o", h, proj.r)
    if bias:
        # yᵢ ← yᵢ + bᵢ
        out = einx.add("m ... o, m o -> m ... o", out, proj.b)
    return out


class DenseRank1(eqx.Module):
    """Rank-1 ensemble dense layer, the deterministic BatchEnsemble core.

    This is the parameterisation of BatchEnsemble (Wen et al., 2020) and of the
    rank-1 BNN (Dusenberry et al., 2020). One shared kernel `W ∈ ℝ^(D_in×D_out)` is
    perturbed per member by the rank-1 factors `sᵢ ∈ ℝ^(D_in)` and `rᵢ ∈ ℝ^(D_out)`,
    for `i = 1, …, M`. The per-member effective weight is

        Wᵢ = (sᵢ ⊗ rᵢ) ⊙ W,

    and the forward pass avoids materialising `Wᵢ`:

        yᵢ = ((x ⊙ sᵢ) W) ⊙ rᵢ + bᵢ.

    Per-member diversity comes purely from the random initialisation of `rᵢ` and `sᵢ`.
    A Bayesian wrapper in the consuming probabilistic library may swap `r` and `s` for
    sample sites with Normal priors centred at the per-member init values. That recovers
    the rank-1 BNN of Dusenberry et al. (2020).

    Args:
        W: Shared kernel `W ∈ ℝ^(D_in×D_out)`.
        r: Per-member output perturbation `rᵢ`, shaped `(M, D_out)`.
        s: Per-member input perturbation `sᵢ`, shaped `(M, D_in)`.
        b: Per-member bias `bᵢ`, shaped `(M, D_out)`. It is always present, as
            zeros when unused, and is added only when `bias=True`.
        in_features: Input dimension `D_in`.
        out_features: Output dimension `D_out`.
        ensemble_size: Number of ensemble members `M`.
        bias: Whether the forward adds the per-member bias `bᵢ`.

    Examples:
        >>> import jax.random as jr
        >>> import jax.numpy as jnp
        >>> layer = DenseRank1.init(
        ...     jr.PRNGKey(0),
        ...     in_features=4,
        ...     out_features=2,
        ...     ensemble_size=3,
        ... )
        >>> x = jnp.ones(4)
        >>> y = layer(x)
        >>> y.shape
        (3, 2)

        Without the bias the output keeps its shape:

        >>> no_bias = DenseRank1.init(
        ...     jr.PRNGKey(0), in_features=4, out_features=2,
        ...     ensemble_size=3, bias=False,
        ... )
        >>> no_bias(x).shape
        (3, 2)

        Composition with `jax.vmap` over a batch of examples:

        >>> import jax
        >>> jax.vmap(layer)(jnp.ones((5, 4))).shape
        (5, 3, 2)

    References:
        Wen, Y., Tran, D., & Ba, J. (2020). *BatchEnsemble: An
        Alternative Approach to Efficient Ensemble and Lifelong
        Learning.* ICLR.

        Dusenberry, M. W., et al. (2020). *Efficient and Scalable
        Bayesian Neural Nets with Rank-1 Factors.* ICML.
    """

    W: Float[Array, "D_in D_out"]
    r: Float[Array, "M D_out"]
    s: Float[Array, "M D_in"]
    b: Float[Array, "M D_out"]
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    ensemble_size: int = eqx.field(static=True)
    bias: bool = eqx.field(static=True, default=True)

    @classmethod
    def init(
        cls,
        key: PRNGKeyArray,
        in_features: int,
        out_features: int,
        ensemble_size: int,
        *,
        bias: bool = True,
        init_scale: float = 0.5,
    ) -> DenseRank1:
        """Construct a layer with random per-member rank-1 vectors.

        Args:
            key: PRNG key, split into three for the kernel and the two vectors.
            in_features: Input dimension `D_in`.
            out_features: Output dimension `D_out`.
            ensemble_size: Number of ensemble members `M`.
            bias: Whether the forward adds the per-member bias `bᵢ`.
            init_scale: Scale of the per-member vectors `rᵢ` and `sᵢ`, non-negative.

        Returns:
            A `DenseRank1` layer.

        Raises:
            ValueError: If a size is not positive or `init_scale` is negative.
        """
        if in_features <= 0 or out_features <= 0 or ensemble_size <= 0:
            raise ValueError(
                "in_features, out_features, ensemble_size must all be > 0; "
                f"got {in_features=}, {out_features=}, {ensemble_size=}."
            )
        if init_scale < 0:
            raise ValueError(f"init_scale must be >= 0; got {init_scale}.")
        kw, kr, ks = jr.split(key, 3)
        W = _glorot_uniform(kw, in_features, out_features)
        r = _rs_init(kr, ensemble_size, out_features, init_scale)
        s = _rs_init(ks, ensemble_size, in_features, init_scale)
        b = jnp.zeros((ensemble_size, out_features))
        return cls(
            W=W,
            r=r,
            s=s,
            b=b,
            in_features=in_features,
            out_features=out_features,
            ensemble_size=ensemble_size,
            bias=bias,
        )

    def __call__(self, x: Float[Array, " D_in"]) -> Float[Array, "M D_out"]:
        """Apply the `M` member projections to one example.

        Args:
            x: Input `x ∈ ℝ^(D_in)`.

        Returns:
            The per-member outputs `y`, one row per member.
        """
        # Avoids materialising the per-member kernel Wᵢ and the reshapes that
        # broadcasting rᵢ and bᵢ would need. The M axis enters through the
        # per-member input scale, so the user vmaps over the data axis.
        # x̃ᵢ = x ⊙ sᵢ
        x_scaled = einx.multiply("d, m d -> m d", x, self.s)
        # hᵢ = x̃ᵢ W
        h = einx.dot("m d, d o -> m o", x_scaled, self.W)
        # yᵢ = hᵢ ⊙ rᵢ
        out = einx.multiply("m o, m o -> m o", h, self.r)
        if self.bias:
            # yᵢ ← yᵢ + bᵢ
            out = einx.add("m o, m o -> m o", out, self.b)
        return out


class LayerNormEnsemble(eqx.Module):
    """Per-ensemble-member LayerNorm, the deterministic core.

    This is a drop-in replacement for `LayerNorm` inside BatchEnsemble and rank-1
    architectures. It normalises over the trailing feature axis and applies a per-member
    affine transform, so each member `i ∈ {1, …, M}` has its own scale `γᵢ ∈ ℝ^D` and
    bias `βᵢ ∈ ℝ^D`:

        x̂ᵢ = (xᵢ − μ(xᵢ)) / √(σ²(xᵢ) + ε),    yᵢ = γᵢ ⊙ x̂ᵢ + βᵢ,

    where `μ` and `σ²` are the empirical mean and variance over the trailing feature
    axis, computed independently for each member. A shared LayerNorm would couple all
    members and erase the diversity that `DenseRank1` introduces upstream.

    The input carries a leading ensemble axis of size `ensemble_size`, which is
    intrinsic to BatchEnsemble and not a data batch, followed by a trailing feature axis
    of size `feature_dim`. Use `jax.vmap` over any data batch axis.

    Args:
        scales: Per-member scale `γᵢ`, shaped `(M, D)`.
        biases: Per-member bias `βᵢ`, shaped `(M, D)`.
        ensemble_size: Number of ensemble members `M`.
        feature_dim: Trailing feature dimension `D` over which the normalisation runs.
        eps: Small positive constant `ε` added to the variance for stability.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> ln = LayerNormEnsemble.init(ensemble_size=3, feature_dim=4)
        >>> x = jnp.ones((3, 4))
        >>> y = ln(x)
        >>> y.shape
        (3, 4)

        A data batch with `jax.vmap`, each example keeping its member axis:

        >>> jax.vmap(ln)(jnp.ones((2, 3, 4))).shape
        (2, 3, 4)

        A feature width that differs from `feature_dim` raises:

        >>> ln(jnp.ones((3, 5)))  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: x.shape[-1] = 5 does not match feature_dim = 4.
    """

    scales: Float[Array, "M D"]
    biases: Float[Array, "M D"]
    ensemble_size: int = eqx.field(static=True)
    feature_dim: int = eqx.field(static=True)
    eps: float = eqx.field(static=True, default=1e-5)

    @classmethod
    def init(
        cls,
        ensemble_size: int,
        feature_dim: int,
        *,
        eps: float = 1e-5,
    ) -> LayerNormEnsemble:
        """Construct a layer with unit scales and zero biases.

        Args:
            ensemble_size: Number of ensemble members `M`.
            feature_dim: Trailing feature dimension `D`.
            eps: Small positive constant `ε` for numerical stability.

        Returns:
            A `LayerNormEnsemble` layer.

        Raises:
            ValueError: If a size is not positive or `eps` is not positive.
        """
        if ensemble_size <= 0:
            raise ValueError(f"ensemble_size must be > 0; got {ensemble_size}.")
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be > 0; got {feature_dim}.")
        if eps <= 0:
            raise ValueError(f"eps must be > 0; got {eps}.")
        scales = jnp.ones((ensemble_size, feature_dim))
        biases = jnp.zeros((ensemble_size, feature_dim))
        return cls(
            scales=scales,
            biases=biases,
            ensemble_size=ensemble_size,
            feature_dim=feature_dim,
            eps=eps,
        )

    def __call__(self, x: Float[Array, "M D"]) -> Float[Array, "M D"]:
        """Normalise each member over its feature axis, then apply its affine.

        Args:
            x: Member-stacked input `x`, shaped `(M, D)`.

        Returns:
            The normalised and affine-transformed `y`, shaped `(M, D)`.

        Raises:
            ValueError: If `x` is not two-dimensional or its shape does not match
                `ensemble_size` and `feature_dim`.
        """
        if x.ndim != 2:
            raise ValueError(
                f"x must have shape (M, D); got shape {x.shape}. "
                "vmap over any data batch axis."
            )
        if x.shape[0] != self.ensemble_size:
            raise ValueError(
                f"x.shape[0] = {x.shape[0]} does not match "
                f"ensemble_size = {self.ensemble_size}."
            )
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"x.shape[-1] = {x.shape[-1]} does not match "
                f"feature_dim = {self.feature_dim}."
            )

        # μ(xᵢ) and σ²(xᵢ) over the trailing feature axis of each member
        mean = einx.mean("m [d] -> m 1", x)
        var = einx.var("m [d] -> m 1", x)
        # x̂ᵢ = (xᵢ − μ(xᵢ)) / √(σ²(xᵢ) + ε)
        x_hat = (x - mean) * jax.lax.rsqrt(var + self.eps)

        # yᵢ = γᵢ ⊙ x̂ᵢ
        scaled = einx.multiply("m d, m d -> m d", x_hat, self.scales)
        # yᵢ ← yᵢ + βᵢ
        return einx.add("m d, m d -> m d", scaled, self.biases)


class MultiHeadAttentionBE(eqx.Module):
    """Multi-head attention with BatchEnsemble rank-1 projections.

    This is standard scaled-dot-product multi-head attention. Each of the four linear
    projections (query, key, value and output) is a BatchEnsemble parameterisation, a
    shared kernel plus per-member rank-1 perturbations. For member `i ∈ {1, …, M}` and
    projection `P ∈ {Q, K, V, O}`,

        Wᵢ⁽ᴾ⁾ = (sᵢ⁽ᴾ⁾ ⊗ rᵢ⁽ᴾ⁾) ⊙ W⁽ᴾ⁾,

    and the attention itself is

        Attn(Q, K, V) = softmax(Q Kᵀ / √d_k) V.

    The forward consumes un-ensembled `query`, `key` and `value` inputs, adds the member
    axis when it projects to Q, K and V, runs the per-member attention in parallel, and
    returns the per-member output `(M, T, D)`. The result equals `M` independent
    attention heads with rank-1 weight perturbations, stacked.

    Args:
        q_proj: BatchEnsemble arrays of the query projection, as a `Rank1ProjInit`.
        k_proj: BatchEnsemble arrays of the key projection.
        v_proj: BatchEnsemble arrays of the value projection.
        o_proj: BatchEnsemble arrays of the output projection.
        embed_dim: Total feature dimension `D` of query, key and value. It must be
            divisible by `num_heads`.
        num_heads: Number of attention heads `H`. Each head sees
            `embed_dim // num_heads` features.
        ensemble_size: Number of ensemble members `M`.
        bias: Whether each of the four projections adds a per-member bias.

    Examples:
        >>> import jax
        >>> import jax.random as jr
        >>> import jax.numpy as jnp
        >>> mha = MultiHeadAttentionBE.init(
        ...     jr.PRNGKey(0),
        ...     embed_dim=8, num_heads=2, ensemble_size=3,
        ... )
        >>> x = jnp.ones((5, 8))
        >>> y = mha(x, x, x)
        >>> y.shape
        (3, 5, 8)

        A single head keeps the same shape:

        >>> single = MultiHeadAttentionBE.init(
        ...     jr.PRNGKey(0), embed_dim=8, num_heads=1, ensemble_size=3,
        ... )
        >>> single(x, x, x).shape
        (3, 5, 8)

        A batch of sequences with `jax.vmap`:

        >>> jax.vmap(lambda x: mha(x, x, x))(jnp.ones((2, 5, 8))).shape
        (2, 3, 5, 8)

        An `embed_dim` that `num_heads` does not divide raises:

        >>> bad = MultiHeadAttentionBE.init(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     jr.PRNGKey(0), embed_dim=6, num_heads=4, ensemble_size=3,
        ... )
        Traceback (most recent call last):
            ...
        ValueError: embed_dim (6) must be divisible by num_heads (4).

    References:
        Wen, Y., Tran, D., & Ba, J. (2020). *BatchEnsemble: An
        Alternative Approach to Efficient Ensemble and Lifelong
        Learning.* ICLR.

        Dusenberry, M. W., et al. (2020). *Efficient and Scalable
        Bayesian Neural Nets with Rank-1 Factors.* ICML.
    """

    q_proj: Rank1ProjInit
    k_proj: Rank1ProjInit
    v_proj: Rank1ProjInit
    o_proj: Rank1ProjInit
    embed_dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    ensemble_size: int = eqx.field(static=True)
    bias: bool = eqx.field(static=True, default=True)

    @classmethod
    def init(
        cls,
        key: PRNGKeyArray,
        embed_dim: int,
        num_heads: int,
        ensemble_size: int,
        *,
        bias: bool = True,
        init_scale: float = 0.5,
    ) -> MultiHeadAttentionBE:
        """Construct the layer with random Q, K, V and O projection inits.

        Args:
            key: PRNG key, split into four for the four projections.
            embed_dim: Total feature dimension `D`, divisible by `num_heads`.
            num_heads: Number of attention heads `H`.
            ensemble_size: Number of ensemble members `M`.
            bias: Whether each projection adds a per-member bias.
            init_scale: Scale of the per-member rank-1 vectors, non-negative.

        Returns:
            A `MultiHeadAttentionBE` layer.

        Raises:
            ValueError: If a size is not positive, `embed_dim` is not divisible by
                `num_heads`, or `init_scale` is negative.
        """
        if embed_dim <= 0 or num_heads <= 0 or ensemble_size <= 0:
            raise ValueError(
                "embed_dim, num_heads, ensemble_size must all be > 0; "
                f"got {embed_dim=}, {num_heads=}, {ensemble_size=}."
            )
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        if init_scale < 0:
            raise ValueError(f"init_scale must be >= 0; got {init_scale}.")
        kq, kk, kv, ko = jr.split(key, 4)
        return cls(
            q_proj=init_rank1_proj(kq, embed_dim, embed_dim, ensemble_size, init_scale),
            k_proj=init_rank1_proj(kk, embed_dim, embed_dim, ensemble_size, init_scale),
            v_proj=init_rank1_proj(kv, embed_dim, embed_dim, ensemble_size, init_scale),
            o_proj=init_rank1_proj(ko, embed_dim, embed_dim, ensemble_size, init_scale),
            embed_dim=embed_dim,
            num_heads=num_heads,
            ensemble_size=ensemble_size,
            bias=bias,
        )

    @property
    def head_dim(self) -> int:
        """Features per head, `d = D // H`."""
        return self.embed_dim // self.num_heads

    def __call__(
        self,
        query: Float[Array, "T D"],
        key: Float[Array, "S D"],
        value: Float[Array, "S D"],
    ) -> Float[Array, "M T D"]:
        """Run the per-member attention on one query, key and value triple.

        Args:
            query: Query input `query ∈ ℝ^(T×D)`.
            key: Key input `key ∈ ℝ^(S×D)`.
            value: Value input `value ∈ ℝ^(S×D)`, with the same shape as `key`.

        Returns:
            The per-member outputs `y`, shaped `(M, T, D)`.

        Raises:
            ValueError: If an input's feature width is not `embed_dim`, or `key` and
                `value` differ in shape.
        """
        if query.ndim != 2 or query.shape[-1] != self.embed_dim:
            raise ValueError(
                f"query must be (T, embed_dim={self.embed_dim}); got {query.shape}."
            )
        if key.ndim != 2 or key.shape[-1] != self.embed_dim:
            raise ValueError(
                f"key must be (S, embed_dim={self.embed_dim}); got {key.shape}."
            )
        if value.shape != key.shape:
            raise ValueError(
                f"key and value must share shape; got {key.shape} vs {value.shape}."
            )

        M = self.ensemble_size
        H = self.num_heads
        d = self.head_dim

        # The inputs have no member axis, so M joins on the output of each projection.
        # Qᵢ = query Wᵢ⁽Q⁾
        Q = apply_rank1_proj(query, self.q_proj, M, self.bias, has_ensemble=False)
        # Kᵢ = key Wᵢ⁽ᴷ⁾
        K = apply_rank1_proj(key, self.k_proj, M, self.bias, has_ensemble=False)
        # Vᵢ = value Wᵢ⁽ⱽ⁾
        V = apply_rank1_proj(value, self.v_proj, M, self.bias, has_ensemble=False)

        # Each head attends over its own d features, so the head axis goes in front
        # of the sequence axis.
        Q = einx.id("m t (h d) -> m h t d", Q, h=H)
        K = einx.id("m s (h d) -> m h s d", K, h=H)
        V = einx.id("m s (h d) -> m h s d", V, h=H)

        # Sᵢₕ = Qᵢₕ Kᵢₕᵀ / √d
        scores = einx.dot("m h t d, m h s d -> m h t s", Q, K) / math.sqrt(d)
        # Aᵢₕ = softmax(Sᵢₕ) over the key axis
        weights = einx.softmax("m h t [s]", scores)
        # Oᵢₕ = Aᵢₕ Vᵢₕ
        attn = einx.dot("m h t s, m h s d -> m h t d", weights, V)

        # Oᵢ = concat over h of Oᵢₕ, merging the heads back into the feature axis
        attn = einx.id("m h t d -> m t (h d)", attn)

        # The input already carries the member axis, so the O projection keeps it.
        # yᵢ = ((Oᵢ ⊙ sᵢ⁽ᴼ⁾) W⁽ᴼ⁾) ⊙ rᵢ⁽ᴼ⁾ + bᵢ⁽ᴼ⁾
        return apply_rank1_proj(attn, self.o_proj, M, self.bias, has_ensemble=True)
