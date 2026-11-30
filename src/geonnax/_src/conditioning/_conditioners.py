"""Unified conditioning primitives for ``geonnax``.

A conditioner is a layer ``c(h, z) -> y`` that transforms an inner
activation ``h`` based on a context / latent code ``z``. Three concrete
conditioners cover the literature:

* `ConcatConditioner` — ``y = Linear([h ‖ z])``. Cheapest baseline,
  parameter-heavy in ``cond_dim``.
* `AffineModulation` (also exported as `FiLM`) — feature-wise
  affine ``y = γ(z) ⊙ h + β(z)`` with a single ``eqx.nn.Linear`` generator.
  The ``gamma_activation="exp"`` mode exposes `AffineModulation.log_det`
  so flowjax-style code can use it as a bijection wrapper.
* `HyperLinear` — full hypernetwork, ``(W, b) = g(z); y = W x + b``.
  Generator is a single ``eqx.nn.Linear`` of width
  ``target_out * target_in + target_out``.

The composite `ConditionedINR` wraps any inner network exposing a
``layers`` sequence (e.g. `geonnax.SIREN`) with a per-layer
conditioner. The `HyperSIREN` constructor sugar builds the NIF
ShapeNet/ParameterNet composite (Pan, Brunton, Kutz — JMLR 2023) by
special-casing per-layer init-scale calibration so the generated weights
match Sitzmann's variance-preservation property.

All modules follow the canonical Equinox single-example convention:
inputs are vectors of shape ``(C,)`` and ``(K,)``; callers should
``jax.vmap`` to batch.
"""

from __future__ import annotations

from typing import Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


GammaActivation = Literal["one_plus_tanh", "exp", "softplus", "identity"]


ConditionedMode = Literal["input", "feature"]


_GAMMA_ACTIVATIONS: tuple[str, ...] = ("one_plus_tanh", "exp", "softplus", "identity")


def _apply_gamma(raw: Array, kind: str) -> Array:
    if kind == "one_plus_tanh":
        return 1.0 + jnp.tanh(raw)
    if kind == "exp":
        return jnp.exp(raw)
    if kind == "softplus":
        return jax.nn.softplus(raw)
    if kind == "identity":
        return raw
    raise ValueError(
        f"gamma_activation must be one of {_GAMMA_ACTIVATIONS}; got {kind!r}."
    )


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class AbstractConditioner(eqx.Module):
    """Duck-typed protocol for ``(h, z) -> y`` conditioning layers.

    Concrete subclasses share the contract ``__call__(h, z) -> Array``
    where ``h.shape == (num_features,)`` and ``z.shape == (cond_dim,)``.
    There is no ``abstractmethod`` enforcement — subclasses simply
    implement ``__call__``.

    Attributes:
        num_features: Output channel count, matching ``h.shape[-1]``.
        cond_dim: Latent / context dimension, matching ``z.shape[-1]``.
    """

    num_features: int = eqx.field(static=True)
    cond_dim: int = eqx.field(static=True)

    def __call__(self, h: Array, z: Array, /) -> Array:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Concat conditioner: y = Linear([h ‖ z])
# ---------------------------------------------------------------------------


class ConcatConditioner(AbstractConditioner):
    """Concatenate ``h`` and ``z`` then apply a single ``Linear``.

    Cheapest, most expressive in principle, but parameter count grows
    linearly with ``cond_dim``: ``(num_features + cond_dim) * num_features
    + num_features`` (the bias). No init ceremony required — uses
    ``eqx.nn.Linear`` defaults.

    Attributes:
        proj: Linear projection ``R^{C+K} -> R^{C}``.
        num_features: Output channels ``C``.
        cond_dim: Context dimension ``K``.

    Examples:
        >>> import jax.random as jr, jax.numpy as jnp
        >>> layer = ConcatConditioner.init(num_features=8, cond_dim=4, key=jr.key(0))
        >>> y = layer(jnp.ones(8), jnp.ones(4))
        >>> y.shape
        (8,)
    """

    proj: eqx.nn.Linear

    @classmethod
    def init(
        cls,
        num_features: int,
        cond_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> ConcatConditioner:
        """Build a `ConcatConditioner` with default ``eqx.nn.Linear`` init.

        Args:
            num_features: Output channel count.
            cond_dim: Context dimension.
            key: PRNG key for the projection's init.

        Returns:
            Initialised `ConcatConditioner`.

        Raises:
            ValueError: If ``num_features`` or ``cond_dim`` is non-positive.
        """
        if num_features <= 0 or cond_dim <= 0:
            raise ValueError(
                "num_features and cond_dim must be positive; got "
                f"num_features={num_features}, cond_dim={cond_dim}."
            )
        proj = eqx.nn.Linear(num_features + cond_dim, num_features, key=key)
        return cls(
            num_features=num_features,
            cond_dim=cond_dim,
            proj=proj,
        )

    def __call__(
        self,
        h: Float[Array, " C"],
        z: Float[Array, " K"],
    ) -> Float[Array, " C"]:
        if h.shape[-1] != self.num_features:
            raise ValueError(
                f"h.shape[-1]={h.shape[-1]} does not match "
                f"num_features={self.num_features}."
            )
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        # Concatenate on the feature axis and apply the single Linear.
        cat = jnp.concatenate([h, z], axis=-1)
        return self.proj(cat)


# ---------------------------------------------------------------------------
# Affine modulation (FiLM): y = γ(z) ⊙ h + β(z)
# ---------------------------------------------------------------------------


class AffineModulation(AbstractConditioner):
    r"""Feature-wise Linear Modulation (FiLM): ``y = γ(z) ⊙ h + β(z)``.

    A single ``eqx.nn.Linear`` of output size ``2 * num_features``
    produces the concatenated ``(raw_β, raw_γ)`` from the context vector.
    The two halves are split on the feature axis via
    `einx.id` (no raw ``jnp.split``), then ``γ`` is passed
    through the chosen activation:

    * ``"one_plus_tanh"`` (default): ``γ = 1 + tanh(raw_γ)`` — identity at
      init when the generator's bias is zero. The choice that gives FiLM
      its "does nothing until trained" property.
    * ``"exp"``: ``γ = exp(raw_γ)`` — strictly positive, required for
      bijection use. In this mode `log_det` returns
      ``sum(raw_γ, axis=-1)``, the closed-form log-Jacobian of an
      element-wise scale.
    * ``"softplus"``: ``γ = softplus(raw_γ)`` — strictly positive, slower
      to leave the prior than ``exp``.
    * ``"identity"``: ``γ = raw_γ`` — no shape guarantee, rarely useful.

    Attributes:
        generator: Linear ``R^K -> R^{2C}``.
        num_features: Output channels ``C``.
        cond_dim: Context dimension ``K``.
        gamma_activation: Parameterisation of ``γ`` (see above).

    Examples:
        >>> import jax.random as jr, jax.numpy as jnp
        >>> film = AffineModulation.init(num_features=8, cond_dim=4, key=jr.key(0))
        >>> y = film(jnp.ones(8), jnp.ones(4))
        >>> y.shape
        (8,)
    """

    generator: eqx.nn.Linear
    gamma_activation: GammaActivation = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        num_features: int,
        cond_dim: int,
        *,
        key: PRNGKeyArray,
        gamma_activation: GammaActivation = "one_plus_tanh",
    ) -> AffineModulation:
        """Build `AffineModulation` with the default 2-output Linear generator.

        Args:
            num_features: Output channel count.
            cond_dim: Context dimension.
            key: PRNG key for the generator's init.
            gamma_activation: Parameterisation of ``γ``; see the class docstring.

        Returns:
            Initialised `AffineModulation`.

        Raises:
            ValueError: If ``num_features`` or ``cond_dim`` is non-positive,
                or if ``gamma_activation`` is not a recognised value.
        """
        if num_features <= 0 or cond_dim <= 0:
            raise ValueError(
                "num_features and cond_dim must be positive; got "
                f"num_features={num_features}, cond_dim={cond_dim}."
            )
        if gamma_activation not in _GAMMA_ACTIVATIONS:
            raise ValueError(
                f"gamma_activation must be one of {_GAMMA_ACTIVATIONS}; "
                f"got {gamma_activation!r}."
            )
        generator = eqx.nn.Linear(cond_dim, 2 * num_features, key=key)
        assert generator.bias is not None
        # Bias-only zero-init: with bias=0 and "one_plus_tanh", γ=1 and β=0
        # → the layer is identity at init (Perez et al. 2018 default).
        generator = eqx.tree_at(
            lambda m: m.bias,
            generator,
            jnp.zeros_like(generator.bias),
        )
        return cls(
            num_features=num_features,
            cond_dim=cond_dim,
            generator=generator,
            gamma_activation=gamma_activation,
        )

    def _gamma_beta(self, z: Float[Array, " K"]) -> tuple[Array, Array, Array]:
        """Compute ``(raw_γ, γ, β)`` from a single context vector ``(K,)``."""
        raw = self.generator(z)  # (2C,)
        # Split on the feature axis: first half = β, second half = raw_γ.
        # einx.id keeps the (two, c) split explicit and avoids jnp.split.
        split = einx.id("(two c) -> two c", raw, two=2)
        beta, raw_gamma = split[0], split[1]
        gamma = _apply_gamma(raw_gamma, self.gamma_activation)
        return raw_gamma, gamma, beta

    def __call__(
        self,
        h: Float[Array, " C"],
        z: Float[Array, " K"],
    ) -> Float[Array, " C"]:
        if h.shape[-1] != self.num_features:
            raise ValueError(
                f"h.shape[-1]={h.shape[-1]} does not match "
                f"num_features={self.num_features}."
            )
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        _raw_gamma, gamma, beta = self._gamma_beta(z)
        return gamma * h + beta

    def log_det(self, z: Float[Array, " K"]) -> Float[Array, ""]:
        """Sum of ``log γ`` across the feature axis.

        Only valid when ``gamma_activation="exp"`` — that's the only
        parameterisation for which ``log γ = raw_γ`` exactly. For other
        modes this raises `NotImplementedError`; callers that need
        a generic Jacobian must compute it manually.

        Args:
            z: Context vector of shape ``(K,)``.

        Returns:
            Scalar log-determinant of the diagonal scaling.

        Raises:
            NotImplementedError: If ``gamma_activation != "exp"``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> film = AffineModulation.init(
            ...     num_features=4, cond_dim=2, key=jr.PRNGKey(0),
            ...     gamma_activation="exp",
            ... )
            >>> film.log_det(jnp.zeros(2)).shape  # scalar Σ log γ = Σ raw_γ
            ()
        """
        if self.gamma_activation != "exp":
            raise NotImplementedError(
                "log_det is only defined for gamma_activation='exp'; got "
                f"{self.gamma_activation!r}. Use exp parameterisation for "
                "bijection wrappers."
            )
        raw_gamma, _gamma, _beta = self._gamma_beta(z)
        return einx.sum("[c]", raw_gamma)


#: Backwards-compatible alias for `AffineModulation`.


FiLM = AffineModulation


# ---------------------------------------------------------------------------
# Hypernetwork: (W, b) = g(z); y = W x + b
# ---------------------------------------------------------------------------


class HyperLinear(AbstractConditioner):
    """Generate a target ``Linear``'s ``(W, b)`` from ``z``, then apply.

    A single ``eqx.nn.Linear`` of output size ``target_out * target_in +
    target_out`` produces the flat parameter vector for an ad-hoc linear
    layer; ``W`` and ``b`` are split out via `einx.id`. The forward
    consumes single-example vectors ``x: (C_in,)`` and ``z: (K,)`` and
    returns ``(C_out,)``.

    The generator weight scale is multiplied by ``init_scale`` so the
    generated ``W`` magnitude starts small and the composite is near-zero
    at init. Default ``init_scale=0.1`` matches NIF (Pan et al. 2023).

    Attributes:
        generator: Linear ``R^K -> R^{C_out * C_in + C_out}``.
        target_in: Inner ``Linear``'s input dim ``C_in``.
        target_out: Inner ``Linear``'s output dim ``C_out`` (= num_features).
        cond_dim: Context dimension ``K``.
        num_features: Alias for ``target_out`` (satisfies the protocol).

    Examples:
        >>> import jax.random as jr, jax.numpy as jnp
        >>> hyper = HyperLinear.init(
        ...     target_in=4, target_out=8, cond_dim=3, key=jr.key(0)
        ... )
        >>> y = hyper(jnp.ones(4), jnp.ones(3))
        >>> y.shape
        (8,)
    """

    generator: eqx.nn.Linear
    target_in: int = eqx.field(static=True)
    target_out: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        target_in: int,
        target_out: int,
        cond_dim: int,
        *,
        key: PRNGKeyArray,
        init_scale: float = 0.1,
    ) -> HyperLinear:
        """Build a `HyperLinear` with a small-magnitude generator init.

        Args:
            target_in: Input dimension of the generated ``Linear``.
            target_out: Output dimension of the generated ``Linear``.
            cond_dim: Context dimension.
            key: PRNG key for generator init.
            init_scale: Multiplicative factor on the generator weights so
                the generated ``W`` stays small at init. Default ``0.1``.

        Returns:
            Initialised `HyperLinear`.

        Raises:
            ValueError: If any of ``target_in``, ``target_out``,
                ``cond_dim``, or ``init_scale`` is non-positive.
        """
        if target_in <= 0 or target_out <= 0 or cond_dim <= 0:
            raise ValueError(
                "target_in, target_out, and cond_dim must all be positive; got "
                f"target_in={target_in}, target_out={target_out}, "
                f"cond_dim={cond_dim}."
            )
        if init_scale <= 0:
            raise ValueError(f"init_scale must be > 0; got {init_scale}.")
        flat_size = target_out * target_in + target_out
        gen = eqx.nn.Linear(cond_dim, flat_size, key=key)
        # Scale weights and zero the bias so the generated (W, b) are small at init.
        gen = eqx.tree_at(
            lambda m: m.weight,
            gen,
            gen.weight * init_scale,
        )
        gen = eqx.tree_at(
            lambda m: m.bias,
            gen,
            jnp.zeros_like(gen.bias),
        )
        return cls(
            num_features=target_out,
            cond_dim=cond_dim,
            generator=gen,
            target_in=target_in,
            target_out=target_out,
        )

    def _split_params(self, flat: Array) -> tuple[Array, Array]:
        """Split flat ``(out * in + out,)`` into ``W: (out, in)`` and ``b: (out,)``."""
        w_size = self.target_out * self.target_in
        flat_W, flat_b = flat[:w_size], flat[w_size:]
        W = einx.id(
            "(c c_in) -> c c_in", flat_W, c=self.target_out, c_in=self.target_in
        )
        return W, flat_b

    def __call__(
        self,
        x: Float[Array, " C_in"],
        z: Float[Array, " K"],
    ) -> Float[Array, " C_out"]:
        if x.shape[-1] != self.target_in:
            raise ValueError(
                f"x.shape[-1]={x.shape[-1]} does not match target_in={self.target_in}."
            )
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        flat = self.generator(z)
        W, b = self._split_params(flat)
        return W @ x + b


# ---------------------------------------------------------------------------
# Composite: any inner-network + per-layer conditioning
# ---------------------------------------------------------------------------
