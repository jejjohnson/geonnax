"""Conditioned implicit neural representations: `ConditionedINR` and `HyperSIREN`."""

from __future__ import annotations

import math

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src.conditioning._conditioners import (
    AbstractConditioner,
    ConditionedMode,
    HyperLinear,
)
from geonnax._src.fields._siren import SIREN, siren_W_limit


class ConditionedINR(eqx.Module):
    """Wrap an inner network's per-layer activations with conditioners.

    Given an ``inner`` network exposing a ``layers`` sequence (true for
    `geonnax.SIREN` and any module that holds a list of callables
    named ``layers``), `ConditionedINR` runs the inner forward and
    inserts a conditioner after each non-readout layer:

    ```text
    z_0 = layer_0(x)
    z_0 = cond_0(z_0, c)
    z_1 = layer_1(z_0)
    z_1 = cond_1(z_1, c)
    ...
    y   = layer_{L-1}(z_{L-2})        # readout, not conditioned
    ```

    The ``mode="input"`` shortcut applies a single head conditioner to
    ``x`` (concatenation for `ConcatConditioner`, FiLM-style
    modulation for `AffineModulation`, or input-generation for
    `HyperLinear`) *before* running ``inner`` — useful for inner
    networks that don't expose a ``layers`` sequence (e.g. plain
    ``eqx.nn.MLP`` instances).

    Conditioners must be ``AbstractConditioner`` instances whose
    ``num_features`` matches the corresponding ``inner`` layer's output
    width.

    Attributes:
        inner: Inner network with a ``layers`` attribute (for
            ``mode="feature"``) or any callable (for ``mode="input"``).
        conditioners: Per-layer conditioner list. Length equals
            ``len(inner.layers) - 1`` for ``"feature"`` (no readout
            conditioning) or 1 for ``"input"`` (a single
            ``ConcatConditioner``-style head).
        cond_dim: Context dimension shared by all conditioners.
        mode: ``"feature"`` for per-layer modulation;
            ``"input"`` for input-side concatenation.

    Examples:
        >>> import jax.random as jr, jax.numpy as jnp
        >>> from geonnax import SIREN
        >>> from geonnax.conditioning import AffineModulation, ConditionedINR
        >>> key = jr.key(0)
        >>> inner = SIREN.init(2, 32, 1, depth=4, key=key)
        >>> wrapped = ConditionedINR.init(
        ...     inner, conditioner_cls=AffineModulation, cond_dim=4, key=key
        ... )
        >>> y = wrapped(jnp.zeros(2), jnp.zeros(4))
        >>> y.shape
        (1,)
    """

    inner: eqx.Module
    conditioners: list[AbstractConditioner]
    cond_dim: int = eqx.field(static=True)
    mode: ConditionedMode = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        inner: eqx.Module,
        *,
        conditioner_cls: type[AbstractConditioner],
        cond_dim: int,
        key: PRNGKeyArray,
        mode: ConditionedMode = "feature",
        **conditioner_kwargs: object,
    ) -> ConditionedINR:
        """Build a `ConditionedINR` around ``inner``.

        Args:
            inner: Inner network. Must have ``layers: Sequence`` for
                ``mode="feature"``; any callable works for ``mode="input"``.
            conditioner_cls: One of `ConcatConditioner`,
                `AffineModulation`, or `HyperLinear`.
            cond_dim: Context dimension passed to each conditioner.
            key: PRNG key, split internally for each conditioner.
            mode: ``"feature"`` (per-layer modulation, default) or
                ``"input"`` (single input-side concatenation).
            **conditioner_kwargs: Extra kwargs forwarded to each
                ``conditioner_cls.init``.

        Returns:
            Initialised `ConditionedINR`.

        Raises:
            ValueError: If ``mode == "feature"`` and ``inner`` lacks a
                ``layers`` attribute, or if any layer is missing the
                ``out_features`` shape needed to size the conditioners.
        """
        if mode not in ("feature", "input"):
            raise ValueError(f"mode must be 'feature' or 'input'; got {mode!r}.")

        if mode == "input":
            keys = jr.split(key, 1)
            head = _build_conditioner(
                conditioner_cls,
                num_features=_inner_in_features(inner),
                cond_dim=cond_dim,
                key=keys[0],
                **conditioner_kwargs,
            )
            return cls(
                inner=inner,
                conditioners=[head],
                cond_dim=cond_dim,
                mode="input",
            )

        layers = getattr(inner, "layers", None)
        if layers is None:
            raise ValueError(
                "mode='feature' requires `inner` to expose a `layers` sequence "
                "(e.g. geonnax.SIREN). For inners without `layers`, use mode='input'."
            )
        if len(layers) < 2:
            raise ValueError(
                "mode='feature' needs at least two inner layers; got "
                f"{len(layers)}. Use mode='input' for shallow inners."
            )

        # One conditioner per non-readout layer (skip the last).
        n_cond = len(layers) - 1
        keys = jr.split(key, n_cond)
        conditioners: list[AbstractConditioner] = []
        for i, k in enumerate(keys):
            num_features = _layer_out_features(layers[i], i)
            conditioners.append(
                _build_conditioner(
                    conditioner_cls,
                    num_features=num_features,
                    cond_dim=cond_dim,
                    key=k,
                    **conditioner_kwargs,
                )
            )
        return cls(
            inner=inner,
            conditioners=conditioners,
            cond_dim=cond_dim,
            mode="feature",
        )

    def __call__(
        self,
        x: Float[Array, " D_in"],
        z: Float[Array, " K"],
    ) -> Float[Array, " D_out"]:
        if z.shape[-1] != self.cond_dim:
            raise ValueError(
                f"z.shape[-1]={z.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        if self.mode == "input":
            head = self.conditioners[0]
            x = head(x, z)
            return self.inner(x)  # ty: ignore[call-non-callable]

        # mode == "feature": run each non-readout inner layer, then condition.
        layers = self.inner.layers  # ty: ignore[unresolved-attribute]
        h = x
        for i, layer in enumerate(layers[:-1]):
            h = layer(h)
            h = self.conditioners[i](h, z)
        return layers[-1](h)


def _build_conditioner(
    cls: type[AbstractConditioner],
    *,
    num_features: int,
    cond_dim: int,
    key: PRNGKeyArray,
    **kwargs: object,
) -> AbstractConditioner:
    """Construct a conditioner, threading the key only for variants that need one."""
    if cls is HyperLinear:
        # HyperLinear needs (target_in, target_out, cond_dim).
        return HyperLinear.init(
            target_in=num_features,
            target_out=num_features,
            cond_dim=cond_dim,
            key=key,
            **kwargs,  # ty: ignore[invalid-argument-type]
        )
    return cls.init(  # ty: ignore[unresolved-attribute]
        num_features=num_features,
        cond_dim=cond_dim,
        key=key,
        **kwargs,
    )


def _layer_out_features(layer: object, index: int) -> int:
    """Best-effort extraction of a layer's output width."""
    for attr in ("out_features", "output_dim", "hidden_features"):
        v = getattr(layer, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    raise ValueError(
        f"Could not infer out_features for layer #{index} of type "
        f"{type(layer).__name__}. Expose an int `out_features` attribute."
    )


def _inner_in_features(inner: object) -> int:
    for attr in ("in_features", "input_dim"):
        v = getattr(inner, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    raise ValueError(
        "Could not infer in_features for the inner network. Expose an int "
        "`in_features` attribute or use mode='feature'."
    )


# ---------------------------------------------------------------------------
# Constructor sugar: NIF-style HyperSIREN
# ---------------------------------------------------------------------------


class GeneratedSiren(eqx.Module):
    """Wrapper around a SIREN whose layers consume generated weights.

    Built by `HyperSIREN`. The ``parameter_net`` runs once on ``mu``
    per forward call to produce the latent ``z``; ``z`` then drives every
    per-layer `HyperLinear`. Single-example forward: ``x: (D_in,)``,
    ``mu: (P,)`` → ``(D_out,)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import equinox as eqx
        >>> from geonnax.conditioning import HyperSIREN
        >>> pnet_key, build_key = jr.split(jr.PRNGKey(0))
        >>> pnet = eqx.nn.MLP(
        ...     in_size=3, out_size=4, width_size=8, depth=2, key=pnet_key
        ... )
        >>> net = HyperSIREN(
        ...     in_features=2, hidden_features=16, out_features=1, depth=3,
        ...     cond_dim=4, parameter_net=pnet, key=build_key,
        ... )
        >>> isinstance(net, GeneratedSiren)
        True
        >>> net(jnp.zeros(2), jnp.zeros(3)).shape  # (x, mu) -> (D_out,)
        (1,)
    """

    parameter_net: eqx.Module
    siren: SIREN
    hyper_layers: list[HyperLinear]
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __call__(
        self,
        x: Float[Array, " D_in"],
        mu: Float[Array, " P"],
    ) -> Float[Array, " D_out"]:
        z = self.parameter_net(mu)  # ty: ignore[call-non-callable]
        h = x
        for siren_layer, hyper in zip(
            self.siren.layers, self.hyper_layers, strict=True
        ):
            pre = hyper(h, z)
            if siren_layer.layer_type == "last":
                h = pre
            else:
                h = jnp.sin(siren_layer.omega * pre)
        return h


def HyperSIREN(
    in_features: int,
    hidden_features: int,
    out_features: int,
    *,
    depth: int,
    cond_dim: int,
    parameter_net: eqx.Module,
    key: PRNGKeyArray,
    first_omega: float = 30.0,
    hidden_omega: float = 30.0,
    c: float = 6.0,
    init_scale: float = 0.1,
) -> GeneratedSiren:
    """NIF-style ShapeNet/ParameterNet composite (Pan, Brunton, Kutz — JMLR 2023).

    Builds a SIREN shape-net of the requested topology, then constructs a
    parallel list of `HyperLinear` generators — one per SIREN layer
    — whose ``init_scale`` is calibrated per Sitzmann regime so the
    *expected magnitude* of each generated ``W`` matches the half-width
    of Sitzmann's `geonnax.fields.siren_W_limit` at init.
    Without this calibration the ShapeNet's pre-activation variance is
    wrong and training is unstable.

    The user-supplied ``parameter_net`` runs once on ``mu`` per forward
    call to produce the latent ``z``; ``z`` then drives every per-layer
    `HyperLinear`. ``parameter_net`` must be callable with signature
    ``(P,) -> (cond_dim,)``.

    Args:
        in_features: Coordinate dimension of the SIREN.
        hidden_features: Hidden width.
        out_features: Output dimension.
        depth: SIREN depth (must be ≥ 2).
        cond_dim: Latent dimension produced by ``parameter_net``.
        parameter_net: User-supplied callable ``(P,) -> (cond_dim,)``.
        key: PRNG key, split internally for the SIREN init and the hyper
            generators.
        first_omega: First-layer ``omega``.
        hidden_omega: Hidden-layer ``omega``.
        c: SIREN Theorem-1 constant.
        init_scale: Multiplicative factor applied on top of the per-regime
            calibration; default ``0.1`` matches NIF.

    Returns:
        A composite that takes ``(x, mu)`` and runs the NIF forward.

    Raises:
        ValueError: If ``depth < 2`` or any positive-only argument is
            non-positive.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import equinox as eqx
        >>> pnet_key, build_key = jr.split(jr.PRNGKey(0))
        >>> pnet = eqx.nn.MLP(
        ...     in_size=2, out_size=4, width_size=8, depth=2, key=pnet_key
        ... )
        >>> net = HyperSIREN(
        ...     in_features=3, hidden_features=8, out_features=2, depth=2,
        ...     cond_dim=4, parameter_net=pnet, key=build_key,
        ... )
        >>> net(jnp.zeros(3), jnp.zeros(2)).shape
        (2,)
    """
    if depth < 2:
        raise ValueError(f"depth must be >= 2 (first + last); got depth={depth}.")
    for name, v in {
        "in_features": in_features,
        "hidden_features": hidden_features,
        "out_features": out_features,
        "cond_dim": cond_dim,
        "first_omega": first_omega,
        "hidden_omega": hidden_omega,
        "c": c,
        "init_scale": init_scale,
    }.items():
        if v <= 0:
            raise ValueError(f"{name} must be > 0; got {v}.")

    siren_key, *hyper_keys = jr.split(key, 1 + depth)
    siren = SIREN.init(
        in_features,
        hidden_features,
        out_features,
        depth=depth,
        key=siren_key,
        first_omega=first_omega,
        hidden_omega=hidden_omega,
        c=c,
    )
    hyper_layers: list[HyperLinear] = []
    for i, layer in enumerate(siren.layers):
        layer_in = layer.in_features
        layer_out = layer.out_features
        # Calibrate so generated W magnitude ≈ Sitzmann's per-regime half-width.
        regime_limit = siren_W_limit(layer.layer_type, layer_in, layer.omega, c)
        per_layer_scale = init_scale * regime_limit / math.sqrt(max(cond_dim, 1))
        hyper_layers.append(
            HyperLinear.init(
                target_in=layer_in,
                target_out=layer_out,
                cond_dim=cond_dim,
                key=hyper_keys[i],
                init_scale=per_layer_scale,
            )
        )
    return GeneratedSiren(
        parameter_net=parameter_net,
        siren=siren,
        hyper_layers=hyper_layers,
        in_features=in_features,
        out_features=out_features,
        depth=depth,
    )
