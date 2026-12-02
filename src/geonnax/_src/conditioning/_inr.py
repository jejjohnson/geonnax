"""Conditioned implicit neural representations: `ConditionedINR` and `HyperSIREN`."""

from __future__ import annotations

import math
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from gauss_flows_maps.conditioning import AbstractConditioner, HyperLinear
from jaxtyping import Array, Float, PRNGKeyArray

from geonnax._src.fields._siren import SIREN, siren_W_limit


ConditionedMode = Literal["input", "feature"]


class ConditionedINR(eqx.Module):
    """Wrap an inner network's per-layer activations with conditioners.

    Given an `inner` network that exposes a `layers` sequence, as `SIREN` does, the
    module runs the inner forward pass and inserts a conditioner after each layer
    except the readout. The conditioners are those of `gauss_flows_maps.conditioning`.

    Algorithm:
        For `mode="feature"` (the default):

        1. Set `h ← x`.
        2. For each non-readout layer `ℓ`, set `h ← layer_ℓ(h)`, then `h ← g_ℓ(h, c)`.
        3. Return the readout `y = layer_L(h)`, which is not conditioned.

        For `mode="input"`, which suits inner networks with no `layers` sequence:

        1. Set `x ← g(x, c)` with a single head conditioner.
        2. Return `y = inner(x)`.

    Initialisation:
        `AffineModulation` and `ConcatConditioner` start as the identity in `h` for
        every context `c` (the default `init="identity"` of `ConcatConditioner`), so
        the wrapped field starts as the plain inner network, `y = inner(x)`, and
        training moves it away from it. Pass `init="default"` to `ConcatConditioner`
        or a non-zero `readout_scale` to `AffineModulation`, through
        `conditioner_kwargs`, to start from a context-dependent field. `HyperLinear`
        is not an identity: it generates the weights.

    Args:
        inner: Inner network with a `layers` attribute for `mode="feature"`, or any
            callable for `mode="input"`.
        conditioners: Per-layer conditioners, one for each non-readout layer in
            `"feature"` mode, or a single head conditioner in `"input"` mode.
        cond_dim: Context dimension `K`, shared by all conditioners.
        mode: `"feature"` for per-layer modulation, or `"input"` for input-side
            conditioning.

    Examples:
        Typical case, a four-layer `SIREN` with `AffineModulation` after each
        hidden layer:

        >>> import jax.random as jr, jax.numpy as jnp
        >>> from geonnax import SIREN
        >>> from gauss_flows_maps.conditioning import AffineModulation
        >>> from geonnax.conditioning import ConditionedINR
        >>> key = jr.key(0)
        >>> inner = SIREN.init(2, 32, 1, depth=4, key=key)
        >>> wrapped = ConditionedINR.init(
        ...     inner, conditioner_cls=AffineModulation, cond_dim=4, key=key
        ... )
        >>> y = wrapped(jnp.zeros(2), jnp.zeros(4))
        >>> y.shape
        (1,)

        The conditioners start as the identity, so at init the field is the plain
        `SIREN` for every context:

        >>> x, c = jnp.array([0.3, -0.2]), jnp.arange(4.0)
        >>> bool(jnp.allclose(wrapped(x, c), inner(x)))
        True

        Input-side conditioning, with one head conditioner on `x`:

        >>> head = ConditionedINR.init(
        ...     inner, conditioner_cls=AffineModulation, cond_dim=4, key=key,
        ...     mode="input",
        ... )
        >>> head(jnp.zeros(2), jnp.zeros(4)).shape
        (1,)

        Composition with `vmap` over a batch of pairs `(x, c)`:

        >>> import jax
        >>> jax.vmap(wrapped)(jnp.zeros((5, 2)), jnp.zeros((5, 4))).shape
        (5, 1)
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
        """Build a `ConditionedINR` around `inner`.

        Args:
            inner: Inner network. It must have a `layers` sequence for
                `mode="feature"`, and can be any callable for `mode="input"`.
            conditioner_cls: One of the classes of `gauss_flows_maps.conditioning`:
                `ConcatConditioner`, `AffineModulation` or `HyperLinear`.
            cond_dim: Context dimension `K`, passed to each conditioner.
            key: PRNG key, split once for each conditioner.
            mode: `"feature"` for per-layer modulation (the default), or `"input"`
                for a single input-side conditioner.
            **conditioner_kwargs: Extra keyword arguments forwarded to each
                `conditioner_cls.init`.

        Returns:
            Initialised `ConditionedINR`.

        Raises:
            ValueError: If `mode` is unknown, if `mode="feature"` and `inner` has no
                `layers` attribute or fewer than two layers, or if a layer or the
                inner network lacks an integer width attribute that sizes the
                conditioners.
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

        # the readout layer is not conditioned, so there is one fewer conditioner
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
        c: Float[Array, " K"],
        /,
    ) -> Float[Array, " D_out"]:
        """Run the inner network with the conditioners applied to the context `c`.

        Both arguments are positional-only.

        Args:
            x: Input vector `x ∈ ℝ^(D_in)`.
            c: Context vector `c ∈ ℝ^K`.

        Returns:
            Output vector `y ∈ ℝ^(D_out)`.

        Raises:
            ValueError: If `c` does not match `cond_dim`.
        """
        if c.shape[-1] != self.cond_dim:
            raise ValueError(
                f"c.shape[-1]={c.shape[-1]} does not match cond_dim={self.cond_dim}."
            )
        if self.mode == "input":
            head = self.conditioners[0]
            # x ← g(x, c)
            x = head(x, c)
            # y = inner(x)
            return self.inner(x)  # ty: ignore[call-non-callable]

        # --- feature mode: run each non-readout layer, then condition it ---
        layers = self.inner.layers  # ty: ignore[unresolved-attribute]
        h = x
        for i, layer in enumerate(layers[:-1]):
            # h ← layer_i(h)
            h = layer(h)
            # h ← g_i(h, c)
            h = self.conditioners[i](h, c)
        # y = layer_L(h), the readout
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
        # HyperLinear needs (target_in, target_out, cond_dim)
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
    """Read a layer's output width from its first integer width attribute."""
    for attr in ("out_features", "output_dim", "hidden_features"):
        v = getattr(layer, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    raise ValueError(
        f"Could not infer out_features for layer #{index} of type "
        f"{type(layer).__name__}. Expose an int `out_features` attribute."
    )


def _inner_in_features(inner: object) -> int:
    """Read the inner network's input width from its first integer width attribute."""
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

    Built by `HyperSIREN`. The `parameter_net` runs once on `μ` per call to produce
    the latent code `z`, and `z` then drives every per-layer `HyperLinear`. The
    single-example forward maps `x ∈ ℝ^(D_in)` and `μ ∈ ℝ^P` to `ℝ^(D_out)`.

    Args:
        parameter_net: Callable `ℝ^P → ℝ^K` that produces the latent code `z`.
        siren: The `SIREN` whose layer topology and `ω` values are used.
        hyper_layers: One `HyperLinear` per `SIREN` layer, which generates its `W`
            and `b` from `z`.
        in_features: Coordinate dimension `D_in`.
        out_features: Output dimension `D_out`.
        depth: Number of layers `L` of the `SIREN`.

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

        Composition with `vmap` over a batch of pairs `(x, μ)`:

        >>> import jax
        >>> jax.vmap(net)(jnp.zeros((5, 2)), jnp.zeros((5, 3))).shape
        (5, 1)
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
        """Run the generated-weight SIREN forward pass.

        Args:
            x: Coordinate vector `x ∈ ℝ^(D_in)`.
            mu: Parameter vector `μ ∈ ℝ^P` for the parameter network.

        Returns:
            Output vector `y ∈ ℝ^(D_out)`.
        """
        # z = P(μ)
        z = self.parameter_net(mu)  # ty: ignore[call-non-callable]
        h = x
        for siren_layer, hyper in zip(
            self.siren.layers, self.hyper_layers, strict=True
        ):
            # pre = W(z) h + b(z)
            pre = hyper(h, z)
            if siren_layer.layer_type == "last":
                # readout, no activation
                h = pre
            else:
                # h = sin(ω pre)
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
    init_scale: float = 1.0,
) -> GeneratedSiren:
    """Build the NIF-style ShapeNet and ParameterNet composite.

    The composite generates the weights of a SIREN from a latent code,
    `z = P(μ)`, with each hidden layer `h_ℓ = sin(ω_ℓ (W_ℓ(z) h_{ℓ-1} + b_ℓ(z)))`.
    It builds a SIREN of the requested topology, then one `HyperLinear` generator per
    layer (from `gauss_flows_maps.conditioning`). Each generator starts at its SIREN
    layer's initial variance (hyperfan initialisation): Sitzmann's layer draws
    `W ~ U(−a, a)` with `a = siren_W_limit(...)`, whose standard deviation is
    `σ* = a/√3`, and the generator is passed `target_std = σ*`, so that, averaged
    over codes with `𝔼[z_k²] = 1`, the generated `W` has standard deviation
    `s σ*` for every `K`. Without this calibration the ShapeNet's pre-activation
    variance is wrong and training is unstable.

    Algorithm:
        1. Compute the latent code `z = P(μ)` once per call.
        2. For each layer `ℓ`, with `h₀ = x`, form `pre_ℓ = W_ℓ(z) h_{ℓ-1} + b_ℓ(z)`.
        3. Set `h_ℓ = sin(ω_ℓ pre_ℓ)` for hidden layers, and `h_L = pre_L` for the
           readout.

    Args:
        in_features: Coordinate dimension `D_in` of the SIREN.
        hidden_features: Hidden width.
        out_features: Output dimension `D_out`.
        depth: SIREN depth `L`, which must be at least two.
        cond_dim: Latent dimension `K` that `parameter_net` produces.
        parameter_net: Callable `ℝ^P → ℝ^K`, supplied by the user.
        key: PRNG key, split internally for the SIREN and the hyper generators.
        first_omega: First-layer frequency `ω_1`.
        hidden_omega: Hidden-layer frequency `ω_ℓ`.
        c: SIREN Theorem-1 constant.
        init_scale: Factor `s` on the generated weights' standard deviation. The
            default `1` starts every generated layer at its SIREN layer's
            initial variance.

    Returns:
        A composite that takes `(x, μ)` and runs the NIF forward pass.

    Raises:
        ValueError: If `depth < 2` or any positive-only argument is non-positive.

    References:
        Pan, Brunton and Kutz (2023). Neural implicit flow. JMLR.
        Sitzmann, V., et al. (2020). Implicit neural representations with periodic
        activation functions. NeurIPS.
        Chang, O., Flokas, L. and Lipson, H. (2020). Principled weight
        initialization for hypernetworks. ICLR.

    Examples:
        Typical case, a two-layer network from three inputs to two outputs:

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

        Edge case, a depth below two is rejected:

        >>> HyperSIREN(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     in_features=3, hidden_features=8, out_features=2, depth=1,
        ...     cond_dim=4, parameter_net=pnet, key=build_key,
        ... )
        Traceback (most recent call last):
        ValueError: depth must be >= 2 (first + last); got depth=1.

        Composition with `vmap` over a batch of pairs `(x, μ)`:

        >>> import jax
        >>> jax.vmap(net)(jnp.zeros((5, 3)), jnp.zeros((5, 2))).shape
        (5, 2)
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

    # one key for the SIREN, one for each hyper generator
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
        # a = Sitzmann's per-regime half-width of W
        regime_limit = siren_W_limit(layer.layer_type, layer_in, layer.omega, c)
        # σ* = a/√3, the standard deviation of U(−a, a)
        target_std = regime_limit / math.sqrt(3.0)
        hyper_layers.append(
            HyperLinear.init(
                target_in=layer_in,
                target_out=layer_out,
                cond_dim=cond_dim,
                key=hyper_keys[i],
                target_std=target_std,
                init_scale=init_scale,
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
