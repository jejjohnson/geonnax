"""Tests for `geonnax._src.conditioning._inr`: `ConditionedINR` and `HyperSIREN`."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from gauss_flows_maps.conditioning import AffineModulation, ConcatConditioner

from geonnax.conditioning import ConditionedINR, HyperSIREN
from geonnax.fields import SIREN, siren_W_limit


def test_conditioned_inr_context_is_positional_only():
    """`ConditionedINR.__call__(x, c, /)` rejects the context as a keyword."""
    inner_key, cond_key = jr.split(jr.key(0))
    inner = SIREN.init(2, 64, 1, depth=4, key=inner_key)
    field = ConditionedINR.init(
        inner, conditioner_cls=AffineModulation, cond_dim=4, key=cond_key
    )
    x = jnp.array([0.1, -0.3])
    context = jnp.zeros(4)
    assert field(x, context).shape == (1,)
    with pytest.raises(TypeError):
        field(x, c=context)
    with pytest.raises(TypeError):
        field(x, z=context)


@pytest.mark.parametrize("conditioner_cls", [AffineModulation, ConcatConditioner])
@pytest.mark.parametrize("mode", ["feature", "input"])
def test_conditioned_inr_starts_as_the_plain_field(conditioner_cls, mode: str):
    """At init the conditioners are the identity, so the field is the inner network.

    `AffineModulation` starts at `γ = 1`, `β = 0` and `ConcatConditioner` at
    `W = [I | 0]`, `b = 0`, for every context, so `y = inner(x)` exactly.
    """
    inner_key, cond_key, x_key, c_key = jr.split(jr.key(0), 4)
    inner = SIREN.init(2, 16, 1, depth=4, key=inner_key)
    field = ConditionedINR.init(
        inner,
        conditioner_cls=conditioner_cls,
        cond_dim=4,
        key=cond_key,
        mode=mode,
    )
    xs = jr.normal(x_key, (6, 2))
    codes = 5.0 * jr.normal(c_key, (6, 4))
    expected = jax.vmap(inner)(xs)
    assert jnp.allclose(jax.vmap(field)(xs, codes), expected, atol=1e-6)


def test_conditioned_inr_concat_default_init_depends_on_the_context():
    """`init="default"` reaches `ConcatConditioner` and starts it as a random map."""
    inner_key, cond_key = jr.split(jr.key(0))
    inner = SIREN.init(2, 16, 1, depth=4, key=inner_key)
    field = ConditionedINR.init(
        inner,
        conditioner_cls=ConcatConditioner,
        cond_dim=4,
        key=cond_key,
        init="default",
    )
    x = jnp.array([0.3, -0.2])
    assert not jnp.allclose(field(x, jnp.zeros(4)), inner(x), atol=1e-3)
    assert not jnp.allclose(field(x, jnp.zeros(4)), field(x, jnp.ones(4)), atol=1e-3)


def test_conditioned_inr_affine_readout_scale_depends_on_the_context():
    """A non-zero `readout_scale` reaches `AffineModulation` and breaks the identity."""
    inner_key, cond_key = jr.split(jr.key(0))
    inner = SIREN.init(2, 16, 1, depth=4, key=inner_key)
    field = ConditionedINR.init(
        inner,
        conditioner_cls=AffineModulation,
        cond_dim=4,
        key=cond_key,
        readout_scale=1.0,
    )
    x = jnp.array([0.3, -0.2])
    assert not jnp.allclose(field(x, jnp.zeros(4)), field(x, jnp.ones(4)), atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("cond_dim", [4, 16, 64])
def test_hyper_siren_generated_layers_start_at_siren_variance(cond_dim: int):
    """Each generated layer's weight std is `init_scale` times its SIREN layer's.

    A generated weight `W_ij = Σ_k G_(ij)k c_k` has variance `K v_G m₂` over codes
    `c ~ 𝒩(0, I)` and generators `G`, and `HyperLinear.init` sets `v_G` so that it
    equals `s² σ*²` with `σ* = a/√3`, the std of the SIREN layer's `U(−a, a)`
    initialisation (`a = siren_W_limit(...)`).

    The bound: the pooled variance over `B` builds of a layer with `R` generated
    weights is a mean of `B R` scaled `χ²_K / K` row norms (relative sd
    `√(2/(B R K))`) times the empirical second moment of the `256 B` codes
    (relative sd `√(2/(256 B K))`). For the smallest case (the readout, `R = 64`,
    `K = 4`, `B = 8`) the relative sd of the std is under 2 %, so 5 % is more than
    two and a half standard errors; every other case is tighter.
    """
    init_scale = 1.0
    n_builds = 8
    n_codes = 256
    keys = jr.split(jr.key(0), n_builds)
    # per layer, the squared generated weights pooled over builds and codes
    sum_sq: list[float] = []
    count: list[int] = []
    siren_std: list[float] = []
    for build_key in keys:
        pnet_key, net_key, code_key = jr.split(build_key, 3)
        pnet = eqx.nn.MLP(
            in_size=3, out_size=cond_dim, width_size=8, depth=1, key=pnet_key
        )
        net = HyperSIREN(
            in_features=2,
            hidden_features=64,
            out_features=1,
            depth=4,
            cond_dim=cond_dim,
            parameter_net=pnet,
            key=net_key,
            init_scale=init_scale,
        )
        # c: (256, K), standard normal codes fed straight to the generators
        codes = jr.normal(code_key, (n_codes, cond_dim))
        layers = zip(net.siren.layers, net.hyper_layers, strict=True)
        for i, (siren_layer, hyper) in enumerate(layers):
            n_weights = hyper.target_out * hyper.target_in
            # θ = g(c) for every code: (256, C_out·C_in + C_out); W comes first
            flat = jax.vmap(hyper.generator)(codes)
            generated = flat[:, :n_weights]
            # σ* = a/√3 for the SIREN layer's U(−a, a) initialisation
            limit = siren_W_limit(
                siren_layer.layer_type, hyper.target_in, siren_layer.omega, 6.0
            )
            if len(sum_sq) <= i:
                sum_sq.append(0.0)
                count.append(0)
                siren_std.append(limit / math.sqrt(3.0))
            sum_sq[i] += float(jnp.sum(generated**2))
            count[i] += generated.size
    for i, target in enumerate(siren_std):
        # the generated weights have mean zero, so the pooled std is √(Σ W² / n)
        ratio = math.sqrt(sum_sq[i] / count[i]) / target
        assert ratio == pytest.approx(init_scale, rel=0.05), (i, ratio)
