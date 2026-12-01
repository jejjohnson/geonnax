"""Tests for `geonnax.layers.LocalConv`."""

from __future__ import annotations

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from geonnax.layers import LocalConv


KEY = jr.PRNGKey(0)


def _shared(layer: LocalConv, conv: eqx.nn.Conv) -> LocalConv:
    """`layer` with the kernel of `conv` copied to every location."""
    flat = conv.weight.reshape(conv.weight.shape[0], -1)
    weight = jnp.broadcast_to(
        flat.reshape(*flat.shape, *(1,) * (layer.weight.ndim - 2)), layer.weight.shape
    )
    return eqx.tree_at(lambda m: m.weight, layer, weight)


@pytest.mark.parametrize("nd", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("padding", ["SAME", "VALID"])
@pytest.mark.parametrize("stride", [1, 2])
def test_a_shared_kernel_equals_a_convolution(
    nd: int, padding: str, stride: int
) -> None:
    grid = (9, 8, 7)[:nd]
    layer = LocalConv.init(
        3, 4, grid, key=KEY, stride=stride, padding=padding, use_bias=False
    )
    conv = eqx.nn.Conv(
        nd, 3, 4, 3, stride=stride, padding=padding, use_bias=False, key=KEY
    )
    x = jr.normal(jr.PRNGKey(1), (3, *grid))
    expected = conv(x)
    actual = _shared(layer, conv)(x)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_matches_a_numpy_loop() -> None:
    layer = LocalConv.init(2, 3, (5, 6), key=KEY, kernel_size=3)
    x = np.asarray(jr.normal(jr.PRNGKey(1), (2, 5, 6)))
    weight = np.asarray(layer.weight).reshape(3, 2, 3, 3, 5, 6)
    padded = np.pad(x, [(0, 0), (1, 1), (1, 1)])
    expected = np.array(layer.bias)
    for o, c, i, j, di, dj in itertools.product(
        range(3), range(2), range(5), range(6), range(3), range(3)
    ):
        expected[o, i, j] += weight[o, c, di, dj, i, j] * padded[c, i + di, j + dj]
    np.testing.assert_allclose(layer(jnp.asarray(x)), expected, atol=1e-5)


def test_each_location_owns_its_kernel() -> None:
    layer = LocalConv.init(1, 1, (6,), key=KEY, use_bias=False)
    x = jnp.ones((1, 6))
    y = layer(x)
    # a constant input gives each location the sum of its own kernel
    weight = layer.weight[0]
    expected = (
        weight.sum(axis=0)
        - weight[0, 0] * (jnp.arange(6) == 0)
        - weight[2, -1] * (jnp.arange(6) == 5)
    )
    np.testing.assert_allclose(y[0], expected, atol=1e-6)


def test_the_parameter_count_grows_with_the_grid() -> None:
    small = LocalConv.init(2, 3, (4, 4), key=KEY, use_bias=False)
    large = LocalConv.init(2, 3, (8, 8), key=KEY, use_bias=False)
    assert large.weight.size == 4 * small.weight.size == 4 * 3 * 2 * 9 * 16


def test_a_wrong_grid_raises() -> None:
    layer = LocalConv.init(1, 1, (6, 6), key=KEY)
    with pytest.raises(ValueError, match="grid"):
        layer(jnp.ones((1, 6, 7)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"in_shape": (4, 4, 4, 4)}, "in_shape"),
        ({"in_shape": (4,), "padding": "CIRCULAR"}, "padding"),
        ({"in_shape": (4,), "kernel_size": 0}, "kernel_size"),
        ({"in_shape": (4, 4), "stride": (1, 1, 1)}, "stride"),
        ({"in_shape": (2,), "kernel_size": 3, "padding": "VALID"}, "larger"),
    ],
)
def test_bad_arguments_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LocalConv.init(1, 1, key=KEY, **kwargs)


@pytest.mark.integration
def test_jit_vmap_and_grad() -> None:
    layer = LocalConv.init(2, 3, (6, 5), key=KEY)
    x = jr.normal(jr.PRNGKey(1), (4, 2, 6, 5))
    batched = eqx.filter_jit(jax.vmap(layer))(x)
    np.testing.assert_allclose(batched, jnp.stack([layer(v) for v in x]), atol=1e-6)
    grads = eqx.filter_grad(lambda m: jax.vmap(m)(x).sum())(layer)
    assert all(jnp.isfinite(g).all() for g in jax.tree.leaves(grads))
