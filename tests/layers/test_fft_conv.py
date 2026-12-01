"""Tests for `geonnax.layers.FFTConv`."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from geonnax.layers import FFTConv


KEY = jr.PRNGKey(0)


def _pair(nd: int, kernel: int, periodic: bool) -> tuple[eqx.nn.Conv, FFTConv]:
    """An `equinox.nn.Conv` and the `FFTConv` with its weights."""
    padding = "VALID" if periodic else "SAME"
    conv = eqx.nn.Conv(nd, 3, 4, kernel, padding=padding, key=KEY)
    bias = conv.bias.reshape(-1)
    return conv, FFTConv(weight=conv.weight, bias=bias, periodic=(periodic,) * nd)


@pytest.mark.parametrize("nd", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("kernel", [1, 3, 5])
def test_zero_padded_equals_same_convolution(nd: int, kernel: int) -> None:
    conv, fft = _pair(nd, kernel, periodic=False)
    x = jr.normal(jr.PRNGKey(1), (3, *(9, 8, 7)[:nd]))
    np.testing.assert_allclose(fft(x), conv(x), atol=1e-5)


@pytest.mark.parametrize("nd", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_periodic_equals_the_wrap_padded_convolution(nd: int) -> None:
    conv, fft = _pair(nd, 3, periodic=True)
    x = jr.normal(jr.PRNGKey(1), (3, *(9, 8, 7)[:nd]))
    padded = jnp.pad(x, [(0, 0)] + [(1, 1)] * nd, mode="wrap")
    np.testing.assert_allclose(fft(x), conv(padded), atol=1e-5)


def test_mixed_axes_on_a_lat_lon_grid() -> None:
    conv = eqx.nn.Conv(2, 3, 4, (5, 7), padding="VALID", key=KEY)
    fft = FFTConv(
        weight=conv.weight, bias=conv.bias.reshape(-1), periodic=(False, True)
    )
    x = jr.normal(jr.PRNGKey(1), (3, 10, 12))
    padded = jnp.pad(x, [(0, 0), (2, 2), (0, 0)])
    padded = jnp.pad(padded, [(0, 0), (0, 0), (3, 3)], mode="wrap")
    np.testing.assert_allclose(fft(x), conv(padded), atol=1e-5)


def test_a_delta_kernel_returns_the_input() -> None:
    weight = jnp.zeros((2, 2, 5, 5)).at[0, 0, 2, 2].set(1.0).at[1, 1, 2, 2].set(1.0)
    layer = FFTConv(weight=weight, bias=None, periodic=(False, True))
    x = jr.normal(KEY, (2, 11, 13))
    np.testing.assert_allclose(layer(x), x, atol=1e-6)


def test_float64_input_stays_float64() -> None:
    jax.config.update("jax_enable_x64", True)
    try:
        layer = FFTConv.init(1, 1, 3, 1, key=KEY)
        x = jnp.ones((1, 8), dtype=jnp.float64)
        assert layer(x).dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kernel_size": 4, "num_spatial_dims": 1}, "kernel_size"),
        ({"kernel_size": 3, "num_spatial_dims": 4}, "num_spatial_dims"),
        ({"kernel_size": (3, 3), "num_spatial_dims": 1}, "kernel_size"),
    ],
)
def test_bad_arguments_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FFTConv.init(1, 1, key=KEY, **kwargs)


def test_bad_calls_raise() -> None:
    layer = FFTConv.init(1, 1, 5, 1, key=KEY, periodic=True)
    with pytest.raises(ValueError, match="periodic"):
        layer(jnp.ones((1, 3)))
    with pytest.raises(ValueError, match="spatial axes"):
        layer(jnp.ones((1, 8, 8)))
    with pytest.raises(ValueError, match="periodic"):
        FFTConv(weight=jnp.ones((1, 1, 3)), bias=None, periodic=(True, False))


@pytest.mark.integration
def test_jit_vmap_and_grad_match_the_direct_convolution() -> None:
    conv, fft = _pair(2, 5, periodic=False)
    x = jr.normal(jr.PRNGKey(1), (4, 3, 12, 10))
    batched = eqx.filter_jit(jax.vmap(fft))(x)
    np.testing.assert_allclose(batched, jax.vmap(conv)(x), atol=1e-5)
    fft_grad = eqx.filter_grad(lambda m: (jax.vmap(m)(x) ** 2).sum())(fft)
    conv_grad = eqx.filter_grad(lambda m: (jax.vmap(m)(x) ** 2).sum())(conv)
    np.testing.assert_allclose(fft_grad.weight, conv_grad.weight, rtol=1e-4, atol=1e-4)
