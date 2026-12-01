"""Tests for the convolutional recurrent cells in `geonnax.layers`."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from geonnax.layers import ConvGRUCell, ConvLSTMCell, ConvLSTMState, scan_cell


KEY = jr.PRNGKey(0)


def _dense(conv: eqx.nn.Conv) -> jnp.ndarray:
    """The `(out, in)` matrix of a `1×…×1` convolution."""
    return conv.weight.reshape(conv.weight.shape[0], conv.weight.shape[1])


@pytest.mark.parametrize("nd", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("peephole", [False, True])
def test_lstm_shapes(nd: int, peephole: bool) -> None:
    spatial = (6,) * nd
    cell = ConvLSTMCell.init(2, 5, nd, key=KEY, peephole=peephole)
    state = cell(jnp.ones((2, *spatial)), ConvLSTMState.zeros(5, spatial))
    assert state.hidden.shape == state.cell.shape == (5, *spatial)
    assert state.hidden.dtype == jnp.float32


@pytest.mark.parametrize("nd", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_gru_shapes(nd: int) -> None:
    spatial = (6,) * nd
    cell = ConvGRUCell.init(3, 4, nd, key=KEY)
    assert cell(jnp.ones((3, *spatial)), jnp.zeros((4, *spatial))).shape == (
        4,
        *spatial,
    )


def test_lstm_on_one_point_equals_the_dense_equinox_cell() -> None:
    cell = ConvLSTMCell.init(3, 4, 1, key=KEY, kernel_size=1)
    dense = eqx.nn.LSTMCell(3, 4, key=KEY)
    dense = eqx.tree_at(
        lambda d: (d.weight_ih, d.weight_hh, d.bias),
        dense,
        (_dense(cell.input_conv), _dense(cell.hidden_conv), cell.input_conv.bias[:, 0]),
    )
    x = jr.normal(jr.PRNGKey(1), (3,))
    h, c = jr.normal(jr.PRNGKey(2), (2, 4))
    state = cell(x[:, None], ConvLSTMState(hidden=h[:, None], cell=c[:, None]))
    h_dense, c_dense = dense(x, (h, c))
    np.testing.assert_allclose(state.hidden[:, 0], h_dense, atol=1e-6)
    np.testing.assert_allclose(state.cell[:, 0], c_dense, atol=1e-6)


def test_gru_on_one_point_equals_the_dense_equations() -> None:
    cell = ConvGRUCell.init(3, 4, 2, key=KEY, kernel_size=1)
    x = jr.normal(jr.PRNGKey(1), (3,))
    h = jr.normal(jr.PRNGKey(2), (4,))
    w_x, w_h, u = (
        _dense(c) for c in (cell.input_conv, cell.hidden_conv, cell.candidate_conv)
    )
    a = w_x @ x + cell.input_conv.bias[:, 0, 0]
    b = w_h @ h
    z = jax.nn.sigmoid(a[:4] + b[:4])
    r = jax.nn.sigmoid(a[4:8] + b[4:])
    n = jnp.tanh(a[8:] + u @ (r * h))
    expected = (1 - z) * h + z * n
    actual = cell(x[:, None, None], h[:, None, None])[:, 0, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_the_forget_bias_and_the_peepholes_start_where_promised() -> None:
    plain = ConvLSTMCell.init(2, 3, 1, key=KEY, forget_bias=0.0)
    biased = ConvLSTMCell.init(2, 3, 1, key=KEY, forget_bias=1.5, peephole=True)
    difference = biased.input_conv.bias - plain.input_conv.bias
    np.testing.assert_allclose(
        difference[:, 0], [0, 0, 0, 1.5, 1.5, 1.5, 0, 0, 0, 0, 0, 0], atol=1e-6
    )
    assert biased.peephole.shape == (3, 3, 1)
    assert not biased.peephole.any()
    assert plain.hidden_conv.bias is None


def test_translation_equivariance() -> None:
    cell = ConvLSTMCell.init(1, 2, 2, key=KEY)
    x = jnp.zeros((1, 12, 12)).at[:, 4:7, 5:8].set(jr.normal(KEY, (1, 3, 3)))
    state = ConvLSTMState.zeros(2, (12, 12))
    shifted = cell(jnp.roll(x, 1, axis=-1), state)
    expected = jnp.roll(cell(x, state).hidden, 1, axis=-1)
    np.testing.assert_allclose(shifted.hidden, expected, atol=1e-6)


def test_zero_input_and_state_stay_finite_and_bounded() -> None:
    cell = ConvLSTMCell.init(2, 3, 2, key=KEY, peephole=True)
    state = ConvLSTMState.zeros(3, (5, 5))
    for _ in range(4):
        new = cell(jnp.zeros((2, 5, 5)), state)
        assert jnp.isfinite(new.cell).all()
        assert (jnp.abs(new.cell) <= jnp.abs(state.cell) + 1.0 + 1e-6).all()
        state = new


@pytest.mark.parametrize("kernel_size", [0, 2])
def test_bad_kernel_raises(kernel_size: int) -> None:
    with pytest.raises(ValueError, match="kernel_size"):
        ConvLSTMCell.init(1, 2, 2, key=KEY, kernel_size=kernel_size)
    with pytest.raises(ValueError, match="kernel_size"):
        ConvGRUCell.init(1, 2, 2, key=KEY, kernel_size=kernel_size)


def test_bad_channels_and_dims_raise() -> None:
    with pytest.raises(ValueError, match="channel"):
        ConvGRUCell.init(0, 2, 2, key=KEY)
    with pytest.raises(ValueError, match="num_spatial_dims"):
        ConvLSTMCell.init(1, 2, 4, key=KEY)


def _loop(cell, inputs, state):
    hiddens = []
    for x in inputs:
        state = cell(x, state)
        hiddens.append(state.hidden if isinstance(state, ConvLSTMState) else state)
    return state, jnp.stack(hiddens)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_scan_jit_vmap_and_grad_agree_with_a_loop(kind: str) -> None:
    if kind == "lstm":
        cell = ConvLSTMCell.init(2, 3, 2, key=KEY)
        state = ConvLSTMState.zeros(3, (6, 6))
    else:
        cell = ConvGRUCell.init(2, 3, 2, key=KEY)
        state = jnp.zeros((3, 6, 6))
    inputs = jr.normal(jr.PRNGKey(3), (4, 2, 2, 6, 6))
    expected = jnp.stack([_loop(cell, xs, state)[1] for xs in inputs])
    run = eqx.filter_jit(jax.vmap(lambda xs: scan_cell(cell, xs, state)[1]))
    np.testing.assert_allclose(run(inputs), expected, atol=1e-5)
    grads = eqx.filter_grad(lambda c: scan_cell(c, inputs[0], state)[1].sum())(cell)
    loop_grads = eqx.filter_grad(lambda c: _loop(c, inputs[0], state)[1].sum())(cell)
    for g, h in zip(jax.tree.leaves(grads), jax.tree.leaves(loop_grads), strict=True):
        assert jnp.isfinite(g).all()
        np.testing.assert_allclose(g, h, atol=1e-4, rtol=1e-4)
