"""Convolutional recurrent cells (ConvLSTM, ConvGRU) and a scan over time.

Each cell replaces the dense matrix products of an LSTM or a GRU by
"same"-padded convolutions over the spatial axes, so the hidden state is a
field `(C_h, *spatial)` and the update is local and translation-equivariant.
"""

from __future__ import annotations

from typing import cast

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def _check_cell_args(
    in_channels: int, hidden_channels: int, num_spatial_dims: int, kernel_size: int
) -> None:
    """Raise `ValueError` unless the channels are positive and the kernel is odd."""
    if in_channels < 1 or hidden_channels < 1:
        msg = (
            "channel counts must be positive, got "
            f"in_channels={in_channels}, hidden_channels={hidden_channels}"
        )
        raise ValueError(msg)
    if num_spatial_dims not in (1, 2, 3):
        msg = f"num_spatial_dims must be 1, 2 or 3, got {num_spatial_dims}"
        raise ValueError(msg)
    if kernel_size < 1 or kernel_size % 2 == 0:
        msg = f"kernel_size must be a positive odd integer, got {kernel_size}"
        raise ValueError(msg)


def _same_conv(
    num_spatial_dims: int,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    *,
    use_bias: bool,
    key: Array,
) -> eqx.nn.Conv:
    """A stride-1 convolution with "same" padding, so the grid keeps its shape."""
    return eqx.nn.Conv(
        num_spatial_dims=num_spatial_dims,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        padding="SAME",
        use_bias=use_bias,
        key=key,
    )


class ConvLSTMState(eqx.Module):
    """The state of a `ConvLSTMCell`: the hidden field h and the cell field c.

    Args:
        hidden: The hidden field h ∈ ℝ^(C_h×*spatial), the output of the cell.
        cell: The cell field c ∈ ℝ^(C_h×*spatial), the memory.

    Examples:
        >>> from geonnax.layers import ConvLSTMState
        >>> state = ConvLSTMState.zeros(4, (8, 8))
        >>> state.hidden.shape, state.cell.shape
        ((4, 8, 8), (4, 8, 8))

        A one-dimensional state in float16:

        >>> import jax.numpy as jnp
        >>> ConvLSTMState.zeros(2, (5,), dtype=jnp.float16).cell.dtype
        dtype('float16')
    """

    hidden: Float[Array, "C_h *spatial"]
    cell: Float[Array, "C_h *spatial"]

    @classmethod
    def zeros(
        cls,
        hidden_channels: int,
        spatial: tuple[int, ...],
        dtype: jnp.dtype = jnp.float32,
    ) -> ConvLSTMState:
        """The zero state, h = c = 0.

        Args:
            hidden_channels: The hidden channels C_h.
            spatial: The grid shape.
            dtype: The dtype of both fields.

        Returns:
            A `ConvLSTMState` of zeros, shape `(C_h, *spatial)` each.
        """
        shape = (hidden_channels, *spatial)
        return cls(hidden=jnp.zeros(shape, dtype), cell=jnp.zeros(shape, dtype))


class ConvLSTMCell(eqx.Module):
    """A convolutional LSTM cell: one step of the LSTM with convolutions.

        [a_i; a_f; a_g; a_o] = W_x ∗ xₜ + W_h ∗ hₜ₋₁ + b
        i = σ(a_i + w_i ⊙ cₜ₋₁),   f = σ(a_f + w_f ⊙ cₜ₋₁)
        cₜ = f ⊙ cₜ₋₁ + i ⊙ tanh(a_g)
        o = σ(a_o + w_o ⊙ cₜ),     hₜ = o ⊙ tanh(cₜ)

    with ∗ a "same"-padded convolution over the spatial axes, ⊙ the
    elementwise product and σ the logistic sigmoid. The peephole terms w ⊙ c
    are present only when the cell is built with `peephole=True`. The gates
    are stacked in the order (i, f, g, o) on the output channels of both
    convolutions, and only `input_conv` carries the bias b. With a `1×1`
    kernel each grid point is an independent dense LSTM, `equinox.nn.LSTMCell`.
    The cell takes one example; batch it with `jax.vmap`.

    Args:
        input_conv: The input convolution W_x, C_in → 4 C_h, with the bias b.
        hidden_conv: The hidden convolution W_h, C_h → 4 C_h, without bias.
        peephole: The peephole weights (w_i, w_f, w_o), one per channel,
            shape `(3, C_h, 1, …, 1)`, or `None` without peepholes.
        hidden_channels: The hidden channels C_h.
        num_spatial_dims: The number of spatial axes, 1 to 3.

    Examples:
        One step on a two-channel 2-D field:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import ConvLSTMCell, ConvLSTMState
        >>> cell = ConvLSTMCell.init(2, 8, 2, key=jr.PRNGKey(0))
        >>> state = cell(jnp.ones((2, 16, 16)), ConvLSTMState.zeros(8, (16, 16)))
        >>> state.hidden.shape
        (8, 16, 16)

        A 1-D cell with peepholes and a 5-cell kernel:

        >>> cell_1d = ConvLSTMCell.init(
        ...     1, 4, 1, key=jr.PRNGKey(1), kernel_size=5, peephole=True)
        >>> cell_1d(jnp.ones((1, 12)), ConvLSTMState.zeros(4, (12,))).cell.shape
        (4, 12)

        Over a sequence with `scan_cell`, batched with `vmap`:

        >>> import jax
        >>> from geonnax.layers import scan_cell
        >>> frames = jnp.ones((3, 5, 2, 16, 16))
        >>> run = lambda xs: scan_cell(cell, xs, ConvLSTMState.zeros(8, (16, 16)))
        >>> jax.vmap(run)(frames)[1].shape
        (3, 5, 8, 16, 16)

    References:
        Shi, X. et al. (2015), "Convolutional LSTM network: a machine learning
        approach for precipitation nowcasting", NeurIPS, arXiv:1506.04214.
    """

    input_conv: eqx.nn.Conv
    hidden_conv: eqx.nn.Conv
    peephole: Float[Array, "3 C_h *ones"] | None
    hidden_channels: int = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        hidden_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        kernel_size: int = 3,
        peephole: bool = False,
        forget_bias: float = 1.0,
    ) -> ConvLSTMCell:
        """Build a ConvLSTM cell with Equinox's default convolution weights.

        The forget slice of the bias starts at `forget_bias`, so the cell
        keeps its memory at the start of training; the peepholes start at 0.

        Args:
            in_channels: The input channels C_in.
            hidden_channels: The hidden channels C_h.
            num_spatial_dims: The number of spatial axes, 1 to 3.
            key: PRNG key for the two convolutions.
            kernel_size: The odd side of the square kernel.
            peephole: Whether to add the peephole terms w ⊙ c.
            forget_bias: The initial bias of the forget gate f.

        Returns:
            A `ConvLSTMCell`.

        Raises:
            ValueError: If a channel count is not positive, `num_spatial_dims`
                is not 1 to 3, or `kernel_size` is not a positive odd integer.
        """
        _check_cell_args(in_channels, hidden_channels, num_spatial_dims, kernel_size)
        input_key, hidden_key = jax.random.split(key)
        gates = 4 * hidden_channels
        input_conv = _same_conv(
            num_spatial_dims,
            in_channels,
            gates,
            kernel_size,
            use_bias=True,
            key=input_key,
        )
        hidden_conv = _same_conv(
            num_spatial_dims,
            hidden_channels,
            gates,
            kernel_size,
            use_bias=False,
            key=hidden_key,
        )
        # b_f ← b_f + forget_bias, the second of the (i, f, g, o) slices
        forget = slice(hidden_channels, 2 * hidden_channels)
        bias = cast(Array, input_conv.bias).at[forget].add(forget_bias)
        input_conv = eqx.tree_at(lambda conv: conv.bias, input_conv, bias)
        weights = None
        if peephole:
            weights = jnp.zeros((3, hidden_channels) + (1,) * num_spatial_dims)
        return cls(
            input_conv=input_conv,
            hidden_conv=hidden_conv,
            peephole=weights,
            hidden_channels=hidden_channels,
            num_spatial_dims=num_spatial_dims,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"], state: ConvLSTMState
    ) -> ConvLSTMState:
        """One step, (xₜ, hₜ₋₁, cₜ₋₁) ↦ (hₜ, cₜ).

        Args:
            x: The input field xₜ ∈ ℝ^(C_in×*spatial).
            state: The previous state (hₜ₋₁, cₜ₋₁).

        Returns:
            The new state (hₜ, cₜ).
        """
        previous = state.cell
        # [a_i; a_f; a_g; a_o] = W_x ∗ xₜ + W_h ∗ hₜ₋₁ + b
        stacked = self.input_conv(x) + self.hidden_conv(state.hidden)
        gates = einx.id("(gate c) ... -> gate c ...", stacked, gate=4)
        a_i, a_f, a_g, a_o = gates[0], gates[1], gates[2], gates[3]
        if self.peephole is not None:
            # a_i ← a_i + w_i ⊙ cₜ₋₁, a_f ← a_f + w_f ⊙ cₜ₋₁
            a_i = a_i + self.peephole[0] * previous
            a_f = a_f + self.peephole[1] * previous
        input_gate = jax.nn.sigmoid(a_i)
        forget_gate = jax.nn.sigmoid(a_f)
        # cₜ = f ⊙ cₜ₋₁ + i ⊙ tanh(a_g)
        cell = forget_gate * previous + input_gate * jnp.tanh(a_g)
        if self.peephole is not None:
            # a_o ← a_o + w_o ⊙ cₜ
            a_o = a_o + self.peephole[2] * cell
        output_gate = jax.nn.sigmoid(a_o)
        # hₜ = o ⊙ tanh(cₜ)
        hidden = output_gate * jnp.tanh(cell)
        return ConvLSTMState(hidden=hidden, cell=cell)


class ConvGRUCell(eqx.Module):
    """A convolutional GRU cell: one step of the GRU with convolutions.

        [a_z; a_r; a_n] = W_x ∗ xₜ + b,   [b_z; b_r] = W_h ∗ hₜ₋₁
        z = σ(a_z + b_z),   r = σ(a_r + b_r)
        n = tanh(a_n + U ∗ (r ⊙ hₜ₋₁))
        hₜ = (1 − z) ⊙ hₜ₋₁ + z ⊙ n

    with ∗ a "same"-padded convolution over the spatial axes. The reset gate
    acts on the hidden field before the candidate convolution U, as in Cho et
    al. (2014) and Ballas et al. (2015); `equinox.nn.GRUCell` applies it after
    the matrix product instead and swaps z and 1 − z, so the two differ. The
    gates are stacked in the order (z, r, n) and only `input_conv` carries the
    bias. The cell takes one example; batch it with `jax.vmap`.

    Args:
        input_conv: The input convolution W_x, C_in → 3 C_h, with the bias b.
        hidden_conv: The gate convolution W_h, C_h → 2 C_h, without bias.
        candidate_conv: The candidate convolution U, C_h → C_h, applied to
            r ⊙ hₜ₋₁, without bias.
        hidden_channels: The hidden channels C_h.
        num_spatial_dims: The number of spatial axes, 1 to 3.

    Examples:
        One step on a 2-D field:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import ConvGRUCell
        >>> cell = ConvGRUCell.init(3, 6, 2, key=jr.PRNGKey(0))
        >>> cell(jnp.ones((3, 10, 10)), jnp.zeros((6, 10, 10))).shape
        (6, 10, 10)

        A 3-D cell with a `1×1×1` kernel, a dense GRU at every grid point:

        >>> cell_3d = ConvGRUCell.init(1, 2, 3, key=jr.PRNGKey(1), kernel_size=1)
        >>> cell_3d(jnp.ones((1, 4, 4, 4)), jnp.zeros((2, 4, 4, 4))).shape
        (2, 4, 4, 4)

        The gradient of the last hidden field over a sequence:

        >>> import jax
        >>> from geonnax.layers import scan_cell
        >>> loss = lambda xs: scan_cell(cell, xs, jnp.zeros((6, 10, 10)))[0].sum()
        >>> jax.grad(loss)(jnp.ones((4, 3, 10, 10))).shape
        (4, 3, 10, 10)

    References:
        Ballas, N. et al. (2015), "Delving deeper into convolutional networks
        for learning video representations", arXiv:1511.06432.
        Cho, K. et al. (2014), "Learning phrase representations using RNN
        encoder-decoder for statistical machine translation", EMNLP.
    """

    input_conv: eqx.nn.Conv
    hidden_conv: eqx.nn.Conv
    candidate_conv: eqx.nn.Conv
    hidden_channels: int = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        hidden_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        kernel_size: int = 3,
    ) -> ConvGRUCell:
        """Build a ConvGRU cell with Equinox's default convolution weights.

        Args:
            in_channels: The input channels C_in.
            hidden_channels: The hidden channels C_h.
            num_spatial_dims: The number of spatial axes, 1 to 3.
            key: PRNG key for the three convolutions.
            kernel_size: The odd side of the square kernel.

        Returns:
            A `ConvGRUCell`.

        Raises:
            ValueError: If a channel count is not positive, `num_spatial_dims`
                is not 1 to 3, or `kernel_size` is not a positive odd integer.
        """
        _check_cell_args(in_channels, hidden_channels, num_spatial_dims, kernel_size)
        input_key, hidden_key, candidate_key = jax.random.split(key, 3)
        input_conv = _same_conv(
            num_spatial_dims,
            in_channels,
            3 * hidden_channels,
            kernel_size,
            use_bias=True,
            key=input_key,
        )
        hidden_conv = _same_conv(
            num_spatial_dims,
            hidden_channels,
            2 * hidden_channels,
            kernel_size,
            use_bias=False,
            key=hidden_key,
        )
        candidate_conv = _same_conv(
            num_spatial_dims,
            hidden_channels,
            hidden_channels,
            kernel_size,
            use_bias=False,
            key=candidate_key,
        )
        return cls(
            input_conv=input_conv,
            hidden_conv=hidden_conv,
            candidate_conv=candidate_conv,
            hidden_channels=hidden_channels,
            num_spatial_dims=num_spatial_dims,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"], hidden: Float[Array, "C_h *spatial"]
    ) -> Float[Array, "C_h *spatial"]:
        """One step, (xₜ, hₜ₋₁) ↦ hₜ.

        Args:
            x: The input field xₜ ∈ ℝ^(C_in×*spatial).
            hidden: The previous hidden field hₜ₋₁ ∈ ℝ^(C_h×*spatial).

        Returns:
            The new hidden field hₜ.
        """
        # [a_z; a_r; a_n] = W_x ∗ xₜ + b
        inputs = einx.id("(gate c) ... -> gate c ...", self.input_conv(x), gate=3)
        # [b_z; b_r] = W_h ∗ hₜ₋₁
        recurrent = einx.id(
            "(gate c) ... -> gate c ...", self.hidden_conv(hidden), gate=2
        )
        update = jax.nn.sigmoid(inputs[0] + recurrent[0])
        reset = jax.nn.sigmoid(inputs[1] + recurrent[1])
        # n = tanh(a_n + U ∗ (r ⊙ hₜ₋₁))
        candidate = jnp.tanh(inputs[2] + self.candidate_conv(reset * hidden))
        # hₜ = (1 − z) ⊙ hₜ₋₁ + z ⊙ n
        return (1.0 - update) * hidden + update * candidate


def scan_cell(
    cell: ConvLSTMCell | ConvGRUCell,
    inputs: Float[Array, "time C_in *spatial"],
    state: ConvLSTMState | Float[Array, "C_h *spatial"],
) -> tuple[
    ConvLSTMState | Float[Array, "C_h *spatial"], Float[Array, "time C_h *spatial"]
]:
    """Run a recurrent cell over the leading time axis with `jax.lax.scan`.

        sₜ = cell(xₜ, sₜ₋₁),   t = 1 … T

    with s the state (a `ConvLSTMState` for `ConvLSTMCell`, the hidden field
    for `ConvGRUCell`).

    Args:
        cell: A `ConvLSTMCell` or a `ConvGRUCell`.
        inputs: The input fields x₁ … x_T, time first.
        state: The initial state s₀.

    Returns:
        `(last, hiddens)`: the final state s_T and every hidden field h₁ … h_T,
        time first.

    Examples:
        A GRU over five frames:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import ConvGRUCell, scan_cell
        >>> cell = ConvGRUCell.init(2, 4, 2, key=jr.PRNGKey(0))
        >>> frames = jnp.ones((5, 2, 8, 8))
        >>> last, hiddens = scan_cell(cell, frames, jnp.zeros((4, 8, 8)))
        >>> last.shape, hiddens.shape
        ((4, 8, 8), (5, 4, 8, 8))

        The last hidden field is the last of the sequence:

        >>> bool(jnp.allclose(last, hiddens[-1]))
        True

        An LSTM under `jit`:

        >>> import equinox as eqx
        >>> from geonnax.layers import ConvLSTMCell, ConvLSTMState
        >>> lstm = ConvLSTMCell.init(1, 3, 1, key=jr.PRNGKey(1))
        >>> run = eqx.filter_jit(scan_cell)
        >>> run(lstm, jnp.ones((6, 1, 10)), ConvLSTMState.zeros(3, (10,)))[1].shape
        (6, 3, 10)
    """

    def step(carry, x):
        new = cell(x, carry)
        hidden = new.hidden if isinstance(new, ConvLSTMState) else new
        return new, hidden

    return jax.lax.scan(step, state, inputs)
