"""Residual and ConvNeXt convolutional blocks with channel re-calibration."""

from __future__ import annotations

import einx
import equinox as eqx
import jax
from jaxtyping import Array, Float

from geonnax._src.layers._conv import StandardizedConv
from geonnax._src.layers._norm import GlobalResponseNorm
from geonnax._src.layers._primitives import act, group_count


def _dropout_layer(rate: float) -> eqx.nn.Dropout | None:
    """Build a dropout layer for `rate` in `[0, 1)`, or `None` when it is zero."""
    if not 0.0 <= rate < 1.0:
        # a negative rate would silently disable dropout and hide a sign typo
        raise ValueError(f"dropout rate must be in [0, 1), got {rate}.")
    return eqx.nn.Dropout(rate) if rate > 0.0 else None


class SqueezeExcitation(eqx.Module):
    """Squeeze-and-Excitation channel gating (Hu et al., 2018).

    Globally average-pools each channel, passes the descriptor through a
    bottleneck MLP, and multiplies the channels by the resulting sigmoid gate.
    For a field `x ∈ ℝ^(C×*spatial)` with spatial means `z = mean(x)`:

        s = σ(W₂ act(W₁ z)),    y = s ⊙ x

    Args:
        fc1: Squeeze projection `C → C // reduction`.
        fc2: Excitation projection `C // reduction → C`.
        num_spatial_dims: Number of trailing spatial axes.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import SqueezeExcitation
        >>> se = SqueezeExcitation.init(8, 2, key=jr.PRNGKey(0))
        >>> se(jnp.ones((8, 5, 5))).shape   # re-weights channels, shape kept
        (8, 5, 5)

        A one-dimensional field keeps its shape as well:

        >>> se_1d = SqueezeExcitation.init(8, 1, key=jr.PRNGKey(0))
        >>> se_1d(jnp.ones((8, 5))).shape
        (8, 5)

        Composition with `vmap` over a batch of fields:

        >>> import jax
        >>> jax.vmap(se)(jnp.ones((2, 8, 5, 5))).shape
        (2, 8, 5, 5)
    """

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        reduction: int = 4,
    ) -> SqueezeExcitation:
        """Construct an SE block with a `channels // reduction` bottleneck.

        Args:
            channels: Number of channels `C`.
            num_spatial_dims: Number of trailing spatial axes.
            key: PRNG key for the two projections.
            reduction: Bottleneck factor, so the hidden width is `C // reduction`.

        Returns:
            A `SqueezeExcitation` block.
        """
        hidden = max(1, channels // reduction)
        k1, k2 = jax.random.split(key)
        fc1 = eqx.nn.Linear(channels, hidden, key=k1)
        fc2 = eqx.nn.Linear(hidden, channels, key=k2)
        return cls(fc1=fc1, fc2=fc2, num_spatial_dims=num_spatial_dims)

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Re-weight each channel of `x` by its learned sigmoid gate.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The re-weighted field `y`, of the same shape as `x`.
        """
        # z = mean over the spatial axes
        z = einx.mean("c ... -> c", x)
        # h = act(W₁ z)
        h = act(self.fc1(z))
        # s = σ(W₂ h)
        s = jax.nn.sigmoid(self.fc2(h))
        # y = s ⊙ x
        return einx.multiply("c ..., c -> c ...", x, s)


class Block(eqx.Module):
    """Conv, GroupNorm, SiLU: the residual-block primitive.

    The block computes `y = act(GN(conv(x)))`.

    Args:
        conv: Same-padding convolution, with `kernel_size=3` by default.
        norm: GroupNorm over the output channels.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import Block
        >>> blk = Block.init(3, 6, 2, key=jr.PRNGKey(0))   # 3 -> 6 channels
        >>> blk(jnp.ones((3, 8, 8))).shape
        (6, 8, 8)

        A one-dimensional field:

        >>> blk_1d = Block.init(3, 6, 1, key=jr.PRNGKey(0))
        >>> blk_1d(jnp.ones((3, 8))).shape
        (6, 8)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(blk)(jnp.ones((4, 3, 8, 8))).shape
        (4, 6, 8, 8)
    """

    conv: StandardizedConv
    norm: eqx.nn.GroupNorm

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        kernel_size: int = 3,
        groups: int = 8,
        weight_standardize: bool = False,
    ) -> Block:
        """Construct a conv, norm and activation block.

        Args:
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            num_spatial_dims: Number of trailing spatial axes.
            key: PRNG key for the convolution.
            kernel_size: Side of the square kernel; the padding keeps the grid.
            groups: Requested GroupNorm group count, reduced to divide `C_out`.
            weight_standardize: Whether to standardise the convolution weights.

        Returns:
            A `Block` mapping `C_in` to `C_out` channels.
        """
        conv = StandardizedConv.init(
            num_spatial_dims,
            in_channels,
            out_channels,
            kernel_size,
            key=key,
            padding=kernel_size // 2,
            standardize=weight_standardize,
        )
        norm = eqx.nn.GroupNorm(
            groups=group_count(out_channels, groups), channels=out_channels
        )
        return cls(conv=conv, norm=norm)

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *spatial"]:
        """Apply the convolution, the normalisation and the activation.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`.

        Returns:
            The field `y ∈ ℝ^(C_out×*spatial)`.
        """
        # y = act(GN(conv(x)))
        return act(self.norm(self.conv(x)))


class ResnetBlock(eqx.Module):
    """Two `Block`s with squeeze-excitation and a residual skip.

    The branch is `h = SE(block₂(block₁(x)))`, with dropout on `h` when it is set,
    and the block returns `y = h + res`. The residual is `res = x`, or `res = W_r x`
    as a `1×1` projection when the channel count changes.

    Args:
        block1: First conv, norm and activation block (`in → out`).
        block2: Second conv, norm and activation block (`out → out`).
        se: Optional squeeze-excitation gate on the output.
        res_conv: `1×1` projection of the residual when channels change, otherwise
            `None` for the identity.
        dropout: Optional dropout on the residual branch.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import ResnetBlock
        >>> blk = ResnetBlock.init(3, 6, 2, key=jr.PRNGKey(0))
        >>> blk(jnp.ones((3, 8, 8))).shape
        (6, 8, 8)

        With matching channels the residual is the identity, and the shape is kept
        in one dimension too:

        >>> same = ResnetBlock.init(6, 6, 1, key=jr.PRNGKey(0), squeeze_excite=False)
        >>> same(jnp.ones((6, 8))).shape
        (6, 8)

        Dropout takes a key, so composition with `vmap` splits one key per example:

        >>> import jax
        >>> drop = ResnetBlock.init(3, 6, 2, key=jr.PRNGKey(0), dropout=0.1)
        >>> keys = jr.split(jr.PRNGKey(1), 2)
        >>> jax.vmap(lambda x, k: drop(x, key=k))(jnp.ones((2, 3, 8, 8)), keys).shape
        (2, 6, 8, 8)
    """

    block1: Block
    block2: Block
    se: SqueezeExcitation | None
    res_conv: StandardizedConv | None
    dropout: eqx.nn.Dropout | None

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        kernel_size: int = 3,
        groups: int = 8,
        weight_standardize: bool = False,
        squeeze_excite: bool = True,
        dropout: float = 0.0,
    ) -> ResnetBlock:
        """Construct a residual block.

        Set `dropout > 0` to add dropout on the residual branch. The resulting
        `__call__` then requires a `key`, or wrap the module with
        `equinox.nn.inference_mode` for deterministic evaluation.

        Args:
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            num_spatial_dims: Number of trailing spatial axes.
            key: PRNG key, split once for each sub-module.
            kernel_size: Side of the square kernels in the two blocks.
            groups: Requested GroupNorm group count, reduced to divide the channels.
            weight_standardize: Whether to standardise the convolution weights.
            squeeze_excite: Whether to add a squeeze-excitation gate.
            dropout: Dropout rate on the residual branch, in `[0, 1)`.

        Returns:
            A `ResnetBlock` mapping `C_in` to `C_out` channels.

        Raises:
            ValueError: If `dropout` is outside `[0, 1)`.
        """
        k1, k2, k3, k4 = jax.random.split(key, 4)
        block1 = Block.init(
            in_channels,
            out_channels,
            num_spatial_dims,
            key=k1,
            kernel_size=kernel_size,
            groups=groups,
            weight_standardize=weight_standardize,
        )
        block2 = Block.init(
            out_channels,
            out_channels,
            num_spatial_dims,
            key=k2,
            kernel_size=kernel_size,
            groups=groups,
            weight_standardize=weight_standardize,
        )
        se = (
            SqueezeExcitation.init(out_channels, num_spatial_dims, key=k3)
            if squeeze_excite
            else None
        )
        res_conv = (
            StandardizedConv.init(
                num_spatial_dims,
                in_channels,
                out_channels,
                1,
                key=k4,
                standardize=weight_standardize,
            )
            if in_channels != out_channels
            else None
        )
        dropout_layer = _dropout_layer(dropout)
        return cls(
            block1=block1,
            block2=block2,
            se=se,
            res_conv=res_conv,
            dropout=dropout_layer,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"], *, key: Array | None = None
    ) -> Float[Array, "C_out *spatial"]:
        """Apply the two blocks, the gate and the residual skip.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`.
            key: PRNG key for the dropout, needed only when dropout is set.

        Returns:
            The field `y ∈ ℝ^(C_out×*spatial)`.
        """
        # h = block₂(block₁(x))
        h = self.block2(self.block1(x))
        if self.se is not None:
            # h = SE(h)
            h = self.se(h)
        if self.dropout is not None:
            h = self.dropout(h, key=key)
        # res = x, or W_r x when the channel count changes
        res = x if self.res_conv is None else self.res_conv(x)
        # y = h + res
        return h + res


class ConvNeXtBlock(eqx.Module):
    """ConvNeXt-V2 block: depthwise conv, norm, MLP with GRN (Woo et al., 2023).

    The branch is `h = W₂ GRN(GELU(W₁ GN(DW(x))))`, where `DW` is the depthwise
    convolution, and the block returns `y = h + res`.

    Args:
        ds_conv: Depthwise (grouped) `kernel_size=7` convolution.
        norm: GroupNorm over the input channels.
        pw1: Pointwise expansion `C_in → C_in · mult`.
        grn: Global Response Normalization on the expanded features.
        pw2: Pointwise projection `C_in · mult → C_out`.
        res_conv: `1×1` residual projection when channels change, otherwise `None`.
        dropout: Optional dropout on the residual branch.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import ConvNeXtBlock
        >>> blk = ConvNeXtBlock.init(4, 8, 2, key=jr.PRNGKey(0))
        >>> blk(jnp.ones((4, 8, 8))).shape
        (8, 8, 8)

        A one-dimensional field, with matching channels so the residual is the
        identity:

        >>> blk_1d = ConvNeXtBlock.init(4, 4, 1, key=jr.PRNGKey(0))
        >>> blk_1d(jnp.ones((4, 16))).shape
        (4, 16)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(blk)(jnp.ones((3, 4, 8, 8))).shape
        (3, 8, 8, 8)
    """

    ds_conv: StandardizedConv
    norm: eqx.nn.GroupNorm
    pw1: StandardizedConv
    grn: GlobalResponseNorm
    pw2: StandardizedConv
    res_conv: StandardizedConv | None
    dropout: eqx.nn.Dropout | None

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        mult: int = 2,
        groups: int = 8,
        weight_standardize: bool = False,
        dropout: float = 0.0,
    ) -> ConvNeXtBlock:
        """Construct a ConvNeXt-V2 block.

        Set `dropout > 0` to add dropout on the residual branch. The resulting
        `__call__` then requires a `key`, or wrap the module with
        `equinox.nn.inference_mode` for deterministic evaluation.

        Args:
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            num_spatial_dims: Number of trailing spatial axes.
            key: PRNG key, split once for each sub-module.
            mult: Expansion factor of the hidden width, `C_hidden = mult · C_in`.
            groups: Requested GroupNorm group count, reduced to divide `C_in`.
            weight_standardize: Whether to standardise the convolution weights.
            dropout: Dropout rate on the residual branch, in `[0, 1)`.

        Returns:
            A `ConvNeXtBlock` mapping `C_in` to `C_out` channels.

        Raises:
            ValueError: If `dropout` is outside `[0, 1)`.
        """
        k1, k2, k3, k4 = jax.random.split(key, 4)
        # C_hidden = mult · C_in
        hidden = in_channels * mult
        ds_conv = StandardizedConv.init(
            num_spatial_dims,
            in_channels,
            in_channels,
            7,
            key=k1,
            padding=3,
            groups=in_channels,
            standardize=weight_standardize,
        )
        norm = eqx.nn.GroupNorm(
            groups=group_count(in_channels, groups), channels=in_channels
        )
        pw1 = StandardizedConv.init(
            num_spatial_dims,
            in_channels,
            hidden,
            1,
            key=k2,
            standardize=weight_standardize,
        )
        grn = GlobalResponseNorm.init(hidden, num_spatial_dims)
        pw2 = StandardizedConv.init(
            num_spatial_dims,
            hidden,
            out_channels,
            1,
            key=k3,
            standardize=weight_standardize,
        )
        res_conv = (
            StandardizedConv.init(
                num_spatial_dims,
                in_channels,
                out_channels,
                1,
                key=k4,
                standardize=weight_standardize,
            )
            if in_channels != out_channels
            else None
        )
        dropout_layer = _dropout_layer(dropout)
        return cls(
            ds_conv=ds_conv,
            norm=norm,
            pw1=pw1,
            grn=grn,
            pw2=pw2,
            res_conv=res_conv,
            dropout=dropout_layer,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"], *, key: Array | None = None
    ) -> Float[Array, "C_out *spatial"]:
        """Apply the ConvNeXt-V2 branch and the residual skip.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`.
            key: PRNG key for the dropout, needed only when dropout is set.

        Returns:
            The field `y ∈ ℝ^(C_out×*spatial)`.
        """
        # h = GN(DW(x))
        h = self.norm(self.ds_conv(x))
        # h = W₁ h
        h = self.pw1(h)
        # h = GELU(h)
        h = jax.nn.gelu(h)
        # h = GRN(h)
        h = self.grn(h)
        # h = W₂ h
        h = self.pw2(h)
        if self.dropout is not None:
            h = self.dropout(h, key=key)
        # res = x, or W_r x when the channel count changes
        res = x if self.res_conv is None else self.res_conv(x)
        # y = h + res
        return h + res


__all__ = ["Block", "ConvNeXtBlock", "ResnetBlock", "SqueezeExcitation"]
