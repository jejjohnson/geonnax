"""Nested residual U-Net used as a channel-preserving stage block.

Holds `NestedResidualUNet`, the U²-Net nested block of Qin et al. (2020), which
refines a field at fixed width across a small encoder-decoder.
"""

from __future__ import annotations

import equinox as eqx
import jax
from jaxtyping import Array, Float

from geonnax._src._init import split_keys as _split_keys
from geonnax._src.layers._blocks import ResnetBlock
from geonnax._src.layers._conv import Downsample, Upsample


class NestedResidualUNet(eqx.Module):
    """A small residual U-Net used as one stage block (Qin et al., 2020, "U²-Net").

    The block keeps the channel width fixed at `C` while it down- and up-samples
    the grid `depth` times. With the encoder path `E` and the decoder path `D`,
    the block returns

        y = x + D(E(x)),

    where each skip is added to the decoder map and scaled by `s = 1/√2`. Each
    spatial axis must be divisible by `2**depth`.

    Args:
        down_blocks: Per-level residual blocks on the encoder path.
        downsamples: Per-level factor-2 downsamplers.
        mid_block: Bottleneck residual block.
        upsamples: Per-level factor-2 upsamplers.
        up_blocks: Per-level residual blocks on the decoder path.
        skip_scale: Multiplier `s = 1/√2` applied after adding each skip.

    Examples:
        Channel-preserving refinement at fixed width (here depth-2 over a
        16×16 grid, so each axis must be divisible by `2**2`):

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.backbones import NestedResidualUNet
        >>> block = NestedResidualUNet.init(8, depth=2, num_spatial_dims=2,
        ...                                 key=jr.PRNGKey(0))
        >>> block(jnp.ones((8, 16, 16))).shape
        (8, 16, 16)

        The same block on a one-dimensional profile:

        >>> profile = NestedResidualUNet.init(4, depth=1, num_spatial_dims=1,
        ...                                   key=jr.PRNGKey(0))
        >>> profile(jnp.ones((4, 8))).shape
        (4, 8)

        Batched with `vmap` over a leading axis:

        >>> import jax
        >>> jax.vmap(block)(jnp.ones((3, 8, 16, 16))).shape
        (3, 8, 16, 16)
    """

    down_blocks: list[ResnetBlock]
    downsamples: list[Downsample]
    mid_block: ResnetBlock
    upsamples: list[Upsample]
    up_blocks: list[ResnetBlock]
    skip_scale: float = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        dim: int,
        depth: int,
        num_spatial_dims: int,
        *,
        key: Array,
        groups: int = 8,
        weight_standardize: bool = False,
        dropout: float = 0.0,
    ) -> NestedResidualUNet:
        """Construct a depth-`depth` nested residual U-Net at width `C = dim`.

        Args:
            dim: Channel width `C`, kept at every level.
            depth: Number of down- and up-sampling levels, `depth ≥ 1`.
            num_spatial_dims: Number of trailing spatial axes.
            key: PRNG key, split once for each block and sampler.
            groups: Requested GroupNorm group count, reduced to divide `C`.
            weight_standardize: Whether to standardise the convolution weights.
            dropout: Dropout rate on each residual block, in `[0, 1)`.

        Returns:
            A `NestedResidualUNet` mapping `C` to `C` channels.

        Raises:
            ValueError: If `depth < 1`.
        """
        if depth < 1:
            raise ValueError(f"NestedResidualUNet depth must be >= 1, got {depth}")
        # four keys per level (down block, downsample, upsample, up block), then one
        # for the bottleneck
        keys = iter(jax.random.split(key, depth * 4 + 1))
        down_blocks, downsamples, upsamples, up_blocks = [], [], [], []
        for _ in range(depth):
            down_blocks.append(
                ResnetBlock.init(
                    dim,
                    dim,
                    num_spatial_dims,
                    key=next(keys),
                    groups=groups,
                    weight_standardize=weight_standardize,
                    dropout=dropout,
                )
            )
            downsamples.append(
                Downsample.init(
                    dim,
                    dim,
                    num_spatial_dims,
                    key=next(keys),
                    weight_standardize=weight_standardize,
                )
            )
            upsamples.append(
                Upsample.init(
                    dim,
                    dim,
                    num_spatial_dims,
                    key=next(keys),
                    weight_standardize=weight_standardize,
                )
            )
            up_blocks.append(
                ResnetBlock.init(
                    dim,
                    dim,
                    num_spatial_dims,
                    key=next(keys),
                    groups=groups,
                    weight_standardize=weight_standardize,
                    dropout=dropout,
                )
            )
        mid_block = ResnetBlock.init(
            dim,
            dim,
            num_spatial_dims,
            key=next(keys),
            groups=groups,
            weight_standardize=weight_standardize,
            dropout=dropout,
        )
        return cls(
            down_blocks=down_blocks,
            downsamples=downsamples,
            mid_block=mid_block,
            upsamples=upsamples,
            up_blocks=up_blocks,
            # s = 1/√2
            skip_scale=2**-0.5,
        )

    def __call__(
        self, x: Float[Array, "C *spatial"], *, key: Array | None = None
    ) -> Float[Array, "C *spatial"]:
        """Refine `x` through the encoder-decoder path and add the input back.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.
            key: PRNG key for the dropout, needed only when dropout is set.

        Returns:
            The field `y ∈ ℝ^(C×*spatial)`.
        """
        n_blocks = len(self.down_blocks) + 1 + len(self.up_blocks)
        keys = iter(_split_keys(key, n_blocks))
        # x₀ = x, kept for the final residual
        residual = x
        skips: list[Array] = []
        # --- encoder ---
        for block, down in zip(self.down_blocks, self.downsamples, strict=True):
            # h ← B(h), kept as the skip
            x = block(x, key=next(keys))
            skips.append(x)
            # h ← ↓(h)
            x = down(x)
        # --- bottleneck ---
        # h ← B_mid(h)
        x = self.mid_block(x, key=next(keys))
        # --- decoder ---
        for up, block in zip(
            reversed(self.upsamples), reversed(self.up_blocks), strict=True
        ):
            # h ← ↑(h)
            x = up(x)
            # h ← s (h + skip)
            x = (x + skips.pop()) * self.skip_scale
            # h ← B(h)
            x = block(x, key=next(keys))
        # y = h + x₀
        return x + residual
