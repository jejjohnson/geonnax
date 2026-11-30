"""`NestedResidualUNet`, a residual U-Net used as one stage block.

After Qin et al. (2020), "U²-Net".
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

    Keeps the channel width fixed at ``dim`` while recursively down- and
    up-sampling the spatial grid ``depth`` times, with additive, ``1/√2``-scaled
    skip connections and a final residual to the input. Each spatial axis must
    be divisible by ``2**depth``.

    Attributes:
        down_blocks: Per-level residual blocks on the encoder path.
        downsamples: Per-level factor-2 downsamplers.
        mid_block: Bottleneck residual block.
        upsamples: Per-level factor-2 upsamplers.
        up_blocks: Per-level residual blocks on the decoder path.
        skip_scale: Multiplier applied after adding each skip (``1/√2``).

    Examples:
        Channel-preserving refinement at fixed width (here depth-2 over a
        16×16 grid, so each axis must be divisible by ``2**2``):

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.backbones import NestedResidualUNet
        >>> block = NestedResidualUNet.init(8, depth=2, num_spatial_dims=2,
        ...                                 key=jr.PRNGKey(0))
        >>> block(jnp.ones((8, 16, 16))).shape
        (8, 16, 16)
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
        """Construct a depth-``depth`` nested residual U-Net at width ``dim``."""
        if depth < 1:
            raise ValueError(f"NestedResidualUNet depth must be >= 1, got {depth}")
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
            skip_scale=2**-0.5,
        )

    def __call__(
        self, x: Float[Array, "C *spatial"], *, key: Array | None = None
    ) -> Float[Array, "C *spatial"]:
        n_blocks = len(self.down_blocks) + 1 + len(self.up_blocks)
        keys = iter(_split_keys(key, n_blocks))
        residual = x
        skips: list[Array] = []
        for block, down in zip(self.down_blocks, self.downsamples, strict=True):
            x = block(x, key=next(keys))
            skips.append(x)
            x = down(x)
        x = self.mid_block(x, key=next(keys))
        for up, block in zip(
            reversed(self.upsamples), reversed(self.up_blocks), strict=True
        ):
            x = up(x)
            x = (x + skips.pop()) * self.skip_scale
            x = block(x, key=next(keys))
        return x + residual
