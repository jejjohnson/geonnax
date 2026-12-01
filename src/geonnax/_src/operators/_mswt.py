"""Multi-Scale Wavelet Transformer operator, with wavelet attention at each scale.

A U-shaped stack attends in the wavelet domain at every scale, and wavelet down- and
up-sampling keep the detail bands that strided pooling would discard.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geonnax._src.layers._conv import StandardizedConv
from geonnax._src.layers._primitives import group_count
from geonnax._src.layers._wavelet import Wavelet, _flatten, _unflatten, dwt, idwt
from geonnax._src.layers._wavelet_attention import WaveletAttention


def _level1_layout(num_spatial_dims: int) -> list[list[tuple[str, ...]]]:
    """Sub-band key layout of a single-level DWT, in `_flatten`'s order."""
    all_a = ("a",) * num_spatial_dims
    detail_keys = sorted(
        k for k in product("ad", repeat=num_spatial_dims) if k != all_a
    )
    return [detail_keys]


class WaveletDownsample(eqx.Module):
    """Halve the resolution with a single-level DWT, keeping every sub-band.

    The `2^d` sub-bands are stacked along the channels and a `1×1` convolution mixes
    them back to `C` channels at half resolution:

        y = W 𝒟(x),    y ∈ ℝ^(C×*half)

    where `𝒟` is the single-level DWT with its sub-bands stacked.

    Args:
        conv: The `1×1` convolution `W`, from `2^d·C` to `C` channels.
        wavelet: Wavelet family `ψ` for the sub-band split, static.
        num_spatial_dims: Number of spatial axes `d`, static.

    Examples:
        Halving an `8×8` field with four channels:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import WaveletDownsample
        >>> down = WaveletDownsample.init(4, 2, key=jr.PRNGKey(0))
        >>> down(jnp.ones((4, 8, 8))).shape
        (4, 4, 4)

        A one-dimensional field:

        >>> down_1d = WaveletDownsample.init(4, 1, key=jr.PRNGKey(0))
        >>> down_1d(jnp.ones((4, 8))).shape
        (4, 4)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(down)(jnp.ones((2, 4, 8, 8))).shape
        (2, 4, 4, 4)
    """

    conv: StandardizedConv
    wavelet: Wavelet = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls, dim: int, num_spatial_dims: int, *, key: Array, wavelet: Wavelet = "haar"
    ) -> WaveletDownsample:
        """Construct a wavelet downsampler at fixed width `C`.

        Args:
            dim: Channel width `C`.
            num_spatial_dims: Number of spatial axes `d`.
            key: PRNG key for the `1×1` convolution.
            wavelet: Wavelet family `ψ`.

        Returns:
            A `WaveletDownsample` at width `C`.
        """
        factor = 2**num_spatial_dims
        conv = StandardizedConv.init(num_spatial_dims, factor * dim, dim, 1, key=key)
        return cls(conv=conv, wavelet=wavelet, num_spatial_dims=num_spatial_dims)

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *half"]:
        """Apply the DWT, the stacking and the channel mix.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The field `y ∈ ℝ^(C×*half)`.
        """
        axes = tuple(range(1, self.num_spatial_dims + 1))
        bands, _ = _flatten(dwt(x, self.wavelet, 1, axes))
        # y = W 𝒟(x); the bands are a Python list, so concatenate is the clean form
        return self.conv(jnp.concatenate(bands, axis=0))


class WaveletUpsample(eqx.Module):
    """Double the resolution with a single-level inverse DWT, mirroring the downsampler.

    The `1×1` convolution maps `C` channels to `2^d·C`, the channels are split into
    the sub-bands, and the inverse DWT rebuilds the field:

        y = 𝒟⁻¹(split(W x)),    y ∈ ℝ^(C×*double)

    Args:
        conv: The `1×1` convolution `W`, from `C` to `2^d·C` channels.
        wavelet: Wavelet family `ψ` for the inverse transform, static.
        num_spatial_dims: Number of spatial axes `d`, static.

    Examples:
        Doubling a `4×4` field with four channels:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import WaveletUpsample
        >>> up = WaveletUpsample.init(4, 2, key=jr.PRNGKey(0))
        >>> up(jnp.ones((4, 4, 4))).shape
        (4, 8, 8)

        A one-dimensional field:

        >>> up_1d = WaveletUpsample.init(4, 1, key=jr.PRNGKey(0))
        >>> up_1d(jnp.ones((4, 4))).shape
        (4, 8)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(up)(jnp.ones((2, 4, 4, 4))).shape
        (2, 4, 8, 8)
    """

    conv: StandardizedConv
    wavelet: Wavelet = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)

    @classmethod
    def init(
        cls, dim: int, num_spatial_dims: int, *, key: Array, wavelet: Wavelet = "haar"
    ) -> WaveletUpsample:
        """Construct a wavelet upsampler at fixed width `C`.

        Args:
            dim: Channel width `C`.
            num_spatial_dims: Number of spatial axes `d`.
            key: PRNG key for the `1×1` convolution.
            wavelet: Wavelet family `ψ`.

        Returns:
            A `WaveletUpsample` at width `C`.
        """
        factor = 2**num_spatial_dims
        conv = StandardizedConv.init(num_spatial_dims, dim, factor * dim, 1, key=key)
        return cls(conv=conv, wavelet=wavelet, num_spatial_dims=num_spatial_dims)

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *double"]:
        """Apply the channel mix, the sub-band split and the inverse DWT.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The field `y ∈ ℝ^(C×*double)`.
        """
        axes = tuple(range(1, self.num_spatial_dims + 1))
        factor = 2**self.num_spatial_dims
        # the split returns a Python list of sub-bands, which einx cannot name
        bands = list(jnp.split(self.conv(x), factor, axis=0))
        coeffs = _unflatten(bands, _level1_layout(self.num_spatial_dims))
        return idwt(coeffs, self.wavelet, axes)


class MSWTBlock(eqx.Module):
    """Pre-norm wavelet-attention block: an attention residual, then a feed-forward one.

    The token mixer is `WaveletAttention`, global or windowed, and the channel mixer
    is a pointwise feed-forward network. Each has its own GroupNorm pre-norm and
    residual:

        h = x + Attn(GN₁(x)),    y = h + FF(GN₂(h))

    Args:
        norm1: Pre-attention GroupNorm, `GN₁`.
        attn: The token mixer, a `WaveletAttention`.
        norm2: Pre-feed-forward GroupNorm, `GN₂`.
        ff1: Pointwise expansion from `C` to `C·ff_mult` channels.
        ff2: Pointwise projection from `C·ff_mult` back to `C` channels.
        activation: Pointwise nonlinearity `σ`, static.

    Examples:
        A block on an `8×8` field with eight channels:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import MSWTBlock
        >>> blk = MSWTBlock.init(8, 2, key=jr.PRNGKey(0), heads=2, dim_head=4)
        >>> blk(jnp.ones((8, 8, 8))).shape
        (8, 8, 8)

        A one-dimensional field:

        >>> blk_1d = MSWTBlock.init(8, 1, key=jr.PRNGKey(0), heads=2, dim_head=4)
        >>> blk_1d(jnp.ones((8, 16))).shape
        (8, 16)

        Composition with `vmap` over a batch:

        >>> import jax
        >>> jax.vmap(blk)(jnp.ones((2, 8, 8, 8))).shape
        (2, 8, 8, 8)
    """

    norm1: eqx.nn.GroupNorm
    attn: WaveletAttention
    norm2: eqx.nn.GroupNorm
    ff1: StandardizedConv
    ff2: StandardizedConv
    activation: Callable[[Array], Array] = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        dim: int,
        num_spatial_dims: int,
        *,
        key: Array,
        wavelet: Wavelet = "haar",
        heads: int = 4,
        dim_head: int = 32,
        groups: int = 8,
        window: int | None = None,
        ff_mult: int = 2,
        activation: Callable[[Array], Array] = jax.nn.gelu,
    ) -> MSWTBlock:
        """Construct a wavelet-attention transformer block at width `C`.

        Args:
            dim: Channel width `C`.
            num_spatial_dims: Number of spatial axes `d`.
            key: PRNG key, split once for the attention and the two projections.
            wavelet: Wavelet family `ψ` for the attention's sub-band split.
            heads: Number of attention heads.
            dim_head: Channels per attention head.
            groups: Requested GroupNorm group count, reduced to divide `C`.
            window: Swin window side for the attention; `None` is global.
            ff_mult: Feed-forward expansion factor.
            activation: Pointwise nonlinearity `σ`.

        Returns:
            An `MSWTBlock` at width `C`.
        """
        k_attn, k_ff1, k_ff2 = jax.random.split(key, 3)
        gc = group_count(dim, groups)
        attn = WaveletAttention.init(
            dim,
            num_spatial_dims,
            key=k_attn,
            wavelet=wavelet,
            heads=heads,
            dim_head=dim_head,
            groups=groups,
            window=window,
        )
        hidden = dim * ff_mult
        return cls(
            norm1=eqx.nn.GroupNorm(groups=gc, channels=dim),
            attn=attn,
            norm2=eqx.nn.GroupNorm(groups=gc, channels=dim),
            ff1=StandardizedConv.init(num_spatial_dims, dim, hidden, 1, key=k_ff1),
            ff2=StandardizedConv.init(num_spatial_dims, hidden, dim, 1, key=k_ff2),
            activation=activation,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply the attention residual, then the feed-forward residual.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The field `y ∈ ℝ^(C×*spatial)`.
        """
        # h = x + Attn(GN₁(x))
        x = x + self.attn(self.norm1(x))
        # y = h + FF(GN₂(h))
        return x + self.ff2(self.activation(self.ff1(self.norm2(x))))


class MSWT(eqx.Module):
    """Multi-Scale Wavelet Transformer operator (Wang et al., 2026).

    A patch tokenizer lifts the field into token space, a U-shaped stack of
    `MSWTBlock`s runs with wavelet down- and up-sampling and `1/√2`-scaled skips,
    and an inverse tokenizer projects back. It operates on `(C_in, *spatial)` with
    `d` spatial axes, and each extent must be divisible by `patch_size · 2^(depth+1)`.

    MSWT is attention-based, so reach for it when global or windowed mixing must be
    aware of multi-scale frequency content, as in chaotic or long-rollout dynamics.

    Args:
        tokenizer: Strided convolution that patchifies `C_in` channels to `C_hidden`.
        encoder_blocks: Per-scale lists of `MSWTBlock`s on the way down.
        downsamples: Per-scale `WaveletDownsample`s.
        bottleneck: The `MSWTBlock`s at the coarsest scale.
        upsamples: Per-scale `WaveletUpsample`s.
        decoder_blocks: Per-scale lists of `MSWTBlock`s on the way up.
        untokenizer: Transposed convolution that un-patchifies `C_hidden` to `C_out`.
        skip_scale: The skip multiplier `1/√2`, static.
        num_spatial_dims: Number of spatial axes `d`, static.
        in_channels: Input channels `C_in`, static.
        out_channels: Output channels `C_out`, static.
        hidden_channels: Token and channel width `C_hidden`, static.
        depth: Number of wavelet down- and up-sampling scales, static.
        patch_size: Patchify stride, static.

    Examples:
        A two-dimensional operator on a `32×32` grid, with a vmap over a batch:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from geonnax.operators import MSWT
        >>> op = MSWT.init(3, 1, num_spatial_dims=2, key=jr.PRNGKey(0),
        ...                hidden_channels=16, depth=2, n_blocks=1)
        >>> op(jnp.ones((3, 32, 32))).shape
        (1, 32, 32)
        >>> jax.vmap(op)(jnp.ones((4, 3, 32, 32))).shape
        (4, 1, 32, 32)

        A one-dimensional operator on a `16`-point grid:

        >>> op_1d = MSWT.init(2, 2, num_spatial_dims=1, key=jr.PRNGKey(0),
        ...                   hidden_channels=8, depth=1, n_blocks=1)
        >>> op_1d(jnp.ones((2, 16))).shape
        (2, 16)

        A patch stride larger than one, which needs the extent to divide
        `patch_size · 2^(depth+1)`:

        >>> patched = MSWT.init(2, 1, num_spatial_dims=1, key=jr.PRNGKey(0),
        ...                     hidden_channels=8, depth=1, patch_size=2)
        >>> patched(jnp.ones((2, 16))).shape
        (1, 16)

    References:
        Wang et al. (2026), "Multi-Scale Wavelet Transformers for Operator Learning
        of Dynamical Systems", arXiv:2602.01486. The wavelet-attention block follows
        the Wave-ViT / torch_wavelets lineage; windowed attention follows Swin
        (Liu et al., 2021).
    """

    tokenizer: eqx.nn.Conv
    encoder_blocks: list[list[MSWTBlock]]
    downsamples: list[WaveletDownsample]
    bottleneck: list[MSWTBlock]
    upsamples: list[WaveletUpsample]
    decoder_blocks: list[list[MSWTBlock]]
    untokenizer: eqx.nn.ConvTranspose
    skip_scale: float = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        num_spatial_dims: int,
        *,
        key: Array,
        hidden_channels: int = 64,
        depth: int = 2,
        n_blocks: int = 1,
        wavelet: Wavelet = "haar",
        patch_size: int = 1,
        window: int | None = None,
        heads: int = 4,
        dim_head: int = 32,
        groups: int = 8,
        ff_mult: int = 2,
    ) -> MSWT:
        """Construct an MSWT operator.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            num_spatial_dims: Number of spatial axes `d`, one to three.
            key: PRNG key.
            hidden_channels: Token and channel width `C_hidden`, divisible by
                `2^d` for the wavelet-attention split.
            depth: Number of wavelet down- and up-sampling scales.
            n_blocks: `MSWTBlock`s per scale, on the encoder, the bottleneck and the
                decoder.
            wavelet: Wavelet family `ψ` for the sub-band splits.
            patch_size: Patchify stride; `1` is a plain channel lift. Larger patches
                help long rollouts on big grids but hurt small grids.
            window: Swin window side for the attention; `None` is global.
            heads: Number of attention heads.
            dim_head: Channels per attention head.
            groups: Requested GroupNorm group count for the block norms.
            ff_mult: Feed-forward expansion factor inside each block.

        Returns:
            An `MSWT` operator.

        Raises:
            ValueError: If `num_spatial_dims < 1`, `depth < 0`, `n_blocks < 1`,
                `patch_size < 1`, or `hidden_channels` is not divisible by `2^d`.
        """
        if num_spatial_dims < 1:
            raise ValueError(f"num_spatial_dims must be >= 1, got {num_spatial_dims}.")
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth}.")
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}.")
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
        factor = 2**num_spatial_dims
        if hidden_channels % factor != 0:
            raise ValueError(
                f"hidden_channels must be divisible by 2**num_spatial_dims "
                f"({factor}), got {hidden_channels}."
            )

        d = num_spatial_dims
        h = hidden_channels
        keys = iter(jax.random.split(key, 4 + (2 * depth + 1) * n_blocks + 2 * depth))

        def _block() -> MSWTBlock:
            return MSWTBlock.init(
                h,
                d,
                key=next(keys),
                wavelet=wavelet,
                heads=heads,
                dim_head=dim_head,
                groups=groups,
                window=window,
                ff_mult=ff_mult,
            )

        tokenizer = eqx.nn.Conv(
            d,
            in_channels,
            h,
            kernel_size=patch_size,
            stride=patch_size,
            key=next(keys),
        )
        encoder_blocks = [[_block() for _ in range(n_blocks)] for _ in range(depth)]
        downsamples = [
            WaveletDownsample.init(h, d, key=next(keys), wavelet=wavelet)
            for _ in range(depth)
        ]
        bottleneck = [_block() for _ in range(n_blocks)]
        upsamples = [
            WaveletUpsample.init(h, d, key=next(keys), wavelet=wavelet)
            for _ in range(depth)
        ]
        decoder_blocks = [[_block() for _ in range(n_blocks)] for _ in range(depth)]
        untokenizer = eqx.nn.ConvTranspose(
            d,
            h,
            out_channels,
            kernel_size=patch_size,
            stride=patch_size,
            key=next(keys),
        )
        return cls(
            tokenizer=tokenizer,
            encoder_blocks=encoder_blocks,
            downsamples=downsamples,
            bottleneck=bottleneck,
            upsamples=upsamples,
            decoder_blocks=decoder_blocks,
            untokenizer=untokenizer,
            skip_scale=2**-0.5,
            num_spatial_dims=d,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=h,
            depth=depth,
            patch_size=patch_size,
        )

    def __call__(
        self, x: Float[Array, "C_in *spatial"]
    ) -> Float[Array, "C_out *spatial"]:
        """Apply the tokenizer, the U-shaped stack and the untokenizer.

        Args:
            x: Field `x ∈ ℝ^(C_in×*spatial)`.

        Returns:
            The field `y ∈ ℝ^(C_out×*spatial)`.

        Raises:
            ValueError: If a spatial extent is not divisible by
                `patch_size · 2^(depth+1)`.
        """
        # each DWT level halves every extent, so the grid must halve depth + 1 times
        # after patching
        req = self.patch_size * 2 ** (self.depth + 1)
        if any(s % req for s in x.shape[1:]):
            raise ValueError(
                f"MSWT needs each spatial extent divisible by "
                f"patch_size * 2**(depth+1) = {req}, got {x.shape[1:]}."
            )

        # --- lift ---
        # x ← P x
        x = self.tokenizer(x)
        skips: list[Array] = []
        # --- encoder ---
        for blocks, down in zip(self.encoder_blocks, self.downsamples, strict=True):
            for block in blocks:
                # x ← ℬ(x)
                x = block(x)
            skips.append(x)
            # x ← 𝒟(x), halving the resolution
            x = down(x)

        # --- bottleneck ---
        for block in self.bottleneck:
            # x ← ℬ(x)
            x = block(x)

        # --- decoder ---
        for up, blocks in zip(self.upsamples, self.decoder_blocks, strict=True):
            # x ← 𝒰(x), doubling the resolution
            x = up(x)
            # x ← (x + s) / √2, with s the matching encoder skip
            x = (x + skips.pop()) * self.skip_scale
            for block in blocks:
                # x ← ℬ(x)
                x = block(x)

        # --- project ---
        # y = Q x
        return self.untokenizer(x)


MultiScaleWaveletTransformer = MSWT
"""Verbose alias for `MSWT`."""
