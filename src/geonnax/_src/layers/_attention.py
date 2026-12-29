"""Self-attention layers over flattened spatial grids.

Every layer is pre-norm and returns the attention output only, so the caller
adds the residual.
"""

from __future__ import annotations

import math

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geonnax._src.layers._conv import StandardizedConv
from geonnax._src.layers._primitives import group_count


def _unit(x: Float[Array, "h d ..."]) -> Float[Array, "h d ..."]:
    """Scale each head vector to unit length, `x̂ = x / (‖x‖₂ + ε)`.

    A zero vector stays zero with a zero gradient, where the derivative of the
    norm is 0/0. Queries and keys are zero wherever the normalised field is, which
    a constant input or a land mask gives.
    """
    # z = 1 where ∑ x² = 0 in floating point
    # not einx: einx has no keepdims
    zero = jnp.sum(x * x, axis=1, keepdims=True) == 0.0
    # ‖x‖₂ over the head dimension, of ones where x = 0 (the double where)
    # not einx: einx has no norm, and √(∑ x²) rounds differently by an ulp
    norm = jnp.linalg.norm(jnp.where(zero, 1.0, x), axis=1, keepdims=True)
    # x̂ = x / (‖x‖₂ + ε)
    return jnp.where(zero, 0.0, x / (norm + 1e-8))


def _window_partition(x: Array, window: int) -> tuple[Array, tuple[int, ...]]:
    """Split a channel-first field into non-overlapping windows of side `window`."""
    c, *spatial = x.shape
    d = len(spatial)
    counts = tuple(s // window for s in spatial)
    # each spatial axis becomes a (window count, intra-window position) pair
    interleaved = [c]
    for n in counts:
        interleaved += [n, window]
    # not einx: the number of axes varies with d
    x = x.reshape(interleaved)
    # window counts first, intra-window positions after them
    n_axes = [1 + 2 * i for i in range(d)]
    w_axes = [2 + 2 * i for i in range(d)]
    x = jnp.transpose(x, [0, *n_axes, *w_axes])
    # not einx: the rank varies with d
    return x.reshape(c, math.prod(counts), window**d), counts


def _window_merge(x: Array, counts: tuple[int, ...], window: int) -> Array:
    """Invert `_window_partition`, returning a channel-first field."""
    c = x.shape[0]
    d = len(counts)
    # not einx: the rank varies with d
    x = x.reshape([c, *counts, *([window] * d)])
    # interleave each window count with its intra-window position again
    perm = [0]
    for i in range(d):
        perm += [1 + i, 1 + d + i]
    x = jnp.transpose(x, perm)
    spatial = [n * window for n in counts]
    # not einx: the rank varies with d
    return x.reshape(c, *spatial)


class Attention(eqx.Module):
    """Pre-norm multi-head self-attention with cosine (QK-normalised) similarity.

    The spatial grid is flattened into a sequence of `n` positions. Queries and
    keys are normalised along the head dimension (Henry et al., 2020,
    "Query-Key Normalization"), which makes the logits scale-invariant, and the
    attention output is projected back to the channel grid:

        h = Norm(x),   [q, k, v] = W_qkv h,
        q̂ = q / (‖q‖₂ + ε),   k̂ = k / (‖k‖₂ + ε),
        A = softmax(s q̂ᵀ k̂),   o = v Aᵀ,   y = W_out o.

    Args:
        norm: Pre-norm GroupNorm.
        to_qkv: `1x1` conv producing the fused queries, keys and values `W_qkv`.
        to_out: `1x1` conv projecting back to `dim` channels `W_out`.
        heads: Number of attention heads `H`.
        dim_head: Channels per head `D_h`.
        scale: Fixed logit temperature `s` applied to the cosine similarity.

    Examples:
        A two-dimensional grid, shape-preserving:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import Attention
        >>> attn = Attention.init(16, 2, key=jr.PRNGKey(0), heads=2, dim_head=8)
        >>> attn(jnp.ones((16, 8, 8))).shape
        (16, 8, 8)

        A one-dimensional sequence of ten positions:

        >>> attn_1d = Attention.init(8, 1, key=jr.PRNGKey(0), heads=2, dim_head=4)
        >>> attn_1d(jnp.ones((8, 10))).shape
        (8, 10)

        Composition with `vmap` over a batch of three fields:

        >>> import jax
        >>> jax.vmap(attn)(jnp.ones((3, 16, 8, 8))).shape
        (3, 16, 8, 8)
    """

    norm: eqx.nn.GroupNorm
    to_qkv: StandardizedConv
    to_out: StandardizedConv
    heads: int = eqx.field(static=True)
    dim_head: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        dim: int,
        num_spatial_dims: int,
        *,
        key: Array,
        heads: int = 4,
        dim_head: int = 32,
        groups: int = 8,
        scale: float = 10.0,
    ) -> Attention:
        """Construct a self-attention block.

        Args:
            dim: Channels `C` of the input and of the output.
            num_spatial_dims: Number of trailing spatial axes `d`.
            key: PRNG key, split between the `to_qkv` and `to_out` convolutions.
            heads: Number of attention heads `H`.
            dim_head: Channels per head `D_h`.
            groups: Requested GroupNorm group count, as set by `group_count`.
            scale: Fixed logit temperature `s`.

        Returns:
            The attention block.
        """
        k1, k2 = jax.random.split(key)
        inner = heads * dim_head
        norm = eqx.nn.GroupNorm(groups=group_count(dim, groups), channels=dim)
        to_qkv = StandardizedConv.init(
            num_spatial_dims, dim, inner * 3, 1, key=k1, use_bias=False
        )
        to_out = StandardizedConv.init(num_spatial_dims, inner, dim, 1, key=k2)
        return cls(
            norm=norm,
            to_qkv=to_qkv,
            to_out=to_out,
            heads=heads,
            dim_head=dim_head,
            scale=scale,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply multi-head cosine self-attention over the spatial positions.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The attention output `y` of the same shape as `x`, without the residual.
        """
        spatial = x.shape[1:]
        # h = Norm(x)
        h = self.norm(x)
        # [q, k, v] = W_qkv h, split into heads over the flattened positions
        qkv = einx.id("(t h d) ... -> t h d (...)", self.to_qkv(h), t=3, h=self.heads)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # q̂ = q / (‖q‖₂ + ε), with the norm over the head dimension
        q = _unit(q)
        # k̂ = k / (‖k‖₂ + ε)
        k = _unit(k)
        # S = s q̂ᵀ k̂
        sim = jnp.einsum("h d i, h d j -> h i j", q, k) * self.scale
        # A = softmax(S)
        attn = einx.softmax("h i [j]", sim)
        # o = v Aᵀ
        out = jnp.einsum("h i j, h d j -> h d i", attn, v)
        # not einx: einx cannot unflatten into a grid of varying rank
        out = out.reshape(self.heads * self.dim_head, *spatial)
        # y = W_out o
        return self.to_out(out)


class LinearAttention(eqx.Module):
    """Pre-norm linear attention, linear in the number of spatial positions.

    A memory-frugal alternative to `Attention` for higher-resolution stages,
    using the softmax-feature factorisation of Shen et al. (2018, "Efficient
    Attention"). Queries are softmaxed over the head dimension and keys over the
    positions, so the `n × n` attention matrix is never formed:

        Q = softmax_d(q),   K = softmax_n(k),
        C = K Vᵀ,   o = Cᵀ Q,   y = W_out o.

    Args:
        norm: Pre-norm GroupNorm.
        to_qkv: `1x1` conv producing the fused queries, keys and values `W_qkv`.
        to_out: `1x1` conv projecting back to `dim` channels `W_out`.
        heads: Number of attention heads `H`.
        dim_head: Channels per head `D_h`.

    Examples:
        A two-dimensional grid, shape-preserving:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import LinearAttention
        >>> attn = LinearAttention.init(16, 2, key=jr.PRNGKey(0), heads=2,
        ...                             dim_head=8)
        >>> attn(jnp.ones((16, 8, 8))).shape
        (16, 8, 8)

        A one-dimensional sequence of ten positions:

        >>> attn_1d = LinearAttention.init(8, 1, key=jr.PRNGKey(0), heads=2,
        ...                                dim_head=4)
        >>> attn_1d(jnp.ones((8, 10))).shape
        (8, 10)

        Composition with `vmap` over a batch of three fields:

        >>> import jax
        >>> jax.vmap(attn)(jnp.ones((3, 16, 8, 8))).shape
        (3, 16, 8, 8)
    """

    norm: eqx.nn.GroupNorm
    to_qkv: StandardizedConv
    to_out: StandardizedConv
    heads: int = eqx.field(static=True)
    dim_head: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        dim: int,
        num_spatial_dims: int,
        *,
        key: Array,
        heads: int = 4,
        dim_head: int = 32,
        groups: int = 8,
    ) -> LinearAttention:
        """Construct a linear-attention block.

        Args:
            dim: Channels `C` of the input and of the output.
            num_spatial_dims: Number of trailing spatial axes `d`.
            key: PRNG key, split between the `to_qkv` and `to_out` convolutions.
            heads: Number of attention heads `H`.
            dim_head: Channels per head `D_h`.
            groups: Requested GroupNorm group count, as set by `group_count`.

        Returns:
            The linear-attention block.
        """
        k1, k2 = jax.random.split(key)
        inner = heads * dim_head
        norm = eqx.nn.GroupNorm(groups=group_count(dim, groups), channels=dim)
        to_qkv = StandardizedConv.init(
            num_spatial_dims, dim, inner * 3, 1, key=k1, use_bias=False
        )
        to_out = StandardizedConv.init(num_spatial_dims, inner, dim, 1, key=k2)
        return cls(
            norm=norm, to_qkv=to_qkv, to_out=to_out, heads=heads, dim_head=dim_head
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply linear self-attention over the spatial positions.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The attention output `y` of the same shape as `x`, without the residual.
        """
        spatial = x.shape[1:]
        # h = Norm(x)
        h = self.norm(x)
        # [q, k, v] = W_qkv h, split into heads over the flattened positions
        qkv = einx.id("(t h d) ... -> t h d (...)", self.to_qkv(h), t=3, h=self.heads)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Q = softmax over the head dimension, K = softmax over the positions
        q = einx.softmax("h [d] n", q)
        k = einx.softmax("h d [n]", k)
        # C = K Vᵀ
        context = jnp.einsum("h d n, h e n -> h d e", k, v)
        # o = Cᵀ Q
        out = jnp.einsum("h d e, h d n -> h e n", context, q)
        # not einx: einx cannot unflatten into a grid of varying rank
        out = out.reshape(self.heads * self.dim_head, *spatial)
        # y = W_out o
        return self.to_out(out)


class WindowedAttention(eqx.Module):
    """Swin-style windowed multi-head self-attention with cosine similarity.

    Like `Attention`, but attention is computed *within* non-overlapping
    `window`-sized blocks of the spatial grid rather than globally, cutting the
    cost from `O(N²)` to `O(N window^d)` per call (Liu et al., 2021, "Swin
    Transformer"). Spatial extents need not be multiples of `window`: the grid
    is cyclically padded to the next multiple and cropped back, which is natural
    for the periodic fields these layers target. Use it in place of `Attention`
    when the grid is too large for global attention.

        windows(x) = partition(pad(W_qkv h)),
        o_b = softmax(s q̂_bᵀ k̂_b) v_b  for each window b,
        y = W_out crop(merge(o)).

    Args:
        norm: Pre-norm GroupNorm.
        to_qkv: `1x1` conv producing the fused queries, keys and values `W_qkv`.
        to_out: `1x1` conv projecting back to `dim` channels `W_out`.
        heads: Number of attention heads `H`.
        dim_head: Channels per head `D_h`.
        window: Side length `w` of the square or cubic attention window.
        scale: Fixed logit temperature `s` applied to the cosine similarity.

    Examples:
        A two-dimensional grid whose side is not a multiple of the window:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import WindowedAttention
        >>> attn = WindowedAttention.init(16, 2, window=4, key=jr.PRNGKey(0),
        ...                               heads=2, dim_head=8)
        >>> attn(jnp.ones((16, 12, 12))).shape
        (16, 12, 12)

        A one-dimensional grid of ten positions with windows of four:

        >>> attn_1d = WindowedAttention.init(8, 1, window=4, key=jr.PRNGKey(0),
        ...                                  heads=2, dim_head=4)
        >>> attn_1d(jnp.ones((8, 10))).shape
        (8, 10)

        Composition with `vmap` over a batch of three fields:

        >>> import jax
        >>> jax.vmap(attn)(jnp.ones((3, 16, 12, 12))).shape
        (3, 16, 12, 12)
    """

    norm: eqx.nn.GroupNorm
    to_qkv: StandardizedConv
    to_out: StandardizedConv
    heads: int = eqx.field(static=True)
    dim_head: int = eqx.field(static=True)
    window: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        dim: int,
        num_spatial_dims: int,
        *,
        window: int,
        key: Array,
        heads: int = 4,
        dim_head: int = 32,
        groups: int = 8,
        scale: float = 10.0,
    ) -> WindowedAttention:
        """Construct a windowed self-attention block.

        Args:
            dim: Channels `C` of the input and of the output.
            num_spatial_dims: Number of trailing spatial axes `d`.
            window: Side length `w` of the attention window, at least 1.
            key: PRNG key, split between the `to_qkv` and `to_out` convolutions.
            heads: Number of attention heads `H`.
            dim_head: Channels per head `D_h`.
            groups: Requested GroupNorm group count, as set by `group_count`.
            scale: Fixed logit temperature `s`.

        Returns:
            The windowed self-attention block.

        Raises:
            ValueError: If `window` is below 1.
        """
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}.")
        k1, k2 = jax.random.split(key)
        inner = heads * dim_head
        norm = eqx.nn.GroupNorm(groups=group_count(dim, groups), channels=dim)
        to_qkv = StandardizedConv.init(
            num_spatial_dims, dim, inner * 3, 1, key=k1, use_bias=False
        )
        to_out = StandardizedConv.init(num_spatial_dims, inner, dim, 1, key=k2)
        return cls(
            norm=norm,
            to_qkv=to_qkv,
            to_out=to_out,
            heads=heads,
            dim_head=dim_head,
            window=window,
            scale=scale,
        )

    def __call__(self, x: Float[Array, "C *spatial"]) -> Float[Array, "C *spatial"]:
        """Apply attention within each window of the spatial grid.

        Args:
            x: Field `x ∈ ℝ^(C×*spatial)`.

        Returns:
            The attention output `y` of the same shape as `x`, without the residual.
        """
        spatial = x.shape[1:]
        # [q, k, v] = W_qkv Norm(x)
        qkv = self.to_qkv(self.norm(x))
        # the grid is periodic, so each axis is padded cyclically to a window multiple
        pads = [(0, 0)] + [(0, (-s) % self.window) for s in spatial]
        qkv = jnp.pad(qkv, pads, mode="wrap")
        windows, counts = _window_partition(qkv, self.window)
        # split the channel axis into (qkv, heads, dim_head), keeping windows last
        windows = einx.id(
            "(t h d) b m -> t h d b m",
            windows,
            t=3,
            h=self.heads,
            d=self.dim_head,
        )
        q, k, v = windows[0], windows[1], windows[2]
        # q̂ = q / (‖q‖₂ + ε), with the norm over the head dimension
        q = _unit(q)
        # k̂ = k / (‖k‖₂ + ε)
        k = _unit(k)
        # S_b = s q̂_bᵀ k̂_b
        sim = jnp.einsum("h d b i, h d b j -> h b i j", q, k) * self.scale
        # A_b = softmax(S_b)
        attn = einx.softmax("h b i [j]", sim)
        # o_b = v_b A_bᵀ
        out = jnp.einsum("h b i j, h d b j -> h d b i", attn, v)
        out = einx.id("h d b m -> (h d) b m", out)
        # merge the windows back onto the padded grid
        out = _window_merge(out, counts, self.window)
        # crop the cyclic padding
        out = out[(slice(None), *(slice(0, s) for s in spatial))]
        # y = W_out o
        return self.to_out(out)


__all__ = ["Attention", "LinearAttention", "WindowedAttention"]
