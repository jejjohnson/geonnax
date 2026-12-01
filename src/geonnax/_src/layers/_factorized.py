"""Low-rank tensor factorizations for spectral-operator weights.

The spectral weights of an FNO form a large tensor `(C_in, C_out, *modes, 2)`,
whose trailing axis holds the real and imaginary parts, and they dominate its
parameter count. This module provides the dense tensor and the CP, Tucker and
Tensor-Train forms, each an `eqx.Module` whose `reconstruct` rebuilds the full
real tensor for the spectral layer.

References:
    Kossaifi et al. (2023), "Multi-Grid Tensorized Fourier Neural Operator".
    Kolda & Bader (2009), "Tensor Decompositions and Applications".
"""

from __future__ import annotations

import math
import string
from typing import Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


Factorization = Literal["dense", "cp", "tucker", "tt"]


def _einsum_letters(n: int, *, skip: str = "") -> list[str]:
    """Return `n` distinct single-character einsum indices, avoiding `skip`."""
    pool = [c for c in string.ascii_lowercase if c not in skip]
    if n > len(pool):
        raise ValueError(f"Cannot allocate {n} einsum indices.")
    return pool[:n]


def _resolve_rank(rank: float | int, full: int) -> int:
    """Resolve a fractional (`0 < rank <= 1`) or absolute rank against `full`."""
    if isinstance(rank, float) and 0.0 < rank <= 1.0:
        # r = max(1, ⌈ρ · full⌉) for a fraction ρ
        return max(1, math.ceil(rank * full))
    r = int(rank)
    if r < 1:
        raise ValueError(f"rank must be >= 1, got {rank}.")
    # r = min(rank, full), so a rank never exceeds the mode size
    return min(r, full)


class DenseTensor(eqx.Module):
    """A full, un-factorised tensor `T`.

    The tensor is stored as it is, with no low-rank structure, so `reconstruct`
    returns the stored array.

    Args:
        array: The stored tensor `T ∈ ℝ^shape`.

    Examples:
        A dense tensor of shape `(3, 4)` reconstructs to itself:

        >>> import jax.random as jr
        >>> from geonnax.layers import DenseTensor
        >>> t = DenseTensor.init((3, 4), key=jr.key(0))
        >>> t.reconstruct().shape
        (3, 4)

        Composition with `jit`:

        >>> import jax
        >>> jax.jit(lambda m: m.reconstruct())(t).shape
        (3, 4)

        A rescaled draw has the requested standard deviation:

        >>> big = DenseTensor.init((64, 64), key=jr.key(1), scale=2.0)
        >>> bool(abs(float(big.reconstruct().std()) - 2.0) < 0.1)
        True
    """

    array: Float[Array, "..."]

    @classmethod
    def init(
        cls, shape: tuple[int, ...], *, key: Array, scale: float = 1.0
    ) -> DenseTensor:
        """Construct a dense tensor with i.i.d. normal entries.

        Args:
            shape: Shape of the tensor `T`.
            key: PRNG key for the draw.
            scale: Standard deviation `s` of the entries.

        Returns:
            The tensor `T = s · ε`, with `ε ~ 𝒩(0, I)`.
        """
        # T = s · ε,  ε ~ 𝒩(0, I)
        return cls(array=scale * jax.random.normal(key, shape))

    def reconstruct(self) -> Float[Array, "..."]:
        """Return the stored tensor `T`."""
        return self.array


class CPTensor(eqx.Module):
    """Canonical-Polyadic (CP / PARAFAC) factorization.

    Represents `T[i₀, …, i_{n-1}] = ∑_r ∏_k F_k[i_k, r]`, with one factor matrix
    `F_k ∈ ℝ^(d_k×R)` per mode.

    Args:
        factors: One `(d_k, R)` factor `F_k` per tensor mode.
        shape: The reconstructed tensor shape `(d_0, …)`, static.
        rank: The CP rank `R`, static.

    Examples:
        A rank-2 CP tensor of shape `(3, 4, 5)` reconstructs to that shape:

        >>> import jax, jax.random as jr
        >>> from geonnax.layers import CPTensor
        >>> cp = CPTensor.init((3, 4, 5), key=jr.key(0), rank=2)
        >>> cp.reconstruct().shape
        (3, 4, 5)

        An absolute rank is capped at the largest mode size:

        >>> CPTensor.init((3, 4), key=jr.key(0), rank=100).rank
        4

        Composition with `jit`:

        >>> jax.jit(lambda m: m.reconstruct())(cp).shape
        (3, 4, 5)
    """

    factors: list[Float[Array, "dim rank"]]
    shape: tuple[int, ...] = eqx.field(static=True)
    rank: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        shape: tuple[int, ...],
        *,
        key: Array,
        rank: float | int = 0.5,
        scale: float = 1.0,
    ) -> CPTensor:
        """Construct a CP tensor whose reconstruction has about `scale` std.

        Args:
            shape: Shape of the reconstructed tensor.
            key: PRNG key.
            rank: Fractional or absolute CP rank `R`.
            scale: Target element standard deviation `σ` of the reconstruction.

        Returns:
            The CP tensor whose factors are drawn with std `s`.
        """
        r = _resolve_rank(rank, max(shape))
        n = len(shape)
        # Each reconstructed entry sums r products of n factor entries; choosing
        # per-factor std s gives reconstruction std ~ sqrt(r) * s**n.
        # s = (σ / √R)^(1/n)
        s = (scale / math.sqrt(r)) ** (1.0 / n)
        keys = jax.random.split(key, n)
        # F_k = s · ε_k,  ε_k ~ 𝒩(0, I)
        factors = [
            s * jax.random.normal(k, (d, r)) for d, k in zip(shape, keys, strict=True)
        ]
        return cls(factors=factors, shape=shape, rank=r)

    def reconstruct(self) -> Float[Array, "..."]:
        """Rebuild `T` by summing the rank-one products of the factors."""
        n = len(self.factors)
        # the rank index is `z`, so no mode letter may take it
        modes = _einsum_letters(n, skip="z")
        lhs = ", ".join(f"{m}z" for m in modes)
        # T[i₀, …] = ∑_z ∏_k F_k[i_k, z]
        return jnp.einsum(f"{lhs} -> {''.join(modes)}", *self.factors)


class TuckerTensor(eqx.Module):
    """Tucker factorization: a small core contracted with per-mode factor matrices.

    Represents `T = G ×₀ U₀ ×₁ U₁ ⋯` with `U_k ∈ ℝ^(d_k×R_k)` and core
    `G ∈ ℝ^(R_0×⋯×R_{n-1})`.

    Args:
        core: The core tensor `G` of shape `(R_0, …, R_{n-1})`.
        factors: Per-mode factor matrices `U_k` of shape `(d_k, R_k)`.
        shape: The reconstructed tensor shape `(d_0, …)`, static.

    Examples:
        Rank halves each mode of a `(4, 5, 6)` tensor, rounded up:

        >>> import jax, jax.random as jr
        >>> from geonnax.layers import TuckerTensor
        >>> tk = TuckerTensor.init((4, 5, 6), key=jr.key(0), rank=0.5)
        >>> [f.shape for f in tk.factors]
        [(4, 2), (5, 3), (6, 3)]

        The reconstruction has the full shape:

        >>> tk.reconstruct().shape
        (4, 5, 6)

        Composition with `jit`:

        >>> jax.jit(lambda m: m.reconstruct())(tk).shape
        (4, 5, 6)
    """

    core: Float[Array, "..."]
    factors: list[Float[Array, "dim rank"]]
    shape: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        shape: tuple[int, ...],
        *,
        key: Array,
        rank: float | int = 0.5,
        scale: float = 1.0,
    ) -> TuckerTensor:
        """Construct a Tucker tensor with orthonormal-ish factors.

        Args:
            shape: Shape of the reconstructed tensor.
            key: PRNG key.
            rank: Fractional or absolute rank `R_k` per mode.
            scale: Standard deviation of the core, which sets the reconstruction
                scale.

        Returns:
            The Tucker tensor with factors `U_k` and a core `G`.
        """
        ranks = tuple(_resolve_rank(rank, d) for d in shape)
        n = len(shape)
        keys = jax.random.split(key, n + 1)
        # Orthonormal columns keep the factor maps norm-preserving, so the core
        # std (scaled below) controls the reconstruction scale.
        factors = []
        for d, rk, k in zip(shape, ranks, keys[:-1], strict=True):
            # ε_k ~ 𝒩(0, I) and U_k = Q(ε_k), the orthonormal Q of its QR factor
            mat = jax.random.normal(k, (d, rk))
            q, _ = jnp.linalg.qr(mat) if d >= rk else (mat, None)
            factors.append(q[:, :rk] if d >= rk else mat)
        # G = s · ε,  ε ~ 𝒩(0, I)
        core = scale * jax.random.normal(keys[-1], ranks)
        return cls(core=core, factors=factors, shape=shape)

    def reconstruct(self) -> Float[Array, "..."]:
        """Contract the core with every factor matrix in one einsum."""
        n = len(self.factors)
        core_idx = _einsum_letters(n, skip="")
        mode_idx = _einsum_letters(n, skip="".join(core_idx))
        operands = [self.core, *self.factors]
        terms = ["".join(core_idx)]
        terms += [f"{mode_idx[k]}{core_idx[k]}" for k in range(n)]
        out = "".join(mode_idx)
        # T[i₀, …] = ∑_r G[r₀, …] ∏_k U_k[i_k, r_k]
        return jnp.einsum(f"{', '.join(terms)} -> {out}", *operands)


class TTTensor(eqx.Module):
    """Tensor-Train (Matrix-Product) factorization.

    Represents `T[i₀, …, i_{n-1}] = G₀[i₀] G₁[i₁] ⋯ G_{n-1}[i_{n-1}]` with cores
    `G_k ∈ ℝ^(r_k×d_k×r_{k+1})` and boundary ranks `r_0 = r_n = 1`.

    Args:
        cores: The TT cores `G_k`.
        shape: The reconstructed tensor shape `(d_0, …)`, static.
        ranks: The full TT-rank sequence `(1, r_1, …, 1)`, static.

    Examples:
        A TT tensor of shape `(2, 3, 4)` with bond rank 2 has bonds `(1, 2, 2, 1)`:

        >>> import jax, jax.random as jr
        >>> from geonnax.layers import TTTensor
        >>> tt = TTTensor.init((2, 3, 4), key=jr.key(0), rank=2)
        >>> tt.ranks
        (1, 2, 2, 1)

        The reconstruction has the full shape:

        >>> tt.reconstruct().shape
        (2, 3, 4)

        Composition with `jit`:

        >>> jax.jit(lambda m: m.reconstruct())(tt).shape
        (2, 3, 4)
    """

    cores: list[Float[Array, "r_left dim r_right"]]
    shape: tuple[int, ...] = eqx.field(static=True)
    ranks: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        shape: tuple[int, ...],
        *,
        key: Array,
        rank: float | int = 0.5,
        scale: float = 1.0,
    ) -> TTTensor:
        """Construct a TT tensor that honours the TT-rank upper bounds.

        Args:
            shape: Shape of the reconstructed tensor.
            key: PRNG key.
            rank: Fractional or absolute bond rank, capped at each bond's maximum.
            scale: Target element standard deviation `σ` of the reconstruction.

        Returns:
            The TT tensor with cores `G_k`.
        """
        n = len(shape)
        # Maximal bond rank between split k|k+1 is min(prod left, prod right).
        bonds = [1]
        for k in range(1, n):
            left = math.prod(shape[:k])
            right = math.prod(shape[k:])
            bonds.append(_resolve_rank(rank, min(left, right)))
        bonds.append(1)
        ranks = tuple(bonds)
        keys = jax.random.split(key, n)
        # Per-core std chosen so the chained product keeps ~unit-ish scale.
        # s = σ^(1/n)
        s = scale ** (1.0 / n)
        # G_i = s · ε_i / √r_i,  ε_i ~ 𝒩(0, I)
        cores = [
            s
            * jax.random.normal(k, (ranks[i], shape[i], ranks[i + 1]))
            / math.sqrt(ranks[i])
            for i, k in enumerate(keys)
        ]
        return cls(cores=cores, shape=shape, ranks=ranks)

    def reconstruct(self) -> Float[Array, "..."]:
        """Contract the cores left to right over the shared bond indices."""
        # G₀ has a unit left bond, so its leading axis is dropped
        res = einx.id("1 d r -> d r", self.cores[0])
        for k in range(1, len(self.cores)):
            # G_k ∈ ℝ^(r_k×d_k×r_{k+1})
            core = self.cores[k]
            r_left, _, r_right = core.shape
            # M ← M G_k, contracting the shared bond r_k
            # not einx: the leading axes are the modes so far, of varying count
            res = res.reshape(-1, r_left) @ einx.id("a b c -> a (b c)", core)
            # not einx: as above
            res = res.reshape(-1, r_right)
        # not einx: the flattened mode product is restored to `shape`
        return res.reshape(self.shape)


def init_factorized_tensor(
    shape: tuple[int, ...],
    factorization: Factorization,
    *,
    key: Array,
    rank: float | int = 0.5,
    scale: float = 1.0,
) -> DenseTensor | CPTensor | TuckerTensor | TTTensor:
    """Construct a factorized tensor of the requested kind.

    Args:
        shape: Target reconstructed shape.
        factorization: One of `"dense"`, `"cp"`, `"tucker"`, `"tt"`.
        key: PRNG key.
        rank: Fractional (`0 < rank <= 1`) or absolute rank for the low-rank
            forms; ignored for `"dense"`.
        scale: Target element standard deviation of the reconstruction.

    Returns:
        The corresponding factorized-tensor module.

    Raises:
        ValueError: If `factorization` is unknown.

    Examples:
        All forms reconstruct the requested shape, and the low-rank ones store
        far fewer parameters than dense:

        >>> import jax, jax.random as jr, equinox as eqx
        >>> from geonnax.layers import init_factorized_tensor
        >>> shape = (8, 8, 16, 16, 2)
        >>> def n_params(t):
        ...     leaves = jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_array))
        ...     return sum(x.size for x in leaves)
        >>> dense = init_factorized_tensor(shape, "dense", key=jr.PRNGKey(0))
        >>> cp = init_factorized_tensor(shape, "cp", key=jr.PRNGKey(0), rank=0.25)
        >>> dense.reconstruct().shape == cp.reconstruct().shape == shape
        True
        >>> n_params(cp) < n_params(dense)
        True

        Composition with `jit`, over a factorization chosen at trace time:

        >>> tt = init_factorized_tensor((4, 4), "tt", key=jr.PRNGKey(0), rank=2)
        >>> jax.jit(lambda m: m.reconstruct())(tt).shape
        (4, 4)

        An unknown factorization raises:

        >>> init_factorized_tensor(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     (4, 4), "svd", key=jr.PRNGKey(0))
        Traceback (most recent call last):
        ValueError: factorization must be 'dense', 'cp', 'tucker', or 'tt', got 'svd'.
    """
    if factorization == "dense":
        return DenseTensor.init(shape, key=key, scale=scale)
    if factorization == "cp":
        return CPTensor.init(shape, key=key, rank=rank, scale=scale)
    if factorization == "tucker":
        return TuckerTensor.init(shape, key=key, rank=rank, scale=scale)
    if factorization == "tt":
        return TTTensor.init(shape, key=key, rank=rank, scale=scale)
    raise ValueError(
        f"factorization must be 'dense', 'cp', 'tucker', or 'tt', got "
        f"{factorization!r}."
    )


__all__ = [
    "CPTensor",
    "DenseTensor",
    "Factorization",
    "TTTensor",
    "TuckerTensor",
    "init_factorized_tensor",
]
