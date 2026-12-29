"""Manifold neural operators, an FNO in a fixed domain's own spectral basis.

The FNO's FFT is replaced by a frozen `BasisTransform` built once for the domain,
which may be a mesh, a region or any table with quadrature weights.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
from jaxtyping import Array, Float

from geonnax._src.layers._basis_conv import BasisSpectralConv, BasisTransform
from geonnax._src.layers._primitives import pointwise


class ManifoldNOBlock(eqx.Module):
    """One manifold-operator layer: a basis spectral conv plus a pointwise skip.

    The block computes `y = σ(𝒦(h; T) + W h)`, with `𝒦` a `BasisSpectralConv` in
    the shared transform `T`, passed at call time as `SphericalFNOBlock` takes its
    SHT, and `W` a `1×1` channel mix over the point axis. Without the activation
    the block is linear.

    Args:
        spectral: Per-mode channel mixing in the basis, `𝒦`.
        pointwise: Local `1×1` channel-mixing skip, `W`, a 1-D `eqx.nn.Conv`.
        activation: Pointwise nonlinearity `σ`, static.
        use_activation: Whether to apply `σ`, static; `False` for a linear final
            block.

    Examples:
        A block on the 162 vertices of an icosphere with 9 modes:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from functax.geometry import icosphere
        >>> from geonnax.layers import BasisTransform
        >>> from geonnax.operators import ManifoldNOBlock
        >>> transform = BasisTransform.from_mesh(*icosphere(2), num_basis=9)
        >>> blk = ManifoldNOBlock.init(8, transform.n_modes, key=jr.PRNGKey(0))
        >>> blk(jnp.ones((8, 162)), transform).shape
        (8, 162)

        A linear block, with no activation, keeps the shape too:

        >>> lin = ManifoldNOBlock.init(
        ...     8, transform.n_modes, key=jr.PRNGKey(0), use_activation=False
        ... )
        >>> lin(jnp.ones((8, 162)), transform).shape
        (8, 162)

        Composition with `vmap` over a batch, with the transform shared:

        >>> import jax
        >>> batched = jax.vmap(blk, in_axes=(0, None))
        >>> batched(jnp.ones((4, 8, 162)), transform).shape
        (4, 8, 162)
    """

    spectral: BasisSpectralConv
    pointwise: eqx.nn.Conv
    activation: Callable[[Array], Array] = eqx.field(static=True)
    use_activation: bool = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        channels: int,
        n_modes: int,
        *,
        key: Array,
        activation: Callable[[Array], Array] = jax.nn.gelu,
        use_activation: bool = True,
    ) -> ManifoldNOBlock:
        """Construct a block at fixed channel width `C`.

        Args:
            channels: Channel width `C`, for input and output.
            n_modes: Number of basis modes `M`, the `transform.n_modes`.
            key: PRNG key.
            activation: Pointwise nonlinearity `σ`.
            use_activation: Whether to apply `σ`.

        Returns:
            A `ManifoldNOBlock`.

        Raises:
            ValueError: If `channels` or `n_modes` is below 1.

        Examples:
            >>> import jax.random as jr
            >>> from geonnax.operators import ManifoldNOBlock
            >>> ManifoldNOBlock.init(4, 9, key=jr.PRNGKey(0)).spectral.weight.shape
            (9, 4, 4)
        """
        k_sp, k_pw = jax.random.split(key)
        spectral = BasisSpectralConv.init(channels, channels, n_modes, key=k_sp)
        skip = pointwise(1, channels, channels, key=k_pw)
        return cls(
            spectral=spectral,
            pointwise=skip,
            activation=activation,
            use_activation=use_activation,
        )

    def __call__(
        self, x: Float[Array, "C N"], transform: BasisTransform
    ) -> Float[Array, "C N"]:
        """Apply the block to one `(C, N)` example.

        Args:
            x: Field `x ∈ ℝ^(C×N)` at the transform's points.
            transform: The shared `BasisTransform`, `T`.

        Returns:
            The field `y ∈ ℝ^(C×N)`.
        """
        # h = 𝒦(x; T) + W x
        h = self.spectral(x, transform) + self.pointwise(x)
        # y = σ(h), or y = h for a linear block
        return self.activation(h) if self.use_activation else h


class ManifoldNO(eqx.Module):
    """Manifold neural operator: lifting, basis blocks and projection.

    This is the Neural Operator on Riemannian Manifolds (NORM; Chen et al. 2024),
    generalised from the Laplace–Beltrami eigenbasis to any precomputed basis. The
    FNO's FFT is replaced by a frozen `BasisTransform` built once for the domain:

    - cotangent Laplace–Beltrami eigenvectors of a triangle mesh
      (`BasisTransform.from_mesh`, the NORM basis), for an ice-sheet mesh or an
      icosphere;
    - region Slepian functions on the sphere (`BasisTransform.from_slepian`), for
      an ocean basin as a spherical polygon. This variant is new to geonnax: the
      basis is concentrated on the region, so no regridding and no land mask is
      needed;
    - any other table with quadrature weights (`BasisTransform.from_matrix`), e.g.
      EOFs or graph-Laplacian eigenvectors.

    The structure is the FNO's: lift to a hidden width, apply `ManifoldNOBlock`
    layers, then project. One transform is shared by every block. The weights are
    tied to this domain's modes, so the operator does not transfer to another
    geometry. Evaluating the output at query points other than the input points is
    a planned follow-up; version 1 keeps input and output points equal.

    With `P` the lifting, `𝒦_ℓ` the `BasisSpectralConv` and `W_ℓ` the `1×1` skip of
    block `ℓ`, `Q₁, Q₂` the projection and `σ` the activation,

        h₀ = P u,    h_ℓ = σ(𝒦_ℓ(h_{ℓ-1}; T) + W_ℓ h_{ℓ-1}),    y = Q₂ σ(Q₁ h_L),

    where the last block is linear (no `σ`), as in `FNO`. Each `𝒦_ℓ` analyses into
    the `M` modes of the shared transform `T`, mixes channels with one matrix per
    mode and synthesises back at the same `N` points.

    Algorithm:
        1. Lift the input, `h₀ = P u`.
        2. For each block `ℓ = 1, …, L`, apply `h_ℓ = σ(𝒦_ℓ(h_{ℓ-1}; T) + W_ℓ h_{ℓ-1})`,
           with no `σ` in the last block.
        3. Project, `y = Q₂ σ(Q₁ h_L)`.

    The transform's tables are read through `jax.lax.stop_gradient`, and
    `geonnax.layers.trainable_filter` keeps them out of an optimiser with weight
    decay. The operator takes one `(C_in, N)` field at a time; batch it with
    `jax.vmap`.

    Args:
        lifting: Pointwise map `P`, from `C_in` to `C_hidden` channels.
        blocks: The `ManifoldNOBlock` layers, `ℓ = 1, …, L`.
        proj1: First projection `Q₁`, from `C_hidden` to the projection width.
        proj2: Second projection `Q₂`, from the projection width to `C_out`.
        transform: The shared, frozen `BasisTransform` `T`, with `N` points in and
            out.
        activation: Pointwise nonlinearity `σ`, static.
        in_channels: Input channels `C_in`, static.
        out_channels: Output channels `C_out`, static.
        hidden_channels: Channel width `C_hidden` of the blocks, static.

    Examples:
        On the Laplace–Beltrami eigenbasis of a mesh (NORM), here the 162 vertices
        of an icosphere with the 9 modes of degree `l ≤ 2`:

        >>> import jax, jax.numpy as jnp, jax.random as jr
        >>> from functax.geometry import icosphere
        >>> from geonnax.layers import BasisTransform
        >>> from geonnax.operators import ManifoldNO
        >>> transform = BasisTransform.from_mesh(*icosphere(2), num_basis=9)
        >>> op = ManifoldNO.init(3, 1, transform, key=jr.PRNGKey(0),
        ...                      hidden_channels=16, n_layers=3)
        >>> op(jnp.ones((3, 162))).shape
        (1, 162)

        Batched with `vmap`:

        >>> jax.vmap(op)(jnp.ones((4, 3, 162))).shape
        (4, 1, 162)

        On a region Slepian basis of a 60° polar cap:

        >>> from functax.basis.slepian import slepian_region_basis
        >>> from functax.geometry import gauss_legendre_grid
        >>> points, weights = gauss_legendre_grid(12)
        >>> cap = points[:, 2] > 0.5
        >>> basis = slepian_region_basis(5, points[cap], weights[cap])
        >>> transform = BasisTransform.from_slepian(basis, points[cap], weights[cap])
        >>> op = ManifoldNO.init(2, 2, transform, key=jr.PRNGKey(0),
        ...                      hidden_channels=8, n_layers=2)
        >>> op(jnp.ones((2, 96))).shape
        (2, 96)

    References:
        Chen, Liu, Meng, Chen, Liu & Li (2024), "Learning Neural Operators on
        Riemannian Manifolds", National Science Open; arXiv:2302.08166.
        Simons, Dahlen & Wieczorek (2006), "Spatiospectral Concentration on a
        Sphere", SIAM Review 48(3), 504–536.
    """

    lifting: eqx.nn.Conv
    blocks: list[ManifoldNOBlock]
    proj1: eqx.nn.Conv
    proj2: eqx.nn.Conv
    transform: BasisTransform
    activation: Callable[[Array], Array] = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        transform: BasisTransform,
        *,
        key: Array,
        hidden_channels: int = 32,
        n_layers: int = 4,
        projection_channels: int | None = None,
        activation: Callable[[Array], Array] = jax.nn.gelu,
    ) -> ManifoldNO:
        """Construct a manifold neural operator on `transform`'s domain.

        Args:
            in_channels: Number of input channels `C_in`.
            out_channels: Number of output channels `C_out`.
            transform: The shared `BasisTransform`. Its synthesis must target the
                analysis points (`N_out = N`) so the blocks stack.
            key: PRNG key.
            hidden_channels: Channel width `C_hidden` of the blocks.
            n_layers: Number of blocks `L`.
            projection_channels: Hidden width of the projection MLP, which defaults
                to `C_hidden`.
            activation: Pointwise nonlinearity `σ`.

        Returns:
            A `ManifoldNO`.

        Raises:
            ValueError: If `n_layers < 1` or the transform's output points differ
                from its input points.

        Examples:
            >>> import jax.numpy as jnp, jax.random as jr
            >>> from geonnax.layers import BasisTransform
            >>> from geonnax.operators import ManifoldNO
            >>> phi, _ = jnp.linalg.qr(jr.normal(jr.PRNGKey(0), (50, 6)))
            >>> transform = BasisTransform.from_matrix(phi, jnp.ones(50))
            >>> op = ManifoldNO.init(1, 1, transform, key=jr.PRNGKey(1), n_layers=2)
            >>> len(op.blocks), op.hidden_channels
            (2, 32)
        """
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        n_in = transform.analysis.shape[1]
        n_out = transform.synthesis.shape[0]
        if n_out != n_in:
            raise ValueError(
                "transform must synthesise at its analysis points so the blocks "
                f"stack (N_out == N); got N = {n_in}, N_out = {n_out}."
            )
        projection_channels = projection_channels or hidden_channels

        k_lift, k_p1, k_p2, k_blocks = jax.random.split(key, 4)
        lifting = pointwise(1, in_channels, hidden_channels, key=k_lift)
        bkeys = jax.random.split(k_blocks, n_layers)
        blocks = [
            ManifoldNOBlock.init(
                hidden_channels,
                transform.n_modes,
                key=bkeys[i],
                activation=activation,
                # the last block stays linear before projection, as in FNO
                use_activation=i < n_layers - 1,
            )
            for i in range(n_layers)
        ]
        proj1 = pointwise(1, hidden_channels, projection_channels, key=k_p1)
        proj2 = pointwise(1, projection_channels, out_channels, key=k_p2)
        return cls(
            lifting=lifting,
            blocks=blocks,
            proj1=proj1,
            proj2=proj2,
            transform=transform,
            activation=activation,
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
        )

    def __call__(self, u: Float[Array, "C_in N"]) -> Float[Array, "C_out N"]:
        """Apply the operator to one `(C_in, N)` example.

        Args:
            u: Field `u ∈ ℝ^(C_in×N)` at the transform's points.

        Returns:
            The field `y ∈ ℝ^(C_out×N)`.
        """
        # h₀ = P u
        h = self.lifting(u)
        # --- basis blocks ---
        for block in self.blocks:
            # h ← σ(𝒦(h; T) + W h)
            h = block(h, self.transform)
        # --- projection ---
        # z = σ(Q₁ h)
        h = self.activation(self.proj1(h))
        # y = Q₂ z
        return self.proj2(h)
