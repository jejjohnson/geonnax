"""Spectral convolution in a precomputed basis, generalising spherical harmonics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from functax.basis.eigen import cotangent_laplacian_eigpairs
from jaxtyping import Array, Float, Int


if TYPE_CHECKING:
    from functax.basis.slepian import SlepianBasis


def _check_table(name: str, table: Array, n_modes: int | None = None) -> None:
    """Check that `table` is rank 2, `(points, modes)`, with `n_modes` columns."""
    if table.ndim != 2:
        raise ValueError(f"{name} must be rank 2 (points, modes); got {table.shape}.")
    if n_modes is not None and table.shape[1] != n_modes:
        raise ValueError(
            f"{name} must have {n_modes} modes (columns); got {table.shape}."
        )


class BasisTransform(eqx.Module):
    """Frozen analysis and synthesis pair for a precomputed basis.

    Holds the analysis matrix `A = Φᵀ diag(w)`, shape `(M, N)`, and the synthesis
    matrix `Φ_out`, shape `(N_out, M)`, for a basis `Φ ∈ ℝ^(N×M)` sampled at `N`
    points with quadrature weights `w ∈ ℝ^N`. Both are array leaves read through
    `jax.lax.stop_gradient`, so their gradient is zero. Weight decay would still
    shrink them: leave them out of the optimiser with `trainable_filter`. Build one
    transform and share it across every `BasisSpectralConv` of a model.

    For a `w`-orthonormal basis (`Φᵀ diag(w) Φ = I`) with `Φ_out = Φ`,
    `inverse(forward(u))` is the orthogonal projection of `u` onto `span(Φ)`, so it
    reproduces any field already in that span.

    Pseudocode:

    ```text
    # â = u Aᵀ,  shapes (C, N) → (C, M), with â_m ≈ ⟨u, φ_m⟩_w
    forward(u):  â = u Aᵀ
    # y = â Φ_outᵀ,  shapes (C, M) → (C, N_out)
    inverse(â):  y = â Φ_outᵀ
    ```

    Args:
        analysis: `(M, N)` analysis matrix `Φᵀ diag(w)`. See `from_slepian` for the
            non-orthonormal Slepian case.
        synthesis: `(N_out, M)` basis evaluated at the output points.
        n_modes: Number of modes `M`.

    References:
        Chen et al. (2024), "Learning Neural Operators on Riemannian Manifolds",
        National Science Open; arXiv:2302.08166.
        Simons, Dahlen & Wieczorek (2006), "Spatiospectral Concentration on a
        Sphere", SIAM Review 48(3), 504–536.

    Examples:
        A `w`-orthonormal basis reproduces fields in its span:

        >>> import jax.numpy as jnp, jax.random as jr
        >>> from geonnax.layers import BasisTransform
        >>> phi, _ = jnp.linalg.qr(jr.normal(jr.PRNGKey(0), (50, 6)))
        >>> transform = BasisTransform.from_matrix(phi, jnp.ones(50))
        >>> u = jr.normal(jr.PRNGKey(1), (2, 6)) @ phi.T
        >>> transform.forward(u).shape
        (2, 6)
        >>> bool(jnp.allclose(transform.inverse(transform.forward(u)), u, atol=1e-5))
        True

        A Slepian basis of a 60° polar cap, analysed over the cap and
        synthesised anywhere on the sphere:

        >>> from functax.basis.slepian import slepian_region_basis
        >>> from functax.geometry import gauss_legendre_grid
        >>> points, weights = gauss_legendre_grid(12)
        >>> cap = points[:, 2] > 0.5
        >>> basis = slepian_region_basis(5, points[cap], weights[cap])
        >>> transform = BasisTransform.from_slepian(
        ...     basis, points[cap], weights[cap], points_out_xyz=points)
        >>> transform.analysis.shape, transform.synthesis.shape
        ((9, 96), (288, 9))
    """

    analysis: Float[Array, "M N"] = eqx.field(metadata={"trainable": False})
    synthesis: Float[Array, "N_out M"] = eqx.field(metadata={"trainable": False})
    n_modes: int = eqx.field(static=True)

    @classmethod
    def from_matrix(
        cls,
        phi: Float[Array, "N M"],
        weights: Float[Array, " N"],
        phi_out: Float[Array, "N_out M"] | None = None,
    ) -> BasisTransform:
        """Build the transform from a basis table and quadrature weights.

        `A = Φᵀ diag(w)` and `Φ_out = phi_out`, which defaults to `Φ`, so the output
        sits at the input points. The analysis is the quadrature

            â_m = ∑_n w_n φ_m(x_n) u(x_n) ≈ ⟨u, φ_m⟩,

        which inverts the synthesis only when `Φ` is `w`-orthonormal. This
        constructor does not orthonormalise.

        Args:
            phi: `(N, M)` basis `Φ` at the `N` input points.
            weights: `(N,)` quadrature (mass) weights `w`, with `∑_n w_n g(x_n) ≈ ∫ g`.
            phi_out: `(N_out, M)` the same basis at the output points; defaults to
                `phi`.

        Returns:
            A `BasisTransform` with `M` modes.

        Raises:
            ValueError: If `phi` is not rank 2, `weights` is not `(N,)`, or `phi_out`
                does not have `M` columns.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.layers import BasisTransform
            >>> transform = BasisTransform.from_matrix(jnp.eye(4)[:, :3], jnp.ones(4))
            >>> transform.n_modes, transform.synthesis.shape
            (3, (4, 3))
        """
        phi = jnp.asarray(phi)
        weights = jnp.asarray(weights)
        _check_table("phi", phi)
        if weights.shape != phi.shape[:1]:
            raise ValueError(f"weights must be ({phi.shape[0]},); got {weights.shape}.")
        n_modes = int(phi.shape[1])
        phi_out = phi if phi_out is None else jnp.asarray(phi_out)
        _check_table("phi_out", phi_out, n_modes)
        # A = Φᵀ diag(w)
        analysis = einx.multiply("n m, n -> m n", phi, weights)
        return cls(analysis=analysis, synthesis=phi_out, n_modes=n_modes)

    @classmethod
    def from_slepian(
        cls,
        basis: SlepianBasis,
        points_xyz: Float[Array, "N 3"],
        weights: Float[Array, " N"],
        points_out_xyz: Float[Array, "N_out 3"] | None = None,
    ) -> BasisTransform:
        """Build the transform from a region Slepian basis.

        `points_xyz` and `weights` should be a quadrature over the **region**, for
        example the one passed to `slepian_region_basis`. Slepian functions are
        orthonormal over the whole sphere but only orthogonal over the region, with
        `∑_n w_n g_k(x_n) g_j(x_n) = λ_k δ_kj` (their concentrations; Simons et al.
        2006). The analysis is the plain region-weighted projection

            A = Φᵀ diag(w),    A Φ = diag(λ),

        with no per-mode normalisation. A round trip `inverse(forward(u))` therefore
        maps coefficients `c_k` to `λ_k c_k`. It attenuates weakly concentrated
        modes by `λ_k`, which acts as a soft concentration taper, and is not the
        identity on the Slepian span. For an exact round trip, normalise `Φ` yourself,
        for example by dividing each column by `√λ_k`, and build the transform with
        `from_matrix`.

        The synthesis evaluates the basis with `basis.evaluate` at `points_out_xyz`,
        which defaults to `points_xyz` and may be any points on the sphere.

        Args:
            basis: A `SlepianBasis`, anything with `evaluate(xyz) -> (N, K)`.
            points_xyz: `(N, 3)` unit vectors of the region quadrature.
            weights: `(N,)` region quadrature weights.
            points_out_xyz: `(N_out, 3)` unit vectors for the output.

        Returns:
            A `BasisTransform` with `K = basis.num_modes` modes.

        Raises:
            ValueError: If the points are not `(N, 3)` or `weights` is not `(N,)`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.basis.slepian import slepian_region_basis
            >>> from functax.geometry import gauss_legendre_grid
            >>> from geonnax.layers import BasisTransform
            >>> points, weights = gauss_legendre_grid(12)
            >>> cap = points[:, 2] > 0.5   # a cap of half-angle 60°
            >>> basis = slepian_region_basis(5, points[cap], weights[cap])
            >>> transform = BasisTransform.from_slepian(
            ...     basis, points[cap], weights[cap])
            >>> transform.n_modes, transform.synthesis.shape
            (9, (96, 9))
        """
        points = jnp.asarray(points_xyz)
        weights = jnp.asarray(weights)
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError(f"points_xyz must be (N, 3); got {points.shape}.")
        if weights.shape != points.shape[:1]:
            raise ValueError(
                f"weights must be ({points.shape[0]},); got {weights.shape}."
            )
        phi = basis.evaluate(points)
        if points_out_xyz is None:
            phi_out = phi
        else:
            out = jnp.asarray(points_out_xyz)
            if out.ndim != 2 or out.shape[-1] != 3:
                raise ValueError(f"points_out_xyz must be (N_out, 3); got {out.shape}.")
            phi_out = basis.evaluate(out)
        return cls.from_matrix(phi, weights, phi_out)

    @classmethod
    def from_mesh(
        cls,
        vertices: Float[Array, "V 3"],
        triangles: Int[Array, "T 3"],
        num_basis: int,
    ) -> BasisTransform:
        """Build the transform from a mesh's Laplace–Beltrami eigenbasis.

        `Φ` holds the `num_basis` lowest eigenvectors of the cotangent Laplacian
        (`cotangent_laplacian_eigpairs`), which are orthonormal under the lumped
        vertex-area mass, `Φᵀ diag(a) Φ = I`. So `A = Φᵀ diag(a)` with the vertex
        areas `a` as quadrature weights, and the synthesis is `Φ`. Input and output
        are both the `V` vertices, and `inverse(forward(u))` is the `L²`-orthogonal
        projection of a vertex field onto the low-frequency span. This is the NORM
        basis (Chen et al. 2024).

        The eigenvectors come from a dense `eigh`. Their signs, and the basis chosen
        within a degenerate eigenspace (for example the `2ℓ + 1` degree-`ℓ` modes of
        a sphere), are whatever the solver returns. Per-mode weights are tied to that
        order, so pick `num_basis` at the end of a degenerate cluster (9 = degrees
        `ℓ ≤ 2` on a sphere) and reuse the same transform when sharing weights. The
        construction is eager (NumPy, not traceable under `jit`).

        Args:
            vertices: `(V, 3)` vertex positions.
            triangles: `(T, 3)` integer vertex indices.
            num_basis: Number of modes `M`, with `1 ≤ M ≤ V`.

        Returns:
            A `BasisTransform` with `M` modes, `(M, V)` analysis and `(V, M)`
            synthesis.

        Raises:
            ValueError: As `cotangent_laplacian_eigpairs`, for a bad mesh or
                `num_basis`.

        Examples:
            >>> from functax.geometry import icosphere
            >>> from geonnax.layers import BasisTransform
            >>> vertices, triangles = icosphere(2)
            >>> transform = BasisTransform.from_mesh(vertices, triangles, num_basis=9)
            >>> transform.analysis.shape, transform.synthesis.shape
            ((9, 162), (162, 9))
        """
        _, phi, areas = cotangent_laplacian_eigpairs(vertices, triangles, num_basis)
        return cls.from_matrix(phi, areas)

    def forward(self, u: Float[Array, "C N"]) -> Float[Array, "C M"]:
        """Analyse `(C, N)` point values into `(C, M)` coefficients.

        Args:
            u: Point values `u ∈ ℝ^(C×N)`.

        Returns:
            The coefficients `â ∈ ℝ^(C×M)`.
        """
        analysis = jax.lax.stop_gradient(self.analysis)
        # â = u Aᵀ
        return einx.dot("m n, c n -> c m", analysis, u)

    def inverse(self, a: Float[Array, "C M"]) -> Float[Array, "C N_out"]:
        """Synthesise `(C, M)` coefficients at the `N_out` output points.

        Args:
            a: Coefficients `â ∈ ℝ^(C×M)`.

        Returns:
            The field `y ∈ ℝ^(C×N_out)`.
        """
        synthesis = jax.lax.stop_gradient(self.synthesis)
        # y = â Φ_outᵀ
        return einx.dot("p m, c m -> c p", synthesis, a)


class BasisSpectralConv(eqx.Module):
    """Spectral convolution in a precomputed basis: per-mode channel mixing.

    The layer computes

        y = Φ_out (W_m (A u)_m)_{m=1…M} + b,

    with one `C_out × C_in` matrix `W_m` per mode. This is the NORM layer of Chen et
    al. (2024) in any basis. The shared `BasisTransform` is passed at call time, as
    `SphericalSpectralConv` takes its SHT. Tying `W_m = W_ℓ(m)` by spherical-harmonic
    degree on the SHT tables recovers `SphericalSpectralConv` exactly.

    Pseudocode:

    ```text
    â = transform.forward(u)            # (C_in, M)
    ŷ[:, m] = weight[m] @ â[:, m]       # (C_out, M)
    y = transform.inverse(ŷ) + bias     # (C_out, N_out)
    ```

    Weights are Glorot-scaled Gaussians, `𝒩(0, 2/(C_in + C_out))` (Glorot and Bengio,
    2010), matching `SphericalSpectralConv`.

    Args:
        weight: `(M, C_out, C_in)` per-mode mixing matrices.
        bias: `(C_out, 1)` bias, or `None`.
        n_modes: Number of modes `M`.
        in_channels: Input channels `C_in`.
        out_channels: Output channels `C_out`.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from functax.basis.slepian import slepian_region_basis
        >>> from functax.geometry import gauss_legendre_grid
        >>> from geonnax.layers import BasisSpectralConv, BasisTransform
        >>> points, weights = gauss_legendre_grid(12)
        >>> cap = points[:, 2] > 0.5
        >>> basis = slepian_region_basis(5, points[cap], weights[cap])
        >>> transform = BasisTransform.from_slepian(basis, points[cap], weights[cap])
        >>> conv = BasisSpectralConv.init(3, 5, transform.n_modes, key=jr.PRNGKey(0))
        >>> conv(jnp.ones((3, 96)), transform).shape
        (5, 96)
    """

    weight: Float[Array, "M C_out C_in"]
    bias: Float[Array, "C_out 1"] | None
    n_modes: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_channels: int,
        out_channels: int,
        n_modes: int,
        *,
        key: Array,
        bias: bool = True,
        init_scale: float | None = None,
    ) -> BasisSpectralConv:
        """Construct a basis spectral convolution with `n_modes` modes.

        Args:
            in_channels: Input channels `C_in`.
            out_channels: Output channels `C_out`.
            n_modes: Number of basis modes `M`, equal to `transform.n_modes`.
            key: PRNG key for the weights.
            bias: Whether to add a learned `(C_out, 1)` bias, zero at init.
            init_scale: Standard deviation `σ` of the weights; defaults to
                `√(2 / (C_in + C_out))`.

        Returns:
            A `BasisSpectralConv`.

        Raises:
            ValueError: If a channel count or `n_modes` is below 1.

        Examples:
            >>> import jax.random as jr
            >>> from geonnax.layers import BasisSpectralConv
            >>> BasisSpectralConv.init(2, 4, 9, key=jr.PRNGKey(0)).weight.shape
            (9, 4, 2)
        """
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("n_modes", n_modes),
        ):
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}.")
        # σ = √(2 / (C_in + C_out)), unless given
        scale = (
            math.sqrt(2.0 / (in_channels + out_channels))
            if init_scale is None
            else init_scale
        )
        # W_m ~ 𝒩(0, σ²)
        weight = scale * jax.random.normal(key, (n_modes, out_channels, in_channels))
        return cls(
            weight=weight,
            bias=jnp.zeros((out_channels, 1)) if bias else None,
            n_modes=n_modes,
            in_channels=in_channels,
            out_channels=out_channels,
        )

    def __call__(
        self, u: Float[Array, "C_in N"], transform: BasisTransform
    ) -> Float[Array, "C_out N_out"]:
        """Apply the layer to one `(C_in, N)` example.

        Args:
            u: Point values `u ∈ ℝ^(C_in×N)`.
            transform: The shared analysis and synthesis pair.

        Returns:
            The field `y ∈ ℝ^(C_out×N_out)`.

        Raises:
            ValueError: If `transform.n_modes` differs from `n_modes`.
        """
        if transform.n_modes != self.n_modes:
            raise ValueError(
                f"transform has {transform.n_modes} modes but the layer has "
                f"{self.n_modes}."
            )
        # â = A u
        coeffs = transform.forward(u)
        # ŷ_m = W_m â_m
        mixed = einx.dot("m o i, i m -> o m", self.weight, coeffs)
        # y = Φ_out ŷ
        out = transform.inverse(mixed)
        if self.bias is not None:
            # y = y + b
            out = einx.add("o p, o 1 -> o p", out, self.bias)
        return out


__all__ = ["BasisSpectralConv", "BasisTransform"]
