"""The learned chart of Geo-FNO, which maps a physical domain onto the latent torus.

`LearnedDeformation` is the chart; `GeoFNO` runs an FNO on the chart's image.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, get_args

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from functax.basis.fourier import fourier_basis
from jaxtyping import Array, Float


# The residual of a `LearnedDeformation`: none, an MLP, or a Laplacian eigenbasis.
DeformationKind = Literal["identity", "mlp", "fourier"]

_KINDS: tuple[str, ...] = get_args(DeformationKind)


class LearnedDeformation(eqx.Module):
    """A learned chart from the physical domain onto the latent torus (Geo-FNO).

    The chart is an affine box map plus a residual. With the physical bounding box
    `[ℓ, h] ⊂ ℝ^d` (`lower`, `upper`) and the latent extent `b = 1/(1 + pad)`,

    ```text
    s(x) = b (x − ℓ) / (h − ℓ) ∈ [0, b]^d,
    ξ = φ(x) = s(x) + δ(s(x)).
    ```

    The band `(b, 1)` is a guard band: the latent FFT is periodic on `[0, 1)^d`, and
    the band keeps opposite edges of a non-periodic domain from coupling through the
    torus. The residual `δ` depends on `kind`:

    - `"identity"`: `δ ≡ 0`.
    - `"mlp"`: `δ(s) = MLP([s, sin(Bs), cos(Bs), c])`, with NeRF features at the
      frozen frequencies `B_j = π 2^j`, `j = 0, …, F − 1`, an optional per-sample
      code `c`, and the final linear layer initialised to zero.
    - `"fourier"`: `δ(s) = Φ(s − b/2) β`, where `Φ ∈ ℝ^(N×M)` holds the
      tensor-product Dirichlet Laplacian eigenfunctions on `[−b/2, b/2]^d`
      (`functax.basis.fourier.fourier_basis`, `M = ∏_a n_basis[a]`) and
      `β = coeffs ∈ ℝ^(M×d)` starts at zero. The Dirichlet condition gives `δ = 0`
      on the box boundary, so the edges of the latent box stay fixed and the chart
      cannot push boundary points into the guard band.

    The residual is additive and zero at init, so every kind starts as the exact box
    map: `φ = s` and `det ∇φ = ∏_a scale_a`. Unlike the reference `IPHI` (a
    multiplicative residual `x + x δ(x)`, close to the identity only near the
    origin), this holds for any bounding box, e.g. lon/lat. As in the reference, the
    chart maps physical to latent coordinates only, is never inverted and is not
    constrained to be invertible. `jacobian_det` is the diagnostic: `det ∇φ ≤ 0`
    somewhere means a fold-over.

    `lower`, `scale` and `frequencies` are frozen leaves (wrapped in
    `jax.lax.stop_gradient` at use), so a gradient never moves the box or the feature
    frequencies. Weight decay would: leave them out of the optimiser with
    `geonnax.layers.trainable_filter`. The field name `coeffs` is API: pyrox swaps it
    for a sample site with a spectral prior over the eigenvalues `λ` returned by
    `fourier_basis` (jejjohnson/pyrox#298).

    Algorithm:
        1. Box-normalise the points, `s = (x − ℓ) ⊙ scale`.
        2. Evaluate the residual `δ(s)` of the chosen `kind`, zero for `"identity"`.
        3. Return `ξ = s + δ(s)`.

    Points outside the bounding box are mapped by the same formulas (the box map and
    the bases extrapolate); nothing clips them.

    Args:
        lower: Lower corner `ℓ` of the physical box, `(d,)`; frozen.
        scale: `b / (h − ℓ)`, `(d,)`; frozen.
        mlp: The residual MLP (`kind="mlp"`), else `None`.
        frequencies: The NeRF frequencies `π 2^j`, `(F,)` (`kind="mlp"`), else `None`;
            frozen.
        coeffs: Eigenbasis coefficients `β`, `(M, d)` (`kind="fourier"`), else `None`.
            Named API.
        kind: `"identity"`, `"mlp"` or `"fourier"`.
        n_basis: Eigenfunctions per axis (`kind="fourier"`), else `()`.
        code_dim: Length `P` of the per-sample code (`0`: no code).
        extent: The latent extent `b = 1/(1 + pad)`.

    References:
        Z. Li, D. Z. Huang, B. Liu and A. Anandkumar (2023), "Fourier Neural Operator
        with Learned Deformations for PDEs on General Geometries", Journal of Machine
        Learning Research 24(388), 1-26, arXiv:2207.05209. The reference chart is
        `IPHI` in `neuraloperator/Geo-FNO` (`elasticity/elas_geofno.py`).

    Examples:
        A chart on a square with a zero-initialised MLP residual, which starts as the
        box map:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> from geonnax.operators import LearnedDeformation
        >>> x = jax.random.uniform(jax.random.PRNGKey(1), (300, 2)) * 10.0
        >>> phi = LearnedDeformation.init(
        ...     [0.0, 0.0], [10.0, 10.0], key=jax.random.PRNGKey(0), width=32, depth=2
        ... )
        >>> xi = phi(x)
        >>> xi.shape
        (300, 2)
        >>> bool(jnp.all((xi >= 0.0) & (xi <= phi.extent)))
        True
        >>> bool(jnp.allclose(phi.jacobian_det(x[:3]), jnp.prod(phi.scale)))
        True

        A Fourier residual, whose coefficient matrix starts at zero:

        >>> fphi = LearnedDeformation.init(
        ...     [0.0, 0.0], [10.0, 10.0], kind="fourier", n_basis=(4, 6)
        ... )
        >>> fphi.coeffs.shape
        (24, 2)

        A batch over `vmap`, with one code per cloud (`code_dim=5`):

        >>> cphi = LearnedDeformation.init(
        ...     [0.0, 0.0], [10.0, 10.0], key=jax.random.PRNGKey(0), width=32, depth=2,
        ...     code_dim=5,
        ... )
        >>> batch = jnp.stack([x, x])
        >>> jax.vmap(cphi)(batch, jnp.ones((2, 5))).shape
        (2, 300, 2)
    """

    lower: Float[Array, " d"] = eqx.field(metadata={"trainable": False})
    scale: Float[Array, " d"] = eqx.field(metadata={"trainable": False})
    mlp: eqx.nn.MLP | None
    frequencies: Float[Array, " F"] | None = eqx.field(metadata={"trainable": False})
    coeffs: Float[Array, "M d"] | None
    kind: DeformationKind = eqx.field(static=True)
    n_basis: tuple[int, ...] = eqx.field(static=True)
    code_dim: int = eqx.field(static=True)
    extent: float = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        lower: Sequence[float],
        upper: Sequence[float],
        *,
        key: Array | None = None,
        kind: DeformationKind = "mlp",
        pad: float = 0.1,
        width: int = 128,
        depth: int = 4,
        n_frequencies: int = 8,
        n_basis: int | tuple[int, ...] = 8,
        code_dim: int = 0,
    ) -> LearnedDeformation:
        """Build a chart that is exactly the box map onto `[0, b]^d`.

        Args:
            lower: Lower corner `ℓ` of the physical bounding box, length `d`.
            upper: Upper corner `h`, length `d`, with `h > ℓ`.
            key: PRNG key for the MLP weights; required for `kind="mlp"`, unused
                otherwise (the other kinds draw nothing).
            kind: `"identity"`, `"mlp"` or `"fourier"`.
            pad: Guard-band fraction, so the latent extent is `b = 1/(1 + pad)`,
                with `pad ≥ 0`.
            width: Hidden width of the MLP (`kind="mlp"`).
            depth: Number of hidden layers of the MLP (`kind="mlp"`).
            n_frequencies: Number `F ≥ 1` of NeRF frequencies `π 2^j` (`kind="mlp"`).
            n_basis: Dirichlet eigenfunctions per axis (`kind="fourier"`); an `int` is
                broadcast to all `d` axes.
            code_dim: Length `P` of the per-sample code fed to the MLP; `0` for none.
                Only `kind="mlp"` takes a code.

        Returns:
            A `LearnedDeformation` whose residual is zero.

        Raises:
            ValueError: If `lower` / `upper` are empty, differ in length or have
                `upper ≤ lower` on some axis; if `pad < 0`; if `kind` is unknown; if
                `key` is missing for `kind="mlp"`; if `width < 1`, `depth < 0`,
                `n_frequencies < 1`, `code_dim < 0` or an `n_basis` entry is `< 1` or
                has the wrong length; or if `code_dim > 0` with a kind other than
                `"mlp"`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.operators import LearnedDeformation
            >>> phi = LearnedDeformation.init(
            ...     [-6.0, 35.0], [10.0, 45.0], kind="identity"
            ... )
            >>> phi.scale.shape
            (2,)
            >>> bool(jnp.allclose(phi.scale, (1 / 1.1) / jnp.array([16.0, 10.0])))
            True
        """
        lo = [float(v) for v in lower]
        hi = [float(v) for v in upper]
        if not lo or len(lo) != len(hi):
            raise ValueError(
                "lower and upper must be non-empty and of equal length, got "
                f"lower={lower!r}, upper={upper!r}."
            )
        bad = [a for a, (l_a, h_a) in enumerate(zip(lo, hi, strict=True)) if h_a <= l_a]
        if bad:
            raise ValueError(
                f"upper must exceed lower on every axis; got lower={lo}, upper={hi} "
                f"(axes {bad})."
            )
        if not pad >= 0.0:
            raise ValueError(f"pad must be >= 0, got {pad}.")
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}.")
        if code_dim < 0:
            raise ValueError(f"code_dim must be >= 0, got {code_dim}.")
        if code_dim > 0 and kind != "mlp":
            raise ValueError(
                f"code_dim={code_dim} needs kind='mlp'; kind={kind!r} takes no code."
            )
        d = len(lo)
        # b = 1 / (1 + pad)
        b = 1.0 / (1.0 + float(pad))
        lower_arr = jnp.asarray(lo, dtype=float)
        # scale = b / (h − ℓ)
        scale = b / (jnp.asarray(hi, dtype=float) - lower_arr)

        mlp = frequencies = coeffs = None
        n_basis_t: tuple[int, ...] = ()
        if kind == "mlp":
            if key is None:
                raise ValueError("kind='mlp' needs a PRNG key, got key=None.")
            if width < 1:
                raise ValueError(f"width must be >= 1, got {width}.")
            if depth < 0:
                raise ValueError(f"depth must be >= 0, got {depth}.")
            if n_frequencies < 1:
                raise ValueError(f"n_frequencies must be >= 1, got {n_frequencies}.")
            # NeRF frequencies B_j = π 2^j
            frequencies = jnp.pi * 2.0 ** jnp.arange(n_frequencies, dtype=float)
            mlp = eqx.nn.MLP(
                in_size=d * (1 + 2 * n_frequencies) + code_dim,
                out_size=d,
                width_size=width,
                depth=depth,
                activation=jnp.tanh,
                key=key,
            )
            # Zero the readout so δ ≡ 0 and φ is the box map at init.
            readout = mlp.layers[-1]
            assert readout.bias is not None
            mlp = eqx.tree_at(
                lambda m: (m.layers[-1].weight, m.layers[-1].bias),
                mlp,
                (jnp.zeros_like(readout.weight), jnp.zeros_like(readout.bias)),
            )
        elif kind == "fourier":
            n_basis_t = (n_basis,) * d if isinstance(n_basis, int) else tuple(n_basis)
            if len(n_basis_t) != d or any(m < 1 for m in n_basis_t):
                raise ValueError(
                    f"n_basis must be an int >= 1 or {d} ints >= 1, got {n_basis!r}."
                )
            # β = 0 ∈ ℝ^(M×d), with M = ∏_a n_basis[a]
            coeffs = jnp.zeros((math.prod(n_basis_t), d), dtype=float)

        return cls(
            lower=lower_arr,
            scale=scale,
            mlp=mlp,
            frequencies=frequencies,
            coeffs=coeffs,
            kind=kind,
            n_basis=n_basis_t,
            code_dim=code_dim,
            extent=b,
        )

    def box(self, x: Float[Array, "N d"]) -> Float[Array, "N d"]:
        """Apply the frozen affine box map `s(x) = (x − ℓ) ⊙ scale`.

        Args:
            x: Physical points `x ∈ ℝ^(N×d)`.

        Returns:
            Box-normalised points `s ∈ ℝ^(N×d)`, in `[0, b]^d` for `x` in the box.
        """
        lower = jax.lax.stop_gradient(self.lower)
        scale = jax.lax.stop_gradient(self.scale)
        # s = (x − ℓ) ⊙ scale
        return einx.multiply("n d, d", einx.subtract("n d, d", x, lower), scale)

    def __call__(
        self, x: Float[Array, "N d"], code: Float[Array, " P"] | None = None
    ) -> Float[Array, "N d"]:
        """Map physical points to latent coordinates, `ξ = s(x) + δ(s(x))`.

        Args:
            x: Physical points of one example `x ∈ ℝ^(N×d)`.
            code: Per-sample code `c ∈ ℝ^P`, with `P = code_dim`; must be `None`
                exactly when `code_dim == 0`.

        Returns:
            Latent coordinates `ξ ∈ ℝ^(N×d)`.

        Raises:
            ValueError: If `x` is not `(N, d)` or `code` does not match `code_dim`.
        """
        d = self.lower.shape[0]
        if x.ndim != 2 or x.shape[1] != d:
            raise ValueError(f"x must have shape (N, {d}), got {x.shape}.")
        if (code is None) != (self.code_dim == 0):
            raise ValueError(
                "code must be given exactly when code_dim > 0; "
                f"code_dim={self.code_dim}, "
                f"code={'None' if code is None else code.shape}."
            )
        if code is not None and code.shape != (self.code_dim,):
            raise ValueError(
                f"code must have shape ({self.code_dim},), got {code.shape}."
            )

        # --- box map ---
        # s = (x − ℓ) ⊙ scale
        s = self.box(x)
        if self.kind == "identity":
            # δ ≡ 0, so ξ = s
            return s
        if self.kind == "fourier":
            assert self.coeffs is not None
            half = 0.5 * self.extent
            # --- residual: Dirichlet eigenbasis ---
            # Φ, λ = fourier_basis(s − b/2) on [−b/2, b/2]^d
            phi, _ = fourier_basis(s - half, self.n_basis, half, boundary="dirichlet")
            # ξ = s + Φ β
            return s + einx.dot("n m, m d -> n d", phi, self.coeffs)
        assert self.mlp is not None and self.frequencies is not None
        # --- residual: MLP on NeRF features ---
        freqs = jax.lax.stop_gradient(self.frequencies)
        # B s, with B_j = π 2^j
        bs = einx.multiply("n d, f -> n (d f)", s, freqs)
        if code is None:
            # f = [s, sin(Bs), cos(Bs)]
            feats = einx.id(
                "n d, n e, n e -> n (d + e + e)", s, jnp.sin(bs), jnp.cos(bs)
            )
        else:
            # f = [s, sin(Bs), cos(Bs), c]
            feats = einx.id(
                "n d, n e, n e, p -> n (d + e + e + p)",
                s,
                jnp.sin(bs),
                jnp.cos(bs),
                code,
            )
        # ξ = s + MLP(f)
        return s + jax.vmap(self.mlp)(feats)

    def jacobian_det(
        self, x: Float[Array, "N d"], code: Float[Array, " P"] | None = None
    ) -> Float[Array, " N"]:
        """Return the per-point Jacobian determinant `det ∇φ(xₙ)`.

        This is a diagnostic. At init it equals `∏_a scale_a` at every point, and
        `det ∇φ ≤ 0` anywhere means the chart folds over there (no claim is made that
        it never does). It is also the change-of-measure factor `dξ = |det ∇φ| dx`
        for latent quadrature weights (#85).

        Computed as `jax.vmap(jax.jacfwd(φ))` over single points: `d` forward-mode
        JVPs of a one-point forward pass per point, plus an `O(d³)` determinant. That
        is about `d` times the cost of `__call__`, with `(N, d, d)` memory for the
        Jacobians.

        Args:
            x: Physical points `x ∈ ℝ^(N×d)`.
            code: Per-sample code `c`, as for `__call__`.

        Returns:
            Determinants `det ∇φ ∈ ℝ^N`.
        """

        def point(xn: Float[Array, " d"]) -> Float[Array, " d"]:
            return self(einx.id("d -> 1 d", xn), code)[0]

        # det ∇φ(xₙ), from the Jacobian of the single-point map at each xₙ
        return jnp.linalg.det(jax.vmap(jax.jacfwd(point))(x))
