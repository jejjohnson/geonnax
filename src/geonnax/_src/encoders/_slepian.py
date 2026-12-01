"""Slepian positional encoders for localized spherical features.

Tier-A deterministic cores. The Bayesian variant (which puts NumPyro
sites on the cap radius and centre) lives as a bespoke wrapper in the
consuming probabilistic library.
"""

from __future__ import annotations

import math
from typing import Literal

import einx
import equinox as eqx
import jax.numpy as jnp
from functax.basis.slepian import SlepianCapBasis, slepian_cap_basis
from functax.geometry import lonlat_to_unit
from jaxtyping import Array, Float

from geonnax._src._checks import promote_to_floating as _promote_to_floating
from geonnax._src.encoders._coordinates import SphericalHarmonicEncoder


def _unit_xyz(
    x: Float[Array, " 3"] | Float[Array, " 2"],
    input_mode: Literal["cartesian", "lonlat"],
) -> Float[Array, " 3"]:
    """Return the point as a unit vector on `S²`, from Cartesian or lon/lat input."""
    if input_mode == "cartesian":
        if x.ndim != 1 or x.shape[-1] != 3:
            raise ValueError(
                f"x must be (3,) when input_mode='cartesian'; got shape {x.shape}."
            )
        return x
    if x.ndim != 1 or x.shape[-1] != 2:
        raise ValueError(f"x must be (2,) when input_mode='lonlat'; got {x.shape}.")
    return lonlat_to_unit(_promote_to_floating(x), unit="radians")


class SlepianEncoder(eqx.Module):
    """Deterministic Slepian-cap positional encoder on `S²`.

    Slepian functions are the band-limited modes maximally concentrated inside
    a spherical cap. Each is a weighted sum of spherical harmonics up to
    `l_max`, with concentration eigenvalue `λ_k ∈ [0, 1]`. With
    `weight_by_eigenvalue` the encoder returns

    φ_k(x) = √λ_k ψ_k(x),

    where `ψ_k` is the k-th unweighted Slepian mode, so well-concentrated modes
    dominate.

    Args:
        basis: The retained Slepian cap basis, with its modes `ψ_k` and
            eigenvalues `λ_k`.
        input_mode: `"lonlat"` for `(lon, lat)` in radians, or `"cartesian"`
            for a unit vector `(x, y, z)`.
        weight_by_eigenvalue: Whether to scale mode `k` by `√λ_k`.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import SlepianEncoder
        >>> enc = SlepianEncoder.from_cap(
        ...     l_max=3,
        ...     cap_radius_deg=20.0,
        ...     cap_centre_lonlat_deg=(0.0, 0.0),
        ...     eig_threshold=0.0,
        ...     n_modes=4,
        ... )
        >>> enc(jnp.array([0.0, 0.0])).shape == (enc.num_features,)
        True

        Cartesian input on the unit sphere:

        >>> enc_xyz = SlepianEncoder.from_cap(
        ...     l_max=3,
        ...     cap_radius_deg=20.0,
        ...     cap_centre_lonlat_deg=(0.0, 0.0),
        ...     eig_threshold=0.0,
        ...     n_modes=4,
        ...     input_mode="cartesian",
        ... )
        >>> enc_xyz(jnp.array([1.0, 0.0, 0.0])).shape
        (4,)

        Composition with `vmap` over a batch of points:

        >>> import jax
        >>> jax.vmap(enc)(jnp.zeros((5, 2))).shape
        (5, 4)
    """

    basis: SlepianCapBasis
    input_mode: Literal["cartesian", "lonlat"] = eqx.field(
        static=True, default="lonlat"
    )
    weight_by_eigenvalue: bool = eqx.field(static=True, default=True)

    def __post_init__(self) -> None:
        if self.input_mode not in {"cartesian", "lonlat"}:
            raise ValueError(
                f"input_mode must be 'cartesian' or 'lonlat'; got {self.input_mode!r}."
            )

    @classmethod
    def from_cap(
        cls,
        *,
        l_max: int,
        cap_radius_deg: float,
        cap_centre_lonlat_deg: tuple[float, float],
        eig_threshold: float = 0.05,
        n_modes: int | None = None,
        input_mode: Literal["cartesian", "lonlat"] = "lonlat",
        weight_by_eigenvalue: bool = True,
    ) -> SlepianEncoder:
        """Construct an encoder from cap geometry specified in degrees.

        Args:
            l_max: Maximum spherical-harmonic degree of the Slepian modes.
            cap_radius_deg: Cap radius in degrees.
            cap_centre_lonlat_deg: Cap centre `(lon, lat)` in degrees.
            eig_threshold: Keep only modes with `λ_k` above this value.
            n_modes: Maximum number of modes to keep, or `None` for all above
                the threshold.
            input_mode: `"lonlat"` or `"cartesian"`, the input convention of
                `__call__`.
            weight_by_eigenvalue: Whether to scale mode `k` by `√λ_k`.

        Returns:
            A new `SlepianEncoder` with the cap basis solved.

        Examples:
            >>> from geonnax.encoders import SlepianEncoder
            >>> enc = SlepianEncoder.from_cap(
            ...     l_max=3,
            ...     cap_radius_deg=20.0,
            ...     cap_centre_lonlat_deg=(0.0, 0.0),
            ...     eig_threshold=0.0,
            ...     n_modes=4,
            ... )
            >>> enc.num_features
            4
        """
        # the public API takes degrees; the basis solver works in radians
        basis = slepian_cap_basis(
            l_max=l_max,
            cap_radius=math.radians(cap_radius_deg),
            n_modes=n_modes,
            eig_threshold=eig_threshold,
            lonlat_centre=jnp.radians(jnp.asarray(cap_centre_lonlat_deg)),
        )
        return cls(
            basis=basis,
            input_mode=input_mode,
            weight_by_eigenvalue=weight_by_eigenvalue,
        )

    @property
    def num_features(self) -> int:
        """Number of output features (retained Slepian modes).

        Examples:
            >>> from geonnax.encoders import SlepianEncoder
            >>> enc = SlepianEncoder.from_cap(
            ...     l_max=3,
            ...     cap_radius_deg=20.0,
            ...     cap_centre_lonlat_deg=(0.0, 0.0),
            ...     eig_threshold=0.0,
            ...     n_modes=4,
            ... )
            >>> enc.num_features
            4
        """
        return self.basis.num_modes

    def __call__(
        self,
        x: Float[Array, " 3"] | Float[Array, " 2"],
    ) -> Float[Array, " K"]:
        """Evaluate the `K` retained Slepian modes at a single point.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import SlepianEncoder
            >>> enc = SlepianEncoder.from_cap(
            ...     l_max=3,
            ...     cap_radius_deg=20.0,
            ...     cap_centre_lonlat_deg=(0.0, 0.0),
            ...     eig_threshold=0.0,
            ...     n_modes=4,
            ... )
            >>> enc(jnp.array([0.0, 0.0])).shape
            (4,)
        """
        # a (2,) lon/lat or (3,) Cartesian input becomes a unit vector on S²
        unit_xyz = _unit_xyz(x, self.input_mode)
        # a batch axis of one, so the basis evaluates it as a list of points
        features = self.basis.evaluate(einx.id("d -> 1 d", unit_xyz))[0]
        if self.weight_by_eigenvalue:
            # φ_k = √λ_k ψ_k
            features = features * jnp.sqrt(self.basis.eigenvalues)
        return features


class HybridSphericalSlepianEncoder(eqx.Module):
    """Concatenate low-bandwidth global SHs with local Slepian cap modes.

    The output is `φ(x) = [Y_ℓᵐ(x) | ψ_k(x)]`, global structure from spherical
    harmonics followed by localized detail from the cap.

    Args:
        sh_encoder: Spherical-harmonic encoder giving the global block `Y_ℓᵐ`.
        slepian_encoder: Slepian cap encoder giving the local block `ψ_k`.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import HybridSphericalSlepianEncoder
        >>> enc = HybridSphericalSlepianEncoder.from_cap(
        ...     sh_l_max=1,
        ...     slepian_l_max=3,
        ...     cap_radius_deg=20.0,
        ...     cap_centre_lonlat_deg=(0.0, 0.0),
        ...     eig_threshold=0.0,
        ...     n_modes=2,
        ... )
        >>> enc(jnp.array([0.0, 0.0])).shape == (enc.num_features,)
        True

        Degree zero gives a single spherical harmonic:

        >>> enc_l0 = HybridSphericalSlepianEncoder.from_cap(
        ...     sh_l_max=0,
        ...     slepian_l_max=3,
        ...     cap_radius_deg=20.0,
        ...     cap_centre_lonlat_deg=(0.0, 0.0),
        ...     eig_threshold=0.0,
        ...     n_modes=2,
        ... )
        >>> enc_l0(jnp.array([0.0, 0.0])).shape
        (3,)

        Composition with `vmap` over a batch of points:

        >>> import jax
        >>> jax.vmap(enc)(jnp.zeros((5, 2))).shape
        (5, 6)
    """

    sh_encoder: SphericalHarmonicEncoder
    slepian_encoder: SlepianEncoder

    @classmethod
    def from_cap(
        cls,
        *,
        sh_l_max: int,
        slepian_l_max: int,
        cap_radius_deg: float,
        cap_centre_lonlat_deg: tuple[float, float],
        eig_threshold: float = 0.05,
        n_modes: int | None = None,
        input_mode: Literal["cartesian", "lonlat"] = "lonlat",
    ) -> HybridSphericalSlepianEncoder:
        """Construct the hybrid encoder used by Slepian positional encodings.

        Args:
            sh_l_max: Maximum degree `ℓ` of the global spherical harmonics.
            slepian_l_max: Maximum spherical-harmonic degree of the Slepian modes.
            cap_radius_deg: Cap radius in degrees.
            cap_centre_lonlat_deg: Cap centre `(lon, lat)` in degrees.
            eig_threshold: Keep only Slepian modes with `λ_k` above this value.
            n_modes: Maximum number of Slepian modes, or `None` for all above
                the threshold.
            input_mode: `"lonlat"` or `"cartesian"`, shared by both encoders.

        Returns:
            A new `HybridSphericalSlepianEncoder`.

        Examples:
            >>> from geonnax.encoders import HybridSphericalSlepianEncoder
            >>> enc = HybridSphericalSlepianEncoder.from_cap(
            ...     sh_l_max=1,
            ...     slepian_l_max=3,
            ...     cap_radius_deg=20.0,
            ...     cap_centre_lonlat_deg=(0.0, 0.0),
            ...     eig_threshold=0.0,
            ...     n_modes=2,
            ... )
            >>> # sh_l_max=1 gives (1 + 1)^2 = 4 SH features, plus 2 Slepian modes.
            >>> enc.num_features
            6
        """
        return cls(
            sh_encoder=SphericalHarmonicEncoder(l_max=sh_l_max, input_mode=input_mode),
            slepian_encoder=SlepianEncoder.from_cap(
                l_max=slepian_l_max,
                cap_radius_deg=cap_radius_deg,
                cap_centre_lonlat_deg=cap_centre_lonlat_deg,
                eig_threshold=eig_threshold,
                n_modes=n_modes,
                input_mode=input_mode,
            ),
        )

    @property
    def num_features(self) -> int:
        """Number of concatenated output features (SH modes + Slepian modes).

        Examples:
            >>> from geonnax.encoders import HybridSphericalSlepianEncoder
            >>> enc = HybridSphericalSlepianEncoder.from_cap(
            ...     sh_l_max=1,
            ...     slepian_l_max=3,
            ...     cap_radius_deg=20.0,
            ...     cap_centre_lonlat_deg=(0.0, 0.0),
            ...     eig_threshold=0.0,
            ...     n_modes=2,
            ... )
            >>> enc.num_features
            6
        """
        return self.sh_encoder.num_features + self.slepian_encoder.num_features

    def __call__(
        self,
        x: Float[Array, " 3"] | Float[Array, " 2"],
    ) -> Float[Array, " F"]:
        """Concatenate SH and Slepian features for a single point.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import HybridSphericalSlepianEncoder
            >>> enc = HybridSphericalSlepianEncoder.from_cap(
            ...     sh_l_max=1,
            ...     slepian_l_max=3,
            ...     cap_radius_deg=20.0,
            ...     cap_centre_lonlat_deg=(0.0, 0.0),
            ...     eig_threshold=0.0,
            ...     n_modes=2,
            ... )
            >>> enc(jnp.array([0.0, 0.0])).shape
            (6,)
        """
        # the SH block comes first, then the Slepian block
        return einx.id("a, b -> (a + b)", self.sh_encoder(x), self.slepian_encoder(x))
