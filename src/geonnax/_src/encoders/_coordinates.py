"""Coordinate encoders for lon/lat and spherical inputs, as functions and as modules.

The functions (`lonlat_scale`, `cyclic_encode`, `spherical_harmonic_encode`) and
the stateless ``equinox.Module`` wrappers around them, which compose into
``eqx.nn.Sequential``. They take a single example; use `jax.vmap` to batch.
"""

from __future__ import annotations

from typing import Literal

import einx
import equinox as eqx
import jax.numpy as jnp
from functax.basis.sphere import real_spherical_harmonics
from functax.geometry import lonlat_to_unit
from jaxtyping import Array, Float, Num

from geonnax._src._checks import (
    promote_to_floating as _promote_to_floating,
    validate_input_unit as _validate_input_unit,
    validate_lonlat_shape as _validate_lonlat_shape,
    validate_range as _validate_range,
)


def lonlat_scale(
    lonlat: Num[Array, "N 2"],
    *,
    lon_range: tuple[float, float] = (-180.0, 180.0),
    lat_range: tuple[float, float] = (-90.0, 90.0),
) -> Float[Array, "N 2"]:
    """Affine-rescale lon/lat columns.

    Values inside the given ranges map into ``[-1, 1]``; out-of-range
    values are not clipped and map outside ``[-1, 1]`` linearly. The
    default ranges assume ``lonlat`` is in degrees; pass matching
    ``lon_range`` / ``lat_range`` in whatever unit you use.

    Integer inputs are promoted to ``float32`` before the affine step
    so ``(lonlat - lower) / (upper - lower)`` is not computed in
    integer arithmetic (which would silently round the output to
    ``-1 / 0 / 1``).

    Args:
        lonlat: Longitude/latitude matrix of shape ``(N, 2)``.
        lon_range: ``(min, max)`` longitude domain (must satisfy
            ``min < max``).
        lat_range: ``(min, max)`` latitude domain (must satisfy
            ``min < max``).

    Returns:
        Rescaled lon/lat array of shape ``(N, 2)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import lonlat_scale
        >>> lonlat = jnp.array([[-180.0, -90.0], [0.0, 0.0], [180.0, 90.0]])
        >>> lonlat_scale(lonlat).shape
        (3, 2)
        >>> # Midpoint of each range maps exactly to 0.
        >>> bool((lonlat_scale(jnp.array([[0.0, 0.0]]))[0] == 0.0).all())
        True
        >>> # Custom domain (e.g. a regional grid in degrees).
        >>> lonlat_scale(
        ...     jnp.array([[0.0, 50.0]]),
        ...     lon_range=(-10.0, 10.0),
        ...     lat_range=(40.0, 60.0),
        ... ).shape
        (1, 2)
    """
    _validate_lonlat_shape(lonlat)
    _validate_range(lon_range, name="lon_range")
    _validate_range(lat_range, name="lat_range")

    lonlat = _promote_to_floating(lonlat)
    lower = jnp.asarray([lon_range[0], lat_range[0]], dtype=lonlat.dtype)  # (2,)
    upper = jnp.asarray([lon_range[1], lat_range[1]], dtype=lonlat.dtype)  # (2,)
    # Affine map: 2·(x − lo)/(hi − lo) − 1, so [lo, hi] → [-1, 1]. (N,2) -> (N,2)
    return 2.0 * (lonlat - lower) / (upper - lower) - 1.0


def cyclic_encode(
    angles: Float[Array, " N"] | Float[Array, "N D"],
) -> Float[Array, "N F"]:
    """Encode periodic inputs as concatenated cos/sin features.

    Args:
        angles: Angle vector ``(N,)`` or matrix ``(N, D)`` in radians.

    Returns:
        ``(N, 2)`` for vector input or ``(N, 2 * D)`` for matrix input,
        laid out as ``[cos_0, ..., cos_{D-1}, sin_0, ..., sin_{D-1}]``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import cyclic_encode
        >>> # Vector input (N,) → (N, 2) of [cos, sin].
        >>> cyclic_encode(jnp.array([0.0, jnp.pi])).shape
        (2, 2)
        >>> # Multi-dimensional input: each column is encoded independently.
        >>> cyclic_encode(jnp.zeros((3, 2))).shape
        (3, 4)
    """
    if angles.ndim == 1:
        promoted = einx.id("n -> n 1", angles)  # (N,) -> (N, 1)
    elif angles.ndim == 2:
        promoted = angles  # (N, D)
    else:
        raise ValueError(f"angles must be (N,) or (N, D); got shape {angles.shape}.")
    # [cos θ, sin θ] embeds each angle on the unit circle. (N, D) -> (N, 2·D)
    return jnp.concatenate([jnp.cos(promoted), jnp.sin(promoted)], axis=-1)


def spherical_harmonic_encode(
    lonlat: Float[Array, "N 2"],
    l_max: int,
    *,
    input_unit: Literal["degrees", "radians"] = "radians",
) -> Float[Array, "N M"]:
    """Lift lon/lat to $S^2$ and evaluate real spherical harmonics.

    Args:
        lonlat: Longitude/latitude matrix of shape ``(N, 2)``.
        l_max: Maximum harmonic degree.
        input_unit: Whether ``lonlat`` is in ``"degrees"`` or
            ``"radians"``.

    Returns:
        Real spherical-harmonic features of shape ``(N, (l_max + 1)^2)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import spherical_harmonic_encode
        >>> lonlat = jnp.array([[0.0, 0.0], [1.5707964, 0.0]])
        >>> # (N, 2) -> (N, (l_max + 1)^2); here (l_max + 1)^2 = 16.
        >>> spherical_harmonic_encode(lonlat, l_max=3).shape
        (2, 16)
        >>> # l_max=0 keeps only the constant Y_0^0 mode.
        >>> spherical_harmonic_encode(lonlat, l_max=0).shape
        (2, 1)
    """
    _validate_lonlat_shape(lonlat)
    _validate_input_unit(input_unit)
    # (N, 2) -> (N, 3) unit sphere, then evaluate Y_l^m up to l_max.
    unit_xyz = lonlat_to_unit(_promote_to_floating(lonlat), unit=input_unit)
    return real_spherical_harmonics(unit_xyz, l_max=l_max)  # (N, (l_max+1)^2)


class Deg2Rad(eqx.Module):
    """Element-wise degrees-to-radians conversion.

    Stateless wrapper around `jax.numpy.deg2rad` — no learnable
    parameters.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import Deg2Rad
        >>> Deg2Rad()(jnp.array([0.0, 90.0, 180.0])).shape
        (3,)
    """

    def __call__(self, x: Float[Array, ...]) -> Float[Array, ...]:
        """Convert ``x`` from degrees to radians, preserving its shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import Deg2Rad
            >>> Deg2Rad()(jnp.zeros((4,))).shape
            (4,)
        """
        return jnp.deg2rad(x)


class LonLatScale(eqx.Module):
    """Affine-rescale a single lon/lat pair into ``[-1, 1]``.

    Values inside the given ranges map into ``[-1, 1]``; out-of-range
    values are *not* clipped. The default ranges assume ``lonlat`` is
    in degrees.

    Attributes:
        lon_range: ``(min, max)`` longitude domain (must satisfy
            ``min < max``).
        lat_range: ``(min, max)`` latitude domain (must satisfy
            ``min < max``).

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import LonLatScale
        >>> LonLatScale()(jnp.array([180.0, 90.0])).shape
        (2,)
    """

    lon_range: tuple[float, float] = eqx.field(static=True, default=(-180.0, 180.0))
    lat_range: tuple[float, float] = eqx.field(static=True, default=(-90.0, 90.0))

    def __post_init__(self) -> None:
        _validate_range(self.lon_range, name="lon_range")
        _validate_range(self.lat_range, name="lat_range")

    def __call__(self, lonlat: Num[Array, " 2"]) -> Float[Array, " 2"]:
        """Rescale a single ``(2,)`` lon/lat pair into ``[-1, 1]``.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import LonLatScale
            >>> # Domain max maps to +1 in each column.
            >>> out = LonLatScale()(jnp.array([180.0, 90.0]))
            >>> bool(jnp.allclose(out, 1.0))
            True
        """
        # (2,) -> (1, 2) so the batched helper applies, then drop the batch dim.
        out = lonlat_scale(
            lonlat[None, :],
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        )
        return out[0]  # (1, 2) -> (2,)


class Cartesian3DEncoder(eqx.Module):
    """Lift a single lon/lat coordinate onto the unit sphere $S^2$.

    Stateless wrapper around `functax.geometry.lonlat_to_unit`.

    Attributes:
        input_unit: Whether the input is in ``"degrees"`` or
            ``"radians"``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import Cartesian3DEncoder
        >>> Cartesian3DEncoder()(jnp.array([0.0, 0.0])).shape
        (3,)
    """

    input_unit: Literal["degrees", "radians"] = eqx.field(
        static=True, default="radians"
    )

    def __post_init__(self) -> None:
        _validate_input_unit(self.input_unit)

    def __call__(self, lonlat: Float[Array, " 2"]) -> Float[Array, " 3"]:
        """Map a single ``(2,)`` lon/lat pair to a ``(3,)`` unit vector.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import Cartesian3DEncoder
            >>> # (lon, lat) = (0, 0) → +x on the unit sphere.
            >>> out = Cartesian3DEncoder()(jnp.array([0.0, 0.0]))
            >>> bool(jnp.allclose(out, jnp.array([1.0, 0.0, 0.0]), atol=1e-6))
            True
        """
        if lonlat.ndim != 1 or lonlat.shape[-1] != 2:
            raise ValueError(f"lonlat must be (2,); got shape {lonlat.shape}.")
        # (2,) -> (3,); integers are promoted to float first, as geonnax did
        return lonlat_to_unit(_promote_to_floating(lonlat), unit=self.input_unit)


class CyclicEncoder(eqx.Module):
    """Encode a single periodic input as concatenated cos/sin features.

    Stateless wrapper around `geonnax.encoders.cyclic_encode`.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax
        >>> from geonnax.encoders import CyclicEncoder
        >>> jax.vmap(CyclicEncoder())(jnp.array([0.0, jnp.pi])).shape
        (2, 2)
    """

    def __call__(
        self,
        angles: Float[Array, ""] | Float[Array, " D"],
    ) -> Float[Array, " F"]:
        """Encode a scalar or ``(D,)`` angle vector into ``[cos, sin]`` features.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import CyclicEncoder
            >>> # Scalar angle → 2 features (cos, sin).
            >>> CyclicEncoder()(jnp.array(0.0)).shape
            (2,)
            >>> # (D,) angle vector → 2·D features.
            >>> CyclicEncoder()(jnp.zeros((3,))).shape
            (6,)
        """
        promoted = jnp.atleast_1d(angles)  # () or (D,) -> (D,)
        out = cyclic_encode(promoted[None, :])  # (D,) -> (1, D) -> (1, 2·D)
        return out[0]  # (1, 2·D) -> (2·D,)


class SphericalHarmonicEncoder(eqx.Module):
    """Real spherical-harmonic features on the unit 2-sphere for a single point.

    Stateless wrapper that evaluates
    `functax.basis.sphere.real_spherical_harmonics` on either an already-
    cartesian input (``input_mode='cartesian'``) or a lon/lat pair
    (``input_mode='lonlat'``, assumed in radians).

    Attributes:
        l_max: Maximum harmonic degree (must be ``>= 0``). The output
            has ``(l_max + 1) ** 2`` features.
        input_mode: ``"cartesian"`` for a ``(3,)`` unit-sphere input
            or ``"lonlat"`` for a ``(2,)`` lon/lat pair in radians.

    Examples:
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import SphericalHarmonicEncoder
        >>> # l_max=3 → (l_max + 1)^2 = 16 features for a (3,) cartesian input.
        >>> SphericalHarmonicEncoder(l_max=3)(jnp.array([1.0, 0.0, 0.0])).shape
        (16,)
    """

    l_max: int = eqx.field(static=True)
    input_mode: Literal["cartesian", "lonlat"] = eqx.field(
        static=True, default="cartesian"
    )

    def __post_init__(self) -> None:
        if self.l_max < 0:
            raise ValueError(f"l_max must be >= 0; got {self.l_max}.")
        if self.input_mode not in {"cartesian", "lonlat"}:
            raise ValueError(
                f"input_mode must be 'cartesian' or 'lonlat'; got {self.input_mode!r}."
            )

    @property
    def num_features(self) -> int:
        """Number of harmonic features, ``(l_max + 1) ** 2``.

        Examples:
            >>> from geonnax.encoders import SphericalHarmonicEncoder
            >>> SphericalHarmonicEncoder(l_max=2).num_features
            9
        """
        return (self.l_max + 1) ** 2  # degrees 0..l_max give Σ(2l+1) = (l_max+1)^2

    def __call__(
        self,
        x: Float[Array, " 3"] | Float[Array, " 2"],
    ) -> Float[Array, " M"]:
        """Evaluate real spherical harmonics at a single point.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import SphericalHarmonicEncoder
            >>> # lonlat mode: (2,) radian pair → (l_max + 1)^2 features.
            >>> enc = SphericalHarmonicEncoder(l_max=2, input_mode="lonlat")
            >>> enc(jnp.array([0.0, 0.0])).shape
            (9,)
        """
        if self.input_mode == "cartesian":
            if x.ndim != 1 or x.shape[-1] != 3:
                raise ValueError(
                    f"x must be (3,) when input_mode='cartesian'; got shape {x.shape}."
                )
            unit_xyz = x[None, :]  # (3,) -> (1, 3)
        else:
            if x.ndim != 1 or x.shape[-1] != 2:
                raise ValueError(
                    f"x must be (2,) when input_mode='lonlat'; got shape {x.shape}."
                )
            # (2,) lon/lat radians -> (1, 3) on the unit sphere.
            unit_xyz = lonlat_to_unit(_promote_to_floating(x[None, :]), unit="radians")
        # (1, 3) -> (1, (l_max+1)^2) -> drop batch dim -> ((l_max+1)^2,)
        return real_spherical_harmonics(unit_xyz, l_max=self.l_max)[0]
