"""Lon/lat and spherical coordinate encoders, as functions and as stateless modules.

The functions `lonlat_scale`, `cyclic_encode` and `spherical_harmonic_encode`
take a batch of `N` points, and the modules wrap them for a single example.
The modules have no parameters, so they compose into `eqx.nn.Sequential`.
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
    """Affine-rescale longitude and latitude columns into `[-1, 1]`.

    The affine map is `y = 2 (x − lo) / (hi − lo) − 1` per column, so the
    range `[lo, hi]` maps onto `[-1, 1]`. Values outside the range are not
    clipped and map linearly outside `[-1, 1]`. The default ranges assume
    degrees; pass matching `lon_range` and `lat_range` for another unit.

    Integer inputs are promoted to `float32` first, so the division is not
    done in integer arithmetic (which would round the output to `-1`, `0`
    or `1`).

    Args:
        lonlat: Longitude and latitude matrix `x ∈ ℝ^(N×2)`.
        lon_range: `(lo, hi)` longitude domain, with `lo < hi`.
        lat_range: `(lo, hi)` latitude domain, with `lo < hi`.

    Returns:
        The rescaled matrix `y ∈ ℝ^(N×2)`.

    Raises:
        ValueError: If `lonlat` is not `(N, 2)`, or a range is not increasing.

    Examples:
        Typical case, a batch of three points:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import lonlat_scale
        >>> lonlat = jnp.array([[-180.0, -90.0], [0.0, 0.0], [180.0, 90.0]])
        >>> lonlat_scale(lonlat).shape
        (3, 2)

        The midpoint of each range maps exactly to zero:

        >>> bool((lonlat_scale(jnp.array([[0.0, 0.0]]))[0] == 0.0).all())
        True

        A regional grid in degrees, with its own domain:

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
    lower = jnp.asarray([lon_range[0], lat_range[0]], dtype=lonlat.dtype)
    upper = jnp.asarray([lon_range[1], lat_range[1]], dtype=lonlat.dtype)
    # y = 2 (x − lo) / (hi − lo) − 1
    return 2.0 * (lonlat - lower) / (upper - lower) - 1.0


def cyclic_encode(
    angles: Float[Array, " N"] | Float[Array, "N D"],
) -> Float[Array, "N F"]:
    """Encode periodic inputs as concatenated cosine and sine features.

    Each angle `θ` is embedded on the unit circle as `[cos θ, sin θ]`. A
    vector of `N` angles gives two features per point. A matrix of `N` rows
    and `D` columns gives `2 D` features, with the cosines first.

    Args:
        angles: Angles in radians, `θ ∈ ℝ^N` or `θ ∈ ℝ^(N×D)`.

    Returns:
        The features `y ∈ ℝ^(N×2)` for a vector input, or `y ∈ ℝ^(N×2D)`
        for a matrix input, laid out as `[cos θ₀, …, cos θ_{D−1}, sin θ₀, …,
        sin θ_{D−1}]`.

    Raises:
        ValueError: If `angles` is neither rank 1 nor rank 2.

    Examples:
        A vector of two angles gives two `[cos, sin]` pairs:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import cyclic_encode
        >>> cyclic_encode(jnp.array([0.0, jnp.pi])).shape
        (2, 2)

        A matrix input encodes each column independently:

        >>> cyclic_encode(jnp.zeros((3, 2))).shape
        (3, 4)

        Composition with `jax.jit`:

        >>> import jax
        >>> jax.jit(cyclic_encode)(jnp.zeros(4)).shape
        (4, 2)
    """
    if angles.ndim == 1:
        # (N,) becomes (N, 1) so both ranks share one code path
        promoted = einx.id("n -> n 1", angles)
    elif angles.ndim == 2:
        promoted = angles
    else:
        raise ValueError(f"angles must be (N,) or (N, D); got shape {angles.shape}.")
    # y = [cos θ, sin θ], concatenated along the feature axis
    return einx.id("... a, ... b -> ... (a + b)", jnp.cos(promoted), jnp.sin(promoted))


def spherical_harmonic_encode(
    lonlat: Float[Array, "N 2"],
    l_max: int,
    *,
    input_unit: Literal["degrees", "radians"] = "radians",
) -> Float[Array, "N M"]:
    """Lift longitude and latitude to the unit sphere `S²` and evaluate `Y_l^m`.

    The point is mapped to `p = (cos ϕ cos λ, cos ϕ sin λ, sin ϕ)`, and the
    real spherical harmonics `Y_l^m(p)` are evaluated for every degree
    `l ≤ l_max`.

    Args:
        lonlat: Longitude `λ` and latitude `ϕ`, `x ∈ ℝ^(N×2)`.
        l_max: Maximum harmonic degree `l_max`.
        input_unit: Whether `lonlat` is in `"degrees"` or `"radians"`.

    Returns:
        The features `y ∈ ℝ^(N×M)` with `M = (l_max + 1)²`.

    Raises:
        ValueError: If `lonlat` is not `(N, 2)`, or `input_unit` is unknown.

    Examples:
        Typical case, two points at `l_max = 3`:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import spherical_harmonic_encode
        >>> lonlat = jnp.array([[0.0, 0.0], [1.5707964, 0.0]])
        >>> spherical_harmonic_encode(lonlat, l_max=3).shape
        (2, 16)

        Degree zero keeps only the constant mode `Y_0^0`:

        >>> spherical_harmonic_encode(lonlat, l_max=0).shape
        (2, 1)

        Composition with `jax.jit`, with `l_max` held static:

        >>> import jax
        >>> encode = jax.jit(spherical_harmonic_encode, static_argnames="l_max")
        >>> encode(lonlat, l_max=3).shape
        (2, 16)
    """
    _validate_lonlat_shape(lonlat)
    _validate_input_unit(input_unit)
    # p = (cos ϕ cos λ, cos ϕ sin λ, sin ϕ), then y = Y_l^m(p)
    unit_xyz = lonlat_to_unit(_promote_to_floating(lonlat), unit=input_unit)
    return real_spherical_harmonics(unit_xyz, l_max=l_max)


class Deg2Rad(eqx.Module):
    """Element-wise conversion from degrees to radians.

    The map is `y = π x / 180`. It is a stateless wrapper around
    `jax.numpy.deg2rad` with no learnable parameters.

    Examples:
        A vector of three angles keeps its shape:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import Deg2Rad
        >>> Deg2Rad()(jnp.array([0.0, 90.0, 180.0])).shape
        (3,)

        A scalar converts to a scalar:

        >>> Deg2Rad()(jnp.array(90.0)).shape
        ()

        Batch with `vmap` over a matrix of angles:

        >>> import jax
        >>> jax.vmap(Deg2Rad())(jnp.zeros((2, 3))).shape
        (2, 3)
    """

    def __call__(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        """Convert `x` from degrees to radians, preserving its shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import Deg2Rad
            >>> Deg2Rad()(jnp.zeros((4,))).shape
            (4,)
        """
        return jnp.deg2rad(x)


class LonLatScale(eqx.Module):
    """Affine-rescale a single longitude and latitude pair into `[-1, 1]`.

    The map is `y = 2 (x − lo) / (hi − lo) − 1` per component, with `lo` and
    `hi` taken from the two ranges. Values outside the range are not clipped.
    The default ranges assume degrees.

    Args:
        lon_range: `(lo, hi)` longitude domain, with `lo < hi`.
        lat_range: `(lo, hi)` latitude domain, with `lo < hi`.

    Raises:
        ValueError: If a range is not increasing.

    Examples:
        A typical pair in degrees:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import LonLatScale
        >>> LonLatScale()(jnp.array([180.0, 90.0])).shape
        (2,)

        A regional domain, with the midpoint mapped to zero:

        >>> regional = LonLatScale(lon_range=(-10.0, 10.0), lat_range=(40.0, 60.0))
        >>> bool(jnp.allclose(regional(jnp.array([0.0, 50.0])), 0.0))
        True

        Batch with `vmap` over a matrix of pairs:

        >>> import jax
        >>> jax.vmap(LonLatScale())(jnp.zeros((5, 2))).shape
        (5, 2)
    """

    lon_range: tuple[float, float] = eqx.field(static=True, default=(-180.0, 180.0))
    lat_range: tuple[float, float] = eqx.field(static=True, default=(-90.0, 90.0))

    def __post_init__(self) -> None:
        _validate_range(self.lon_range, name="lon_range")
        _validate_range(self.lat_range, name="lat_range")

    def __call__(self, lonlat: Num[Array, " 2"]) -> Float[Array, " 2"]:
        """Rescale a single `(2,)` longitude and latitude pair into `[-1, 1]`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import LonLatScale
            >>> # The domain maximum maps to +1 in each component.
            >>> out = LonLatScale()(jnp.array([180.0, 90.0]))
            >>> bool(jnp.allclose(out, 1.0))
            True
        """
        # a single pair becomes a batch of one for the batched helper
        out = lonlat_scale(
            einx.id("a -> 1 a", lonlat),
            lon_range=self.lon_range,
            lat_range=self.lat_range,
        )
        return out[0]


class Cartesian3DEncoder(eqx.Module):
    """Lift a single longitude and latitude onto the unit sphere `S²`.

    The map is `p = (cos ϕ cos λ, cos ϕ sin λ, sin ϕ)`. It is a stateless
    wrapper around `functax.geometry.lonlat_to_unit`.

    Args:
        input_unit: Whether the input is in `"degrees"` or `"radians"`.

    Raises:
        ValueError: If `input_unit` is unknown.

    Examples:
        The point `(0, 0)` maps to the unit vector along `x`:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import Cartesian3DEncoder
        >>> Cartesian3DEncoder()(jnp.array([0.0, 0.0])).shape
        (3,)

        Degrees and radians agree for the same point:

        >>> deg = Cartesian3DEncoder(input_unit="degrees")(jnp.array([90.0, 0.0]))
        >>> rad = Cartesian3DEncoder()(jnp.array([jnp.pi / 2, 0.0]))
        >>> bool(jnp.allclose(deg, rad, atol=1e-6))
        True

        Batch with `vmap` over a matrix of pairs:

        >>> import jax
        >>> jax.vmap(Cartesian3DEncoder())(jnp.zeros((4, 2))).shape
        (4, 3)
    """

    input_unit: Literal["degrees", "radians"] = eqx.field(
        static=True, default="radians"
    )

    def __post_init__(self) -> None:
        _validate_input_unit(self.input_unit)

    def __call__(self, lonlat: Float[Array, " 2"]) -> Float[Array, " 3"]:
        """Map a single `(2,)` longitude and latitude pair to a `(3,)` unit vector.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import Cartesian3DEncoder
            >>> out = Cartesian3DEncoder()(jnp.array([0.0, 0.0]))
            >>> bool(jnp.allclose(out, jnp.array([1.0, 0.0, 0.0]), atol=1e-6))
            True
        """
        if lonlat.ndim != 1 or lonlat.shape[-1] != 2:
            raise ValueError(f"lonlat must be (2,); got shape {lonlat.shape}.")
        # integers are promoted to float first
        return lonlat_to_unit(_promote_to_floating(lonlat), unit=self.input_unit)


class CyclicEncoder(eqx.Module):
    """Encode a single periodic input as concatenated cosine and sine features.

    The map is `y = [cos θ, sin θ]` for a scalar `θ`, and `y = [cos θ, sin θ]`
    concatenated over the `D` components for a vector. It is a stateless
    wrapper around `geonnax.encoders.cyclic_encode`.

    Examples:
        Batch with `vmap` over two scalar angles:

        >>> import jax.numpy as jnp
        >>> import jax
        >>> from geonnax.encoders import CyclicEncoder
        >>> jax.vmap(CyclicEncoder())(jnp.array([0.0, jnp.pi])).shape
        (2, 2)

        A single scalar gives two features:

        >>> CyclicEncoder()(jnp.array(0.0)).shape
        (2,)

        A vector of three angles gives six features:

        >>> CyclicEncoder()(jnp.zeros((3,))).shape
        (6,)
    """

    def __call__(
        self,
        angles: Float[Array, ""] | Float[Array, " D"],
    ) -> Float[Array, " F"]:
        """Encode a scalar or `(D,)` angle vector into `[cos, sin]` features.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import CyclicEncoder
            >>> CyclicEncoder()(jnp.zeros((3,))).shape
            (6,)
        """
        promoted = jnp.atleast_1d(angles)
        # a single example becomes a batch of one for the batched helper
        out = cyclic_encode(einx.id("d -> 1 d", promoted))
        return out[0]


class SphericalHarmonicEncoder(eqx.Module):
    """Real spherical-harmonic features on the unit 2-sphere for a single point.

    The features are `y = Y(p)` with `M = (l_max + 1)²` components, where `p`
    is the point on the sphere. With `input_mode="cartesian"` the point is
    given directly as `p ∈ ℝ³`. With `input_mode="lonlat"` it is given as
    `(λ, ϕ)` in radians and lifted first. The map wraps
    `functax.basis.sphere.real_spherical_harmonics`.

    Args:
        l_max: Maximum harmonic degree `l_max ≥ 0`. The output has
            `(l_max + 1)²` features.
        input_mode: `"cartesian"` for a `(3,)` unit-sphere input, or
            `"lonlat"` for a `(2,)` longitude and latitude pair in radians.

    Raises:
        ValueError: If `l_max < 0` or `input_mode` is unknown.

    Examples:
        A Cartesian point at `l_max = 3` gives `(l_max + 1)² = 16` features:

        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import SphericalHarmonicEncoder
        >>> SphericalHarmonicEncoder(l_max=3)(jnp.array([1.0, 0.0, 0.0])).shape
        (16,)

        A longitude and latitude pair in radians:

        >>> enc = SphericalHarmonicEncoder(l_max=2, input_mode="lonlat")
        >>> enc(jnp.array([0.0, 0.0])).shape
        (9,)

        Batch with `vmap` over a matrix of Cartesian points:

        >>> import jax
        >>> batched = jax.vmap(SphericalHarmonicEncoder(l_max=1))(jnp.eye(3))
        >>> batched.shape
        (3, 4)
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
        """Number of harmonic features, `M = (l_max + 1)²`.

        Examples:
            >>> from geonnax.encoders import SphericalHarmonicEncoder
            >>> SphericalHarmonicEncoder(l_max=2).num_features
            9
        """
        # degrees 0 to l_max hold Σ_l (2l + 1) = (l_max + 1)² modes
        return (self.l_max + 1) ** 2

    def __call__(
        self,
        x: Float[Array, " 3"] | Float[Array, " 2"],
    ) -> Float[Array, " M"]:
        """Evaluate the real spherical harmonics at a single point.

        Examples:
            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import SphericalHarmonicEncoder
            >>> enc = SphericalHarmonicEncoder(l_max=2, input_mode="lonlat")
            >>> enc(jnp.array([0.0, 0.0])).shape
            (9,)
        """
        if self.input_mode == "cartesian":
            if x.ndim != 1 or x.shape[-1] != 3:
                raise ValueError(
                    f"x must be (3,) when input_mode='cartesian'; got shape {x.shape}."
                )
            unit_xyz = einx.id("d -> 1 d", x)
        else:
            if x.ndim != 1 or x.shape[-1] != 2:
                raise ValueError(
                    f"x must be (2,) when input_mode='lonlat'; got shape {x.shape}."
                )
            # λ, ϕ in radians are lifted to p ∈ ℝ³ before the harmonics
            unit_xyz = lonlat_to_unit(
                _promote_to_floating(einx.id("a -> 1 a", x)), unit="radians"
            )
        return real_spherical_harmonics(unit_xyz, l_max=self.l_max)[0]
