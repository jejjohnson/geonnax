"""`GeoContextEncoder`, which packs lon/lat, time and covariates into one vector.

The encoder is a stateless module; it has no learnable parameters.
"""

from __future__ import annotations

from typing import Literal

import einx
import equinox as eqx
import jax.numpy as jnp
from functax.geometry import lonlat_to_unit
from jaxtyping import Array, Float, Num

from geonnax._src._checks import (
    promote_to_floating as _promote_to_floating,
)
from geonnax._src.encoders._coordinates import cyclic_encode, lonlat_scale


def _as_scalar(value: Num[Array, ""] | float, name: str) -> Float[Array, ""]:
    """Coerce a scalar input to a floating 0-d array, rejecting arrays."""
    array = jnp.asarray(value)
    if array.ndim != 0:
        raise ValueError(
            f"{name} must be a scalar; got shape {array.shape}. "
            "Use jax.vmap to encode a batch of observations."
        )
    return _promote_to_floating(array)


class GeoContextEncoder(eqx.Module):
    """Encode geoscience metadata into a single context vector.

    The context is the concatenation `c = [c_ll, c_t, x]` of the lon/lat block,
    the time block and the covariates `x`, with `c ∈ ℝ^F`. It is a conditioning
    vector for a downstream model, such as the `condition` argument of a
    conditional normalizing flow or an anomaly scorer. Each block is chosen by
    the options below.

    Features are concatenated in the fixed order
    `[lon/lat block, time block, extra block]`:

    | Block | Option | Features |
    | --- | --- | --- |
    | lon/lat | `"spherical"` | `[cosϕ cosλ, cosϕ sinλ, sinϕ]` (3) |
    | lon/lat | `"sincos"` | `[cosλ, sinλ, ϕ/90]` (3) |
    | lon/lat | `"raw"` | `[lon, lat]` rescaled to `[-1, 1]` (2) |
    | time | `"cyclic"` | `[cos(2π d/P), sin(2π d/P)]` (2) |
    | time | `"raw"` | `[d/P]` (1) |
    | extra | — | covariate values in **sorted key order** |

    where `λ` is longitude, `ϕ` is latitude, `d` is day of year and `P` is
    `period`. The cyclic blocks put cosine before sine, matching
    `geonnax.encoders.cyclic_encode`.

    Inputs are in **degrees** (`lat ∈ [-90, 90]`, `lon ∈ [-180, 180]`) with
    `day_of_year ∈ [0, period)`. Values outside those ranges are not clipped,
    since validation is shape-only and the encoder stays `jit`-safe. The
    `"raw"` longitude feature jumps at the dateline, so use `"sincos"` or
    `"spherical"` to avoid the jump.

    Args:
        use_latlon: Whether to encode longitude and latitude.
        latlon_encoding: One of `"spherical"`, `"sincos"` or `"raw"`.
        use_time: Whether to encode day of year.
        time_encoding: One of `"cyclic"` or `"raw"`.
        period: Days `P` in a full seasonal cycle, which must be positive.
        include_extra: Whether to accept an `extra` covariate mapping.

    Examples:
        A single observation with three spherical and two cyclic-time features:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> from geonnax.encoders import GeoContextEncoder
        >>> encoder = GeoContextEncoder()
        >>> encoder(lat=45.0, lon=10.0, day_of_year=200.0).shape
        (5,)

        Batch with `jax.vmap`, where `extra` is a pytree of covariates:

        >>> batched = jax.vmap(
        ...     lambda lat, lon, doy, extra: encoder(
        ...         lat=lat, lon=lon, day_of_year=doy, extra=extra
        ...     )
        ... )
        >>> out = batched(
        ...     jnp.linspace(-60.0, 60.0, 4),
        ...     jnp.linspace(-120.0, 120.0, 4),
        ...     jnp.array([1.0, 90.0, 180.0, 270.0]),
        ...     {"wind": jnp.zeros((4, 2)), "sigma": jnp.ones((4,))},
        ... )
        >>> out.shape
        (4, 8)
        >>> encoder.output_dim(extra_dim=3)
        8
    """

    use_latlon: bool = eqx.field(static=True, default=True)
    latlon_encoding: Literal["spherical", "sincos", "raw"] = eqx.field(
        static=True, default="spherical"
    )
    use_time: bool = eqx.field(static=True, default=True)
    time_encoding: Literal["cyclic", "raw"] = eqx.field(static=True, default="cyclic")
    period: float = eqx.field(static=True, default=365.25)
    include_extra: bool = eqx.field(static=True, default=True)

    def __post_init__(self) -> None:
        if self.latlon_encoding not in {"spherical", "sincos", "raw"}:
            raise ValueError(
                "latlon_encoding must be one of 'spherical', 'sincos', 'raw'; "
                f"got {self.latlon_encoding!r}."
            )
        if self.time_encoding not in {"cyclic", "raw"}:
            # 'fourier' is named in the error because it is planned, not built
            hint = (
                " ('fourier' is planned but not yet implemented; compose "
                "functax.basis.features.seasonal_features for multi-harmonic "
                "features.)"
                if self.time_encoding == "fourier"
                else ""
            )
            raise ValueError(
                "time_encoding must be one of 'cyclic', 'raw'; "
                f"got {self.time_encoding!r}.{hint}"
            )
        if self.period <= 0.0:
            raise ValueError(f"period must be positive; got {self.period}.")
        if not (self.use_latlon or self.use_time or self.include_extra):
            raise ValueError(
                "at least one of use_latlon, use_time, include_extra must be "
                "enabled; got all disabled."
            )

    def output_dim(self, extra_dim: int = 0) -> int:
        """Return the number of context features produced by this encoder.

        Args:
            extra_dim: Total number of features `k` contributed by the
                `extra` covariates. Must be `0` when `include_extra` is
                `False`.

        Returns:
            The trailing dimension `F` of the encoded context vector.

        Raises:
            ValueError: If `extra_dim` is negative, or is non-zero while
                `include_extra` is `False`.

        Examples:
            The default encoder gives three spherical and two cyclic features:

            >>> from geonnax.encoders import GeoContextEncoder
            >>> GeoContextEncoder().output_dim()
            5

            Raw longitude and latitude with two covariates:

            >>> GeoContextEncoder(latlon_encoding="raw").output_dim(extra_dim=2)
            6

            Time switched off:

            >>> GeoContextEncoder(use_time=False).output_dim()
            3
        """
        if extra_dim < 0:
            raise ValueError(f"extra_dim must be non-negative; got {extra_dim}.")
        if extra_dim and not self.include_extra:
            raise ValueError(
                f"extra_dim must be 0 when include_extra=False; got {extra_dim}."
            )

        n_latlon = 0
        if self.use_latlon:
            n_latlon = 2 if self.latlon_encoding == "raw" else 3
        n_time = 0
        if self.use_time:
            n_time = 1 if self.time_encoding == "raw" else 2
        return n_latlon + n_time + extra_dim

    def _encode_latlon(self, lat: Array, lon: Array) -> Float[Array, " F"]:
        """Encode one longitude and latitude pair with the `latlon_encoding` block."""
        # (λ, ϕ) as a batch of one, so the batched helpers apply
        lonlat = einx.id("a -> 1 a", jnp.stack([lon, lat]))
        if self.latlon_encoding == "raw":
            return lonlat_scale(lonlat)[0]
        if self.latlon_encoding == "spherical":
            # p = (cos ϕ cos λ, cos ϕ sin λ, sin ϕ), with λ and ϕ in degrees
            return lonlat_to_unit(_promote_to_floating(lonlat), unit="degrees")[0]
        # y = [cos λ, sin λ, ϕ / 90], with the cosine and sine from the shared helper
        lon_cyc = cyclic_encode(jnp.deg2rad(lonlat[:, :1]))[0]
        return jnp.concatenate([lon_cyc, einx.id("-> 1", lat / 90.0)])

    def _encode_time(self, day_of_year: Array) -> Float[Array, " F"]:
        """Encode a day of year with the `time_encoding` block."""
        # s = d / P, the fraction of a seasonal cycle
        scaled = day_of_year / self.period
        if self.time_encoding == "raw":
            return einx.id("-> 1", scaled)
        # θ = 2π s
        angle = 2.0 * jnp.pi * scaled
        return cyclic_encode(einx.id("-> 1 1", angle))[0]

    def __call__(
        self,
        *,
        lat: Num[Array, ""] | float | None = None,
        lon: Num[Array, ""] | float | None = None,
        day_of_year: Num[Array, ""] | float | None = None,
        extra: dict[str, Num[Array, "..."]] | None = None,
    ) -> Float[Array, " F"]:
        """Encode one observation's metadata into a context vector.

        Args:
            lat: Scalar latitude in degrees. Required when `use_latlon` is
                `True`, forbidden otherwise.
            lon: Scalar longitude in degrees. Required when `use_latlon` is
                `True`, forbidden otherwise.
            day_of_year: Scalar day of year. Required when `use_time` is
                `True`, forbidden otherwise.
            extra: Optional covariate mapping. Each value is a scalar (one
                feature) or a `(k,)` vector (`k` features). Keys are
                concatenated in sorted order. Forbidden when `include_extra`
                is `False`.

        Returns:
            Context vector `c ∈ ℝ^F`, where `F` is `output_dim` evaluated
            with the total width of `extra`.

        Raises:
            ValueError: If a required input is missing, a disabled input is
                supplied, or an input has the wrong shape.

        Examples:
            A methane-style context with geometry, season and covariates:

            >>> import jax.numpy as jnp
            >>> from geonnax.encoders import GeoContextEncoder
            >>> encoder = GeoContextEncoder(latlon_encoding="spherical")
            >>> context = encoder(
            ...     lat=31.7,
            ...     lon=-102.1,
            ...     day_of_year=204.0,
            ...     extra={"wind": jnp.array([3.2, -1.1]), "sigma": 12.0},
            ... )
            >>> context.shape
            (8,)

            A sea-surface context with no covariates:

            >>> sst = GeoContextEncoder(include_extra=False)
            >>> sst(lat=-20.0, lon=175.0, day_of_year=15.0).shape
            (5,)
        """
        blocks: list[Array] = []

        if self.use_latlon:
            if lat is None or lon is None:
                raise ValueError(
                    "lat and lon must both be provided when use_latlon=True."
                )
            lat_arr = _as_scalar(lat, name="lat")
            lon_arr = _as_scalar(lon, name="lon")
            blocks.append(self._encode_latlon(lat_arr, lon_arr))
        elif lat is not None or lon is not None:
            raise ValueError("lat and lon must be omitted when use_latlon=False.")

        if self.use_time:
            if day_of_year is None:
                raise ValueError("day_of_year must be provided when use_time=True.")
            blocks.append(self._encode_time(_as_scalar(day_of_year, "day_of_year")))
        elif day_of_year is not None:
            raise ValueError("day_of_year must be omitted when use_time=False.")

        if not self.include_extra and extra is not None:
            raise ValueError("extra must be omitted when include_extra=False.")
        if self.include_extra and extra is not None:
            # sorted keys keep the layout deterministic across calls
            for name in sorted(extra):
                value = jnp.asarray(extra[name])
                if value.ndim > 1:
                    raise ValueError(
                        f"extra[{name!r}] must be a scalar or a (k,) vector; "
                        f"got shape {value.shape}."
                    )
                blocks.append(jnp.atleast_1d(_promote_to_floating(value)))

        if not blocks:
            raise ValueError(
                "no context features were produced; provide extra covariates "
                "when use_latlon and use_time are both False."
            )
        return jnp.concatenate(blocks)
