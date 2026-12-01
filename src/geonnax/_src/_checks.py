"""Argument checks and dtype coercions shared by the geonnax modules."""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
from jaxtyping import Array, Float, Num


def require_positive(**values: float) -> None:
    """Raise `ValueError` if any keyword value is non-positive.

    Every keyword is checked against `v > 0`; the error names the first
    failing argument, so a caller sees which value to fix.

    Args:
        **values: Named scalars to check, for example `omega` or `width`.

    Raises:
        ValueError: If any value is `<= 0`.

    Examples:
        Positive values pass silently:

        >>> from geonnax._src._checks import require_positive
        >>> require_positive(omega=30.0, width=1.0)

        A zero width is rejected:

        >>> require_positive(width=0.0)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: width must be > 0, got 0.0.

        Composition with a constructor check, the same call in `init`:

        >>> def make_grid(n: float, spacing: float) -> float:
        ...     require_positive(n=n, spacing=spacing)
        ...     return n * spacing
        >>> make_grid(4.0, 0.5)
        2.0
    """
    for name, v in values.items():
        if v <= 0:
            raise ValueError(f"{name} must be > 0, got {v}.")


def validate_lonlat_shape(lonlat: Float[Array, ...], *, name: str = "lonlat") -> None:
    """Check that `lonlat` is a batch of `(lon, lat)` pairs, shape `(N, 2)`.

    Args:
        lonlat: Coordinates to check, expected shape `(N, 2)`.
        name: Argument name used in the error message.

    Raises:
        ValueError: If `lonlat` is not two-dimensional with last axis of size 2.

    Examples:
        A `(3, 2)` array passes silently:

        >>> import jax.numpy as jnp
        >>> from geonnax._src._checks import validate_lonlat_shape
        >>> validate_lonlat_shape(jnp.zeros((3, 2)))

        A single pair of shape `(2,)` is rejected, since the batch axis is missing:

        >>> validate_lonlat_shape(jnp.zeros(2))  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: lonlat must be (N, 2); got shape (2,).

        Three columns are rejected as well:

        >>> wide = jnp.zeros((5, 3))
        >>> validate_lonlat_shape(wide)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: lonlat must be (N, 2); got shape (5, 3).
    """
    if lonlat.ndim != 2 or lonlat.shape[-1] != 2:
        raise ValueError(f"{name} must be (N, 2); got shape {lonlat.shape}.")


def validate_range(bounds: tuple[float, float], *, name: str) -> None:
    """Check that `bounds = (lower, upper)` is a non-empty interval.

    Args:
        bounds: The pair `(lower, upper)`, with `lower < upper` required.
        name: Argument name used in the error message.

    Raises:
        ValueError: If `upper <= lower`.

    Examples:
        A proper interval passes silently:

        >>> from geonnax._src._checks import validate_range
        >>> validate_range((-180.0, 180.0), name="lon")

        An empty interval is rejected:

        >>> validate_range((1.0, 1.0), name="lat")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: lat must satisfy min < max; got (1.0, 1.0).

        A reversed interval is rejected as well:

        >>> validate_range((2.0, -2.0), name="x")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: x must satisfy min < max; got (2.0, -2.0).
    """
    lower, upper = bounds
    if upper <= lower:
        raise ValueError(f"{name} must satisfy min < max; got {bounds}.")


def validate_input_unit(input_unit: Literal["degrees", "radians"]) -> None:
    """Check that `input_unit` names one of the two supported angle units.

    Args:
        input_unit: Either `"degrees"` or `"radians"`.

    Raises:
        ValueError: If `input_unit` is any other string.

    Examples:
        Both supported units pass silently:

        >>> from geonnax._src._checks import validate_input_unit
        >>> validate_input_unit("degrees")
        >>> validate_input_unit("radians")

        Any other unit is rejected:

        >>> validate_input_unit("turns")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ValueError: input_unit must be 'degrees' or 'radians'; got 'turns'.
    """
    if input_unit not in {"degrees", "radians"}:
        raise ValueError(
            f"input_unit must be 'degrees' or 'radians'; got {input_unit!r}."
        )


def promote_to_floating(x: Num[Array, ...]) -> Float[Array, ...]:
    """Promote integer arrays to `float32` so affine ops do not truncate.

    Floating arrays are returned unchanged, so their dtype is preserved.

    Args:
        x: Any numeric array, integer or floating.

    Returns:
        `x` cast to `float32` if it is an integer array, otherwise `x` itself.

    Examples:
        An integer array comes back as `float32`:

        >>> import jax.numpy as jnp
        >>> from geonnax._src._checks import promote_to_floating
        >>> promote_to_floating(jnp.array([1, 2, 3])).dtype
        dtype('float32')

        A `bfloat16` array keeps its dtype:

        >>> promote_to_floating(jnp.zeros(2, dtype=jnp.bfloat16)).dtype
        dtype(bfloat16)

        Under `vmap` each row is promoted the same way:

        >>> import jax
        >>> jax.vmap(promote_to_floating)(jnp.ones((2, 3), dtype=jnp.int32)).shape
        (2, 3)
    """
    if jnp.issubdtype(x.dtype, jnp.integer):
        return x.astype(jnp.float32)
    return x
