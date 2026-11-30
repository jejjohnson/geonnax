"""Argument checks and dtype coercions shared by the geonnax modules."""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
from jaxtyping import Array, Float, Num


def require_positive(**values: float) -> None:
    """Raise ``ValueError`` if any keyword value is non-positive.

    Examples:
        >>> from geonnax._src._checks import require_positive
        >>> require_positive(omega=30.0, width=1.0)  # passes silently
    """
    for name, v in values.items():
        if v <= 0:
            raise ValueError(f"{name} must be > 0, got {v}.")


def validate_lonlat_shape(lonlat: Float[Array, ...], *, name: str = "lonlat") -> None:
    if lonlat.ndim != 2 or lonlat.shape[-1] != 2:
        raise ValueError(f"{name} must be (N, 2); got shape {lonlat.shape}.")


def validate_range(bounds: tuple[float, float], *, name: str) -> None:
    lower, upper = bounds
    if upper <= lower:
        raise ValueError(f"{name} must satisfy min < max; got {bounds}.")


def validate_input_unit(input_unit: Literal["degrees", "radians"]) -> None:
    if input_unit not in {"degrees", "radians"}:
        raise ValueError(
            f"input_unit must be 'degrees' or 'radians'; got {input_unit!r}."
        )


def promote_to_floating(x: Num[Array, ...]) -> Float[Array, ...]:
    """Promote integer arrays to ``float32`` so affine ops don't truncate."""
    if jnp.issubdtype(x.dtype, jnp.integer):
        return x.astype(jnp.float32)
    return x
