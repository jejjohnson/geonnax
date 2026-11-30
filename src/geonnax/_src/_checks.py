"""Argument checks shared by the geonnax constructors."""

from __future__ import annotations


def require_positive(**values: float) -> None:
    """Raise ``ValueError`` if any keyword value is non-positive.

    Examples:
        >>> from geonnax._src._checks import require_positive
        >>> require_positive(omega=30.0, width=1.0)  # passes silently
    """
    for name, v in values.items():
        if v <= 0:
            raise ValueError(f"{name} must be > 0, got {v}.")
