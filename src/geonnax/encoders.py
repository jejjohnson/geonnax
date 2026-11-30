"""Encoders: what turns coordinates and covariates into network inputs.

Coordinate encoders for lon/lat and the sphere, as functions and as stateless
modules; `GeoContextEncoder` for lon/lat, time and covariates; random Fourier
encoders; Slepian encoders; and the preprocessing helpers (pairwise
interactions, standardisation). The bases themselves live in `functax.basis`.
The code lives in ``geonnax._src.encoders``, one private file per family.
"""

from geonnax._src.encoders._context import (
    GeoContextEncoder,
)
from geonnax._src.encoders._coordinates import (
    Cartesian3DEncoder,
    CyclicEncoder,
    Deg2Rad,
    LonLatScale,
    SphericalHarmonicEncoder,
    cyclic_encode,
    lonlat_scale,
    spherical_harmonic_encode,
)
from geonnax._src.encoders._fourier import (
    GaussianFourierEncoder,
    OrthogonalRandomFeatures,
    orthogonal_blocks,
)
from geonnax._src.encoders._preprocessing import (
    interaction_features,
    standardize,
    unstandardize,
)
from geonnax._src.encoders._slepian import (
    HybridSphericalSlepianEncoder,
    SlepianEncoder,
)


__all__ = [
    "Cartesian3DEncoder",
    "CyclicEncoder",
    "Deg2Rad",
    "GaussianFourierEncoder",
    "GeoContextEncoder",
    "HybridSphericalSlepianEncoder",
    "LonLatScale",
    "OrthogonalRandomFeatures",
    "SlepianEncoder",
    "SphericalHarmonicEncoder",
    "cyclic_encode",
    "interaction_features",
    "lonlat_scale",
    "orthogonal_blocks",
    "spherical_harmonic_encode",
    "standardize",
    "unstandardize",
]
