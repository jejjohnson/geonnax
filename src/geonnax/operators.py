"""Neural operators: networks that map functions to functions.

The Fourier (`FNO`), spherical Fourier (`SFNO`), wavelet (`WNO`),
convolutional (`CNO`), local (`LNO`), manifold (`ManifoldNO`) and multi-scale
wavelet-transformer (`MSWT`) operators, and Geo-FNO (`GeoFNO` with its chart
`LearnedDeformation`) for point clouds. The code lives in
``geonnax._src.operators``, one private file per operator.
"""

from geonnax._src.operators._cno import (
    CNO,
    CNOBlock,
    CNOResBlock,
    ConvolutionalNeuralOperator,
)
from geonnax._src.operators._deformation import (
    DeformationKind,
    LearnedDeformation,
)
from geonnax._src.operators._fno import (
    FNO,
    DomainPadding,
    FNOBlock,
    FourierNeuralOperator,
)
from geonnax._src.operators._geofno import (
    GeoFNO,
)
from geonnax._src.operators._lno import (
    LNO,
    LocalNeuralOperator,
    cno_receptive_radius,
)
from geonnax._src.operators._manifold_no import (
    ManifoldNO,
    ManifoldNOBlock,
)
from geonnax._src.operators._mswt import (
    MSWT,
    MSWTBlock,
    MultiScaleWaveletTransformer,
    WaveletDownsample,
    WaveletUpsample,
)
from geonnax._src.operators._sfno import (
    SFNO,
    SphericalFNOBlock,
)
from geonnax._src.operators._wno import (
    WNO,
    WaveletNeuralOperator,
    WNOBlock,
)


__all__ = [
    "CNO",
    "FNO",
    "LNO",
    "MSWT",
    "SFNO",
    "WNO",
    "CNOBlock",
    "CNOResBlock",
    "ConvolutionalNeuralOperator",
    "DeformationKind",
    "DomainPadding",
    "FNOBlock",
    "FourierNeuralOperator",
    "GeoFNO",
    "LearnedDeformation",
    "LocalNeuralOperator",
    "MSWTBlock",
    "ManifoldNO",
    "ManifoldNOBlock",
    "MultiScaleWaveletTransformer",
    "SphericalFNOBlock",
    "WNOBlock",
    "WaveletDownsample",
    "WaveletNeuralOperator",
    "WaveletUpsample",
    "cno_receptive_radius",
]
