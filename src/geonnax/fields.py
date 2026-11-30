"""Neural fields: networks that map coordinates to values.

SIREN and its layer specs, the multi-scale SIREN, the multiplicative filter
networks (Fourier and Gabor), the Bayesian Neural Field core and the separable
neural field. Each takes a single coordinate vector; use `jax.vmap` to batch.
The code lives in ``geonnax._src.fields``, one private file per network.
"""

from geonnax._src.fields._mfn import (
    FourierFilter,
    FourierNet,
    GaborFilter,
    GaborNet,
    mfn_forward,
)
from geonnax._src.fields._multiscale_siren import (
    MultiScaleSIREN,
    log_spaced_omegas,
)
from geonnax._src.fields._neural_field import (
    NeuralFieldMLP,
)
from geonnax._src.fields._separable import (
    SeparableINR,
)
from geonnax._src.fields._siren import (
    SIREN,
    SirenDense,
    SirenLayerSpec,
    SirenLayerType,
    build_siren_specs,
    siren_W_limit,
)


__all__ = [
    "SIREN",
    "FourierFilter",
    "FourierNet",
    "GaborFilter",
    "GaborNet",
    "MultiScaleSIREN",
    "NeuralFieldMLP",
    "SeparableINR",
    "SirenDense",
    "SirenLayerSpec",
    "SirenLayerType",
    "build_siren_specs",
    "log_spaced_omegas",
    "mfn_forward",
    "siren_W_limit",
]
