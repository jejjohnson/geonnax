"""Conditioning: layers that change a network with a context or latent code.

A conditioner is a layer ``c(h, z) -> y`` that transforms an inner activation
``h`` with a code ``z``: `ConcatConditioner`, `AffineModulation` (also `FiLM`)
and `HyperLinear`. `ConditionedINR` puts one in each layer of a network, and
`HyperSIREN` builds the NIF composite (Pan, Brunton and Kutz, JMLR 2023).
The code lives in ``geonnax._src.conditioning``.
"""

from geonnax._src.conditioning._conditioners import (
    AbstractConditioner,
    AffineModulation,
    ConcatConditioner,
    FiLM,
    HyperLinear,
)
from geonnax._src.conditioning._inr import (
    ConditionedINR,
    GeneratedSiren,
    HyperSIREN,
)


__all__ = [
    "AbstractConditioner",
    "AffineModulation",
    "ConcatConditioner",
    "ConditionedINR",
    "FiLM",
    "GeneratedSiren",
    "HyperLinear",
    "HyperSIREN",
]
