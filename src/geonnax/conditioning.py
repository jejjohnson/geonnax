"""Conditioning: neural fields whose layers are changed by a context or latent code.

`ConditionedINR` puts a conditioner ``g(h, c) -> y`` in each layer of a network, and
`HyperSIREN` builds the NIF composite (Pan, Brunton and Kutz, JMLR 2023), whose
forward pass is a `GeneratedSiren`. The conditioners themselves
(`AbstractConditioner`, `ConcatConditioner`, `AffineModulation`, `HyperLinear`) live
in ``gauss_flows_maps.conditioning``. The code lives in ``geonnax._src.conditioning``.
"""

from geonnax._src.conditioning._inr import (
    ConditionedINR,
    GeneratedSiren,
    HyperSIREN,
)


__all__ = [
    "ConditionedINR",
    "GeneratedSiren",
    "HyperSIREN",
]
