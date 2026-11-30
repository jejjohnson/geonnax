"""Uncertainty: heads and cores that make a network say how sure it is.

Distance-aware Gaussian-process heads (`RandomFeatureGaussianProcess`,
`LaplaceRandomFeatureCovariance`), the deep VSSGP core, BatchEnsemble layers,
heteroscedastic and mixture-density heads, the NCP input perturbation and a
linear-chain CRF. The code lives in ``geonnax._src.uncertainty``, one private
file per family.
"""

from geonnax._src.uncertainty._crf import (
    LinearChainCRF,
)
from geonnax._src.uncertainty._ensemble import (
    DenseRank1,
    LayerNormEnsemble,
    MultiHeadAttentionBE,
    Rank1ProjInit,
    apply_rank1_proj,
    init_rank1_proj,
)
from geonnax._src.uncertainty._heteroscedastic import (
    GaussianRegressionHead,
    HeteroscedasticHead,
    MCSigmoidDenseFA,
    MCSoftmaxDenseFA,
    hetero_noisy_logits,
)
from geonnax._src.uncertainty._mixture import (
    MixtureOfGaussiansDenseHead,
)
from geonnax._src.uncertainty._ncp import (
    NCPContinuousPerturb,
)
from geonnax._src.uncertainty._sngp import (
    LaplaceRandomFeatureCovariance,
    RandomFeatureGaussianProcess,
)
from geonnax._src.uncertainty._vssgp import (
    DeepVSSGPCore,
)


__all__ = [
    "DeepVSSGPCore",
    "DenseRank1",
    "GaussianRegressionHead",
    "HeteroscedasticHead",
    "LaplaceRandomFeatureCovariance",
    "LayerNormEnsemble",
    "LinearChainCRF",
    "MCSigmoidDenseFA",
    "MCSoftmaxDenseFA",
    "MixtureOfGaussiansDenseHead",
    "MultiHeadAttentionBE",
    "NCPContinuousPerturb",
    "RandomFeatureGaussianProcess",
    "Rank1ProjInit",
    "apply_rank1_proj",
    "hetero_noisy_logits",
    "init_rank1_proj",
]
