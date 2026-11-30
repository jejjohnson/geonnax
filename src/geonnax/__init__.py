"""Pure-Equinox neural network model zoo.

geonnax holds deterministic neural-network cores — SIREN, MFN, random
features, SNGP / VSSGP basis maps, conditioning / hypernetworks, geo
encoders, Slepian eigenfunctions — as plain ``equinox.Module`` classes
with no NumPyro dependency. Probabilistic libraries layer on top by
wrapping a geonnax core and swapping its named parameters for
sample / param sites.

Submodules:

- `geonnax.fields` — neural fields: ``SIREN``, ``MultiScaleSIREN``, the
  Fourier and Gabor multiplicative filter networks, ``NeuralFieldMLP`` (the
  Bayesian Neural Field core) and ``SeparableINR``.
- `geonnax.encoders` — coordinate, context, random Fourier and Slepian
  encoders, the lon/lat helpers and the preprocessing helpers.
- `geonnax.conditioning` — conditioners, ``ConditionedINR`` and
  ``HyperSIREN``.
- `geonnax.layers` — the convolution, attention, spectral-mixing and
  normalisation layers, ``SpectralNormalization`` among them.
- `geonnax.fno`, `geonnax.sfno`, `geonnax.wno`, `geonnax.cno`, `geonnax.lno`,
  `geonnax.manifold_no`, `geonnax.mswt`, `geonnax.geofno` — the neural
  operators.
- `geonnax.unet` — the U-Nets.
- `geonnax.sngp`, `geonnax.vssgp`, `geonnax.ensemble`,
  `geonnax.heteroscedastic`, `geonnax.mixture`, `geonnax.ncp`, `geonnax.crf`
  — the uncertainty heads and cores.

The bases, sphere geometry, field derivatives and transforms live in functax,
which geonnax depends on.
"""

from geonnax import (
    cno,
    conditioning,
    crf,
    encoders,
    ensemble,
    fields,
    fno,
    geofno,
    heteroscedastic,
    layers,
    lno,
    manifold_no,
    mixture,
    mswt,
    ncp,
    sfno,
    sngp,
    unet,
    vssgp,
    wno,
)
from geonnax.cno import CNO, CNOBlock, CNOResBlock, ConvolutionalNeuralOperator
from geonnax.conditioning import (
    AbstractConditioner,
    AffineModulation,
    ConcatConditioner,
    ConditionedINR,
    FiLM,
    GeneratedSiren,
    HyperLinear,
    HyperSIREN,
)
from geonnax.crf import LinearChainCRF
from geonnax.encoders import (
    Cartesian3DEncoder,
    CyclicEncoder,
    Deg2Rad,
    GaussianFourierEncoder,
    GeoContextEncoder,
    HybridSphericalSlepianEncoder,
    LonLatScale,
    OrthogonalRandomFeatures,
    SlepianEncoder,
    SphericalHarmonicEncoder,
    orthogonal_blocks,
)
from geonnax.ensemble import (
    DenseRank1,
    LayerNormEnsemble,
    MultiHeadAttentionBE,
    Rank1ProjInit,
    apply_rank1_proj,
    init_rank1_proj,
)
from geonnax.fields import (
    SIREN,
    FourierFilter,
    FourierNet,
    GaborFilter,
    GaborNet,
    MultiScaleSIREN,
    NeuralFieldMLP,
    SeparableINR,
    SirenDense,
    SirenLayerSpec,
    SirenLayerType,
    build_siren_specs,
    log_spaced_omegas,
    mfn_forward,
    siren_W_limit,
)
from geonnax.fno import FNO, DomainPadding, FNOBlock, FourierNeuralOperator
from geonnax.geofno import GeoFNO, LearnedDeformation
from geonnax.heteroscedastic import (
    GaussianRegressionHead,
    HeteroscedasticHead,
    MCSigmoidDenseFA,
    MCSoftmaxDenseFA,
    hetero_noisy_logits,
)
from geonnax.layers import (
    AntiAliasedActivation,
    Attention,
    BasisSpectralConv,
    BasisTransform,
    Block,
    ConvNeXtBlock,
    CPTensor,
    DenseTensor,
    Downsample,
    GlobalResponseNorm,
    LinearAttention,
    ResnetBlock,
    SpectralConv,
    SpectralNormalization,
    SphericalSpectralConv,
    SphericalWaveletConv,
    SqueezeExcitation,
    StandardizedConv,
    TTTensor,
    TuckerTensor,
    Upsample,
    WaveletAttention,
    WaveletConv,
    WindowedAttention,
    band_limited_resize,
    init_factorized_tensor,
)
from geonnax.lno import LNO, LocalNeuralOperator, cno_receptive_radius
from geonnax.manifold_no import ManifoldNO, ManifoldNOBlock
from geonnax.mixture import MixtureOfGaussiansDenseHead
from geonnax.mswt import MSWT, MSWTBlock, MultiScaleWaveletTransformer
from geonnax.ncp import NCPContinuousPerturb
from geonnax.sfno import SFNO, SphericalFNOBlock
from geonnax.sngp import LaplaceRandomFeatureCovariance, RandomFeatureGaussianProcess
from geonnax.unet import NestedResidualUNet, Stage, UNet, XUNet
from geonnax.vssgp import DeepVSSGPCore
from geonnax.wno import WNO, WaveletNeuralOperator, WNOBlock


__version__ = "0.0.11"  # x-release-please-version

__all__ = [
    "CNO",
    "FNO",
    "LNO",
    "MSWT",
    "SFNO",
    "SIREN",
    "WNO",
    "AbstractConditioner",
    "AffineModulation",
    "AntiAliasedActivation",
    "Attention",
    "BasisSpectralConv",
    "BasisTransform",
    "Block",
    "CNOBlock",
    "CNOResBlock",
    "CPTensor",
    "Cartesian3DEncoder",
    "ConcatConditioner",
    "ConditionedINR",
    "ConvNeXtBlock",
    "ConvolutionalNeuralOperator",
    "CyclicEncoder",
    "DeepVSSGPCore",
    "Deg2Rad",
    "DenseRank1",
    "DenseTensor",
    "DomainPadding",
    "Downsample",
    "FNOBlock",
    "FiLM",
    "FourierFilter",
    "FourierNet",
    "FourierNeuralOperator",
    "GaborFilter",
    "GaborNet",
    "GaussianFourierEncoder",
    "GaussianRegressionHead",
    "GeneratedSiren",
    "GeoContextEncoder",
    "GeoFNO",
    "GlobalResponseNorm",
    "HeteroscedasticHead",
    "HybridSphericalSlepianEncoder",
    "HyperLinear",
    "HyperSIREN",
    "LaplaceRandomFeatureCovariance",
    "LayerNormEnsemble",
    "LearnedDeformation",
    "LinearAttention",
    "LinearChainCRF",
    "LocalNeuralOperator",
    "LonLatScale",
    "MCSigmoidDenseFA",
    "MCSoftmaxDenseFA",
    "MSWTBlock",
    "ManifoldNO",
    "ManifoldNOBlock",
    "MixtureOfGaussiansDenseHead",
    "MultiHeadAttentionBE",
    "MultiScaleSIREN",
    "MultiScaleWaveletTransformer",
    "NCPContinuousPerturb",
    "NestedResidualUNet",
    "NeuralFieldMLP",
    "OrthogonalRandomFeatures",
    "RandomFeatureGaussianProcess",
    "Rank1ProjInit",
    "ResnetBlock",
    "SeparableINR",
    "SirenDense",
    "SirenLayerSpec",
    "SirenLayerType",
    "SlepianEncoder",
    "SpectralConv",
    "SpectralNormalization",
    "SphericalFNOBlock",
    "SphericalHarmonicEncoder",
    "SphericalSpectralConv",
    "SphericalWaveletConv",
    "SqueezeExcitation",
    "Stage",
    "StandardizedConv",
    "TTTensor",
    "TuckerTensor",
    "UNet",
    "Upsample",
    "WNOBlock",
    "WaveletAttention",
    "WaveletConv",
    "WaveletNeuralOperator",
    "WindowedAttention",
    "XUNet",
    "__version__",
    "apply_rank1_proj",
    "band_limited_resize",
    "build_siren_specs",
    "cno",
    "cno_receptive_radius",
    "conditioning",
    "crf",
    "encoders",
    "ensemble",
    "fields",
    "fno",
    "geofno",
    "hetero_noisy_logits",
    "heteroscedastic",
    "init_factorized_tensor",
    "init_rank1_proj",
    "layers",
    "lno",
    "log_spaced_omegas",
    "manifold_no",
    "mfn_forward",
    "mixture",
    "mswt",
    "ncp",
    "orthogonal_blocks",
    "sfno",
    "siren_W_limit",
    "sngp",
    "unet",
    "vssgp",
    "wno",
]
