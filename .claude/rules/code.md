---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Module map

| Public module | Code in `_src/` | Owns |
|---|---|---|
| `geonnax.fields` | `fields/` (`_siren`, `_multiscale_siren`, `_mfn`, `_neural_field`, `_separable`) | `SIREN`, `SirenDense`, the SIREN init rules, `MultiScaleSIREN`, `FourierNet` / `GaborNet`, `NeuralFieldMLP` (the BayesNF network), `SeparableINR` |
| `geonnax.operators` | `operators/` (`_fno`, `_sfno`, `_wno`, `_cno`, `_lno`, `_manifold_no`, `_mswt`, `_deformation`, `_geofno`) | `FNO`, `SFNO`, `WNO`, `CNO`, `LNO`, `ManifoldNO`, `MSWT` and their blocks; `GeoFNO` and its chart `LearnedDeformation` |
| `geonnax.backbones` | `backbones/` (`_unet`, `_nested_unet`) | `UNet` (alias `XUNet`), `Stage`, `NestedResidualUNet` |
| `geonnax.layers` | `layers/` (one file per family, `_primitives` for the shared building helpers) | `StandardizedConv`, `Downsample` / `Upsample`, `band_limited_resize` / `AntiAliasedActivation`, the blocks, `GlobalResponseNorm`, `SpectralNormalization`, attention (`Attention`, `LinearAttention`, `WindowedAttention`, `WaveletAttention`), `SpectralConv` + factorized weights, the basis, spherical and wavelet convolutions, `dwt` / `idwt` |
| `geonnax.encoders` | `encoders/` (`_coordinates`, `_context`, `_fourier`, `_slepian`, `_preprocessing`) | lon/lat helpers (`lonlat_scale`, `cyclic_encode`, `spherical_harmonic_encode`) and their modules, `GeoContextEncoder`, `GaussianFourierEncoder`, `OrthogonalRandomFeatures`, the Slepian encoders, `interaction_features`, `standardize` / `unstandardize` |
| `geonnax.conditioning` | `conditioning/` (`_inr`) | `ConditionedINR`, `HyperSIREN` and its `GeneratedSiren`, built on the conditioners of `gauss_flows_maps.conditioning` |
| `geonnax.uncertainty` | `uncertainty/` (`_sngp`, `_vssgp`, `_ensemble`, `_heteroscedastic`, `_mixture`, `_crf`, `_ncp`) | the SNGP head and its Laplace covariance, the deep VSSGP core, BatchEnsemble layers, heteroscedastic heads and `GaussianRegressionHead`, the mixture-density head, a linear-chain CRF, NCP — each the deterministic half of a probabilistic layer pyrox builds |

## What geonnax is built on

| Library | geonnax uses it for | The rule it brings |
|---|---|---|
| **equinox** | Every model, layer and container is an `eqx.Module` pytree; `eqx.nn.Conv` / `Linear` / `GroupNorm` / `Dropout` inside layers; `eqx.tree_at` for functional updates | Modules are immutable: anything that "updates" (power-iteration state, the SNGP precision) returns a new module. Configuration (sizes, flags, activations, init constants) is `eqx.field(static=True)`; arrays are never static. No dataclasses, no mutable containers holding arrays. |
| **jax** | `jax.random`, `jit`, `vmap`, `grad`, FFTs | Explicit keys, split before reuse; pure forward passes; no Python control flow on traced values; one example per call, batch with `jax.vmap`. |
| **einx** | Named-axis contractions, transposes, broadcasts and reductions (`einx.dot`, `einx.id`, `einx.sum`, `einx.subtract`, …) | The house style for every reduction, transpose, broadcast and reshape of a dense array: no `axis=`, `.T`, `.reshape` or `None` index in `_src` (`tests/test_code_style.py`). A line that cannot use einx (a reshape into a grid of varying rank, a concatenation of a Python list) carries a `# not einx: <reason>` comment above its statement. |
| **jaxtyping** | Shape annotations (`Float[Array, "C *spatial"]`) | Annotate every public array argument and return; ruff ignores `F722` / `F821` / `UP037` in `src/` and `tests/` for them. |

From the stack, geonnax builds only on two Core packages: **functax**, which holds the bases, sphere grids and frames, field derivatives and transforms (import them from their functax family module), and **gauss-flows-maps**, whose `gauss_flows_maps.conditioning` holds the conditioners (`AbstractConditioner`, `ConcatConditioner`, `AffineModulation`, `HyperLinear`) that `ConditionedINR` and `HyperSIREN` are built from (jejjohnson/geonnax#205).

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A 1×1 conv, conv + norm + activation, a residual block | `eqx.nn.Conv` (see `layers._utils.pointwise`), `geonnax.layers.Block`, `ResnetBlock`, `ConvNeXtBlock` |
| Pixel-shuffle down / up-sampling, space-to-depth | `geonnax.layers.Downsample` / `Upsample`; the patterns in `layers._utils.shuffle_patterns` |
| Self-attention over a grid | `geonnax.layers.Attention`, `LinearAttention`, `WindowedAttention`, `WaveletAttention` |
| An FFT conv keeping the low modes | `geonnax.layers.SpectralConv` (dense / CP / Tucker / TT weights via `init_factorized_tensor`) |
| A spherical harmonic transform on a lat/lon grid | `functax.transform.SphericalHarmonicTransform`, `SphericalSpectralConv`; for wavelets `functax.transform.SphericalWaveletTransform`, `SphericalWaveletConv` |
| A discrete wavelet transform | `geonnax.layers.dwt` / `idwt`, `WaveletConv`; as matrices `functax.basis.local.wavelet_basis_1d` / `_2d` |
| Real spherical harmonics, Laplacian eigenfunctions, RBF / Gabor / Slepian columns, EOFs | `functax.basis` (`sphere.real_spherical_harmonics`, `fourier.fourier_basis`, `local.rbf_basis`, `local.gabor_frame_grid`, `slepian.slepian_cap_basis`, `eigen.eof_basis`, …) |
| Fourier / seasonal / interaction features | `functax.basis.features.fourier_features`, `seasonal_features`, `gaussian_window_features`; `geonnax.encoders.interaction_features` |
| Degrees → radians, lon/lat → unit sphere, cyclic sin/cos | `geonnax.encoders` functions and `functax.geometry.lonlat_to_unit`; as modules `geonnax.Deg2Rad`, `Cartesian3DEncoder`, `CyclicEncoder`, `SphericalHarmonicEncoder`, `GeoContextEncoder` |
| `cos(xW/ℓ)`, `sin(xW/ℓ)` random features, orthogonal frequency blocks | `functax.basis.features.rff_forward`, `rff_cosine_forward`; `geonnax.orthogonal_blocks`, `OrthogonalRandomFeatures` |
| A SIREN layer or its `U(-a, a)` init | `geonnax.SirenDense`, `SIREN`, `siren_W_limit`, `build_siren_specs` |
| FiLM / concat / hypernetwork conditioning | `gauss_flows_maps.conditioning.AffineModulation`, `ConcatConditioner`, `HyperLinear`; for a conditioned field `geonnax.ConditionedINR`, `HyperSIREN` |
| Spectral normalisation, power iteration | `geonnax.SpectralNormalization` |
| A mean plus input-dependent log σ regression head | `geonnax.GaussianRegressionHead` |
| An SNGP head, an EMA Laplace precision | `geonnax.RandomFeatureGaussianProcess`, `LaplaceRandomFeatureCovariance` |
| BatchEnsemble rank-1 layers | `geonnax.DenseRank1`, `LayerNormEnsemble`, `MultiHeadAttentionBE`, `init_rank1_proj` / `apply_rank1_proj` |
| Glorot init, positive-argument checks, a safe `sqrt` / `arccos` | the private helpers in the index (`ensemble._glorot_uniform`, `siren._require_positive`, …) |
| `x.reshape`, `x.T`, `x[:, None] * y`, `jnp.sum(x, axis=…)` in new code | einx: `einx.id("a b -> b a", x)`, `einx.multiply("n, n d -> n d", …)`, `einx.sum("[n] d", x)` |

## The contracts

Everything composes because it keeps these contracts; pyrox and kernellib
rely on them. Break one and the code runs on your example, then fails under
`vmap`, inside a wrapper, or in someone else's pipeline.

### 1. Modules: Equinox cores with an `init` constructor

- **Subclass `eqx.Module`.** Declare array leaves first, then configuration
  as `eqx.field(static=True)` (sizes, ranks, flags, activations, wavelet
  names, init constants). An array is never static (it is unhashable and
  breaks `jit`); a Python number that should be learnable is stored as an
  array (`jnp.asarray(lengthscale)`).
- **Construct with a classmethod `init(..., *, key, ...)`** that validates its
  arguments (raise `ValueError` naming the bad value), splits the key once
  per sub-module or parameter (`jax.random.split(key, n)`), draws the
  initial weights and calls `cls(...)`. Modules without random weights take
  no key: they are constructed directly (the coordinate encoders,
  `NCPContinuousPerturb`, `DomainPadding`) or by a keyless classmethod
  (`SlepianEncoder.from_cap`, `SphericalHarmonicTransform.init`). Never sample
  at call time to build weights.
- **One example per call.** Inputs carry no batch axis: vectors `(D,)` for
  dense / INR / head modules, `(C, *spatial)` channel-first fields for
  layers, operators and the U-Net, `(C, n_lat, n_lon)` on the sphere. Batch
  with `jax.vmap`. Basis functions are the exception: they take the `N`
  evaluation points and return `(N, M)` (the rows are points, not a batch).
- **Dimension-flexible where it can be.** Layers and operators take
  `num_spatial_dims` (or infer it from `len(n_modes)`) and work in 1-D, 2-D
  and 3-D; the tests parametrise `nd` over `1, 2, 3` (3 marked `slow`).
- **Read grid sizes at call time.** Weights are tied to modes, wavelet
  levels or harmonic degrees, not to the grid, so `SpectralConv` / `FNO` are
  resolution-invariant (`test_spectral_conv_resolution_invariance`); a layer
  that needs a fixed grid builds its tables in `init` and validates them
  there (`SphericalHarmonicTransform`, hence `SFNO`).
- **Functional state.** A module that tracks state returns a new module:
  `SpectralNormalization.__call__` returns `(new_module, y)`;
  `RandomFeatureGaussianProcess.update_precision` and
  `LaplaceRandomFeatureCovariance.update` return updated copies via
  `eqx.tree_at`.
- **Frozen arrays are leaves behind `jax.lax.stop_gradient`** at use
  (`RandomFeatureGaussianProcess.W` / `bias`, the SHT `synth` / `analy`
  tables, the spectral-norm iterates), not static fields. Weight decay needs
  no gradient, so also declare the field with
  `eqx.field(metadata={"trainable": False})`, which `geonnax.layers.trainable_filter`
  reads.
- **Stochastic forward passes take `key`.** `__call__(x, *, key)` for
  sampling heads; `key: Array | None = None` where randomness is optional
  (dropout in `ResnetBlock`, `ConvNeXtBlock`, `UNet`), with
  `eqx.nn.inference_mode` for deterministic evaluation.
- **Named parameters are API.** pyrox swaps fields by name; renaming `W`,
  `b`, `proj`, `generator`, `layers`, `Omega`, `phi`, `output_linear`, … is a
  breaking change (see "The public API").

### 2. Bases

The bases and their contract (an evaluation `Φ ∈ ℝ^{N×M}` plus the half a
prior needs: eigenvalues, a spectrum or per-atom geometry) belong to functax
now; see `functax.basis` and the last section of [`docs/api/encoders.md`](../../docs/api/encoders.md).
geonnax's networks consume them.

### 3. Numerics and initialisation

- **Init scales are part of the method.** Keep the published
  initialisation (SIREN's three regimes via `siren_W_limit`, Glorot for
  dense heads, small `head_scale` / `scale_init_factor` for SNGP and
  heteroscedastic heads, rank-1 vectors centred on 1) and cite it in the
  docstring.
- **Dtypes follow the input.** Build constants with the input's dtype
  (`jnp.zeros(n, dtype=x.dtype)`); integer coordinates are promoted with
  `geonnax._src._checks.promote_to_floating`. The suite runs in JAX's default float32 (no
  `conftest.py` enables x64), so tolerances there are float32 tolerances.
- **Traceability.** Validate configuration in `init` (concrete Python
  values); a forward pass may not branch in Python on array values. Shapes
  depend only on static fields and input shapes.
- **Stable formulas.** Floor norms before dividing (`_l2_normalize`,
  `_SIGMA_FLOOR` in `_src/layers/_spectral_norm.py`), symmetrise and jitter before a
  Cholesky (`LaplaceRandomFeatureCovariance._chol`), work in log space for
  CRF recursions, and guard `sqrt` / `arccos` / `log` at their singular
  points with a double `where`.
- **Grids.** Spectral layers keep `n_modes` below half of each extent;
  wavelet layers need each extent divisible by `2**level`; the SHT grid must
  resolve `l_max` (`n_lat > l_max`, `n_lon > 2·l_max`, checked in
  `SphericalHarmonicTransform.init`).

### The public API

- **Export** a new public name from the public module of its family
  (`src/geonnax/<module>.py`, import and `__all__`) and, unless it belongs
  only to that module's surface (a feature helper lives in `geonnax.encoders`
  only), from `src/geonnax/__init__.py`. The code goes in a private file under
  `src/geonnax/_src/<module>/`. Ruff's `RUF022` keeps every `__all__` sorted.
- **Document** it with a `::: geonnax.<module>.<Name>` entry on the module's
  page (`docs/api/fields.md`, `operators.md`, `backbones.md`, `layers.md`,
  `encoders.md`, `conditioning.md`, `uncertainty.md`), then run
  `uv run poe capabilities`.
- **Docstrings**: Google style; the model or formula in Unicode, never Sphinx / RST markup (`:math:`, `.. math::`,
  `:class:` roles, `::` literal blocks); shapes in the jaxtyping
  annotations and in the prose; a reference for a published method; and a
  plural `Examples:` section whose body is `>>>` doctest lines or a fenced
  block (`tests/test_docstrings.py`, `tests/test_docstrings_render.py`). The
  `>>>` examples are doctests: `uv run poe doctest` runs them all (CI does not, so
  run it when you touch a docstring); print shapes or rounded values.
- **Code style** follows the GeoStack `style-python` and `style-math` standards (jejjohnson/geonnax#188): a module docstring on every file; a one-line summary, then the defining equation in Unicode, then `Algorithm:`, `Args:` (meanings and symbols, no types, fields of an `eqx.Module` included), `Returns:`, `Raises:`, 2–3 doctested `Examples:` (typical, edge, composition) and `References:`; comments above the line, never beside it, with the Unicode equation above each mathematical line and `# --- stage ---` headers in long functions. `tests/test_code_style.py` checks the module docstrings, the trailing comments and the einx rule.
- **Break in one step, and say so.** Consumers (pyrox, vardax, sesmax) pin a
  tag, so a rename or removal breaks nobody until they bump. There are no
  deprecation windows: drop the old spelling, list each old and new path in
  the PR body, and name the consumers that must follow when they bump.

## Python

Python 3.12+, `from __future__ import annotations` in every module,
type hints on every public function, Google-style docstrings, `eqx.Module`
(not dataclasses) for anything that holds arrays, `NamedTuple` for small
static records (`SirenLayerSpec`, `Rank1ProjInit`), pure functions with side
effects isolated and explicit.
