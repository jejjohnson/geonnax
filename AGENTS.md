# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here.

## What this repo is

geonnax is a zoo of **deterministic** neural-network building blocks for
geoscientific machine learning in JAX: plain `equinox.Module` cores (neural
operators, U-Nets, implicit neural representations, uncertainty-aware heads,
coordinate encoders), with no probabilistic dependency. The basis functions
those networks use come from functax. These libraries build on it:

- **pyrox** (`pyrox-nn`, `pyrox-gp`) wraps geonnax cores and swaps their named
  parameter fields for NumPyro sample / param sites (`eqx.tree_at` on `W`,
  `proj`, `generator`, `Omega`, …), re-exports the deterministic cores from
  `pyrox_nn`;
- **vardax** uses `geonnax.SIREN` and `NeuralFieldMLP` as neural-field controls.

They pin geonnax by git tag
(`geonnax @ git+https://github.com/jejjohnson/geonnax.git@vX.Y.Z`; it is not
on PyPI), so **the public names, constructor arguments and parameter field
names are their API**: a rename or removal is listed in the PR body (see "The
public API"). New code composes what is here, and anything genuinely new
lands where the next person will find and reuse it.

It is one package, `src/geonnax/`, laid out like functax and geophysix: the code lives in the private `geonnax._src`, one folder per family and one file per model or concept, and seven public modules only import and list its names (jejjohnson/geonnax#176).
The public API is `geonnax.__all__` plus those seven modules' `__all__`; a few names are reachable only from their module (the lon/lat and preprocessing helpers in `geonnax.encoders`, `geonnax.layers.dwt` / `idwt` / `Factorization` / `Wavelet`, `geonnax.operators.WaveletDownsample` / `WaveletUpsample` / `DeformationKind` and `geonnax.backbones.BlockType`).

The bases, sphere grids and frames, field derivatives and transforms moved to functax (jejjohnson/geonnax#153), which geonnax depends on, and geonnax keeps no aliases for them (jejjohnson/geonnax#177).
New maths goes to functax, not here.

| Public module | Code in `_src/` | Owns |
|---|---|---|
| `geonnax.fields` | `fields/` (`_siren`, `_multiscale_siren`, `_mfn`, `_neural_field`, `_separable`) | `SIREN`, `SirenDense`, the SIREN init rules, `MultiScaleSIREN`, `FourierNet` / `GaborNet`, `NeuralFieldMLP` (the BayesNF network), `SeparableINR` |
| `geonnax.operators` | `operators/` (`_fno`, `_sfno`, `_wno`, `_cno`, `_lno`, `_manifold_no`, `_mswt`, `_deformation`, `_geofno`) | `FNO`, `SFNO`, `WNO`, `CNO`, `LNO`, `ManifoldNO`, `MSWT` and their blocks; `GeoFNO` and its chart `LearnedDeformation` |
| `geonnax.backbones` | `backbones/` (`_unet`, `_nested_unet`) | `UNet` (alias `XUNet`), `Stage`, `NestedResidualUNet` |
| `geonnax.layers` | `layers/` (one file per family, `_primitives` for the shared building helpers) | `StandardizedConv`, `Downsample` / `Upsample`, `band_limited_resize` / `AntiAliasedActivation`, the blocks, `GlobalResponseNorm`, `SpectralNormalization`, attention (`Attention`, `LinearAttention`, `WindowedAttention`, `WaveletAttention`), `SpectralConv` + factorized weights, the basis, spherical and wavelet convolutions, `dwt` / `idwt` |
| `geonnax.encoders` | `encoders/` (`_coordinates`, `_context`, `_fourier`, `_slepian`, `_preprocessing`) | lon/lat helpers (`lonlat_scale`, `cyclic_encode`, `spherical_harmonic_encode`) and their modules, `GeoContextEncoder`, `GaussianFourierEncoder`, `OrthogonalRandomFeatures`, the Slepian encoders, `interaction_features`, `standardize` / `unstandardize` |
| `geonnax.conditioning` | `conditioning/` (`_inr`) | `ConditionedINR`, `HyperSIREN` and its `GeneratedSiren`, built on the conditioners of `gauss_flows_maps.conditioning` |
| `geonnax.uncertainty` | `uncertainty/` (`_sngp`, `_vssgp`, `_ensemble`, `_heteroscedastic`, `_mixture`, `_crf`, `_ncp`) | the SNGP head and its Laplace covariance, the deep VSSGP core, BatchEnsemble layers, heteroscedastic heads and `GaussianRegressionHead`, the mixture-density head, a linear-chain CRF, NCP — each the deterministic half of a probabilistic layer pyrox builds |

Shared helpers live once, at rank 0: argument checks and dtype coercion in `_src/_checks.py`, initialisers and key splitting in `_src/_init.py`.
Imports inside `_src` point down by rank: `_checks` / `_init` (0), `layers` (1), `fields` and `encoders` (2), `conditioning` (3), `operators` and `backbones` (4), `uncertainty` (5).
A `_src` file never imports a public module.
`tests/test_layout.py` enforces both, and that the package root holds only the seven public modules, each made of imports and `__all__`.

### Boundaries

- **No probabilistic framework.** geonnax never imports `numpyro` (or any
  other PPL); priors, sample sites, guides and KL terms live in pyrox
  (`tests/test_geonnax.py::test_no_numpyro_import_in_package` and the
  per-module `test_*_module_no_numpyro`). Stochastic *forward* passes are
  fine when the randomness comes from an explicit `key` argument
  (`NCPContinuousPerturb`, the heteroscedastic heads, dropout).
- **No kernels.** Kernel objects, spectral densities and kernel-aware feature
  maps live in kernellib (and `pyrox_gp`); geonnax returns kernel-free
  geometry (eigenvalues, centres and widths, frequency matrices).
- **Runtime dependencies** are jax, equinox, jaxtyping, einx, einops,
  functax and gauss-flows-maps (`pyproject.toml`, pinned by git); NumPy (a jax dependency) is used only for eager,
  construction-time tables. No new runtime dependency without discussion.

## What geonnax is built on

| Library | geonnax uses it for | The rule it brings |
|---|---|---|
| **equinox** | Every model, layer and container is an `eqx.Module` pytree; `eqx.nn.Conv` / `Linear` / `GroupNorm` / `Dropout` inside layers; `eqx.tree_at` for functional updates | Modules are immutable: anything that "updates" (power-iteration state, the SNGP precision) returns a new module. Configuration (sizes, flags, activations, init constants) is `eqx.field(static=True)`; arrays are never static. No dataclasses, no mutable containers holding arrays. |
| **jax** | `jax.random`, `jit`, `vmap`, `grad`, FFTs | Explicit keys, split before reuse; pure forward passes; no Python control flow on traced values; one example per call, batch with `jax.vmap`. |
| **einx** | Named-axis contractions, transposes, broadcasts and reductions (`einx.dot`, `einx.id`, `einx.sum`, `einx.subtract`, …) | The house style for every reduction, transpose, broadcast and reshape of a dense array: no `axis=`, `.T`, `.reshape` or `None` index in `_src` (`tests/test_code_style.py`). A line that cannot use einx (a reshape into a grid of varying rank, a concatenation of a Python list) carries a `# not einx: <reason>` comment above its statement. |
| **jaxtyping** | Shape annotations (`Float[Array, "C *spatial"]`) | Annotate every public array argument and return; ruff ignores `F722` / `F821` / `UP037` in `src/` and `tests/` for them. |

From the stack, geonnax builds only on two Core packages: **functax**, which holds the bases, sphere grids and frames, field derivatives and transforms (import them from their functax family module), and **gauss-flows-maps**, whose `gauss_flows_maps.conditioning` holds the conditioners (`AbstractConditioner`, `ConcatConditioner`, `AffineModulation`, `HyperLinear`) that `ConditionedINR` and `HyperSIREN` are built from (jejjohnson/geonnax#205).

## Reuse before you write

Before writing a helper, a layer, a basis or an init rule, find out whether it
exists:

1. **Search the capability index.**
   [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public
   name in geonnax once, at its public home, grouped by the module that
   defines it, with a one-line summary; then the shared private helpers. It
   is generated (`uv run poe capabilities`) and checked by
   `tests/test_capabilities.py`, so it is current.
2. **Search the shared private helpers** (the end of the index): einx
   shuffle patterns, the GroupNorm group count, the dropout and key-splitting
   helpers, the rank resolver, the Fourier corner slices, wavelet filter
   banks, Glorot inits, lon/lat validators.
3. **If it is missing, add it to the module that owns the concept** — a
   building block to `layers/`, a basis, grid or transform to functax, a
   helper two modules need to the owner's `_utils` or the
   lowest module both already import — not inline in the one caller you have
   today. Copies already exist (`_glorot_uniform` in `ensemble` /
   `heteroscedastic`, `_require_positive` in `siren` / `mfn`); don't add
   more.
4. **One object, one name.** A name means one thing across `geonnax` and its
   submodules (`tests/test_capabilities.py`); the deliberate exceptions are
   listed with a reason in `ALLOWED_SHARED_NAMES` in
   `scripts/capabilities.py`. Short aliases of a model (`FNO` /
   `FourierNeuralOperator`) bind the same object.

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
  tables, the spectral-norm iterates), not static fields.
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
now; see `functax.basis` and the last section of [`docs/api/encoders.md`](docs/api/encoders.md).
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

## What enforces them

| Test | Enforces |
|---|---|
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name bound to two objects; every listed private helper exists |
| `tests/test_plugin_skill.py` | The downstream plugin's `geonnax.*` names exist; its worked example runs and its claims hold (slow) |
| `tests/test_geonnax.py::test_no_numpyro_import_in_package`, `test_*_module_no_numpyro` | No numpyro anywhere in geonnax |
| `tests/test_docstrings.py`, `tests/test_docstrings_render.py` | No Sphinx / RST markup in source; `Examples:` (plural) with a `>>>` or fenced body |
| `uv run poe doctest` (`--doctest-modules src/geonnax`; not run in CI) | Every docstring example runs |
| `tests/test_code_style.py` | Every `_src` file has a module docstring; no trailing comments (tool pragmas aside); no `axis=`, `.T`, `.reshape` or `None` index without a `# not einx:` reason above the statement |
| `tests/test_layout.py` | The package root holds only the seven public modules, each made of imports and `__all__`; `_src` imports point down by rank and never at a public module; each top-level name has one public home |
| `tests/<module>/test_<file>.py` | One folder per `_src` folder, one test file per private file: a change to `_src/operators/_cno.py` runs `tests/operators/test_cno.py` |
| `tests/layers/test_spectral.py` | Factorized tensors, `SpectralConv` (shapes, 1–3-D, resolution invariance), `FNO`, the SHT round trip, `SFNO` |
| `tests/layers/test_wavelet.py`, `test_wavelet_attention.py`, `test_spherical_wavelet.py`, `tests/operators/test_mswt.py` | `dwt` / `idwt` exact reconstruction, `WaveletConv`, `WNO`, wavelet attention, `MSWT`, the spherical wavelet conv |
| `tests/backbones/test_unet.py`, `test_unet_dropout.py` | U-Net shapes, batching, gradients; dropout key threading and `inference_mode` |
| `tests/layers/test_spectral_norm.py` | Power-iteration state, the realised Lipschitz constant, the all-zero weight |
| `tests/uncertainty/test_heads.py` | Mixture-density head; CRF forward / Viterbi against brute-force enumeration |
| `tests/fields/test_multiscale_siren.py`, `tests/encoders/test_context.py`, `tests/test_geonnax.py` | `MultiScaleSIREN`; `GeoContextEncoder`; smoke and forward checks for the rest of the public surface |
| ruff (`RUF022`, …), ty | Sorted `__all__`, lint, types (`src/geonnax`) |

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in
`.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any
agent can read and follow them):

| Job | Recipe |
|---|---|
| Add a building block to `geonnax.layers` (conv, block, norm, attention, spectral / spherical / wavelet transform) | `add-layer` |
| Add a model (neural operator, U-Net variant, implicit neural representation) | `add-model` |
| Add a basis or feature transform (it goes to functax; the recipe routes it there) | `add-basis` |
| Add a coordinate encoder or lon/lat helper (`encoders`) | `add-encoder` |
| Add the deterministic core of an uncertainty-aware layer (random features, GP heads, spectral norm, ensembles, output heads) | `add-uncertainty-core` |
| Add a conditioned INR (`conditioning`); a new conditioner goes to `gauss_flows_maps.conditioning` | `add-conditioned-inr` |
| Add or update an example notebook | `add-notebook` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `geonnax-review` (+ the read-only `.claude/agents/reuse-reviewer.md` and `numerics-reviewer.md`) |
| Write a squash commit message | `squash-commit` |
| Link GitHub issues | `link-gh-issues` (templates in `.github/ISSUE_TEMPLATE/`; `uv run poe gh-labels`, `gh-sub`, `gh-block`, `gh-show`) |

Downstream users get geonnax's guidance through the Claude Code plugin in
`plugins/geonnax/` (published by `.claude-plugin/marketplace.json`) and
`docs/llms.txt` (served at the site root); see `docs/agents.md`. When the
public API or the headline usage changes, update
`plugins/geonnax/skills/build-models-with-geonnax/` too:
`tests/test_plugin_skill.py` checks that every `geonnax.X` it and the plugin
reviewer name still exists, and runs its worked example (slow tier).

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-groups + pre-commit hooks
uv run poe test                 # the unit tier: unmarked tests, no coverage (what every PR runs)
uv run poe test-docs            # the docs tier: tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tiers (CI runs them after the merge)
uv run poe test-all             # every tier
uv run poe doctest              # every docstring example (pytest --doctest-modules src/geonnax)
uv run poe lint                 # ruff check .   (entire repo, notebooks included)
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check src/geonnax (what CI runs)
uv run poe capabilities         # regenerate docs/api/capabilities.md
uv run poe docs                 # build the docs site into public/ and check its links
uv run poe docs-serve           # build, then serve it at http://127.0.0.1:8000
uv run poe precommit            # pre-commit run --all-files
```

Run one test with `uv run pytest tests/layers/test_spectral.py::test_spectral_conv_shapes -v`; a plain `pytest` selects every tier and measures no coverage.

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (heavyweight model compilation or broad parametrised sweeps). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(3, marks=pytest.mark.slow)` for the 3-D variant).
- **`@pytest.mark.integration`:** end-to-end model build → `jit` / `vmap` / `grad` smoke checks.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is reported but not gated (`fail_under = 0`). A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. No workflow runs the doctests, so run `uv run poe doctest` for what you touched.

### Tests that assert on random draws

- **Incidental randomness** (any initialisation would do): a fixed key,
  `jr.PRNGKey(0)` or a module-level `KEY`, as the suite does.
- **Sampling behaviour under test** (random features approximating a kernel,
  Monte-Carlo heads, dropout ensembles, power iteration from a random start):
  bound the estimator by its own sampling distribution, not a tolerance tuned
  on one draw, and say in a comment where the bound came from.
- Float32 tolerances: `atol=1e-5`–`1e-6` for exact identities (orthonormality,
  perfect reconstruction); state the source of anything looser.

### Before every commit

All of these must pass, from the repo root:

1. `uv run poe test` (what every PR runs), plus `uv run poe test-extended` for what you
   touched and `uv run poe doctest` if you changed a docstring.
2. `uv run --group lint ruff check .` — the **entire** repo, which includes
   `tests/`, `scripts/` and the notebook cells. Never lint a subdirectory:
   CI runs `ruff check .`.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`uv run --group typecheck ty check src/geonnax`).
5. After changing a public API: `uv run poe capabilities` (and the `docs/api` entry).
6. After changing docs, docstrings, `docs/myst.yml` or `mkdocs.yml`:
   `uv run poe docs` (it must build and be link-clean; `docs.yml` checks it on the
   pull request and `pages.yml` deploys from `main`).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

## Coding principles

1. **Think before coding.** State assumptions; if a request has several
   readings, name them instead of picking one silently; ask when unsure;
   push back when a simpler approach exists.
2. **Simplicity first.** The minimum code that solves the problem: no
   speculative features, no single-use abstractions, no configurability
   nobody asked for, no error handling for impossible cases.
3. **Surgical changes.** Touch only what the task needs; match the existing
   style; don't refactor adjacent code or add docstrings to code you didn't
   change; remove only what your change made unused, and mention unrelated
   dead code instead of deleting it.
4. **Goal-driven.** Turn the task into a check (a failing test, a reproduced
   bug, a closed form or a reference implementation to match) and loop until
   it passes.

Also: Python 3.12+, `from __future__ import annotations` in every module,
type hints on every public function, Google-style docstrings, `eqx.Module`
(not dataclasses) for anything that holds arrays, `NamedTuple` for small
static records (`SirenLayerSpec`, `Rank1ProjInit`), pure functions with side
effects isolated and explicit. When you suggest a change, propose the code;
when you fix a bug, add the test that reproduces it.

## Git, commits and pull requests

- Never push to or merge into `main` unless explicitly told to ("push to
  main", "merge to main"). Work on a feature branch, commit locally, and push
  only when asked; "merge the branch" means push the feature branch, not
  merge into `main`. Confirm before anything that affects a shared branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(layers): add …`); CI validates PR titles. Types:
  `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`,
  `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please (`release-please-config.json`): it
  bumps `pyproject.toml` and `src/geonnax/__init__.py` and writes
  `CHANGELOG.md` from `feat`, `fix`, `perf` and `revert` commits; don't bump
  versions by hand.
- **Never replace or remove an existing PR title or description.** Read it
  first; only append checklist items or update their status, and change the
  title only to fix a Conventional Commits violation. An agent called for a
  small follow-up must not supply a fresh description scoped to its own work.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the
  label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).

### Pull Request Review Comments

After fixing a review comment, resolve its thread. Don't resolve threads you
didn't address.

```bash
# 1. List the review threads and their IDs
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes { id isResolved comments(first: 1) { nodes { body path line } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve an addressed thread
gh api graphql -f query='mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' \
  -f threadId=THREAD_ID
```

When the `gh` CLI is unavailable, use the GitHub MCP tools for the same
operations.

## Documentation

Two tools, one site (`docs/README.md` explains the split): mystmd builds the home page, guides, design records and the executed notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API reference from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, assembles them into `public/` and fails on any broken link, including links between the halves; `docs.yml` runs it on every pull request and `pages.yml` deploys `public/` on every push to `main`. mystmd is a Node CLI (`npm install -g mystmd`).

- **The table of contents** is the `toc` in `docs/myst.yml`; a page missing from it is not built, and each entry's `title` is its nav label. Page URLs are flat (from the file name), so keep file names unique.
- **Prose is MyST Markdown**: `:::{note}` directives rather than `!!! note`, `(label)=` before a heading to link to it, and API links as ``[`FNO`](xref:api#geonnax.operators.FNO)`` (checked by `myst build --strict`) or by the deployed `/reference/` URL. Never link to a file under `docs/api/`: mystmd would publish it as a raw download, and `build_docs.py` fails on it.

- **API pages** (`docs/api/*.md`) are organised by theme (operators, U-Net,
  building blocks, representation networks, encoders, uncertainty, bases),
  with hand-written prose and `:::` entries; the capability index is
  `docs/api/capabilities.md` (generated).
- **Math**: `$…$` and `$$…$$` in docstrings and pages. The API half renders
  it with MathJax (`docs/api/javascripts/mathjax.js`) and the prose half with
  KaTeX, which is stricter: escape `_` inside `\text{…}` and `\texttt{…}`.
- **Notebooks** live in `docs/notebooks/` as executed `.ipynb` files
  (rendered as committed, without running them, so the committed outputs are
  what readers see) and are listed in the `toc` of `docs/myst.yml`. Author in jupytext
  percent format, convert, execute, delete the `.py`; figures inline with
  `plt.show()`, never `savefig` or committed PNGs. Full standards:
  `.github/instructions/docs-examples.instructions.md`.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues.
