---
paths:
  - "tests/**"
---

# Tests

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
