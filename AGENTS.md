# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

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

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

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

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, What geonnax is built on, Reuse before you write, The contracts, Python |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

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

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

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

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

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

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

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
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues.
