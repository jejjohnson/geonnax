# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the
single source of truth for every coding agent working here (the module map,
the boundaries with pyrox and kernellib, "reuse before you write", the
contracts, the tests that enforce them, commands, the pre-commit checklist,
the docs, git and PR rules).

Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- One package, `src/geonnax/`, which imports its bases, sphere geometry,
  field derivatives and transforms from functax: feature helpers
  (`geonnax.basis`), lon/lat helpers and encoders (`geo`, `encoders`,
  `slepian`), building blocks (`layers/`), neural operators (`fno`, `sfno`,
  `wno`, `mswt`), the U-Net, implicit neural representations (`siren`,
  `multiscale_siren`, `mfn`, `conditioning`) and uncertainty-aware cores
  (`randfeat`, `sngp`, `vssgp`, `spectral_norm`, `ensemble`,
  `heteroscedastic`, `mixture`, `crf`, `ncp`). Search
  [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a
  helper.
- geonnax is deterministic: never import numpyro; priors and sample sites
  live in pyrox, kernels in kernellib. Both pin geonnax by git tag and use
  its public names, constructor arguments and parameter field names, so a
  rename needs a deprecation.
- Keep the contracts in `.claude/rules/code.md`:
  - **modules**: `eqx.Module` with array leaves and
    `eqx.field(static=True)` configuration, built by a classmethod
    `init(..., *, key)`; one example per call (`(D,)` or `(C, *spatial)`),
    batched with `jax.vmap`; state updates return a new module; stochastic
    forward passes take an explicit `key`;
  - **bases**: they live in functax (`functax.basis`); a new one goes
    there, and geonnax imports it;
  - **numerics**: published init scales, dtypes that follow the input,
    no Python control flow on traced values, double-`where` guards at
    singular points; prefer einx for reshapes, transposes and contractions.
- Docstrings: Google style, MathJax math, no Sphinx / RST markup, and a
  plural `Examples:` section with `>>>` doctests (`uv run poe doctest`).
- Before committing, from the repo root: `uv run poe test`,
  `uv run --group lint ruff check .`, `uv run --group lint ruff format --check .`,
  `uv run poe typecheck`; `uv run poe capabilities` after a public API change.
- Behaviour: don't nitpick what ruff or ty catch; propose a test with every
  fix; never suggest a change without the code for it; keep changes
  surgical.
- Step-by-step recipes (add a layer, model, basis, encoder, uncertainty
  core, conditioner, notebook; pre-PR check; review; squash commit; GitHub
  issues) are plain Markdown in `.claude/skills/<name>/SKILL.md`, and the two
  review checklists in `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows
  [`CODE_REVIEW.md`](../CODE_REVIEW.md).
