# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Downstream first.** pyrox and vardax import these names and swap
  these parameter fields; before renaming anything, check how they use it
  (search jejjohnson/pyrox and jejjohnson/vardax for the name) and follow
  "Break in one step, and say so" in `AGENTS.md`.
- **Subagents** (`.claude/agents/`), both read-only, both used by
  `geonnax-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/api/capabilities.md` (or something that belongs in pyrox or
    kernellib)?
  - `numerics-reviewer`: static arrays, keys, shape conventions, dtypes,
    traced control flow, NaN gradients at singular points, init scales,
    power iteration and Cholesky stability, under-resolved grids.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
