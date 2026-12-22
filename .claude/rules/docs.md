---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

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
