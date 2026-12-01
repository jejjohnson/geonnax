"""The code style of ``geonnax._src``, kept by a test (jejjohnson/geonnax#188).

The GeoStack house style (``style-python``) asks for three things that a
reader of a diff can miss and that ruff does not check:

* every module opens with a docstring;
* comments sit above the line they explain, never beside it (tool pragmas
  such as ``# ty: ignore[...]`` and ``# pragma: no cover`` must stay on their
  line, so they are allowed);
* dense array code uses einx: no ``axis=`` keyword, no ``.T``, no
  ``.reshape(...)`` and no ``None`` in a subscript (``x[:, None]``).

A line that cannot use einx (a reshape into a grid of varying rank, a
concatenation of a Python list of arrays) says so in the comment block directly
above its statement, starting with ``# not einx:`` and the reason.
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

import pytest

import geonnax


SRC = Path(geonnax.__file__).resolve().parent / "_src"
SRC_FILES = sorted(SRC.rglob("*.py"))
PRAGMAS = ("# ty: ignore", "# type: ignore", "# noqa", "# pragma:")
EXEMPT = "# not einx:"


def _trailing_comments(source: str) -> list[int]:
    """Lines whose comment follows code on the same line, pragmas aside."""
    lines = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue
        before = token.line[: token.start[1]]
        if before.strip() and not token.string.startswith(PRAGMAS):
            lines.append(token.start[0])
    return lines


def _comment_block_above(lines: list[str], lineno: int) -> list[str]:
    """The run of comment lines directly above 1-based line ``lineno``."""
    block = []
    index = lineno - 2
    while index >= 0 and lines[index].strip().startswith("#"):
        block.append(lines[index].strip())
        index -= 1
    return block


def _array_violations(source: str) -> list[tuple[int, str]]:
    """(line, what) for each ``axis=``, ``.T``, ``.reshape`` or ``None`` index."""
    tree = ast.parse(source)
    annotations = {
        id(inner)
        for node in ast.walk(tree)
        for ann in (
            [node.annotation]
            if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation
            else [node.returns]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.returns
            else []
        )
        for inner in ast.walk(ann)
    }
    found = []
    for node in ast.walk(tree):
        if id(node) in annotations:
            continue
        if isinstance(node, ast.Call):
            if any(kw.arg == "axis" for kw in node.keywords):
                found.append((node, "axis="))
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "reshape":
                found.append((node, ".reshape("))
        elif isinstance(node, ast.Attribute) and node.attr == "T":
            found.append((node, ".T"))
        elif isinstance(node, ast.Subscript):
            parts = (
                node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            )
            if any(isinstance(p, ast.Constant) and p.value is None for p in parts):
                found.append((node, "None index"))
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    lines = source.splitlines()
    out = []
    for node, what in found:
        statement = node
        while not isinstance(statement, ast.stmt):
            statement = parents[statement]
        above = _comment_block_above(lines, statement.lineno)
        if not any(line.startswith(EXEMPT) for line in above):
            out.append((node.lineno, what))
    return out


def _ids(path: Path) -> str:
    return str(path.relative_to(SRC.parent))


@pytest.mark.parametrize("path", SRC_FILES, ids=_ids)
def test_module_has_a_docstring(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree), f"{_ids(path)} has no module docstring"


@pytest.mark.parametrize("path", SRC_FILES, ids=_ids)
def test_no_trailing_comments(path: Path) -> None:
    lines = _trailing_comments(path.read_text(encoding="utf-8"))
    assert not lines, f"{_ids(path)}: move the comments on lines {lines} above"


@pytest.mark.parametrize("path", SRC_FILES, ids=_ids)
def test_array_code_uses_einx(path: Path) -> None:
    found = _array_violations(path.read_text(encoding="utf-8"))
    assert not found, (
        f"{_ids(path)}: use einx, or say why not in a '{EXEMPT}' comment "
        f"above the statement: {found}"
    )


def test_the_rules_catch_each_pattern() -> None:
    """Each banned form is reported, and an exemption comment clears it."""
    source = (
        "s = jnp.sum(x, axis=0)\n"
        "t = x.T\n"
        "r = x.reshape(2, 3)\n"
        "u = x[:, None]\n"
        "# not einx: a Python list of arrays\n"
        "c = jnp.concatenate(parts, axis=0)\n"
        "n = [None] * 3\n"
        "def f(a: tuple[int, None]) -> tuple[None]: ...\n"
    )
    found = sorted(_array_violations(source))
    assert found == [(1, "axis="), (2, ".T"), (3, ".reshape("), (4, "None index")]
    assert _trailing_comments("y = 1  # one\nz = 2  # ty: ignore[x]\n") == [1]
