"""The package layout: thin public modules over ``geonnax._src``, imports pointing down.

geonnax's code lives in ``geonnax._src``, one private folder per public module,
and the public modules only import and list names (jejjohnson/geonnax#176).
Inside ``_src`` imports go one way, by rank:

* 0: ``_checks``, ``_init`` (argument checks, initialisers)
* 1: ``layers``
* 2: ``fields``, ``encoders``
* 3: ``conditioning``
* 4: ``operators``, ``backbones``
* 5: ``uncertainty``

A file may import from its own rank or below, never above, and never from a
public module (that would make the public surface a dependency of the code it
lists).
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import geonnax


PKG = Path(geonnax.__file__).resolve().parent
SRC = PKG / "_src"

RANK: dict[str, int] = {
    "_checks": 0,
    "_init": 0,
    "layers": 1,
    "fields": 2,
    "encoders": 2,
    "conditioning": 3,
    "operators": 4,
    "backbones": 4,
    "uncertainty": 5,
}
PUBLIC: tuple[str, ...] = (
    "backbones",
    "conditioning",
    "encoders",
    "fields",
    "layers",
    "operators",
    "uncertainty",
)


def _group(path: Path) -> str:
    """The ``_src`` group a file belongs to: its folder, or its module name."""
    rel = path.relative_to(SRC)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def _geonnax_imports(source: str) -> list[tuple[str, int]]:
    """(imported geonnax module, line) for each absolute geonnax import in a source."""
    tree = ast.parse(source)
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if node.module == "geonnax":
                out += [(f"geonnax.{a.name}", node.lineno) for a in node.names]
            elif node.module.startswith("geonnax."):
                out.append((node.module, node.lineno))
        elif isinstance(node, ast.Import):
            out += [
                (a.name, node.lineno)
                for a in node.names
                if a.name.startswith("geonnax")
            ]
    return out


def _violations(f: Path, source: str) -> list[str]:
    """The imports of one ``_src`` file that break the rule."""
    found = []
    here = RANK[_group(f)]
    for module, line in _geonnax_imports(source):
        parts = module.split(".")
        where = f"{f.relative_to(PKG)}:{line} imports {module}"
        if len(parts) < 3 or parts[1] != "_src":
            found.append(f"{where}: a _src file imports a public module")
        elif RANK[parts[2]] > here:
            found.append(f"{where}: rank {RANK[parts[2]]} above rank {here}")
    return found


SRC_FILES = sorted(p for p in SRC.rglob("*.py") if p.name != "__init__.py")


def test_every_src_file_has_a_rank():
    assert SRC_FILES
    unknown = sorted({_group(f) for f in SRC_FILES} - set(RANK))
    assert not unknown, f"add these _src groups to RANK: {unknown}"


def test_src_imports_point_down():
    found = [
        v for f in SRC_FILES for v in _violations(f, f.read_text(encoding="utf-8"))
    ]
    assert not found, "\n".join(found)


def test_the_rule_catches_an_upward_import():
    """A layers file that imports an operator is reported."""
    probe = SRC / "layers" / "_upward_probe.py"
    source = "from geonnax._src.operators._fno import FNO\n"
    assert _violations(probe, source) == [
        "_src/layers/_upward_probe.py:1 imports geonnax._src.operators._fno: "
        "rank 4 above rank 1"
    ]


def test_the_rule_catches_a_public_import():
    """A fields file that imports a public module is reported."""
    probe = SRC / "fields" / "_public_probe.py"
    source = "from geonnax.layers import Attention\n"
    assert _violations(probe, source) == [
        "_src/fields/_public_probe.py:1 imports geonnax.layers: "
        "a _src file imports a public module"
    ]


def test_package_root_holds_only_the_public_modules():
    files = {p.name for p in PKG.iterdir() if p.suffix == ".py"}
    assert files == {"__init__.py"} | {f"{m}.py" for m in PUBLIC}


@pytest.mark.parametrize("name", PUBLIC)
def test_public_module_only_imports_and_lists(name):
    tree = ast.parse((PKG / f"{name}.py").read_text(encoding="utf-8"))
    body = tree.body[1:] if isinstance(tree.body[0], ast.Expr) else tree.body
    for node in body:
        is_all = isinstance(node, ast.Assign) and [
            getattr(t, "id", None) for t in node.targets
        ] == ["__all__"]
        assert isinstance(node, ast.ImportFrom) or is_all, ast.dump(node)[:80]
        if isinstance(node, ast.ImportFrom):
            assert node.module.startswith(f"geonnax._src.{name}."), node.module


@pytest.mark.parametrize("name", PUBLIC)
def test_public_module_names_resolve(name):
    module = importlib.import_module(f"geonnax.{name}")
    for attr in module.__all__:
        assert getattr(module, attr) is not None, f"geonnax.{name}.{attr}"


def test_top_level_names_each_have_one_public_home():
    homes: dict[str, list[str]] = {}
    for name in PUBLIC:
        for attr in importlib.import_module(f"geonnax.{name}").__all__:
            homes.setdefault(attr, []).append(name)
    for attr in geonnax.__all__:
        if attr in PUBLIC or attr == "__version__":
            continue
        assert len(homes.get(attr, [])) == 1, (attr, homes.get(attr))
        home = importlib.import_module(f"geonnax.{homes[attr][0]}")
        assert getattr(geonnax, attr) is getattr(home, attr), attr
