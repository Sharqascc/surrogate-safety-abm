"""Tests for surrogate_safety_abm.status — repo state scanner."""
from __future__ import annotations

import ast as _ast
import json
import re
from pathlib import Path

import pytest

from surrogate_safety_abm import status as status_mod


# ── _find_repo_root ─────────────────────────────────────────────────────

def test_find_repo_root_from_git_dir(tmp_path):
    (tmp_path / ".git").mkdir()
    assert status_mod._find_repo_root(tmp_path) == tmp_path


def test_find_repo_root_from_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    assert status_mod._find_repo_root(tmp_path) == tmp_path


def test_find_repo_root_searches_parents(tmp_path):
    (tmp_path / ".git").mkdir()
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    assert status_mod._find_repo_root(deep) == tmp_path


def test_find_repo_root_falls_back(tmp_path):
    assert status_mod._find_repo_root(tmp_path) == tmp_path


# ── _derive_command_targets ─────────────────────────────────────────────

def test_derive_command_targets_attr_and_name():
    src = (
        "def _cmd_a(rest, no_install):\n"
        "    return mod_a.main(rest)\n"
        "\n"
        "def _cmd_b(rest, no_install):\n"
        "    return simple_fn(rest)\n"
        "\n"
        "def helper():\n"
        "    pass\n"
    )
    targets = status_mod._derive_command_targets(src)
    assert targets == {"a": "mod_a.main", "b": "simple_fn"}


def test_derive_command_targets_empty():
    assert status_mod._derive_command_targets("") == {}


# ── _scan_manifest ──────────────────────────────────────────────────────

def test_scan_manifest(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text(
        '[[functions]]\npath = "src/x.py"\nname = "f1"\nanswer_key = "scipy"\n'
        '\n'
        '[[functions]]\npath = "src/y.py"\nname = "f2"\nanswer_key = "numpy"\n'
    )
    out = status_mod._scan_manifest(p)
    assert len(out) == 2
    assert out[0]["name"] == "f1" and out[0]["answer_key"] == "scipy"
    assert out[1]["path"] == "src/y.py"


def test_scan_manifest_missing(tmp_path):
    assert status_mod._scan_manifest(tmp_path / "no.toml") == []


# ── _scan_baseline ──────────────────────────────────────────────────────

def test_scan_baseline(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text(
        "# comment line\n"
        "src/x.py::f1    # reason one\n"
        "src/y.py::f2\n"
    )
    out = status_mod._scan_baseline(p)
    assert len(out) == 2
    assert out[0]["name"] == "f1" and out[0]["reason"] == "reason one"
    assert out[1]["name"] == "f2" and out[1]["reason"] == ""


def test_scan_baseline_missing(tmp_path):
    assert status_mod._scan_baseline(tmp_path / "no.txt") == []


# ── _pipeline_unused ────────────────────────────────────────────────────

def test_pipeline_unused_basic(tmp_path):
    src = tmp_path / "src" / "pkg"
    src.mkdir(parents=True)
    (src / "__init__.py").write_text("")
    (src / "mod.py").write_text(
        "def used(x):\n    return x + 1\n"
        "def unused_fn(x):\n    return x * 2\n"
        "def _private(x):\n    return x\n"
    )
    (src / "caller.py").write_text(
        "from .mod import used\n"
        "def go():\n    return used(5)\n"
    )
    out = status_mod._pipeline_unused(src)
    names = {f["name"] for f in out}
    assert "unused_fn" in names
    assert "used" not in names
    assert "_private" not in names


# ── _dead_config_fields — 3-way (protocol rule 1) ──────────────────────

def _mk_repo(tmp_path, config_content, other_files=None):
    root = tmp_path / "src" / "pkg"
    (root / "config").mkdir(parents=True)
    (root / "config" / "profiles.py").write_text(config_content)
    if other_files:
        for name, content in other_files.items():
            (root / name).write_text(content)
    return root


def _field_names(root):
    names = set()
    for py in root.rglob("*.py"):
        if "config" not in py.name and "profile" not in py.name:
            continue
        try:
            tree = _ast.parse(py.read_text())
        except SyntaxError:
            continue
        for n in _ast.walk(tree):
            if isinstance(n, _ast.ClassDef):
                for s in n.body:
                    if (isinstance(s, _ast.AnnAssign)
                            and isinstance(s.target, _ast.Name)
                            and isinstance(s.value, _ast.Call)
                            and isinstance(s.value.func, _ast.Name)
                            and s.value.func.id == "Field"):
                        names.add(s.target.id)
    return names


def _leg2_regex(root):
    field_names = _field_names(root)
    lines = []
    for py in root.rglob("*.py"):
        try:
            lines.extend(py.read_text().splitlines())
        except Exception:
            continue
    dead = set()
    for n in field_names:
        attr = re.compile(r"\." + re.escape(n) + r"\b")
        kw = re.compile(r"\b" + re.escape(n) + r"\s*=")
        dfln = re.compile(r"^\s*" + re.escape(n) + r"\s*:")
        hits = sum(
            1 for line in lines
            if not line.strip().startswith("#")
            and not dfln.match(line)
            and (attr.search(line) or kw.search(line))
        )
        if hits == 0:
            dead.add(n)
    return dead


def _leg3_visitor(root):
    class _V(_ast.NodeVisitor):
        def __init__(self):
            self.used = set()
        def visit_Attribute(self, node):
            self.used.add(node.attr); self.generic_visit(node)
        def visit_Call(self, node):
            for kw in node.keywords:
                if kw.arg:
                    self.used.add(kw.arg)
            self.generic_visit(node)
    v = _V()
    for py in root.rglob("*.py"):
        try:
            v.visit(_ast.parse(py.read_text()))
        except SyntaxError:
            continue
    return {n for n in _field_names(root) if n not in v.used}


@pytest.mark.parametrize("name,config,other,expected", [
    ("empty", "from pydantic import Field\nclass P: pass\n", None, set()),
    ("dead", "from pydantic import Field\nclass P:\n    x: float = Field(default=1.0, gt=0.0)\n", None, {"x"}),
    ("attr_used",
     "from pydantic import Field\nclass P:\n    x: float = Field(default=1.0, gt=0.0)\n",
     {"user.py": "def u(p):\n    return p.x\n"}, set()),
    ("kwarg_used",
     "from pydantic import Field\nclass P:\n    x: float = Field(default=1.0, gt=0.0)\n",
     {"user.py": "def b():\n    return P(x=2.0)\n"}, set()),
    ("substring",
     "from pydantic import Field\nclass P:\n    x: float = Field(default=1.0, gt=0.0)\n    xx: float = Field(default=2.0, gt=0.0)\n",
     {"user.py": "def u(p):\n    return p.xx\n"}, {"x"}),
    ("comment_only",
     "from pydantic import Field\nclass P:\n    x: float = Field(default=1.0, gt=0.0)  # x mentioned\n",
     None, {"x"}),
])
def test_dead_config_fields_three_ways(tmp_path, name, config, other, expected):
    """3 independent legs must all agree — protocol rule 1."""
    root = _mk_repo(tmp_path, config, other)
    leg1 = {f["name"] for f in status_mod._dead_config_fields(root)}
    leg2 = _leg2_regex(root)
    leg3 = _leg3_visitor(root)
    assert leg1 == leg2, f"[{name}] leg1 vs leg2: {leg1} vs {leg2}"
    assert leg2 == leg3, f"[{name}] leg2 vs leg3: {leg2} vs {leg3}"
    assert leg1 == expected, f"[{name}] expected {expected}, got {leg1}"


# ── _gather shape ───────────────────────────────────────────────────────

def test_gather_shape(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "three_way_manifest.toml").write_text(
        '[[functions]]\npath="a"\nname="f"\n')
    (tmp_path / "tools" / "three_way_baseline.txt").write_text("a::f  # reason\n")
    src = tmp_path / "src" / "pkg"
    src.mkdir(parents=True)
    (src / "main.py").write_text("def _cmd_foo(r, n):\n    return mod.main(r)\n")
    (src / "mod.py").write_text("def some_fn(): pass\n")

    data = status_mod._gather(tmp_path, src)
    assert "foo" in data["commands"]
    assert data["manifest_count"] == 1
    assert data["baseline_count"] == 1
    assert isinstance(data["pipeline_unused_functions"], list)
    assert isinstance(data["dead_config_fields"], list)


# ── main() CLI ──────────────────────────────────────────────────────────

def _minimal_repo(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "three_way_manifest.toml").write_text("")
    (tmp_path / "tools" / "three_way_baseline.txt").write_text("")
    src = tmp_path / "src" / "pkg"
    src.mkdir(parents=True)
    (src / "main.py").write_text("")
    return src


def test_main_strict_fails_on_unused(tmp_path, capsys):
    src = _minimal_repo(tmp_path)
    (src / "mod.py").write_text("def orphan_fn(): pass\n")
    rc = status_mod.main(["--repo-root", str(tmp_path), "--src-root", str(src), "--strict"])
    assert rc == 1


def test_main_strict_passes_on_empty(tmp_path):
    src = _minimal_repo(tmp_path)
    rc = status_mod.main(["--repo-root", str(tmp_path), "--src-root", str(src), "--strict"])
    assert rc == 0


def test_main_json_output(tmp_path, capsys):
    src = _minimal_repo(tmp_path)
    rc = status_mod.main(["--repo-root", str(tmp_path), "--src-root", str(src), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["manifest_count"] == 0
