#!/usr/bin/env python3
"""Enforce the three-way validation protocol (module-level functions only)."""
from __future__ import annotations
import ast
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "three_way_manifest.toml"
BASELINE = ROOT / "tools" / "three_way_baseline.txt"
PROTECTED = (
    "src/surrogate_safety_abm/analysis",
    "src/surrogate_safety_abm/ssm",
    "src/surrogate_safety_abm/data/homography.py",
)


def public_functions(path: Path):
    tree = ast.parse(path.read_text())
    for node in tree.body:  # top-level only — methods are class internals
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            yield node


def load_manifest():
    return {f"{f['path']}::{f['name']}": f
            for f in tomllib.loads(MANIFEST.read_text()).get("functions", [])}


def load_baseline():
    if not BASELINE.exists():
        return set()
    return {line.split("#")[0].strip()
            for line in BASELINE.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def check_entry(key, entry):
    errs = []
    src = ROOT / entry["path"]
    if not src.exists():
        return [f"{key}: source file missing"]
    fns = [n for n in ast.walk(ast.parse(src.read_text()))
           if isinstance(n, ast.FunctionDef) and n.name == entry["name"]]
    if not fns:
        return [f"{key}: function not found"]
    node = fns[0]
    body = "\n".join(src.read_text().splitlines()[node.lineno - 1: node.end_lineno])
    if "three-way: noqa" in body:
        return [f"{key}: '# three-way: noqa' not permitted"]

    test_path_str, _, test_name = entry["test"].partition("::")
    test_path = ROOT / test_path_str
    if not test_path.exists():
        return errs + [f"{key}: test file missing: {test_path_str}"]
    test_src = test_path.read_text()
    tests = [n for n in ast.walk(ast.parse(test_src))
             if isinstance(n, ast.FunctionDef) and n.name == test_name]
    if not tests:
        return errs + [f"{key}: test function '{test_name}' missing"]
    tbody = "\n".join(test_src.splitlines()[tests[0].lineno - 1: tests[0].end_lineno])

    if entry["name"] not in tbody:
        errs.append(f"{key}: test does not call '{entry['name']}'")
    if "assert_three_way_agree" not in tbody:
        errs.append(f"{key}: test does not call assert_three_way_agree")
    if entry.get("answer_key") and entry["answer_key"] not in test_src:
        errs.append(f"{key}: answer_key '{entry['answer_key']}' not referenced")
    return errs


def main():
    manifest, baseline = load_manifest(), load_baseline()
    errors = []
    for key, entry in manifest.items():
        errors.extend(check_entry(key, entry))

    registered = set(manifest)
    for pkg in PROTECTED:
        p = ROOT / pkg
        paths = [p] if p.is_file() else list(p.rglob("*.py"))
        for path in paths:
            if path.name == "__init__.py":
                continue
            for node in public_functions(path):
                key = f"{path.relative_to(ROOT).as_posix()}::{node.name}"
                if key not in registered and key not in baseline:
                    errors.append(f"{key}: not in manifest and not in baseline")

    if errors:
        print("three-way validation protocol FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        print(f"\n{len(errors)} error(s). Commit blocked.", file=sys.stderr)
        return 1
    print(f"three-way protocol OK: {len(manifest)} validated, "
          f"{len(baseline)} on baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
