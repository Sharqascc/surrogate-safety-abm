"""Status subcommand: single-command repo state report.

Makes main.py the source of truth. Scans:
  * main.py — commands and their target modules (via AST)
  * tools/three_way_manifest.toml — validated functions
  * tools/three_way_baseline.txt — documented-but-unvalidated functions
  * src/ — public functions defined but never called
  * src/ config — config fields defined but never read
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists() or (p / ".git").exists():
            return p
    return start


def _version() -> str:
    try:
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version("surrogate-safety-abm")
        except PackageNotFoundError:
            return "unknown"
    except Exception:
        return "unknown"


def _derive_command_targets(main_src: str) -> dict[str, str]:
    tree = ast.parse(main_src)
    targets: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_cmd_"):
            cmd = node.name[len("_cmd_"):]
            t = _last_call_target(node)
            if t:
                targets[cmd] = t
    return targets


def _last_call_target(fn_node: ast.FunctionDef) -> str | None:
    last = None
    for stmt in ast.walk(fn_node):
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call):
            last = stmt.value
    if last is None:
        return None
    f = last.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return f"{f.value.id}.{f.attr}"
    if isinstance(f, ast.Name):
        return f.id
    return None


def _scan_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = tomllib.loads(path.read_text())
    except Exception:
        return []
    return [
        {"path": f.get("path", ""), "name": f.get("name", ""),
         "answer_key": f.get("answer_key", "")}
        for f in data.get("functions", [])
    ]


def _scan_baseline(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "::" not in s:
            continue
        body, _, reason = s.partition("#")
        path_str, _, name = body.strip().partition("::")
        out.append({"path": path_str.strip(), "name": name.strip(),
                    "reason": reason.strip()})
    return out


def _collect_defs_and_calls(src_root: Path):
    defs = defaultdict(list)
    calls: Counter = Counter()
    for py in src_root.rglob("*.py"):
        if "__pycache__" in str(py):
            continue
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        rel = py.relative_to(src_root.parent)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                defs[node.name].append({"file": str(rel), "lineno": node.lineno})
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name):
                    calls[f.id] += 1
                elif isinstance(f, ast.Attribute):
                    calls[f.attr] += 1
    return defs, calls


def _pipeline_unused(src_root: Path) -> list[dict]:
    defs, calls = _collect_defs_and_calls(src_root)
    out = []
    for name, entries in defs.items():
        if calls.get(name, 0) > 0:
            continue
        for e in entries:
            if e["file"].endswith("__init__.py"):
                continue
            out.append({"file": e["file"], "name": name, "lineno": e["lineno"]})
    return sorted(out, key=lambda x: (x["file"], x["name"]))


def _dead_config_fields(src_root: Path) -> list[dict]:
    """Fields defined via pydantic Field() but never referenced anywhere in src/.

    "Referenced" per cited spec (no stdlib implements this):
        field is dead  iff  (count of `obj.field` Attribute.attr == 0)
                        AND (count of `func(field=...)` Call keyword == 0)
        across every .py under src_root.

    Pass 1 collects pydantic Field() definitions from config/profile files.
    Pass 2 counts attr + kwarg references across ALL of src/ — prior version
    only scanned config files, producing false positives for fields used
    elsewhere (e.g. speed_sampling.py uses city.critical_gap_mean_s).
    """
    fields: list[dict] = []
    attr_refs: Counter = Counter()
    kwarg_refs: Counter = Counter()
    for py in src_root.rglob("*.py"):
        if "__pycache__" in str(py):
            continue
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        rel = py.relative_to(src_root.parent)
        # pass 1: pydantic Field definitions, config/profile files only
        if "config" in py.name or "profile" in py.name:
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for stmt in node.body:
                        if (isinstance(stmt, ast.AnnAssign)
                                and isinstance(stmt.target, ast.Name)
                                and isinstance(stmt.value, ast.Call)
                                and isinstance(stmt.value.func, ast.Name)
                                and stmt.value.func.id == "Field"):
                            fields.append({
                                "file": str(rel), "class": node.name,
                                "name": stmt.target.id, "lineno": stmt.lineno,
                            })
        # pass 2: refs everywhere
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                attr_refs[node.attr] += 1
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg:
                        kwarg_refs[kw.arg] += 1
    return [
        f for f in fields
        if attr_refs.get(f["name"], 0) == 0 and kwarg_refs.get(f["name"], 0) == 0
    ]

def _group_by_file(funcs: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for f in funcs:
        out[Path(f["path"]).name].append(f["name"])
    return dict(out)


def _gather(repo_root: Path, src_root: Path | None) -> dict:
    if src_root is None:
        src_root = repo_root / "src" / "surrogate_safety_abm"
        if not src_root.exists():
            src_root = repo_root / "surrogate_safety_abm"

    main_path = src_root / "main.py"
    commands = (
        _derive_command_targets(main_path.read_text())
        if main_path.exists() else {}
    )

    manifest = _scan_manifest(repo_root / "tools" / "three_way_manifest.toml")
    baseline = _scan_baseline(repo_root / "tools" / "three_way_baseline.txt")

    return {
        "version": _version(),
        "repo_root": str(repo_root),
        "src_root": str(src_root),
        "commands": commands,
        "manifest_count": len(manifest),
        "manifest_functions": manifest,
        "baseline_count": len(baseline),
        "baseline": baseline,
        "pipeline_unused_functions": _pipeline_unused(src_root),
        "dead_config_fields": _dead_config_fields(src_root),
    }


def _print_report(d: dict, out=sys.stdout) -> None:
    print("surrogate-safety status", file=out)
    print(f"Version: {d['version']}", file=out)
    print(f"Repo:    {d['repo_root']}", file=out)
    print(file=out)

    print(f"Commands ({len(d['commands'])}):", file=out)
    for cmd in sorted(d["commands"]):
        print(f"  {cmd:<10} -> {d['commands'][cmd]}", file=out)
    print(file=out)

    print(f"Manifest ({d['manifest_count']} validated):", file=out)
    for fname, names in sorted(_group_by_file(d["manifest_functions"]).items()):
        print(f"  {fname}: {', '.join(names)}", file=out)
    print(file=out)

    print(f"Baseline ({d['baseline_count']} documented):", file=out)
    for b in d["baseline"]:
        reason = f"  # {b['reason']}" if b["reason"] else ""
        print(f"  {Path(b['path']).name:<24} :: {b['name']}{reason}", file=out)
    print(file=out)

    nu = len(d["pipeline_unused_functions"])
    print(f"Pipeline-unused ({nu}):", file=out)
    if not nu:
        print("  (none)", file=out)
    for f in d["pipeline_unused_functions"]:
        print(f"  WARN {f['file']} :: {f['name']}   (line {f['lineno']})", file=out)
    print(file=out)

    nd = len(d["dead_config_fields"])
    print(f"Dead config fields ({nd}):", file=out)
    if not nd:
        print("  (none)", file=out)
    for f in d["dead_config_fields"]:
        print(f"  WARN {f['file']} :: {f['class']}.{f['name']}   (line {f['lineno']})", file=out)
    print(file=out)

    print(f"Summary: {len(d['commands'])} commands | "
          f"{d['manifest_count']} validated | "
          f"{d['baseline_count']} baseline | "
          f"{nu} unused | {nd} dead fields", file=out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="surrogate-safety status",
        description="Report commands, validation, dead code, dead config.",
    )
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--src-root", type=Path, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if pipeline-unused or dead config fields present")
    ap.add_argument("--cwd", type=Path, default=Path.cwd())
    args = ap.parse_args(argv)

    repo_root = args.repo_root or _find_repo_root(args.cwd)
    data = _gather(repo_root, args.src_root)

    if args.json:
        print(json.dumps(data, indent=2))
    else:
        _print_report(data)

    if args.strict and (data["pipeline_unused_functions"]
                        or data["dead_config_fields"]):
        return 1
    return 0
