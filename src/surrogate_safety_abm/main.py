"""Top-level entry point for the surrogate-safety CLI.

LAZY IMPORTS: `cli`, `metrics_cli`, `release` pull in numpy / scipy / sklearn /
networkx at module load. Importing them eagerly here would crash `doctor` and
`setup` on a fresh environment where those deps are missing — which is exactly
the situation those commands exist to fix.

PEP 562 `__getattr__` keeps `main.cli` etc. accessible as module attributes
(so tests can `monkeypatch.setattr(main.cli, "main", mock)`), but only resolves
them on first access.

`bootstrap` is a light module (subprocess + sys only) and stays eager, so
`main.bootstrap.install_deps` is patchable directly.
"""
from __future__ import annotations

import importlib
import sys

from surrogate_safety_abm import bootstrap   # light; no numpy/scipy


def _version() -> str:
    """Installed package version, tolerant of editable / dev installs."""
    try:
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version("surrogate-safety-abm")
        except PackageNotFoundError:
            return "unknown"
    except Exception:
        return "unknown"


_USAGE = """usage: surrogate-safety <command> [options]

Commands:
  setup       Install the package and its dependencies
  doctor      Print environment report (versions, missing deps)
  simulate    Run the ABM simulation
  metrics     Compute TTC/PET/DRAC accuracy metrics
  analyse     Summarise / classify / collapse / fit a single conflicts CSV
  status      Report commands, validation, dead code, dead config
  calibrate   Recommend arrivals-per-hour for a study site
  sensitivity Multi-seed runs + mean/SD (three-leg-verified)
  release     Commit, push, open PR, wait for checks, merge

Global flags (consumed anywhere):
  --no-install    Fail instead of auto-installing missing deps
  -V, --version   Show version
  -h, --help      Show this message

Run `surrogate-safety <command> --help` for subcommand help."""


def __getattr__(name: str):
    """PEP 562 lazy resolution for heavy-dependency submodules.

    `main.cli`, `main.metrics_cli`, `main.release` are resolved only on
    access, keeping `import main` cheap and numpy-free.
    """
    if name in ("cli", "metrics_cli", "release", "analyse", "status",
                "calibrate", "sensitivity"):
        mod = importlib.import_module(f"surrogate_safety_abm.{name}")
        globals()[name] = mod  # cache: subsequent access is a plain attribute hit
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _usage_and_exit(code: int = 2) -> int:
    print(_USAGE, file=sys.stdout if code == 0 else sys.stderr)
    return code


def _cmd_setup(rest: list[str], no_install: bool) -> int:
    return bootstrap.install_deps(dev=True)


def _cmd_doctor(rest: list[str], no_install: bool) -> int:
    return bootstrap.print_doctor_report()


def _cmd_simulate(rest: list[str], no_install: bool) -> int:
    rc = bootstrap.ensure_environment(no_install=no_install)
    if rc != 0:
        return rc
    from surrogate_safety_abm import cli   # same cached module as `main.cli`
    return cli.main(rest)


def _cmd_metrics(rest: list[str], no_install: bool) -> int:
    rc = bootstrap.ensure_environment(no_install=no_install)
    if rc != 0:
        return rc
    from surrogate_safety_abm import metrics_cli
    return metrics_cli.main(rest)


def _cmd_analyse(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import analyse
    return analyse.main(rest)


def _cmd_calibrate(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import calibrate
    return calibrate.main(rest)


def _cmd_status(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import status
    return status.main(rest)


def _cmd_sensitivity(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import sensitivity
    return sensitivity.main(rest)


def _cmd_release(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import release
    return release.main(rest)


_COMMANDS = {
    "setup":    _cmd_setup,
    "doctor":   _cmd_doctor,
    "simulate": _cmd_simulate,
    "metrics":  _cmd_metrics,
    "release":  _cmd_release,
    "analyse":  _cmd_analyse,
    "status":   _cmd_status,
    "calibrate": _cmd_calibrate,
    "sensitivity": _cmd_sensitivity,
}


def dispatch(argv: list[str] | None = None) -> int:
    """Route argv to the right subcommand. Returns an exit code."""
    args = list(sys.argv[1:] if argv is None else argv)

    no_install = False
    cleaned: list[str] = []
    for a in args:
        if a == "--no-install":
            no_install = True
        elif a in ("-V", "--version"):
            print(_version())
            return 0
        else:
            cleaned.append(a)
    args = cleaned

    if not args or args[0] in ("-h", "--help", "help"):
        return _usage_and_exit(0)

    cmd, rest = args[0], args[1:]
    handler = _COMMANDS.get(cmd)
    if handler is None:
        print(f"surrogate-safety: unknown command: {cmd}", file=sys.stderr)
        return _usage_and_exit(2)
    return handler(rest, no_install)


def main() -> int:
    """Console-script shim."""
    return dispatch()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
