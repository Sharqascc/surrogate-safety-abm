"""Top-level entry point for the surrogate-safety CLI.

Subcommands (each module owns its own `main(argv)`):
  setup      install package + dev deps
  doctor     environment report
  simulate   run the ABM simulation (cli.main)
  metrics    compute accuracy metrics (metrics_cli.main)
  release    commit, push, PR, wait for checks, merge

LAZY IMPORTS: `cli`, `metrics_cli`, and `release` pull in numpy / scipy /
networkx / requests at module load. Importing them at the top of this file
would crash `doctor` and `setup` on a fresh environment where those deps
are missing — which is exactly the situation those commands exist to fix.
"""
from __future__ import annotations

import sys


def _version() -> str:
    """Package version, read lazily so import errors don't hide it."""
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
  release     Commit, push, open PR, wait for checks, merge

Global flags (consumed anywhere):
  --no-install    Fail instead of auto-installing missing deps
  -V, --version   Show version
  -h, --help      Show this message

Run `surrogate-safety <command> --help` for subcommand help."""


def _usage_and_exit(code: int = 2) -> int:
    print(_USAGE, file=sys.stdout if code == 0 else sys.stderr)
    return code


def _cmd_setup(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import bootstrap
    return bootstrap.install_deps(dev=True)


def _cmd_doctor(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import bootstrap
    return bootstrap.print_doctor_report()


def _cmd_simulate(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import bootstrap
    rc = bootstrap.ensure_environment(no_install=no_install)
    if rc != 0:
        return rc
    from surrogate_safety_abm import cli
    return cli.main(rest)


def _cmd_metrics(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import bootstrap
    rc = bootstrap.ensure_environment(no_install=no_install)
    if rc != 0:
        return rc
    from surrogate_safety_abm import metrics_cli
    return metrics_cli.main(rest)


def _cmd_release(rest: list[str], no_install: bool) -> int:
    from surrogate_safety_abm import release
    return release.main(rest)


_COMMANDS = {
    "setup":    _cmd_setup,
    "doctor":   _cmd_doctor,
    "simulate": _cmd_simulate,
    "metrics":  _cmd_metrics,
    "release":  _cmd_release,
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
