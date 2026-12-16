"""Unified CLI entry point for ``openmood`` (and ``anomalib-3d``)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable


def _run_runner(cmd: str, rest: list[str]) -> int:
    from anomalib.benchmark3d import runner

    if cmd == "list":
        import importlib

        for spec in runner.BUILTIN_PLUGINS.values():
            importlib.import_module(spec[0].split(":", 1)[0])
    mapped = "run" if cmd == "eval" else cmd
    rc = runner.main([mapped, *rest])
    if cmd == "list":
        from anomalib.benchmark3d.registry import get_registered_models

        models = sorted(get_registered_models())
        print("\nRegistered 3D models (" + str(len(models)) + "):")
        for name in models:
            print(f"  - {name}")
    return int(rc or 0)


def _run_audit(rest: list[str]) -> int:
    from anomalib.benchmark3d import audit

    return int(audit.main(rest) or 0)


def _run_report(rest: list[str]) -> int:
    from anomalib.benchmark3d import report

    return int(report.main(rest) or 0)


def _run_sweep(rest: list[str]) -> int:
    from anomalib.benchmark3d import sweep

    return int(sweep.main(rest) or 0)


def _run_repro(rest: list[str]) -> int:
    from anomalib.benchmark3d import paper_repro

    return int(paper_repro.main(rest) or 0)


_DISPATCH: dict[str, Callable[[list[str]], int]] = {
    "list": lambda rest: _run_runner("list", rest),
    "prepare": lambda rest: _run_runner("prepare", rest),
    "prepare-val": lambda rest: _run_runner("prepare-val", rest),
    "run": lambda rest: _run_runner("run", rest),
    "eval": lambda rest: _run_runner("run", rest),
    "queue": lambda rest: _run_runner("queue", rest),
    "valscore": lambda rest: _run_runner("valscore", rest),
    "audit": _run_audit,
    "report": _run_report,
    "sweep": _run_sweep,
    "reproduce-paper": _run_repro,
}


def _build_top_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openmood",
        description="OpenMOOD: 3D medical anomaly detection benchmark, sweep, and paper reproduction.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=list(_DISPATCH),
        help="Subcommand to run (pass --help after a subcommand for its options).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands in-process to anomalib.benchmark3d modules."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _build_top_parser().print_help()
        return 0
    cmd, rest = args[0], args[1:]
    handler = _DISPATCH.get(cmd)
    if handler is None:
        _build_top_parser().error(f"Unknown command: {cmd!r}")
    return handler(rest)


if __name__ == "__main__":
    raise SystemExit(main())
