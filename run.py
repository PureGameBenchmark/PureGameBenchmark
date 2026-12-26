"""Thin backward-compatibility CLI wrapper forwarding legacy flags to ``pgb run``."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import shlex
import sys

_ROOT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from puregamebench.core.config import EFFORT_LEVELS, parse_module_mode  # noqa: E402

_MODULE_MODE_HELP = {
    "sokoban": (
        "Module: sokoban\n"
        "  --module_mode level:<ids>  -> mapped to `pgb run --games sokoban --levels <ids>`\n"
    ),
    "cube": (
        "Module: cube\n"
        "  --module_mode mode:2|3:level:<ids> -> mapped to `pgb run --games cube --game-opt mode=2|3 --levels <ids>`\n"
    ),
    "bridge_lab": (
        "Module: bridge_lab\n"
        "  --module_mode level:<ids>  -> mapped to `pgb run --games bridge_lab --levels <ids>`\n"
    ),
    "all": (
        "Module: all -> mapped to `pgb run --games all`\n"
    ),
}


def translate_legacy_args(argv: Sequence[str] | None = None) -> tuple[list[str], str | None]:
    """Translate legacy ``run.py`` CLI arguments into ``pgb`` argv tokens."""
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Compatibility wrapper forwarding to `pgb run`",
    )
    parser.add_argument(
        "--module",
        required=True,
        choices=["sokoban", "cube", "bridge_lab", "all"],
        help="Which game module to run",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        metavar="MODEL",
        help="Model names/aliases, optionally scoped as 'model@prov', or 'all' (default)",
    )
    parser.add_argument(
        "--module_mode",
        default="",
        metavar="KEY:VALUE[:KEY:VALUE...]",
        help="Legacy module-specific params",
    )
    parser.add_argument(
        "--module_help",
        action="store_true",
        help="Print --module_mode migration docs for the selected module and exit",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="DIR",
        help="Output directory (mapped to `pgb run --data-dir`)",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable extended thinking (mapped to `pgb run --thinking max`)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning (mapped to `pgb run --no-thinking`)",
    )
    parser.add_argument(
        "--effort",
        default=None,
        choices=list(EFFORT_LEVELS),
        help="Set reasoning effort level (mapped to `pgb run --effort <level>`)",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Disable TUI (mapped to `pgb run --display none`)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.module_help:
        return [], _MODULE_MODE_HELP.get(
            args.module, f"No --module_mode docs for module: {args.module}"
        )

    pgb_argv: list[str] = ["run", "--ver", "1", "--games", args.module]
    pgb_argv.extend(["--models", *(args.models or ["all"])])

    mm = parse_module_mode(args.module_mode)
    levels_val = mm.pop("level", None)
    if levels_val and levels_val != "all":
        pgb_argv.extend(["--levels", levels_val])
    for key, val in mm.items():
        pgb_argv.extend(["--game-opt", f"{key}={val}"])

    if args.no_thinking and (args.thinking or args.effort is not None):
        parser.error("--no-thinking cannot be combined with --thinking or --effort")
    if args.no_thinking:
        pgb_argv.append("--no-thinking")
    elif args.effort is not None:
        pgb_argv.extend(["--effort", args.effort])
    elif args.thinking:
        pgb_argv.extend(["--thinking", "max"])

    pgb_argv.extend(["--display", "none" if args.no_tui else "tui"])

    if args.output:
        pgb_argv.extend(["--data-dir", args.output])

    return pgb_argv, None


def _forward_to_pgb(pgb_argv: list[str]) -> int:
    from puregamebench.cli import main as pgb_main

    return pgb_main(pgb_argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse legacy flags, print deprecation notice to stderr, and invoke ``pgb run``."""
    pgb_argv, help_text = translate_legacy_args(argv)
    if help_text is not None:
        print(help_text)
        return 0

    rendered = " ".join(shlex.quote(tok) for tok in pgb_argv)
    print(
        f"[deprecated] run.py forwards to `pgb`; prefer running: pgb {rendered}",
        file=sys.stderr,
        flush=True,
    )
    return _forward_to_pgb(pgb_argv)


if __name__ == "__main__":
    raise SystemExit(main())
