#!/usr/bin/env python3
"""Root process-isolated dispatcher for PureGameBenchmark (defaults to v2)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys

from _root_dispatch import dispatch, has_legacy_flag, parse_ver_args

_REPO_ROOT = Path(__file__).resolve().parent


def main(argv: Sequence[str] | None = None) -> int:
    """Route CLI arguments to ``v2/run.py`` (default) or ``v1/run.py``."""
    ver, rest = parse_ver_args(argv)
    if has_legacy_flag(rest):
        if ver == "2":
            print(
                "Error: legacy --module/--module_mode/--module_help flags are v1-only; "
                "cannot combine with --ver 2.",
                file=sys.stderr,
                flush=True,
            )
            return 2
        if ver is None:
            ver = "1"
    return dispatch(_REPO_ROOT, ver or "2", rest, include_cli=False)


if __name__ == "__main__":
    raise SystemExit(main())
