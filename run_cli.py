#!/usr/bin/env python3
"""Root process-isolated dispatcher for PureGameBenchmarkCli (defaults to v2)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from _root_dispatch import dispatch, parse_ver_args

_REPO_ROOT = Path(__file__).resolve().parent


def main(argv: Sequence[str] | None = None) -> int:
    """Route CLI arguments to ``v2/cli/run_cli.py`` (default) or ``v1/cli/run_cli.py``."""
    ver, rest = parse_ver_args(argv)
    return dispatch(_REPO_ROOT, ver or "2", rest, include_cli=True)


if __name__ == "__main__":
    raise SystemExit(main())
