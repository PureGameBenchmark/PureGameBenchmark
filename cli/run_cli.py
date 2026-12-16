#!/usr/bin/env python3
"""CLI entrypoint for PureGameBenchmarkCli (official Claude Code & Codex evaluator)."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "cli"), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from puregamebench_cli.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
