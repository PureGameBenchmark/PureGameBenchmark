"""v2 entrypoint forwarding directly to ``puregamebench.cli:main``."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys

_ROOT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def main(argv: Sequence[str] | None = None) -> int:
    """Forward arguments to v2 ``pgb`` CLI; empty argv prints ``--help`` and exits 0."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        raw = ["--help"]
    from puregamebench.cli import main as pgb_main

    return int(pgb_main(raw))


if __name__ == "__main__":
    raise SystemExit(main())
