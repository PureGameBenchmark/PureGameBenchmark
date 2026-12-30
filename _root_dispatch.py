"""Shared stdlib-only helpers for root v1/v2 process-isolated dispatchers."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import subprocess
import sys

_LEGACY_FLAGS = ("--module", "--module_mode", "--module_help")
_LEGACY_PREFIXES = ("--module=", "--module_mode=")


def parse_ver_args(argv: Sequence[str] | None = None) -> tuple[str | None, list[str]]:
    """Strip ``--ver {1,2}`` (no prefix abbreviations) while preserving argument order."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ver", choices=("1", "2"), default=None)
    raw = list(sys.argv[1:] if argv is None else argv)
    ns, rest = parser.parse_known_args(raw)
    return ns.ver, rest


def has_legacy_flag(args: Sequence[str]) -> bool:
    """Return True if argv contains a legacy v1 ``--module*`` flag before ``--``."""
    for tok in args:
        if tok == "--":
            break
        if tok in _LEGACY_FLAGS or tok.startswith(_LEGACY_PREFIXES):
            return True
    return False


def build_child_env(
    repo_root: Path,
    ver: str,
    *,
    include_cli: bool,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Prepend target version paths to PYTHONPATH and strip sibling version entries."""
    env = dict(os.environ if base_env is None else base_env)
    sibling = "v1" if ver == "2" else "v2"
    sibling_root = (repo_root / sibling).resolve()
    target_root = (repo_root / f"v{ver}").resolve()

    prepend = [str(target_root / "src")]
    if include_cli:
        prepend.insert(0, str(target_root / "cli"))

    kept: list[str] = []
    raw_pp = env.get("PYTHONPATH", "")
    for entry in raw_pp.split(os.pathsep):
        if not entry:
            continue
        if Path(entry).resolve().is_relative_to(sibling_root):
            continue
        kept.append(entry)

    env["PYTHONPATH"] = os.pathsep.join([*prepend, *kept])
    return env


def dispatch(
    repo_root: Path,
    ver: str,
    forward_args: Sequence[str],
    *,
    include_cli: bool,
) -> int:
    """Execute the target version entrypoint in an isolated subprocess."""
    rel_target = Path("cli") / "run_cli.py" if include_cli else Path("run.py")
    target = repo_root / f"v{ver}" / rel_target
    args = list(forward_args) if forward_args else ["--help"]
    env = build_child_env(repo_root, ver, include_cli=include_cli)

    proc = subprocess.Popen([sys.executable, str(target), *args], env=env)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue
