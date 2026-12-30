#!/usr/bin/env python3
"""Build, validate, assemble, and preview dual-version (v1 + v2) GitHub Pages."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

_FORBIDDEN_FIELD_RE = re.compile(r"cli_session_id|cli_error_message")
_HOST_PATH_RE = re.compile(
    r"(?:(?<!\w)/(?:Users|home|private|var|tmp|opt|etc|root|Volumes|Sites)/[^\s\"'<>]*"
    r"|(?<!\w)[A-Za-z]:\\[^\s\"'<>]*)"
)
_FORBIDDEN_DB_SUFFIXES = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3")

def _build_root_index_html(v1_index_html: str) -> str:
    """Build a lightweight root index.html hosting v1/ assets and data without URL redirect."""
    rewritten = re.sub(
        r"""(src|href)=(["'])\./assets/""",
        r"\1=\2./v1/assets/",
        v1_index_html,
    )
    boot_script = '<script>window.__PGB_DATA_BASE__ = "./v1";</script>'
    if "<head>" in rewritten:
        return rewritten.replace("<head>", f"<head>\n  {boot_script}", 1)
    if "<html>" in rewritten:
        return rewritten.replace("<html>", f"<html><head>{boot_script}</head>", 1)
    return f"{boot_script}\n{rewritten}"


def _require_v1_db(v1_data_dir: Path) -> Path:
    v1_db = v1_data_dir / "benchmark_v1.db"
    if not v1_db.is_file():
        raise FileNotFoundError(
            f"v1 database not found at {v1_db}. "
            "Run `python scripts/prune_and_migrate_v1_data.py --apply` first."
        )
    return v1_db


def _require_node_modules(web_dir: Path, label: str) -> None:
    node_modules = web_dir / "node_modules"
    if not node_modules.is_dir():
        raise FileNotFoundError(
            f"{label} dependencies not found at {node_modules}. "
            f"Run `cd {label} && npm install` first."
        )


def _build_frontend(web_dir: Path, label: str) -> Path:
    npm = shutil.which("npm")
    if npm is None:
        raise FileNotFoundError("`npm` not found on PATH; install Node.js/npm first.")
    proc = subprocess.run(
        [npm, "run", "build"],
        cwd=web_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to build {label} frontend (exit {proc.returncode}):\n"
            f"{proc.stdout}{proc.stderr}"
        )
    return (web_dir / "dist").resolve()


def _export_version_site(
    ver_root: Path,
    data_dir: Path,
    site_dir: Path,
    dist_dir: Path,
    label: str,
) -> None:
    env = dict(os.environ)
    env.pop("PGB_DATA_DIR", None)
    env["PYTHONPATH"] = str(ver_root / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(ver_root / "run.py"),
            "leaderboard",
            "build",
            "--data-dir",
            str(data_dir),
            "--out",
            str(site_dir),
            "--web-dist",
            str(dist_dir),
        ],
        cwd=ver_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to export {label} static site (exit {proc.returncode}):\n"
            f"{proc.stdout}{proc.stderr}"
        )


def _find_host_path_in_json(obj: Any) -> str | None:
    if isinstance(obj, str):
        match = _HOST_PATH_RE.search(obj)
        return match.group(0) if match else None
    if isinstance(obj, dict):
        for k, v in obj.items():
            found = _find_host_path_in_json(k) or _find_host_path_in_json(v)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_host_path_in_json(item)
            if found:
                return found
    return None


def _scan_site_dir(site_dir: Path, label: str) -> None:
    """Abort assembly if forbidden logs, DB files, CLI metadata, or host paths appear."""
    for path in sorted(site_dir.rglob("*")):
        rel = path.relative_to(site_dir)
        if path.is_dir():
            if path.name == "logs":
                raise ValueError(f"Forbidden logs/ directory found in {label} site: {rel}")
            continue
        if path.name.lower().endswith(_FORBIDDEN_DB_SUFFIXES):
            raise ValueError(f"Forbidden database file found in {label} site: {rel}")

        suffix = path.suffix.lower()
        if suffix not in {".json", ".html", ".htm"}:
            continue
        text = path.read_text(encoding="utf-8")
        field_match = _FORBIDDEN_FIELD_RE.search(text)
        if field_match:
            raise ValueError(
                f"Sensitive field '{field_match.group(0)}' leaked in {label} site: {rel}"
            )
        if suffix == ".json":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {label} site: {rel} ({exc})") from exc
            leaked_path = _find_host_path_in_json(parsed)
        else:
            path_match = _HOST_PATH_RE.search(text)
            leaked_path = path_match.group(0) if path_match else None
        if leaked_path:
            raise ValueError(
                f"Host path '{leaked_path}' leaked in {label} site: {rel}"
            )


def _swap_directory(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace ``target_dir`` (even when non-empty) via sibling backup rename."""
    backup_dir: Path | None = None
    moved_new = False
    try:
        if target_dir.exists() or target_dir.is_symlink():
            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".{target_dir.name}.backup.", dir=target_dir.parent)
            )
            backup_dir.rmdir()
            os.rename(target_dir, backup_dir)
        os.rename(staging_dir, target_dir)
        moved_new = True
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            os.rename(backup_dir, target_dir)
        raise
    finally:
        if moved_new and backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def build_and_assemble_pages(
    *,
    v1_dist: Path | None = None,
    v2_dist: Path | None = None,
    v1_data_dir: Path,
    v2_data_dir: Path,
    out_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate inputs, build/export v1 and v2 sites, scan outputs, and swap atomically."""
    resolved_root = Path(repo_root).resolve()
    resolved_v1_data = Path(v1_data_dir).expanduser().resolve()
    resolved_v2_data = Path(v2_data_dir).expanduser().resolve()
    resolved_out = Path(out_dir).expanduser().resolve()

    if resolved_v1_data == resolved_v2_data:
        raise ValueError(
            f"v1 and v2 data directories must be distinct: {resolved_v1_data}"
        )
    for label, protected in (
        ("repo_root", resolved_root),
        ("v1_data_dir", resolved_v1_data),
        ("v2_data_dir", resolved_v2_data),
    ):
        if resolved_out == protected or resolved_out in protected.parents:
            raise ValueError(
                f"out_dir ({resolved_out}) must not equal or contain {label} ({protected})"
            )
    for label, data_dir in (("v1_data_dir", resolved_v1_data), ("v2_data_dir", resolved_v2_data)):
        if data_dir in resolved_out.parents:
            raise ValueError(
                f"out_dir ({resolved_out}) must not reside inside {label} ({data_dir})"
            )

    _require_v1_db(resolved_v1_data)
    if v1_dist is None:
        _require_node_modules(resolved_root / "v1" / "web", "v1/web")
    if v2_dist is None:
        _require_node_modules(resolved_root / "v2" / "web", "v2/web")

    resolved_v1_dist = (
        _build_frontend(resolved_root / "v1" / "web", "v1/web")
        if v1_dist is None
        else Path(v1_dist).expanduser().resolve()
    )
    resolved_v2_dist = (
        _build_frontend(resolved_root / "v2" / "web", "v2/web")
        if v2_dist is None
        else Path(v2_dist).expanduser().resolve()
    )

    v2_db_existed = (resolved_v2_data / "benchmark_v2.db").exists()
    v1_site_dir = resolved_v1_data / "site"
    v2_site_dir = resolved_v2_data / "site"

    _export_version_site(
        resolved_root / "v1", resolved_v1_data, v1_site_dir, resolved_v1_dist, "v1"
    )
    _export_version_site(
        resolved_root / "v2", resolved_v2_data, v2_site_dir, resolved_v2_dist, "v2"
    )

    if not v2_db_existed and resolved_v2_data.exists():
        stray_dbs = sorted(p.name for p in resolved_v2_data.glob("*.db*"))
        if stray_dbs:
            raise RuntimeError(
                f"v2 export unexpectedly created database file(s) in {resolved_v2_data}: {stray_dbs}"
            )

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{resolved_out.name}.staging.", dir=resolved_out.parent)
    )
    try:
        shutil.copytree(v1_site_dir, staging_dir / "v1")
        shutil.copytree(v2_site_dir, staging_dir / "v2")
        v1_index_html = (staging_dir / "v1" / "index.html").read_text(encoding="utf-8")
        (staging_dir / "index.html").write_text(
            _build_root_index_html(v1_index_html), encoding="utf-8"
        )
        (staging_dir / ".nojekyll").write_bytes(b"")
        _scan_site_dir(staging_dir / "v1", "v1")
        _scan_site_dir(staging_dir / "v2", "v2")
        _swap_directory(staging_dir, resolved_out)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    return resolved_out


def _format_publish_instructions(out_dir: Path) -> str:
    return "\n".join(
        [
            f"Assembled dual-version GitHub Pages at: {out_dir}",
            "",
            "Manual publish instructions (this script performs zero git operations):",
            "  First-time initialization:",
            "    git worktree add --detach /tmp/pgb-gh-pages",
            "    git -C /tmp/pgb-gh-pages switch --orphan gh-pages",
            "  Subsequent publishes:",
            "    git fetch origin gh-pages",
            "    git worktree add /tmp/pgb-gh-pages gh-pages",
            "    git -C /tmp/pgb-gh-pages merge --ff-only origin/gh-pages",
            "  Sync, verify, commit, fast-forward push, and clean up:",
            f"    find /tmp/pgb-gh-pages -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {{}} + && cp -a {out_dir}/. /tmp/pgb-gh-pages/",
            "    git -C /tmp/pgb-gh-pages status",
            "    git -C /tmp/pgb-gh-pages add -A",
            '    git -C /tmp/pgb-gh-pages commit -m "Publish dual-version Pages"',
            "    git -C /tmp/pgb-gh-pages push origin gh-pages",
            "    git worktree remove /tmp/pgb-gh-pages",
        ]
    )


class _QuietHTTPRequestHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def _serve_pages(pages_dir: Path, *, host: str = "127.0.0.1", port: int = 8080) -> None:
    handler = partial(_QuietHTTPRequestHandler, directory=str(pages_dir))
    server = ThreadingHTTPServer((host, port), handler)
    actual_host, actual_port = server.server_address[:2]
    print(f"Serving {pages_dir} at http://{actual_host}:{actual_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build, validate, assemble, and preview dual-version (v1 + v2) GitHub Pages.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--v1-data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "v1",
        help="Path to v1 data directory (default: <repo_root>/data/v1)",
    )
    parser.add_argument(
        "--v2-data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "v2",
        help="Path to v2 data directory (default: <repo_root>/data/v2)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "pages",
        help="Output directory for assembled Pages site (default: <repo_root>/data/pages)",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve the assembled Pages directory locally on 127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for --serve (default: 8080)",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        out_dir = build_and_assemble_pages(
            v1_data_dir=args.v1_data_dir,
            v2_data_dir=args.v2_data_dir,
            out_dir=args.out_dir,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(_format_publish_instructions(out_dir), flush=True)
    if args.serve:
        _serve_pages(out_dir, host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
