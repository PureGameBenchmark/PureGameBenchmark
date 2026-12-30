"""Dual-anchor runtime path resolution for PureGameBenchmark v2 checkouts and wheels."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.resources
from importlib.resources.abc import Traversable
import os
from pathlib import Path
import re
from typing import Literal

_PROJECT_NAME_RE = re.compile(r'(?m)^\s*name\s*=\s*["\']puregamebench["\']')


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved runtime filesystem and bundled resource paths."""

    config_path: Path
    data_dir: Path
    official_dir: Path | Traversable
    custom_dir: Path
    web_dist_dir: Path | Traversable
    repo_root: Path | None = None
    benchmark_ver: Literal[2] = 2

    @property
    def db_path(self) -> Path:
        return self.data_dir / "benchmark_v2.db"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def replays_dir(self) -> Path:
        return self.data_dir / "replays"

    @property
    def site_dir(self) -> Path:
        return self.data_dir / "site"


def _is_pgb_repo_root(candidate: Path) -> bool:
    pyproject = candidate / "pyproject.toml"
    if not pyproject.is_file():
        return False
    if (candidate / "src" / "puregamebench").is_dir():
        return True
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return False
    return bool(_PROJECT_NAME_RE.search(text))


def _find_version_root() -> Path | None:
    candidate = Path(__file__).resolve().parents[3]
    if _is_pgb_repo_root(candidate):
        return candidate
    return None


def _find_config_path(version_root: Path, project_root: Path) -> Path:
    cur = version_root.resolve()
    stop = project_root.resolve()
    while True:
        candidate = cur / "config.yaml"
        if candidate.is_file():
            return candidate.resolve()
        if cur == stop or cur.parent == cur:
            return (stop / "config.yaml").resolve()
        cur = cur.parent


def _resolve_bundled_dir(
    repo_root: Path | None, repo_parts: tuple[str, ...], bundled_name: str
) -> Path | Traversable:
    if repo_root is not None:
        candidate = repo_root.joinpath(*repo_parts)
        if candidate.is_dir():
            return candidate.resolve()
    return importlib.resources.files("puregamebench").joinpath("_bundled", bundled_name)


def resolve_paths(
    config: str | Path | None = None,
    data_dir: str | Path | None = None,
    custom_dir: str | Path | None = None,
) -> RuntimePaths:
    """Resolve v2 runtime paths using module-anchored ``version_root`` and ``project_root``."""
    version_root = _find_version_root()
    project_root = version_root.parent if version_root is not None else None
    cwd = Path.cwd().resolve()

    if data_dir is not None and str(data_dir).strip():
        resolved_data = Path(data_dir).expanduser().resolve()
    else:
        env_data = os.environ.get("PGB_DATA_DIR", "").strip()
        if env_data:
            resolved_data = Path(env_data).expanduser().resolve()
        elif project_root is not None:
            resolved_data = (project_root / "data" / "v2").resolve()
        else:
            resolved_data = (cwd / "data" / "v2").resolve()

    if config is not None and str(config).strip():
        resolved_config = Path(config).expanduser().resolve()
    elif version_root is not None and project_root is not None:
        resolved_config = _find_config_path(version_root, project_root)
    else:
        resolved_config = (cwd / "config.yaml").resolve()

    if custom_dir is not None and str(custom_dir).strip():
        resolved_custom = Path(custom_dir).expanduser().resolve()
    elif version_root is not None:
        resolved_custom = (version_root / "suites" / "custom").resolve()
    else:
        resolved_custom = (resolved_data / "custom_suite").resolve()

    official_dir = _resolve_bundled_dir(version_root, ("suites", "official"), "official")
    web_dist_dir = _resolve_bundled_dir(version_root, ("web", "dist"), "web_dist")

    return RuntimePaths(
        config_path=resolved_config,
        data_dir=resolved_data,
        official_dir=official_dir,
        custom_dir=resolved_custom,
        web_dist_dir=web_dist_dir,
        repo_root=version_root,
        benchmark_ver=2,
    )
