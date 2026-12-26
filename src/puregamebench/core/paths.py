"""Runtime path resolution for repository checkouts and installed wheels."""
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
    benchmark_ver: Literal[1, 2] = 1

    @property
    def db_path(self) -> Path:
        if self.benchmark_ver == 2:
            return self.data_dir / "benchmark_v2.db"
        return self.data_dir / "benchmark.db"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def replays_dir(self) -> Path:
        return self.data_dir / "replays"

    @property
    def site_dir(self) -> Path:
        if self.benchmark_ver == 2:
            return self.data_dir / "site" / "v2"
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


def _find_repo_root(start: Path) -> Path | None:
    resolved = start.resolve()
    for candidate in (resolved, *resolved.parents):
        if _is_pgb_repo_root(candidate):
            return candidate
    return None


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
    ver: int = 1,
) -> RuntimePaths:
    """Resolve runtime paths for config, data outputs, suites, and web assets.

    Priority rules:
    - ``data_dir``: explicit ``data_dir`` -> ``PGB_DATA_DIR`` env var -> ``./data``
    - ``official_dir`` / ``web_dist_dir``: repo checkout dirs when present,
      falling back to ``importlib.resources.files("puregamebench").joinpath("_bundled", ...)``
    - ``custom_dir``: explicit ``custom_dir`` -> ``<repo>/suites/custom`` (in checkout)
      -> ``<data_dir>/custom_suite``
    - ``ver``: ``1`` (default, protecting legacy callers) -> ``benchmark.db`` / ``site/``;
      ``2`` -> ``benchmark_v2.db`` / ``site/v2/`` while sharing ``logs/`` and ``replays/``.
    """
    if ver not in (1, 2):
        raise ValueError(f"Unsupported benchmark version: {ver!r}; expected 1 or 2.")
    benchmark_ver: Literal[1, 2] = 2 if ver == 2 else 1
    cwd = Path.cwd().resolve()
    repo_root = _find_repo_root(cwd)

    if data_dir is not None and str(data_dir).strip():
        resolved_data = Path(data_dir).expanduser().resolve()
    else:
        env_data = os.environ.get("PGB_DATA_DIR", "").strip()
        if env_data:
            resolved_data = Path(env_data).expanduser().resolve()
        else:
            resolved_data = (cwd / "data").resolve()

    if config is not None and str(config).strip():
        resolved_config = Path(config).expanduser().resolve()
    elif (cwd / "config.yaml").is_file():
        resolved_config = (cwd / "config.yaml").resolve()
    elif repo_root is not None:
        resolved_config = (repo_root / "config.yaml").resolve()
    else:
        resolved_config = (cwd / "config.yaml").resolve()

    if custom_dir is not None and str(custom_dir).strip():
        resolved_custom = Path(custom_dir).expanduser().resolve()
    elif repo_root is not None:
        resolved_custom = (repo_root / "suites" / "custom").resolve()
    else:
        resolved_custom = (resolved_data / "custom_suite").resolve()

    official_dir = _resolve_bundled_dir(repo_root, ("suites", "official"), "official")
    web_dist_dir = _resolve_bundled_dir(repo_root, ("web", "dist"), "web_dist")

    return RuntimePaths(
        config_path=resolved_config,
        data_dir=resolved_data,
        official_dir=official_dir,
        custom_dir=resolved_custom,
        web_dist_dir=web_dist_dir,
        repo_root=repo_root,
        benchmark_ver=benchmark_ver,
    )
