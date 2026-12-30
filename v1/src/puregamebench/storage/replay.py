"""Atomic compact 3D replay file writer and reader."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
from typing import Any

DEFAULT_EXCERPT_LIMIT = 2000


def _validate_attempt_id(attempt_id: str) -> None:
    if (
        not isinstance(attempt_id, str)
        or not attempt_id
        or "/" in attempt_id
        or "\\" in attempt_id
        or "\x00" in attempt_id
        or attempt_id in (".", "..")
        or ".." in attempt_id
    ):
        raise ValueError(f"Invalid attempt_id: {attempt_id!r}")


def truncate_excerpt(text: str | None, limit: int = DEFAULT_EXCERPT_LIMIT) -> str:
    """Truncate text to at most ``limit`` characters without raising on None."""
    if not text or limit <= 0:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text[:limit]


def _truncate_mapping_excerpts(mapping: dict[str, Any], limit: int) -> None:
    for key in ("assistant_text_excerpt", "reasoning_excerpt"):
        if key in mapping and mapping[key] is not None:
            mapping[key] = truncate_excerpt(mapping[key], limit)


def _clean_json_strict(obj: Any) -> Any:
    """Replace non-finite floats with None and lone UTF-16 surrogates with U+FFFD."""
    if isinstance(obj, float):
        return obj if (obj == obj and abs(obj) != float("inf")) else None
    if isinstance(obj, str):
        return obj.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(obj, dict):
        return {
            (k.encode("utf-8", errors="replace").decode("utf-8") if isinstance(k, str) else k): _clean_json_strict(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_clean_json_strict(v) for v in obj]
    return obj


def _sanitize_replay_data(
    replay_data: dict[str, Any], excerpt_limit: int
) -> dict[str, Any]:
    sanitized = _clean_json_strict(copy.deepcopy(replay_data))
    _truncate_mapping_excerpts(sanitized, excerpt_limit)
    turns = sanitized.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if isinstance(turn, dict):
                _truncate_mapping_excerpts(turn, excerpt_limit)
    return sanitized


def write_replay_atomic(
    replays_dir: Path | str,
    attempt_id: str,
    replay_data: dict[str, Any],
    excerpt_limit: int = DEFAULT_EXCERPT_LIMIT,
) -> Path:
    """Atomically write compact replay JSON to ``<replays_dir>/<attempt_id>.json``.

    Writes to a temp file in the same directory, flushes and ``os.fsync``s it,
    then commits via ``os.replace``. Any error cleans up the temp file so no
    partial ``.json`` or stray ``.tmp`` remains.
    """
    _validate_attempt_id(attempt_id)
    replays_path = Path(replays_dir)
    replays_path.mkdir(parents=True, exist_ok=True)
    target_path = replays_path / f"{attempt_id}.json"

    sanitized = _sanitize_replay_data(replay_data, excerpt_limit)
    serialized = json.dumps(sanitized, ensure_ascii=False, allow_nan=False)

    tmp_path: Path | None = None
    tmp_file = None
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=replays_path,
            prefix=f".{attempt_id}.",
            suffix=".tmp",
            delete=False,
        )
        tmp_path = Path(tmp_file.name)
        tmp_file.write(serialized)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        tmp_file = None
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target_path)
        tmp_path = None
        return target_path
    finally:
        if tmp_file is not None:
            try:
                tmp_file.close()
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def read_replay(replays_dir: Path | str, attempt_id: str) -> dict[str, Any]:
    """Read and parse a previously persisted replay JSON file."""
    _validate_attempt_id(attempt_id)
    target_path = Path(replays_dir) / f"{attempt_id}.json"
    return json.loads(target_path.read_text(encoding="utf-8"))
