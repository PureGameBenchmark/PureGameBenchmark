"""Static leaderboard website exporter and local HTTP preview server for v2."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources.abc import Traversable
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any

from puregamebench.core.registry import GameRegistry
from puregamebench.storage.db import (
    BenchmarkDB,
    agent_label_for_llm_type,
    empty_v2_leaderboard,
)
from puregamebench.storage.replay import (
    DEFAULT_EXCERPT_LIMIT,
    _validate_attempt_id,
    truncate_excerpt,
)
from puregamebench.v2.protocol import V2_RULES_VERSION, V2_SUITE_VERSION

_FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "messages",
        "request",
        "raw_assistant_message",
        "raw_log_relpath",
        "log_path",
        "cli_session_id",
        "cli_error_message",
        "cwd",
        "repo_root",
        "sandbox_dir",
        "config_path",
        "db_path",
        "data_dir",
        "episode_state_json",
    }
)

_HOST_ABS_PATH_RE = re.compile(
    r"(?:(?<!\w)/(?:Users|home|private|var|tmp|opt|etc|root|Volumes|Sites)/[^\s\"'<>]*"
    r"|(?<!\w)[A-Za-z]:\\[^\s\"'<>]*)"
)


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False)
    tmp_path: Path | None = None
    tmp_file = None
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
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
        os.replace(tmp_path, path)
        tmp_path = None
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


def _has_built_index(dist_src: Path | Traversable) -> bool:
    try:
        if not dist_src.is_dir():
            return False
        index_node = dist_src.joinpath("index.html")
        return index_node.is_file()
    except (OSError, FileNotFoundError):
        return False


def _copy_traversable_tree(src: Path | Traversable, dst: Path) -> None:
    """Copy files recursively from a Path or importlib Traversable into dst."""
    entries = list(src.iterdir())
    dst.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        name = entry.name
        if name == "__pycache__":
            continue
        target = dst / name
        if entry.is_dir():
            _copy_traversable_tree(entry, target)
        elif entry.is_file():
            target.write_bytes(entry.read_bytes())


def _sanitize_value(obj: Any, *, strip_abs_paths: bool = False) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _FORBIDDEN_PUBLIC_KEYS:
                continue
            if strip_abs_paths and isinstance(v, str) and _HOST_ABS_PATH_RE.search(v):
                continue
            out[k] = _sanitize_value(v, strip_abs_paths=strip_abs_paths)
        return out
    if isinstance(obj, list):
        return [
            _sanitize_value(item, strip_abs_paths=strip_abs_paths)
            for item in obj
            if not (strip_abs_paths and isinstance(item, str) and _HOST_ABS_PATH_RE.search(item))
        ]
    return obj


def _sanitize_replay_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Strip forbidden raw log/CLI/path keys and enforce 2000-char excerpt truncation."""
    cleaned = _sanitize_value(raw, strip_abs_paths=True)
    if not isinstance(cleaned, dict):
        return {}
    reflections = cleaned.get("reflections")
    if isinstance(reflections, list):
        for rec in reflections:
            if isinstance(rec, dict) and isinstance(rec.get("meta"), str):
                rec["meta"] = truncate_excerpt(rec["meta"], DEFAULT_EXCERPT_LIMIT)
    turns = cleaned.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            tool_calls = turn.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and isinstance(tc.get("result"), str):
                        tc["result"] = truncate_excerpt(tc["result"], DEFAULT_EXCERPT_LIMIT)
    return cleaned


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _parse_json_field(raw: Any, default: Any) -> Any:
    if isinstance(raw, str) and raw:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default
    if raw is not None and not isinstance(raw, str):
        return raw
    return default


def _aggregate_v2_custom_suites(
    db: BenchmarkDB | None, custom_runs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if db is None or not custom_runs:
        return []
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for run in custom_runs:
        sid = str(run.get("suite_id") or "custom")
        by_suite.setdefault(sid, []).append(run)

    suites_out: list[dict[str, Any]] = []
    for suite_id, s_runs in by_suite.items():
        lb = db.query_v2_leaderboard(suite_type="custom", suite_id=suite_id)
        suites_out.append(
            {
                "suite_id": suite_id,
                "suite_version": str(s_runs[0].get("suite_version") or "custom"),
                "benchmark_version": 2,
                "rules_version": V2_RULES_VERSION,
                "runs": s_runs,
                "leaderboard": lb["leaderboard"],
                "partial_leaderboard": lb["partial_leaderboard"],
                "groups": lb["groups"],
            }
        )
    return suites_out


def _build_games_metadata(
    runs: list[dict[str, Any]], attempts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    registry = GameRegistry().discover_builtins()
    games_map: dict[str, dict[str, Any]] = {}
    for plugin in registry.list_all():
        meta = plugin.meta
        games_map[meta.id] = {
            "id": meta.id,
            "name": meta.name,
            "phase": meta.phase,
            "category": meta.category,
            "version": meta.version,
            "rules_version": meta.rules_version,
            "has_hidden_state": meta.has_hidden_state,
            "default_limits": {
                tier: asdict(limits) for tier, limits in meta.default_limits.items()
            },
        }

    seen_ids = {str(r["game_id"]) for r in runs} | {str(a["game_id"]) for a in attempts}
    for gid in sorted(seen_ids):
        if gid not in games_map:
            games_map[gid] = {
                "id": gid,
                "name": gid.replace("_", " ").title(),
                "phase": 0,
                "category": "unknown",
                "version": "",
                "rules_version": "",
                "has_hidden_state": False,
                "default_limits": {},
            }
    return sorted(games_map.values(), key=lambda g: (int(g["phase"]), str(g["id"])))


def export_static_site(
    db: BenchmarkDB | None,
    replays_dir: Path | str,
    web_dist_dir: Path | Traversable | str,
    out_dir: Path | str,
    official_manifest_games: Mapping[str, Iterable[str]] | None = None,
    active_suite_version: str | None = None,
) -> Path:
    """Export v2 DB results (or empty index when ``db`` is ``None``) into a static site."""
    resolved_suite_version = active_suite_version or V2_SUITE_VERSION
    resolved_rules_version = V2_RULES_VERSION

    out_path = Path(out_dir)
    replays_src_dir = Path(replays_dir)
    dist_src: Path | Traversable = (
        Path(web_dist_dir) if isinstance(web_dist_dir, str) else web_dist_dir
    )

    if not _has_built_index(dist_src):
        raise FileNotFoundError(
            f"Built v2 frontend bundle not found at {dist_src} (missing index.html). "
            "Run `npm run build` in v2/web first."
        )

    out_resolved = out_path.resolve()
    data_out = out_path / "data"
    site_replays_dir = data_out / "replays"
    assets_out = out_path / "assets"

    if _paths_overlap(site_replays_dir.resolve(), replays_src_dir.resolve()):
        raise ValueError(
            f"Export output replays directory ({site_replays_dir.resolve()}) overlaps with "
            f"source replays directory ({replays_src_dir.resolve()})."
        )
    if isinstance(dist_src, Path):
        dist_resolved = dist_src.resolve()
        if out_resolved == dist_resolved or _paths_overlap(assets_out.resolve(), dist_resolved):
            raise ValueError(
                f"Export output directory ({out_resolved}) overlaps with "
                f"web_dist directory ({dist_resolved})."
            )

    out_path.mkdir(parents=True, exist_ok=True)
    if assets_out.exists():
        shutil.rmtree(assets_out)
    _copy_traversable_tree(dist_src, out_path)

    if site_replays_dir.exists():
        shutil.rmtree(site_replays_dir)
    site_replays_dir.mkdir(parents=True, exist_ok=True)

    v2_core_games = None
    if official_manifest_games is not None:
        v2_core_games = official_manifest_games.get(resolved_suite_version)

    if db is None:
        official_lb = empty_v2_leaderboard(core_game_ids=v2_core_games)
        batches_raw: list[dict[str, Any]] = []
        runs_raw: list[dict[str, Any]] = []
        attempts_raw: list[dict[str, Any]] = []
    else:
        official_lb = db.query_v2_leaderboard(core_game_ids=v2_core_games)
        batches_raw = db.query_batches()
        runs_raw = db.query_all_runs()
        attempts_raw = db.query_attempts()

    # Drop superseded interrupted attempts when --resume reuses a run_id for a level.
    latest_attempt_idx: dict[tuple[str, str], int] = {}
    for idx, att in enumerate(attempts_raw):
        latest_attempt_idx[(str(att["run_id"]), str(att["level_id"]))] = idx
    attempts_raw = [
        att
        for idx, att in enumerate(attempts_raw)
        if latest_attempt_idx[(str(att["run_id"]), str(att["level_id"]))] == idx
    ]

    batches_out: list[dict[str, Any]] = []
    for b in batches_raw:
        batches_out.append(
            _sanitize_value(
                {
                    "batch_id": b["batch_id"],
                    "started_at": b["started_at"],
                    "finished_at": b.get("finished_at"),
                    "status": b["status"],
                    "suite_type": b["suite_type"],
                    "suite_id": b["suite_id"],
                    "games": _parse_json_field(b.get("games_json"), []),
                    "models": _parse_json_field(b.get("models_json"), []),
                    "ranking": _parse_json_field(b.get("ranking_json"), []),
                },
                strip_abs_paths=True,
            )
        )

    runs_out: list[dict[str, Any]] = []
    runs_by_id: dict[str, dict[str, Any]] = {}
    for r in runs_raw:
        run_entry = _sanitize_value(dict(r), strip_abs_paths=True)
        run_entry["is_complete"] = bool(r["is_complete"])
        run_entry["agent"] = agent_label_for_llm_type(r.get("llm_type"))
        run_entry["total_tokens"] = int(r["total_input_tokens"]) + int(
            r["total_output_tokens"]
        )
        runs_out.append(run_entry)
        runs_by_id[str(run_entry["run_id"])] = run_entry

    custom_runs = [r for r in runs_out if r.get("suite_type") == "custom"]
    custom_suites = _aggregate_v2_custom_suites(db, custom_runs)

    attempts_index: list[dict[str, Any]] = []
    for att in attempts_raw:
        attempt_id = str(att["attempt_id"])
        _validate_attempt_id(attempt_id)
        parent_run = runs_by_id.get(str(att["run_id"]), {})

        replay_src = replays_src_dir / f"{attempt_id}.json"
        if not replay_src.is_file() and att.get("replay_relpath"):
            candidate_name = Path(str(att["replay_relpath"])).name
            candidate_path = replays_src_dir / candidate_name
            if candidate_path.is_file():
                replay_src = candidate_path

        has_replay = bool(att.get("has_replay", True))
        replay_url: str | None = None
        if has_replay and replay_src.is_file():
            raw_replay = json.loads(replay_src.read_text(encoding="utf-8"))
            if isinstance(raw_replay, dict):
                sanitized_replay = _sanitize_replay_payload(raw_replay)
                _atomic_write_json(
                    site_replays_dir / f"{attempt_id}.json", sanitized_replay
                )
                replay_url = f"data/replays/{attempt_id}.json"

        raw_extra = _parse_json_field(att.get("extra_metrics_json"), {})
        sanitized_extra = (
            _sanitize_value(raw_extra, strip_abs_paths=True)
            if isinstance(raw_extra, dict)
            else {}
        )
        attempt_entry: dict[str, Any] = {
            "attempt_id": attempt_id,
            "run_id": att["run_id"],
            "batch_id": parent_run.get("batch_id", ""),
            "game_id": att["game_id"],
            "level_id": att["level_id"],
            "puzzle_hash": att["puzzle_hash"],
            "tier": att["tier"],
            "model": parent_run.get("model", ""),
            "thinking": parent_run.get("thinking", "none"),
            "llm_type": parent_run.get("llm_type", ""),
            "agent": agent_label_for_llm_type(parent_run.get("llm_type")),
            "suite_type": parent_run.get("suite_type", ""),
            "suite_id": parent_run.get("suite_id", ""),
            "suite_version": parent_run.get("suite_version", ""),
            "is_complete": bool(parent_run.get("is_complete", False)),
            "passed": bool(att["passed"]),
            "score": float(att["score"]),
            "terminal": att["terminal"],
            "steps": int(att["steps"]),
            "tool_calls": int(att["tool_calls"]),
            "chances_used": int(att["chances_used"]),
            "input_tokens": int(att["input_tokens"]),
            "cache_read_tokens": int(att["cache_read_tokens"]),
            "cache_creation_tokens": int(att["cache_creation_tokens"]),
            "output_tokens": int(att["output_tokens"]),
            "duration_ms": int(att["duration_ms"]),
            "truncated_turns": int(att["truncated_turns"]),
            "started_at": att["started_at"],
            "finished_at": att.get("finished_at"),
            "extra_metrics": sanitized_extra,
            "has_replay": has_replay,
            "replay_url": replay_url,
            "level_index": int(att.get("level_index", 1)),
            "ref_steps": int(att.get("ref_steps", 1)),
            "oae_efficiency": float(att.get("oae_efficiency", 0.0)),
            "reflection_calls": int(att.get("reflection_calls", 0)),
            "reset_count": int(att.get("reset_count", 0)),
            "seed": int(parent_run.get("seed", 0)),
        }
        attempts_index.append(attempt_entry)

    index_payload = _sanitize_value(
        {
            "schema_version": 1,
            "benchmark_version": 2,
            "generated_at": _utc_now_iso(),
            "active_suite_version": resolved_suite_version,
            "active_rules_version": resolved_rules_version,
            "games": _build_games_metadata(runs_out, attempts_raw),
            "official": official_lb,
            "official_groups": official_lb.get("groups", []),
            "custom": {
                "suites": custom_suites,
                "runs": custom_runs,
            },
            "batches": batches_out,
            "runs": runs_out,
            "attempts_index": attempts_index,
        },
        strip_abs_paths=True,
    )
    _atomic_write_json(data_out / "index.json", index_payload)
    return out_path


class _QuietHTTPRequestHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def start_static_server(
    site_dir: Path | str,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start a background stdlib ThreadingHTTPServer serving ``site_dir``."""
    site_path = Path(site_dir).resolve()
    if not site_path.is_dir():
        raise FileNotFoundError(
            f"Static site directory not found: {site_path}. "
            "Run `pgb leaderboard build` first."
        )
    handler = partial(_QuietHTTPRequestHandler, directory=str(site_path))
    server = ThreadingHTTPServer((host, port), handler)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever,
        name="pgb-static-server",
        daemon=True,
    )
    thread.start()
    return server, thread, f"http://{host}:{actual_port}/"


def serve_static_site(
    site_dir: Path | str,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Serve an exported static leaderboard directory over HTTP until Ctrl+C."""
    server, thread, url = start_static_server(site_dir, host=host, port=port)
    print(f"Serving static leaderboard at {url} (Ctrl+C to stop)", flush=True)
    try:
        while thread.is_alive():
            thread.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\nStopping static server...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
