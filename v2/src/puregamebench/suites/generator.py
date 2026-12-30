"""Atomic parallel puzzle suite generator for custom and official suites."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import secrets
import shutil
import tempfile
import time
from typing import Any, Literal

from puregamebench.core.protocol import (
    GamePlugin,
    PuzzleSpec,
    Tier,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import (
    SUITE_SCHEMA_VERSION,
    verify_puzzle_entry,
)
from puregamebench.v2.protocol import V2_LEVELS_PER_GAME, V2_TIER_LADDER

_WORKER_BUILTIN_REGISTRY: GameRegistry | None = None


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _get_worker_builtin_registry() -> GameRegistry:
    global _WORKER_BUILTIN_REGISTRY
    if _WORKER_BUILTIN_REGISTRY is None:
        _WORKER_BUILTIN_REGISTRY = GameRegistry().discover_builtins()
    return _WORKER_BUILTIN_REGISTRY


def _derive_task_seed(base_seed: int, game_id: str, tier: Tier, index: int) -> int:
    digest = hashlib.sha256(
        f"{base_seed}:{game_id}:{tier}:{index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _generate_and_verify_one(
    task: tuple[str, Tier, int, int, float, GamePlugin | None],
) -> tuple[str, Tier, int, PuzzleSpec, float]:
    game_id, tier, index, task_seed, per_puzzle_timeout_sec, plugin = task
    resolved_plugin = (
        plugin if plugin is not None else _get_worker_builtin_registry().get(game_id)
    )
    deadline_mono = time.monotonic() + per_puzzle_timeout_sec
    rng = random.Random(task_seed)

    puzzle = resolved_plugin.generate_puzzle(
        tier, rng, index, deadline_mono=deadline_mono
    )
    if time.monotonic() > deadline_mono:
        raise TimeoutError(
            f"[{game_id}:{tier}-{index:02d}] generation exceeded "
            f"per_puzzle_timeout_sec={per_puzzle_timeout_sec}."
        )

    errors, primary_val = verify_puzzle_entry(resolved_plugin, puzzle)
    if errors or primary_val is None:
        raise ValueError("; ".join(errors) or f"[{game_id}:{puzzle.id}] verification failed.")

    return game_id, tier, index, puzzle, primary_val


def _is_pickleable_plugin(plugin: GamePlugin) -> bool:
    cls = type(plugin)
    if cls.__module__ == "__main__" or "<locals>" in cls.__qualname__:
        return False
    try:
        pickle.loads(pickle.dumps(plugin))
    except Exception:
        return False
    return True


def _write_json_fsync(path: Path, payload: dict[str, Any]) -> bytes:
    raw_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with open(path, "wb") as f:
        f.write(raw_bytes)
        f.flush()
        os.fsync(f.fileno())
    return raw_bytes


def _puzzle_to_dict(puzzle: PuzzleSpec) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": puzzle.id,
        "game_id": puzzle.game_id,
        "tier": puzzle.tier,
        "seed": puzzle.seed,
        "difficulty_metrics": puzzle.difficulty_metrics,
        "payload": puzzle.payload,
        "witness": puzzle.witness,
        "puzzle_hash": puzzle.puzzle_hash,
    }
    if puzzle.legacy_id is not None:
        data["legacy_id"] = puzzle.legacy_id
    return data


def _load_existing_manifest_games(
    target_dir: Path,
    suite_type: Literal["custom", "official"],
    regenerating_games: set[str],
) -> dict[str, dict[str, Any]]:
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    if not manifest_path.is_file():
        raise ValueError(f"Existing manifest.json at {manifest_path} is not a file.")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid existing manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("games"), dict):
        raise ValueError(
            f"Invalid existing manifest.json structure at {manifest_path}: missing 'games' mapping."
        )
    existing_suite_type = data.get("suite_type")
    if existing_suite_type != suite_type:
        raise ValueError(
            f"Existing manifest.json suite_type mismatch at {manifest_path}: "
            f"expected {suite_type!r}, got {existing_suite_type!r}."
        )

    preserved: dict[str, dict[str, Any]] = {}
    for gid, entry in data["games"].items():
        if not isinstance(gid, str) or not gid or not isinstance(entry, dict):
            raise ValueError(
                f"Invalid game entry {gid!r} in existing manifest.json at {manifest_path}."
            )
        rel_file = entry.get("file") or f"{gid}.json"
        if not isinstance(rel_file, str) or not rel_file:
            raise ValueError(
                f"Invalid file path for {gid!r} in existing manifest.json at {manifest_path}."
            )
        if gid not in regenerating_games and not (target_dir / rel_file).is_file():
            raise ValueError(
                f"Existing manifest.json references missing file {rel_file!r} for game {gid!r}."
            )
        preserved[gid] = dict(entry)
    return preserved


def _restore_file(backup_file: Path, dest_file: Path) -> None:
    try:
        os.replace(backup_file, dest_file)
    except OSError:
        shutil.copy2(backup_file, dest_file)


def _promote_staged_files(
    staging_dir: Path,
    target_dir: Path,
    files_to_promote: list[str],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(
        tempfile.mkdtemp(prefix=f".{target_dir.name}-backup-", dir=target_dir.parent)
    )
    existed_before: set[str] = set()
    promoted: list[str] = []

    try:
        for fname in files_to_promote:
            existing = target_dir / fname
            if existing.is_file():
                shutil.copy2(existing, backup_dir / fname)
                existed_before.add(fname)

        for fname in files_to_promote:
            os.replace(staging_dir / fname, target_dir / fname)
            promoted.append(fname)
    except Exception:
        for fname in reversed(promoted):
            dest = target_dir / fname
            if fname in existed_before:
                _restore_file(backup_dir / fname, dest)
            elif dest.exists():
                dest.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def generate_suite(
    registry: GameRegistry,
    target_dir: Path,
    suite_type: Literal["custom", "official"],
    games: list[str],
    per_game: int = V2_LEVELS_PER_GAME,
    seed: int | None = None,
    suite_version: str = "custom",
    per_puzzle_timeout_sec: float = 30.0,
    max_workers: int | None = None,
    allow_official_overwrite: bool = False,
) -> Path:
    """Generate and verify hard-tier puzzles in parallel, staging before atomic promotion."""
    if suite_type not in ("custom", "official"):
        raise ValueError(f"Unsupported suite_type: {suite_type!r}")
    if suite_type == "official" and not allow_official_overwrite:
        raise PermissionError(
            "Refusing to generate or overwrite official suite without allow_official_overwrite=True."
        )
    if not games:
        raise ValueError("games must be a non-empty list.")
    if len(set(games)) != len(games):
        raise ValueError("games must not contain duplicate game IDs.")
    if per_game < 1:
        raise ValueError("per_game must be >= 1.")
    if per_puzzle_timeout_sec <= 0:
        raise ValueError("per_puzzle_timeout_sec must be > 0.")
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be >= 1.")

    target_path = Path(target_dir)
    plugins = {gid: registry.get(gid) for gid in games}
    existing_manifest_games = _load_existing_manifest_games(
        target_path, suite_type, set(games)
    )
    builtin_registry = _get_worker_builtin_registry()

    generated_at = _utc_now_iso()
    if suite_type == "official":
        suite_id = suite_version
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suite_id = f"custom-{stamp}-{secrets.token_hex(4)}"

    base_seed = seed if seed is not None else secrets.randbits(64)

    tasks: list[tuple[str, Tier, int, int, float, GamePlugin | None]] = []
    use_process_pool = True
    for gid in games:
        plugin = plugins[gid]
        is_builtin = (
            gid in builtin_registry
            and type(builtin_registry.get(gid)) is type(plugin)
        )
        worker_plugin: GamePlugin | None
        if is_builtin:
            worker_plugin = None
        elif _is_pickleable_plugin(plugin):
            worker_plugin = plugin
        else:
            worker_plugin = plugin
            use_process_pool = False

        tier_index_counts: dict[Tier, int] = {"easy": 0, "medium": 0, "hard": 0}
        for pos in range(per_game):
            tier = V2_TIER_LADDER[pos % len(V2_TIER_LADDER)]
            tier_index_counts[tier] += 1
            index = tier_index_counts[tier]
            task_seed = _derive_task_seed(base_seed, gid, tier, index)
            tasks.append(
                (gid, tier, index, task_seed, per_puzzle_timeout_sec, worker_plugin)
            )

    requested_workers = (
        max_workers
        if max_workers is not None
        else min(os.cpu_count() or 1, len(tasks))
    )
    workers = max(1, min(requested_workers, len(tasks)))

    results: list[tuple[str, Tier, int, PuzzleSpec, float]] = []
    if workers == 1 or len(tasks) == 1 or (not use_process_pool and max_workers is None):
        for task in tasks:
            results.append(_generate_and_verify_one(task))
    else:
        pool_cls = ProcessPoolExecutor if use_process_pool else ThreadPoolExecutor
        with pool_cls(max_workers=workers) as executor:
            futures = [executor.submit(_generate_and_verify_one, task) for task in tasks]
            try:
                for fut in as_completed(futures):
                    results.append(fut.result())
            except Exception:
                for fut in futures:
                    fut.cancel()
                raise

    puzzles_by_game: dict[str, list[PuzzleSpec]] = {gid: [] for gid in games}
    seen_ids_by_game: dict[str, set[str]] = {gid: set() for gid in games}

    for gid, _, _, puzzle, primary_val in results:
        if puzzle.id in seen_ids_by_game[gid]:
            raise ValueError(f"[{gid}:{puzzle.id}] Duplicate generated puzzle id.")
        seen_ids_by_game[gid].add(puzzle.id)
        puzzles_by_game[gid].append(puzzle)

    tier_rank = {tier: idx for idx, tier in enumerate(V2_TIER_LADDER)}
    for gid in games:
        puzzles_by_game[gid].sort(
            key=lambda p: (tier_rank.get(p.tier, len(V2_TIER_LADDER)), float(p.difficulty_metrics["primary"]), p.id)
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{target_path.name}-staging-", dir=target_path.parent)
    )

    try:
        manifest_games = dict(existing_manifest_games)
        files_to_promote: list[str] = []

        for gid in games:
            plugin = plugins[gid]
            game_puzzles = puzzles_by_game[gid]
            file_name = f"{gid}.json"
            envelope = {
                "schema_version": SUITE_SCHEMA_VERSION,
                "game_id": gid,
                "rules_version": plugin.meta.rules_version,
                "suite_type": suite_type,
                "suite_id": suite_id,
                "generated_at": generated_at,
                "puzzles": [_puzzle_to_dict(p) for p in game_puzzles],
            }
            raw_bytes = _write_json_fsync(staging_dir / file_name, envelope)
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            tier_counts: dict[str, int] = {}
            for p in game_puzzles:
                tier_counts[p.tier] = tier_counts.get(p.tier, 0) + 1
            manifest_games[gid] = {
                "file": file_name,
                "file_hash": file_hash,
                "rules_version": plugin.meta.rules_version,
                "puzzle_count": len(game_puzzles),
                "counts_by_tier": tier_counts,
            }
            files_to_promote.append(file_name)

        manifest_payload = {
            "schema_version": SUITE_SCHEMA_VERSION,
            "suite_type": suite_type,
            "suite_id": suite_id,
            "suite_version": suite_version,
            "generated_at": generated_at,
            "games": dict(sorted(manifest_games.items())),
        }
        _write_json_fsync(staging_dir / "manifest.json", manifest_payload)
        files_to_promote.append("manifest.json")

        _promote_staged_files(staging_dir, target_path, files_to_promote)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    return target_path
