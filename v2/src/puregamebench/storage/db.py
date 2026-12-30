"""SQLite WAL persistence layer with a single dedicated writer thread."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
import fnmatch
import gzip
import json
import math
import os
from pathlib import Path
import queue
import sqlite3
import statistics
from tempfile import NamedTemporaryFile
import threading
from typing import Any, Literal, overload

from puregamebench.core.protocol import (
    GAME_PROMPT_CODES,
    OPT_IN_ONLY_GAMES,
    TerminalReason,
)
from puregamebench.v2.protocol import (
    V2_COMPLETE_STOP_REASONS,
    V2_RULES_VERSION,
    V2_SUITE_VERSION,
    EpisodeCheckpoint,
    EpisodeResult,
    V2LevelAttemptRecord,
    V2PersistenceSink,
)

SCHEMA_VERSION = 2

LLM_TYPE_CLAUDE_CODE = "claude_code_cli"
LLM_TYPE_CODEX = "codex_cli"


def agent_label_for_llm_type(llm_type: str | None) -> str:
    """Map a run's ``llm_type`` to its leaderboard Agent label (PGB / Claude / Codex)."""
    val = (llm_type or "").strip().lower()
    if val == LLM_TYPE_CLAUDE_CODE:
        return "Claude"
    if val == LLM_TYPE_CODEX:
        return "Codex"
    return "PGB"


def _representative_llm_type(group_runs: Sequence[Mapping[str, Any]]) -> str:
    """Return the representative ``llm_type`` for a grouped agent cohort (newest non-empty)."""
    if not group_runs:
        return ""
    newest = max(
        group_runs,
        key=lambda r: (str(r.get("finished_at") or ""), str(r.get("started_at") or "")),
    )
    return str(
        newest.get("llm_type")
        or next((r.get("llm_type") for r in group_runs if r.get("llm_type")), "")
        or ""
    )

_NON_RESUMABLE_TERMINALS = frozenset({"api_error", "interrupted"})
_RENAMED_MODEL_PRICES_SQL = """
CREATE TABLE IF NOT EXISTS renamed_model_prices (
    model TEXT PRIMARY KEY NOT NULL,
    input_price_per_1m REAL NOT NULL,
    output_price_per_1m REAL NOT NULL
);
"""

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    suite_type TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    games_json TEXT NOT NULL,
    models_json TEXT NOT NULL,
    ranking_json TEXT,
    cli_args_json TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES batches(batch_id),
    game_id TEXT NOT NULL,
    model TEXT NOT NULL,
    llm_type TEXT NOT NULL,
    thinking TEXT NOT NULL,
    suite_type TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    suite_version TEXT NOT NULL,
    rules_version TEXT NOT NULL,
    game_file_hash TEXT NOT NULL,
    suite_manifest_hash TEXT NOT NULL,
    is_complete INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    passed_count INTEGER NOT NULL DEFAULT 0,
    total_count INTEGER NOT NULL DEFAULT 0,
    weighted_score REAL NOT NULL DEFAULT 0,
    max_weighted_score REAL NOT NULL DEFAULT 0,
    total_input_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
    total_output_tokens INTEGER NOT NULL DEFAULT 0,
    total_duration_ms INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 0,
    truncated_levels INTEGER NOT NULL DEFAULT 0,
    benchmark_version INTEGER NOT NULL DEFAULT 2,
    seed INTEGER NOT NULL DEFAULT 0,
    oae_score REAL NOT NULL DEFAULT 0,
    reflection_calls INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT,
    episode_state_json TEXT
);

CREATE TABLE IF NOT EXISTS level_attempts (
    attempt_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    game_id TEXT NOT NULL,
    level_id TEXT NOT NULL,
    puzzle_hash TEXT NOT NULL,
    tier TEXT NOT NULL,
    passed INTEGER NOT NULL DEFAULT 0,
    score REAL NOT NULL DEFAULT 0,
    terminal TEXT NOT NULL,
    steps INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    chances_used INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    truncated_turns INTEGER NOT NULL DEFAULT 0,
    replay_relpath TEXT,
    raw_log_relpath TEXT,
    extra_metrics_json TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    has_replay INTEGER NOT NULL DEFAULT 1,
    level_index INTEGER NOT NULL DEFAULT 1,
    ref_steps INTEGER NOT NULL DEFAULT 1,
    oae_efficiency REAL NOT NULL DEFAULT 0,
    reflection_calls INTEGER NOT NULL DEFAULT 0,
    reset_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_leaderboard
    ON runs(suite_type, suite_version, rules_version, is_complete, model, thinking, game_id);
CREATE INDEX IF NOT EXISTS idx_runs_batch
    ON runs(batch_id);
CREATE INDEX IF NOT EXISTS idx_attempts_run
    ON level_attempts(run_id);
CREATE INDEX IF NOT EXISTS idx_attempts_lookup
    ON level_attempts(game_id, level_id, puzzle_hash);
""" + _RENAMED_MODEL_PRICES_SQL



def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _to_json_str(value: Any, json_override: str | None, default: str | None) -> str | None:
    if json_override is not None:
        return json_override
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _row_to_run_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["is_complete"] = bool(d["is_complete"])
    return d


def _row_to_attempt_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["passed"] = bool(d["passed"])
    if "has_replay" in d:
        d["has_replay"] = bool(d["has_replay"])
    return d


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _select_resume_batch_id(
    group_runs: Sequence[Mapping[str, Any]],
    required_games: set[str],
    batches_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> str | None:
    """Pick the best resumable batch_id for a partial-coverage leaderboard entry."""
    runs_by_batch: dict[str, list[Mapping[str, Any]]] = {}
    for run in group_runs:
        bid = str(run.get("batch_id") or "").strip()
        if not bid:
            continue
        if batches_by_id is not None and bid not in batches_by_id:
            continue
        runs_by_batch.setdefault(bid, []).append(run)

    if not runs_by_batch:
        return None

    all_completed_games = {str(r.get("game_id") or "") for r in group_runs}
    missing_overall = required_games - all_completed_games

    def _batch_rank_key(bid: str) -> tuple[Any, ...]:
        runs = runs_by_batch[bid]
        batch = batches_by_id.get(bid) if batches_by_id is not None else None
        batch_games: set[str] = set()
        if batch is not None:
            raw_games = batch.get("games_json")
            if isinstance(raw_games, str) and raw_games.strip():
                try:
                    parsed = json.loads(raw_games)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    batch_games = {str(g) for g in parsed if isinstance(g, str) and g}
        effective_targets = batch_games if batch_games else set(required_games)
        completed_in_batch = {str(r.get("game_id") or "") for r in runs}
        covered_required = effective_targets & required_games
        missing_covered = len(effective_targets & missing_overall)
        remaining_in_batch = len(covered_required - completed_in_batch)
        latest_run_ts = max(
            (str(r.get("finished_at") or ""), str(r.get("started_at") or ""))
            for r in runs
        )
        batch_started_at = str(batch.get("started_at") or "") if batch is not None else ""
        return (
            missing_covered,
            -remaining_in_batch,
            latest_run_ts,
            batch_started_at,
            bid,
        )

    return max(runs_by_batch, key=_batch_rank_key)


def _rank_leaderboard_entries(entries: list[dict[str, Any]], *, by_coverage: bool = False) -> None:
    """Sort in place and assign competition ranks (partial lists rank more games first)."""

    def _score_key(e: dict[str, Any]) -> tuple[Any, ...]:
        base = (
            -round(float(e["weighted_score"]), 9),
            e["total_tokens"],
            e["total_duration_ms"],
            e["total_steps"],
        )
        return ((-e["games_completed"],) + base) if by_coverage else base

    entries.sort(
        key=lambda e: (*_score_key(e), e["model"], e["thinking"], e.get("agent", "PGB"))
    )

    prev_key: tuple[Any, ...] | None = None
    prev_rank = 0
    for idx, entry in enumerate(entries, start=1):
        score_key = _score_key(entry)
        if score_key == prev_key:
            entry["rank"] = prev_rank
        else:
            entry["rank"] = idx
            prev_rank = idx
            prev_key = score_key


def _summarize_v2_game_seeds(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate deduplicated same-batch seed runs for one (model, thinking, agent, game)."""
    ordered = sorted(seed_runs, key=lambda r: int(r.get("seed", 0)))
    n = len(ordered)
    scores_by_seed = {int(r.get("seed", 0)): float(r.get("oae_score", 0.0)) for r in ordered}
    scores = list(scores_by_seed.values())
    mean_oae = sum(scores) / n
    std_oae = statistics.stdev(scores) if n > 1 else None
    passed_mean = sum(int(r["passed_count"]) for r in ordered) / n
    total_mean = sum(int(r["total_count"]) for r in ordered) / n
    refl_mean = sum(int(r.get("reflection_calls", 0)) for r in ordered) / n
    steps_mean = sum(int(r["total_steps"]) for r in ordered) / n
    in_mean = sum(int(r["total_input_tokens"]) for r in ordered) / n
    cr_mean = sum(int(r["cache_read_tokens"]) for r in ordered) / n
    cc_mean = sum(int(r["cache_creation_tokens"]) for r in ordered) / n
    out_mean = sum(int(r["total_output_tokens"]) for r in ordered) / n
    dur_mean = sum(int(r["total_duration_ms"]) for r in ordered) / n
    trunc_mean = sum(int(r["truncated_levels"]) for r in ordered) / n
    newest = max(
        ordered,
        key=lambda r: (str(r.get("finished_at") or ""), str(r.get("started_at") or "")),
    )
    run_summary = dict(newest)
    run_summary["oae_score"] = round(mean_oae, 4)
    run_summary["weighted_score"] = round(mean_oae, 4)
    run_summary["max_weighted_score"] = 100.0
    run_summary["oae_std"] = round(std_oae, 4) if std_oae is not None else None
    run_summary["seeds_count"] = n
    run_summary["passed_count"] = round(passed_mean, 4)
    run_summary["total_count"] = round(total_mean, 4)
    run_summary["reflection_calls"] = int(round(refl_mean))
    run_summary["total_steps"] = int(round(steps_mean))
    run_summary["total_input_tokens"] = int(round(in_mean))
    run_summary["cache_read_tokens"] = int(round(cr_mean))
    run_summary["cache_creation_tokens"] = int(round(cc_mean))
    run_summary["total_output_tokens"] = int(round(out_mean))
    run_summary["total_tokens"] = int(round(in_mean)) + int(round(out_mean))
    run_summary["total_duration_ms"] = int(round(dur_mean))
    run_summary["truncated_levels"] = int(round(trunc_mean))
    return {
        "game_id": str(newest["game_id"]),
        "rep_run": newest,
        "run_summary": run_summary,
        "batch_ids": [str(newest["batch_id"])],
        "scores_by_seed": scores_by_seed,
        "oae_score": mean_oae,
        "oae_std": std_oae,
        "seeds_count": n,
        "passed_count": passed_mean,
        "total_count": total_mean,
        "reflection_calls": refl_mean,
        "total_steps": steps_mean,
        "total_input_tokens": in_mean,
        "cache_read_tokens": cr_mean,
        "cache_creation_tokens": cc_mean,
        "total_output_tokens": out_mean,
        "total_duration_ms": dur_mean,
        "truncated_levels": trunc_mean,
    }


def _build_v2_entries(
    grouped: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    *,
    required_games: set[str] | None = None,
    batches_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    split_partial: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    for (model, thinking, agent), game_aggs in grouped.items():
        g_count = len(game_aggs)
        mean_oae = round(sum(g["oae_score"] for g in game_aggs) / g_count, 4)
        seeds_count = min(int(g["seeds_count"]) for g in game_aggs)
        oae_std: float | None
        if seeds_count < 2:
            oae_std = None
        else:
            common_seeds = sorted(
                set.intersection(*(set(g["scores_by_seed"]) for g in game_aggs))
            )
            if len(common_seeds) >= 2:
                portfolio = [
                    sum(g["scores_by_seed"][s] for g in game_aggs) / g_count
                    for s in common_seeds
                ]
                oae_std = round(statistics.stdev(portfolio), 4)
            else:
                # Fallback when game batches have disjoint seed sets.
                var_sum = sum((g["oae_std"] or 0.0) ** 2 for g in game_aggs)
                oae_std = round(math.sqrt(var_sum) / g_count, 4)

        passed_count = round(sum(g["passed_count"] for g in game_aggs), 4)
        total_count = round(sum(g["total_count"] for g in game_aggs), 4)
        total_in = int(round(sum(g["total_input_tokens"] for g in game_aggs)))
        cache_read = int(round(sum(g["cache_read_tokens"] for g in game_aggs)))
        cache_create = int(round(sum(g["cache_creation_tokens"] for g in game_aggs)))
        total_out = int(round(sum(g["total_output_tokens"] for g in game_aggs)))
        entries.append(
            {
                "model": model,
                "thinking": thinking,
                "agent": agent,
                "llm_type": _representative_llm_type([g["rep_run"] for g in game_aggs]),
                "games_completed": g_count,
                "game_ids": sorted(g["game_id"] for g in game_aggs),
                "batch_ids": sorted({b for g in game_aggs for b in g["batch_ids"]}),
                "passed_count": passed_count,
                "total_count": total_count,
                "pass_rate": (passed_count / total_count) if total_count > 0 else 0.0,
                "weighted_score": mean_oae,
                "max_weighted_score": 100.0,
                "oae_score": mean_oae,
                "oae_std": oae_std,
                "seeds_count": seeds_count,
                "reflection_calls": int(round(sum(g["reflection_calls"] for g in game_aggs))),
                "total_input_tokens": total_in,
                "cache_read_tokens": cache_read,
                "cache_creation_tokens": cache_create,
                "total_output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "total_duration_ms": int(round(sum(g["total_duration_ms"] for g in game_aggs))),
                "total_steps": int(round(sum(g["total_steps"] for g in game_aggs))),
                "truncated_levels": int(round(sum(g["truncated_levels"] for g in game_aggs))),
                "games": {g["game_id"]: g["run_summary"] for g in game_aggs},
            }
        )

    if not split_partial or required_games is None:
        _rank_leaderboard_entries(entries, by_coverage=True)
        return entries, []

    full_entries = [e for e in entries if required_games.issubset(e["game_ids"])]
    partial_entries = [e for e in entries if not required_games.issubset(e["game_ids"])]
    for entry in partial_entries:
        entry["resume_batch_id"] = _select_resume_batch_id(
            list(entry["games"].values()),
            required_games,
            batches_by_id,
        )
    _rank_leaderboard_entries(full_entries)
    _rank_leaderboard_entries(partial_entries, by_coverage=True)
    return full_entries, partial_entries


def _aggregate_v2_cohort(
    bucket_runs: list[dict[str, Any]],
    *,
    suite_ver: str,
    rules_ver: str,
    manifest_hash: str,
    core_ids: list[str],
    opt_in_ids: list[str],
    batches_by_id: Mapping[str, Mapping[str, Any]],
    split_partial: bool = True,
    allow_any_game: bool = False,
) -> dict[str, Any]:
    """Aggregate one v2 cohort using latest matching batch per (model, thinking, agent, game)."""
    core_set = set(core_ids)
    opt_in_set = set(opt_in_ids)
    latest_batch_by_key: dict[tuple[str, str, str, str], str] = {}
    selected_seed_runs: dict[tuple[str, str, str, str], dict[int, dict[str, Any]]] = {}
    target_hashes: dict[str, str] = {}

    # bucket_runs arrives newest-first.
    for run in bucket_runs:
        gid = str(run["game_id"])
        if not allow_any_game and gid not in core_set and gid not in opt_in_set:
            continue
        if gid not in target_hashes and run.get("game_file_hash"):
            target_hashes[gid] = str(run["game_file_hash"])
        agent = agent_label_for_llm_type(run.get("llm_type"))
        key = (str(run["model"]), str(run["thinking"]), agent, gid)
        batch_id = str(run["batch_id"])
        if key not in latest_batch_by_key:
            latest_batch_by_key[key] = batch_id
        if batch_id != latest_batch_by_key[key]:
            continue
        seed = int(run.get("seed", 0))
        by_seed = selected_seed_runs.setdefault(key, {})
        if seed not in by_seed:
            by_seed[seed] = run

    core_grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    opt_in_grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    per_game_runs: list[dict[str, Any]] = []
    for key in sorted(selected_seed_runs):
        model, thinking, agent, gid = key
        seed_runs = [selected_seed_runs[key][s] for s in sorted(selected_seed_runs[key])]
        per_game_runs.extend(seed_runs)
        agg = _summarize_v2_game_seeds(seed_runs)
        if allow_any_game or gid in core_set:
            core_grouped.setdefault((model, thinking, agent), []).append(agg)
        elif gid in opt_in_set:
            opt_in_grouped.setdefault((model, thinking, agent), []).append(agg)

    effective_core_ids = (
        sorted({str(r["game_id"]) for r in per_game_runs})
        if allow_any_game and not core_ids
        else list(core_ids)
    )
    full_entries, partial_entries = _build_v2_entries(
        core_grouped,
        required_games=set(effective_core_ids) if split_partial else None,
        batches_by_id=batches_by_id,
        split_partial=split_partial,
    )
    opt_in_entries, _ = _build_v2_entries(opt_in_grouped, split_partial=False)

    return {
        "benchmark_version": 2,
        "suite_version": suite_ver,
        "suite_versions": [suite_ver],
        "rules_version": rules_ver,
        "suite_manifest_hash": manifest_hash,
        "game_file_hashes": dict(sorted(target_hashes.items())),
        "required_game_ids": effective_core_ids,
        "opt_in_game_ids": list(opt_in_ids),
        "per_game_runs": per_game_runs,
        "leaderboard": full_entries,
        "partial_leaderboard": partial_entries,
        "opt_in_leaderboard": opt_in_entries,
    }


def _rename_model_entries(raw: str | None, old: str, new: str) -> str | None:
    entries = json.loads(raw) if raw else None
    if not isinstance(entries, list):
        return raw

    changed = False
    for index, entry in enumerate(entries):
        name = entry.get("model") if isinstance(entry, dict) else entry
        if name == new:
            raise ValueError(f"Model already exists: {new!r}")
        if name == old:
            if isinstance(entry, dict):
                entry["model"] = new
            else:
                entries[index] = new
            changed = True
    return json.dumps(entries, ensure_ascii=False) if changed else raw


def _extract_model_names(raw: str | None) -> set[str]:
    entries = json.loads(raw) if raw else None
    if not isinstance(entries, list):
        return set()
    names: set[str] = set()
    for entry in entries:
        name = entry.get("model") if isinstance(entry, dict) else entry
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _resolve_rename_source(old: str, existing_models: set[str]) -> str:
    if old in existing_models:
        return old
    if any(ch in old for ch in "*?["):
        matches = sorted(m for m in existing_models if fnmatch.fnmatchcase(m, old))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Multiple models match {old!r}: {', '.join(matches)}"
            )
    raise ValueError(f"Model not found: {old!r}")


def rename_model(
    db_path: Path,
    old: str,
    new: str,
    *,
    price: tuple[float, float] | None = None,
    price_map: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[str, int]:
    """Rename a model (exact name or unique glob pattern) throughout an existing database."""
    if not old.strip() or not new.strip() or old == new:
        raise ValueError("The old and new model names must be non-empty and different.")

    uri = f"{db_path.resolve().as_uri()}?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        batches = conn.execute(
            "SELECT batch_id, models_json, ranking_json FROM batches"
        ).fetchall()
        existing_models = {
            row[0]
            for row in conn.execute("SELECT DISTINCT model FROM runs").fetchall()
            if isinstance(row[0], str) and row[0]
        }
        for _, models, ranking in batches:
            existing_models.update(_extract_model_names(models))
            existing_models.update(_extract_model_names(ranking))

        resolved_old = _resolve_rename_source(old, existing_models)
        if resolved_old == new:
            raise ValueError(
                "The old and new model names must be non-empty and different."
            )
        if conn.execute("SELECT 1 FROM runs WHERE model = ? LIMIT 1", (new,)).fetchone():
            raise ValueError(f"Model already exists: {new!r}")
        run_count = conn.execute(
            "UPDATE runs SET model = ? WHERE model = ?", (new, resolved_old)
        ).rowcount

        batch_count = 0
        for batch_id, models, ranking in batches:
            updated_models = _rename_model_entries(models, resolved_old, new)
            updated_ranking = _rename_model_entries(ranking, resolved_old, new)
            if (updated_models, updated_ranking) != (models, ranking):
                conn.execute(
                    "UPDATE batches SET models_json = ?, ranking_json = ? WHERE batch_id = ?",
                    (updated_models, updated_ranking, batch_id),
                )
                batch_count += 1
        if not (run_count or batch_count):
            raise ValueError(f"Model not found: {old!r}")

        conn.execute(_RENAMED_MODEL_PRICES_SQL)
        moved_price = conn.execute(
            "UPDATE renamed_model_prices SET model = ? WHERE model = ?",
            (new, resolved_old),
        ).rowcount
        resolved_price = (
            price
            if price is not None
            else (price_map.get(resolved_old) if price_map is not None else None)
        )
        if not moved_price and resolved_price is not None:
            conn.execute(
                "INSERT INTO renamed_model_prices VALUES (?, ?, ?)",
                (new, *resolved_price),
            )
    return resolved_old, run_count


def check_resume_suite_mismatch(
    db: BenchmarkDB, batch_id: str, batch_row: Mapping[str, Any], suite: Any
) -> str | None:
    """Return a reason string if the reloaded suite differs from the batch's recorded suite.

    For official suites, an opt-in-only suite bump (e.g. v1.2 -> v1.3) is compatible as
    long as every recorded run's game still exists with an identical ``game_file_hash``.
    """
    recorded_type = str(batch_row.get("suite_type") or "")
    if recorded_type and suite.suite_type and recorded_type != suite.suite_type:
        return f"suite_type changed ({recorded_type!r} -> {suite.suite_type!r})"

    runs = db.query_all_runs(batch_id=batch_id)
    is_official = recorded_type == "official" and suite.suite_type == "official"
    recorded_id = str(batch_row.get("suite_id") or "")
    suite_id_changed = bool(recorded_id and recorded_id != suite.suite_id)

    if suite_id_changed and not is_official:
        return f"suite_id changed ({recorded_id!r} -> {suite.suite_id!r})"

    for run in runs:
        gid = str(run.get("game_id") or "")
        recorded_file = str(run.get("game_file_hash") or "")
        current_file = str(suite.game_file_hashes.get(gid) or "")
        same_official_file = bool(
            is_official and recorded_file and current_file and recorded_file == current_file
        )
        recorded_manifest = str(run.get("suite_manifest_hash") or "")
        if (
            not suite_id_changed
            and recorded_manifest
            and suite.manifest_hash
            and recorded_manifest != suite.manifest_hash
            and not same_official_file
        ):
            return f"suite manifest hash changed for game {gid!r}"
        if recorded_file and current_file and recorded_file != current_file:
            return f"suite file hash changed for game {gid!r}"
        if is_official and suite_id_changed:
            if not current_file:
                return f"game {gid!r} is missing from reloaded suite {suite.suite_id!r}"
            if not recorded_file:
                return f"suite_id changed ({recorded_id!r} -> {suite.suite_id!r})"

    if is_official and suite_id_changed and not runs:
        raw_games = batch_row.get("games_json")
        planned: list[str] = []
        if isinstance(raw_games, str) and raw_games.strip():
            try:
                parsed = json.loads(raw_games)
                if isinstance(parsed, list):
                    planned = [str(g) for g in parsed if isinstance(g, str) and g]
            except json.JSONDecodeError:
                planned = []
        if not planned or any(g not in suite.game_file_hashes for g in planned):
            return f"suite_id changed ({recorded_id!r} -> {suite.suite_id!r})"

    return None


def backup_database(db_path: Path, output: Path) -> None:
    """Write a gzip-compressed SQLite SQL dump from one read snapshot."""
    if not output.name.endswith(".sql.gz"):
        raise ValueError("Backup output must end in .sql.gz.")

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=output.parent, delete=False)
        temp_path = Path(temporary.name)
        try:
            with temporary:
                conn.execute("BEGIN")
                with gzip.GzipFile(filename="", fileobj=temporary, mode="wb") as dump:
                    for statement in conn.iterdump():
                        dump.write(f"{statement}\n".encode("utf-8"))
                temporary.flush()
                os.fsync(temporary.fileno())
            # Publish the completed dump atomically and fail if the destination exists.
            output.hardlink_to(temp_path)
        finally:
            temp_path.unlink()


def resolve_v2_game_rosters(
    *,
    suite_type: str = "official",
    core_game_ids: Iterable[str] | None = None,
    opt_in_game_ids: Iterable[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(core_ids, opt_in_ids)`` for a v2 official or custom leaderboard query."""
    is_official = suite_type == "official"
    if opt_in_game_ids is not None:
        opt_in_ids = sorted(set(opt_in_game_ids))
    elif is_official:
        opt_in_ids = sorted(OPT_IN_ONLY_GAMES)
    else:
        opt_in_ids = []
    opt_in_set = set(opt_in_ids)
    if core_game_ids is not None:
        core_ids = sorted(set(core_game_ids) - opt_in_set)
    elif is_official:
        core_ids = sorted(set(GAME_PROMPT_CODES) - opt_in_set)
    else:
        core_ids = []
    return core_ids, opt_in_ids


def empty_v2_leaderboard(
    *,
    suite_version: str | None = None,
    rules_version: str = V2_RULES_VERSION,
    suite_manifest_hash: str | None = None,
    game_file_hashes: Mapping[str, str] | None = None,
    core_game_ids: Iterable[str] | None = None,
    opt_in_game_ids: Iterable[str] | None = None,
    suite_type: str = "official",
) -> dict[str, Any]:
    """Return the canonical empty v2 leaderboard payload (shared by empty/missing DB export)."""
    core_ids, opt_in_ids = resolve_v2_game_rosters(
        suite_type=suite_type,
        core_game_ids=core_game_ids,
        opt_in_game_ids=opt_in_game_ids,
    )
    return {
        "benchmark_version": 2,
        "suite_version": suite_version,
        "rules_version": rules_version,
        "suite_manifest_hash": suite_manifest_hash or "",
        "game_file_hashes": dict(sorted(game_file_hashes.items()))
        if game_file_hashes
        else {},
        "required_game_ids": list(core_ids),
        "opt_in_game_ids": list(opt_in_ids),
        "per_game_runs": [],
        "leaderboard": [],
        "partial_leaderboard": [],
        "opt_in_leaderboard": [],
        "groups": [],
    }


class BenchmarkDB:
    """Thread-safe SQLite WAL store serialized through a single writer thread."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._benchmark_ver = 2
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._expected_counts: dict[str, int] = {}
        self._error_lock = threading.Lock()
        self._pending_errors: list[BaseException] = []
        self._closed = False
        self._state_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._writer = threading.Thread(
            target=self._writer_loop,
            name="pgb-sqlite-writer",
            daemon=True,
        )
        self._writer.start()
        self._ready_event.wait()
        if self._init_error is not None:
            self._closed = True
            self._writer.join(timeout=5.0)
            raise self._init_error

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def benchmark_ver(self) -> int:
        return self._benchmark_ver

    def _writer_loop(self) -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self._db_path, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.executescript(_SCHEMA_SQL)
            with conn:
                row = conn.execute("SELECT MAX(version) FROM schema_meta;").fetchone()
                current_ver = int(row[0]) if row is not None and row[0] is not None else 0
                if current_ver < SCHEMA_VERSION:
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_meta (version, created_at) VALUES (?, ?);",
                        (SCHEMA_VERSION, _utc_now_iso()),
                    )
        except BaseException as exc:
            self._init_error = exc
            self._ready_event.set()
            if conn is not None:
                conn.close()
            return
        self._ready_event.set()

        try:
            while True:
                item = self._queue.get()
                kind = item[0]
                if kind == "op":
                    _, fn, args, kwargs = item
                    try:
                        with conn:
                            fn(conn, *args, **kwargs)
                    except BaseException as exc:
                        with self._error_lock:
                            self._pending_errors.append(exc)
                elif kind == "flush":
                    _, done_ev = item
                    done_ev.set()
                elif kind == "stop":
                    _, done_ev = item
                    done_ev.set()
                    break
        finally:
            conn.close()

    def _enqueue(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("BenchmarkDB is closed")
            self._queue.put(("op", fn, args, kwargs))

    def _open_read_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA query_only=ON;")
        return conn

    def flush(self, timeout: float = 30.0) -> None:
        """Block until all prior queued writes have committed; re-raise any write error."""
        with self._state_lock:
            if self._closed:
                return
            if not self._writer.is_alive():
                raise RuntimeError("BenchmarkDB writer thread is not running")
            done_ev = threading.Event()
            self._queue.put(("flush", done_ev))
        if not done_ev.wait(timeout=timeout):
            raise TimeoutError(f"BenchmarkDB.flush timed out after {timeout}s")
        with self._error_lock:
            if self._pending_errors:
                err = self._pending_errors.pop(0)
                self._pending_errors.clear()
                raise err

    def close(self, timeout: float = 30.0) -> None:
        """Flush pending writes, stop the writer thread, and close cleanly."""
        with self._state_lock:
            if self._closed:
                return
        pending_exc: BaseException | None = None
        try:
            self.flush(timeout=timeout)
        except BaseException as exc:
            pending_exc = exc
        finally:
            with self._state_lock:
                if not self._closed:
                    self._closed = True
                    if self._writer.is_alive():
                        stop_ev = threading.Event()
                        self._queue.put(("stop", stop_ev))
                        stop_ev.wait(timeout=timeout)
            self._writer.join(timeout=timeout)
        if pending_exc is not None:
            raise pending_exc

    def __enter__(self) -> BenchmarkDB:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Mutations (executed sequentially by the dedicated writer thread)
    # ------------------------------------------------------------------

    def upsert_batch(
        self,
        batch_id: str,
        *,
        suite_type: str | None = None,
        suite_id: str | None = None,
        games: Sequence[str] | str | None = None,
        models: Sequence[Any] | str | None = None,
        status: str = "running",
        started_at: str | None = None,
        finished_at: str | None = None,
        ranking: Any = None,
        cli_args: dict[str, Any] | str | None = None,
        games_json: str | None = None,
        models_json: str | None = None,
        ranking_json: str | None = None,
        cli_args_json: str | None = None,
    ) -> None:
        games_s = _to_json_str(games, games_json, None)
        models_s = _to_json_str(models, models_json, None)
        ranking_s = _to_json_str(ranking, ranking_json, None)
        cli_args_s = _to_json_str(cli_args, cli_args_json, None)
        self._enqueue(
            self._do_upsert_batch,
            batch_id,
            suite_type,
            suite_id,
            games_s,
            models_s,
            status,
            started_at,
            finished_at,
            ranking_s,
            cli_args_s,
        )

    @staticmethod
    def _do_upsert_batch(
        conn: sqlite3.Connection,
        batch_id: str,
        suite_type: str | None,
        suite_id: str | None,
        games_s: str | None,
        models_s: str | None,
        status: str,
        started_at: str | None,
        finished_at: str | None,
        ranking_s: str | None,
        cli_args_s: str | None,
    ) -> None:
        insert_started = started_at or _utc_now_iso()
        conn.execute(
            """
            INSERT INTO batches (
                batch_id, started_at, finished_at, status, suite_type, suite_id,
                games_json, models_json, ranking_json, cli_args_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id) DO UPDATE SET
                started_at = COALESCE(?, batches.started_at),
                finished_at = CASE
                    WHEN excluded.status = 'running' THEN NULL
                    ELSE COALESCE(excluded.finished_at, batches.finished_at)
                END,
                status = excluded.status,
                suite_type = COALESCE(?, batches.suite_type),
                suite_id = COALESCE(?, batches.suite_id),
                games_json = COALESCE(?, batches.games_json),
                models_json = COALESCE(?, batches.models_json),
                ranking_json = COALESCE(excluded.ranking_json, batches.ranking_json),
                cli_args_json = COALESCE(?, batches.cli_args_json);
            """,
            (
                batch_id,
                insert_started,
                finished_at,
                status,
                suite_type or "",
                suite_id or "",
                games_s if games_s is not None else "[]",
                models_s if models_s is not None else "[]",
                ranking_s,
                cli_args_s,
                started_at,
                suite_type,
                suite_id,
                games_s,
                models_s,
                cli_args_s,
            ),
        )

    @staticmethod
    def _build_run_payload(
        run_id: str,
        *,
        batch_id: str,
        game_id: str,
        model: str,
        llm_type: str | None = None,
        thinking: str | None = None,
        suite_type: str | None = None,
        suite_id: str | None = None,
        suite_version: str | None = None,
        rules_version: str | None = None,
        game_file_hash: str | None = None,
        suite_manifest_hash: str | None = None,
        expected_count: int | None = None,
        is_complete: bool | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        status: str = "running",
        passed_count: int = 0,
        total_count: int = 0,
        weighted_score: float = 0.0,
        max_weighted_score: float = 0.0,
        total_input_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        total_output_tokens: int = 0,
        total_duration_ms: int = 0,
        total_steps: int = 0,
        truncated_levels: int = 0,
        benchmark_version: int | None = None,
        seed: int | None = None,
        oae_score: float | None = None,
        reflection_calls: int | None = None,
        stop_reason: str | None = None,
        episode_state_json: str | None = None,
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "batch_id": batch_id,
            "game_id": game_id,
            "model": model,
            "llm_type": llm_type,
            "thinking": thinking,
            "suite_type": suite_type,
            "suite_id": suite_id,
            "suite_version": suite_version,
            "rules_version": rules_version,
            "game_file_hash": game_file_hash,
            "suite_manifest_hash": suite_manifest_hash,
            "expected_count": expected_count,
            "is_complete": is_complete,
            "started_at": started_at,
            "finished_at": finished_at,
            "status": status,
            "passed_count": passed_count,
            "total_count": total_count,
            "weighted_score": weighted_score,
            "max_weighted_score": max_weighted_score,
            "total_input_tokens": total_input_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "total_output_tokens": total_output_tokens,
            "total_duration_ms": total_duration_ms,
            "total_steps": total_steps,
            "truncated_levels": truncated_levels,
            "benchmark_version": benchmark_version,
            "seed": seed,
            "oae_score": oae_score,
            "reflection_calls": reflection_calls,
            "stop_reason": stop_reason,
            "episode_state_json": episode_state_json,
        }

    def upsert_run(
        self,
        run_id: str,
        *,
        batch_id: str,
        game_id: str,
        model: str,
        llm_type: str | None = None,
        thinking: str | None = None,
        suite_type: str | None = None,
        suite_id: str | None = None,
        suite_version: str | None = None,
        rules_version: str | None = None,
        game_file_hash: str | None = None,
        suite_manifest_hash: str | None = None,
        expected_count: int | None = None,
        is_complete: bool | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        status: str = "running",
        passed_count: int = 0,
        total_count: int = 0,
        weighted_score: float = 0.0,
        max_weighted_score: float = 0.0,
        total_input_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        total_output_tokens: int = 0,
        total_duration_ms: int = 0,
        total_steps: int = 0,
        truncated_levels: int = 0,
        benchmark_version: int | None = None,
        seed: int | None = None,
        oae_score: float | None = None,
        reflection_calls: int | None = None,
        stop_reason: str | None = None,
        episode_state_json: str | None = None,
    ) -> None:
        self._enqueue(
            self._do_upsert_run,
            self._build_run_payload(
                run_id,
                batch_id=batch_id,
                game_id=game_id,
                model=model,
                llm_type=llm_type,
                thinking=thinking,
                suite_type=suite_type,
                suite_id=suite_id,
                suite_version=suite_version,
                rules_version=rules_version,
                game_file_hash=game_file_hash,
                suite_manifest_hash=suite_manifest_hash,
                expected_count=expected_count,
                is_complete=is_complete,
                started_at=started_at,
                finished_at=finished_at,
                status=status,
                passed_count=passed_count,
                total_count=total_count,
                weighted_score=weighted_score,
                max_weighted_score=max_weighted_score,
                total_input_tokens=total_input_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
                total_output_tokens=total_output_tokens,
                total_duration_ms=total_duration_ms,
                total_steps=total_steps,
                truncated_levels=truncated_levels,
                benchmark_version=benchmark_version,
                seed=seed,
                oae_score=oae_score,
                reflection_calls=reflection_calls,
                stop_reason=stop_reason,
                episode_state_json=episode_state_json,
            ),
        )

    def _has_bad_attempt(self, conn: sqlite3.Connection, run_id: str) -> bool:
        rows = conn.execute(
            """
            SELECT level_id, terminal
            FROM level_attempts
            WHERE run_id = ?
            ORDER BY COALESCE(finished_at, started_at) DESC, rowid DESC;
            """,
            (run_id,),
        ).fetchall()
        seen_levels: set[str] = set()
        for level_id, terminal in rows:
            if level_id in seen_levels:
                continue
            seen_levels.add(level_id)
            if terminal is None or terminal in _NON_RESUMABLE_TERMINALS:
                return True
        return False

    def _do_upsert_run(
        self,
        conn: sqlite3.Connection,
        payload: dict[str, Any],
    ) -> None:
        run_id = payload["run_id"]
        expected_count = payload["expected_count"]
        is_complete = payload["is_complete"]
        total_count = payload["total_count"]
        started_at = payload["started_at"]
        if expected_count is not None:
            self._expected_counts[run_id] = expected_count
        eff_expected = (
            expected_count
            if expected_count is not None
            else self._expected_counts.get(run_id)
        )
        has_bad = self._has_bad_attempt(conn, run_id)
        if eff_expected is not None:
            computed_complete = (
                eff_expected > 0
                and total_count == eff_expected
                and not has_bad
                and is_complete is not False
            )
        elif is_complete is not None:
            computed_complete = bool(is_complete) and total_count > 0 and not has_bad
        else:
            computed_complete = False

        insert_started = started_at or _utc_now_iso()
        cols = [
            "run_id", "batch_id", "game_id", "model", "llm_type", "thinking",
            "suite_type", "suite_id", "suite_version", "rules_version",
            "game_file_hash", "suite_manifest_hash", "is_complete",
            "started_at", "finished_at", "status",
            "passed_count", "total_count", "weighted_score", "max_weighted_score",
            "total_input_tokens", "cache_read_tokens", "cache_creation_tokens",
            "total_output_tokens", "total_duration_ms", "total_steps", "truncated_levels",
        ]
        insert_vals: list[Any] = [
            run_id,
            payload["batch_id"],
            payload["game_id"],
            payload["model"],
            payload["llm_type"] or "",
            payload["thinking"] or "none",
            payload["suite_type"] or "official",
            payload["suite_id"] or "",
            payload["suite_version"] or "",
            payload["rules_version"] or "",
            payload["game_file_hash"] or "",
            payload["suite_manifest_hash"] or "",
            1 if computed_complete else 0,
            insert_started,
            payload["finished_at"],
            payload["status"],
            payload["passed_count"],
            total_count,
            payload["weighted_score"],
            payload["max_weighted_score"],
            payload["total_input_tokens"],
            payload["cache_read_tokens"],
            payload["cache_creation_tokens"],
            payload["total_output_tokens"],
            payload["total_duration_ms"],
            payload["total_steps"],
            payload["truncated_levels"],
        ]
        updates = [
            "batch_id = excluded.batch_id",
            "game_id = excluded.game_id",
            "model = excluded.model",
            "llm_type = COALESCE(?, runs.llm_type)",
            "thinking = COALESCE(?, runs.thinking)",
            "suite_type = COALESCE(?, runs.suite_type)",
            "suite_id = COALESCE(?, runs.suite_id)",
            "suite_version = COALESCE(?, runs.suite_version)",
            "rules_version = COALESCE(?, runs.rules_version)",
            "game_file_hash = COALESCE(?, runs.game_file_hash)",
            "suite_manifest_hash = COALESCE(?, runs.suite_manifest_hash)",
            "is_complete = excluded.is_complete",
            "started_at = COALESCE(?, runs.started_at)",
            "finished_at = COALESCE(excluded.finished_at, runs.finished_at)",
            "status = excluded.status",
            "passed_count = excluded.passed_count",
            "total_count = excluded.total_count",
            "weighted_score = excluded.weighted_score",
            "max_weighted_score = excluded.max_weighted_score",
            "total_input_tokens = excluded.total_input_tokens",
            "cache_read_tokens = excluded.cache_read_tokens",
            "cache_creation_tokens = excluded.cache_creation_tokens",
            "total_output_tokens = excluded.total_output_tokens",
            "total_duration_ms = excluded.total_duration_ms",
            "total_steps = excluded.total_steps",
            "truncated_levels = excluded.truncated_levels",
        ]
        update_vals: list[Any] = [
            payload["llm_type"],
            payload["thinking"],
            payload["suite_type"],
            payload["suite_id"],
            payload["suite_version"],
            payload["rules_version"],
            payload["game_file_hash"],
            payload["suite_manifest_hash"],
            started_at,
        ]
        if self._benchmark_ver == 2:
            bv = payload["benchmark_version"]
            seed = payload["seed"]
            oae_score = payload["oae_score"]
            reflection_calls = payload["reflection_calls"]
            stop_reason = payload["stop_reason"]
            episode_state_json = payload["episode_state_json"]
            cols.extend(
                [
                    "benchmark_version",
                    "seed",
                    "oae_score",
                    "reflection_calls",
                    "stop_reason",
                    "episode_state_json",
                ]
            )
            insert_vals.extend(
                [
                    self._benchmark_ver if bv is None else int(bv),
                    0 if seed is None else int(seed),
                    0.0 if oae_score is None else float(oae_score),
                    0 if reflection_calls is None else int(reflection_calls),
                    stop_reason,
                    episode_state_json,
                ]
            )
            updates.extend(
                [
                    "benchmark_version = COALESCE(?, runs.benchmark_version)",
                    "seed = COALESCE(?, runs.seed)",
                    "oae_score = COALESCE(?, runs.oae_score)",
                    "reflection_calls = COALESCE(?, runs.reflection_calls)",
                    "stop_reason = COALESCE(?, runs.stop_reason)",
                    "episode_state_json = COALESCE(?, runs.episode_state_json)",
                ]
            )
            update_vals.extend(
                [bv, seed, oae_score, reflection_calls, stop_reason, episode_state_json]
            )

        placeholders = ", ".join("?" for _ in cols)
        sql = (
            f"INSERT INTO runs ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(run_id) DO UPDATE SET {', '.join(updates)};"
        )
        conn.execute(sql, tuple(insert_vals + update_vals))

    def record_attempt(
        self,
        attempt_id: str,
        *,
        run_id: str,
        game_id: str,
        level_id: str,
        puzzle_hash: str,
        tier: str,
        passed: bool,
        score: float,
        terminal: str,
        steps: int = 0,
        tool_calls: int = 0,
        chances_used: int = 0,
        input_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        output_tokens: int = 0,
        duration_ms: int = 0,
        truncated_turns: int = 0,
        replay_relpath: str | None = None,
        raw_log_relpath: str | None = None,
        extra_metrics: dict[str, Any] | str | None = None,
        extra_metrics_json: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        has_replay: bool = True,
        level_index: int = 1,
        ref_steps: int = 1,
        oae_efficiency: float = 0.0,
        reflection_calls: int = 0,
        reset_count: int = 0,
    ) -> None:
        extra_s = _to_json_str(extra_metrics, extra_metrics_json, None)
        self._enqueue(
            self._do_record_attempt,
            {
                "attempt_id": attempt_id,
                "run_id": run_id,
                "game_id": game_id,
                "level_id": level_id,
                "puzzle_hash": puzzle_hash,
                "tier": tier,
                "passed_int": 1 if passed else 0,
                "score": score,
                "terminal_str": str(terminal),
                "steps": steps,
                "tool_calls": tool_calls,
                "chances_used": chances_used,
                "input_tokens": input_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_creation_tokens": cache_creation_tokens,
                "output_tokens": output_tokens,
                "duration_ms": duration_ms,
                "truncated_turns": truncated_turns,
                "replay_relpath": replay_relpath,
                "raw_log_relpath": raw_log_relpath,
                "extra_s": extra_s,
                "started_at": started_at or _utc_now_iso(),
                "finished_at": finished_at or _utc_now_iso(),
                "has_replay_int": 1 if has_replay else 0,
                "level_index": int(level_index),
                "ref_steps": int(ref_steps),
                "oae_efficiency": float(oae_efficiency),
                "reflection_calls": int(reflection_calls),
                "reset_count": int(reset_count),
                "include_v2_cols": True,
            },
        )

    @staticmethod
    def _do_record_attempt(
        conn: sqlite3.Connection,
        payload: dict[str, Any],
    ) -> None:
        cols = [
            "attempt_id", "run_id", "game_id", "level_id", "puzzle_hash", "tier",
            "passed", "score", "terminal", "steps", "tool_calls", "chances_used",
            "input_tokens", "cache_read_tokens", "cache_creation_tokens",
            "output_tokens", "duration_ms", "truncated_turns",
            "replay_relpath", "raw_log_relpath", "extra_metrics_json",
            "started_at", "finished_at", "has_replay",
        ]
        vals: list[Any] = [
            payload["attempt_id"],
            payload["run_id"],
            payload["game_id"],
            payload["level_id"],
            payload["puzzle_hash"],
            payload["tier"],
            payload["passed_int"],
            payload["score"],
            payload["terminal_str"],
            payload["steps"],
            payload["tool_calls"],
            payload["chances_used"],
            payload["input_tokens"],
            payload["cache_read_tokens"],
            payload["cache_creation_tokens"],
            payload["output_tokens"],
            payload["duration_ms"],
            payload["truncated_turns"],
            payload["replay_relpath"],
            payload["raw_log_relpath"],
            payload["extra_s"],
            payload["started_at"],
            payload["finished_at"],
            payload["has_replay_int"],
        ]
        if payload["include_v2_cols"]:
            cols.extend(
                ["level_index", "ref_steps", "oae_efficiency", "reflection_calls", "reset_count"]
            )
            vals.extend(
                [
                    payload["level_index"],
                    payload["ref_steps"],
                    payload["oae_efficiency"],
                    payload["reflection_calls"],
                    payload["reset_count"],
                ]
            )
        placeholders = ", ".join("?" for _ in cols)
        updates = ", ".join(f"{c} = excluded.{c}" for c in cols[1:])
        conn.execute(
            f"INSERT INTO level_attempts ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(attempt_id) DO UPDATE SET {updates};",
            tuple(vals),
        )
        terminal_str = payload["terminal_str"]
        if not terminal_str or terminal_str in _NON_RESUMABLE_TERMINALS:
            conn.execute(
                "UPDATE runs SET is_complete = 0 WHERE run_id = ?;", (payload["run_id"],)
            )

    def _ensure_batch_exists(
        self,
        batch_id: str,
        *,
        suite_type: str,
        suite_id: str,
    ) -> None:
        self._enqueue(
            self._do_ensure_batch_exists,
            batch_id,
            _utc_now_iso(),
            suite_type,
            suite_id,
        )

    @staticmethod
    def _do_ensure_batch_exists(
        conn: sqlite3.Connection,
        batch_id: str,
        started_at: str,
        suite_type: str,
        suite_id: str,
    ) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO batches (
                batch_id, started_at, status, suite_type, suite_id,
                games_json, models_json
            ) VALUES (?, ?, 'running', ?, ?, '[]', '[]');
            """,
            (batch_id, started_at, suite_type, suite_id),
        )

    def save_episode_checkpoint(
        self, run_id: str, checkpoint: EpisodeCheckpoint
    ) -> None:
        """Persist a level-boundary checkpoint JSON on an existing v2 run row."""
        payload = json.dumps(asdict(checkpoint), ensure_ascii=False)
        self._enqueue(self._do_save_episode_checkpoint, run_id, payload)

    @staticmethod
    def _do_save_episode_checkpoint(
        conn: sqlite3.Connection, run_id: str, payload: str
    ) -> None:
        conn.execute(
            "UPDATE runs SET episode_state_json = ? WHERE run_id = ?;",
            (payload, run_id),
        )

    def as_v2_sink(
        self,
        *,
        suite_type: str = "official",
        suite_id: str = "official",
        suite_version: str = V2_SUITE_VERSION,
        game_file_hashes: Mapping[str, str] | None = None,
    ) -> V2PersistenceSink:
        """Return a ``V2PersistenceSink`` bound to this DB with suite metadata defaults."""
        return _DBV2PersistenceSink(
            self,
            suite_type=suite_type,
            suite_id=suite_id,
            suite_version=suite_version,
            game_file_hashes=game_file_hashes,
        )

    def check_batch_harness(
        self, batch_id: str, *, expected_cli: bool
    ) -> str | None:
        """Reject cross-harness ``--resume`` between API (``run.py``) and CLI (``run_cli.py``)."""
        self.flush()
        cli_types = {LLM_TYPE_CLAUDE_CODE, LLM_TYPE_CODEX}
        with closing(self._open_read_conn()) as conn:
            run_types = {
                str(r[0] or "").strip().lower()
                for r in conn.execute(
                    "SELECT DISTINCT llm_type FROM runs WHERE batch_id = ?;",
                    (batch_id,),
                ).fetchall()
            }
            if run_types:
                has_cli = bool(run_types & cli_types)
                has_api = bool(run_types - cli_types)
                observed = sorted(t for t in run_types if t)
            else:
                batch_row = conn.execute(
                    "SELECT models_json FROM batches WHERE batch_id = ?;",
                    (batch_id,),
                ).fetchone()
                if batch_row is None:
                    return None
                raw_models = batch_row[0]
                parsed_types: set[str] = set()
                if isinstance(raw_models, str) and raw_models.strip():
                    try:
                        parsed = json.loads(raw_models)
                    except json.JSONDecodeError:
                        parsed = []
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and item.get("llm_type"):
                                parsed_types.add(str(item["llm_type"]).strip().lower())
                if not parsed_types:
                    return None
                has_cli = bool(parsed_types & cli_types)
                has_api = bool(parsed_types - cli_types)
                observed = sorted(parsed_types)

        if has_cli and has_api:
            return (
                f"Batch {batch_id!r} contains mixed harness llm_type values ({', '.join(observed)}); "
                "cannot safely resume."
            )
        batch_is_cli = has_cli
        if batch_is_cli != bool(expected_cli):
            owner_cmd = "python run_cli.py run" if batch_is_cli else "python run.py run"
            owner_label = "CLI" if batch_is_cli else "API"
            return (
                f"Batch {batch_id!r} belongs to the {owner_label} harness "
                f"(llm_type={', '.join(observed)}); resume with `{owner_cmd} --resume {batch_id}`."
            )
        return None

    def get_v2_resume_state(
        self,
        batch_id: str,
        *,
        model: str,
        thinking: str,
        llm_type: str,
        game_id: str,
        seed: int,
    ) -> dict[str, Any] | None:
        """Return the latest v2 run row and decoded ``EpisodeCheckpoint`` for resume."""
        self.flush()
        with closing(self._open_read_conn()) as conn:
            row = conn.execute(
                """
                SELECT * FROM runs
                WHERE batch_id = ?
                  AND benchmark_version = 2
                  AND model = ?
                  AND thinking = ?
                  AND llm_type = ?
                  AND game_id = ?
                  AND seed = ?
                ORDER BY COALESCE(finished_at, '') DESC, started_at DESC, rowid DESC
                LIMIT 1;
                """,
                (batch_id, model, thinking, llm_type, game_id, int(seed)),
            ).fetchone()
        if row is None:
            return None
        data = _row_to_run_dict(row)
        raw_ckpt = data.get("episode_state_json")
        if raw_ckpt:
            parsed = json.loads(raw_ckpt)
            data["checkpoint"] = EpisodeCheckpoint(
                next_level_index=int(parsed["next_level_index"]),
                rule_store=dict(parsed.get("rule_store") or {}),
                used_reflections=int(parsed.get("used_reflections", 0)),
                completed_levels=list(parsed.get("completed_levels") or []),
                planned_level_indices=[
                    int(i) for i in (parsed.get("planned_level_indices") or [])
                ],
                is_subset=bool(parsed.get("is_subset", False)),
                suite_manifest_hash=str(parsed.get("suite_manifest_hash") or ""),
                game_file_hash=str(parsed.get("game_file_hash") or ""),
            )
        else:
            data["checkpoint"] = None
        return data

    # ------------------------------------------------------------------
    # Queries (flush pending writes first for read-your-own-writes)
    # ------------------------------------------------------------------

    def get_schema_version(self) -> int:
        self.flush()
        with closing(self._open_read_conn()) as conn:
            row = conn.execute(
                "SELECT version FROM schema_meta ORDER BY version DESC LIMIT 1;"
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        self.flush()
        with closing(self._open_read_conn()) as conn:
            row = conn.execute(
                "SELECT * FROM batches WHERE batch_id = ?;", (batch_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def query_batches(self) -> list[dict[str, Any]]:
        self.flush()
        with closing(self._open_read_conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM batches ORDER BY started_at DESC, rowid DESC;"
            ).fetchall()
            return [dict(r) for r in rows]

    def query_renamed_model_prices(self) -> dict[str, tuple[float, float]]:
        self.flush()
        with closing(self._open_read_conn()) as conn:
            rows = conn.execute(
                "SELECT model, input_price_per_1m, output_price_per_1m FROM renamed_model_prices"
            )
            return {model: (input_price, output_price) for model, input_price, output_price in rows}

    @overload
    def get_completed_levels(
        self, batch_id: str, *, include_agent: Literal[False] = False
    ) -> set[tuple[str, str, str, str]]: ...

    @overload
    def get_completed_levels(
        self, batch_id: str, *, include_agent: Literal[True]
    ) -> set[tuple[str, str, str, str, str]]: ...

    def get_completed_levels(
        self, batch_id: str, *, include_agent: bool = False
    ) -> set[tuple[str, ...]]:
        """Return resumable completed level keys for ``batch_id``.

        When ``include_agent=False`` (default), returns 4-tuples
        ``(game_id, model, thinking, level_id)``.
        When ``include_agent=True``, deduplicates by 5-tuple
        ``(game_id, model, thinking, agent, level_id)`` before filtering
        ``api_error`` / ``interrupted`` so another agent's later failure never
        masks a completed level.

        Excludes levels whose latest attempt ended in ``api_error``,
        ``interrupted``, or ``None``.
        """
        self.flush()
        with closing(self._open_read_conn()) as conn:
            rows = conn.execute(
                """
                SELECT a.game_id, r.model, r.thinking, r.llm_type, a.level_id, a.terminal
                FROM level_attempts a
                JOIN runs r ON a.run_id = r.run_id
                WHERE r.batch_id = ?
                ORDER BY COALESCE(a.finished_at, a.started_at) DESC, a.rowid DESC;
                """,
                (batch_id,),
            ).fetchall()

        latest_by_key: dict[tuple[str, ...], str | None] = {}
        for row in rows:
            if include_agent:
                key: tuple[str, ...] = (
                    row["game_id"],
                    row["model"],
                    row["thinking"],
                    agent_label_for_llm_type(row["llm_type"]),
                    row["level_id"],
                )
            else:
                key = (row["game_id"], row["model"], row["thinking"], row["level_id"])
            if key not in latest_by_key:
                latest_by_key[key] = row["terminal"]

        return {
            key
            for key, terminal in latest_by_key.items()
            if terminal is not None and terminal not in _NON_RESUMABLE_TERMINALS
        }

    def query_all_runs(
        self,
        *,
        suite_type: str | None = None,
        batch_id: str | None = None,
        game_id: str | None = None,
        model: str | None = None,
        thinking: str | None = None,
        llm_type: str | None = None,
        is_complete: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Return runs matching optional filters, ordered newest first."""
        self.flush()
        clauses: list[str] = []
        params: list[Any] = []
        if suite_type is not None:
            clauses.append("suite_type = ?")
            params.append(suite_type)
        if batch_id is not None:
            clauses.append("batch_id = ?")
            params.append(batch_id)
        if game_id is not None:
            clauses.append("game_id = ?")
            params.append(game_id)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if thinking is not None:
            clauses.append("thinking = ?")
            params.append(thinking)
        if llm_type is not None:
            clauses.append("llm_type = ?")
            params.append(llm_type)
        if is_complete is not None:
            clauses.append("is_complete = ?")
            params.append(1 if is_complete else 0)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM runs {where} "
            "ORDER BY COALESCE(finished_at, '') DESC, started_at DESC, rowid DESC;"
        )
        with closing(self._open_read_conn()) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_run_dict(r) for r in rows]

    def query_attempts(
        self,
        *,
        run_id: str | None = None,
        batch_id: str | None = None,
        game_id: str | None = None,
        puzzle_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return level attempts matching optional filters."""
        self.flush()
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("a.run_id = ?")
            params.append(run_id)
        if batch_id is not None:
            clauses.append("r.batch_id = ?")
            params.append(batch_id)
        if game_id is not None:
            clauses.append("a.game_id = ?")
            params.append(game_id)
        if puzzle_hash is not None:
            clauses.append("a.puzzle_hash = ?")
            params.append(puzzle_hash)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT a.*
            FROM level_attempts a
            JOIN runs r ON a.run_id = r.run_id
            {where}
            ORDER BY COALESCE(a.finished_at, a.started_at) ASC, a.rowid ASC;
        """
        with closing(self._open_read_conn()) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_attempt_dict(r) for r in rows]

    def query_v2_leaderboard(
        self,
        *,
        suite_version: str | None = None,
        rules_version: str = V2_RULES_VERSION,
        suite_manifest_hash: str | None = None,
        game_file_hashes: Mapping[str, str] | None = None,
        core_game_ids: Iterable[str] | None = None,
        opt_in_game_ids: Iterable[str] | None = None,
        suite_type: str = "official",
        suite_id: str | None = None,
        include_incomplete: bool = False,
    ) -> dict[str, Any]:
        """Query v2 OAE leaderboard with latest-batch multi-seed stats (official or custom)."""
        self.flush()
        is_official = suite_type == "official"
        split_partial = is_official or core_game_ids is not None
        allow_any_game = not is_official and core_game_ids is None and opt_in_game_ids is None
        core_ids, opt_in_ids = resolve_v2_game_rosters(
            suite_type=suite_type,
            core_game_ids=core_game_ids,
            opt_in_game_ids=opt_in_game_ids,
        )

        def _empty_result() -> dict[str, Any]:
            return empty_v2_leaderboard(
                suite_version=suite_version,
                rules_version=rules_version,
                suite_manifest_hash=suite_manifest_hash,
                game_file_hashes=game_file_hashes,
                core_game_ids=core_ids,
                opt_in_game_ids=opt_in_ids,
                suite_type=suite_type,
            )

        clauses = [
            "suite_type = ?",
            "benchmark_version = 2",
            "rules_version = ?",
        ]
        params: list[Any] = [suite_type, rules_version]
        if not include_incomplete:
            clauses.append("is_complete = 1")
        if suite_id is not None:
            clauses.append("suite_id = ?")
            params.append(suite_id)
        if suite_version is not None:
            clauses.append("suite_version = ?")
            params.append(suite_version)
        if suite_manifest_hash is not None:
            clauses.append("suite_manifest_hash = ?")
            params.append(suite_manifest_hash)

        sql = f"""
            SELECT *
            FROM runs
            WHERE {' AND '.join(clauses)}
            ORDER BY COALESCE(finished_at, '') DESC, started_at DESC, rowid DESC;
        """
        with closing(self._open_read_conn()) as conn:
            rows = conn.execute(sql, params).fetchall()
            batches_by_id: dict[str, dict[str, Any]] = {}
            if rows:
                batch_rows = conn.execute(
                    "SELECT batch_id, started_at, status, suite_type, games_json FROM batches;"
                ).fetchall()
                batches_by_id = {str(br["batch_id"]): dict(br) for br in batch_rows}

        cohorts: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
        for row in rows:
            run = _row_to_run_dict(row)
            if game_file_hashes is not None:
                expected_hash = game_file_hashes.get(run["game_id"])
                if expected_hash is None or run["game_file_hash"] != expected_hash:
                    continue
            ckey = (
                "" if is_official else str(run.get("suite_id") or ""),
                str(run["suite_version"]),
                str(run["rules_version"]),
                str(run["suite_manifest_hash"]),
            )
            cohorts.setdefault(ckey, []).append(run)

        groups = []
        for (sid, sv, rv, mh), bucket_runs in cohorts.items():
            group = _aggregate_v2_cohort(
                bucket_runs,
                suite_ver=sv,
                rules_ver=rv,
                manifest_hash=mh,
                core_ids=core_ids,
                opt_in_ids=opt_in_ids,
                batches_by_id=batches_by_id,
                split_partial=split_partial,
                allow_any_game=allow_any_game,
            )
            if not is_official:
                group["suite_id"] = sid
            groups.append(group)

        if groups:
            primary = groups[0]
            return {
                "benchmark_version": 2,
                "suite_version": suite_version if suite_version is not None else primary["suite_version"],
                "rules_version": rules_version,
                "suite_manifest_hash": primary["suite_manifest_hash"],
                "game_file_hashes": primary["game_file_hashes"],
                "required_game_ids": list(primary["required_game_ids"]),
                "opt_in_game_ids": list(opt_in_ids),
                "per_game_runs": primary["per_game_runs"],
                "leaderboard": primary["leaderboard"],
                "partial_leaderboard": primary["partial_leaderboard"],
                "opt_in_leaderboard": primary["opt_in_leaderboard"],
                "groups": groups,
            }

        return _empty_result()

class _DBV2PersistenceSink:
    """Adapter exposing ``BenchmarkDB`` through the narrow ``V2PersistenceSink`` seam."""

    def __init__(
        self,
        db: BenchmarkDB,
        *,
        suite_type: str = "official",
        suite_id: str = "official",
        suite_version: str = V2_SUITE_VERSION,
        game_file_hashes: Mapping[str, str] | None = None,
    ) -> None:
        self._db = db
        self._suite_type = suite_type
        self._suite_id = suite_id
        self._suite_version = suite_version
        self._game_file_hashes = dict(game_file_hashes or {})
        self._failed_lock = threading.Lock()
        self._failed_runs: dict[str, BaseException] = {}

    def on_episode_start(self, episode: EpisodeResult) -> None:
        self._db._ensure_batch_exists(
            episode.batch_id,
            suite_type=self._suite_type,
            suite_id=self._suite_id,
        )
        self._db.upsert_run(
            episode.run_id,
            batch_id=episode.batch_id,
            game_id=episode.game_id,
            model=episode.model,
            llm_type=episode.llm_type,
            thinking=episode.thinking,
            suite_type=self._suite_type,
            suite_id=self._suite_id,
            suite_version=self._suite_version,
            rules_version=episode.rules_version,
            game_file_hash=self._game_file_hashes.get(episode.game_id, ""),
            suite_manifest_hash=episode.suite_manifest_hash,
            is_complete=False,
            status="running",
            total_count=episode.total_count,
            max_weighted_score=100.0,
            benchmark_version=2,
            seed=episode.seed,
            oae_score=0.0,
            reflection_calls=0,
        )

    def on_level_attempt_finished(
        self,
        run_id: str,
        attempt: V2LevelAttemptRecord,
        *,
        checkpoint: EpisodeCheckpoint | None = None,
    ) -> None:
        terminal_val = TerminalReason(attempt.terminal).value
        tool_calls_val = (
            attempt.tool_calls
            if attempt.tool_calls is not None
            else attempt.reflection_calls
        )
        extra_s = json.dumps(attempt.extra_metrics or {}, ensure_ascii=False)
        payload = {
            "attempt_id": attempt.attempt_id,
            "run_id": run_id,
            "game_id": attempt.game_id,
            "level_id": attempt.level_id,
            "puzzle_hash": attempt.puzzle_hash,
            "tier": attempt.tier,
            "passed_int": 1 if attempt.passed else 0,
            "score": attempt.score_delta,
            "terminal_str": terminal_val,
            "steps": attempt.steps,
            "tool_calls": int(tool_calls_val),
            "chances_used": attempt.reset_count,
            "input_tokens": attempt.input_tokens,
            "cache_read_tokens": attempt.cache_read_tokens,
            "cache_creation_tokens": attempt.cache_creation_tokens,
            "output_tokens": attempt.output_tokens,
            "duration_ms": attempt.duration_ms,
            "truncated_turns": int(getattr(attempt, "truncated_turns", 0)),
            "replay_relpath": attempt.replay_path or None,
            "raw_log_relpath": attempt.log_path or None,
            "extra_s": extra_s,
            "started_at": getattr(attempt, "started_at", "") or _utc_now_iso(),
            "finished_at": getattr(attempt, "finished_at", "") or _utc_now_iso(),
            "has_replay_int": 1,
            "level_index": int(attempt.level_index),
            "ref_steps": int(attempt.ref_steps),
            "oae_efficiency": float(attempt.oae_efficiency),
            "reflection_calls": int(attempt.reflection_calls),
            "reset_count": int(attempt.reset_count),
            "include_v2_cols": True,
        }
        ckpt_json = (
            json.dumps(asdict(checkpoint), ensure_ascii=False)
            if checkpoint is not None
            else None
        )

        def _commit_attempt_and_checkpoint(conn: sqlite3.Connection) -> None:
            try:
                self._db._do_record_attempt(conn, payload)
                if ckpt_json is not None:
                    self._db._do_save_episode_checkpoint(conn, run_id, ckpt_json)
            except BaseException as exc:
                with self._failed_lock:
                    self._failed_runs.setdefault(run_id, exc)
                raise

        self._db._enqueue(_commit_attempt_and_checkpoint)

    def on_episode_checkpoint(
        self, run_id: str, checkpoint: EpisodeCheckpoint
    ) -> None:
        self._db.save_episode_checkpoint(run_id, checkpoint)

    def on_episode_finished(self, episode: EpisodeResult) -> None:
        with self._failed_lock:
            prior_exc = self._failed_runs.get(episode.run_id)
        if prior_exc is not None:
            raise prior_exc
        stop_is_terminal = episode.stop_reason in V2_COMPLETE_STOP_REASONS
        is_complete = bool(episode.is_complete) and stop_is_terminal
        status = "complete" if stop_is_terminal else episode.stop_reason
        ckpt_json = (
            json.dumps(asdict(episode.checkpoint), ensure_ascii=False)
            if episode.checkpoint is not None
            else None
        )
        run_payload = self._db._build_run_payload(
            episode.run_id,
            batch_id=episode.batch_id,
            game_id=episode.game_id,
            model=episode.model,
            llm_type=episode.llm_type,
            thinking=episode.thinking,
            suite_type=self._suite_type,
            suite_id=self._suite_id,
            suite_version=self._suite_version,
            rules_version=episode.rules_version,
            game_file_hash=self._game_file_hashes.get(episode.game_id, ""),
            suite_manifest_hash=episode.suite_manifest_hash,
            is_complete=is_complete,
            finished_at=_utc_now_iso(),
            status=status,
            passed_count=episode.passed_count,
            total_count=episode.total_count,
            weighted_score=episode.oae_score,
            max_weighted_score=100.0,
            total_input_tokens=episode.input_tokens,
            cache_read_tokens=episode.cache_read_tokens,
            cache_creation_tokens=episode.cache_creation_tokens,
            total_output_tokens=episode.output_tokens,
            total_duration_ms=episode.duration_ms,
            total_steps=episode.total_steps,
            truncated_levels=int(getattr(episode, "truncated_levels", 0)),
            benchmark_version=2,
            seed=episode.seed,
            oae_score=episode.oae_score,
            reflection_calls=episode.reflection_calls,
            stop_reason=episode.stop_reason,
            episode_state_json=ckpt_json,
        )

        def _commit_episode_finished(conn: sqlite3.Connection) -> None:
            with self._failed_lock:
                queued_exc = self._failed_runs.get(episode.run_id)
            if queued_exc is not None:
                raise queued_exc
            self._db._do_upsert_run(conn, run_payload)

        self._db._enqueue(_commit_episode_finished)
