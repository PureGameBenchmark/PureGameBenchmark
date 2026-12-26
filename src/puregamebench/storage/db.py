"""SQLite WAL persistence layer with a single dedicated writer thread."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
import fnmatch
import gzip
import hashlib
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
    is_v2_scoring_rules,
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
_LEGACY_TIER_MAP = {
    "simple": "easy",
    "complex": "hard",
}
_LEGACY_TIER_WEIGHTS = {
    "easy": 1.0,
    "medium": 2.0,
    "hard": 3.0,
}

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
    truncated_levels INTEGER NOT NULL DEFAULT 0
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
    has_replay INTEGER NOT NULL DEFAULT 1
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


_RUNS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("benchmark_version", "INTEGER NOT NULL DEFAULT 1"),
    ("seed", "INTEGER NOT NULL DEFAULT 0"),
    ("oae_score", "REAL NOT NULL DEFAULT 0"),
    ("reflection_calls", "INTEGER NOT NULL DEFAULT 0"),
    ("stop_reason", "TEXT"),
    ("episode_state_json", "TEXT"),
)

_ATTEMPTS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("level_index", "INTEGER NOT NULL DEFAULT 1"),
    ("ref_steps", "INTEGER NOT NULL DEFAULT 1"),
    ("oae_efficiency", "REAL NOT NULL DEFAULT 0"),
    ("reflection_calls", "INTEGER NOT NULL DEFAULT 0"),
    ("reset_count", "INTEGER NOT NULL DEFAULT 0"),
)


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


def _normalize_legacy_timestamp(raw_ts: Any) -> str:
    if isinstance(raw_ts, str):
        ts = raw_ts.strip()
        if ts:
            if "T" in ts and not (ts.endswith("Z") or "+" in ts[10:] or "-" in ts[10:]):
                return f"{ts}Z"
            return ts
    return _utc_now_iso()


def _parse_legacy_result_file(path: Path) -> dict[str, Any] | None:
    """Parse one legacy results/*.json file into normalized run + attempts records."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(raw, dict):
        return None
    module = raw.get("module")
    model = raw.get("model")
    levels = raw.get("levels")
    if (
        not isinstance(module, str)
        or not module.strip()
        or not isinstance(model, str)
        or not model.strip()
        or not isinstance(levels, list)
        or not all(isinstance(lv, dict) for lv in levels)
    ):
        return None

    game_id = module.strip()
    model_name = model.strip()
    canonical = json.dumps(
        raw, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:16]
    batch_id = f"legacy-{digest}"
    run_id = f"legacy-run-{digest}"
    ts = _normalize_legacy_timestamp(raw.get("timestamp"))

    attempts: list[dict[str, Any]] = []
    passed_count = 0
    weighted_score = 0.0
    max_weighted_score = 0.0
    total_duration_ms = 0
    total_steps = 0

    for idx, lv in enumerate(levels):
        level_id = str(lv.get("level_id") or f"level-{idx + 1}")
        raw_tier = str(lv.get("tier") or "medium").strip().lower()
        norm_tier = _LEGACY_TIER_MAP.get(raw_tier, raw_tier)
        weight = _LEGACY_TIER_WEIGHTS.get(norm_tier, 1.0)
        passed = bool(lv.get("passed", False))
        score = weight if passed else 0.0
        raw_terminal = lv.get("terminal")
        terminal = (
            raw_terminal.strip()
            if isinstance(raw_terminal, str) and raw_terminal.strip()
            else ("solved" if passed else "failed")
        )
        steps_val = (
            lv["steps"]
            if "steps" in lv
            else (lv["moves"] if "moves" in lv else lv.get("attempts"))
        )
        steps = _safe_int(steps_val)
        tool_calls = _safe_int(lv.get("tool_calls"))
        chances_val = (
            lv["chances_used"]
            if "chances_used" in lv
            else (lv["chance"] if "chance" in lv else lv.get("attempts"))
        )
        chances_used = _safe_int(chances_val)
        duration_ms = _safe_int(lv.get("duration_ms"))

        extra: dict[str, Any] = {}
        for key in ("cost", "first_failure", "size"):
            if key in lv and lv[key] is not None:
                extra[key] = lv[key]
        if raw_tier != norm_tier:
            extra["legacy_tier"] = raw_tier

        passed_count += 1 if passed else 0
        weighted_score += score
        max_weighted_score += weight
        total_duration_ms += duration_ms
        total_steps += steps

        attempts.append(
            {
                "attempt_id": f"legacy-att-{digest}-{idx:03d}",
                "run_id": run_id,
                "game_id": game_id,
                "level_id": level_id,
                "puzzle_hash": "",
                "tier": norm_tier,
                "passed_int": 1 if passed else 0,
                "score": score,
                "terminal": terminal,
                "steps": steps,
                "tool_calls": tool_calls,
                "chances_used": chances_used,
                "duration_ms": duration_ms,
                "extra_json": json.dumps(extra, ensure_ascii=False) if extra else None,
                "started_at": ts,
                "finished_at": ts,
            }
        )

    return {
        "batch_id": batch_id,
        "run_id": run_id,
        "game_id": game_id,
        "model": model_name,
        "timestamp": ts,
        "passed_count": passed_count,
        "total_count": len(levels),
        "weighted_score": weighted_score,
        "max_weighted_score": max_weighted_score,
        "total_duration_ms": total_duration_ms,
        "total_steps": total_steps,
        "attempts": attempts,
    }


def _build_hash_profiles(bucket_runs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Derive compatible per-game hash profiles without cross-hash mixing."""
    hashes_by_game: dict[str, list[str]] = {}
    for run in bucket_runs:
        gid = run["game_id"]
        ghash = run["game_file_hash"]
        seen = hashes_by_game.setdefault(gid, [])
        if ghash not in seen:
            seen.append(ghash)

    non_conflicting = {
        gid: hs[0] for gid, hs in hashes_by_game.items() if len(hs) == 1
    }
    conflicting_games = {
        gid for gid, hs in hashes_by_game.items() if len(hs) > 1
    }
    if not conflicting_games:
        return [dict(sorted(non_conflicting.items()))]

    raw_profiles: list[dict[str, str]] = []
    seen_sigs: set[tuple[tuple[str, str], ...]] = set()
    covered_pairs: set[tuple[str, str]] = set()

    def add_profile(candidate: dict[str, str]) -> None:
        merged = dict(non_conflicting)
        merged.update(candidate)
        sig = tuple(sorted(merged.items()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            raw_profiles.append(dict(sig))
            for item in sig:
                covered_pairs.add(item)

    by_manifest: dict[str, dict[str, str]] = {}
    for run in bucket_runs:
        smh = run["suite_manifest_hash"]
        if smh:
            prof = by_manifest.setdefault(smh, {})
            prof.setdefault(run["game_id"], run["game_file_hash"])
    for prof in by_manifest.values():
        add_profile(prof)

    by_model: dict[tuple[str, str, str], dict[str, str]] = {}
    for run in bucket_runs:
        mkey = (
            run["model"],
            run["thinking"],
            agent_label_for_llm_type(run.get("llm_type")),
        )
        prof = by_model.setdefault(mkey, {})
        prof.setdefault(run["game_id"], run["game_file_hash"])
    for prof in by_model.values():
        conflict_pairs = {(g, h) for g, h in prof.items() if g in conflicting_games}
        if not conflict_pairs or not conflict_pairs.issubset(covered_pairs):
            add_profile(prof)

    for run in bucket_runs:
        pair = (run["game_id"], run["game_file_hash"])
        if pair not in covered_pairs:
            add_profile({run["game_id"]: run["game_file_hash"]})

    # Drop profiles that are strict subsets of a wider compatible profile.
    collapsed: list[dict[str, str]] = []
    for idx, prof in enumerate(raw_profiles):
        items = prof.items()
        if any(
            other_idx != idx and items < other.items()
            for other_idx, other in enumerate(raw_profiles)
        ):
            continue
        collapsed.append(prof)
    return collapsed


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


def _suite_version_sort_key(ver: str) -> tuple[int, tuple[int, ...], str]:
    """Order semantic suite versions like 'v1.2' < 'v1.3' deterministically."""
    stripped = ver.lstrip("vV")
    parts = stripped.split(".")
    if parts and all(p.isdigit() for p in parts):
        return (1, tuple(int(p) for p in parts), ver)
    return (0, (), ver)


def _merge_compatible_v2_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge v2.0+ cohorts across suite_versions whose core games & hashes match.

    Allows opt-in-only suite bumps (e.g. v1.2 -> v1.3 adding opt-in games while keeping
    the 12 core game JSONs byte-for-byte identical) to rank on one leaderboard without
    mixing different rules_version, conflicting game_file_hash, or unrelated suites.
    """
    ordered = sorted(candidates, key=lambda c: c["min_row_idx"])
    merged: list[dict[str, Any]] = []
    for cand in ordered:
        cand_hashes: dict[str, str] = cand["target_hashes"]
        cand_core = {g: h for g, h in cand_hashes.items() if g not in OPT_IN_ONLY_GAMES}
        cand_manifest = cand["core_manifest"]
        target: dict[str, Any] | None = None
        for existing in merged:
            if existing["rules_version"] != cand["rules_version"]:
                continue
            if existing["core_manifest"] != cand_manifest:
                continue
            ex_hashes: dict[str, str] = existing["target_hashes"]
            if any(
                ex_hashes[g] != cand_hashes[g]
                for g in ex_hashes.keys() & cand_hashes.keys()
            ):
                continue
            ex_core = {g: h for g, h in ex_hashes.items() if g not in OPT_IN_ONLY_GAMES}
            shared_core_match = any(
                ex_core.get(g) == h for g, h in cand_core.items()
            )
            opt_in_only_attach = bool(cand_manifest) and (not cand_core or not ex_core)
            if shared_core_match or opt_in_only_attach:
                target = existing
                break

        if target is None:
            merged.append(cand)
        else:
            target["min_row_idx"] = min(target["min_row_idx"], cand["min_row_idx"])
            target["suite_versions"].update(cand["suite_versions"])
            target["suite_version"] = max(
                target["suite_versions"], key=_suite_version_sort_key
            )
            target["target_hashes"].update(cand_hashes)
            if cand["extra_req"] is not None:
                if target["extra_req"] is None:
                    target["extra_req"] = set(cand["extra_req"])
                else:
                    target["extra_req"].update(cand["extra_req"])
            target["indexed_runs"] = sorted(
                target["indexed_runs"] + cand["indexed_runs"],
                key=lambda item: item[0],
            )
    return merged


def _aggregate_leaderboard_cohort(
    bucket_runs: list[tuple[int, dict[str, Any]]],
    suite_ver: str,
    rules_ver: str,
    target_hashes: dict[str, str],
    extra_required_games: Iterable[str] | None = None,
    excluded_games: frozenset[str] = frozenset(),
    batches_by_id: Mapping[str, Mapping[str, Any]] | None = None,
    suite_versions: Iterable[str] | None = None,
) -> tuple[int, dict[str, Any]] | None:
    """Aggregate and rank latest official runs for one coherent version+hash cohort."""
    latest_per_game: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    min_row_idx: int | None = None
    for row_idx, run in bucket_runs:
        gid = run["game_id"]
        if gid not in target_hashes or run["game_file_hash"] != target_hashes[gid]:
            continue
        if min_row_idx is None or row_idx < min_row_idx:
            min_row_idx = row_idx
        agent = agent_label_for_llm_type(run.get("llm_type"))
        key = (run["model"], run["thinking"], agent, gid)
        if key not in latest_per_game:
            latest_per_game[key] = run

    if min_row_idx is None:
        return None

    per_game_runs = [latest_per_game[k] for k in sorted(latest_per_game.keys())]

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for run in per_game_runs:
        if run["game_id"] in excluded_games:
            continue
        agent = agent_label_for_llm_type(run.get("llm_type"))
        grouped.setdefault((run["model"], run["thinking"], agent), []).append(run)

    entries: list[dict[str, Any]] = []
    for (model, thinking, agent), group_runs in grouped.items():
        representative_llm_type = _representative_llm_type(group_runs)
        passed_count = sum(r["passed_count"] for r in group_runs)
        total_count = sum(r["total_count"] for r in group_runs)
        weighted_score = round(float(sum(r["weighted_score"] for r in group_runs)), 4)
        max_weighted_score = round(
            float(sum(r["max_weighted_score"] for r in group_runs)), 4
        )
        total_input_tokens = sum(r["total_input_tokens"] for r in group_runs)
        cache_read_tokens = sum(r["cache_read_tokens"] for r in group_runs)
        cache_creation_tokens = sum(r["cache_creation_tokens"] for r in group_runs)
        total_output_tokens = sum(r["total_output_tokens"] for r in group_runs)
        total_tokens = total_input_tokens + total_output_tokens
        total_duration_ms = sum(r["total_duration_ms"] for r in group_runs)
        total_steps = sum(r["total_steps"] for r in group_runs)
        truncated_levels = sum(r["truncated_levels"] for r in group_runs)
        batch_ids = sorted({r["batch_id"] for r in group_runs})
        game_ids = sorted(r["game_id"] for r in group_runs)
        entries.append(
            {
                "model": model,
                "thinking": thinking,
                "agent": agent,
                "llm_type": representative_llm_type,
                "games_completed": len(group_runs),
                "game_ids": game_ids,
                "batch_ids": batch_ids,
                "passed_count": passed_count,
                "total_count": total_count,
                "pass_rate": (passed_count / total_count) if total_count > 0 else 0.0,
                "weighted_score": weighted_score,
                "max_weighted_score": max_weighted_score,
                "total_input_tokens": total_input_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_creation_tokens": cache_creation_tokens,
                "total_output_tokens": total_output_tokens,
                "total_tokens": total_tokens,
                "total_duration_ms": total_duration_ms,
                "total_steps": total_steps,
                "truncated_levels": truncated_levels,
                "games": {r["game_id"]: r for r in group_runs},
            }
        )

    # Spec §7: only models whose complete runs cover every required game of the cohort enter
    # the full board; opt-in games excluded from v2.0 defaults never pad totals or demote runs.
    required_games = (
        set(target_hashes)
        | (set(extra_required_games) if extra_required_games is not None else set())
    ) - excluded_games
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

    return (
        min_row_idx,
        {
            "suite_version": suite_ver,
            "suite_versions": sorted(set(suite_versions))
            if suite_versions is not None
            else [suite_ver],
            "rules_version": rules_ver,
            "game_file_hashes": dict(sorted(target_hashes.items())),
            "required_game_ids": sorted(required_games),
            "per_game_runs": per_game_runs,
            "leaderboard": full_entries,
            "partial_leaderboard": partial_entries,
        },
    )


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


class BenchmarkDB:
    """Thread-safe SQLite WAL store serialized through a single writer thread."""

    def __init__(self, db_path: Path | str, *, benchmark_ver: int | None = None) -> None:
        if benchmark_ver is not None and benchmark_ver not in (1, 2):
            raise ValueError(f"benchmark_ver must be 1 or 2, got {benchmark_ver!r}")
        self._db_path = Path(db_path)
        self._requested_ver = benchmark_ver
        self._benchmark_ver = 1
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
                attempt_cols = {
                    r[1]
                    for r in conn.execute(
                        "PRAGMA table_info(level_attempts);"
                    ).fetchall()
                }
                if "has_replay" not in attempt_cols:
                    conn.execute(
                        "ALTER TABLE level_attempts "
                        "ADD COLUMN has_replay INTEGER NOT NULL DEFAULT 1;"
                    )
                run_cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(runs);").fetchall()
                }
                enable_v2 = (
                    self._requested_ver == 2
                    or (
                        self._requested_ver is None
                        and (
                            self._db_path.name == "benchmark_v2.db"
                            or "benchmark_version" in run_cols
                        )
                    )
                )
                self._benchmark_ver = 2 if enable_v2 else 1
                if enable_v2:
                    for col, spec in _RUNS_MIGRATION_COLUMNS:
                        if col not in run_cols:
                            conn.execute(f"ALTER TABLE runs ADD COLUMN {col} {spec};")
                    for col, spec in _ATTEMPTS_MIGRATION_COLUMNS:
                        if col not in attempt_cols:
                            conn.execute(
                                f"ALTER TABLE level_attempts ADD COLUMN {col} {spec};"
                            )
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
            run_id,
            batch_id,
            game_id,
            model,
            llm_type,
            thinking,
            suite_type,
            suite_id,
            suite_version,
            rules_version,
            game_file_hash,
            suite_manifest_hash,
            expected_count,
            is_complete,
            started_at,
            finished_at,
            status,
            passed_count,
            total_count,
            weighted_score,
            max_weighted_score,
            total_input_tokens,
            cache_read_tokens,
            cache_creation_tokens,
            total_output_tokens,
            total_duration_ms,
            total_steps,
            truncated_levels,
            benchmark_version,
            seed,
            oae_score,
            reflection_calls,
            stop_reason,
            episode_state_json,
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
        run_id: str,
        batch_id: str,
        game_id: str,
        model: str,
        llm_type: str | None,
        thinking: str | None,
        suite_type: str | None,
        suite_id: str | None,
        suite_version: str | None,
        rules_version: str | None,
        game_file_hash: str | None,
        suite_manifest_hash: str | None,
        expected_count: int | None,
        is_complete: bool | None,
        started_at: str | None,
        finished_at: str | None,
        status: str,
        passed_count: int,
        total_count: int,
        weighted_score: float,
        max_weighted_score: float,
        total_input_tokens: int,
        cache_read_tokens: int,
        cache_creation_tokens: int,
        total_output_tokens: int,
        total_duration_ms: int,
        total_steps: int,
        truncated_levels: int,
        benchmark_version: int | None,
        seed: int | None,
        oae_score: float | None,
        reflection_calls: int | None,
        stop_reason: str | None,
        episode_state_json: str | None,
    ) -> None:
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
        if self._benchmark_ver == 2:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, batch_id, game_id, model, llm_type, thinking,
                    suite_type, suite_id, suite_version, rules_version,
                    game_file_hash, suite_manifest_hash, is_complete,
                    started_at, finished_at, status,
                    passed_count, total_count, weighted_score, max_weighted_score,
                    total_input_tokens, cache_read_tokens, cache_creation_tokens,
                    total_output_tokens, total_duration_ms, total_steps, truncated_levels,
                    benchmark_version, seed, oae_score, reflection_calls,
                    stop_reason, episode_state_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(run_id) DO UPDATE SET
                    batch_id = excluded.batch_id,
                    game_id = excluded.game_id,
                    model = excluded.model,
                    llm_type = COALESCE(?, runs.llm_type),
                    thinking = COALESCE(?, runs.thinking),
                    suite_type = COALESCE(?, runs.suite_type),
                    suite_id = COALESCE(?, runs.suite_id),
                    suite_version = COALESCE(?, runs.suite_version),
                    rules_version = COALESCE(?, runs.rules_version),
                    game_file_hash = COALESCE(?, runs.game_file_hash),
                    suite_manifest_hash = COALESCE(?, runs.suite_manifest_hash),
                    is_complete = excluded.is_complete,
                    started_at = COALESCE(?, runs.started_at),
                    finished_at = COALESCE(excluded.finished_at, runs.finished_at),
                    status = excluded.status,
                    passed_count = excluded.passed_count,
                    total_count = excluded.total_count,
                    weighted_score = excluded.weighted_score,
                    max_weighted_score = excluded.max_weighted_score,
                    total_input_tokens = excluded.total_input_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    cache_creation_tokens = excluded.cache_creation_tokens,
                    total_output_tokens = excluded.total_output_tokens,
                    total_duration_ms = excluded.total_duration_ms,
                    total_steps = excluded.total_steps,
                    truncated_levels = excluded.truncated_levels,
                    benchmark_version = COALESCE(?, runs.benchmark_version),
                    seed = COALESCE(?, runs.seed),
                    oae_score = COALESCE(?, runs.oae_score),
                    reflection_calls = COALESCE(?, runs.reflection_calls),
                    stop_reason = COALESCE(?, runs.stop_reason),
                    episode_state_json = COALESCE(?, runs.episode_state_json);
                """,
                (
                    run_id,
                    batch_id,
                    game_id,
                    model,
                    llm_type or "",
                    thinking or "none",
                    suite_type or "official",
                    suite_id or "",
                    suite_version or "",
                    rules_version or "",
                    game_file_hash or "",
                    suite_manifest_hash or "",
                    1 if computed_complete else 0,
                    insert_started,
                    finished_at,
                    status,
                    passed_count,
                    total_count,
                    weighted_score,
                    max_weighted_score,
                    total_input_tokens,
                    cache_read_tokens,
                    cache_creation_tokens,
                    total_output_tokens,
                    total_duration_ms,
                    total_steps,
                    truncated_levels,
                    1 if benchmark_version is None else int(benchmark_version),
                    0 if seed is None else int(seed),
                    0.0 if oae_score is None else float(oae_score),
                    0 if reflection_calls is None else int(reflection_calls),
                    stop_reason,
                    episode_state_json,
                    llm_type,
                    thinking,
                    suite_type,
                    suite_id,
                    suite_version,
                    rules_version,
                    game_file_hash,
                    suite_manifest_hash,
                    started_at,
                    benchmark_version,
                    seed,
                    oae_score,
                    reflection_calls,
                    stop_reason,
                    episode_state_json,
                ),
            )
            return
        conn.execute(
            """
            INSERT INTO runs (
                run_id, batch_id, game_id, model, llm_type, thinking,
                suite_type, suite_id, suite_version, rules_version,
                game_file_hash, suite_manifest_hash, is_complete,
                started_at, finished_at, status,
                passed_count, total_count, weighted_score, max_weighted_score,
                total_input_tokens, cache_read_tokens, cache_creation_tokens,
                total_output_tokens, total_duration_ms, total_steps, truncated_levels
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?
            )
            ON CONFLICT(run_id) DO UPDATE SET
                batch_id = excluded.batch_id,
                game_id = excluded.game_id,
                model = excluded.model,
                llm_type = COALESCE(?, runs.llm_type),
                thinking = COALESCE(?, runs.thinking),
                suite_type = COALESCE(?, runs.suite_type),
                suite_id = COALESCE(?, runs.suite_id),
                suite_version = COALESCE(?, runs.suite_version),
                rules_version = COALESCE(?, runs.rules_version),
                game_file_hash = COALESCE(?, runs.game_file_hash),
                suite_manifest_hash = COALESCE(?, runs.suite_manifest_hash),
                is_complete = excluded.is_complete,
                started_at = COALESCE(?, runs.started_at),
                finished_at = COALESCE(excluded.finished_at, runs.finished_at),
                status = excluded.status,
                passed_count = excluded.passed_count,
                total_count = excluded.total_count,
                weighted_score = excluded.weighted_score,
                max_weighted_score = excluded.max_weighted_score,
                total_input_tokens = excluded.total_input_tokens,
                cache_read_tokens = excluded.cache_read_tokens,
                cache_creation_tokens = excluded.cache_creation_tokens,
                total_output_tokens = excluded.total_output_tokens,
                total_duration_ms = excluded.total_duration_ms,
                total_steps = excluded.total_steps,
                truncated_levels = excluded.truncated_levels;
            """,
            (
                run_id,
                batch_id,
                game_id,
                model,
                llm_type or "",
                thinking or "none",
                suite_type or "official",
                suite_id or "",
                suite_version or "",
                rules_version or "",
                game_file_hash or "",
                suite_manifest_hash or "",
                1 if computed_complete else 0,
                insert_started,
                finished_at,
                status,
                passed_count,
                total_count,
                weighted_score,
                max_weighted_score,
                total_input_tokens,
                cache_read_tokens,
                cache_creation_tokens,
                total_output_tokens,
                total_duration_ms,
                total_steps,
                truncated_levels,
                llm_type,
                thinking,
                suite_type,
                suite_id,
                suite_version,
                rules_version,
                game_file_hash,
                suite_manifest_hash,
                started_at,
            ),
        )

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
            attempt_id,
            run_id,
            game_id,
            level_id,
            puzzle_hash,
            tier,
            1 if passed else 0,
            score,
            str(terminal),
            steps,
            tool_calls,
            chances_used,
            input_tokens,
            cache_read_tokens,
            cache_creation_tokens,
            output_tokens,
            duration_ms,
            truncated_turns,
            replay_relpath,
            raw_log_relpath,
            extra_s,
            started_at or _utc_now_iso(),
            finished_at or _utc_now_iso(),
            1 if has_replay else 0,
            int(level_index),
            int(ref_steps),
            float(oae_efficiency),
            int(reflection_calls),
            int(reset_count),
            self._benchmark_ver == 2,
        )

    @staticmethod
    def _do_record_attempt(
        conn: sqlite3.Connection,
        attempt_id: str,
        run_id: str,
        game_id: str,
        level_id: str,
        puzzle_hash: str,
        tier: str,
        passed_int: int,
        score: float,
        terminal_str: str,
        steps: int,
        tool_calls: int,
        chances_used: int,
        input_tokens: int,
        cache_read_tokens: int,
        cache_creation_tokens: int,
        output_tokens: int,
        duration_ms: int,
        truncated_turns: int,
        replay_relpath: str | None,
        raw_log_relpath: str | None,
        extra_s: str | None,
        started_at: str,
        finished_at: str,
        has_replay_int: int,
        level_index: int,
        ref_steps: int,
        oae_efficiency: float,
        reflection_calls: int,
        reset_count: int,
        include_v2_cols: bool,
    ) -> None:
        if include_v2_cols:
            conn.execute(
                """
                INSERT INTO level_attempts (
                    attempt_id, run_id, game_id, level_id, puzzle_hash, tier,
                    passed, score, terminal, steps, tool_calls, chances_used,
                    input_tokens, cache_read_tokens, cache_creation_tokens,
                    output_tokens, duration_ms, truncated_turns,
                    replay_relpath, raw_log_relpath, extra_metrics_json,
                    started_at, finished_at, has_replay,
                    level_index, ref_steps, oae_efficiency, reflection_calls, reset_count
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                ON CONFLICT(attempt_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    game_id = excluded.game_id,
                    level_id = excluded.level_id,
                    puzzle_hash = excluded.puzzle_hash,
                    tier = excluded.tier,
                    passed = excluded.passed,
                    score = excluded.score,
                    terminal = excluded.terminal,
                    steps = excluded.steps,
                    tool_calls = excluded.tool_calls,
                    chances_used = excluded.chances_used,
                    input_tokens = excluded.input_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    cache_creation_tokens = excluded.cache_creation_tokens,
                    output_tokens = excluded.output_tokens,
                    duration_ms = excluded.duration_ms,
                    truncated_turns = excluded.truncated_turns,
                    replay_relpath = excluded.replay_relpath,
                    raw_log_relpath = excluded.raw_log_relpath,
                    extra_metrics_json = excluded.extra_metrics_json,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    has_replay = excluded.has_replay,
                    level_index = excluded.level_index,
                    ref_steps = excluded.ref_steps,
                    oae_efficiency = excluded.oae_efficiency,
                    reflection_calls = excluded.reflection_calls,
                    reset_count = excluded.reset_count;
                """,
                (
                    attempt_id,
                    run_id,
                    game_id,
                    level_id,
                    puzzle_hash,
                    tier,
                    passed_int,
                    score,
                    terminal_str,
                    steps,
                    tool_calls,
                    chances_used,
                    input_tokens,
                    cache_read_tokens,
                    cache_creation_tokens,
                    output_tokens,
                    duration_ms,
                    truncated_turns,
                    replay_relpath,
                    raw_log_relpath,
                    extra_s,
                    started_at,
                    finished_at,
                    has_replay_int,
                    level_index,
                    ref_steps,
                    oae_efficiency,
                    reflection_calls,
                    reset_count,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO level_attempts (
                    attempt_id, run_id, game_id, level_id, puzzle_hash, tier,
                    passed, score, terminal, steps, tool_calls, chances_used,
                    input_tokens, cache_read_tokens, cache_creation_tokens,
                    output_tokens, duration_ms, truncated_turns,
                    replay_relpath, raw_log_relpath, extra_metrics_json,
                    started_at, finished_at, has_replay
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(attempt_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    game_id = excluded.game_id,
                    level_id = excluded.level_id,
                    puzzle_hash = excluded.puzzle_hash,
                    tier = excluded.tier,
                    passed = excluded.passed,
                    score = excluded.score,
                    terminal = excluded.terminal,
                    steps = excluded.steps,
                    tool_calls = excluded.tool_calls,
                    chances_used = excluded.chances_used,
                    input_tokens = excluded.input_tokens,
                    cache_read_tokens = excluded.cache_read_tokens,
                    cache_creation_tokens = excluded.cache_creation_tokens,
                    output_tokens = excluded.output_tokens,
                    duration_ms = excluded.duration_ms,
                    truncated_turns = excluded.truncated_turns,
                    replay_relpath = excluded.replay_relpath,
                    raw_log_relpath = excluded.raw_log_relpath,
                    extra_metrics_json = excluded.extra_metrics_json,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    has_replay = excluded.has_replay;
                """,
                (
                    attempt_id,
                    run_id,
                    game_id,
                    level_id,
                    puzzle_hash,
                    tier,
                    passed_int,
                    score,
                    terminal_str,
                    steps,
                    tool_calls,
                    chances_used,
                    input_tokens,
                    cache_read_tokens,
                    cache_creation_tokens,
                    output_tokens,
                    duration_ms,
                    truncated_turns,
                    replay_relpath,
                    raw_log_relpath,
                    extra_s,
                    started_at,
                    finished_at,
                    has_replay_int,
                ),
            )
        if not terminal_str or terminal_str in _NON_RESUMABLE_TERMINALS:
            conn.execute(
                "UPDATE runs SET is_complete = 0 WHERE run_id = ?;", (run_id,)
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
        if self._benchmark_ver != 2:
            raise ValueError("save_episode_checkpoint requires benchmark_ver=2")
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
        if self._benchmark_ver != 2:
            raise ValueError("as_v2_sink requires benchmark_ver=2 (e.g. benchmark_v2.db)")
        return _DBV2PersistenceSink(
            self,
            suite_type=suite_type,
            suite_id=suite_id,
            suite_version=suite_version,
            game_file_hashes=game_file_hashes,
        )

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
        if self._benchmark_ver != 2:
            return None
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

    def query_official_leaderboard(
        self,
        suite_version: str | None = None,
        rules_version: str | None = None,
        game_file_hashes: Mapping[str, str] | None = None,
        manifest_games_by_version: Mapping[str, Iterable[str]] | None = None,
    ) -> dict[str, Any]:
        """Query official complete runs isolated by (suite_version, rules_version, game_file_hash).

        When ``suite_version`` or ``rules_version`` is ``None``, or when multiple
        ``game_file_hash`` cohorts exist without ``game_file_hashes``, isolated
        cohorts are returned in ``groups`` (newest cohort first) while top-level
        ``per_game_runs`` and ``leaderboard`` reflect ``groups[0]`` without mixing.
        """
        self.flush()
        clauses = ["suite_type = 'official'", "is_complete = 1"]
        params: list[Any] = []
        if suite_version is not None:
            clauses.append("suite_version = ?")
            params.append(suite_version)
        if rules_version is not None:
            clauses.append("rules_version = ?")
            params.append(rules_version)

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

        version_buckets: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
        for row_idx, row in enumerate(rows):
            run = _row_to_run_dict(row)
            if game_file_hashes is not None:
                expected_hash = game_file_hashes.get(run["game_id"])
                if expected_hash is None or run["game_file_hash"] != expected_hash:
                    continue
            vkey = (run["suite_version"], run["rules_version"])
            version_buckets.setdefault(vkey, []).append((row_idx, run))

        ranked_groups: list[tuple[int, dict[str, Any]]] = []
        v2_merge_candidates: list[dict[str, Any]] = []
        explicit_hashes = (
            dict(sorted(game_file_hashes.items()))
            if game_file_hashes is not None
            else None
        )
        for (sv, rv), indexed_runs in version_buckets.items():
            profiles = (
                [explicit_hashes]
                if explicit_hashes is not None
                else _build_hash_profiles([r for _, r in indexed_runs])
            )
            extra_req = (
                manifest_games_by_version.get(sv)
                if manifest_games_by_version is not None
                else None
            )
            excluded = (
                OPT_IN_ONLY_GAMES
                if explicit_hashes is None and is_v2_scoring_rules(rv)
                else frozenset()
            )
            can_merge_v2 = (
                suite_version is None
                and explicit_hashes is None
                and is_v2_scoring_rules(rv)
            )
            for profile in profiles:
                if can_merge_v2:
                    profile_runs = [
                        (ridx, r)
                        for ridx, r in indexed_runs
                        if r["game_id"] in profile
                        and r["game_file_hash"] == profile[r["game_id"]]
                    ]
                    if not profile_runs:
                        continue
                    v2_merge_candidates.append(
                        {
                            "min_row_idx": profile_runs[0][0],
                            "suite_version": sv,
                            "suite_versions": {sv},
                            "rules_version": rv,
                            "target_hashes": dict(profile),
                            "extra_req": set(extra_req) if extra_req is not None else None,
                            "core_manifest": (
                                frozenset(extra_req) - OPT_IN_ONLY_GAMES
                                if extra_req is not None
                                else None
                            ),
                            "indexed_runs": profile_runs,
                        }
                    )
                    continue
                cohort = _aggregate_leaderboard_cohort(
                    indexed_runs,
                    sv,
                    rv,
                    profile,
                    extra_required_games=extra_req,
                    excluded_games=excluded,
                    batches_by_id=batches_by_id,
                )
                if cohort is not None:
                    ranked_groups.append(cohort)

        for cand in _merge_compatible_v2_candidates(v2_merge_candidates):
            cohort = _aggregate_leaderboard_cohort(
                cand["indexed_runs"],
                cand["suite_version"],
                cand["rules_version"],
                cand["target_hashes"],
                extra_required_games=cand["extra_req"],
                excluded_games=OPT_IN_ONLY_GAMES,
                batches_by_id=batches_by_id,
                suite_versions=cand["suite_versions"],
            )
            if cohort is not None:
                ranked_groups.append(cohort)

        ranked_groups.sort(key=lambda item: item[0])
        groups = [group for _, group in ranked_groups]

        if groups:
            primary = groups[0]
            primary_hashes = (
                explicit_hashes
                if explicit_hashes is not None
                else primary["game_file_hashes"]
            )
            primary_required = list(primary["required_game_ids"])
            primary_per_game = primary["per_game_runs"]
            primary_leaderboard = primary["leaderboard"]
            primary_partial = primary["partial_leaderboard"]
        else:
            primary_hashes = explicit_hashes if explicit_hashes is not None else {}
            if (
                suite_version is not None
                and manifest_games_by_version is not None
                and suite_version in manifest_games_by_version
            ):
                fallback_excluded = (
                    OPT_IN_ONLY_GAMES
                    if explicit_hashes is None
                    and rules_version is not None
                    and is_v2_scoring_rules(rules_version)
                    else frozenset()
                )
                primary_required = sorted(
                    (set(primary_hashes) | set(manifest_games_by_version[suite_version]))
                    - fallback_excluded
                )
            else:
                primary_required = sorted(primary_hashes)
            primary_per_game = []
            primary_leaderboard = []
            primary_partial = []

        return {
            "suite_version": suite_version,
            "rules_version": rules_version,
            "game_file_hashes": primary_hashes,
            "required_game_ids": primary_required,
            "per_game_runs": primary_per_game,
            "leaderboard": primary_leaderboard,
            "partial_leaderboard": primary_partial,
            "groups": groups,
        }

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

        if self._benchmark_ver != 2:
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

        return {
            "benchmark_version": 2,
            "suite_version": suite_version,
            "rules_version": rules_version,
            "suite_manifest_hash": suite_manifest_hash or "",
            "game_file_hashes": dict(sorted(game_file_hashes.items())) if game_file_hashes else {},
            "required_game_ids": list(core_ids),
            "opt_in_game_ids": list(opt_in_ids),
            "per_game_runs": [],
            "leaderboard": [],
            "partial_leaderboard": [],
            "opt_in_leaderboard": [],
            "groups": [],
        }

    def import_legacy_dir(self, results_dir: Path | str) -> dict[str, int]:
        """Idempotently import legacy results/*.json files marked ``has_replay=0``."""
        root = Path(results_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Legacy results directory not found: {root}")

        parsed_runs: list[dict[str, Any]] = []
        invalid = 0
        for json_path in sorted(root.rglob("*.json")):
            if not json_path.is_file():
                continue
            parsed = _parse_legacy_result_file(json_path)
            if parsed is None:
                invalid += 1
            else:
                parsed_runs.append(parsed)

        stats: dict[str, int] = {
            "imported": 0,
            "skipped": 0,
            "invalid": invalid,
            "attempts_imported": 0,
            "attempts_skipped": 0,
        }
        if not parsed_runs:
            return stats

        self._enqueue(self._do_import_legacy_runs, parsed_runs, stats)
        self.flush()
        return stats

    @staticmethod
    def _do_import_legacy_runs(
        conn: sqlite3.Connection,
        parsed_runs: list[dict[str, Any]],
        out_stats: dict[str, int],
    ) -> None:
        imported = 0
        skipped = 0
        attempts_imported = 0
        attempts_skipped = 0

        for run in parsed_runs:
            run_id = run["run_id"]
            exists = conn.execute(
                "SELECT 1 FROM runs WHERE run_id = ?;", (run_id,)
            ).fetchone()
            if exists is not None:
                skipped += 1
                attempts_skipped += len(run["attempts"])
                continue

            conn.execute(
                """
                INSERT OR IGNORE INTO batches (
                    batch_id, started_at, finished_at, status, suite_type, suite_id,
                    games_json, models_json, ranking_json, cli_args_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run["batch_id"],
                    run["timestamp"],
                    run["timestamp"],
                    "legacy_imported",
                    "legacy",
                    "legacy",
                    json.dumps([run["game_id"]], ensure_ascii=False),
                    json.dumps(
                        [{"model": run["model"], "thinking": "none"}],
                        ensure_ascii=False,
                    ),
                    None,
                    None,
                ),
            )
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, batch_id, game_id, model, llm_type, thinking,
                    suite_type, suite_id, suite_version, rules_version,
                    game_file_hash, suite_manifest_hash, is_complete,
                    started_at, finished_at, status,
                    passed_count, total_count, weighted_score, max_weighted_score,
                    total_input_tokens, cache_read_tokens, cache_creation_tokens,
                    total_output_tokens, total_duration_ms, total_steps, truncated_levels
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                );
                """,
                (
                    run_id,
                    run["batch_id"],
                    run["game_id"],
                    run["model"],
                    "",
                    "none",
                    "legacy",
                    "legacy",
                    "legacy",
                    "legacy",
                    "legacy",
                    "",
                    0,
                    run["timestamp"],
                    run["timestamp"],
                    "legacy_imported",
                    run["passed_count"],
                    run["total_count"],
                    run["weighted_score"],
                    run["max_weighted_score"],
                    0,
                    0,
                    0,
                    0,
                    run["total_duration_ms"],
                    run["total_steps"],
                    0,
                ),
            )
            for att in run["attempts"]:
                conn.execute(
                    """
                    INSERT INTO level_attempts (
                        attempt_id, run_id, game_id, level_id, puzzle_hash, tier,
                        passed, score, terminal, steps, tool_calls, chances_used,
                        input_tokens, cache_read_tokens, cache_creation_tokens,
                        output_tokens, duration_ms, truncated_turns,
                        replay_relpath, raw_log_relpath, extra_metrics_json,
                        started_at, finished_at, has_replay
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?
                    );
                    """,
                    (
                        att["attempt_id"],
                        att["run_id"],
                        att["game_id"],
                        att["level_id"],
                        att["puzzle_hash"],
                        att["tier"],
                        att["passed_int"],
                        att["score"],
                        att["terminal"],
                        att["steps"],
                        att["tool_calls"],
                        att["chances_used"],
                        0,
                        0,
                        0,
                        0,
                        att["duration_ms"],
                        0,
                        None,
                        None,
                        att["extra_json"],
                        att["started_at"],
                        att["finished_at"],
                        0,
                    ),
                )
            imported += 1
            attempts_imported += len(run["attempts"])

        out_stats["imported"] = imported
        out_stats["skipped"] = skipped
        out_stats["attempts_imported"] = attempts_imported
        out_stats["attempts_skipped"] = attempts_skipped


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
        self, run_id: str, attempt: V2LevelAttemptRecord
    ) -> None:
        terminal_val = TerminalReason(attempt.terminal).value
        self._db.record_attempt(
            attempt.attempt_id,
            run_id=run_id,
            game_id=attempt.game_id,
            level_id=attempt.level_id,
            puzzle_hash=attempt.puzzle_hash,
            tier=attempt.tier,
            passed=attempt.passed,
            score=attempt.score_delta,
            terminal=terminal_val,
            steps=attempt.steps,
            tool_calls=attempt.reflection_calls,
            chances_used=attempt.reset_count,
            input_tokens=attempt.input_tokens,
            cache_read_tokens=attempt.cache_read_tokens,
            cache_creation_tokens=attempt.cache_creation_tokens,
            output_tokens=attempt.output_tokens,
            duration_ms=attempt.duration_ms,
            truncated_turns=int(getattr(attempt, "truncated_turns", 0)),
            replay_relpath=attempt.replay_path or None,
            raw_log_relpath=attempt.log_path or None,
            started_at=getattr(attempt, "started_at", "") or None,
            finished_at=getattr(attempt, "finished_at", "") or None,
            has_replay=True,
            level_index=attempt.level_index,
            ref_steps=attempt.ref_steps,
            oae_efficiency=attempt.oae_efficiency,
            reflection_calls=attempt.reflection_calls,
            reset_count=attempt.reset_count,
        )

    def on_episode_checkpoint(
        self, run_id: str, checkpoint: EpisodeCheckpoint
    ) -> None:
        self._db.save_episode_checkpoint(run_id, checkpoint)

    def on_episode_finished(self, episode: EpisodeResult) -> None:
        stop_is_terminal = episode.stop_reason in V2_COMPLETE_STOP_REASONS
        is_complete = bool(episode.is_complete) and stop_is_terminal
        status = "complete" if stop_is_terminal else episode.stop_reason
        ckpt_json = (
            json.dumps(asdict(episode.checkpoint), ensure_ascii=False)
            if episode.checkpoint is not None
            else None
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
