#!/usr/bin/env python3
"""Read-only scanner and atomic migrator for legacy PureGameBenchmark v1 data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DATA_DIR = REPO_ROOT / "data"
DEFAULT_TARGET_DATA_DIR = REPO_ROOT / "data" / "v1"


@dataclass(frozen=True)
class MigrationPlan:
    runs_before: int
    runs_after: int
    batches_before: int
    batches_after: int
    attempts_before: int
    attempts_after: int
    logs_before: int
    replays_before: int
    pruned_run_ids: list[str]
    pruned_batch_ids: list[str]
    partial_batch_games: dict[str, str]
    kept_log_relpaths: list[str]
    kept_replay_relpaths: list[str]
    missing_log_relpaths: list[str]
    missing_replay_relpaths: list[str]


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _agent_label_for_llm_type(llm_type: str | None) -> str:
    val = (llm_type or "").strip().lower()
    if val == "claude_code_cli":
        return "Claude"
    if val == "codex_cli":
        return "Codex"
    return "PGB"


def _select_kept_runs(all_runs: list[sqlite3.Row]) -> list[sqlite3.Row]:
    candidates = [
        r
        for r in all_runs
        if r["status"] in ("complete", "eco_assumed")
        and r["is_complete"] == 1
        and r["suite_type"] == "official"
    ]
    if candidates:
        has_bv = "benchmark_version" in set(candidates[0].keys())
        for r in candidates:
            if r["rules_version"] == "v2-oae-1.0" or (has_bv and r["benchmark_version"] == 2):
                raise ValueError(
                    f"WitnessBench run detected in candidate set (run_id={r['run_id']}); refusing v1 migration."
                )
    groups: dict[tuple[str, str, str, str], tuple[tuple[str, str], sqlite3.Row]] = {}
    for r in candidates:
        key = (r["model"], r["thinking"], _agent_label_for_llm_type(r["llm_type"]), r["game_id"])
        order = (r["finished_at"] or r["started_at"] or "", r["run_id"])
        if key not in groups or order > groups[key][0]:
            groups[key] = (order, r)
    return [entry[1] for entry in groups.values()]


def _count_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.rglob("*") if p.is_file())


def _build_plan(conn: sqlite3.Connection, source_dir: Path) -> MigrationPlan:
    all_runs = conn.execute("SELECT * FROM runs").fetchall()
    all_batch_ids = [r[0] for r in conn.execute("SELECT batch_id FROM batches").fetchall()]
    all_attempts = conn.execute("SELECT * FROM level_attempts").fetchall()

    kept_runs = _select_kept_runs(all_runs)
    kept_run_ids = {r["run_id"] for r in kept_runs}
    kept_batch_ids = {r["batch_id"] for r in kept_runs}
    pruned_run_ids = [r["run_id"] for r in all_runs if r["run_id"] not in kept_run_ids]
    pruned_batch_ids = [bid for bid in all_batch_ids if bid not in kept_batch_ids]

    runs_by_batch: dict[str, list[sqlite3.Row]] = {}
    kept_by_batch: dict[str, list[sqlite3.Row]] = {}
    for r in all_runs:
        runs_by_batch.setdefault(r["batch_id"], []).append(r)
        if r["run_id"] in kept_run_ids:
            kept_by_batch.setdefault(r["batch_id"], []).append(r)

    partial_batch_games = {
        bid: json.dumps(sorted({r["game_id"] for r in kept_rows}))
        for bid, kept_rows in kept_by_batch.items()
        if len(kept_rows) < len(runs_by_batch[bid])
    }

    kept_attempts = [a for a in all_attempts if a["run_id"] in kept_run_ids]
    has_replay_col = bool(kept_attempts) and "has_replay" in set(kept_attempts[0].keys())
    kept_logs = sorted({a["raw_log_relpath"] or f"logs/{a['attempt_id']}.jsonl" for a in kept_attempts})
    kept_replays = sorted(
        {
            a["replay_relpath"] or f"replays/{a['attempt_id']}.json"
            for a in kept_attempts
            if not has_replay_col or a["has_replay"] != 0
        }
    )
    missing_logs = [rel for rel in kept_logs if not (source_dir / rel).is_file()]
    missing_replays = [rel for rel in kept_replays if not (source_dir / rel).is_file()]

    return MigrationPlan(
        runs_before=len(all_runs),
        runs_after=len(kept_runs),
        batches_before=len(all_batch_ids),
        batches_after=len(kept_batch_ids),
        attempts_before=len(all_attempts),
        attempts_after=len(kept_attempts),
        logs_before=_count_files(source_dir / "logs"),
        replays_before=_count_files(source_dir / "replays"),
        pruned_run_ids=pruned_run_ids,
        pruned_batch_ids=pruned_batch_ids,
        partial_batch_games=partial_batch_games,
        kept_log_relpaths=kept_logs,
        kept_replay_relpaths=kept_replays,
        missing_log_relpaths=missing_logs,
        missing_replay_relpaths=missing_replays,
    )


def _print_report(mode: str, plan: MigrationPlan) -> None:
    print(f"[{mode}]")
    print(f"runs: {plan.runs_before} -> {plan.runs_after} (pruned {plan.runs_before - plan.runs_after})")
    print(
        f"batches: {plan.batches_before} -> {plan.batches_after} "
        f"(pruned {plan.batches_before - plan.batches_after}, partial {len(plan.partial_batch_games)})"
    )
    print(
        f"level_attempts: {plan.attempts_before} -> {plan.attempts_after} "
        f"(pruned {plan.attempts_before - plan.attempts_after})"
    )
    print(
        f"logs: {plan.logs_before} -> {len(plan.kept_log_relpaths)} "
        f"(pruned {plan.logs_before - len(plan.kept_log_relpaths)}, missing {len(plan.missing_log_relpaths)})"
    )
    print(
        f"replays: {plan.replays_before} -> {len(plan.kept_replay_relpaths)} "
        f"(pruned {plan.replays_before - len(plan.kept_replay_relpaths)}, missing {len(plan.missing_replay_relpaths)})"
    )


def _remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def _copy_verified_files(source_dir: Path, target_dir: Path, relpaths: list[str], kind: str) -> None:
    for rel in relpaths:
        src = source_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing referenced {kind} file: {src}")
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        if not dest.is_file():
            raise RuntimeError(f"Failed to verify copied {kind} file: {dest}")


def _apply_migration(source_dir: Path, source_db: Path, target_dir: Path, target_db: Path) -> MigrationPlan:
    if target_db.exists():
        raise FileExistsError(f"Target database already exists: {target_db}")

    target_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=".benchmark_v1.", suffix=".tmp.db")
    os.close(fd)
    tmp_db = Path(tmp_name)
    tmp_conn: sqlite3.Connection | None = None
    src_conn: sqlite3.Connection | None = None
    try:
        src_conn = _connect_readonly(source_db)
        tmp_conn = sqlite3.connect(str(tmp_db), isolation_level=None)
        tmp_conn.row_factory = sqlite3.Row
        src_conn.backup(tmp_conn)
        src_conn.close()
        src_conn = None

        plan = _build_plan(tmp_conn, source_dir)

        tmp_conn.execute("PRAGMA foreign_keys = ON")
        tmp_conn.execute("BEGIN")
        try:
            tmp_conn.executemany(
                "DELETE FROM level_attempts WHERE run_id = ?",
                [(rid,) for rid in plan.pruned_run_ids],
            )
            tmp_conn.executemany(
                "DELETE FROM runs WHERE run_id = ?",
                [(rid,) for rid in plan.pruned_run_ids],
            )
            tmp_conn.executemany(
                "DELETE FROM batches WHERE batch_id = ?",
                [(bid,) for bid in plan.pruned_batch_ids],
            )
            tmp_conn.executemany(
                "UPDATE batches SET games_json = ?, ranking_json = NULL WHERE batch_id = ?",
                [(games_json, bid) for bid, games_json in plan.partial_batch_games.items()],
            )
            tmp_conn.execute("COMMIT")
        except Exception:
            tmp_conn.execute("ROLLBACK")
            raise

        tmp_conn.execute("VACUUM")
        fk_errors = tmp_conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:
            raise RuntimeError(f"foreign_key_check failed: {len(fk_errors)} violation(s)")
        integrity = [r[0] for r in tmp_conn.execute("PRAGMA integrity_check").fetchall()]
        if integrity != ["ok"]:
            raise RuntimeError(f"integrity_check failed: {integrity}")

        journal_mode = tmp_conn.execute("PRAGMA journal_mode").fetchone()[0]
        if str(journal_mode).lower() != "delete":
            tmp_conn.execute("PRAGMA journal_mode = DELETE")

        _copy_verified_files(source_dir, target_dir, plan.kept_log_relpaths, "log")
        _copy_verified_files(source_dir, target_dir, plan.kept_replay_relpaths, "replay")

        tmp_conn.close()
        tmp_conn = None

        for suffix in ("-wal", "-shm"):
            if Path(f"{tmp_db}{suffix}").exists():
                raise RuntimeError(f"Residual SQLite sidecar exists before rename: {tmp_db}{suffix}")

        os.replace(tmp_db, target_db)
        return plan
    except Exception:
        if tmp_conn is not None:
            tmp_conn.close()
        if src_conn is not None:
            src_conn.close()
        for path in (tmp_db, Path(f"{tmp_db}-wal"), Path(f"{tmp_db}-shm")):
            _remove_if_exists(path)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune and migrate v1 benchmark data.")
    parser.add_argument("--source-data-dir", type=Path, default=DEFAULT_SOURCE_DATA_DIR)
    parser.add_argument("--target-data-dir", type=Path, default=DEFAULT_TARGET_DATA_DIR)
    parser.add_argument("--apply", action="store_true", help="Write migrated v1 data atomically.")
    args = parser.parse_args(argv)

    source_dir: Path = args.source_data_dir
    target_dir: Path = args.target_data_dir
    source_db = source_dir / "benchmark.db"
    if not source_db.is_file():
        print(f"Error: source database not found: {source_db}", file=sys.stderr)
        return 1

    try:
        if args.apply:
            plan = _apply_migration(source_dir, source_db, target_dir, target_dir / "benchmark_v1.db")
            _print_report("APPLY", plan)
        else:
            conn = _connect_readonly(source_db)
            try:
                plan = _build_plan(conn, source_dir)
            finally:
                conn.close()
            _print_report("DRY-RUN", plan)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
