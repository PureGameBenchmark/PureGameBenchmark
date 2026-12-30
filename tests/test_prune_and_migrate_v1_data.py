from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "prune_and_migrate_v1_data.py"

SCHEMA_SQL = """
CREATE TABLE batches (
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
CREATE TABLE runs (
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
CREATE TABLE level_attempts (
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
CREATE TABLE schema_meta (
    version INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE renamed_model_prices (
    model TEXT PRIMARY KEY NOT NULL,
    input_price_per_1m REAL NOT NULL,
    output_price_per_1m REAL NOT NULL
);
"""


def _run_cli(source_dir: Path, target_dir: Path, *, apply: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--source-data-dir",
        str(source_dir),
        "--target-data-dir",
        str(target_dir),
    ]
    if apply:
        cmd.append("--apply")
    # Clean env with no PYTHONPATH ensures script relies strictly on stdlib.
    env = {"PATH": os.environ.get("PATH", "")}
    return subprocess.run(cmd, cwd=str(target_dir.parent), env=env, capture_output=True, text=True)


def _create_base_db(source_dir: Path, *, wal: bool = False, extra_run_cols: str = "") -> sqlite3.Connection:
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "logs").mkdir(exist_ok=True)
    (source_dir / "replays").mkdir(exist_ok=True)
    db_path = source_dir / "benchmark.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_SQL)
    if extra_run_cols:
        conn.execute(f"ALTER TABLE runs ADD COLUMN {extra_run_cols}")
    conn.execute("INSERT INTO schema_meta VALUES (1, '2026-12-01T00:00:00Z')")
    conn.execute("INSERT INTO renamed_model_prices VALUES ('m-alias', 1.5, 6.0)")
    conn.commit()
    if wal:
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


def _add_batch(
    conn: sqlite3.Connection,
    batch_id: str,
    games: list[str],
    *,
    models: list[str] | None = None,
    ranking: list[dict] | None = None,
    suite_type: str = "official",
) -> None:
    conn.execute(
        """
        INSERT INTO batches (batch_id, started_at, finished_at, status, suite_type, suite_id,
                             games_json, models_json, ranking_json, cli_args_json)
        VALUES (?, '2026-12-01T00:00:00Z', '2026-12-01T01:00:00Z', 'complete', ?, 'official-v1',
                ?, ?, ?, '{}')
        """,
        (
            batch_id,
            suite_type,
            json.dumps(games),
            json.dumps(models or ["model-a"]),
            json.dumps(ranking) if ranking is not None else None,
        ),
    )


def _add_run(
    conn: sqlite3.Connection,
    run_id: str,
    batch_id: str,
    game_id: str,
    *,
    model: str = "model-a",
    llm_type: str = "openai_completion",
    thinking: str = "high",
    suite_type: str = "official",
    rules_version: str = "2.0",
    is_complete: int = 1,
    status: str = "complete",
    started_at: str = "2026-12-01T00:00:00Z",
    finished_at: str | None = "2026-12-01T00:10:00Z",
) -> None:
    conn.execute(
        """
        INSERT INTO runs (
            run_id, batch_id, game_id, model, llm_type, thinking, suite_type, suite_id,
            suite_version, rules_version, game_file_hash, suite_manifest_hash, is_complete,
            started_at, finished_at, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'official-v1', 'v1.3', ?, 'ghash', 'mhash', ?, ?, ?, ?)
        """,
        (
            run_id,
            batch_id,
            game_id,
            model,
            llm_type,
            thinking,
            suite_type,
            rules_version,
            is_complete,
            started_at,
            finished_at,
            status,
        ),
    )


def _add_attempt(
    conn: sqlite3.Connection,
    source_dir: Path,
    attempt_id: str,
    run_id: str,
    game_id: str,
    *,
    level_id: str = "v2-s1-01",
    raw_log_relpath: str | None = None,
    replay_relpath: str | None = None,
    has_replay: int = 1,
    create_log: bool = True,
    create_replay: bool = True,
) -> None:
    log_rel = raw_log_relpath if raw_log_relpath is not None else f"logs/{attempt_id}.jsonl"
    rep_rel = replay_relpath if replay_relpath is not None else f"replays/{attempt_id}.json"
    conn.execute(
        """
        INSERT INTO level_attempts (
            attempt_id, run_id, game_id, level_id, puzzle_hash, tier, passed, score, terminal,
            replay_relpath, raw_log_relpath, started_at, finished_at, has_replay
        ) VALUES (?, ?, ?, ?, 'phash', 'easy', 1, 10.0, 'solved', ?, ?,
                  '2026-12-01T00:01:00Z', '2026-12-01T00:02:00Z', ?)
        """,
        (attempt_id, run_id, game_id, level_id, replay_relpath, raw_log_relpath, has_replay),
    )
    if create_log:
        log_path = source_dir / log_rel
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text('{"event":"ok"}\n', encoding="utf-8")
    if create_replay and has_replay != 0:
        rep_path = source_dir / rep_rel
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text('{"frames":[]}\n', encoding="utf-8")


def _snapshot_dir(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_dry_run_reports_counts_without_touching_source_or_creating_target(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir)
    _add_batch(conn, "b-keep", ["sokoban"])
    _add_batch(conn, "b-drop", ["cube"])
    _add_run(conn, "r-keep", "b-keep", "sokoban", status="eco_assumed")
    _add_run(conn, "r-drop", "b-drop", "cube", status="interrupted", is_complete=0)
    _add_attempt(conn, source_dir, "a-keep", "r-keep", "sokoban")
    _add_attempt(conn, source_dir, "a-drop", "r-drop", "cube")
    # Orphan files on disk
    (source_dir / "logs" / "orphan.jsonl").write_text("{}\n", encoding="utf-8")
    (source_dir / "replays" / "orphan.json").write_text("{}\n", encoding="utf-8")
    conn.commit()
    conn.close()

    before = _snapshot_dir(source_dir)
    proc = _run_cli(source_dir, target_dir, apply=False)
    after = _snapshot_dir(source_dir)

    assert proc.returncode == 0, proc.stderr
    assert before == after
    assert not target_dir.exists()
    out = proc.stdout
    assert "DRY-RUN" in out
    assert "runs: 2 -> 1" in out
    assert "batches: 2 -> 1" in out
    assert "level_attempts: 2 -> 1" in out
    assert "logs: 3 -> 1" in out
    assert "replays: 3 -> 1" in out


def test_dry_run_dedups_by_model_thinking_agent_label_and_game(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir)
    _add_batch(conn, "b1", ["sokoban"])
    # Two API llm_types both map to PGB (same model/thinking/game) -> dedup to 1.
    _add_run(conn, "r-pgb-old", "b1", "sokoban", llm_type="openai_completion", finished_at="2026-12-01T01:00:00Z")
    _add_run(conn, "r-pgb-new", "b1", "sokoban", llm_type=" Anthropic_Message ", finished_at="2026-12-01T02:00:00Z")
    # Distinct thinking -> kept separately (2).
    _add_run(conn, "r-pgb-low", "b1", "sokoban", llm_type="openai_completion", thinking="low")
    # Distinct agent labels Claude and Codex -> kept separately (3, 4).
    _add_run(conn, "r-claude-old", "b1", "sokoban", llm_type="claude_code_cli", finished_at="2026-12-01T01:00:00Z")
    _add_run(conn, "r-claude-new", "b1", "sokoban", llm_type=" CLAUDE_CODE_CLI ", finished_at="2026-12-01T03:00:00Z")
    _add_run(conn, "r-codex", "b1", "sokoban", llm_type="codex_cli")
    # Non-official and incomplete runs excluded.
    _add_run(conn, "r-custom", "b1", "sokoban", suite_type="custom", model="other")
    _add_run(conn, "r-incomp", "b1", "sokoban", is_complete=0, model="other2")
    conn.commit()
    conn.close()

    proc = _run_cli(source_dir, target_dir, apply=False)
    assert proc.returncode == 0, proc.stderr
    assert "runs: 8 -> 4 (pruned 4)" in proc.stdout


def test_rejects_witnessbench_rules_version(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir)
    _add_batch(conn, "b1", ["sokoban"])
    _add_run(conn, "r-wb", "b1", "sokoban", rules_version="v2-oae-1.0")
    conn.commit()
    conn.close()

    proc = _run_cli(source_dir, target_dir, apply=False)
    assert proc.returncode != 0
    assert "WitnessBench" in proc.stderr
    assert not target_dir.exists()


def test_rejects_witnessbench_benchmark_version_2_and_allows_v2_s1_level_id(tmp_path: Path) -> None:
    source_bad = tmp_path / "source_bad"
    conn_bad = _create_base_db(source_bad, extra_run_cols="benchmark_version INTEGER NOT NULL DEFAULT 1")
    _add_batch(conn_bad, "b1", ["sokoban"])
    _add_run(conn_bad, "r-wb", "b1", "sokoban")
    conn_bad.execute("UPDATE runs SET benchmark_version = 2 WHERE run_id = 'r-wb'")
    conn_bad.commit()
    conn_bad.close()

    proc_bad = _run_cli(source_bad, tmp_path / "target_bad", apply=False)
    assert proc_bad.returncode != 0
    assert "WitnessBench" in proc_bad.stderr

    # Legal v1 sokoban level_id starting with "v2-s1-" must NOT trigger rejection.
    source_ok = tmp_path / "source_ok"
    conn_ok = _create_base_db(source_ok, extra_run_cols="benchmark_version INTEGER NOT NULL DEFAULT 1")
    _add_batch(conn_ok, "b1", ["sokoban"])
    _add_run(conn_ok, "r-ok", "b1", "sokoban")
    _add_attempt(conn_ok, source_ok, "a-ok", "r-ok", "sokoban", level_id="v2-s1-01")
    conn_ok.commit()
    conn_ok.close()

    proc_ok = _run_cli(source_ok, tmp_path / "target_ok", apply=False)
    assert proc_ok.returncode == 0, proc_ok.stderr


def test_apply_migrates_wal_db_atomically_with_integrity_and_batch_repair(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir, wal=True)
    # Keep a reader open so committed WAL pages remain in benchmark.db-wal.
    reader = sqlite3.connect(str(source_dir / "benchmark.db"))
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM runs").fetchone()

    _add_batch(
        conn,
        "b-partial",
        ["sokoban", "cube"],
        ranking=[{"rank": 1, "model": "m-old"}, {"rank": 2, "model": "m-keep"}],
    )
    _add_batch(conn, "b-orphan", ["loopy"])
    _add_batch(conn, "b-intact", ["pattern"], ranking=[{"rank": 1, "model": "m-keep"}])

    # Partial batch: cube run pruned (interrupted); sokoban kept run wins.
    _add_run(conn, "r-cube-drop", "b-partial", "cube", model="m-old", status="interrupted", is_complete=0)
    # Tie-break 1: finished_at missing falls back to started_at (newer than r-soko-old).
    _add_run(
        conn,
        "r-soko-old",
        "b-partial",
        "sokoban",
        model="m-keep",
        started_at="2026-12-01T00:00:00Z",
        finished_at="2026-12-01T01:00:00Z",
    )
    _add_run(
        conn,
        "r-soko-new",
        "b-partial",
        "sokoban",
        model="m-keep",
        started_at="2026-12-01T02:00:00Z",
        finished_at=None,
    )
    # Orphan batch run (non-official).
    _add_run(conn, "r-orphan", "b-orphan", "loopy", suite_type="custom")
    # Tie-break 2: identical timestamp breaks by run_id descending ("r-pat-b" > "r-pat-a").
    _add_run(
        conn,
        "r-pat-a",
        "b-orphan",
        "pattern",
        model="m-keep",
        started_at="2026-12-01T03:00:00Z",
        finished_at="2026-12-01T04:00:00Z",
    )
    _add_run(
        conn,
        "r-pat-b",
        "b-intact",
        "pattern",
        model="m-keep",
        started_at="2026-12-01T03:00:00Z",
        finished_at="2026-12-01T04:00:00Z",
    )

    # Two retry attempts on the same level for kept run r-soko-new: both must survive.
    # First uses fallback NULL relpaths; second uses explicit relpaths and has_replay=0.
    _add_attempt(conn, source_dir, "a-retry-1", "r-soko-new", "sokoban", level_id="v2-s1-01")
    _add_attempt(
        conn,
        source_dir,
        "a-retry-2",
        "r-soko-new",
        "sokoban",
        level_id="v2-s1-01",
        raw_log_relpath="logs/a-retry-2.jsonl",
        replay_relpath="replays/a-retry-2.json",
        has_replay=0,
        create_replay=False,
    )
    _add_attempt(
        conn,
        source_dir,
        "a-pat-b",
        "r-pat-b",
        "pattern",
        raw_log_relpath="logs/a-pat-b.jsonl",
        replay_relpath="replays/a-pat-b.json",
    )
    _add_attempt(conn, source_dir, "a-dropped", "r-cube-drop", "cube")
    (source_dir / "logs" / "orphan.jsonl").write_text("{}\n", encoding="utf-8")
    (source_dir / "replays" / "orphan.json").write_text("{}\n", encoding="utf-8")
    conn.commit()
    conn.close()

    wal_path = source_dir / "benchmark.db-wal"
    assert wal_path.exists() and wal_path.stat().st_size > 0
    src_db_before = (
        (source_dir / "benchmark.db").read_bytes(),
        (source_dir / "benchmark.db").stat().st_mtime_ns,
    )
    src_wal_before = (wal_path.read_bytes(), wal_path.stat().st_mtime_ns)
    src_logs_before = _snapshot_dir(source_dir / "logs")
    src_reps_before = _snapshot_dir(source_dir / "replays")

    try:
        proc = _run_cli(source_dir, target_dir, apply=True)
        assert proc.returncode == 0, proc.stderr
        assert "[APPLY]" in proc.stdout

        # Source DB, WAL, logs, and replays remain completely untouched (checked before reader closes & auto-checkpoints).
        assert (
            (source_dir / "benchmark.db").read_bytes(),
            (source_dir / "benchmark.db").stat().st_mtime_ns,
        ) == src_db_before
        assert (wal_path.read_bytes(), wal_path.stat().st_mtime_ns) == src_wal_before
        assert _snapshot_dir(source_dir / "logs") == src_logs_before
        assert _snapshot_dir(source_dir / "replays") == src_reps_before
    finally:
        reader.close()

    # Target directory has benchmark_v1.db cleanly with no temp/WAL/SHM leftovers.
    target_db = target_dir / "benchmark_v1.db"
    assert target_db.is_file()
    assert not any(target_dir.glob("*tmp*"))
    assert not Path(f"{target_db}-wal").exists()
    assert not Path(f"{target_db}-shm").exists()

    tconn = sqlite3.connect(str(target_db))
    tconn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in tconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert tables == {"batches", "runs", "level_attempts", "schema_meta", "renamed_model_prices"}
        assert tconn.execute("SELECT COUNT(*) FROM schema_meta").fetchone()[0] == 1
        assert tconn.execute("SELECT COUNT(*) FROM renamed_model_prices").fetchone()[0] == 1
        assert tconn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert [r[0] for r in tconn.execute("PRAGMA integrity_check").fetchall()] == ["ok"]

        kept_runs = {r[0] for r in tconn.execute("SELECT run_id FROM runs").fetchall()}
        assert kept_runs == {"r-soko-new", "r-pat-b"}

        kept_attempts = {
            r["attempt_id"]: (r["raw_log_relpath"], r["replay_relpath"])
            for r in tconn.execute(
                "SELECT attempt_id, raw_log_relpath, replay_relpath FROM level_attempts"
            ).fetchall()
        }
        assert set(kept_attempts) == {"a-retry-1", "a-retry-2", "a-pat-b"}
        # SQL relative paths are not rewritten.
        assert kept_attempts["a-retry-1"] == (None, None)
        assert kept_attempts["a-retry-2"] == ("logs/a-retry-2.jsonl", "replays/a-retry-2.json")

        batches = {
            r["batch_id"]: (json.loads(r["games_json"]), r["ranking_json"])
            for r in tconn.execute("SELECT batch_id, games_json, ranking_json FROM batches").fetchall()
        }
        assert set(batches) == {"b-partial", "b-intact"}
        assert batches["b-partial"] == (["sokoban"], None)
        assert batches["b-intact"][0] == ["pattern"]
        assert batches["b-intact"][1] is not None
    finally:
        tconn.close()

    assert sorted(p.name for p in (target_dir / "logs").iterdir()) == [
        "a-pat-b.jsonl",
        "a-retry-1.jsonl",
        "a-retry-2.jsonl",
    ]
    assert sorted(p.name for p in (target_dir / "replays").iterdir()) == [
        "a-pat-b.json",
        "a-retry-1.json",
    ]


def test_apply_refuses_to_overwrite_existing_target_db(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir)
    _add_batch(conn, "b1", ["sokoban"])
    _add_run(conn, "r1", "b1", "sokoban")
    conn.commit()
    conn.close()

    target_dir.mkdir(parents=True)
    target_db = target_dir / "benchmark_v1.db"
    target_db.write_bytes(b"existing-sentinel")

    proc = _run_cli(source_dir, target_dir, apply=True)
    assert proc.returncode != 0
    assert "already exists" in proc.stderr
    assert target_db.read_bytes() == b"existing-sentinel"
    assert not any(target_dir.glob("*tmp*"))


def test_apply_fails_atomically_on_missing_log_then_succeeds_on_rerun(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir)
    _add_batch(conn, "b1", ["sokoban"])
    _add_run(conn, "r1", "b1", "sokoban")
    _add_attempt(conn, source_dir, "a1", "r1", "sokoban", create_log=False, create_replay=True)
    conn.commit()
    conn.close()

    proc_fail = _run_cli(source_dir, target_dir, apply=True)
    assert proc_fail.returncode != 0
    assert "Missing referenced log file" in proc_fail.stderr
    assert not (target_dir / "benchmark_v1.db").exists()
    assert not any(target_dir.glob("*tmp*"))

    (source_dir / "logs" / "a1.jsonl").write_text('{"event":"restored"}\n', encoding="utf-8")
    proc_ok = _run_cli(source_dir, target_dir, apply=True)
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert (target_dir / "benchmark_v1.db").is_file()
    assert (target_dir / "logs" / "a1.jsonl").is_file()


def test_apply_fails_atomically_on_missing_replay_then_succeeds_on_rerun(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target_v1"
    conn = _create_base_db(source_dir)
    _add_batch(conn, "b1", ["sokoban"])
    _add_run(conn, "r1", "b1", "sokoban")
    _add_attempt(conn, source_dir, "a1", "r1", "sokoban", has_replay=1, create_log=True, create_replay=False)
    conn.commit()
    conn.close()

    proc_fail = _run_cli(source_dir, target_dir, apply=True)
    assert proc_fail.returncode != 0
    assert "Missing referenced replay file" in proc_fail.stderr
    assert not (target_dir / "benchmark_v1.db").exists()
    assert not any(target_dir.glob("*tmp*"))

    (source_dir / "replays" / "a1.json").write_text('{"frames":[]}\n', encoding="utf-8")
    proc_ok = _run_cli(source_dir, target_dir, apply=True)
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert (target_dir / "benchmark_v1.db").is_file()
    assert (target_dir / "replays" / "a1.json").is_file()




