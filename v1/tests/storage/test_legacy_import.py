"""Tests for schema_meta v2 migration and idempotent legacy results import."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from puregamebench.cli import main as cli_main
from puregamebench.storage import SCHEMA_VERSION, BenchmarkDB
from puregamebench.storage.exporter import export_static_site

_V1_SCHEMA_SQL = """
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
    finished_at TEXT
);

CREATE TABLE schema_meta (
    version INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL
);
"""


def _write_sample_legacy_dir(root: Path) -> None:
    """Create realistic nested + flat legacy results JSON files plus invalid noise."""
    (root / "sokoban").mkdir(parents=True, exist_ok=True)
    (root / "cube").mkdir(parents=True, exist_ok=True)
    (root / "bridge_lab").mkdir(parents=True, exist_ok=True)

    # Nested sokoban file
    (root / "sokoban" / "20261123_213551_gpt-6.2-sol.json").write_text(
        json.dumps(
            {
                "module": "sokoban",
                "model": "gpt-6.2-sol",
                "timestamp": "2026-11-23T21:35:51",
                "levels": [
                    {
                        "level_id": "v2-s1-01",
                        "tier": "easy",
                        "passed": True,
                        "chance": 1,
                        "steps": 14,
                        "tool_calls": 2,
                        "duration_ms": 12000,
                        "terminal": "solved",
                    },
                    {
                        "level_id": "v2-s3-01",
                        "tier": "medium",
                        "passed": False,
                        "chance": 3,
                        "steps": 5,
                        "tool_calls": 4,
                        "duration_ms": 141452,
                        "terminal": "out_of_chances",
                    },
                ],
                "summary": {"passed": 1, "total": 2},
            }
        ),
        encoding="utf-8",
    )

    # Nested cube file (uses moves + size)
    (root / "cube" / "20261122_224159_claude-opus-5-5.json").write_text(
        json.dumps(
            {
                "module": "cube",
                "model": "claude-opus-5-5",
                "timestamp": "2026-11-22T22:41:59",
                "levels": [
                    {
                        "level_id": "3x01",
                        "size": 3,
                        "tier": "easy",
                        "passed": True,
                        "moves": 2,
                        "tool_calls": 1,
                        "duration_ms": 14984,
                        "terminal": "solved",
                    }
                ],
                "summary": {"passed": 1, "total": 1},
            }
        ),
        encoding="utf-8",
    )

    # Flat bridge_lab file at root (uses simple/complex tiers, attempts, cost, no terminal)
    (root / "20261124_150226_deepseek-flash.json").write_text(
        json.dumps(
            {
                "module": "bridge_lab",
                "model": "deepseek-flash",
                "timestamp": "2026-11-24T15:02:26",
                "levels": [
                    {
                        "level_id": "resilience",
                        "tier": "simple",
                        "passed": True,
                        "attempts": 2,
                        "cost": 1693.1,
                        "tool_calls": 2,
                        "duration_ms": 429485,
                        "first_failure": None,
                    },
                    {
                        "level_id": "convoy",
                        "tier": "complex",
                        "passed": False,
                        "attempts": 2,
                        "cost": 644.0,
                        "tool_calls": 2,
                        "duration_ms": 1402563,
                        "first_failure": "deck_collapse",
                    },
                ],
                "summary": {"passed": 1, "total": 2},
            }
        ),
        encoding="utf-8",
    )

    # Malformed JSON & non-result JSON files should be skipped cleanly
    (root / "broken.json").write_text("{not valid json", encoding="utf-8")
    (root / "bridge_lab" / "not_a_result.json").write_text(
        json.dumps({"hello": "world"}), encoding="utf-8"
    )


def test_fresh_db_creates_schema_v2_with_has_replay_default_1(tmp_path: Path) -> None:
    db_path = tmp_path / "benchmark.db"
    assert SCHEMA_VERSION == 2

    with BenchmarkDB(db_path) as db:
        assert db.get_schema_version() == 2
        db.upsert_batch("b1", suite_type="official", suite_id="v1.0")
        db.upsert_run("r1", batch_id="b1", game_id="sokoban", model="m1")
        db.record_attempt(
            "a1",
            run_id="r1",
            game_id="sokoban",
            level_id="sokoban-easy-01",
            puzzle_hash="ph1",
            tier="easy",
            passed=True,
            score=1.0,
            terminal="solved",
        )
        attempts = db.query_attempts(run_id="r1")
        assert len(attempts) == 1
        assert attempts[0]["has_replay"] is True

    conn = sqlite3.connect(db_path)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(level_attempts);")]
        assert "has_replay" in cols
        row = conn.execute(
            "SELECT has_replay FROM level_attempts WHERE attempt_id = 'a1';"
        ).fetchone()
        assert row == (1,)
    finally:
        conn.close()


def test_v1_db_migrates_to_v2_and_preserves_existing_rows_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_V1_SCHEMA_SQL)
        conn.execute(
            "INSERT INTO schema_meta (version, created_at) VALUES (1, '2026-12-01T00:00:00Z');"
        )
        conn.execute(
            """
            INSERT INTO batches (batch_id, started_at, status, suite_type, suite_id, games_json, models_json)
            VALUES ('b-old', '2026-12-01T00:00:00Z', 'complete', 'official', 'v0.3', '["sokoban"]', '[]');
            """
        )
        conn.execute(
            """
            INSERT INTO runs (
                run_id, batch_id, game_id, model, llm_type, thinking,
                suite_type, suite_id, suite_version, rules_version,
                game_file_hash, suite_manifest_hash, is_complete,
                started_at, status
            ) VALUES (
                'r-old', 'b-old', 'sokoban', 'm1', 'openai_completion', 'none',
                'official', 'v0.3', 'v0.3', '1.0',
                'gfh', 'smh', 1,
                '2026-12-01T00:00:00Z', 'complete'
            );
            """
        )
        conn.execute(
            """
            INSERT INTO level_attempts (
                attempt_id, run_id, game_id, level_id, puzzle_hash, tier,
                passed, score, terminal, replay_relpath, started_at, finished_at
            ) VALUES (
                'att-old', 'r-old', 'sokoban', 'sokoban-easy-01', 'ph-old', 'easy',
                1, 1.0, 'solved', 'replays/att-old.json',
                '2026-12-01T00:00:00Z', '2026-12-01T00:00:05Z'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    # First open migrates v1 -> v2
    with BenchmarkDB(db_path) as db:
        assert db.get_schema_version() == 2
        attempts = db.query_attempts(run_id="r-old")
        assert len(attempts) == 1
        assert attempts[0]["attempt_id"] == "att-old"
        assert attempts[0]["has_replay"] is True

    # Re-open is completely idempotent
    with BenchmarkDB(db_path) as db:
        assert db.get_schema_version() == 2
        assert len(db.query_attempts(run_id="r-old")) == 1


def test_import_legacy_dir_idempotent_and_isolated_from_official(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    _write_sample_legacy_dir(results_dir)
    db_path = tmp_path / "data" / "benchmark.db"

    with BenchmarkDB(db_path) as db:
        # Also seed an official v1.0 run to verify zero pollution
        db.upsert_batch("b-off", suite_type="official", suite_id="v1.0")
        db.upsert_run(
            "r-off",
            batch_id="b-off",
            game_id="sokoban",
            model="official-model",
            llm_type="openai_completion",
            thinking="none",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="1.0",
            game_file_hash="gfh-official",
            suite_manifest_hash="smh-official",
            expected_count=1,
            passed_count=1,
            total_count=1,
            weighted_score=1.0,
            max_weighted_score=1.0,
            status="complete",
        )
        db.record_attempt(
            "att-off-1",
            run_id="r-off",
            game_id="sokoban",
            level_id="sokoban-easy-01",
            puzzle_hash="ph-off-1",
            tier="easy",
            passed=True,
            score=1.0,
            terminal="solved",
            replay_relpath="replays/att-off-1.json",
        )

        stats1 = db.import_legacy_dir(results_dir)
        assert stats1["imported"] == 3
        assert stats1["skipped"] == 0
        assert stats1["invalid"] == 2
        assert stats1["attempts_imported"] == 5
        assert stats1["attempts_skipped"] == 0

        # Second import MUST be strictly idempotent (zero duplicate batches/runs/attempts)
        stats2 = db.import_legacy_dir(results_dir)
        assert stats2["imported"] == 0
        assert stats2["skipped"] == 3
        assert stats2["invalid"] == 2
        assert stats2["attempts_imported"] == 0
        assert stats2["attempts_skipped"] == 5

        legacy_runs = db.query_all_runs(suite_type="legacy")
        assert len(legacy_runs) == 3
        assert all(r["suite_version"] == "legacy" for r in legacy_runs)
        assert all(r["is_complete"] is False for r in legacy_runs)

        all_attempts = db.query_attempts()
        legacy_attempts = [a for a in all_attempts if a["run_id"] != "r-off"]
        assert len(legacy_attempts) == 5
        assert all(a["has_replay"] is False for a in legacy_attempts)
        assert all(a["replay_relpath"] is None for a in legacy_attempts)

        by_game_level = {(a["game_id"], a["level_id"]): a for a in legacy_attempts}
        assert by_game_level[("cube", "3x01")]["steps"] == 2
        assert json.loads(by_game_level[("cube", "3x01")]["extra_metrics_json"])["size"] == 3
        assert by_game_level[("sokoban", "v2-s3-01")]["chances_used"] == 3
        assert by_game_level[("bridge_lab", "resilience")]["tier"] == "easy"
        assert by_game_level[("bridge_lab", "resilience")]["terminal"] == "solved"
        assert by_game_level[("bridge_lab", "convoy")]["tier"] == "hard"
        assert by_game_level[("bridge_lab", "convoy")]["terminal"] == "failed"

        # Official leaderboard stays isolated from legacy rows
        lb = db.query_official_leaderboard()
        assert len(lb["leaderboard"]) == 1
        assert lb["leaderboard"][0]["model"] == "official-model"
        assert len(lb["per_game_runs"]) == 1

        # Static export handles has_replay=0 without replay JSON on disk
        site_dir = tmp_path / "site"
        web_dist = tmp_path / "web_dist"
        web_dist.mkdir()
        (web_dist / "index.html").write_text("<html><body>v1</body></html>", encoding="utf-8")
        export_static_site(db, tmp_path / "data" / "replays", web_dist, site_dir)
        index = json.loads((site_dir / "data" / "index.json").read_text(encoding="utf-8"))
        exported_att = {a["attempt_id"]: a for a in index["attempts_index"]}
        assert exported_att["att-off-1"]["has_replay"] is True
        for la in legacy_attempts:
            item = exported_att[la["attempt_id"]]
            assert item["has_replay"] is False
            assert item["replay_url"] is None


def test_cli_db_import_legacy_idempotent_and_missing_dir(tmp_path: Path, capsys) -> None:
    results_dir = tmp_path / "results"
    _write_sample_legacy_dir(results_dir)
    data_dir = tmp_path / "data"

    rc1 = cli_main(
        ["db", "import-legacy", "--dir", str(results_dir), "--data-dir", str(data_dir)]
    )
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "imported=3" in out1
    assert "skipped=0" in out1

    rc2 = cli_main(
        ["db", "import-legacy", "--dir", str(results_dir), "--data-dir", str(data_dir)]
    )
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "imported=0" in out2
    assert "skipped=3" in out2

    conn = sqlite3.connect(data_dir / "benchmark_v1.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM batches;").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM runs;").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM level_attempts;").fetchone()[0] == 5
        assert conn.execute(
            "SELECT COUNT(*) FROM level_attempts WHERE has_replay = 0;"
        ).fetchone()[0] == 5
    finally:
        conn.close()

    rc_missing = cli_main(
        [
            "db",
            "import-legacy",
            "--dir",
            str(tmp_path / "does_not_exist"),
            "--data-dir",
            str(data_dir),
        ]
    )
    err_missing = capsys.readouterr().err
    assert rc_missing != 0
    assert "not found" in err_missing.lower() or "error" in err_missing.lower()
