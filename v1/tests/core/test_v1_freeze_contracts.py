"""Contract tests verifying v1 freeze, WitnessBench stripping, and hardened export."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from puregamebench import cli
from puregamebench.core.paths import resolve_paths
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.exporter import export_static_site


_V1_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _V1_ROOT.parent


def test_inner_pgb_cli_rejects_ver_flag() -> None:
    parser = cli.build_parser()
    for argv in (
        ["list-games", "--ver", "1"],
        ["run", "--ver", "1"],
        ["verify-suite", "--ver", "1"],
        ["leaderboard", "show", "--ver", "1"],
        ["leaderboard", "build", "--ver", "1"],
        ["leaderboard", "serve", "--ver", "1"],
        ["leaderboard", "rename", "--ver", "1", "a", "b"],
        ["leaderboard", "backup", "--ver", "1", "out.sql.gz"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(argv)
        assert exc.value.code == 2


def test_resolve_paths_has_no_ver_param_and_anchors_to_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").write_text("models: []\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PGB_DATA_DIR", raising=False)

    with pytest.raises(TypeError):
        resolve_paths(ver=1)  # type: ignore[call-arg]

    paths = resolve_paths()
    assert paths.repo_root == _V1_ROOT
    assert paths.data_dir == (_PROJECT_ROOT / "data" / "v1").resolve()
    assert paths.db_path == (_PROJECT_ROOT / "data" / "v1" / "benchmark_v1.db").resolve()
    assert paths.site_dir == (_PROJECT_ROOT / "data" / "v1" / "site").resolve()
    assert paths.config_path != (tmp_path / "config.yaml").resolve()


def test_export_static_site_dedups_attempts_strips_sensitive_fields_and_requires_dist(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    replays_dir = data_dir / "replays"
    replays_dir.mkdir(parents=True)
    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html><body>v1</body></html>", encoding="utf-8")
    out_dir = tmp_path / "site"

    for aid in ("att-old", "att-new"):
        (replays_dir / f"{aid}.json").write_text(
            json.dumps(
                {
                    "attempt_id": aid,
                    "cli_session_id": "secret-session",
                    "cli_error_message": "secret-error",
                    "work_dir": "/Users/alice/private/work",
                    "turns": [],
                }
            ),
            encoding="utf-8",
        )

    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        db.upsert_batch(
            "b-dedup",
            suite_type="official",
            suite_id="official-v1.3",
            games=["sokoban"],
            models=[{"model": "m1", "thinking": "max", "llm_type": "claude_code_cli"}],
        )
        db.upsert_run(
            "r-dedup",
            batch_id="b-dedup",
            game_id="sokoban",
            model="m1",
            llm_type="claude_code_cli",
            thinking="max",
            suite_type="official",
            suite_id="official-v1.3",
            suite_version="v1.3",
            rules_version="2.0",
            game_file_hash="h-soko",
            suite_manifest_hash="m-1",
            is_complete=True,
            status="complete",
            passed_count=1,
            total_count=1,
            weighted_score=3.0,
            max_weighted_score=3.75,
        )
        db.record_attempt(
            "att-old",
            run_id="r-dedup",
            game_id="sokoban",
            level_id="v2-s1-01",
            puzzle_hash="ph-1",
            tier="hard",
            passed=False,
            score=0.0,
            terminal="api_error",
            replay_relpath="replays/att-old.json",
            raw_log_relpath="logs/att-old.jsonl",
            extra_metrics={
                "cli_session_id": "sess-old",
                "cli_error_message": "boom /Users/alice/secret",
                "local_dir": "/home/bob/work",
                "nested": {"host_path": "/Users/alice/foo", "keep_ok": 42},
            },
            started_at="2026-12-20T00:00:00Z",
            finished_at="2026-12-20T00:01:00Z",
        )
        db.record_attempt(
            "att-new",
            run_id="r-dedup",
            game_id="sokoban",
            level_id="v2-s1-01",
            puzzle_hash="ph-1",
            tier="hard",
            passed=True,
            score=3.0,
            terminal="solved",
            replay_relpath="replays/att-new.json",
            raw_log_relpath="logs/att-new.jsonl",
            extra_metrics={
                "cli_session_id": "sess-new",
                "cli_error_message": "should-not-appear",
                "stdout_file": "/Users/alice/stdout.log",
                "detail": "copied from /home/bob/data/secret",
                "nested": {"config_path": "/Users/alice/config.yaml", "ok": "yes"},
            },
            started_at="2026-12-20T00:02:00Z",
            finished_at="2026-12-20T00:03:00Z",
        )
        db.flush()

        # Missing web_dist must raise instead of emitting placeholder HTML.
        with pytest.raises(FileNotFoundError):
            export_static_site(db, replays_dir, tmp_path / "missing_dist", tmp_path / "bad_site")
        assert not (tmp_path / "bad_site" / "index.html").exists()

        # Valid export keeps only latest attempt per (run_id, level_id) and strips sensitive keys/paths.
        export_static_site(db, replays_dir, web_dist, out_dir)

    index_text = (out_dir / "data" / "index.json").read_text(encoding="utf-8")
    index = json.loads(index_text)
    assert [a["attempt_id"] for a in index["attempts_index"]] == ["att-new"]
    assert not (out_dir / "data" / "replays" / "att-old.json").exists()
    assert (out_dir / "data" / "replays" / "att-new.json").is_file()

    assert "cli_session_id" not in index_text
    assert "cli_error_message" not in index_text
    assert "replay_relpath" not in index_text
    assert "raw_log_relpath" not in index_text
    assert "/Users/alice" not in index_text
    assert "/home/bob" not in index_text
    assert "oae_score" not in index_text
    assert "reflection_calls" not in index_text
    assert index["benchmark_version"] == 1
    assert index["attempts_index"][0]["extra_metrics"] == {"nested": {"ok": "yes"}}


def test_witnessbench_artifacts_removed_and_v1_history_intact() -> None:
    assert not (_V1_ROOT / "src" / "puregamebench" / "v2").exists()
    assert not (_V1_ROOT / "tests" / "v2").exists()
    assert not (_V1_ROOT / "suites" / "official" / "v2_ref_steps.json").exists()

    from puregamebench.core.protocol import SCORING_RULES_VERSION, is_v2_scoring_rules
    from puregamebench.storage.db import SCHEMA_VERSION, _merge_compatible_v2_candidates

    assert SCORING_RULES_VERSION == "2.0"
    assert SCHEMA_VERSION == 2
    assert is_v2_scoring_rules("2.0") is True
    assert callable(_merge_compatible_v2_candidates)

    # Confirm v1 sokoban still preserves historical v2-s1-* level IDs and 15 official puzzles.
    soko_gen = (_V1_ROOT / "src" / "puregamebench" / "games" / "sokoban" / "generator.py").read_text(encoding="utf-8")
    assert '"v2-s1-01"' in soko_gen and '"v2-s1-02"' in soko_gen
    soko = json.loads((_V1_ROOT / "suites" / "official" / "sokoban.json").read_text(encoding="utf-8"))
    assert len(soko["puzzles"]) == 15


def test_cli_v1_resume_command_format_uses_root_dispatcher() -> None:
    from puregamebench_cli import cli as cli_runner_mod

    cmd = cli_runner_mod._format_resume_cmd("b-123", None)
    assert cmd == "python run_cli.py --ver 1 run --resume b-123"


def test_fresh_v1_db_has_no_witnessbench_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "benchmark_v1.db"
    with BenchmarkDB(db_path):
        pass
    conn = sqlite3.connect(db_path)
    try:
        run_cols = {r[1] for r in conn.execute("PRAGMA table_info(runs);").fetchall()}
        att_cols = {r[1] for r in conn.execute("PRAGMA table_info(level_attempts);").fetchall()}
    finally:
        conn.close()
    assert "oae_score" not in run_cols
    assert "benchmark_version" not in run_cols
    assert "oae_efficiency" not in att_cols
    assert "reflection_calls" not in att_cols
