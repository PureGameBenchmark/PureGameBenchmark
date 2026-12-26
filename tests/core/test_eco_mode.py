"""Unit and CLI tests for --eco mode (backfilling untested core games as full score)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import uuid

import pytest

from puregamebench.cli import main as pgb_main
from puregamebench.core.config import ModelConfig
from puregamebench.core.orchestrator import BatchSummary, ModelBatchStats, Orchestrator
from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import (
    OPT_IN_ONLY_GAMES,
    TIER_MAX_SCORES,
    effective_rules_version,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.eco import (
    ECO_ASSUMED_STATUS,
    EcoTarget,
    backfill_eco_runs,
    load_eco_untested_suite,
)
from puregamebench.suites.loader import load_suite


def _write_minimal_config(path: Path, model: str = "gpt-6.3-astra") -> Path:
    path.write_text(
        f"""- llm_model: {model}
  llm_type: openai_response
  llm_base_url: https://example.invalid/v1
  llm_auth_token: test-key
  thinking: max
""",
        encoding="utf-8",
    )
    return path


def test_pgb_eco_requires_explicit_games(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_minimal_config(tmp_path / "config.yaml")
    data_dir = tmp_path / "data"

    for bad_argv in (
        ["run", "--ver", "1", "--models", "gpt-6.3-astra", "--eco", "--config", str(cfg), "--data-dir", str(data_dir), "--display", "none"],
        ["run", "--ver", "1", "--models", "gpt-6.3-astra", "--games", "all", "--eco", "--config", str(cfg), "--data-dir", str(data_dir), "--display", "none"],
    ):
        rc = pgb_main(bad_argv)
        err = capsys.readouterr().err
        assert rc == 2
        assert "--eco requires explicit --games" in err


def test_backfill_eco_runs_leaderboard_preservation_and_supersede(tmp_path: Path) -> None:
    paths = resolve_paths(data_dir=str(tmp_path / "data"))
    registry = GameRegistry().discover_builtins()
    tested = ["freecell", "klotski", "minesweeper", "pegs"]
    loaded_tested = load_suite("official", paths, games=tested, verify_hash=True)
    eco_suite = load_eco_untested_suite(loaded_tested, paths, tested)
    assert eco_suite is not None
    expected_untested = sorted(
        gid
        for gid in loaded_tested.manifest["games"]
        if gid not in OPT_IN_ONLY_GAMES and gid not in tested
    )
    assert len(expected_untested) == 8
    assert sorted(eco_suite.puzzles_by_game.keys()) == expected_untested

    model = "gpt-6.3-astra"
    thinking = "low"
    llm_type = "openai_response"

    with BenchmarkDB(paths.db_path) as db:
        # Seed 1 pre-existing REAL complete run for sokoban (must be preserved, not overwritten)
        prior_batch_id = "prior_real_batch"
        db.upsert_batch(
            prior_batch_id,
            suite_type="official",
            suite_id=loaded_tested.suite_id,
            games=["sokoban"],
            models=[{"model": model, "thinking": thinking, "llm_type": llm_type}],
            status="complete",
        )
        sokoban_puzzles = eco_suite.puzzles_by_game["sokoban"]
        sokoban_rules = effective_rules_version(registry.get("sokoban").meta.rules_version)
        db.upsert_run(
            "real-sokoban-run",
            batch_id=prior_batch_id,
            game_id="sokoban",
            model=model,
            llm_type=llm_type,
            thinking=thinking,
            suite_type="official",
            suite_id=loaded_tested.suite_id,
            suite_version=loaded_tested.suite_version,
            rules_version=sokoban_rules,
            game_file_hash=eco_suite.game_file_hashes["sokoban"],
            suite_manifest_hash=loaded_tested.manifest_hash,
            expected_count=len(sokoban_puzzles),
            is_complete=True,
            started_at="2026-12-20T00:00:00.000Z",
            finished_at="2026-12-20T00:05:00.000Z",
            status="complete",
            passed_count=14,
            total_count=len(sokoban_puzzles),
            weighted_score=32.5,
            max_weighted_score=37.5,
            total_input_tokens=4000,
            total_output_tokens=1000,
            total_duration_ms=120_000,
            total_steps=90,
        )

        # Seed real complete runs for the 4 tested games in the eco batch
        eco_batch_id = "eco_batch_001"
        db.upsert_batch(
            eco_batch_id,
            suite_type="official",
            suite_id=loaded_tested.suite_id,
            games=tested,
            models=[{"model": model, "thinking": thinking, "llm_type": llm_type}],
            status="complete",
            cli_args={"eco": True},
        )
        for gid in tested:
            puzzles = loaded_tested.puzzles_by_game[gid]
            max_sc = round(float(sum(TIER_MAX_SCORES[p.tier] for p in puzzles)), 4)
            rules_ver = effective_rules_version(registry.get(gid).meta.rules_version)
            db.upsert_run(
                f"real-{gid}-run",
                batch_id=eco_batch_id,
                game_id=gid,
                model=model,
                llm_type=llm_type,
                thinking=thinking,
                suite_type="official",
                suite_id=loaded_tested.suite_id,
                suite_version=loaded_tested.suite_version,
                rules_version=rules_ver,
                game_file_hash=loaded_tested.game_file_hashes[gid],
                suite_manifest_hash=loaded_tested.manifest_hash,
                expected_count=len(puzzles),
                is_complete=True,
                started_at="2026-12-24T00:00:00.000Z",
                finished_at="2026-12-24T00:10:00.000Z",
                status="complete",
                passed_count=10,
                total_count=len(puzzles),
                weighted_score=20.0,
                max_weighted_score=max_sc,
                total_input_tokens=1000,
                total_output_tokens=500,
                total_duration_ms=10_000,
                total_steps=20,
            )

        report = backfill_eco_runs(
            db=db,
            batch_id=eco_batch_id,
            eco_suite=eco_suite,
            registry=registry,
            targets=[EcoTarget(model=model, thinking=thinking, llm_type=llm_type)],
        )
        assert report.total_written == 7
        assert report.total_preserved == 1
        assert report.preserved_real_games[(model, thinking, "PGB")] == ["sokoban"]
        assert "sokoban" not in report.written_games[(model, thinking, "PGB")]

        # Verify eco runs have 37.5/37.5, 15/15, 0 tokens, 0ms, is_complete=1, status=eco_assumed
        eco_rows = [
            r
            for r in db.query_all_runs(batch_id=eco_batch_id)
            if r["status"] == ECO_ASSUMED_STATUS
        ]
        assert len(eco_rows) == 7
        for row in eco_rows:
            assert row["is_complete"] == 1
            assert row["passed_count"] == 15
            assert row["total_count"] == 15
            assert row["weighted_score"] == 37.5
            assert row["max_weighted_score"] == 37.5
            assert row["total_input_tokens"] == 0
            assert row["total_output_tokens"] == 0
            assert row["total_duration_ms"] == 0
            assert row["total_steps"] == 0
            assert row["game_id"] not in OPT_IN_ONLY_GAMES

        # Official leaderboard should now include the model in the FULL 12/12 board!
        manifest_games_by_ver = {
            loaded_tested.suite_version: list(loaded_tested.manifest["games"].keys())
        }
        lb = db.query_official_leaderboard(
            suite_version=loaded_tested.suite_version,
            rules_version="2.0",
            manifest_games_by_version=manifest_games_by_ver,
        )
        assert len(lb["leaderboard"]) == 1
        assert lb["partial_leaderboard"] == []
        entry = lb["leaderboard"][0]
        assert entry["model"] == model
        assert entry["thinking"] == thinking
        assert entry["games_completed"] == 12
        assert entry["max_weighted_score"] == 450.0
        # 4 tested * 20.0 + 1 real sokoban * 32.5 + 7 eco * 37.5 = 80 + 32.5 + 262.5 = 375.0
        assert entry["weighted_score"] == 375.0
        assert entry["passed_count"] == 4 * 10 + 14 + 7 * 15
        assert entry["total_count"] == 12 * 15
        # Preserved real sokoban tokens + 4 tested games tokens (eco contributed 0)
        assert entry["total_input_tokens"] == 4000 + 4 * 1000
        assert entry["total_output_tokens"] == 1000 + 4 * 500
        assert entry["games"]["sokoban"]["run_id"] == "real-sokoban-run"

        # A later real complete run for cube automatically supersedes the eco_assumed cube run
        later_batch = "later_real_cube"
        db.upsert_batch(
            later_batch,
            suite_type="official",
            suite_id=loaded_tested.suite_id,
            games=["cube"],
            models=[{"model": model, "thinking": thinking, "llm_type": llm_type}],
            status="complete",
        )
        cube_puzzles = eco_suite.puzzles_by_game["cube"]
        cube_rules = effective_rules_version(registry.get("cube").meta.rules_version)
        db.upsert_run(
            "real-cube-later",
            batch_id=later_batch,
            game_id="cube",
            model=model,
            llm_type=llm_type,
            thinking=thinking,
            suite_type="official",
            suite_id=loaded_tested.suite_id,
            suite_version=loaded_tested.suite_version,
            rules_version=cube_rules,
            game_file_hash=eco_suite.game_file_hashes["cube"],
            suite_manifest_hash=loaded_tested.manifest_hash,
            expected_count=len(cube_puzzles),
            is_complete=True,
            started_at="2099-01-01T00:00:00.000Z",
            finished_at="2099-01-01T00:05:00.000Z",
            status="complete",
            passed_count=15,
            total_count=len(cube_puzzles),
            weighted_score=35.0,
            max_weighted_score=37.5,
            total_input_tokens=2000,
            total_output_tokens=500,
            total_duration_ms=30_000,
            total_steps=40,
        )
        lb2 = db.query_official_leaderboard(
            suite_version=loaded_tested.suite_version,
            rules_version="2.0",
            manifest_games_by_version=manifest_games_by_ver,
        )
        entry2 = lb2["leaderboard"][0]
        assert entry2["games"]["cube"]["run_id"] == "real-cube-later"
        assert entry2["weighted_score"] == 372.5


def test_pgb_run_eco_cli_and_resume_restores_eco(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_minimal_config(tmp_path / "config.yaml", model="gpt-6.3-astra")
    data_dir = tmp_path / "data"
    state = {"interrupt_first": True}

    def _fake_run_batch(
        self: Orchestrator,
        models: list[ModelConfig],
        games_and_puzzles: Any,
        suite_meta: Any = None,
        display_concurrency: int = 3,
        resume_batch_id: str | None = None,
        stop_event: Any = None,
        cli_args_extra: Any = None,
    ) -> BatchSummary:
        del display_concurrency, stop_event
        batch_id = resume_batch_id or uuid.uuid4().hex[:16]
        self.last_batch_id = batch_id
        game_ids = [plugin.meta.id for plugin, _ in games_and_puzzles]
        saved_cli: dict[str, Any] | None = None
        if resume_batch_id is None:
            saved_cli = {
                "level_ids_by_game": {
                    plugin.meta.id: [p.id for p in puzzles]
                    for plugin, puzzles in games_and_puzzles
                }
            }
            if cli_args_extra:
                saved_cli.update(cli_args_extra)
        interrupted = state["interrupt_first"]
        self._db.upsert_batch(
            batch_id,
            suite_type=suite_meta.suite_type,
            suite_id=suite_meta.suite_id,
            games=None if resume_batch_id else game_ids,
            models=(
                None
                if resume_batch_id
                else [
                    {
                        "model": m.llm_model,
                        "thinking": m.thinking,
                        "llm_type": m.llm_type,
                    }
                    for m in models
                ]
            ),
            status="interrupted" if interrupted else "complete",
            cli_args=saved_cli,
        )
        if not interrupted:
            for m in models:
                for plugin, puzzles in games_and_puzzles:
                    gid = plugin.meta.id
                    max_sc = round(
                        float(sum(TIER_MAX_SCORES[p.tier] for p in puzzles)), 4
                    )
                    self._db.upsert_run(
                        f"run-{gid}-{m.llm_model}",
                        batch_id=batch_id,
                        game_id=gid,
                        model=m.llm_model,
                        llm_type=m.llm_type,
                        thinking=m.thinking,
                        suite_type=suite_meta.suite_type,
                        suite_id=suite_meta.suite_id,
                        suite_version=suite_meta.suite_version,
                        rules_version=effective_rules_version(plugin.meta.rules_version),
                        game_file_hash=suite_meta.game_file_hashes[gid],
                        suite_manifest_hash=suite_meta.manifest_hash,
                        expected_count=len(puzzles),
                        is_complete=True,
                        status="complete",
                        passed_count=len(puzzles),
                        total_count=len(puzzles),
                        weighted_score=max_sc,
                        max_weighted_score=max_sc,
                    )
        self._db.flush()
        return BatchSummary(
            batch_id=batch_id,
            suite_type=suite_meta.suite_type,
            suite_id=suite_meta.suite_id,
            games=game_ids,
            models=[
                ModelBatchStats(
                    model=m.llm_model,
                    thinking=m.thinking,
                    llm_type=m.llm_type,
                )
                for m in models
            ],
            ranking=[],
            started_at="2026-12-24T00:00:00Z",
            finished_at="2026-12-24T00:01:00Z",
            status="interrupted" if interrupted else "complete",
            interrupted=interrupted,
        )

    monkeypatch.setattr(Orchestrator, "run_batch", _fake_run_batch)

    # 1. Interrupted --eco run must NOT backfill yet, but persists eco=True in cli_args_json
    rc1 = pgb_main(
        [
            "run",
            "--ver",
            "1",
            "--models",
            "gpt-6.3-astra",
            "--thinking",
            "low",
            "--games",
            "freecell,klotski,minesweeper,pegs",
            "--eco",
            "--display",
            "none",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc1 == 130
    capsys.readouterr()

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        batches = db.query_batches()
        assert len(batches) == 1
        batch_id = str(batches[0]["batch_id"])
        assert json.loads(batches[0]["cli_args_json"])["eco"] is True
        assert db.query_all_runs() == []

    # 2. Resume WITHOUT repeating --eco -> restores eco=True and backfills 8 untested core games!
    state["interrupt_first"] = False
    rc2 = pgb_main(
        [
            "run",
            "--ver",
            "1",
            "--resume",
            batch_id,
            "--display",
            "none",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Eco mode: backfilled 8 untested core game run(s)" in out2

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        all_runs = db.query_all_runs(batch_id=batch_id)
        assert len(all_runs) == 12
        eco_runs = [r for r in all_runs if r["status"] == ECO_ASSUMED_STATUS]
        assert len(eco_runs) == 8
        assert all(r["thinking"] == "low" and r["weighted_score"] == 37.5 for r in eco_runs)
