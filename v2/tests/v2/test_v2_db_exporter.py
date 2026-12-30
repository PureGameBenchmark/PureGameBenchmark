"""Tests for v2 benchmark_v2.db schema, multi-seed aggregation, and static site export."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from puregamebench.storage.db import SCHEMA_VERSION, BenchmarkDB

_EXPECTED_RUNS_V2_COLUMNS = {
    "benchmark_version",
    "seed",
    "oae_score",
    "reflection_calls",
    "stop_reason",
    "episode_state_json",
}

_EXPECTED_ATTEMPTS_V2_COLUMNS = {
    "level_index",
    "ref_steps",
    "oae_efficiency",
    "reflection_calls",
    "reset_count",
}


def _table_columns(db_path: Path, table: str) -> set[str]:
    conn = sqlite3.connect(db_path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()}
    finally:
        conn.close()


def test_schema_creates_v2_columns_directly_without_alter_table(tmp_path: Path) -> None:
    fresh_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(fresh_path) as db:
        assert db.get_schema_version() == SCHEMA_VERSION == 2
        run_cols = _table_columns(fresh_path, "runs")
        att_cols = _table_columns(fresh_path, "level_attempts")
        assert _EXPECTED_RUNS_V2_COLUMNS.issubset(run_cols)
        assert {"weighted_score", "seed", "total_steps"}.issubset(run_cols)
        assert _EXPECTED_ATTEMPTS_V2_COLUMNS.issubset(att_cols)
        assert {"tier", "chances_used", "steps"}.issubset(att_cols)

    # Pure v2 BenchmarkDB must not run legacy ALTER TABLE migrations.
    db_src = Path(__file__).resolve().parents[2] / "src" / "puregamebench" / "storage" / "db.py"
    assert "ALTER TABLE" not in db_src.read_text(encoding="utf-8")


def test_v2_sink_completion_semantics_and_checkpoint_resume(tmp_path: Path) -> None:
    import pytest

    from puregamebench.core.protocol import TerminalReason
    from puregamebench.v2.protocol import (
        V2_STOP_TO_TERMINAL,
        EpisodeCheckpoint,
        EpisodeResult,
        V2LevelAttemptRecord,
        V2PersistenceSink,
    )

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        sink = db.as_v2_sink(
            suite_type="official",
            suite_id="official",
            suite_version="v2.0",
            game_file_hashes={"sokoban": "gh_soko", "cube": "gh_cube"},
        )
        assert isinstance(sink, V2PersistenceSink)

        # All 4 complete stop reasons become is_complete=1, total_count=3 even with <3 attempts.
        for idx, stop_reason in enumerate(
            ("game_won", "level_budget", "call_budget", "invalid_reply_limit")
        ):
            run_id = f"v2_complete_{idx}"
            ep = EpisodeResult(
                run_id=run_id,
                batch_id="b_v2",
                game_id="sokoban",
                seed=idx,
                model="m1",
                thinking="high",
                llm_type="openai",
                suite_manifest_hash="mh_1",
                stop_reason=stop_reason,
                is_complete=True,
                oae_score=16.6667 if stop_reason != "game_won" else 100.0,
                passed_count=1 if stop_reason != "game_won" else 3,
                total_count=3,
                total_steps=40,
                reflection_calls=12,
                duration_ms=500,
                input_tokens=100,
                output_tokens=50,
            )
            sink.on_episode_start(ep)
            att = V2LevelAttemptRecord(
                attempt_id=f"v2_att_{idx}_1",
                run_id=run_id,
                game_id="sokoban",
                level_id="hard-01",
                level_index=1,
                puzzle_hash="ph_1",
                tier="hard",
                passed=True,
                score_delta=16.6667,
                oae_efficiency=1.0,
                ref_steps=10,
                steps=10,
                reflection_calls=4,
                reset_count=1,
                terminal=V2_STOP_TO_TERMINAL[stop_reason],
                replay_path=f"replays/v2_att_{idx}_1.json",
                log_path=f"logs/v2_att_{idx}_1.jsonl",
            )
            sink.on_level_attempt_finished(run_id, att)
            sink.on_episode_finished(ep)

        # Subset run (--levels) keeps is_complete=0 even when stop_reason="game_won".
        subset_ep = EpisodeResult(
            run_id="v2_subset",
            batch_id="b_v2",
            game_id="cube",
            seed=0,
            model="m1",
            thinking="high",
            llm_type="openai",
            suite_manifest_hash="mh_1",
            stop_reason="game_won",
            is_complete=False,
            oae_score=16.6667,
            passed_count=1,
            total_count=1,
        )
        sink.on_episode_start(subset_ep)
        sink.on_episode_finished(subset_ep)

        # Invalid terminal value is rejected explicitly.
        with pytest.raises(ValueError):
            sink.on_level_attempt_finished(
                "v2_subset",
                V2LevelAttemptRecord(
                    attempt_id="v2_bad_term",
                    run_id="v2_subset",
                    game_id="cube",
                    level_id="hard-01",
                    level_index=1,
                    puzzle_hash="ph_bad",
                    tier="hard",
                    passed=False,
                    score_delta=0.0,
                    oae_efficiency=0.0,
                    ref_steps=10,
                    steps=5,
                    reflection_calls=2,
                    reset_count=0,
                    terminal="not_a_terminal",  # type: ignore[arg-type]
                ),
            )

        # Interrupted episode saves checkpoint isolated by (model, thinking, llm_type, game_id, seed).
        ep_s0 = EpisodeResult(
            run_id="v2_int_s0",
            batch_id="b_resume",
            game_id="sokoban",
            seed=0,
            model="m1",
            thinking="high",
            llm_type="openai",
            suite_manifest_hash="mh_1",
            stop_reason="api_error",
            is_complete=False,
            passed_count=1,
            total_count=3,
        )
        sink.on_episode_start(ep_s0)
        sink.on_level_attempt_finished(
            "v2_int_s0",
            V2LevelAttemptRecord(
                attempt_id="v2_int_l1",
                run_id="v2_int_s0",
                game_id="sokoban",
                level_id="hard-01",
                level_index=1,
                puzzle_hash="ph_1",
                tier="hard",
                passed=True,
                score_delta=16.6667,
                oae_efficiency=1.0,
                ref_steps=10,
                steps=10,
                reflection_calls=3,
                reset_count=0,
                terminal=TerminalReason.SOLVED,
            ),
        )
        ckpt = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={"rules": [{"id": 1, "text": "Move carefully", "origin_level": 1, "carried": False}]},
            used_reflections=3,
            completed_levels=[{"level_index": 1, "level_id": "hard-01", "passed": True}],
        )
        sink.on_episode_checkpoint("v2_int_s0", ckpt)
        sink.on_level_attempt_finished(
            "v2_int_s0",
            V2LevelAttemptRecord(
                attempt_id="v2_int_l2_fail",
                run_id="v2_int_s0",
                game_id="sokoban",
                level_id="hard-02",
                level_index=2,
                puzzle_hash="ph_2",
                tier="hard",
                passed=False,
                score_delta=0.0,
                oae_efficiency=0.0,
                ref_steps=12,
                steps=4,
                reflection_calls=2,
                reset_count=0,
                terminal=TerminalReason.API_ERROR,
            ),
        )
        sink.on_episode_finished(ep_s0)

        # Verify complete stop reasons & attempt columns.
        runs_by_id = {r["run_id"]: r for r in db.query_all_runs()}
        for idx, stop_reason in enumerate(
            ("game_won", "level_budget", "call_budget", "invalid_reply_limit")
        ):
            r = runs_by_id[f"v2_complete_{idx}"]
            assert r["benchmark_version"] == 2
            assert r["is_complete"] is True
            assert r["status"] == "complete"
            assert r["total_count"] == 3
            assert r["seed"] == idx
            assert r["stop_reason"] == stop_reason
            assert r["game_file_hash"] == "gh_soko"
            assert r["oae_score"] == r["weighted_score"]
            assert r["max_weighted_score"] == 100.0
            assert r["reflection_calls"] == 12
            atts = db.query_attempts(run_id=r["run_id"])
            assert len(atts) == 1
            assert atts[0]["level_index"] == 1
            assert atts[0]["ref_steps"] == 10
            assert atts[0]["oae_efficiency"] == 1.0
            assert atts[0]["reflection_calls"] == 4
            assert atts[0]["reset_count"] == 1
            assert atts[0]["terminal"] == V2_STOP_TO_TERMINAL[stop_reason].value

        assert runs_by_id["v2_subset"]["is_complete"] is False
        assert runs_by_id["v2_int_s0"]["is_complete"] is False
        assert runs_by_id["v2_int_s0"]["status"] == "api_error"

        # Different seed/llm_type/thinking/model does NOT match v2_int_s0 checkpoint.
        assert (
            db.get_v2_resume_state(
                "b_resume",
                model="m1",
                thinking="high",
                llm_type="openai",
                game_id="sokoban",
                seed=1,
            )
            is None
        )
        assert (
            db.get_v2_resume_state(
                "b_resume",
                model="m1",
                thinking="high",
                llm_type="anthropic",
                game_id="sokoban",
                seed=0,
            )
            is None
        )
        state = db.get_v2_resume_state(
            "b_resume",
            model="m1",
            thinking="high",
            llm_type="openai",
            game_id="sokoban",
            seed=0,
        )
        assert state is not None
        assert state["run_id"] == "v2_int_s0"
        assert state["is_complete"] is False
        assert state["checkpoint"] == ckpt

        # Resuming L2 with a new attempt_id clears api_error and finishes cleanly.
        for level_idx, level_id, delta in ((2, "hard-02", 33.3333), (3, "hard-03", 50.0)):
            sink.on_level_attempt_finished(
                "v2_int_s0",
                V2LevelAttemptRecord(
                    attempt_id=f"v2_int_resume_l{level_idx}",
                    run_id="v2_int_s0",
                    game_id="sokoban",
                    level_id=level_id,
                    level_index=level_idx,
                    puzzle_hash=f"ph_{level_idx}",
                    tier="hard",
                    passed=True,
                    score_delta=delta,
                    oae_efficiency=1.0,
                    ref_steps=12,
                    steps=12,
                    reflection_calls=5,
                    reset_count=0,
                    terminal=TerminalReason.SOLVED,
                ),
            )
        sink.on_episode_finished(
            EpisodeResult(
                run_id="v2_int_s0",
                batch_id="b_resume",
                game_id="sokoban",
                seed=0,
                model="m1",
                thinking="high",
                llm_type="openai",
                suite_manifest_hash="mh_1",
                stop_reason="game_won",
                is_complete=True,
                oae_score=100.0,
                passed_count=3,
                total_count=3,
                total_steps=34,
                reflection_calls=13,
            )
        )
        resumed = db.get_v2_resume_state(
            "b_resume",
            model="m1",
            thinking="high",
            llm_type="openai",
            game_id="sokoban",
            seed=0,
        )
        assert resumed is not None
        assert resumed["is_complete"] is True
        assert resumed["oae_score"] == 100.0


def test_query_v2_leaderboard_multiseed_core_and_opt_in(tmp_path: Path) -> None:
    import pytest

    from puregamebench.core.protocol import GAME_PROMPT_CODES, OPT_IN_ONLY_GAMES
    from puregamebench.v2.protocol import V2_RULES_VERSION

    core_games = sorted(set(GAME_PROMPT_CODES) - OPT_IN_ONLY_GAMES)
    opt_in_games = sorted(OPT_IN_ONLY_GAMES)
    assert len(core_games) == 12
    assert len(opt_in_games) == 10

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        for bid in ("b_old", "b_new_soko", "b_multi", "b_part", "b_two", "b_one", "b_other", "b_v1"):
            db.upsert_batch(
                bid,
                suite_type="official",
                suite_id="official",
                games=core_games,
                models=["m"],
            )

        def add_v2(
            run_id: str,
            batch_id: str,
            game_id: str,
            model: str,
            seed: int,
            score: float,
            finished_at: str,
            *,
            is_complete: bool = True,
            passed_count: int = 2,
            reflection_calls: int = 10,
            manifest_hash: str = "mh_v2",
            total_steps: int = 20,
        ) -> None:
            db.upsert_run(
                run_id,
                batch_id=batch_id,
                game_id=game_id,
                model=model,
                llm_type="openai",
                thinking="high",
                suite_type="official",
                suite_id="official",
                suite_version="v2.0",
                rules_version=V2_RULES_VERSION,
                game_file_hash=f"gh_{game_id}",
                suite_manifest_hash=manifest_hash,
                is_complete=is_complete,
                started_at=finished_at,
                finished_at=finished_at,
                status="complete" if is_complete else "api_error",
                passed_count=passed_count,
                total_count=3,
                weighted_score=score,
                max_weighted_score=100.0,
                total_steps=total_steps,
                benchmark_version=2,
                seed=seed,
                oae_score=score,
                reflection_calls=reflection_calls,
                stop_reason="game_won" if is_complete else "api_error",
            )

        # model-full: 12 core in b_old, then sokoban updated in b_new_soko with duplicate seed=0, seed=1, and incomplete seed=2.
        for gid in core_games:
            add_v2(
                f"full_old_{gid}",
                "b_old",
                gid,
                "model-full",
                0,
                10.0 if gid == "sokoban" else 60.0,
                "2026-12-20T01:00:00.000Z",
            )
        add_v2("full_soko_s0_old", "b_new_soko", "sokoban", "model-full", 0, 80.0, "2026-12-21T01:00:00.000Z")
        add_v2("full_soko_s0_new", "b_new_soko", "sokoban", "model-full", 0, 82.0, "2026-12-21T02:00:00.000Z")
        add_v2("full_soko_s1", "b_new_soko", "sokoban", "model-full", 1, 90.0, "2026-12-21T02:30:00.000Z")
        add_v2(
            "full_soko_s2_bad",
            "b_new_soko",
            "sokoban",
            "model-full",
            2,
            50.0,
            "2026-12-21T03:00:00.000Z",
            is_complete=False,
        )

        # model-multi: all 12 core in b_multi with 2 seeds (70 and 90).
        for gid in core_games:
            add_v2(
                f"multi_s0_{gid}",
                "b_multi",
                gid,
                "model-multi",
                0,
                70.0,
                "2026-12-22T01:00:00.000Z",
                passed_count=2,
                reflection_calls=10,
            )
            add_v2(
                f"multi_s1_{gid}",
                "b_multi",
                gid,
                "model-multi",
                1,
                90.0,
                "2026-12-22T02:00:00.000Z",
                passed_count=3,
                reflection_calls=20,
            )

        # model-partial: 3 core + 2 opt-in.
        for gid, score in (("sokoban", 95.0), ("cube", 85.0), ("loopy", 90.0)):
            add_v2(f"part_{gid}", "b_part", gid, "model-partial", 0, score, "2026-12-23T01:00:00.000Z")
        for gid, score in (("sudoku", 100.0), ("atomix", 50.0)):
            add_v2(f"part_opt_{gid}", "b_part", gid, "model-partial", 0, score, "2026-12-23T02:00:00.000Z")

        # model-shrink: older batch had 2 seeds, newer batch only has seed=0 (no stale seed=1 leak).
        add_v2("shrink_old_0", "b_two", "sokoban", "model-shrink", 0, 40.0, "2026-12-20T01:00:00.000Z")
        add_v2("shrink_old_1", "b_two", "sokoban", "model-shrink", 1, 80.0, "2026-12-20T02:00:00.000Z")
        add_v2("shrink_new_0", "b_one", "sokoban", "model-shrink", 0, 55.0, "2026-12-24T01:00:00.000Z")

        # Ignored v1 run (rules_version="2.0", benchmark_version=1).
        db.upsert_run(
            "v1_ignored",
            batch_id="b_v1",
            game_id="sokoban",
            model="model-v1",
            llm_type="openai",
            thinking="none",
            suite_type="official",
            suite_id="official",
            suite_version="v1.3",
            rules_version="2.0",
            game_file_hash="gh_sokoban",
            suite_manifest_hash="mh_v1",
            is_complete=True,
            started_at="2026-12-25T00:00:00.000Z",
            finished_at="2026-12-25T00:00:00.000Z",
            status="complete",
            passed_count=15,
            total_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
        )

        # Older separate suite_manifest_hash cohort must NOT mix with mh_v2.
        add_v2(
            "other_manifest_run",
            "b_other",
            "sokoban",
            "model-other",
            0,
            99.0,
            "2026-12-19T01:00:00.000Z",
            manifest_hash="mh_other",
        )

        lb = db.query_v2_leaderboard()
        assert lb["benchmark_version"] == 2
        assert lb["rules_version"] == V2_RULES_VERSION
        assert lb["required_game_ids"] == core_games
        assert lb["opt_in_game_ids"] == opt_in_games
        assert len(lb["groups"]) == 2
        assert lb["suite_manifest_hash"] == "mh_v2"
        assert lb["groups"][1]["suite_manifest_hash"] == "mh_other"

        # Full 12-core leaderboard: model-multi (80.0) ranks #1, model-full (62.1667) ranks #2.
        full = lb["leaderboard"]
        assert [e["model"] for e in full] == ["model-multi", "model-full"]
        assert [e["rank"] for e in full] == [1, 2]

        multi = full[0]
        assert multi["oae_score"] == pytest.approx(80.0, abs=1e-4)
        assert multi["weighted_score"] == pytest.approx(80.0, abs=1e-4)
        assert multi["max_weighted_score"] == 100.0
        assert multi["oae_std"] == pytest.approx(14.1421, abs=1e-3)
        assert multi["seeds_count"] == 2
        assert multi["passed_count"] == pytest.approx(30.0, abs=1e-4)
        assert multi["total_count"] == pytest.approx(36.0, abs=1e-4)
        assert multi["reflection_calls"] == 180
        assert multi["games"]["sokoban"]["oae_score"] == pytest.approx(80.0, abs=1e-4)
        assert multi["games"]["sokoban"]["oae_std"] == pytest.approx(14.1421, abs=1e-3)
        assert multi["games"]["sokoban"]["seeds_count"] == 2

        full_e = full[1]
        assert full_e["oae_score"] == pytest.approx(62.1667, abs=1e-4)
        assert full_e["seeds_count"] == 1
        assert full_e["oae_std"] is None
        assert full_e["games"]["sokoban"]["oae_score"] == pytest.approx(86.0, abs=1e-4)
        assert full_e["games"]["sokoban"]["oae_std"] == pytest.approx(5.6569, abs=1e-3)
        assert full_e["games"]["sokoban"]["seeds_count"] == 2

        # Partial core leaderboard excludes opt-in games and respects latest-batch shrink.
        partial_by_model = {e["model"]: e for e in lb["partial_leaderboard"]}
        assert set(partial_by_model.keys()) == {"model-partial", "model-shrink"}
        assert partial_by_model["model-partial"]["games_completed"] == 3
        assert partial_by_model["model-partial"]["oae_score"] == pytest.approx(90.0, abs=1e-4)
        assert partial_by_model["model-shrink"]["oae_score"] == pytest.approx(55.0, abs=1e-4)
        assert partial_by_model["model-shrink"]["seeds_count"] == 1
        assert partial_by_model["model-shrink"]["oae_std"] is None

        # Opt-in leaderboard holds only opt-in games.
        opt = lb["opt_in_leaderboard"]
        assert [e["model"] for e in opt] == ["model-partial"]
        assert opt[0]["games_completed"] == 2
        assert opt[0]["game_ids"] == ["atomix", "sudoku"]
        assert opt[0]["oae_score"] == pytest.approx(75.0, abs=1e-4)
        assert opt[0]["oae_std"] is None
        assert opt[0]["seeds_count"] == 1

        # v1 run is absent from every v2 group.
        all_v2_models = {r["model"] for g in lb["groups"] for r in g["per_game_runs"]}
        assert "model-v1" not in all_v2_models


def test_export_static_site_v2_frozen_contract_and_dual_site_isolation(
    tmp_path: Path,
) -> None:
    import json

    import pytest

    from puregamebench.core.protocol import (
        GAME_PROMPT_CODES,
        OPT_IN_ONLY_GAMES,
        TerminalReason,
    )
    from puregamebench.storage.exporter import export_static_site
    from puregamebench.v2.protocol import (
        V2_RULES_VERSION,
        V2_SUITE_VERSION,
        EpisodeResult,
        V2LevelAttemptRecord,
    )

    core_games = sorted(set(GAME_PROMPT_CODES) - OPT_IN_ONLY_GAMES)
    opt_in_games = sorted(OPT_IN_ONLY_GAMES)
    replays_dir = tmp_path / "replays"
    replays_dir.mkdir()
    web_dist = tmp_path / "web_dist"
    (web_dist / "assets").mkdir(parents=True)
    (web_dist / "index.html").write_text("<html>dist</html>", encoding="utf-8")
    (web_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    # Prepare one v2 replay with reflections[] AND a forbidden raw key to verify sanitization.
    reflection_entry = {
        "call_idx": 1,
        "meta": "Testing upward push",
        "added_rules": ["Walls block movement"],
        "deleted_rules": [],
        "rules_after": [{"id": 1, "text": "Walls block movement", "carried": False}],
        "plan_actions": [{"action": "move", "args": {"dir": "U"}}],
        "notices": [],
        "steps_executed": 1,
        "duration_ms": 120,
        "input_tokens": 50,
        "output_tokens": 20,
    }
    (replays_dir / "v2_att_soko_1.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark_version": 2,
                "attempt_id": "v2_att_soko_1",
                "game_id": "sokoban",
                "level_index": 2,
                "ref_steps": 12,
                "oae_efficiency": 1.0,
                "reflection_calls": 8,
                "reset_count": 1,
                "reflections": [reflection_entry],
                "messages": [{"role": "system", "content": "SECRET"}],
                "raw_log_relpath": "logs/v2_att_soko_1.jsonl",
            }
        ),
        encoding="utf-8",
    )

    v2_db_path = tmp_path / "benchmark_v2.db"
    site_v2 = tmp_path / "site"

    with BenchmarkDB(v2_db_path) as db_v2:
        sink = db_v2.as_v2_sink(
            suite_type="official",
            suite_id="official",
            suite_version=V2_SUITE_VERSION,
            game_file_hashes={g: f"gh_{g}" for g in core_games + opt_in_games},
        )
        for gid in core_games:
            ep = EpisodeResult(
                run_id=f"v2_run_{gid}",
                batch_id="b_v2",
                game_id=gid,
                seed=0,
                model="m_v2",
                thinking="max",
                llm_type="anthropic",
                suite_manifest_hash="mh_v2",
                stop_reason="game_won",
                is_complete=True,
                oae_score=82.5,
                passed_count=3,
                total_count=3,
                total_steps=30,
                reflection_calls=10,
                duration_ms=1000,
                input_tokens=200,
                output_tokens=100,
            )
            sink.on_episode_start(ep)
            if gid == "sokoban":
                sink.on_level_attempt_finished(
                    ep.run_id,
                    V2LevelAttemptRecord(
                        attempt_id="v2_att_soko_1",
                        run_id=ep.run_id,
                        game_id="sokoban",
                        level_id="hard-01",
                        level_index=2,
                        puzzle_hash="ph_soko_2",
                        tier="hard",
                        passed=True,
                        score_delta=33.3333,
                        oae_efficiency=1.0,
                        ref_steps=12,
                        steps=12,
                        reflection_calls=8,
                        reset_count=1,
                        terminal=TerminalReason.SOLVED,
                        replay_path="replays/v2_att_soko_1.json",
                    ),
                )
            sink.on_episode_finished(ep)

        opt_ep = EpisodeResult(
            run_id="v2_run_sudoku",
            batch_id="b_v2",
            game_id="sudoku",
            seed=1,
            model="m_v2",
            thinking="max",
            llm_type="anthropic",
            suite_manifest_hash="mh_v2",
            stop_reason="level_budget",
            is_complete=True,
            oae_score=16.6667,
            passed_count=1,
            total_count=3,
            total_steps=300,
            reflection_calls=25,
        )
        sink.on_episode_start(opt_ep)
        sink.on_episode_finished(opt_ep)

        export_static_site(db_v2, replays_dir, web_dist, site_v2)

    v2_index = json.loads((site_v2 / "data" / "index.json").read_text(encoding="utf-8"))

    assert v2_index["benchmark_version"] == 2
    assert v2_index["active_rules_version"] == V2_RULES_VERSION
    assert v2_index["active_suite_version"] == V2_SUITE_VERSION

    assert v2_index["official"]["opt_in_game_ids"] == opt_in_games
    assert v2_index["official_groups"][0]["opt_in_game_ids"] == opt_in_games
    assert [e["model"] for e in v2_index["official"]["opt_in_leaderboard"]] == ["m_v2"]
    assert [e["model"] for e in v2_index["official_groups"][0]["opt_in_leaderboard"]] == ["m_v2"]

    lb_entry = v2_index["official"]["leaderboard"][0]
    assert lb_entry["weighted_score"] == pytest.approx(82.5, abs=1e-4)
    assert lb_entry["max_weighted_score"] == 100.0
    assert lb_entry["oae_score"] == pytest.approx(82.5, abs=1e-4)
    assert lb_entry["oae_std"] is None
    assert lb_entry["seeds_count"] == 1
    assert lb_entry["reflection_calls"] == 120

    runs_by_id = {r["run_id"]: r for r in v2_index["runs"]}
    assert runs_by_id["v2_run_sokoban"]["seed"] == 0
    assert runs_by_id["v2_run_sokoban"]["oae_score"] == 82.5
    assert runs_by_id["v2_run_sokoban"]["reflection_calls"] == 10
    assert runs_by_id["v2_run_sokoban"]["stop_reason"] == "game_won"
    assert "episode_state_json" not in runs_by_id["v2_run_sokoban"]
    assert runs_by_id["v2_run_sudoku"]["seed"] == 1
    assert runs_by_id["v2_run_sudoku"]["stop_reason"] == "level_budget"

    att_entry = next(
        a for a in v2_index["attempts_index"] if a["attempt_id"] == "v2_att_soko_1"
    )
    assert att_entry["level_index"] == 2
    assert att_entry["ref_steps"] == 12
    assert att_entry["oae_efficiency"] == 1.0
    assert att_entry["reflection_calls"] == 8
    assert att_entry["reset_count"] == 1
    assert att_entry["seed"] == 0
    assert att_entry["replay_url"] == "data/replays/v2_att_soko_1.json"

    exported_replay = json.loads(
        (site_v2 / "data" / "replays" / "v2_att_soko_1.json").read_text(encoding="utf-8")
    )
    assert exported_replay["reflections"] == [reflection_entry]
    assert "messages" not in exported_replay
    assert "raw_log_relpath" not in exported_replay


def test_v2_checkpoint_fields_and_sink_truncation_timestamps(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from puregamebench.core.protocol import TerminalReason
    from puregamebench.v2.protocol import EpisodeCheckpoint

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        sink = db.as_v2_sink(
            suite_type="official",
            suite_id="official",
            suite_version="v2.0",
            game_file_hashes={"cube": "gh_cube"},
        )
        ep = SimpleNamespace(
            run_id="v2_meta_1",
            batch_id="b_meta",
            game_id="cube",
            seed=0,
            model="m1",
            thinking="high",
            llm_type="openai",
            rules_version="v2-oae-1.0",
            suite_manifest_hash="mh_2",
            stop_reason="game_won",
            is_complete=True,
            oae_score=100.0,
            passed_count=3,
            total_count=3,
            total_steps=12,
            reflection_calls=5,
            duration_ms=900,
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            truncated_levels=2,
            checkpoint=None,
        )
        sink.on_episode_start(ep)  # type: ignore[arg-type]
        att = SimpleNamespace(
            attempt_id="v2_att_meta_1",
            run_id="v2_meta_1",
            game_id="cube",
            level_id="hard-01",
            level_index=1,
            puzzle_hash="ph_cube_1",
            tier="hard",
            passed=True,
            score_delta=16.6667,
            oae_efficiency=1.0,
            ref_steps=10,
            steps=10,
            reflection_calls=5,
            reset_count=0,
            terminal=TerminalReason.SOLVED,
            duration_ms=900,
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            replay_path="",
            log_path="",
            truncated_turns=3,
            started_at="2026-12-26T01:00:00.000Z",
            finished_at="2026-12-26T01:00:05.000Z",
            tool_calls=None,
            extra_metrics={},
        )
        sink.on_level_attempt_finished("v2_meta_1", att)  # type: ignore[arg-type]
        ckpt_kwargs = {
            "next_level_index": 2,
            "rule_store": {"rules": []},
            "used_reflections": 5,
            "completed_levels": [{"level_index": 1, "level_id": "hard-01", "passed": True}],
            "planned_level_indices": [1, 2, 3],
            "is_subset": True,
            "suite_manifest_hash": "mh_2",
            "game_file_hash": "gh_cube",
        }
        ckpt = EpisodeCheckpoint(**ckpt_kwargs)
        sink.on_episode_checkpoint("v2_meta_1", ckpt)
        sink.on_episode_finished(ep)  # type: ignore[arg-type]

        runs = db.query_all_runs(batch_id="b_meta")
        assert len(runs) == 1
        assert runs[0]["truncated_levels"] == 2

        atts = db.query_attempts(run_id="v2_meta_1")
        assert len(atts) == 1
        assert atts[0]["truncated_turns"] == 3
        assert atts[0]["started_at"] == "2026-12-26T01:00:00.000Z"
        assert atts[0]["finished_at"] == "2026-12-26T01:00:05.000Z"

        state = db.get_v2_resume_state(
            "b_meta",
            model="m1",
            thinking="high",
            llm_type="openai",
            game_id="cube",
            seed=0,
        )
        assert state is not None
        assert state["checkpoint"] == ckpt
        assert state["checkpoint"].planned_level_indices == [1, 2, 3]
        assert state["checkpoint"].is_subset is True
        assert state["checkpoint"].suite_manifest_hash == "mh_2"
        assert state["checkpoint"].game_file_hash == "gh_cube"


def test_v2_custom_suite_incomplete_query_and_manifest_roster_export(
    tmp_path: Path,
) -> None:
    import json

    import pytest

    from puregamebench.core.protocol import GAME_PROMPT_CODES, OPT_IN_ONLY_GAMES
    from puregamebench.storage.exporter import export_static_site
    from puregamebench.v2.protocol import V2_RULES_VERSION, V2_SUITE_VERSION

    core_games = sorted(set(GAME_PROMPT_CODES) - OPT_IN_ONLY_GAMES)
    replays_dir = tmp_path / "replays"
    replays_dir.mkdir()
    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    site_v2 = tmp_path / "site" / "v2"

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch(
            "b_custom",
            suite_type="custom",
            suite_id="my-custom",
            games=["sokoban", "sudoku"],
            models=["m1"],
        )
        db.upsert_batch(
            "b_off",
            suite_type="official",
            suite_id="official",
            games=core_games,
            models=["m1"],
        )

        def add_run(
            run_id: str,
            batch_id: str,
            suite_type: str,
            suite_id: str,
            game_id: str,
            seed: int,
            score: float,
            *,
            is_complete: bool = True,
            suite_version: str = V2_SUITE_VERSION,
        ) -> None:
            db.upsert_run(
                run_id,
                batch_id=batch_id,
                game_id=game_id,
                model="m1",
                llm_type="openai",
                thinking="high",
                suite_type=suite_type,
                suite_id=suite_id,
                suite_version=suite_version,
                rules_version=V2_RULES_VERSION,
                game_file_hash=f"gh_{game_id}",
                suite_manifest_hash="mh_c",
                is_complete=is_complete,
                started_at="2026-12-26T00:00:00.000Z",
                finished_at="2026-12-26T00:01:00.000Z",
                status="complete" if is_complete else "interrupted",
                passed_count=2,
                total_count=3,
                weighted_score=score,
                max_weighted_score=100.0,
                benchmark_version=2,
                seed=seed,
                oae_score=score,
                reflection_calls=10,
                stop_reason="game_won" if is_complete else "interrupted",
            )

        # Custom suite mixing core (sokoban) and opt-in (sudoku), with 2 seeds each.
        add_run("c_soko_0", "b_custom", "custom", "my-custom", "sokoban", 0, 70.0)
        add_run("c_soko_1", "b_custom", "custom", "my-custom", "sokoban", 1, 90.0)
        add_run("c_sudo_0", "b_custom", "custom", "my-custom", "sudoku", 0, 50.0)
        add_run("c_sudo_1", "b_custom", "custom", "my-custom", "sudoku", 1, 70.0)
        # Incomplete custom run excluded unless include_incomplete=True.
        add_run("c_soko_inc", "b_custom", "custom", "my-custom", "sokoban", 2, 10.0, is_complete=False)

        custom_lb = db.query_v2_leaderboard(suite_type="custom", suite_id="my-custom")
        assert len(custom_lb["leaderboard"]) == 1
        assert custom_lb["partial_leaderboard"] == []
        ce = custom_lb["leaderboard"][0]
        assert ce["games_completed"] == 2
        assert ce["oae_score"] == pytest.approx(70.0, abs=1e-4)
        assert ce["weighted_score"] == pytest.approx(70.0, abs=1e-4)
        assert ce["max_weighted_score"] == 100.0
        assert ce["seeds_count"] == 2
        assert ce["oae_std"] == pytest.approx(14.1421, abs=1e-3)

        custom_inc = db.query_v2_leaderboard(
            suite_type="custom", suite_id="my-custom", include_incomplete=True
        )
        assert custom_inc["leaderboard"][0]["oae_score"] == pytest.approx(58.3333, abs=1e-3)

        # Official incomplete run excluded by default, included with include_incomplete=True.
        add_run("o_soko_inc", "b_off", "official", "official", "sokoban", 0, 40.0, is_complete=False)
        assert db.query_v2_leaderboard()["partial_leaderboard"] == []
        off_inc = db.query_v2_leaderboard(include_incomplete=True)
        assert len(off_inc["partial_leaderboard"]) == 1
        assert off_inc["partial_leaderboard"][0]["oae_score"] == pytest.approx(40.0, abs=1e-4)

        # Export resolves underlying manifest roster keyed by v1.3 while emitting v2.0.
        add_run("o_soko_ok", "b_off", "official", "official", "sokoban", 0, 80.0, is_complete=True)
        export_static_site(
            db,
            replays_dir,
            web_dist,
            site_v2,
            official_manifest_games={"v2.0": ["sokoban", "cube", "sudoku"]},
        )

    idx = json.loads((site_v2 / "data" / "index.json").read_text(encoding="utf-8"))
    assert idx["active_suite_version"] == V2_SUITE_VERSION
    # Resolved from "v2.0" manifest minus opt-in "sudoku" -> ["cube", "sokoban"] (2 core games).
    assert idx["official"]["required_game_ids"] == ["cube", "sokoban"]
    assert idx["custom"]["suites"][0]["benchmark_version"] == 2
    assert idx["custom"]["suites"][0]["leaderboard"][0]["oae_score"] == pytest.approx(70.0, abs=1e-4)
    assert idx["custom"]["suites"][0]["leaderboard"][0]["seeds_count"] == 2
    assert idx["custom"]["suites"][0]["leaderboard"][0]["oae_std"] == pytest.approx(14.1421, abs=1e-3)


def test_v2_default_benchmark_version_and_exporter_resume_dedup_and_meta_truncation(
    tmp_path: Path,
) -> None:
    import json
    from puregamebench.storage.exporter import export_static_site
    from puregamebench.storage.replay import DEFAULT_EXCERPT_LIMIT

    db_path = tmp_path / "benchmark_v2.db"
    replays_dir = tmp_path / "replays"
    replays_dir.mkdir()
    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html></html>", encoding="utf-8")
    site_v2 = tmp_path / "site_v2"

    with BenchmarkDB(db_path) as db:
        conn = sqlite3.connect(db_path)
        try:
            col_defaults = {
                row[1]: row[4]
                for row in conn.execute("PRAGMA table_info(runs);").fetchall()
            }
        finally:
            conn.close()
        assert col_defaults["benchmark_version"] == "2"

        db.upsert_batch("b_res", suite_type="official", suite_id="official", status="complete")
        # Omitting benchmark_version on a v2 DB must default to 2 (not 1).
        db.upsert_run(
            "v2_r1",
            batch_id="b_res",
            game_id="sokoban",
            model="m1",
            llm_type="openai_completion",
            thinking="none",
            suite_type="official",
            suite_id="official",
            suite_version="v2.0",
            rules_version="v2-oae-1.0",
            game_file_hash="h_soko",
            suite_manifest_hash="mh1",
            is_complete=True,
            status="complete",
            passed_count=1,
            total_count=1,
            weighted_score=80.0,
            max_weighted_score=100.0,
            oae_score=80.0,
            stop_reason="game_won",
        )
        runs = db.query_all_runs(batch_id="b_res")
        assert runs[0]["benchmark_version"] == 2

        # Record superseded interrupted attempt + resumed winning attempt for same (run_id, level_id).
        db.record_attempt(
            "v2_att_old",
            run_id="v2_r1",
            game_id="sokoban",
            level_id="hard-01",
            puzzle_hash="ph1",
            tier="hard",
            passed=False,
            score=0.0,
            terminal="interrupted",
            level_index=1,
            ref_steps=10,
            oae_efficiency=0.0,
            started_at="2026-12-26T01:00:00.000Z",
            finished_at="2026-12-26T01:01:00.000Z",
        )
        db.record_attempt(
            "v2_att_new",
            run_id="v2_r1",
            game_id="sokoban",
            level_id="hard-01",
            puzzle_hash="ph1",
            tier="hard",
            passed=True,
            score=80.0,
            terminal="solved",
            level_index=1,
            ref_steps=10,
            oae_efficiency=0.8,
            started_at="2026-12-26T01:02:00.000Z",
            finished_at="2026-12-26T01:03:00.000Z",
        )
        (replays_dir / "v2_att_old.json").write_text(
            json.dumps({"attempt_id": "v2_att_old", "reflections": []}), encoding="utf-8"
        )
        (replays_dir / "v2_att_new.json").write_text(
            json.dumps(
                {
                    "attempt_id": "v2_att_new",
                    "reflections": [{"call_idx": 1, "meta": "X" * (DEFAULT_EXCERPT_LIMIT + 500)}],
                    "turns": [{"turn_idx": 1, "tool_calls": [{"result": "Y" * (DEFAULT_EXCERPT_LIMIT + 500)}]}],
                }
            ),
            encoding="utf-8",
        )

        export_static_site(db, replays_dir, web_dist, site_v2)

    idx = json.loads((site_v2 / "data" / "index.json").read_text(encoding="utf-8"))
    assert [a["attempt_id"] for a in idx["attempts_index"]] == ["v2_att_new"]
    assert not (site_v2 / "data" / "replays" / "v2_att_old.json").exists()
    exported_new = json.loads(
        (site_v2 / "data" / "replays" / "v2_att_new.json").read_text(encoding="utf-8")
    )
    assert len(exported_new["reflections"][0]["meta"]) == DEFAULT_EXCERPT_LIMIT
    assert len(exported_new["turns"][0]["tool_calls"][0]["result"]) == DEFAULT_EXCERPT_LIMIT


def test_sink_single_transaction_attempt_and_checkpoint_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pytest

    from puregamebench.core.protocol import TerminalReason
    from puregamebench.v2.protocol import (
        EpisodeCheckpoint,
        EpisodeResult,
        V2LevelAttemptRecord,
    )

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        sink = db.as_v2_sink(game_file_hashes={"cube": "gh_cube"})
        ep = EpisodeResult(
            run_id="r_tx",
            batch_id="b_tx",
            game_id="cube",
            seed=0,
            model="m1",
            thinking="none",
            llm_type="openai_completion",
            suite_manifest_hash="mh_tx",
        )
        sink.on_episode_start(ep)
        db.flush()

        # Failure inside checkpoint update rolls back the level_attempts insert in the same tx.
        def _boom(_conn: sqlite3.Connection, _run_id: str, _payload: str) -> None:
            raise RuntimeError("injected checkpoint failure")

        monkeypatch.setattr(BenchmarkDB, "_do_save_episode_checkpoint", staticmethod(_boom))
        att_fail = V2LevelAttemptRecord(
            attempt_id="a_tx_fail",
            run_id="r_tx",
            game_id="cube",
            level_id="cube-hard-01",
            level_index=1,
            puzzle_hash="ph1",
            tier="hard",
            passed=True,
            score_delta=16.6667,
            oae_efficiency=1.0,
            ref_steps=12,
            steps=12,
            reflection_calls=3,
            reset_count=0,
            terminal=TerminalReason.SOLVED,
        )
        ckpt = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={"rules": [{"id": 1, "text": "r1"}]},
            used_reflections=3,
            completed_levels=[{"level_index": 1, "solved": True}],
        )
        sink.on_level_attempt_finished("r_tx", att_fail, checkpoint=ckpt)
        with pytest.raises(RuntimeError, match="injected checkpoint failure"):
            db.flush()
        assert db.query_attempts(run_id="r_tx") == []
        assert db.query_all_runs(batch_id="b_tx")[0]["episode_state_json"] is None

        # Restore checkpoint writer: both attempt and checkpoint commit atomically.
        monkeypatch.undo()
        sink.on_level_attempt_finished("r_tx", att_fail, checkpoint=ckpt)
        db.flush()
        assert [a["attempt_id"] for a in db.query_attempts(run_id="r_tx")] == ["a_tx_fail"]
        resume = db.get_v2_resume_state(
            "b_tx",
            model="m1",
            thinking="none",
            llm_type="openai_completion",
            game_id="cube",
            seed=0,
        )
        assert resume is not None
        assert resume["checkpoint"] is not None
        assert resume["checkpoint"].next_level_index == 2


def test_sink_persists_tool_calls_reflection_calls_and_extra_metrics(
    tmp_path: Path,
) -> None:
    import json

    from puregamebench.core.protocol import TerminalReason
    from puregamebench.v2.protocol import EpisodeResult, V2LevelAttemptRecord

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        sink = db.as_v2_sink(game_file_hashes={"cube": "gh_cube"})
        ep_api = EpisodeResult(
            run_id="r_api",
            batch_id="b_cols",
            game_id="cube",
            seed=0,
            model="m_api",
            thinking="none",
            llm_type="openai_completion",
        )
        sink.on_episode_start(ep_api)
        sink.on_level_attempt_finished(
            "r_api",
            V2LevelAttemptRecord(
                attempt_id="a_api",
                run_id="r_api",
                game_id="cube",
                level_id="cube-hard-01",
                level_index=1,
                puzzle_hash="p1",
                tier="hard",
                passed=True,
                score_delta=16.6667,
                oae_efficiency=1.0,
                ref_steps=12,
                steps=12,
                reflection_calls=7,
                reset_count=0,
                terminal=TerminalReason.SOLVED,
            ),
        )
        ep_cli = EpisodeResult(
            run_id="r_cli",
            batch_id="b_cli",
            game_id="cube",
            seed=0,
            model="m_cli",
            thinking="none",
            llm_type="claude_code_cli",
        )
        sink.on_episode_start(ep_cli)
        sink.on_level_attempt_finished(
            "r_cli",
            V2LevelAttemptRecord(
                attempt_id="a_cli",
                run_id="r_cli",
                game_id="cube",
                level_id="cube-hard-01",
                level_index=1,
                puzzle_hash="p1",
                tier="hard",
                passed=False,
                score_delta=0.0,
                oae_efficiency=0.0,
                ref_steps=12,
                steps=5,
                reflection_calls=0,
                tool_calls=19,
                reset_count=0,
                terminal=TerminalReason.FAILED_FINAL_ATTEMPT,
                extra_metrics={"policy_violation": True, "cli_session_id": "sess-secret"},
            ),
        )
        atts = {a["attempt_id"]: a for a in db.query_attempts()}
        assert atts["a_api"]["tool_calls"] == 7
        assert atts["a_api"]["reflection_calls"] == 7
        assert json.loads(atts["a_api"]["extra_metrics_json"]) == {}
        assert atts["a_cli"]["tool_calls"] == 19
        assert atts["a_cli"]["reflection_calls"] == 0
        assert json.loads(atts["a_cli"]["extra_metrics_json"])["policy_violation"] is True


def test_check_batch_harness_rejects_cross_harness_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        assert db.check_batch_harness("missing_batch", expected_cli=False) is None
        assert db.check_batch_harness("missing_batch", expected_cli=True) is None

        db.upsert_batch(
            "b_api",
            suite_type="official",
            suite_id="v2.0",
            models=[{"model": "m1", "llm_type": "openai_completion"}],
        )
        db.upsert_run(
            "r_api",
            batch_id="b_api",
            game_id="cube",
            model="m1",
            llm_type="openai_completion",
            thinking="none",
            suite_type="official",
            suite_id="v2.0",
            suite_version="v2.0",
            rules_version="v2-oae-1.0",
            game_file_hash="h",
            suite_manifest_hash="mh",
        )
        assert db.check_batch_harness("b_api", expected_cli=False) is None
        err_cli = db.check_batch_harness("b_api", expected_cli=True)
        assert err_cli is not None and "python run.py run" in err_cli

        db.upsert_batch(
            "b_codex",
            suite_type="official",
            suite_id="v2.0",
            models=[{"model": "m2", "llm_type": "codex_cli"}],
        )
        db.upsert_run(
            "r_codex",
            batch_id="b_codex",
            game_id="cube",
            model="m2",
            llm_type="codex_cli",
            thinking="none",
            suite_type="official",
            suite_id="v2.0",
            suite_version="v2.0",
            rules_version="v2-oae-1.0",
            game_file_hash="h",
            suite_manifest_hash="mh",
        )
        assert db.check_batch_harness("b_codex", expected_cli=True) is None
        err_api = db.check_batch_harness("b_codex", expected_cli=False)
        assert err_api is not None and "python run_cli.py run" in err_api


def test_export_static_site_missing_db_zero_disk_writes_sanitization_and_missing_dist(
    tmp_path: Path,
) -> None:
    import json
    import pytest

    from puregamebench import cli
    from puregamebench.storage.exporter import export_static_site

    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>v2</html>", encoding="utf-8")

    # 1. Non-existent DB via CLI leaderboard build must not create .db / -wal / -shm.
    empty_data = tmp_path / "empty_data"
    out_missing = tmp_path / "site_missing"
    rc = cli.main(
        [
            "leaderboard",
            "build",
            "--data-dir",
            str(empty_data),
            "--web-dist",
            str(web_dist),
            "--out",
            str(out_missing),
        ]
    )
    assert rc == 0
    assert not any(empty_data.glob("*.db*")) if empty_data.exists() else True
    missing_idx = json.loads((out_missing / "data" / "index.json").read_text(encoding="utf-8"))
    assert missing_idx["benchmark_version"] == 2
    assert missing_idx["official"]["leaderboard"] == []
    assert missing_idx["runs"] == []
    assert missing_idx["attempts_index"] == []
    assert len(missing_idx["games"]) == 22

    # 2. Empty DB produces the exact same index schema (excluding generated_at).
    empty_db_path = tmp_path / "benchmark_v2.db"
    out_empty = tmp_path / "site_empty"
    with BenchmarkDB(empty_db_path) as db:
        export_static_site(db, tmp_path / "replays", web_dist, out_empty)
    empty_idx = json.loads((out_empty / "data" / "index.json").read_text(encoding="utf-8"))
    missing_cmp = dict(missing_idx)
    empty_cmp = dict(empty_idx)
    missing_cmp.pop("generated_at", None)
    empty_cmp.pop("generated_at", None)
    assert missing_cmp == empty_cmp

    # 3. Sanitization strips cli_session_id, cli_error_message, and local host paths.
    replays_dir = tmp_path / "replays_sec"
    replays_dir.mkdir()
    (replays_dir / "a_sec.json").write_text(
        json.dumps(
            {
                "attempt_id": "a_sec",
                "cli_session_id": "sess-99",
                "cli_error_message": "token error",
                "cwd": "/Users/alice/private",
            }
        ),
        encoding="utf-8",
    )
    sec_db = tmp_path / "sec.db"
    out_sec = tmp_path / "site_sec"
    with BenchmarkDB(sec_db) as db:
        db.upsert_batch("b_sec", suite_type="official", suite_id="v2.0", status="complete")
        db.upsert_run(
            "r_sec",
            batch_id="b_sec",
            game_id="cube",
            model="m1",
            llm_type="claude_code_cli",
            thinking="none",
            suite_type="official",
            suite_id="v2.0",
            suite_version="v2.0",
            rules_version="v2-oae-1.0",
            game_file_hash="h",
            suite_manifest_hash="mh",
            is_complete=True,
            status="complete",
            total_count=3,
            stop_reason="policy_violation",
            episode_state_json=json.dumps({"rule_store": {"rules": ["SECRET_RULE_TEXT"]}}),
        )
        db.record_attempt(
            "a_sec",
            run_id="r_sec",
            game_id="cube",
            level_id="cube-hard-01",
            puzzle_hash="ph",
            tier="hard",
            passed=False,
            score=0.0,
            terminal="failed_final_attempt",
            raw_log_relpath="logs/a_sec.jsonl",
            extra_metrics={
                "policy_violation": True,
                "cli_session_id": "sess-99",
                "cli_error_message": "boom",
                "log_path": "/Users/alice/logs/a_sec.jsonl",
                "workspace": "/home/bob/secret_repo",
                "note": "Failed reading /Users/bob/x",
                "etc_ref": "see /etc/hosts now",
                "vol_ref": "/Volumes/d/f",
                "sites_ref": "/Sites/proj/a.py",
                "win_ref": r"err C:\Users\bob\secret.txt",
            },
        )
        export_static_site(db, replays_dir, web_dist, out_sec)
    sec_idx_raw = (out_sec / "data" / "index.json").read_text(encoding="utf-8")
    assert "cli_session_id" not in sec_idx_raw
    assert "cli_error_message" not in sec_idx_raw
    assert "episode_state_json" not in sec_idx_raw
    assert "SECRET_RULE_TEXT" not in sec_idx_raw
    assert "/Users/alice" not in sec_idx_raw
    assert "/Users/bob/x" not in sec_idx_raw
    assert "/home/bob" not in sec_idx_raw
    assert "/etc/hosts" not in sec_idx_raw
    assert "/Volumes/d/f" not in sec_idx_raw
    assert "/Sites/proj" not in sec_idx_raw
    assert r"C:\\Users\\bob" not in sec_idx_raw
    sec_att = json.loads(sec_idx_raw)["attempts_index"][0]
    assert sec_att["extra_metrics"] == {"policy_violation": True}
    sec_replay = (out_sec / "data" / "replays" / "a_sec.json").read_text(encoding="utf-8")
    assert "cli_session_id" not in sec_replay
    assert "cli_error_message" not in sec_replay
    assert "/Users/alice" not in sec_replay

    # 4. Missing web/dist fails explicitly without writing placeholder HTML.
    out_nodist = tmp_path / "site_nodist"
    with pytest.raises(FileNotFoundError, match="web"):
        export_static_site(None, tmp_path / "replays", tmp_path / "does_not_exist", out_nodist)
    assert not (out_nodist / "index.html").exists()


def test_sink_rejects_episode_finished_after_attempt_checkpoint_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pytest

    from puregamebench.core.protocol import TerminalReason
    from puregamebench.v2.protocol import (
        EpisodeCheckpoint,
        EpisodeResult,
        V2LevelAttemptRecord,
    )

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        sink = db.as_v2_sink(game_file_hashes={"cube": "gh_cube"})
        ep_start = EpisodeResult(
            run_id="r_fail_fin",
            batch_id="b_fail_fin",
            game_id="cube",
            seed=0,
            model="m1",
            thinking="none",
            llm_type="openai_completion",
            suite_manifest_hash="mh_ff",
        )
        sink.on_episode_start(ep_start)
        db.flush()

        def _boom(_conn: sqlite3.Connection, _run_id: str, _payload: str) -> None:
            raise RuntimeError("injected checkpoint failure")

        monkeypatch.setattr(BenchmarkDB, "_do_save_episode_checkpoint", staticmethod(_boom))
        att = V2LevelAttemptRecord(
            attempt_id="a_ff_1",
            run_id="r_fail_fin",
            game_id="cube",
            level_id="cube-hard-01",
            level_index=1,
            puzzle_hash="ph1",
            tier="hard",
            passed=True,
            score_delta=16.6667,
            oae_efficiency=1.0,
            ref_steps=12,
            steps=12,
            reflection_calls=3,
            reset_count=0,
            terminal=TerminalReason.SOLVED,
        )
        ckpt = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={"rules": [{"id": 1, "text": "r1"}]},
            used_reflections=3,
            completed_levels=[{"level_index": 1, "solved": True}],
        )
        ep_done = EpisodeResult(
            run_id="r_fail_fin",
            batch_id="b_fail_fin",
            game_id="cube",
            seed=0,
            model="m1",
            thinking="none",
            llm_type="openai_completion",
            suite_manifest_hash="mh_ff",
            stop_reason="game_won",
            is_complete=True,
            oae_score=100.0,
            passed_count=3,
            total_count=3,
            checkpoint=ckpt,
        )
        sink.on_level_attempt_finished("r_fail_fin", att, checkpoint=ckpt)
        sink.on_episode_finished(ep_done)
        with pytest.raises(RuntimeError, match="injected checkpoint failure"):
            db.flush()

        assert db.query_attempts(run_id="r_fail_fin") == []
        run_row = db.query_all_runs(batch_id="b_fail_fin")[0]
        assert run_row["is_complete"] == 0
        assert run_row["episode_state_json"] is None

        # Subsequent call after flush must also be rejected with the original error.
        with pytest.raises(RuntimeError, match="injected checkpoint failure"):
            sink.on_episode_finished(ep_done)




