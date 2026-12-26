"""Tests for backward-compatible Agent (PGB / Claude / Codex) leaderboard support in src/."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from puregamebench import cli
from puregamebench.core.orchestrator import RankedModel
from puregamebench.core.protocol import TerminalReason
from puregamebench.display.tui import render_podium_ascii
from puregamebench.storage.db import (
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    BenchmarkDB,
    agent_label_for_llm_type,
)
from puregamebench.storage.exporter import export_static_site


def _insert_official_run(
    db: BenchmarkDB,
    *,
    run_id: str,
    batch_id: str,
    game_id: str,
    model: str,
    thinking: str,
    llm_type: str,
    weighted_score: float,
    max_weighted_score: float = 10.0,
    passed_count: int = 5,
    total_count: int = 10,
    total_input_tokens: int = 1000,
    total_output_tokens: int = 500,
    total_duration_ms: int = 5000,
    total_steps: int = 20,
    game_file_hash: str = "h_game_1",
    suite_manifest_hash: str = "smh_v1",
    suite_version: str = "v1.0",
    rules_version: str = "2.0",
    started_at: str = "2026-12-16T01:00:00Z",
    finished_at: str = "2026-12-16T01:05:00Z",
    is_complete: bool = True,
) -> None:
    db.upsert_run(
        run_id,
        batch_id=batch_id,
        game_id=game_id,
        model=model,
        llm_type=llm_type,
        thinking=thinking,
        suite_type="official",
        suite_id=suite_version,
        suite_version=suite_version,
        rules_version=rules_version,
        game_file_hash=game_file_hash,
        suite_manifest_hash=suite_manifest_hash,
        is_complete=is_complete,
        status="complete" if is_complete else "incomplete",
        passed_count=passed_count,
        total_count=total_count,
        weighted_score=weighted_score,
        max_weighted_score=max_weighted_score,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_duration_ms=total_duration_ms,
        total_steps=total_steps,
        started_at=started_at,
        finished_at=finished_at,
    )


def test_same_model_pgb_claude_codex_coexist(tmp_path: Path) -> None:
    """Same (model, thinking) separates PGB / Claude / Codex while API protocols collapse to PGB."""
    assert LLM_TYPE_CLAUDE_CODE == "claude_code_cli"
    assert LLM_TYPE_CODEX == "codex_cli"
    assert agent_label_for_llm_type("claude_code_cli") == "Claude"
    assert agent_label_for_llm_type(" CLAUDE_CODE_CLI ") == "Claude"
    assert agent_label_for_llm_type("codex_cli") == "Codex"
    assert agent_label_for_llm_type(" CODEX_CLI ") == "Codex"
    for raw in ("anthropic_message", "openai_completion", "openai_response", "", None, "legacy"):
        assert agent_label_for_llm_type(raw) == "PGB"

    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        for bid in ("b_pgb_1", "b_pgb_2", "b_cli"):
            db.upsert_batch(bid, suite_type="official", suite_id="v1.0")

        # Older PGB run (anthropic_message) with higher score, superseded by newer PGB run (openai_completion).
        _insert_official_run(
            db,
            run_id="r_pgb_old",
            batch_id="b_pgb_1",
            game_id="sokoban",
            model="claude-opus-5-5",
            thinking="max",
            llm_type="anthropic_message",
            weighted_score=9.5,
            started_at="2026-12-16T01:00:00Z",
            finished_at="2026-12-16T01:05:00Z",
        )
        _insert_official_run(
            db,
            run_id="r_pgb_new",
            batch_id="b_pgb_2",
            game_id="sokoban",
            model="claude-opus-5-5",
            thinking="max",
            llm_type="openai_completion",
            weighted_score=7.0,
            started_at="2026-12-16T02:00:00Z",
            finished_at="2026-12-16T02:05:00Z",
        )
        # Same (model, thinking) under Claude and Codex with identical metrics -> tie at rank #1,
        # deterministic agent tie-break places Claude before Codex.
        _insert_official_run(
            db,
            run_id="r_codex",
            batch_id="b_cli",
            game_id="sokoban",
            model="claude-opus-5-5",
            thinking="max",
            llm_type=LLM_TYPE_CODEX,
            weighted_score=8.5,
            started_at="2026-12-16T03:00:00Z",
            finished_at="2026-12-16T03:05:00Z",
        )
        _insert_official_run(
            db,
            run_id="r_claude",
            batch_id="b_cli",
            game_id="sokoban",
            model="claude-opus-5-5",
            thinking="max",
            llm_type=LLM_TYPE_CLAUDE_CODE,
            weighted_score=8.5,
            started_at="2026-12-16T03:10:00Z",
            finished_at="2026-12-16T03:15:00Z",
        )
        db.flush()

        board = db.query_official_leaderboard(suite_version="v1.0", rules_version="2.0")
        lb = board["leaderboard"]
        assert len(lb) == 3
        assert [(e["rank"], e["model"], e["thinking"], e["agent"], e["llm_type"], e["weighted_score"]) for e in lb] == [
            (1, "claude-opus-5-5", "max", "Claude", "claude_code_cli", 8.5),
            (1, "claude-opus-5-5", "max", "Codex", "codex_cli", 8.5),
            (3, "claude-opus-5-5", "max", "PGB", "openai_completion", 7.0),
        ]

    # Also verify _build_hash_profiles keeps per-agent multi-game cohorts separate when manifest hash is empty.
    with BenchmarkDB(tmp_path / "hash_profiles.db") as db:
        db.upsert_batch("b_h", suite_type="official", suite_id="v1.0")
        for gid, h in (("sokoban", "hA1"), ("guess", "hA2")):
            _insert_official_run(
                db,
                run_id=f"pgb_{gid}",
                batch_id="b_h",
                game_id=gid,
                model="shared-model",
                thinking="max",
                llm_type="openai_completion",
                weighted_score=6.0,
                game_file_hash=h,
                suite_manifest_hash="",
                started_at="2026-12-16T01:00:00Z",
                finished_at="2026-12-16T01:05:00Z",
            )
        for gid, h in (("sokoban", "hB1"), ("guess", "hB2")):
            _insert_official_run(
                db,
                run_id=f"claude_{gid}",
                batch_id="b_h",
                game_id=gid,
                model="shared-model",
                thinking="max",
                llm_type=LLM_TYPE_CLAUDE_CODE,
                weighted_score=9.0,
                game_file_hash=h,
                suite_manifest_hash="",
                started_at="2026-12-16T02:00:00Z",
                finished_at="2026-12-16T02:05:00Z",
            )
        db.flush()

        res = db.query_official_leaderboard(suite_version="v1.0", rules_version="2.0")
        assert len(res["groups"]) == 2
        cohort_summaries = [
            (g["game_file_hashes"], [(e["agent"], e["games_completed"]) for e in g["leaderboard"]])
            for g in res["groups"]
        ]
        assert ({"guess": "hB2", "sokoban": "hB1"}, [("Claude", 2)]) in cohort_summaries
        assert ({"guess": "hA2", "sokoban": "hA1"}, [("PGB", 2)]) in cohort_summaries


def test_resume_completed_levels_isolates_agent(tmp_path: Path) -> None:
    """include_agent=True isolates resume keys by agent while default keeps 4-tuple backward compat."""
    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        batch_id = "b_cli_resume"
        db.upsert_batch(batch_id, suite_type="official", suite_id="v1.0")
        db.upsert_run(
            "r_claude",
            batch_id=batch_id,
            game_id="sokoban",
            model="gpt-6.2-sol",
            llm_type=LLM_TYPE_CLAUDE_CODE,
            thinking="max",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="2.0",
        )
        db.upsert_run(
            "r_codex",
            batch_id=batch_id,
            game_id="sokoban",
            model="gpt-6.2-sol",
            llm_type=LLM_TYPE_CODEX,
            thinking="max",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="2.0",
        )

        # Claude solves easy-01 at T1; Codex later fails easy-01 with api_error at T2.
        db.record_attempt(
            "att_claude_1",
            run_id="r_claude",
            game_id="sokoban",
            level_id="easy-01",
            puzzle_hash="ph_01",
            tier="easy",
            passed=True,
            score=1.0,
            terminal=TerminalReason.SOLVED,
            started_at="2026-12-16T01:00:00Z",
            finished_at="2026-12-16T01:01:00Z",
        )
        db.record_attempt(
            "att_codex_1",
            run_id="r_codex",
            game_id="sokoban",
            level_id="easy-01",
            puzzle_hash="ph_01",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
            started_at="2026-12-16T01:02:00Z",
            finished_at="2026-12-16T01:03:00Z",
        )
        # Codex solves easy-02 cleanly (so default 4-tuple result is non-empty too).
        db.record_attempt(
            "att_codex_2",
            run_id="r_codex",
            game_id="sokoban",
            level_id="easy-02",
            puzzle_hash="ph_02",
            tier="easy",
            passed=True,
            score=1.0,
            terminal=TerminalReason.SOLVED,
            started_at="2026-12-16T01:04:00Z",
            finished_at="2026-12-16T01:05:00Z",
        )
        db.flush()

        # Backward compatibility: default get_completed_levels returns exact 4-tuples.
        legacy_completed = db.get_completed_levels(batch_id)
        assert legacy_completed == {("sokoban", "gpt-6.2-sol", "max", "easy-02")}
        assert all(len(key) == 4 for key in legacy_completed)

        # Agent-aware mode: Codex's later api_error does NOT hide Claude's completed easy-01!
        agent_completed = db.get_completed_levels(batch_id, include_agent=True)
        assert ("sokoban", "gpt-6.2-sol", "max", "Claude", "easy-01") in agent_completed
        assert ("sokoban", "gpt-6.2-sol", "max", "Codex", "easy-01") not in agent_completed
        assert ("sokoban", "gpt-6.2-sol", "max", "Codex", "easy-02") in agent_completed
        assert all(len(key) == 5 for key in agent_completed)

        # query_all_runs supports optional llm_type keyword filter.
        claude_runs = db.query_all_runs(batch_id=batch_id, llm_type=LLM_TYPE_CLAUDE_CODE)
        assert [r["run_id"] for r in claude_runs] == ["r_claude"]
        codex_runs = db.query_all_runs(batch_id=batch_id, llm_type=LLM_TYPE_CODEX)
        assert [r["run_id"] for r in codex_runs] == ["r_codex"]
        all_runs = db.query_all_runs(batch_id=batch_id)
        assert {r["run_id"] for r in all_runs} == {"r_claude", "r_codex"}


def test_exporter_and_cli_leaderboard_include_agent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exporter, CLI aggregation/display, and render_podium_ascii include Agent cleanly."""
    data_dir = tmp_path / "data"
    replays_dir = data_dir / "replays"
    replays_dir.mkdir(parents=True)
    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>PGB</html>", encoding="utf-8")
    out_dir = tmp_path / "site"

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        for bid, stype, sid in (
            ("b_off", "official", "v0.1"),
            ("b_cust", "custom", "custom-agent-1"),
            ("b_leg", "legacy", "legacy"),
        ):
            db.upsert_batch(bid, suite_type=stype, suite_id=sid)

        # Official runs: 2 core games required (sokoban + guess) for full board; partial model covers only sokoban.
        for llm_type, score in (
            ("anthropic_message", 6.0),
            (LLM_TYPE_CLAUDE_CODE, 9.0),
            (LLM_TYPE_CODEX, 8.0),
        ):
            for gid in ("sokoban", "guess"):
                rid = f"off_{llm_type}_{gid}"
                _insert_official_run(
                    db,
                    run_id=rid,
                    batch_id="b_off",
                    game_id=gid,
                    model="claude-opus-5-5",
                    thinking="max",
                    llm_type=llm_type,
                    weighted_score=score,
                    suite_version="v0.1",
                    game_file_hash=f"h_{gid}",
                    suite_manifest_hash="smh_2g",
                )
        # Partial coverage run (only sokoban) for Claude on another model.
        _insert_official_run(
            db,
            run_id="off_partial_claude",
            batch_id="b_off",
            game_id="sokoban",
            model="partial-model",
            thinking="max",
            llm_type=LLM_TYPE_CLAUDE_CODE,
            weighted_score=5.0,
            suite_version="v0.1",
            game_file_hash="h_sokoban",
            suite_manifest_hash="smh_2g",
        )

        # Attempts for official runs across all 3 agents.
        for att_id, run_id in (
            ("att_pgb", "off_anthropic_message_sokoban"),
            ("att_claude", f"off_{LLM_TYPE_CLAUDE_CODE}_sokoban"),
            ("att_codex", f"off_{LLM_TYPE_CODEX}_sokoban"),
        ):
            db.record_attempt(
                att_id,
                run_id=run_id,
                game_id="sokoban",
                level_id="sokoban-easy-01",
                puzzle_hash="ph_s1",
                tier="easy",
                passed=True,
                score=1.0,
                terminal=TerminalReason.SOLVED,
                started_at="2026-12-16T01:00:00Z",
                finished_at="2026-12-16T01:01:00Z",
            )

        # Custom suite runs with same (model, thinking) across PGB / Claude / Codex.
        for llm_type, score in (
            ("openai_completion", 4.0),
            (LLM_TYPE_CLAUDE_CODE, 7.0),
            (LLM_TYPE_CODEX, 6.0),
        ):
            db.upsert_run(
                f"cust_{llm_type}",
                batch_id="b_cust",
                game_id="sokoban",
                model="claude-opus-5-5",
                llm_type=llm_type,
                thinking="max",
                suite_type="custom",
                suite_id="custom-agent-1",
                suite_version="custom",
                rules_version="2.0",
                game_file_hash="h_custom",
                suite_manifest_hash="",
                is_complete=True,
                status="complete",
                passed_count=4,
                total_count=5,
                weighted_score=score,
                max_weighted_score=10.0,
                total_input_tokens=500,
                total_output_tokens=200,
                total_duration_ms=2000,
                total_steps=10,
                started_at="2026-12-16T04:00:00Z",
                finished_at="2026-12-16T04:02:00Z",
            )

        # Legacy run.
        db.upsert_run(
            "leg_1",
            batch_id="b_leg",
            game_id="sokoban",
            model="legacy-model",
            llm_type="legacy_import",
            thinking="none",
            suite_type="legacy",
            suite_id="legacy",
            suite_version="legacy",
            rules_version="1.0",
            is_complete=True,
            status="legacy_imported",
            passed_count=2,
            total_count=3,
            weighted_score=3.0,
            max_weighted_score=5.0,
            started_at="2025-10-01T00:00:00Z",
            finished_at="2025-10-01T00:05:00Z",
        )
        db.flush()

        export_static_site(db, replays_dir, web_dist, out_dir)

    index = json.loads((out_dir / "data" / "index.json").read_text(encoding="utf-8"))

    # 1. Official leaderboard entries carry agent & llm_type without colliding.
    off_lb = index["official"]["leaderboard"]
    assert [(e["agent"], e["llm_type"], e["weighted_score"]) for e in off_lb] == [
        ("Claude", "claude_code_cli", 18.0),
        ("Codex", "codex_cli", 16.0),
        ("PGB", "anthropic_message", 12.0),
    ]
    assert index["official"]["partial_leaderboard"][0]["agent"] == "Claude"
    assert index["official"]["partial_leaderboard"][0]["llm_type"] == "claude_code_cli"

    # 2. Custom suite leaderboard carries all 3 agents distinctly.
    cust_lb = index["custom"]["suites"][0]["leaderboard"]
    assert [(e["agent"], e["llm_type"], e["weighted_score"]) for e in cust_lb] == [
        ("Claude", "claude_code_cli", 7.0),
        ("Codex", "codex_cli", 6.0),
        ("PGB", "openai_completion", 4.0),
    ]

    # 3. runs and attempts_index both include agent (and attempts_index includes llm_type).
    runs_by_id = {r["run_id"]: r for r in index["runs"]}
    assert runs_by_id["off_anthropic_message_sokoban"]["agent"] == "PGB"
    assert runs_by_id[f"off_{LLM_TYPE_CLAUDE_CODE}_sokoban"]["agent"] == "Claude"
    assert runs_by_id[f"off_{LLM_TYPE_CODEX}_sokoban"]["agent"] == "Codex"

    attempts_by_id = {a["attempt_id"]: a for a in index["attempts_index"]}
    assert (attempts_by_id["att_pgb"]["agent"], attempts_by_id["att_pgb"]["llm_type"]) == (
        "PGB",
        "anthropic_message",
    )
    assert (attempts_by_id["att_claude"]["agent"], attempts_by_id["att_claude"]["llm_type"]) == (
        "Claude",
        "claude_code_cli",
    )
    assert (attempts_by_id["att_codex"]["agent"], attempts_by_id["att_codex"]["llm_type"]) == (
        "Codex",
        "codex_cli",
    )

    # 4. CLI _aggregate_runs_leaderboard separates agents & collapses PGB API protocols.
    agg = cli._aggregate_runs_leaderboard(
        [
            {
                "model": "m1",
                "thinking": "max",
                "game_id": "sokoban",
                "llm_type": "openai_completion",
                "passed_count": 3,
                "total_count": 5,
                "weighted_score": 5.0,
                "max_weighted_score": 10.0,
                "total_input_tokens": 100,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "total_output_tokens": 50,
                "total_duration_ms": 1000,
                "total_steps": 5,
                "finished_at": "2026-12-16T02:00:00Z",
            },
            {
                "model": "m1",
                "thinking": "max",
                "game_id": "sokoban",
                "llm_type": "anthropic_message",
                "passed_count": 5,
                "total_count": 5,
                "weighted_score": 9.0,
                "max_weighted_score": 10.0,
                "total_input_tokens": 100,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "total_output_tokens": 50,
                "total_duration_ms": 1000,
                "total_steps": 5,
                "finished_at": "2026-12-16T01:00:00Z",
            },
            {
                "model": "m1",
                "thinking": "max",
                "game_id": "sokoban",
                "llm_type": LLM_TYPE_CLAUDE_CODE,
                "passed_count": 4,
                "total_count": 5,
                "weighted_score": 8.0,
                "max_weighted_score": 10.0,
                "total_input_tokens": 100,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "total_output_tokens": 50,
                "total_duration_ms": 1000,
                "total_steps": 5,
                "finished_at": "2026-12-16T02:00:00Z",
            },
            {
                "model": "m1",
                "thinking": "max",
                "game_id": "sokoban",
                "llm_type": LLM_TYPE_CODEX,
                "passed_count": 4,
                "total_count": 5,
                "weighted_score": 7.0,
                "max_weighted_score": 10.0,
                "total_input_tokens": 100,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "total_output_tokens": 50,
                "total_duration_ms": 1000,
                "total_steps": 5,
                "finished_at": "2026-12-16T02:00:00Z",
            },
        ]
    )
    assert [(e["agent"], e["llm_type"], e["weighted_score"]) for e in agg] == [
        ("Claude", "claude_code_cli", 8.0),
        ("Codex", "codex_cli", 7.0),
        ("PGB", "openai_completion", 5.0),
    ]

    # 5. CLI `leaderboard show` renders Agent column (without Cache, pass %, or seconds) and [agent] in partial/legacy listings.
    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--data-dir", str(data_dir)]) == 0
    off_txt = capsys.readouterr().out
    assert "Agent" in off_txt
    assert "Cache" not in off_txt
    assert "%" not in off_txt
    assert "Claude" in off_txt and "Codex" in off_txt and "PGB" in off_txt
    partial_sec = off_txt.split("Partial coverage", 1)[1]
    assert "[Claude]" in partial_sec and "partial-model" in partial_sec
    assert "--resume b_off" in partial_sec

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--include-incomplete", "--data-dir", str(data_dir)]) == 0
    inc_txt = capsys.readouterr().out
    assert "Agent" in inc_txt
    assert "Cache" not in inc_txt
    assert "%" not in inc_txt

    assert cli.main(["leaderboard", "show", "--suite", "legacy", "--data-dir", str(data_dir)]) == 0
    leg_txt = capsys.readouterr().out
    assert "Cache" not in leg_txt
    assert "%" not in leg_txt
    assert "[PGB]" in leg_txt and "legacy-model" in leg_txt

    # 6. render_podium_ascii works both WITH explicit `agent` and WITHOUT it (fallback via llm_type / PGB).
    podium_explicit = render_podium_ascii(off_lb)
    assert "Agent" in podium_explicit
    assert "Claude" in podium_explicit
    assert "Codex" in podium_explicit
    assert "PGB" in podium_explicit

    podium_implicit = render_podium_ascii(
        [
            RankedModel(
                rank=1,
                model="m-cli",
                thinking="max",
                weighted_score=10.0,
                max_weighted_score=10.0,
                passed_count=5,
                evaluated_count=5,
                completed_count=5,
                total_count=5,
                pass_rate=1.0,
                total_input_tokens=1000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                total_output_tokens=200,
                total_tokens=1200,
                total_duration_ms=5000,
                total_steps=10,
                truncated_levels=0,
                llm_type=LLM_TYPE_CLAUDE_CODE,
            ),
            RankedModel(
                rank=2,
                model="m-cli",
                thinking="max",
                weighted_score=9.0,
                max_weighted_score=10.0,
                passed_count=4,
                evaluated_count=5,
                completed_count=5,
                total_count=5,
                pass_rate=0.8,
                total_input_tokens=1000,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                total_output_tokens=200,
                total_tokens=1200,
                total_duration_ms=5000,
                total_steps=10,
                truncated_levels=0,
                llm_type=LLM_TYPE_CODEX,
            ),
            {
                "rank": 3,
                "model": "m-legacy-dict",
                "thinking": "none",
                "weighted_score": 5.0,
                "max_weighted_score": 10.0,
                "passed_count": 2,
                "total_count": 5,
                "total_tokens": 500,
                "total_duration_ms": 2000,
                "total_steps": 5,
            },
        ]
    )
    assert "Agent" in podium_implicit
    assert "Claude" in podium_implicit
    assert "Codex" in podium_implicit
    assert "PGB" in podium_implicit
