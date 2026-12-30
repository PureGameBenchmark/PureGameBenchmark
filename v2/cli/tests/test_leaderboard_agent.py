"""Tests for v2 co-leaderboard (PGB / Claude / Codex) and complete 0-score inclusion."""
from __future__ import annotations

import json
from pathlib import Path

from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import OPT_IN_ONLY_GAMES, TerminalReason
from puregamebench.display.tui import render_podium_ascii
from puregamebench.storage.db import (
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    BenchmarkDB,
    agent_label_for_llm_type,
)
from puregamebench.storage.exporter import export_static_site
from puregamebench.suites.loader import load_suite
from puregamebench.v2.protocol import (
    V2_RULES_VERSION,
    EpisodeResult,
    V2LevelAttemptRecord,
)

from puregamebench_cli.orchestrator import CliRankedModel


def test_same_model_pgb_claude_codex_coexist_in_v2_leaderboard_with_zero_score_complete(
    tmp_path: Path,
) -> None:
    """CLI (Claude/Codex) and API (PGB) share suite_manifest_hash and rank in the same v2 board."""
    assert agent_label_for_llm_type(LLM_TYPE_CLAUDE_CODE) == "Claude"
    assert agent_label_for_llm_type(LLM_TYPE_CODEX) == "Codex"
    assert agent_label_for_llm_type("openai_completion") == "PGB"

    paths = resolve_paths()
    suite = load_suite("official", paths, verify_hash=True)
    core_games = sorted(gid for gid in suite.puzzles_by_game if gid not in OPT_IN_ONLY_GAMES)
    assert len(core_games) == 12

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        api_sink = db.as_v2_sink(
            suite_type="official",
            suite_id=suite.suite_id,
            suite_version=suite.suite_version,
            game_file_hashes=suite.game_file_hashes,
        )

        def _write_episode(
            *,
            batch_id: str,
            run_id: str,
            game_id: str,
            model: str,
            llm_type: str,
            oae_score: float,
            stop_reason: str,
            tool_calls: int | None,
            reflection_calls: int,
            extra_metrics: dict | None = None,
        ) -> None:
            puz = suite.puzzles_by_game[game_id][0]
            ep = EpisodeResult(
                run_id=run_id,
                batch_id=batch_id,
                game_id=game_id,
                seed=0,
                model=model,
                thinking="high",
                llm_type=llm_type,
                rules_version=V2_RULES_VERSION,
                suite_manifest_hash=suite.manifest_hash,
                stop_reason=stop_reason,  # type: ignore[arg-type]
                is_complete=True,
                oae_score=oae_score,
                passed_count=3 if oae_score > 0 else 0,
                total_count=3,
                total_steps=10,
                reflection_calls=reflection_calls,
                duration_ms=1000,
                input_tokens=100,
                output_tokens=50,
            )
            api_sink.on_episode_start(ep)
            att = V2LevelAttemptRecord(
                attempt_id=f"att-{run_id}",
                run_id=run_id,
                game_id=game_id,
                level_id=puz.id,
                level_index=1,
                puzzle_hash=puz.puzzle_hash,
                tier=puz.tier,
                passed=oae_score > 0,
                score_delta=oae_score,
                oae_efficiency=1.0 if oae_score > 0 else 0.0,
                ref_steps=5,
                steps=5,
                reflection_calls=reflection_calls,
                reset_count=0,
                terminal=(
                    TerminalReason.SOLVED
                    if oae_score > 0
                    else TerminalReason.FAILED_FINAL_ATTEMPT
                ),
                tool_calls=tool_calls,
                extra_metrics=dict(extra_metrics or {}),
            )
            api_sink.on_level_attempt_finished(run_id, att)
            api_sink.on_episode_finished(ep)

        for idx, gid in enumerate(core_games):
            _write_episode(
                batch_id="b_pgb",
                run_id=f"r_pgb_{gid}",
                game_id=gid,
                model="shared-model",
                llm_type="openai_completion",
                oae_score=90.0,
                stop_reason="game_won",
                tool_calls=None,
                reflection_calls=4,
            )
            # Claude has one policy_violation (0 score) and one cli_exited_early (0 score)
            c_score = 0.0 if idx in (0, 1) else 80.0
            c_stop = "policy_violation" if idx == 0 else ("cli_exited_early" if idx == 1 else "game_won")
            c_extra = {"policy_violation": True} if idx == 0 else {}
            _write_episode(
                batch_id="b_claude",
                run_id=f"r_cc_{gid}",
                game_id=gid,
                model="shared-model",
                llm_type=LLM_TYPE_CLAUDE_CODE,
                oae_score=c_score,
                stop_reason=c_stop,
                tool_calls=12,
                reflection_calls=0,
                extra_metrics=c_extra,
            )
            _write_episode(
                batch_id="b_codex",
                run_id=f"r_cx_{gid}",
                game_id=gid,
                model="shared-model",
                llm_type=LLM_TYPE_CODEX,
                oae_score=70.0,
                stop_reason="game_won",
                tool_calls=9,
                reflection_calls=0,
            )

        # Cross-harness check rejects API batch for CLI resume and vice-versa
        assert db.check_batch_harness("b_pgb", expected_cli=True) is not None
        assert db.check_batch_harness("b_claude", expected_cli=True) is None
        assert db.check_batch_harness("b_codex", expected_cli=True) is None
        assert db.check_batch_harness("b_claude", expected_cli=False) is not None

        lb = db.query_v2_leaderboard(
            suite_version=suite.suite_version,
            suite_manifest_hash=suite.manifest_hash,
            game_file_hashes=suite.game_file_hashes,
        )
        entries = lb["leaderboard"]
        assert len(entries) == 3
        by_agent = {e["agent"]: e for e in entries}
        assert set(by_agent.keys()) == {"PGB", "Claude", "Codex"}
        assert by_agent["PGB"]["oae_score"] == 90.0
        assert by_agent["Codex"]["oae_score"] == 70.0
        # Claude average includes the two complete 0-score episodes: (10 * 80 + 2 * 0) / 12
        assert round(by_agent["Claude"]["oae_score"], 2) == round((10 * 80.0) / 12, 2)

        # Verify distinct tool_calls vs reflection_calls columns persisted
        pgb_att = db.query_attempts(run_id=f"r_pgb_{core_games[0]}")[0]
        assert pgb_att["tool_calls"] == 4
        assert pgb_att["reflection_calls"] == 4

        cc_viol_att = db.query_attempts(run_id=f"r_cc_{core_games[0]}")[0]
        assert cc_viol_att["tool_calls"] == 12
        assert cc_viol_att["reflection_calls"] == 0
        assert json.loads(cc_viol_att["extra_metrics_json"])["policy_violation"] is True

        cc_early_att = db.query_attempts(run_id=f"r_cc_{core_games[1]}")[0]
        assert "policy_violation" not in json.loads(cc_early_att["extra_metrics_json"])

        # Export static site using a minimal web/dist directory
        web_dist = tmp_path / "web_dist"
        web_dist.mkdir()
        (web_dist / "index.html").write_text("<html></html>", encoding="utf-8")
        out_site = tmp_path / "site"
        export_static_site(
            db,
            replays_dir=data_dir / "replays",
            web_dist_dir=web_dist,
            out_dir=out_site,
        )
        index_data = json.loads((out_site / "data" / "index.json").read_text(encoding="utf-8"))
        assert len(index_data["official"]["leaderboard"]) == 3
        assert {e["agent"] for e in index_data["official"]["leaderboard"]} == {"PGB", "Claude", "Codex"}

    rendered = render_podium_ascii(
        [
            CliRankedModel(
                rank=1,
                model="shared-model",
                thinking="high",
                llm_type=LLM_TYPE_CLAUDE_CODE,
                agent="Claude",
                weighted_score=66.67,
                max_weighted_score=100.0,
                passed_count=30,
                completed_count=36,
                total_count=36,
                total_input_tokens=1200,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                total_output_tokens=600,
                total_tokens=1800,
                total_duration_ms=12000,
                total_steps=120,
            )
        ]
    )
    assert "Claude" in rendered
