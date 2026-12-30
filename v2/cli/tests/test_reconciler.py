"""Offline unit tests for v2 WitnessBench puregamebench_cli.reconciler."""
from __future__ import annotations

import copy
from typing import Any

from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import PuzzleSpec, TerminalReason
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite
from puregamebench.v2.adapters import V2GameAdapter
from puregamebench.v2.protocol import (
    PlanAction,
    V2LevelAttemptRecord,
    compute_oae_game_score,
    compute_oae_level_score,
)

from puregamebench_cli.backends.base import (
    ParsedCliSession,
    ParsedCliTurn,
    ParsedToolCall,
)
from puregamebench_cli.models import parse_target_spec
from puregamebench_cli.reconciler import ReconciledAttempt, reconcile_attempt
from puregamebench_cli.sidecar import SidecarState


def _load_official_puzzle(game_id: str, index: int = 0) -> tuple[Any, PuzzleSpec]:
    reg = GameRegistry().discover_builtins()
    suite = load_suite("official", resolve_paths(), games=[game_id], verify_hash=True)
    plugin = reg.get(game_id)
    puzzle = suite.puzzles_by_game[game_id][index]
    return plugin, puzzle


def _make_guess_solved_sidecar(
    plugin: Any,
    puzzle: PuzzleSpec,
    *,
    init_mono: float = 102.0,
    init_epoch_ms: int = 1_700_000_102_000,
    solve_mono: float = 110.0,
    solve_epoch_ms: int = 1_700_000_110_000,
) -> SidecarState:
    adapter = V2GameAdapter(plugin, puzzle)
    init_snap = copy.deepcopy(adapter.snapshot(reveal_secret=False))
    tools = copy.deepcopy(adapter.action_schemas())
    secret_code = list(puzzle.witness["secret_code"])
    res = adapter.execute_plan(
        [PlanAction("propose", {"code": secret_code})],
        remaining_level_steps=300,
        plan_cap=None,
    )
    assert res.solved is True
    step = res.steps[0]
    post_snap = copy.deepcopy(adapter.snapshot(reveal_secret=False))
    final_snap = copy.deepcopy(adapter.snapshot(reveal_secret=True))
    secret_truth = copy.deepcopy(adapter.public_secret_truth())
    t_mono_ms = int(round((solve_mono - init_mono) * 1000))
    return SidecarState(
        init_record={
            "type": "init",
            "attempt_id": "att-1",
            "run_id": "run-1",
            "game_id": puzzle.game_id,
            "level_id": puzzle.id,
            "tier": puzzle.tier,
            "puzzle_hash": puzzle.puzzle_hash,
            "max_steps": 300,
            "initial_snapshot": init_snap,
            "tools": tools,
            "t_mono_sec": init_mono,
            "t_epoch_ms": init_epoch_ms,
        },
        tool_calls=[
            {
                "type": "tool_call",
                "call_seq": 1,
                "t_mono_sec": solve_mono,
                "t_mono_ms": t_mono_ms,
                "t_epoch_ms": solve_epoch_ms,
                "tool_name": "propose",
                "input": {"code": secret_code},
                "valid": step.valid,
                "steps_delta": res.steps_consumed,
                "steps_in_chance": res.steps_consumed,
                "total_steps": res.steps_consumed,
                "tool_calls_used": 1,
                "reset_count": 0,
                "chances_used": 1,
                "chance_reset": False,
                "outcome_terminal": TerminalReason.SOLVED.value,
                "terminal": TerminalReason.SOLVED.value,
                "action_label": step.action_label or f"propose(code={secret_code!r})",
                "feedback": step.feedback,
                "feedback_summary": step.feedback.splitlines()[0],
                "frames": [copy.deepcopy(f) for f in step.frames],
                "snapshot": post_snap,
                "extra_metrics": dict(step.extra_metrics or {}),
            }
        ],
        final_record={
            "type": "final",
            "t_mono_sec": solve_mono,
            "t_mono_ms": t_mono_ms,
            "t_epoch_ms": solve_epoch_ms,
            "terminal": TerminalReason.SOLVED.value,
            "passed": True,
            "steps": res.steps_consumed,
            "steps_in_chance": res.steps_consumed,
            "tool_calls": 1,
            "reset_count": 0,
            "chances_used": 1,
            "final_snapshot": final_snap,
            "secret_truth": secret_truth,
            "extra_metrics": dict(step.extra_metrics or {}),
        },
        init_mono_sec=init_mono,
        init_epoch_ms=init_epoch_ms,
        terminal_mono_sec=solve_mono,
        terminal_epoch_ms=solve_epoch_ms,
    )


def test_reconciler_oae_compact_replay_and_post_terminal_strip() -> None:
    plugin, puzzle = _load_official_puzzle("guess", 0)
    target = parse_target_spec("claude:claude-opus-4-6@max")
    secret_code = list(puzzle.witness["secret_code"])
    sidecar_state = _make_guess_solved_sidecar(plugin, puzzle)

    parsed_session = ParsedCliSession(
        backend="claude",
        session_id="sess-123",
        log_path="/tmp/fake/sess-123.jsonl",
        reported_model="claude-opus-4-6-20260101",
        cli_version="2.1.348",
        turns=[
            ParsedCliTurn(
                turn_index=1,
                t_start_epoch_ms=1_700_000_103_000,
                t_end_epoch_ms=1_700_000_109_500,
                assistant_text="Submitting.",
                tool_calls=[
                    ParsedToolCall(
                        call_id="tu_1",
                        raw_name="mcp__game__propose",
                        tool_name="propose",
                        is_game_tool=True,
                        input={"code": secret_code},
                        result="SOLVED",
                    )
                ],
                input_tokens=1000,
                cache_read_tokens=400,
                cache_creation_tokens=100,
                output_tokens=200,
                stop_reason="tool_use",
            ),
            ParsedCliTurn(
                turn_index=2,
                t_start_epoch_ms=1_700_000_111_000,
                t_end_epoch_ms=1_700_000_121_500,
                assistant_text="All done!",
                tool_calls=[],
                input_tokens=500,
                cache_read_tokens=200,
                cache_creation_tokens=0,
                output_tokens=80,
                stop_reason="end_turn",
            ),
        ],
    )

    rec = reconcile_attempt(
        attempt_id="att-trunc",
        run_id="run-trunc",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=sidecar_state,
        parsed_session=parsed_session,
        proc_start_mono=100.0,
        proc_end_mono=122.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:22Z",
        exit_code=0,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p"],
        replay_relpath="replays/att-trunc.json",
        raw_log_relpath="logs/att-trunc.jsonl",
    )

    assert isinstance(rec, ReconciledAttempt)
    assert rec.passed is True
    assert rec.terminal == TerminalReason.SOLVED
    assert rec.stop_reason is None
    assert rec.duration_ms == 8000
    expected_eff = compute_oae_level_score(5, 1, True)
    expected_delta = compute_oae_game_score([(1, expected_eff, True)], weight_sum=6)
    assert rec.oae_efficiency == expected_eff
    assert rec.score_delta == expected_delta
    assert "speed_bonus" not in rec.extra_metrics
    assert "base_score" not in rec.extra_metrics
    assert rec.extra_metrics["reflection_calls"] == 0
    assert rec.input_tokens == 1500
    assert rec.output_tokens == 280
    assert len(rec.replay_data["turns"]) == 1
    assert "reflections" not in rec.replay_data
    assert rec.replay_data["benchmark_version"] == 2
    assert rec.replay_data["level_index"] == 1
    assert rec.replay_data["ref_steps"] == 5
    assert rec.replay_data["oae_efficiency"] == expected_eff
    assert rec.replay_data["reflection_calls"] == 0
    assert rec.replay_data["tool_calls"] == 1
    assert rec.replay_data["chances_used"] == 1

    attempt = rec.to_v2_level_attempt_record()
    assert isinstance(attempt, V2LevelAttemptRecord)
    assert attempt.tool_calls == 1
    assert attempt.reflection_calls == 0
    assert attempt.score_delta == expected_delta
    assert attempt.oae_efficiency == expected_eff


def test_reconciler_multi_tool_boundary_and_sigkill_replay_fallback() -> None:
    plugin, puzzle = _load_official_puzzle("guess", 0)
    target = parse_target_spec("codex:gpt-5.4@high")
    secret_code = list(puzzle.witness["secret_code"])
    alt = [c for c in puzzle.payload["colors"] if c != secret_code[0]][0]
    wrong_code = [alt] * len(secret_code)

    sidecar_state = _make_guess_solved_sidecar(plugin, puzzle)
    parsed = ParsedCliSession(
        backend="codex",
        session_id="thr-1",
        turns=[
            ParsedCliTurn(
                turn_index=1,
                tool_calls=[
                    ParsedToolCall("c1", "mcp__game__propose", "propose", True, {"code": secret_code}),
                    ParsedToolCall("c2", "mcp__game__propose", "propose", True, {"code": wrong_code}),
                ],
                input_tokens=100,
                output_tokens=20,
            ),
            ParsedCliTurn(turn_index=2, assistant_text="done", input_tokens=50, output_tokens=10),
        ],
    )
    rec = reconcile_attempt(
        attempt_id="att-mt",
        run_id="run-mt",
        plugin=plugin,
        puzzle=puzzle,
        level_index=2,
        ref_steps=4,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=sidecar_state,
        parsed_session=parsed,
        proc_start_mono=100.0,
        proc_end_mono=112.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:12Z",
        exit_code=0,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-mt.json",
        raw_log_relpath="logs/att-mt.jsonl",
    )
    tc_recs = rec.replay_data["turns"][0]["tool_calls"]
    assert tc_recs[0]["executed"] is True
    assert tc_recs[1]["executed"] is False
    assert tc_recs[1]["result"] == "Attempt has ended."

    # SIGKILL fallback: missing both final_record and cleanup_record replays via V2GameAdapter
    kill_state = SidecarState(
        tool_calls=[
            {"type": "tool_call", "call_seq": 1, "tool_name": "propose", "input": {"code": wrong_code}}
        ]
    )
    rec_kill = reconcile_attempt(
        attempt_id="att-kill",
        run_id="run-kill",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=4,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=kill_state,
        parsed_session=ParsedCliSession(backend="codex"),
        proc_start_mono=10.0,
        proc_end_mono=12.0,
        proc_start_epoch_ms=1_700_000_010_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:02Z",
        exit_code=-9,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-kill.json",
        raw_log_relpath="logs/att-kill.jsonl",
    )
    assert rec_kill.steps == 1
    assert rec_kill.tool_calls == 1
    assert rec_kill.secret_truth is not None
    assert rec_kill.secret_truth.get("secret_code") == secret_code


def test_reconciler_policy_violation_and_cli_exited_early_and_api_error() -> None:
    plugin, puzzle = _load_official_puzzle("guess", 0)
    target = parse_target_spec("codex:gpt-5.4@high")
    solved_state = _make_guess_solved_sidecar(plugin, puzzle)

    # 1. Streamed policy violation overrides solved and records policy_violation=True
    rec_viol = reconcile_attempt(
        attempt_id="att-viol",
        run_id="run-viol",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=solved_state,
        parsed_session=ParsedCliSession(backend="codex"),
        stream_disallowed_tools=["Bash"],
        proc_start_mono=100.0,
        proc_end_mono=111.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:11Z",
        exit_code=-15,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-viol.json",
        raw_log_relpath="logs/att-viol.jsonl",
    )
    assert rec_viol.passed is False
    assert rec_viol.score_delta == 0.0
    assert rec_viol.oae_efficiency == 0.0
    assert rec_viol.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert rec_viol.stop_reason == "policy_violation"
    assert rec_viol.policy_violation is True
    assert rec_viol.extra_metrics["policy_violation"] is True
    assert rec_viol.extra_metrics["disallowed_tools"] == ["Bash"]

    # 2. Clean exit 0 without reaching terminal -> cli_exited_early (no policy_violation flag)
    rec_early = reconcile_attempt(
        attempt_id="att-early",
        run_id="run-early",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=SidecarState(),
        parsed_session=ParsedCliSession(backend="codex", error_kind="none"),
        proc_start_mono=10.0,
        proc_end_mono=11.0,
        proc_start_epoch_ms=1_700_000_010_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:01Z",
        exit_code=0,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-early.json",
        raw_log_relpath="logs/att-early.jsonl",
    )
    assert rec_early.passed is False
    assert rec_early.score_delta == 0.0
    assert rec_early.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert rec_early.stop_reason == "cli_exited_early"
    assert "policy_violation" not in rec_early.extra_metrics
    assert rec_early.extra_metrics["cli_premature_exit"] is True

    # 3. Exit 0 with structured quota_exhausted -> api_error
    rec_quota = reconcile_attempt(
        attempt_id="att-quota",
        run_id="run-quota",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=SidecarState(),
        parsed_session=ParsedCliSession(
            backend="codex",
            error_kind="quota_exhausted",
            error_message="usage limit reached",
        ),
        proc_start_mono=10.0,
        proc_end_mono=12.0,
        proc_start_epoch_ms=1_700_000_010_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:02Z",
        exit_code=0,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-quota.json",
        raw_log_relpath="logs/att-quota.jsonl",
    )
    assert rec_quota.terminal == TerminalReason.API_ERROR
    assert rec_quota.stop_reason == "api_error"
    assert rec_quota.error_kind == "quota_exhausted"


def test_reconciler_missing_cli_log_and_malformed_arg_alignment() -> None:
    plugin, puzzle = _load_official_puzzle("guess", 0)
    target = parse_target_spec("claude:claude-opus-4-6@high")
    secret_code = list(puzzle.witness["secret_code"])
    solved = _make_guess_solved_sidecar(plugin, puzzle)
    malformed_sc = {
        "type": "tool_call",
        "call_seq": 1,
        "t_mono_sec": 104.0,
        "t_epoch_ms": 1_700_000_104_000,
        "tool_name": "propose",
        "input": {},
        "valid": False,
        "is_arg_error": True,
        "steps_delta": 0,
        "action_label": "propose(invalid_args)",
        "feedback": "Invalid JSON string",
        "feedback_summary": "Invalid JSON string",
        "frames": [copy.deepcopy(solved.init_record["initial_snapshot"])],  # type: ignore[index]
    }
    solved.tool_calls[0]["call_seq"] = 2
    solved.tool_calls[0]["tool_calls_used"] = 2
    solved.final_record["tool_calls"] = 2  # type: ignore[index]
    solved.tool_calls.insert(0, malformed_sc)

    # Missing CLI log synthesizes both calls cleanly
    rec_syn = reconcile_attempt(
        attempt_id="att-syn",
        run_id="run-syn",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=solved,
        parsed_session=ParsedCliSession(backend="claude"),
        proc_start_mono=100.0,
        proc_end_mono=111.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:11Z",
        exit_code=0,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p"],
        replay_relpath="replays/att-syn.json",
        raw_log_relpath="logs/att-syn.jsonl",
    )
    assert rec_syn.passed is True
    assert rec_syn.tool_calls == 2
    assert len(rec_syn.replay_data["turns"]) == 2
    assert rec_syn.replay_data["turns"][1]["tool_calls"][0]["input"] == {"code": secret_code}


def test_reconciler_level_timeout_and_precedence() -> None:
    plugin, puzzle = _load_official_puzzle("guess", 0)
    target = parse_target_spec("codex:gpt-6.1-terra@max")
    solved_state = _make_guess_solved_sidecar(plugin, puzzle)
    unfinished_call = copy.deepcopy(solved_state.tool_calls[0])
    unfinished_call["tool_name"] = "reset"
    unfinished_call["input"] = {}
    unfinished_call["terminal"] = None
    unfinished_call["outcome_terminal"] = None
    unfinished_state = SidecarState(
        init_record=copy.deepcopy(solved_state.init_record),
        tool_calls=[unfinished_call],
        init_mono_sec=solved_state.init_mono_sec,
        init_epoch_ms=solved_state.init_epoch_ms,
    )

    # 1. Unfinished level hit per-level wall-clock cap -> out_of_time / level_timeout
    rec_to = reconcile_attempt(
        attempt_id="att-to",
        run_id="run-to",
        plugin=plugin,
        puzzle=puzzle,
        level_index=2,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=[(1, 1.0, True)],
        target=target,
        task_prompt="Task",
        sidecar_state=unfinished_state,
        parsed_session=ParsedCliSession(backend="codex", error_kind="none"),
        proc_start_mono=100.0,
        proc_end_mono=1900.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-30T00:00:00Z",
        finished_at="2026-12-30T00:30:00Z",
        exit_code=-15,
        cold_start_timed_out=False,
        level_timed_out=True,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-to.json",
        raw_log_relpath="logs/att-to.jsonl",
    )
    assert rec_to.passed is False
    assert rec_to.score_delta == 0.0
    assert rec_to.oae_efficiency == 0.0
    assert rec_to.terminal == TerminalReason.OUT_OF_TIME
    assert rec_to.stop_reason == "level_timeout"
    assert rec_to.extra_metrics["cli_level_timeout"] is True
    assert "cli_error_kind" not in rec_to.extra_metrics
    assert rec_to.log_records[0]["level_timed_out"] is True

    # 2. Already-solved sidecar takes precedence over level_timed_out
    rec_solved = reconcile_attempt(
        attempt_id="att-to-solved",
        run_id="run-to",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=solved_state,
        parsed_session=ParsedCliSession(backend="codex", error_kind="none"),
        proc_start_mono=100.0,
        proc_end_mono=1900.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-30T00:00:00Z",
        finished_at="2026-12-30T00:30:00Z",
        exit_code=-15,
        cold_start_timed_out=False,
        level_timed_out=True,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-to-solved.json",
        raw_log_relpath="logs/att-to-solved.jsonl",
    )
    assert rec_solved.passed is True
    assert rec_solved.terminal == TerminalReason.SOLVED
    assert rec_solved.stop_reason is None

    # 3. Policy violation still takes precedence over level_timed_out
    rec_viol = reconcile_attempt(
        attempt_id="att-to-viol",
        run_id="run-to",
        plugin=plugin,
        puzzle=puzzle,
        level_index=1,
        ref_steps=5,
        weight_sum=6,
        prior_outcomes=(),
        target=target,
        task_prompt="Task",
        sidecar_state=unfinished_state,
        parsed_session=ParsedCliSession(backend="codex", error_kind="none"),
        stream_disallowed_tools=["Bash"],
        proc_start_mono=100.0,
        proc_end_mono=1900.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-30T00:00:00Z",
        finished_at="2026-12-30T00:30:00Z",
        exit_code=-15,
        cold_start_timed_out=False,
        level_timed_out=True,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-to-viol.json",
        raw_log_relpath="logs/att-to-viol.jsonl",
    )
    assert rec_viol.passed is False
    assert rec_viol.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert rec_viol.stop_reason == "policy_violation"
