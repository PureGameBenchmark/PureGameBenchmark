"""Offline unit tests for puregamebench_cli.reconciler."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    compute_level_score,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite

from puregamebench_cli.backends.base import (
    ParsedCliSession,
    ParsedCliTurn,
    ParsedToolCall,
)
from puregamebench_cli.models import parse_target_spec
from puregamebench_cli.reconciler import ReconciledAttempt, reconcile_attempt
from puregamebench_cli.sidecar import SidecarState


def _load_official_puzzle(game_id: str, index: int = 0) -> tuple[Any, PuzzleSpec, LevelLimits]:
    reg = GameRegistry().discover_builtins()
    suite = load_suite("official", resolve_paths(), games=[game_id], verify_hash=True)
    plugin = reg.get(game_id)
    puzzle = suite.puzzles_by_game[game_id][index]
    limits = plugin.meta.default_limits[puzzle.tier]
    return plugin, puzzle, limits


def _make_guess_solved_sidecar(
    plugin: Any,
    puzzle: PuzzleSpec,
    limits: LevelLimits,
    *,
    init_mono: float = 102.0,
    init_epoch_ms: int = 1_700_000_102_000,
    solve_mono: float = 110.0,
    solve_epoch_ms: int = 1_700_000_110_000,
) -> SidecarState:
    inst = plugin.create_instance(puzzle)
    init_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    tools = copy.deepcopy(list(inst.tools()))
    secret_code = list(puzzle.witness["secret_code"])
    outcome = inst.apply_tool_call(
        "guess",
        {"code": secret_code},
        StepBudget(
            remaining_steps=limits.max_steps,
            remaining_calls=limits.max_tool_calls - 1,
            max_batch_size=limits.max_batch_size,
        ),
    )
    assert outcome.terminal == TerminalReason.SOLVED
    post_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    final_snap = copy.deepcopy(inst.snapshot(reveal_secret=True))
    secret_truth = copy.deepcopy(inst.public_secret_truth())
    frames = [copy.deepcopy(f) for f in outcome.frames] if outcome.frames else [post_snap]

    t_mono_ms = int(round((solve_mono - init_mono) * 1000))
    init_rec = {
        "type": "init",
        "attempt_id": "att-1",
        "run_id": "run-1",
        "game_id": puzzle.game_id,
        "level_id": puzzle.id,
        "tier": puzzle.tier,
        "puzzle_hash": puzzle.puzzle_hash,
        "initial_snapshot": init_snap,
        "tools": tools,
        "t_mono_sec": init_mono,
        "t_epoch_ms": init_epoch_ms,
    }
    tc_rec = {
        "type": "tool_call",
        "call_seq": 1,
        "t_mono_sec": solve_mono,
        "t_mono_ms": t_mono_ms,
        "t_epoch_ms": solve_epoch_ms,
        "tool_name": "guess",
        "input": {"code": secret_code},
        "valid": outcome.valid,
        "steps_delta": outcome.steps_delta,
        "steps_in_chance": outcome.steps_delta,
        "total_steps": outcome.steps_delta,
        "tool_calls_used": 1,
        "chances_used": 1,
        "chance_reset": outcome.chance_reset,
        "outcome_terminal": TerminalReason.SOLVED.value,
        "terminal": TerminalReason.SOLVED.value,
        "action_label": outcome.action_label or f"guess(code={secret_code!r})",
        "feedback": outcome.feedback,
        "feedback_summary": outcome.feedback.splitlines()[0],
        "frames": frames,
        "snapshot": post_snap,
        "extra_metrics": dict(outcome.extra_metrics or {}),
    }
    final_rec = {
        "type": "final",
        "t_mono_sec": solve_mono,
        "t_mono_ms": t_mono_ms,
        "t_epoch_ms": solve_epoch_ms,
        "terminal": TerminalReason.SOLVED.value,
        "passed": True,
        "steps": outcome.steps_delta,
        "steps_in_chance": outcome.steps_delta,
        "tool_calls": 1,
        "chances_used": 1,
        "final_snapshot": final_snap,
        "secret_truth": secret_truth,
        "extra_metrics": dict(outcome.extra_metrics or {}),
    }
    return SidecarState(
        init_record=init_rec,
        tool_calls=[tc_rec],
        final_record=final_rec,
        cleanup_record=None,
        init_mono_sec=init_mono,
        init_epoch_ms=init_epoch_ms,
        terminal_mono_sec=solve_mono,
        terminal_epoch_ms=solve_epoch_ms,
    )


def test_reconciler_truncates_duration_and_strips_post_terminal_turn() -> None:
    plugin, puzzle, limits = _load_official_puzzle("guess", 0)
    target = parse_target_spec("claude:claude-opus-4-6@max")
    secret_code = list(puzzle.witness["secret_code"])
    sidecar_state = _make_guess_solved_sidecar(
        plugin,
        puzzle,
        limits,
        init_mono=102.0,
        init_epoch_ms=1_700_000_102_000,
        solve_mono=110.0,
        solve_epoch_ms=1_700_000_110_000,
    )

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
                reasoning_excerpt="Deduce code.",
                assistant_text="Submitting guess.",
                tool_calls=[
                    ParsedToolCall(
                        call_id="tu_1",
                        raw_name="mcp__game__guess",
                        tool_name="guess",
                        is_game_tool=True,
                        input={"code": secret_code},
                        result="Solved!",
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
                reasoning_excerpt="Puzzle solved, wrapping up.",
                assistant_text="All done! I solved the puzzle.",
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
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=sidecar_state,
        parsed_session=parsed_session,
        proc_start_mono=100.0,
        proc_end_mono=122.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:22Z",
        exit_code=0,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p", "--model", "claude-opus-4-6"],
        replay_relpath="replays/att-trunc.json",
        raw_log_relpath="logs/att-trunc.jsonl",
    )

    assert isinstance(rec, ReconciledAttempt)
    assert rec.passed is True
    assert rec.terminal == TerminalReason.SOLVED
    expected_score, expected_base, expected_bonus, expected_factor = compute_level_score(
        puzzle.tier, True, 8000, max_duration_sec=limits.max_duration_sec
    )
    assert rec.score == expected_score
    assert rec.duration_ms == 8000
    assert rec.extra_metrics["effective_duration_ms"] == 8000
    assert rec.extra_metrics["cli_wall_duration_ms"] == 22000
    assert rec.extra_metrics["base_score"] == expected_base
    assert rec.extra_metrics["speed_bonus"] == expected_bonus
    assert rec.extra_metrics["speed_factor"] == expected_factor
    assert rec.extra_metrics["cli_backend"] == "claude"
    assert rec.extra_metrics["cli_applied_effort"] == "max"
    assert rec.extra_metrics["cli_session_id"] == "sess-123"
    assert rec.extra_metrics["cli_reported_model"] == "claude-opus-4-6-20260101"

    # Replay truncated to terminal and wrap-up turn stripped
    assert rec.replay_data["schema_version"] == 1
    assert rec.replay_data["duration_ms"] == 8000
    assert len(rec.replay_data["turns"]) == 1
    assert max(t["t_end_ms"] for t in rec.replay_data["turns"]) <= 8000
    assert rec.replay_data["turns"][0]["t_start_ms"] == 1000
    assert rec.replay_data["turns"][0]["t_llm_end_ms"] == 7500
    assert rec.replay_data["turns"][0]["t_end_ms"] == 8000

    # Wrap-up tokens STILL included in totals and log_records
    assert rec.input_tokens == 1500
    assert rec.cache_read_tokens == 600
    assert rec.cache_creation_tokens == 100
    assert rec.output_tokens == 280
    assert rec.replay_data["input_tokens"] == 1500
    assert rec.replay_data["output_tokens"] == 280
    assert rec.extra_metrics["cache_hit_rate"] == round(600 / 1500, 6)

    assert rec.log_records[0]["record_type"] == "cli_session"
    turn_logs = [r for r in rec.log_records if r["record_type"] == "turn"]
    assert len(turn_logs) == 2
    assert turn_logs[1]["response"]["input_tokens"] == 500
    assert turn_logs[1]["response"]["output_tokens"] == 80


def test_reconciler_multi_tool_terminal_boundary_and_replay_fallback() -> None:
    plugin, puzzle, limits = _load_official_puzzle("guess", 0)
    target = parse_target_spec("codex:gpt-5.4@max")
    secret_code = list(puzzle.witness["secret_code"])
    wrong_code = list(reversed(secret_code))
    if wrong_code == secret_code:
        wrong_code = [secret_code[1], secret_code[0], secret_code[2], secret_code[3]]

    # Part A: Same turn emits 2 tool calls; call #1 solves, call #2 is blocked by MCP terminal lock.
    sidecar_state = _make_guess_solved_sidecar(
        plugin,
        puzzle,
        limits,
        init_mono=50.0,
        init_epoch_ms=1_700_000_050_000,
        solve_mono=55.0,
        solve_epoch_ms=1_700_000_055_000,
    )
    parsed_multi = ParsedCliSession(
        backend="codex",
        session_id="thread-multi",
        turns=[
            ParsedCliTurn(
                turn_index=1,
                t_start_epoch_ms=1_700_000_051_000,
                t_end_epoch_ms=1_700_000_055_500,
                assistant_text="Trying two calls.",
                tool_calls=[
                    ParsedToolCall(
                        call_id="c1",
                        raw_name="mcp__game__guess",
                        tool_name="guess",
                        is_game_tool=True,
                        input={"code": secret_code},
                    ),
                    ParsedToolCall(
                        call_id="c2",
                        raw_name="mcp__game__guess",
                        tool_name="guess",
                        is_game_tool=True,
                        input={"code": wrong_code},
                        result="Attempt has already ended (solved).",
                    ),
                ],
                input_tokens=400,
                output_tokens=60,
            ),
            ParsedCliTurn(
                turn_index=2,
                t_start_epoch_ms=1_700_000_056_000,
                t_end_epoch_ms=1_700_000_060_000,
                assistant_text="Wrap-up after terminal.",
                tool_calls=[],
                input_tokens=150,
                output_tokens=20,
            ),
        ],
    )

    rec = reconcile_attempt(
        attempt_id="att-multi",
        run_id="run-multi",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=sidecar_state,
        parsed_session=parsed_multi,
        proc_start_mono=49.0,
        proc_end_mono=61.0,
        proc_start_epoch_ms=1_700_000_049_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:12Z",
        exit_code=0,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec", "-m", "gpt-5.4"],
        replay_relpath="replays/att-multi.json",
        raw_log_relpath="logs/att-multi.jsonl",
    )

    assert rec.passed is True
    assert rec.terminal == TerminalReason.SOLVED
    assert len(rec.replay_data["turns"]) == 1
    tc_records = rec.replay_data["turns"][0]["tool_calls"]
    assert len(tc_records) == 2
    assert tc_records[0]["executed"] is True
    assert tc_records[1]["executed"] is False
    assert tc_records[1]["result"] == "Attempt has ended."
    assert rec.input_tokens == 550
    assert rec.output_tokens == 80
    assert len([r for r in rec.log_records if r["record_type"] == "turn"]) == 2

    # Part B: SIGKILL fallback where BOTH final_record and cleanup_record are None
    # on a hidden-state game (guess). Reconciler must replay sidecar tool_calls via plugin.
    inst = plugin.create_instance(puzzle)
    wrong_outcome = inst.apply_tool_call(
        "guess",
        {"code": wrong_code},
        StepBudget(
            remaining_steps=limits.max_steps,
            remaining_calls=limits.max_tool_calls - 1,
            max_batch_size=limits.max_batch_size,
        ),
    )
    assert wrong_outcome.terminal is None
    sigkill_sidecar = SidecarState(
        init_record=None,
        tool_calls=[
            {
                "type": "tool_call",
                "call_seq": 1,
                "t_mono_sec": 205.0,
                "t_mono_ms": 5000,
                "t_epoch_ms": 1_700_000_205_000,
                "tool_name": "guess",
                "input": {"code": wrong_code},
                "valid": wrong_outcome.valid,
                "steps_delta": wrong_outcome.steps_delta,
                "steps_in_chance": wrong_outcome.steps_delta,
                "total_steps": wrong_outcome.steps_delta,
                "tool_calls_used": 1,
                "chances_used": 1,
                "chance_reset": False,
                "outcome_terminal": None,
                "terminal": None,
                "action_label": f"guess(code={wrong_code!r})",
                "feedback": wrong_outcome.feedback,
                "frames": [copy.deepcopy(inst.snapshot(reveal_secret=False))],
                "snapshot": copy.deepcopy(inst.snapshot(reveal_secret=False)),
            }
        ],
        final_record=None,
        cleanup_record=None,
        init_mono_sec=200.0,
        init_epoch_ms=1_700_000_200_000,
        terminal_mono_sec=None,
        terminal_epoch_ms=None,
    )

    rec_kill = reconcile_attempt(
        attempt_id="att-kill",
        run_id="run-kill",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=sigkill_sidecar,
        parsed_session=ParsedCliSession(backend="codex"),
        proc_start_mono=199.0,
        proc_end_mono=260.0,
        proc_start_epoch_ms=1_700_000_199_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:01:01Z",
        exit_code=-9,
        timed_out=True,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-kill.json",
        raw_log_relpath="logs/att-kill.jsonl",
    )

    assert rec_kill.terminal == TerminalReason.OUT_OF_TIME
    assert rec_kill.passed is False
    assert rec_kill.score == 0.0
    assert isinstance(rec_kill.replay_data["initial_snapshot"], dict)
    assert isinstance(rec_kill.replay_data["final_snapshot"], dict)
    assert rec_kill.secret_truth is not None
    assert rec_kill.replay_data["secret_truth"] == rec_kill.secret_truth
    assert rec_kill.secret_truth.get("secret_code") == secret_code
    assert rec_kill.steps == wrong_outcome.steps_delta
    assert rec_kill.tool_calls == 1


def test_reconciler_policy_violation_overrides_solved() -> None:
    plugin, puzzle, limits = _load_official_puzzle("guess", 0)
    target = parse_target_spec("codex:gpt-5.4@high")
    secret_code = list(puzzle.witness["secret_code"])
    sidecar_state = _make_guess_solved_sidecar(plugin, puzzle, limits)

    parsed_session = ParsedCliSession(
        backend="codex",
        session_id="thread-cheat",
        disallowed_tools=["web_search_call"],
        turns=[
            ParsedCliTurn(
                turn_index=1,
                t_start_epoch_ms=1_700_000_103_000,
                t_end_epoch_ms=1_700_000_109_000,
                tool_calls=[
                    ParsedToolCall(
                        call_id="ws1",
                        raw_name="web_search_call",
                        tool_name="web_search_call",
                        is_game_tool=False,
                        input={"query": "mastermind"},
                    ),
                    ParsedToolCall(
                        call_id="g1",
                        raw_name="mcp__game__guess",
                        tool_name="guess",
                        is_game_tool=True,
                        input={"code": secret_code},
                    ),
                ],
                input_tokens=300,
                output_tokens=50,
            )
        ],
    )

    rec = reconcile_attempt(
        attempt_id="att-cheat",
        run_id="run-cheat",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=sidecar_state,
        parsed_session=parsed_session,
        proc_start_mono=100.0,
        proc_end_mono=111.0,
        proc_start_epoch_ms=1_700_000_100_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:11Z",
        exit_code=0,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["codex", "exec"],
        replay_relpath="replays/att-cheat.json",
        raw_log_relpath="logs/att-cheat.jsonl",
    )

    assert rec.passed is False
    assert rec.score == 0.0
    assert rec.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert rec.policy_violation is True
    assert rec.disallowed_tools == ["web_search_call"]
    assert rec.extra_metrics["policy_violation"] is True
    assert rec.extra_metrics["disallowed_tools"] == ["web_search_call"]
    assert rec.replay_data["passed"] is False
    assert rec.replay_data["score"] == 0.0
    assert rec.replay_data["terminal"] == TerminalReason.FAILED_FINAL_ATTEMPT.value


def test_reconciler_exit_zero_structured_error_maps_to_api_error() -> None:
    plugin, puzzle, limits = _load_official_puzzle("guess", 0)
    target = parse_target_spec("claude:claude-opus-4-6@max")
    empty_sidecar = SidecarState()

    parsed_quota = ParsedCliSession(
        backend="claude",
        session_id="sess-quota",
        error_kind="quota_exhausted",
        error_message="5-hour usage limit reached",
        turns=[],
    )

    rec = reconcile_attempt(
        attempt_id="att-quota",
        run_id="run-quota",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=empty_sidecar,
        parsed_session=parsed_quota,
        proc_start_mono=10.0,
        proc_end_mono=12.0,
        proc_start_epoch_ms=1_700_000_010_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:02Z",
        exit_code=0,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p"],
        replay_relpath="replays/att-quota.json",
        raw_log_relpath="logs/att-quota.jsonl",
    )

    assert rec.terminal == TerminalReason.API_ERROR
    assert rec.passed is False
    assert rec.score == 0.0
    assert rec.error_kind == "quota_exhausted"
    assert rec.extra_metrics["cli_error_kind"] == "quota_exhausted"

    # Contrast: clean exit 0 with error_kind="none" and no sidecar terminal -> EMPTY_RESPONSE_LIMIT
    rec_premature = reconcile_attempt(
        attempt_id="att-premature",
        run_id="run-premature",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=empty_sidecar,
        parsed_session=ParsedCliSession(backend="claude", error_kind="none"),
        proc_start_mono=10.0,
        proc_end_mono=11.0,
        proc_start_epoch_ms=1_700_000_010_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:01Z",
        exit_code=0,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p"],
        replay_relpath="replays/att-premature.json",
        raw_log_relpath="logs/att-premature.jsonl",
    )
    assert rec_premature.terminal == TerminalReason.EMPTY_RESPONSE_LIMIT
    assert rec_premature.extra_metrics["cli_premature_exit"] is True


def test_reconciler_missing_cli_log_falls_back_to_sidecar() -> None:
    plugin, puzzle, limits = _load_official_puzzle("sokoban", 0)
    target = parse_target_spec("claude:claude-opus-4-6@high")
    inst = plugin.create_instance(puzzle)
    init_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    tools = copy.deepcopy(list(inst.tools()))

    calls = puzzle.witness["tool_calls"][:2]
    assert len(calls) == 2
    sidecar_calls: list[dict[str, Any]] = []
    total_steps = 0
    for idx, call in enumerate(calls, start=1):
        out = inst.apply_tool_call(
            call["name"],
            call["arguments"],
            StepBudget(
                remaining_steps=limits.max_steps - total_steps,
                remaining_calls=limits.max_tool_calls - idx,
                max_batch_size=limits.max_batch_size,
            ),
        )
        total_steps += max(0, out.steps_delta)
        snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
        frames = [copy.deepcopy(f) for f in out.frames] if out.frames else [snap]
        sidecar_calls.append(
            {
                "type": "tool_call",
                "call_seq": idx,
                "t_mono_sec": 300.0 + idx * 2.0,
                "t_mono_ms": idx * 2000,
                "t_epoch_ms": 1_700_000_300_000 + idx * 2000,
                "tool_name": call["name"],
                "input": copy.deepcopy(call["arguments"]),
                "valid": out.valid,
                "steps_delta": out.steps_delta,
                "steps_in_chance": total_steps,
                "total_steps": total_steps,
                "tool_calls_used": idx,
                "chances_used": 1,
                "chance_reset": out.chance_reset,
                "outcome_terminal": out.terminal.value if out.terminal else None,
                "terminal": out.terminal.value if out.terminal else None,
                "action_label": out.action_label or f"{call['name']}()",
                "feedback": out.feedback,
                "frames": frames,
                "snapshot": snap,
            }
        )

    cleanup_rec = {
        "type": "cleanup",
        "t_mono_sec": 306.0,
        "t_mono_ms": 6000,
        "t_epoch_ms": 1_700_000_306_000,
        "steps": total_steps,
        "steps_in_chance": total_steps,
        "tool_calls": 2,
        "chances_used": 1,
        "final_snapshot": copy.deepcopy(inst.snapshot(reveal_secret=True)),
        "secret_truth": inst.public_secret_truth(),
        "extra_metrics": {},
    }

    sidecar_state = SidecarState(
        init_record={
            "type": "init",
            "initial_snapshot": init_snap,
            "tools": tools,
            "t_mono_sec": 300.0,
            "t_epoch_ms": 1_700_000_300_000,
        },
        tool_calls=sidecar_calls,
        final_record=None,
        cleanup_record=cleanup_rec,
        init_mono_sec=300.0,
        init_epoch_ms=1_700_000_300_000,
    )

    parsed_missing = ParsedCliSession(
        backend="claude",
        turns=[],
        fallback_input_tokens=640,
        fallback_cache_read_tokens=320,
        fallback_cache_creation_tokens=40,
        fallback_output_tokens=95,
    )

    rec = reconcile_attempt(
        attempt_id="att-fallback",
        run_id="run-fallback",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=target,
        task_prompt="Solve puzzle",
        sidecar_state=sidecar_state,
        parsed_session=parsed_missing,
        proc_start_mono=299.0,
        proc_end_mono=306.0,
        proc_start_epoch_ms=1_700_000_299_000,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:07Z",
        exit_code=1,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p"],
        replay_relpath="replays/att-fallback.json",
        raw_log_relpath="logs/att-fallback.jsonl",
    )

    assert len(rec.replay_data["turns"]) == 2
    assert rec.replay_data["turns"][0]["tool_calls"][0]["name"] == "move"
    assert rec.replay_data["turns"][0]["frames"]
    assert rec.replay_data["turns"][1]["frames"]
    assert rec.replay_data["turns"][0]["t_end_ms"] == 2000
    assert rec.replay_data["turns"][1]["t_end_ms"] == 4000
    assert rec.input_tokens == 640
    assert rec.cache_read_tokens == 320
    assert rec.cache_creation_tokens == 40
    assert rec.output_tokens == 95
    assert rec.terminal == TerminalReason.API_ERROR


def test_reconciler_malformed_arg_call_stays_aligned_with_subsequent_solved_turn(
    tmp_path: Path,
) -> None:
    """Turn 1 malformed MCP arg call must bind to sidecar[0] so Turn 2 SOLVED is never shifted/dropped."""
    from puregamebench_cli.mcp_server import GameMcpServer
    from puregamebench_cli.sidecar import SidecarWriter, read_sidecar

    reg = GameRegistry().discover_builtins()
    suite = load_suite("official", resolve_paths(), games=["guess"])
    puzzle = suite.puzzles_by_game["guess"][0]
    plugin = reg.get("guess")
    limits = plugin.meta.default_limits[puzzle.tier]
    secret = list(puzzle.witness["secret_code"])

    sidecar_path = tmp_path / "aligned.jsonl"
    server = GameMcpServer(
        puzzle=puzzle,
        limits=limits,
        sidecar=SidecarWriter(sidecar_path),
        meta={"attempt_id": "att-align", "run_id": "run-align"},
    )
    # Call 1: malformed JSON string argument -> valid=False, is_arg_error=True recorded in sidecar[0]
    r1 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "guess", "arguments": '{"code":'},
        }
    )
    assert r1 is not None and r1["result"]["isError"] is True
    # Call 2: valid solving guess recorded in sidecar[1] -> SOLVED
    r2 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "guess", "arguments": {"code": secret}},
        }
    )
    assert r2 is not None and r2["result"]["isError"] is False
    assert server.terminal == TerminalReason.SOLVED

    sidecar_state = read_sidecar(sidecar_path)
    assert len(sidecar_state.tool_calls) == 2
    assert sidecar_state.tool_calls[0]["is_arg_error"] is True
    assert sidecar_state.tool_calls[1]["terminal"] == "solved"

    t0_epoch = sidecar_state.init_epoch_ms or 1_700_000_000_000
    t0_mono = sidecar_state.init_mono_sec or 100.0
    t_term_mono = sidecar_state.terminal_mono_sec or (t0_mono + 2.0)

    parsed = ParsedCliSession(
        backend="claude",
        turns=[
            ParsedCliTurn(
                turn_index=0,
                t_start_epoch_ms=t0_epoch + 100,
                t_end_epoch_ms=t0_epoch + 500,
                tool_calls=[
                    ParsedToolCall(
                        call_id="c1",
                        raw_name="mcp__game__guess",
                        tool_name="guess",
                        is_game_tool=True,
                        input={},
                    )
                ],
                input_tokens=100,
                output_tokens=20,
            ),
            ParsedCliTurn(
                turn_index=1,
                t_start_epoch_ms=t0_epoch + 600,
                t_end_epoch_ms=t0_epoch + 1500,
                tool_calls=[
                    ParsedToolCall(
                        call_id="c2",
                        raw_name="mcp__game__guess",
                        tool_name="guess",
                        is_game_tool=True,
                        input={"code": secret},
                    )
                ],
                input_tokens=150,
                output_tokens=25,
            ),
        ],
    )

    rec = reconcile_attempt(
        attempt_id="att-align",
        run_id="run-align",
        plugin=plugin,
        puzzle=puzzle,
        limits=limits,
        target=parse_target_spec("claude:test-m@max"),
        task_prompt="Solve puzzle",
        sidecar_state=sidecar_state,
        parsed_session=parsed,
        proc_start_mono=t0_mono - 0.5,
        proc_end_mono=t_term_mono + 0.5,
        proc_start_epoch_ms=t0_epoch - 500,
        started_at="2026-12-16T00:00:00Z",
        finished_at="2026-12-16T00:00:03Z",
        exit_code=0,
        timed_out=False,
        cold_start_timed_out=False,
        interrupted=False,
        cli_command_redacted=["claude", "-p"],
        replay_relpath="replays/att-align.json",
        raw_log_relpath="logs/att-align.jsonl",
    )

    assert rec.passed is True
    assert rec.terminal == TerminalReason.SOLVED
    assert len(rec.replay_data["turns"]) == 2
    assert rec.replay_data["turns"][0]["tool_calls"][0]["valid"] is False
    assert rec.replay_data["turns"][0]["tool_calls"][0]["terminal"] is None
    assert rec.replay_data["turns"][1]["tool_calls"][0]["valid"] is True
    assert rec.replay_data["turns"][1]["tool_calls"][0]["terminal"] == "solved"
