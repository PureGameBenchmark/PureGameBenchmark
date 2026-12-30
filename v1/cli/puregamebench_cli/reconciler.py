"""Authoritative fusion of MCP sidecar state and native CLI session logs."""
from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from puregamebench.core.protocol import (
    GamePlugin,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    Tier,
    compute_level_score,
)
from puregamebench.core.runner import LevelAttemptResult

from puregamebench_cli.backends.base import (
    ErrorKind,
    ParsedCliSession,
    ParsedCliTurn,
    ParsedToolCall,
    append_unique,
)
from puregamebench_cli.models import CliTarget
from puregamebench_cli.prompt import system_prompt_for_backend
from puregamebench_cli.sidecar import SidecarState


@dataclass
class ReconciledAttempt:
    """Reconciled per-level outcome plus replay and audit-log artifacts."""

    attempt_id: str
    run_id: str
    game_id: str
    level_id: str
    puzzle_hash: str
    tier: Tier
    passed: bool
    score: float
    terminal: TerminalReason
    steps: int
    tool_calls: int
    chances_used: int
    input_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    output_tokens: int
    duration_ms: int
    truncated_turns: int
    replay_relpath: str | None
    raw_log_relpath: str | None
    extra_metrics: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""
    secret_truth: dict[str, Any] | None = None
    final_snapshot: dict[str, Any] = field(default_factory=dict)
    replay_data: dict[str, Any] = field(default_factory=dict)
    log_records: list[dict[str, Any]] = field(default_factory=list)
    error_kind: ErrorKind = "none"
    error_message: str = ""
    policy_violation: bool = False
    disallowed_tools: list[str] = field(default_factory=list)

    def to_level_attempt_result(
        self,
        *,
        replay_path: Path | None = None,
        raw_log_path: Path | None = None,
    ) -> LevelAttemptResult:
        """Convert this reconciled attempt into a ``puregamebench`` ``LevelAttemptResult``."""
        return LevelAttemptResult(
            attempt_id=self.attempt_id,
            run_id=self.run_id,
            game_id=self.game_id,
            level_id=self.level_id,
            puzzle_hash=self.puzzle_hash,
            tier=self.tier,
            passed=self.passed,
            score=self.score,
            terminal=self.terminal,
            steps=self.steps,
            tool_calls=self.tool_calls,
            chances_used=self.chances_used,
            input_tokens=self.input_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens,
            output_tokens=self.output_tokens,
            duration_ms=self.duration_ms,
            truncated_turns=self.truncated_turns,
            replay_relpath=self.replay_relpath,
            raw_log_relpath=self.raw_log_relpath,
            extra_metrics=copy.deepcopy(self.extra_metrics),
            started_at=self.started_at,
            finished_at=self.finished_at,
            replay_path=replay_path,
            raw_log_path=raw_log_path,
            secret_truth=copy.deepcopy(self.secret_truth),
        )


def _summarize_feedback(text: str, maxlen: int = 300) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    first_line = stripped.splitlines()[0].strip()
    if len(first_line) > maxlen:
        return first_line[: maxlen - 3] + "..."
    return first_line


def _format_action_label(name: str, arguments: dict[str, Any]) -> str:
    if not arguments:
        return f"{name}()"
    args_str = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
    return f"{name}({args_str})"


def _parse_terminal_reason(raw: Any) -> TerminalReason | None:
    if isinstance(raw, TerminalReason):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return TerminalReason(raw.strip())
        except ValueError:
            return None
    return None


def _final_chances(chances_used: int, limits: LevelLimits) -> int:
    val = max(1, int(chances_used))
    if limits.max_chances > 0:
        return min(val, limits.max_chances)
    return val


def _sidecar_call_rel_ms(
    sc: dict[str, Any],
    *,
    init_mono: float,
    init_epoch_ms: int,
    duration_ms: int,
    fallback_ms: int,
) -> int:
    t_mono = sc.get("t_mono_sec")
    if isinstance(t_mono, (int, float)) and not isinstance(t_mono, bool):
        raw = int(round((float(t_mono) - init_mono) * 1000.0))
        return max(0, min(duration_ms, raw))
    t_mono_ms = sc.get("t_mono_ms")
    if isinstance(t_mono_ms, (int, float)) and not isinstance(t_mono_ms, bool):
        return max(0, min(duration_ms, int(round(float(t_mono_ms)))))
    t_epoch = sc.get("t_epoch_ms")
    if isinstance(t_epoch, (int, float)) and not isinstance(t_epoch, bool):
        return max(0, min(duration_ms, int(round(float(t_epoch))) - init_epoch_ms))
    return max(0, min(duration_ms, fallback_ms))


def _extract_sidecar_frames(sc: dict[str, Any]) -> list[dict[str, Any]]:
    raw_frames = sc.get("frames")
    if isinstance(raw_frames, list) and raw_frames:
        return [copy.deepcopy(f) for f in raw_frames if isinstance(f, dict)]
    snap = sc.get("snapshot")
    if isinstance(snap, dict):
        return [copy.deepcopy(snap)]
    return []


def _replay_sidecar_via_plugin(
    plugin: GamePlugin,
    puzzle: PuzzleSpec,
    limits: LevelLimits,
    sidecar_calls: Sequence[dict[str, Any]],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any] | None,
    list[dict[str, Any]],
    int,
    int,
    int,
    dict[str, Any],
]:
    """Reconstruct authoritative snapshots, truth, tools, and counters via plugin replay."""
    inst = plugin.create_instance(puzzle)
    initial_snapshot = copy.deepcopy(inst.snapshot(reveal_secret=False))
    tools = copy.deepcopy(list(inst.tools()))

    chances_used = 1
    steps_in_chance = 0
    total_steps = 0
    tool_calls_used = 0
    extra_metrics: dict[str, Any] = {}

    for sc in sidecar_calls:
        tool_name = str(sc.get("tool_name") or "")
        args = sc.get("input") if isinstance(sc.get("input"), dict) else {}
        tool_calls_used += 1
        budget = StepBudget(
            remaining_steps=max(0, limits.max_steps - steps_in_chance),
            remaining_calls=max(0, limits.max_tool_calls - tool_calls_used),
            max_batch_size=limits.max_batch_size,
        )
        outcome = inst.apply_tool_call(tool_name, copy.deepcopy(args), budget)
        if outcome.extra_metrics:
            extra_metrics.update(outcome.extra_metrics)
        delta = max(0, int(outcome.steps_delta))
        steps_in_chance += delta
        total_steps += delta
        if outcome.chance_reset:
            steps_in_chance = 0
            chances_used += 1

    final_snapshot = copy.deepcopy(inst.snapshot(reveal_secret=True))
    secret_truth = copy.deepcopy(inst.public_secret_truth())
    return (
        initial_snapshot,
        final_snapshot,
        secret_truth,
        tools,
        total_steps,
        tool_calls_used,
        _final_chances(chances_used, limits),
        extra_metrics,
    )


def _extract_sidecar_terminal(sidecar_state: SidecarState) -> TerminalReason | None:
    if sidecar_state.final_record is not None:
        term = _parse_terminal_reason(sidecar_state.final_record.get("terminal"))
        if term is not None:
            return term
    for sc in sidecar_state.tool_calls:
        term = _parse_terminal_reason(sc.get("terminal"))
        if term is not None:
            return term
    return None


def _build_assistant_history_message(cli_turn: ParsedCliTurn) -> dict[str, Any]:
    if cli_turn.tool_calls:
        blocks: list[dict[str, Any]] = []
        if cli_turn.assistant_text:
            blocks.append({"type": "text", "text": cli_turn.assistant_text})
        for tc in cli_turn.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.call_id,
                    "name": tc.tool_name if tc.is_game_tool else (tc.raw_name or tc.tool_name),
                    "input": copy.deepcopy(tc.input),
                }
            )
        return {"role": "assistant", "content": blocks}
    return {"role": "assistant", "content": cli_turn.assistant_text or "(no tool call)"}


def _remaining_game_tool_names(
    turns: Sequence[ParsedCliTurn], start_turn_idx: int, start_call_idx: int
) -> list[str]:
    names: list[str] = []
    for t_i in range(start_turn_idx, len(turns)):
        c_start = start_call_idx if t_i == start_turn_idx else 0
        for tc in turns[t_i].tool_calls[c_start:]:
            if tc.is_game_tool:
                names.append(tc.tool_name)
    return names


def reconcile_attempt(
    *,
    attempt_id: str,
    run_id: str,
    plugin: GamePlugin,
    puzzle: PuzzleSpec,
    limits: LevelLimits,
    target: CliTarget,
    task_prompt: str,
    sidecar_state: SidecarState,
    parsed_session: ParsedCliSession,
    proc_start_mono: float,
    proc_end_mono: float,
    proc_start_epoch_ms: int,
    started_at: str,
    finished_at: str,
    exit_code: int | None,
    timed_out: bool,
    cold_start_timed_out: bool,
    interrupted: bool,
    cli_command_redacted: Sequence[str],
    replay_relpath: str | None,
    raw_log_relpath: str | None,
) -> ReconciledAttempt:
    """Fuse authoritative MCP sidecar state with parsed native CLI logs."""
    # 1. Audit disallowed tools across the entire session (including wrap-up turns).
    disallowed_tools: list[str] = []
    for raw_name in parsed_session.disallowed_tools:
        append_unique(disallowed_tools, raw_name)
    for turn in parsed_session.turns:
        for tc in turn.tool_calls:
            if not tc.is_game_tool:
                append_unique(disallowed_tools, tc.raw_name or tc.tool_name or "unknown_tool")
    policy_violation = len(disallowed_tools) > 0

    # 2. Recover initial/final snapshots, secret truth, tools, and game counters.
    init_rec = sidecar_state.init_record
    final_rec = sidecar_state.final_record
    cleanup_rec = sidecar_state.cleanup_record
    sidecar_calls = list(sidecar_state.tool_calls)

    initial_snapshot: dict[str, Any] | None = (
        copy.deepcopy(init_rec.get("initial_snapshot"))
        if isinstance(init_rec, dict) and isinstance(init_rec.get("initial_snapshot"), dict)
        else None
    )
    tools: list[dict[str, Any]] = (
        copy.deepcopy(init_rec.get("tools"))
        if isinstance(init_rec, dict) and isinstance(init_rec.get("tools"), list)
        else []
    )

    final_snapshot: dict[str, Any] | None = None
    secret_truth: dict[str, Any] | None = None
    sidecar_extra: dict[str, Any] = {}
    steps = 0
    tool_calls_count = 0
    chances_used = _final_chances(1, limits)

    if isinstance(final_rec, dict):
        if isinstance(final_rec.get("final_snapshot"), dict):
            final_snapshot = copy.deepcopy(final_rec["final_snapshot"])
        if final_rec.get("secret_truth") is not None:
            secret_truth = copy.deepcopy(final_rec["secret_truth"])
        if isinstance(final_rec.get("extra_metrics"), dict):
            sidecar_extra.update(copy.deepcopy(final_rec["extra_metrics"]))
        steps = int(final_rec.get("steps") or 0)
        tool_calls_count = int(final_rec.get("tool_calls") or 0)
        chances_used = _final_chances(int(final_rec.get("chances_used") or 1), limits)
    elif isinstance(cleanup_rec, dict):
        if isinstance(cleanup_rec.get("final_snapshot"), dict):
            final_snapshot = copy.deepcopy(cleanup_rec["final_snapshot"])
        if cleanup_rec.get("secret_truth") is not None:
            secret_truth = copy.deepcopy(cleanup_rec["secret_truth"])
        if isinstance(cleanup_rec.get("extra_metrics"), dict):
            sidecar_extra.update(copy.deepcopy(cleanup_rec["extra_metrics"]))
        steps = int(cleanup_rec.get("steps") or 0)
        tool_calls_count = int(cleanup_rec.get("tool_calls") or 0)
        chances_used = _final_chances(int(cleanup_rec.get("chances_used") or 1), limits)
    else:
        # Missing final_record AND cleanup_record (e.g. SIGKILL or failed MCP startup).
        (
            rep_init_snap,
            rep_final_snap,
            rep_secret_truth,
            rep_tools,
            rep_steps,
            rep_calls,
            rep_chances,
            rep_extra,
        ) = _replay_sidecar_via_plugin(plugin, puzzle, limits, sidecar_calls)
        if initial_snapshot is None:
            initial_snapshot = rep_init_snap
        if not tools:
            tools = rep_tools
        final_snapshot = rep_final_snap
        secret_truth = rep_secret_truth
        steps = rep_steps
        tool_calls_count = rep_calls
        chances_used = rep_chances
        sidecar_extra.update(rep_extra)
        if sidecar_calls:
            last_sc = sidecar_calls[-1]
            if isinstance(last_sc.get("extra_metrics"), dict):
                sidecar_extra.update(copy.deepcopy(last_sc["extra_metrics"]))

    if initial_snapshot is None or not tools or final_snapshot is None:
        fresh = plugin.create_instance(puzzle)
        if initial_snapshot is None:
            initial_snapshot = copy.deepcopy(fresh.snapshot(reveal_secret=False))
        if not tools:
            tools = copy.deepcopy(list(fresh.tools()))
        if final_snapshot is None:
            final_snapshot = copy.deepcopy(fresh.snapshot(reveal_secret=True))
        if secret_truth is None:
            secret_truth = copy.deepcopy(fresh.public_secret_truth())

    # 3. Determine terminal reason & pass/fail following exact priority contract.
    sidecar_terminal = _extract_sidecar_terminal(sidecar_state)
    effective_error_kind: ErrorKind = parsed_session.error_kind
    premature_exit = False

    if policy_violation:
        terminal = TerminalReason.FAILED_FINAL_ATTEMPT
        passed = False
    elif sidecar_terminal is not None:
        terminal = sidecar_terminal
        passed = terminal == TerminalReason.SOLVED
    elif interrupted:
        terminal = TerminalReason.INTERRUPTED
        passed = False
    elif timed_out or cold_start_timed_out:
        terminal = TerminalReason.OUT_OF_TIME
        passed = False
    elif parsed_session.error_kind != "none" or (exit_code is not None and exit_code != 0):
        terminal = TerminalReason.API_ERROR
        passed = False
        if effective_error_kind == "none":
            effective_error_kind = "cli_error"
    else:
        terminal = TerminalReason.EMPTY_RESPONSE_LIMIT
        passed = False
        premature_exit = True

    # 4. Timing anchors & truncation (1A).
    init_mono = (
        sidecar_state.init_mono_sec
        if sidecar_state.init_mono_sec is not None
        else proc_start_mono
    )
    init_epoch_ms = (
        sidecar_state.init_epoch_ms
        if sidecar_state.init_epoch_ms is not None
        else proc_start_epoch_ms
    )
    end_mono = (
        sidecar_state.terminal_mono_sec
        if sidecar_state.terminal_mono_sec is not None
        else proc_end_mono
    )
    duration_ms = max(0, int(round((end_mono - init_mono) * 1000.0)))
    effective_duration_ms = duration_ms
    cli_wall_duration_ms = max(0, int(round((proc_end_mono - proc_start_mono) * 1000.0)))

    # 5. Scoring (policy violation forces passed=False -> score=0.0).
    score, base_score, speed_bonus, speed_factor = compute_level_score(
        puzzle.tier,
        passed,
        effective_duration_ms,
        max_duration_sec=limits.max_duration_sec,
    )

    # 6. Token totals (preserve ALL turns including post-terminal wrap-up turns).
    if parsed_session.turns:
        total_input_tokens = sum(max(0, int(t.input_tokens)) for t in parsed_session.turns)
        total_cache_read_tokens = sum(
            max(0, int(t.cache_read_tokens)) for t in parsed_session.turns
        )
        total_cache_creation_tokens = sum(
            max(0, int(t.cache_creation_tokens)) for t in parsed_session.turns
        )
        total_output_tokens = sum(max(0, int(t.output_tokens)) for t in parsed_session.turns)
        if (
            total_input_tokens == 0
            and total_output_tokens == 0
            and (
                parsed_session.fallback_input_tokens > 0
                or parsed_session.fallback_output_tokens > 0
            )
        ):
            total_input_tokens = max(0, int(parsed_session.fallback_input_tokens))
            total_cache_read_tokens = max(0, int(parsed_session.fallback_cache_read_tokens))
            total_cache_creation_tokens = max(
                0, int(parsed_session.fallback_cache_creation_tokens)
            )
            total_output_tokens = max(0, int(parsed_session.fallback_output_tokens))
    else:
        total_input_tokens = max(0, int(parsed_session.fallback_input_tokens))
        total_cache_read_tokens = max(0, int(parsed_session.fallback_cache_read_tokens))
        total_cache_creation_tokens = max(
            0, int(parsed_session.fallback_cache_creation_tokens)
        )
        total_output_tokens = max(0, int(parsed_session.fallback_output_tokens))

    cache_hit_rate = (
        round(total_cache_read_tokens / total_input_tokens, 6)
        if total_input_tokens > 0
        else 0.0
    )

    # 7. Align CLI turns against sidecar tool_calls, handle multi-tool terminal boundary,
    #    strip post-terminal wrap-up turns from replay_turns, and build full audit log_records.
    def _clamp_ms(ms: int) -> int:
        return max(0, min(duration_ms, ms))

    log_records: list[dict[str, Any]] = [
        {
            "record_type": "cli_session",
            "attempt_id": attempt_id,
            "run_id": run_id,
            "game_id": puzzle.game_id,
            "level_id": puzzle.id,
            "backend": target.backend,
            "llm_type": target.llm_type,
            "agent": target.agent,
            "model": target.model,
            "thinking": target.effort,
            "applied_effort": target.applied_effort,
            "cli_version": parsed_session.cli_version,
            "cli_command": list(cli_command_redacted),
            "session_id": parsed_session.session_id,
            "native_log_path": parsed_session.log_path,
            "reported_model": parsed_session.reported_model,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "cold_start_timed_out": cold_start_timed_out,
            "interrupted": interrupted,
            "error_kind": effective_error_kind,
            "error_message": parsed_session.error_message,
            "policy_violation": policy_violation,
            "disallowed_tools": list(disallowed_tools),
            "started_at": started_at,
            "finished_at": finished_at,
        }
    ]

    running_messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt_for_backend(target.backend)},
        {"role": "user", "content": task_prompt},
    ]

    replay_turns: list[dict[str, Any]] = []
    sc_idx = 0
    terminal_reached = False
    prev_t_end_ms = 0

    for turn_i, cli_turn in enumerate(parsed_session.turns):
        turn_no = turn_i + 1
        is_post_terminal_turn = terminal_reached

        # Always emit full turn record into audit log_records (including wrap-up turns).
        log_records.append(
            {
                "record_type": "turn",
                "turn": turn_no,
                "truncated_turns": 0,
                "request": {
                    "messages": copy.deepcopy(running_messages),
                    "tools": copy.deepcopy(tools),
                },
                "response": {
                    "tool_calls": [
                        {
                            "id": tc.call_id,
                            "name": tc.tool_name,
                            "raw_name": tc.raw_name,
                            "is_game_tool": tc.is_game_tool,
                            "input": copy.deepcopy(tc.input),
                        }
                        for tc in cli_turn.tool_calls
                    ],
                    "text": cli_turn.assistant_text,
                    "reasoning_excerpt": cli_turn.reasoning_excerpt,
                    "stop_reason": cli_turn.stop_reason,
                    "input_tokens": cli_turn.input_tokens,
                    "output_tokens": cli_turn.output_tokens,
                    "cache_read_tokens": cli_turn.cache_read_tokens,
                    "cache_creation_tokens": cli_turn.cache_creation_tokens,
                    "raw_assistant_message": copy.deepcopy(cli_turn.raw_assistant_message),
                },
                "metadata": {
                    "post_terminal": is_post_terminal_turn,
                    "t_start_epoch_ms": cli_turn.t_start_epoch_ms,
                    "t_end_epoch_ms": cli_turn.t_end_epoch_ms,
                },
            }
        )

        # Advance reconstructed conversation history for subsequent audit log turns.
        running_messages.append(_build_assistant_history_message(cli_turn))

        if is_post_terminal_turn:
            if cli_turn.tool_calls:
                running_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.call_id,
                                "content": tc.result or "Attempt has ended.",
                            }
                            for tc in cli_turn.tool_calls
                        ],
                    }
                )
            continue

        # Project CLI epoch timestamps onto [0, duration_ms].
        if cli_turn.t_start_epoch_ms is not None:
            t_start_ms = _clamp_ms(cli_turn.t_start_epoch_ms - init_epoch_ms)
        else:
            t_start_ms = prev_t_end_ms
        if cli_turn.t_end_epoch_ms is not None:
            t_llm_end_ms = _clamp_ms(cli_turn.t_end_epoch_ms - init_epoch_ms)
        else:
            t_llm_end_ms = t_start_ms
        if t_llm_end_ms < t_start_ms:
            t_llm_end_ms = t_start_ms

        turn_tool_records: list[dict[str, Any]] = []
        turn_frames: list[dict[str, Any]] = []
        action_labels: list[str] = []
        feedback_summaries: list[str] = []
        tool_result_blocks: list[dict[str, Any]] = []
        latest_sc_end_ms: int | None = None

        for tc_i, tc in enumerate(cli_turn.tool_calls):
            if not tc.is_game_tool:
                label = tc.raw_name or tc.tool_name or "unknown_tool"
                res_text = tc.result if tc.result is not None else "Disallowed non-game tool."
                turn_tool_records.append(
                    {
                        "id": tc.call_id,
                        "name": label,
                        "input": copy.deepcopy(tc.input),
                        "executed": False,
                        "valid": False,
                        "result": res_text,
                    }
                )
                action_labels.append(f"DISALLOWED:{label}")
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.call_id,
                        "content": res_text,
                    }
                )
                continue

            if terminal_reached:
                # Trailing tool call inside the terminal turn blocked by MCP terminal lock.
                turn_tool_records.append(
                    {
                        "id": tc.call_id,
                        "name": tc.tool_name,
                        "input": copy.deepcopy(tc.input),
                        "executed": False,
                        "result": "Attempt has ended.",
                    }
                )
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.call_id,
                        "content": "Attempt has ended.",
                    }
                )
                continue

            matched_sc: dict[str, Any] | None = None
            if sc_idx < len(sidecar_calls):
                cand = sidecar_calls[sc_idx]
                cand_name = str(cand.get("tool_name") or "")
                if not cand_name or cand_name == tc.tool_name:
                    matched_sc = cand
                    sc_idx += 1
                else:
                    future_names = _remaining_game_tool_names(
                        parsed_session.turns, turn_i, tc_i + 1
                    )
                    if cand_name in future_names:
                        matched_sc = None
                    else:
                        matched_sc = cand
                        sc_idx += 1

            if matched_sc is None:
                res_text = (
                    "Attempt has ended."
                    if sidecar_terminal is not None
                    else (tc.result if tc.result is not None else "Not executed.")
                )
                turn_tool_records.append(
                    {
                        "id": tc.call_id,
                        "name": tc.tool_name,
                        "input": copy.deepcopy(tc.input),
                        "executed": False,
                        "result": res_text,
                    }
                )
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.call_id,
                        "content": res_text,
                    }
                )
                continue

            frames = _extract_sidecar_frames(matched_sc)
            turn_frames.extend(frames)
            sc_input = (
                copy.deepcopy(matched_sc["input"])
                if isinstance(matched_sc.get("input"), dict)
                else copy.deepcopy(tc.input)
            )
            label = str(
                matched_sc.get("action_label") or _format_action_label(tc.tool_name, sc_input)
            )
            action_labels.append(label)
            fb = str(matched_sc.get("feedback") or tc.result or "")
            fb_summary = str(matched_sc.get("feedback_summary") or _summarize_feedback(fb))
            if fb_summary:
                feedback_summaries.append(fb_summary)

            sc_end_ms = _sidecar_call_rel_ms(
                matched_sc,
                init_mono=init_mono,
                init_epoch_ms=init_epoch_ms,
                duration_ms=duration_ms,
                fallback_ms=t_llm_end_ms,
            )
            if latest_sc_end_ms is None or sc_end_ms > latest_sc_end_ms:
                latest_sc_end_ms = sc_end_ms

            sc_term = matched_sc.get("terminal")
            outcome_term = matched_sc.get("outcome_terminal")
            turn_tool_records.append(
                {
                    "id": tc.call_id,
                    "name": tc.tool_name,
                    "input": sc_input,
                    "executed": True,
                    "valid": bool(matched_sc.get("valid", True)),
                    "steps_delta": int(matched_sc.get("steps_delta") or 0),
                    "chance_reset": bool(matched_sc.get("chance_reset", False)),
                    "terminal": outcome_term if outcome_term is not None else sc_term,
                    "result": fb,
                }
            )
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tc.call_id,
                    "content": fb,
                }
            )
            if sc_term is not None or (
                sc_idx == len(sidecar_calls) and sidecar_terminal is not None
            ):
                terminal_reached = True

        if tool_result_blocks:
            running_messages.append({"role": "user", "content": tool_result_blocks})

        t_end_ms = _clamp_ms(
            max(t_llm_end_ms, latest_sc_end_ms)
            if latest_sc_end_ms is not None
            else t_llm_end_ms
        )
        t_start_ms = min(t_start_ms, t_end_ms)
        t_llm_end_ms = min(t_llm_end_ms, t_end_ms)
        prev_t_end_ms = t_end_ms

        turn_action_label = (
            ", ".join(action_labels)
            if action_labels
            else ("assistant_text" if cli_turn.assistant_text else "no_tool_call")
        )
        turn_summary = " | ".join(s for s in feedback_summaries if s)
        replay_turns.append(
            {
                "turn_idx": len(replay_turns) + 1,
                "t_start_ms": t_start_ms,
                "t_llm_end_ms": t_llm_end_ms,
                "t_end_ms": t_end_ms,
                "action_label": turn_action_label,
                "tool_calls": turn_tool_records,
                "result_summary": turn_summary,
                "assistant_text_excerpt": cli_turn.assistant_text,
                "reasoning_excerpt": cli_turn.reasoning_excerpt,
                "input_tokens": cli_turn.input_tokens,
                "cache_read_tokens": cli_turn.cache_read_tokens,
                "cache_creation_tokens": cli_turn.cache_creation_tokens,
                "output_tokens": cli_turn.output_tokens,
                "truncated_before_turn": 0,
                "frames": turn_frames,
            }
        )

    # 8. Missing/truncated CLI log fallback: synthesize replay turns for any remaining sidecar calls.
    synthesized_only = len(parsed_session.turns) == 0
    while sc_idx < len(sidecar_calls):
        sc = sidecar_calls[sc_idx]
        sc_idx += 1
        sc_end_ms = _sidecar_call_rel_ms(
            sc,
            init_mono=init_mono,
            init_epoch_ms=init_epoch_ms,
            duration_ms=duration_ms,
            fallback_ms=prev_t_end_ms,
        )
        t_start_ms = min(prev_t_end_ms, sc_end_ms)
        t_llm_end_ms = sc_end_ms
        t_end_ms = sc_end_ms
        prev_t_end_ms = t_end_ms

        tool_name = str(sc.get("tool_name") or "")
        sc_input = copy.deepcopy(sc["input"]) if isinstance(sc.get("input"), dict) else {}
        label = str(sc.get("action_label") or _format_action_label(tool_name, sc_input))
        fb = str(sc.get("feedback") or "")
        fb_summary = str(sc.get("feedback_summary") or _summarize_feedback(fb))
        frames = _extract_sidecar_frames(sc)
        sc_term = sc.get("terminal")
        outcome_term = sc.get("outcome_terminal")
        call_id = f"sidecar_{sc.get('call_seq', sc_idx)}"

        replay_turns.append(
            {
                "turn_idx": len(replay_turns) + 1,
                "t_start_ms": t_start_ms,
                "t_llm_end_ms": t_llm_end_ms,
                "t_end_ms": t_end_ms,
                "action_label": label,
                "tool_calls": [
                    {
                        "id": call_id,
                        "name": tool_name,
                        "input": sc_input,
                        "executed": True,
                        "valid": bool(sc.get("valid", True)),
                        "steps_delta": int(sc.get("steps_delta") or 0),
                        "chance_reset": bool(sc.get("chance_reset", False)),
                        "terminal": outcome_term if outcome_term is not None else sc_term,
                        "result": fb,
                    }
                ],
                "result_summary": fb_summary,
                "assistant_text_excerpt": "",
                "reasoning_excerpt": "",
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "output_tokens": 0,
                "truncated_before_turn": 0,
                "frames": frames,
            }
        )

        if synthesized_only:
            turn_no = len(replay_turns)
            log_records.append(
                {
                    "record_type": "turn",
                    "turn": turn_no,
                    "truncated_turns": 0,
                    "request": {
                        "messages": copy.deepcopy(running_messages),
                        "tools": copy.deepcopy(tools),
                    },
                    "response": {
                        "tool_calls": [
                            {
                                "id": call_id,
                                "name": tool_name,
                                "raw_name": tool_name,
                                "is_game_tool": True,
                                "input": copy.deepcopy(sc_input),
                            }
                        ],
                        "text": "",
                        "reasoning_excerpt": "",
                        "stop_reason": "tool_use",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_read_tokens": 0,
                        "cache_creation_tokens": 0,
                        "raw_assistant_message": None,
                    },
                    "metadata": {"synthesized_from_sidecar": True},
                }
            )
            running_messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": tool_name,
                            "input": copy.deepcopy(sc_input),
                        }
                    ],
                }
            )
            running_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": fb,
                        }
                    ],
                }
            )

        if sc_term is not None:
            break

    # 9. Assemble extra_metrics and replay_data matching core/runner.py schema_version=1.
    extra_metrics: dict[str, Any] = dict(sidecar_extra)
    extra_metrics.update(
        {
            "base_score": base_score,
            "speed_bonus": speed_bonus,
            "speed_factor": speed_factor,
            "effective_duration_ms": effective_duration_ms,
            "api_retry_overhead_ms": 0,
            "cli_wall_duration_ms": cli_wall_duration_ms,
            "cli_backend": target.backend,
            "cli_applied_effort": target.applied_effort,
            "cli_session_id": parsed_session.session_id,
            "cli_reported_model": parsed_session.reported_model,
            "cache_hit_rate": cache_hit_rate,
        }
    )
    if parsed_session.cli_version:
        extra_metrics["cli_version"] = parsed_session.cli_version
    if policy_violation:
        extra_metrics["policy_violation"] = True
        extra_metrics["disallowed_tools"] = list(disallowed_tools)
    if effective_error_kind != "none":
        extra_metrics["cli_error_kind"] = effective_error_kind
        if parsed_session.error_message:
            extra_metrics["cli_error_message"] = parsed_session.error_message[:500]
    if cold_start_timed_out:
        extra_metrics["cli_cold_start_timeout"] = True
    if premature_exit:
        extra_metrics["cli_premature_exit"] = True

    replay_data: dict[str, Any] = {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "run_id": run_id,
        "game_id": puzzle.game_id,
        "level_id": puzzle.id,
        "tier": puzzle.tier,
        "puzzle_hash": puzzle.puzzle_hash,
        "model": target.model,
        "thinking": target.effort,
        "llm_type": target.llm_type,
        "agent": target.agent,
        "passed": passed,
        "score": score,
        "terminal": terminal.value,
        "steps": steps,
        "tool_calls": tool_calls_count,
        "chances_used": chances_used,
        "input_tokens": total_input_tokens,
        "cache_read_tokens": total_cache_read_tokens,
        "cache_creation_tokens": total_cache_creation_tokens,
        "output_tokens": total_output_tokens,
        "duration_ms": duration_ms,
        "truncated_turns": 0,
        "started_at": started_at,
        "finished_at": finished_at,
        "initial_snapshot": initial_snapshot,
        "final_snapshot": final_snapshot,
        "secret_truth": secret_truth,
        "extra_metrics": copy.deepcopy(extra_metrics),
        "turns": replay_turns,
    }

    return ReconciledAttempt(
        attempt_id=attempt_id,
        run_id=run_id,
        game_id=puzzle.game_id,
        level_id=puzzle.id,
        puzzle_hash=puzzle.puzzle_hash,
        tier=puzzle.tier,
        passed=passed,
        score=score,
        terminal=terminal,
        steps=steps,
        tool_calls=tool_calls_count,
        chances_used=chances_used,
        input_tokens=total_input_tokens,
        cache_read_tokens=total_cache_read_tokens,
        cache_creation_tokens=total_cache_creation_tokens,
        output_tokens=total_output_tokens,
        duration_ms=duration_ms,
        truncated_turns=0,
        replay_relpath=replay_relpath,
        raw_log_relpath=raw_log_relpath,
        extra_metrics=extra_metrics,
        started_at=started_at,
        finished_at=finished_at,
        secret_truth=secret_truth,
        final_snapshot=final_snapshot,
        replay_data=replay_data,
        log_records=log_records,
        error_kind=effective_error_kind,
        error_message=parsed_session.error_message,
        policy_violation=policy_violation,
        disallowed_tools=disallowed_tools,
    )
