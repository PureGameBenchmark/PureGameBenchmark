"""Stateless 3-level sequential WitnessBench episode runner (Ticket 04)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
import queue
import threading
import time
from typing import Any
import uuid

from rich.console import Console

from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import DeadlineExceededError, RunCancelledError
from puregamebench.core.protocol import PuzzleSpec, TerminalReason
from puregamebench.storage.db import _utc_now_iso
from puregamebench.storage.replay import (
    DEFAULT_EXCERPT_LIMIT,
    truncate_excerpt,
    write_replay_atomic,
)
from puregamebench.storage.trajectory import RawTrajectoryWriter
from puregamebench.v2.history import ActionUsageSummary, ObservationWindow, TrialMemory
from puregamebench.v2.knowledge import RuleStore
from puregamebench.v2.parse import parse_reflection_reply
from puregamebench.v2.prompts import TRUNCATED_NOTICE, build_reflection_messages
from puregamebench.v2.protocol import (
    V2_COMPLETE_STOP_REASONS,
    V2_LEVEL_WALL_CLOCK_CAP,
    V2_MAX_CONSECUTIVE_INVALID,
    V2_MAX_OUTPUT_TOKENS,
    V2_MAX_REFLECTIONS_PER_EPISODE,
    V2_MAX_STEPS_PER_LEVEL,
    V2_OFFICIAL_WEIGHT_SUM,
    V2_RULES_VERSION,
    V2_STOP_TO_TERMINAL,
    EpisodeCheckpoint,
    EpisodeResult,
    ReflectionRecord,
    V2EnvAdapter,
    V2LevelAttemptRecord,
    V2PersistenceSink,
    V2StopReason,
    compute_oae_game_score,
    compute_oae_level_score,
)


@dataclass
class _TokenTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


def _render_rich_str(renderable: Any) -> str:
    if isinstance(renderable, str):
        return renderable
    buf = StringIO()
    Console(file=buf, force_terminal=False, width=120).print(renderable)
    return buf.getvalue()


def _publish(event_bus: EventBus | None, event_type: str, payload: dict[str, Any]) -> None:
    if event_bus is not None:
        event_bus.publish(event_type, payload)


def _outcome_tuples_from_completed(
    completed_levels: Sequence[dict[str, Any]],
) -> list[tuple[int, float, bool]]:
    return [
        (
            int(item["level_index"]),
            float(item.get("oae_efficiency", 0.0)),
            bool(item.get("solved", False)),
        )
        for item in completed_levels
    ]


def _sum_completed(completed_levels: Sequence[dict[str, Any]], key: str) -> int:
    return sum(int(item.get(key, 0) or 0) for item in completed_levels)


def _record_reflection_turn(
    *,
    reflection_records: list[ReflectionRecord],
    replay_turns: list[dict[str, Any]],
    traj: RawTrajectoryWriter,
    messages: list[dict[str, Any]],
    resp: Any,
    traj_metadata: dict[str, Any],
    call_idx: int,
    meta: str,
    added_rules: list[str],
    deleted_rules: list[int],
    rules_after: list[dict[str, Any]],
    plan_actions: list[dict[str, Any]],
    turn_notices: list[str],
    steps_executed: int,
    t_start_ms: int,
    t_llm_end_ms: int,
    t_end_ms: int,
    action_label: str,
    tool_calls: list[dict[str, Any]],
    result_summary: str,
    truncated_before_turn: bool,
    frames: list[dict[str, Any]],
    event_bus: EventBus | None,
    slot: int,
    run_id: str,
    attempt_id: str,
    game_id: str,
    level_id: str,
    lvl_in_tok: int,
    lvl_out_tok: int,
    level_steps: int,
    used_reflections: int,
) -> None:
    turn_dur_ms = max(0, t_end_ms - t_start_ms)
    reflection_records.append(
        ReflectionRecord(
            call_idx=call_idx,
            meta=truncate_excerpt(meta, DEFAULT_EXCERPT_LIMIT),
            added_rules=added_rules,
            deleted_rules=deleted_rules,
            rules_after=rules_after,
            plan_actions=plan_actions,
            notices=turn_notices,
            steps_executed=steps_executed,
            duration_ms=turn_dur_ms,
            input_tokens=int(resp.input_tokens),
            output_tokens=int(resp.output_tokens),
        )
    )
    traj.log_turn(messages, [], resp, turn_idx=call_idx, metadata=traj_metadata)
    replay_tool_calls = [
        {**tc, "result": truncate_excerpt(tc.get("result"), DEFAULT_EXCERPT_LIMIT)}
        if isinstance(tc.get("result"), str)
        else tc
        for tc in tool_calls
    ]
    replay_turns.append(
        {
            "turn_idx": call_idx,
            "t_start_ms": t_start_ms,
            "t_llm_end_ms": t_llm_end_ms,
            "t_end_ms": t_end_ms,
            "action_label": action_label,
            "tool_calls": replay_tool_calls,
            "result_summary": result_summary,
            "assistant_text_excerpt": resp.text,
            "reasoning_excerpt": resp.reasoning_excerpt,
            "input_tokens": int(resp.input_tokens),
            "cache_read_tokens": int(resp.cache_read_tokens),
            "cache_creation_tokens": int(resp.cache_creation_tokens),
            "output_tokens": int(resp.output_tokens),
            "truncated_before_turn": truncated_before_turn,
            "frames": frames,
        }
    )
    _publish(
        event_bus,
        "turn_completed",
        {
            "slot": slot,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "game_id": game_id,
            "level_id": level_id,
            "turn_idx": call_idx,
            "action_label": action_label,
            "result_summary": result_summary,
            "input_tokens": int(resp.input_tokens),
            "output_tokens": int(resp.output_tokens),
            "cache_read_tokens": int(resp.cache_read_tokens),
            "cache_creation_tokens": int(resp.cache_creation_tokens),
            "total_input_tokens": lvl_in_tok,
            "total_output_tokens": lvl_out_tok,
            "duration_ms": turn_dur_ms,
            "steps": level_steps,
            "tool_calls": used_reflections,
            "chances_used": 1,
        },
    )


def run_v2_episode(
    *,
    batch_id: str,
    game_id: str,
    puzzles: Sequence[PuzzleSpec],
    ref_steps_by_level: dict[int, int],
    llm_client: Any,
    adapter_factory: Callable[[PuzzleSpec], V2EnvAdapter],
    data_dir: Path | str,
    model_name: str,
    thinking: str,
    llm_type: str,
    sink: V2PersistenceSink | None = None,
    event_bus: EventBus | None = None,
    stop_event: threading.Event | None = None,
    seed: int = 0,
    slot: int = 0,
    level_indices: Sequence[int] | None = None,
    weight_sum: int = V2_OFFICIAL_WEIGHT_SUM,
    is_subset: bool = False,
    suite_manifest_hash: str = "",
    game_file_hash: str = "",
    resume_checkpoint: EpisodeCheckpoint | None = None,
    run_id: str | None = None,
) -> EpisodeResult:
    """Run one game's ordered levels (typically L1 -> L2 -> L3) with stateless reflections."""
    if not puzzles:
        raise ValueError(f"No puzzles supplied for game_id={game_id!r}.")

    indices = list(level_indices) if level_indices is not None else list(range(1, len(puzzles) + 1))
    if len(indices) != len(puzzles):
        raise ValueError("level_indices length must match puzzles length.")

    data_root = Path(data_dir)
    logs_dir = data_root / "logs"
    replays_dir = data_root / "replays"
    logs_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    resolved_run_id = run_id or f"v2_{uuid.uuid4().hex}"
    levels_total = len(puzzles) if is_subset else max(indices)

    effective_checkpoint = resume_checkpoint
    if resume_checkpoint is not None:
        ckpt_mh = str(getattr(resume_checkpoint, "suite_manifest_hash", "") or "")
        ckpt_gh = str(getattr(resume_checkpoint, "game_file_hash", "") or "")
        if ckpt_mh and suite_manifest_hash and ckpt_mh != suite_manifest_hash:
            raise ValueError(
                f"Cannot resume {game_id!r}: suite_manifest_hash mismatch "
                f"({ckpt_mh[:12]} != {suite_manifest_hash[:12]})."
            )
        if ckpt_gh and game_file_hash and ckpt_gh != game_file_hash:
            raise ValueError(
                f"Cannot resume {game_id!r}: game_file_hash mismatch "
                f"({ckpt_gh[:12]} != {game_file_hash[:12]})."
            )
        planned = list(getattr(resume_checkpoint, "planned_level_indices", ()) or ())
        ckpt_subset = bool(getattr(resume_checkpoint, "is_subset", False))
        done_indices = [int(item["level_index"]) for item in resume_checkpoint.completed_levels]
        expected_prefix = indices[: len(done_indices)]
        valid_prefix = (
            done_indices == expected_prefix
            and ckpt_subset == is_subset
            and (not planned or planned == indices)
            and len(done_indices) <= len(indices)
        )
        if valid_prefix:
            start_level_index = int(resume_checkpoint.next_level_index)
            rule_store = RuleStore.from_dict(resume_checkpoint.rule_store)
            used_reflections = int(resume_checkpoint.used_reflections)
            completed_levels = [dict(item) for item in resume_checkpoint.completed_levels]
        else:
            # Restart cleanly on a fresh run_id when checkpoint came from a different
            # subset/plan so orphaned level_attempts and stale checkpoint JSON cannot leak
            # onto the promoted run.
            resolved_run_id = f"v2_{uuid.uuid4().hex}"
            effective_checkpoint = None
            start_level_index = indices[0]
            rule_store = RuleStore()
            used_reflections = 0
            completed_levels = []
    else:
        start_level_index = indices[0]
        rule_store = RuleStore()
        used_reflections = 0
        completed_levels = []

    episode = EpisodeResult(
        run_id=resolved_run_id,
        batch_id=batch_id,
        game_id=game_id,
        seed=seed,
        model=model_name,
        thinking=thinking,
        llm_type=llm_type,
        rules_version=V2_RULES_VERSION,
        suite_manifest_hash=suite_manifest_hash,
        stop_reason="game_won",
        is_complete=False,
        total_count=len(puzzles),
        reflection_calls=used_reflections,
        checkpoint=effective_checkpoint,
    )
    if sink is not None:
        sink.on_episode_start(episode)

    stop_reason: V2StopReason = "game_won"
    episode_error: str | None = None
    attempts: list[V2LevelAttemptRecord] = []
    latest_checkpoint = effective_checkpoint
    pending_notices: list[str] = []

    failed_attempt_tokens = _TokenTotals()
    failed_attempt_steps = 0
    failed_attempt_duration = 0
    failed_attempt_truncated = 0

    for pos, (level_index, puzzle) in enumerate(zip(indices, puzzles)):
        if level_index < start_level_index:
            continue
        if stop_event is not None and stop_event.is_set():
            stop_reason = "interrupted"
            break
        if used_reflections >= V2_MAX_REFLECTIONS_PER_EPISODE:
            stop_reason = "call_budget"
            break

        ref_steps = int(ref_steps_by_level[level_index])
        attempt_id = f"v2_{uuid.uuid4().hex}"
        raw_log_path = logs_dir / f"{attempt_id}.jsonl"
        replay_path = replays_dir / f"{attempt_id}.json"

        adapter = adapter_factory(puzzle)
        action_schemas = adapter.action_schemas()
        obs_window = ObservationWindow(max_items=20)
        action_usage = ActionUsageSummary()
        trial_memory = TrialMemory(max_items=5)

        initial_snapshot = copy.deepcopy(adapter.snapshot(reveal_secret=False))
        initial_ascii = adapter.render_neutral_state()
        initial_rich = _render_rich_str(adapter.render_neutral_rich())

        started_at = _utc_now_iso()
        lvl_start_mono = time.monotonic()
        level_deadline_mono = (
            lvl_start_mono + float(V2_LEVEL_WALL_CLOCK_CAP)
            if V2_LEVEL_WALL_CLOCK_CAP is not None and V2_LEVEL_WALL_CLOCK_CAP > 0
            else None
        )
        _publish(
            event_bus,
            "level_started",
            {
                "batch_id": batch_id,
                "slot": slot,
                "run_id": resolved_run_id,
                "attempt_id": attempt_id,
                "game_id": game_id,
                "level_id": puzzle.id,
                "tier": puzzle.tier,
                "puzzle_hash": puzzle.puzzle_hash,
                "model": model_name,
                "thinking": thinking,
                "max_steps": V2_MAX_STEPS_PER_LEVEL,
                "max_tool_calls": V2_MAX_REFLECTIONS_PER_EPISODE,
                "max_chances": 1,
                "max_duration_sec": int(V2_LEVEL_WALL_CLOCK_CAP or 0),
                "level_index": level_index,
                "levels_total": levels_total,
                "snapshot": initial_snapshot,
                "ascii": initial_ascii,
                "rich_markup": initial_rich,
            },
        )

        level_steps = 0
        level_call_idx = 0
        reset_count = 0
        consecutive_invalid = 0
        level_passed = False
        level_stop: V2StopReason | None = None
        level_error: str | None = None

        lvl_in_tok = 0
        lvl_out_tok = 0
        lvl_cache_read = 0
        lvl_cache_creation = 0

        replay_turns: list[dict[str, Any]] = []
        reflection_records: list[ReflectionRecord] = []
        notices = list(pending_notices)
        pending_notices = []

        with RawTrajectoryWriter(raw_log_path) as traj:
            while True:
                if stop_event is not None and stop_event.is_set():
                    level_stop = "interrupted"
                    break
                if level_deadline_mono is not None and time.monotonic() >= level_deadline_mono:
                    level_stop = "level_timeout"
                    break
                if used_reflections >= V2_MAX_REFLECTIONS_PER_EPISODE:
                    level_stop = "call_budget"
                    break
                if level_steps >= V2_MAX_STEPS_PER_LEVEL:
                    level_stop = "level_budget"
                    break

                messages = build_reflection_messages(
                    game_id=game_id,
                    level_index=level_index,
                    levels_total=levels_total,
                    level_steps=level_steps,
                    max_steps=V2_MAX_STEPS_PER_LEVEL,
                    used_reflections=used_reflections,
                    max_reflections=V2_MAX_REFLECTIONS_PER_EPISODE,
                    action_schemas=action_schemas,
                    state_text=adapter.render_neutral_state(),
                    observation_window=obs_window,
                    action_usage=action_usage,
                    trial_memory=trial_memory,
                    rule_store=rule_store,
                    notices=notices,
                )
                turn_notices = list(notices)
                notices = []

                level_call_idx += 1
                used_reflections += 1
                t_start_ms = max(0, int((time.monotonic() - lvl_start_mono) * 1000))

                _publish(
                    event_bus,
                    "turn_started",
                    {
                        "slot": slot,
                        "run_id": resolved_run_id,
                        "attempt_id": attempt_id,
                        "game_id": game_id,
                        "level_id": puzzle.id,
                        "turn_idx": level_call_idx,
                        "chances_used": 1,
                        "steps_in_chance": level_steps,
                        "total_steps": level_steps,
                        "tool_calls_used": used_reflections,
                        "remaining_calls": max(0, V2_MAX_REFLECTIONS_PER_EPISODE - used_reflections),
                        "remaining_steps": max(0, V2_MAX_STEPS_PER_LEVEL - level_steps),
                        "query_preview": messages[1]["content"][:240],
                    },
                )

                def _on_token(delta: str) -> None:
                    _publish(
                        event_bus,
                        "token_delta",
                        {"slot": slot, "run_id": resolved_run_id, "delta": delta},
                    )

                def _on_token_counts(in_t: int, out_t: int) -> None:
                    _publish(
                        event_bus,
                        "token_counts",
                        {
                            "slot": slot,
                            "run_id": resolved_run_id,
                            "input_tokens": lvl_in_tok + in_t,
                            "output_tokens": lvl_out_tok + out_t,
                            "turn_input_tokens": in_t,
                            "turn_output_tokens": out_t,
                        },
                    )

                try:
                    resp = llm_client.chat(
                        messages,
                        tools=None,
                        max_tokens=V2_MAX_OUTPUT_TOKENS,
                        on_token=_on_token,
                        on_token_counts=_on_token_counts,
                        deadline_mono=level_deadline_mono,
                        stop_event=stop_event,
                        session_id=f"{resolved_run_id}:{level_index}",
                    )
                except RunCancelledError as exc:
                    level_stop = "interrupted"
                    level_error = str(exc)
                    break
                except DeadlineExceededError as exc:
                    level_stop = "level_timeout"
                    level_error = str(exc)
                    break
                except Exception as exc:
                    level_stop = "api_error"
                    level_error = str(exc)
                    break

                t_llm_end_ms = max(t_start_ms, int((time.monotonic() - lvl_start_mono) * 1000))
                lvl_in_tok += int(resp.input_tokens)
                lvl_out_tok += int(resp.output_tokens)
                lvl_cache_read += int(resp.cache_read_tokens)
                lvl_cache_creation += int(resp.cache_creation_tokens)

                if resp.stop_reason == "max_tokens":
                    consecutive_invalid += 1
                    notices.append(TRUNCATED_NOTICE)
                    _publish(
                        event_bus,
                        "turn_truncated",
                        {"slot": slot, "run_id": resolved_run_id, "total_truncated_turns": consecutive_invalid},
                    )
                    _record_reflection_turn(
                        reflection_records=reflection_records,
                        replay_turns=replay_turns,
                        traj=traj,
                        messages=messages,
                        resp=resp,
                        traj_metadata={"level_index": level_index, "truncated": True, "notices": turn_notices},
                        call_idx=level_call_idx,
                        meta="",
                        added_rules=[],
                        deleted_rules=[],
                        rules_after=rule_store.to_dicts(),
                        plan_actions=[],
                        turn_notices=[TRUNCATED_NOTICE],
                        steps_executed=0,
                        t_start_ms=t_start_ms,
                        t_llm_end_ms=t_llm_end_ms,
                        t_end_ms=t_llm_end_ms,
                        action_label="truncated",
                        tool_calls=[],
                        result_summary=TRUNCATED_NOTICE,
                        truncated_before_turn=True,
                        frames=[copy.deepcopy(adapter.snapshot(reveal_secret=False))],
                        event_bus=event_bus,
                        slot=slot,
                        run_id=resolved_run_id,
                        attempt_id=attempt_id,
                        game_id=game_id,
                        level_id=puzzle.id,
                        lvl_in_tok=lvl_in_tok,
                        lvl_out_tok=lvl_out_tok,
                        level_steps=level_steps,
                        used_reflections=used_reflections,
                    )
                    if consecutive_invalid >= V2_MAX_CONSECUTIVE_INVALID:
                        level_stop = "invalid_reply_limit"
                        break
                    continue

                parsed = parse_reflection_reply(resp.text)
                deleted_ids, added_texts, rule_notices = rule_store.apply_edits(
                    parsed.deletes, parsed.adds, level_index=level_index
                )
                round_notices = [*parsed.notices, *rule_notices]
                plan_dicts = [{"action": a.action, "args": dict(a.args)} for a in parsed.plan]

                turn_frames: list[dict[str, Any]] = []
                action_labels: list[str] = []
                feedback_summaries: list[str] = []
                turn_tool_records: list[dict[str, Any]] = []
                steps_executed = 0

                if not parsed.has_valid_plan:
                    consecutive_invalid += 1
                    notices.extend(round_notices)
                    turn_frames.append(copy.deepcopy(adapter.snapshot(reveal_secret=False)))
                else:
                    remaining = max(0, V2_MAX_STEPS_PER_LEVEL - level_steps)
                    exec_res = adapter.execute_plan(parsed.plan, remaining)
                    round_notices.extend(exec_res.notices)
                    steps_executed = int(exec_res.steps_consumed)
                    level_steps += steps_executed

                    for step_idx, step in enumerate(exec_res.steps, start=1):
                        obs_window.record(
                            action=step.action,
                            args=step.args,
                            state_changed=step.state_changed,
                            feedback=step.feedback,
                            auto_reset=step.auto_reset,
                            noop_reset=step.noop_reset,
                            valid=step.valid,
                        )
                        action_usage.record(step.action, state_changed=step.state_changed)
                        if step.action == "reset" or step.auto_reset:
                            reset_count += 1
                            trial_memory.record(action=step.action, summary=step.feedback)
                        elif not step.valid or "REJECTED" in step.feedback:
                            trial_memory.record(action=step.action, summary=step.feedback)

                        post_snap = copy.deepcopy(adapter.snapshot(reveal_secret=False))
                        step_frames = (
                            [copy.deepcopy(f) for f in step.frames]
                            if step.frames
                            else [post_snap]
                        )
                        turn_frames.extend(step_frames)
                        label = step.action_label or step.action
                        action_labels.append(label)
                        feedback_summaries.append(step.feedback[:120])
                        turn_tool_records.append(
                            {
                                "id": f"v2_{level_call_idx}_{step_idx}",
                                "name": step.action,
                                "input": copy.deepcopy(step.args),
                                "executed": True,
                                "valid": step.valid,
                                "steps_delta": max(1, int(step.steps_delta)),
                                "chance_reset": step.auto_reset,
                                "terminal": "solved" if step.solved else None,
                                "result": step.feedback,
                            }
                        )
                        _publish(
                            event_bus,
                            "frame_emitted",
                            {
                                "slot": slot,
                                "run_id": resolved_run_id,
                                "attempt_id": attempt_id,
                                "game_id": game_id,
                                "level_id": puzzle.id,
                                "turn_idx": level_call_idx,
                                "tool_name": step.action,
                                "action_label": label,
                                "valid": step.valid,
                                "steps_delta": max(1, int(step.steps_delta)),
                                "steps_in_chance": level_steps,
                                "total_steps": level_steps,
                                "tool_calls_used": used_reflections,
                                "chances_used": 1,
                                "chance_reset": step.auto_reset,
                                "frames": step_frames,
                                "snapshot": post_snap,
                                "ascii": adapter.render_neutral_state(),
                                "rich_markup": _render_rich_str(adapter.render_neutral_rich()),
                                "feedback_preview": step.feedback[:400],
                            },
                        )

                    if exec_res.steps:
                        consecutive_invalid = 0
                    else:
                        consecutive_invalid += 1
                    notices.extend(round_notices)

                    if exec_res.solved:
                        level_passed = True

                t_end_ms = max(t_llm_end_ms, int((time.monotonic() - lvl_start_mono) * 1000))
                action_summary = ", ".join(action_labels) if action_labels else "invalid_reply"
                result_summary = " | ".join(s for s in feedback_summaries if s) or "; ".join(round_notices)
                _record_reflection_turn(
                    reflection_records=reflection_records,
                    replay_turns=replay_turns,
                    traj=traj,
                    messages=messages,
                    resp=resp,
                    traj_metadata={
                        "level_index": level_index,
                        "meta": parsed.meta,
                        "added_rules": added_texts,
                        "deleted_rules": deleted_ids,
                        "plan_actions": plan_dicts,
                        "atomic_steps": turn_tool_records,
                        "steps_executed": steps_executed,
                        "notices": round_notices,
                    },
                    call_idx=level_call_idx,
                    meta=parsed.meta,
                    added_rules=added_texts,
                    deleted_rules=deleted_ids,
                    rules_after=rule_store.to_dicts(),
                    plan_actions=plan_dicts,
                    turn_notices=round_notices,
                    steps_executed=steps_executed,
                    t_start_ms=t_start_ms,
                    t_llm_end_ms=t_llm_end_ms,
                    t_end_ms=t_end_ms,
                    action_label=action_summary,
                    tool_calls=turn_tool_records,
                    result_summary=result_summary,
                    truncated_before_turn=False,
                    frames=turn_frames or [copy.deepcopy(adapter.snapshot(reveal_secret=False))],
                    event_bus=event_bus,
                    slot=slot,
                    run_id=resolved_run_id,
                    attempt_id=attempt_id,
                    game_id=game_id,
                    level_id=puzzle.id,
                    lvl_in_tok=lvl_in_tok,
                    lvl_out_tok=lvl_out_tok,
                    level_steps=level_steps,
                    used_reflections=used_reflections,
                )

                if level_passed:
                    break
                if level_deadline_mono is not None and time.monotonic() >= level_deadline_mono:
                    level_stop = "level_timeout"
                    break
                if consecutive_invalid >= V2_MAX_CONSECUTIVE_INVALID:
                    level_stop = "invalid_reply_limit"
                    break
                if level_steps >= V2_MAX_STEPS_PER_LEVEL:
                    level_stop = "level_budget"
                    break
                if used_reflections >= V2_MAX_REFLECTIONS_PER_EPISODE:
                    level_stop = "call_budget"
                    break

        finished_at = _utc_now_iso()
        lvl_duration_ms = max(0, int((time.monotonic() - lvl_start_mono) * 1000))
        terminal_reason = (
            TerminalReason.SOLVED
            if level_passed
            else V2_STOP_TO_TERMINAL[level_stop or "level_budget"]
        )
        oae_eff = compute_oae_level_score(ref_steps, max(1, level_steps), level_passed)
        prior_outcomes = _outcome_tuples_from_completed(completed_levels)
        prev_score = compute_oae_game_score(prior_outcomes, weight_sum=weight_sum)
        curr_score = compute_oae_game_score(
            [*prior_outcomes, (level_index, oae_eff, level_passed)],
            weight_sum=weight_sum,
        )
        score_delta = round(curr_score - prev_score, 4)

        final_snapshot = copy.deepcopy(adapter.snapshot(reveal_secret=True))
        secret_truth = adapter.public_secret_truth()
        lvl_truncated_turns = sum(1 for t in replay_turns if t.get("truncated_before_turn"))
        replay_data: dict[str, Any] = {
            "schema_version": 1,
            "benchmark_version": 2,
            "attempt_id": attempt_id,
            "run_id": resolved_run_id,
            "game_id": game_id,
            "level_id": puzzle.id,
            "level_index": level_index,
            "tier": puzzle.tier,
            "puzzle_hash": puzzle.puzzle_hash,
            "model": model_name,
            "thinking": thinking,
            "passed": level_passed,
            "score": score_delta,
            "terminal": terminal_reason.value,
            "steps": level_steps,
            "ref_steps": ref_steps,
            "oae_efficiency": oae_eff,
            "tool_calls": level_call_idx,
            "reflection_calls": level_call_idx,
            "reset_count": reset_count,
            "chances_used": 1,
            "input_tokens": lvl_in_tok,
            "cache_read_tokens": lvl_cache_read,
            "cache_creation_tokens": lvl_cache_creation,
            "output_tokens": lvl_out_tok,
            "duration_ms": lvl_duration_ms,
            "truncated_turns": lvl_truncated_turns,
            "started_at": started_at,
            "finished_at": finished_at,
            "initial_snapshot": initial_snapshot,
            "final_snapshot": final_snapshot,
            "secret_truth": secret_truth,
            "extra_metrics": {
                "ref_steps": ref_steps,
                "oae_efficiency": oae_eff,
                "reflection_calls": level_call_idx,
                "reset_count": reset_count,
            },
            "turns": replay_turns,
            "reflections": [asdict(r) for r in reflection_records],
        }
        write_replay_atomic(replays_dir, attempt_id, replay_data)

        attempt_record = V2LevelAttemptRecord(
            attempt_id=attempt_id,
            run_id=resolved_run_id,
            game_id=game_id,
            level_id=puzzle.id,
            level_index=level_index,
            puzzle_hash=puzzle.puzzle_hash,
            tier=puzzle.tier,
            passed=level_passed,
            score_delta=score_delta,
            oae_efficiency=oae_eff,
            ref_steps=ref_steps,
            steps=level_steps,
            reflection_calls=level_call_idx,
            reset_count=reset_count,
            terminal=terminal_reason,
            duration_ms=lvl_duration_ms,
            input_tokens=lvl_in_tok,
            output_tokens=lvl_out_tok,
            cache_read_tokens=lvl_cache_read,
            cache_creation_tokens=lvl_cache_creation,
            replay_path=f"replays/{attempt_id}.json",
            log_path=f"logs/{attempt_id}.jsonl",
            error_message=level_error,
            truncated_turns=lvl_truncated_turns,
            started_at=started_at,
            finished_at=finished_at,
        )
        attempts.append(attempt_record)
        if level_passed:
            completed_levels.append(
                {
                    "level_index": level_index,
                    "level_id": puzzle.id,
                    "oae_efficiency": oae_eff,
                    "solved": True,
                    "score_delta": score_delta,
                    "steps": level_steps,
                    "ref_steps": ref_steps,
                    "reflection_calls": level_call_idx,
                    "reset_count": reset_count,
                    "duration_ms": lvl_duration_ms,
                    "input_tokens": lvl_in_tok,
                    "output_tokens": lvl_out_tok,
                    "cache_read_tokens": lvl_cache_read,
                    "cache_creation_tokens": lvl_cache_creation,
                    "truncated_turns": lvl_truncated_turns,
                }
            )
            has_next = pos + 1 < len(puzzles)
            next_idx = indices[pos + 1] if has_next else level_index + 1
            if has_next:
                rule_store.carry_over()
                pending_notices.append(
                    f"Advanced to level {next_idx}/{levels_total}. Carried over {len(rule_store.rules)} rule(s)."
                )
            latest_checkpoint = EpisodeCheckpoint(
                next_level_index=next_idx,
                rule_store=rule_store.to_dict(),
                used_reflections=used_reflections,
                completed_levels=[dict(item) for item in completed_levels],
                planned_level_indices=list(indices),
                is_subset=is_subset,
                suite_manifest_hash=suite_manifest_hash,
                game_file_hash=game_file_hash,
            )
            if sink is not None:
                sink.on_level_attempt_finished(
                    resolved_run_id, attempt_record, checkpoint=latest_checkpoint
                )
        else:
            if sink is not None:
                sink.on_level_attempt_finished(resolved_run_id, attempt_record)

        _publish(
            event_bus,
            "level_finished",
            {
                "batch_id": batch_id,
                "slot": slot,
                "run_id": resolved_run_id,
                "attempt_id": attempt_id,
                "game_id": game_id,
                "level_id": puzzle.id,
                "tier": puzzle.tier,
                "puzzle_hash": puzzle.puzzle_hash,
                "model": model_name,
                "thinking": thinking,
                "passed": level_passed,
                "score": score_delta,
                "terminal": terminal_reason.value,
                "steps": level_steps,
                "tool_calls": level_call_idx,
                "chances_used": 1,
                "input_tokens": lvl_in_tok,
                "cache_read_tokens": lvl_cache_read,
                "cache_creation_tokens": lvl_cache_creation,
                "output_tokens": lvl_out_tok,
                "duration_ms": lvl_duration_ms,
                "truncated_turns": replay_data["truncated_turns"],
                "snapshot": final_snapshot,
            },
        )

        if not level_passed:
            stop_reason = level_stop or "level_budget"
            episode_error = level_error
            failed_attempt_steps = level_steps
            failed_attempt_duration = lvl_duration_ms
            failed_attempt_tokens = _TokenTotals(
                input_tokens=lvl_in_tok,
                output_tokens=lvl_out_tok,
                cache_read_tokens=lvl_cache_read,
                cache_creation_tokens=lvl_cache_creation,
            )
            failed_attempt_truncated = 1 if lvl_truncated_turns > 0 else 0
            break

    final_oae = compute_oae_game_score(
        _outcome_tuples_from_completed(completed_levels),
        weight_sum=weight_sum,
    )
    is_complete = (not is_subset) and (stop_reason in V2_COMPLETE_STOP_REASONS)
    truncated_levels = sum(
        1 for item in completed_levels if int(item.get("truncated_turns", 0) or 0) > 0
    ) + failed_attempt_truncated
    result = EpisodeResult(
        run_id=resolved_run_id,
        batch_id=batch_id,
        game_id=game_id,
        seed=seed,
        model=model_name,
        thinking=thinking,
        llm_type=llm_type,
        rules_version=V2_RULES_VERSION,
        suite_manifest_hash=suite_manifest_hash,
        stop_reason=stop_reason,
        is_complete=is_complete,
        oae_score=final_oae,
        passed_count=sum(1 for item in completed_levels if item.get("solved")),
        total_count=len(puzzles),
        total_steps=_sum_completed(completed_levels, "steps") + failed_attempt_steps,
        reflection_calls=used_reflections,
        duration_ms=_sum_completed(completed_levels, "duration_ms") + failed_attempt_duration,
        input_tokens=_sum_completed(completed_levels, "input_tokens") + failed_attempt_tokens.input_tokens,
        output_tokens=_sum_completed(completed_levels, "output_tokens") + failed_attempt_tokens.output_tokens,
        cache_read_tokens=_sum_completed(completed_levels, "cache_read_tokens") + failed_attempt_tokens.cache_read_tokens,
        cache_creation_tokens=_sum_completed(completed_levels, "cache_creation_tokens") + failed_attempt_tokens.cache_creation_tokens,
        truncated_levels=truncated_levels,
        attempts=attempts,
        checkpoint=latest_checkpoint,
        error_message=episode_error,
    )
    if sink is not None:
        sink.on_episode_finished(result)
    return result


@dataclass
class V2EpisodeTask:
    """Single ``(model, thinking, llm_type, game_id, seed)`` task unit for ``run_v2_batch``."""

    game_id: str
    puzzles: Sequence[PuzzleSpec]
    ref_steps_by_level: dict[int, int]
    model_name: str
    thinking: str
    llm_type: str
    seed: int = 0
    level_indices: Sequence[int] | None = None
    weight_sum: int = V2_OFFICIAL_WEIGHT_SUM
    is_subset: bool = False
    suite_manifest_hash: str = ""
    game_file_hash: str = ""
    resume_checkpoint: EpisodeCheckpoint | None = None
    run_id: str | None = None
    model_cfg: Any | None = None


class _LockedPersistenceSink:
    """Serializes concurrent worker callbacks into a shared ``V2PersistenceSink``.

    Limit: wraps every sink call in one global mutex so arbitrary custom/test sinks
    remain thread-safe; BenchmarkDB already serializes writes via its dedicated writer
    thread, so replace this with per-sink locking or remove if high-throughput custom
    sinks ever contend on callback I/O.
    """

    def __init__(self, inner: V2PersistenceSink) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    def on_episode_start(self, episode: EpisodeResult) -> None:
        with self._lock:
            self._inner.on_episode_start(episode)

    def on_level_attempt_finished(
        self,
        run_id: str,
        attempt: V2LevelAttemptRecord,
        *,
        checkpoint: EpisodeCheckpoint | None = None,
    ) -> None:
        with self._lock:
            self._inner.on_level_attempt_finished(
                run_id, attempt, checkpoint=checkpoint
            )

    def on_episode_checkpoint(self, run_id: str, checkpoint: EpisodeCheckpoint) -> None:
        with self._lock:
            self._inner.on_episode_checkpoint(run_id, checkpoint)

    def on_episode_finished(self, episode: EpisodeResult) -> None:
        with self._lock:
            self._inner.on_episode_finished(episode)


def run_v2_batch(
    tasks: Sequence[V2EpisodeTask],
    *,
    batch_id: str,
    data_dir: Path | str,
    adapter_factory: Callable[[PuzzleSpec], V2EnvAdapter],
    llm_client_factory: Callable[[V2EpisodeTask], Any],
    concurrency: int = 1,
    sink: V2PersistenceSink | None = None,
    event_bus: EventBus | None = None,
    stop_event: threading.Event | None = None,
) -> list[EpisodeResult]:
    """Execute multiple v2 episodes concurrently, returning results in task order."""
    if not tasks:
        return []

    max_workers = max(1, int(concurrency))
    locked_sink: V2PersistenceSink | None = _LockedPersistenceSink(sink) if sink is not None else None
    slots: queue.Queue[int] = queue.Queue()
    for s in range(max_workers):
        slots.put(s)

    _publish(
        event_bus,
        "batch_started",
        {
            "batch_id": batch_id,
            "benchmark_version": 2,
            "total_tasks": len(tasks),
            "concurrency": max_workers,
        },
    )

    def _run_one(task: V2EpisodeTask) -> EpisodeResult:
        if stop_event is not None and stop_event.is_set():
            return EpisodeResult(
                run_id=task.run_id or f"v2_{uuid.uuid4().hex}",
                batch_id=batch_id,
                game_id=task.game_id,
                seed=task.seed,
                model=task.model_name,
                thinking=task.thinking,
                llm_type=task.llm_type,
                rules_version=V2_RULES_VERSION,
                suite_manifest_hash=task.suite_manifest_hash,
                stop_reason="interrupted",
                is_complete=False,
                total_count=len(task.puzzles),
                checkpoint=task.resume_checkpoint,
            )
        slot_id = slots.get()
        try:
            _publish(
                event_bus,
                "slot_assigned",
                {
                    "slot": slot_id,
                    "model": task.model_name,
                    "thinking": task.thinking,
                    "llm_type": task.llm_type,
                },
            )
            _publish(
                event_bus,
                "model_started",
                {
                    "slot": slot_id,
                    "model": task.model_name,
                    "thinking": task.thinking,
                    "llm_type": task.llm_type,
                    "games": [task.game_id],
                    "total_levels": len(task.puzzles),
                    "max_weighted_score": 100.0,
                },
            )
            client = llm_client_factory(task)
            ep = run_v2_episode(
                batch_id=batch_id,
                game_id=task.game_id,
                puzzles=task.puzzles,
                ref_steps_by_level=task.ref_steps_by_level,
                llm_client=client,
                adapter_factory=adapter_factory,
                data_dir=data_dir,
                model_name=task.model_name,
                thinking=task.thinking,
                llm_type=task.llm_type,
                sink=locked_sink,
                event_bus=event_bus,
                stop_event=stop_event,
                seed=task.seed,
                slot=slot_id,
                level_indices=task.level_indices,
                weight_sum=task.weight_sum,
                is_subset=task.is_subset,
                suite_manifest_hash=task.suite_manifest_hash,
                game_file_hash=task.game_file_hash,
                resume_checkpoint=task.resume_checkpoint,
                run_id=task.run_id,
            )
            _publish(
                event_bus,
                "model_finished",
                {
                    "slot": slot_id,
                    "model": ep.model,
                    "thinking": ep.thinking,
                    "llm_type": ep.llm_type,
                    "status": "complete" if ep.is_complete else ep.stop_reason,
                    "passed_count": ep.passed_count,
                    "total_count": ep.total_count,
                    "completed_count": len(ep.attempts),
                    "weighted_score": ep.oae_score,
                    "max_weighted_score": 100.0,
                    "total_input_tokens": ep.input_tokens,
                    "cache_read_tokens": ep.cache_read_tokens,
                    "cache_creation_tokens": ep.cache_creation_tokens,
                    "total_output_tokens": ep.output_tokens,
                    "total_duration_ms": ep.duration_ms,
                    "total_steps": ep.total_steps,
                },
            )
            return ep
        finally:
            slots.put(slot_id)

    results: list[EpisodeResult] = []
    batch_error: str | None = None
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_run_one, tasks))
    except BaseException as exc:
        batch_error = str(exc)
        raise
    finally:
        interrupted = (stop_event is not None and stop_event.is_set()) or any(
            r.stop_reason == "interrupted" for r in results
        )
        errored = (batch_error is not None) or any(r.stop_reason == "api_error" for r in results)
        status = "interrupted" if interrupted else ("failed" if errored else "complete")
        payload: dict[str, Any] = {
            "batch_id": batch_id,
            "benchmark_version": 2,
            "total_tasks": len(tasks),
            "status": status,
            "interrupted": interrupted,
        }
        if batch_error is not None:
            payload["error"] = batch_error
        _publish(event_bus, "batch_finished", payload)
    return results
