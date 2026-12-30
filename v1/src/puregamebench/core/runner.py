"""Unified single-level game execution loop with 512K context management and atomic persistence."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from puregamebench.core.context import ContextManager, ContextOverflowError
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import (
    ChatResponse,
    ContextLengthError,
    DeadlineExceededError,
    LLMClient,
    RunCancelledError,
    format_api_error,
)
from puregamebench.core.protocol import (
    GamePlugin,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    Tier,
    compute_level_score,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import write_replay_atomic
from puregamebench.storage.trajectory import RawTrajectoryWriter

logger = logging.getLogger(__name__)

_TERMINAL_PRIORITY: dict[TerminalReason, int] = {
    TerminalReason.SOLVED: 0,
    TerminalReason.DEADLOCK: 1,
    TerminalReason.FAILED_FINAL_ATTEMPT: 1,
    TerminalReason.OUT_OF_STEPS: 2,
    TerminalReason.OUT_OF_CHANCES: 3,
    TerminalReason.OUT_OF_CALLS: 4,
}


@dataclass
class LevelAttemptResult:
    """Normalized execution summary and persistence metadata for one level attempt."""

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
    replay_path: Path | None = None
    raw_log_path: Path | None = None
    secret_truth: dict[str, Any] | None = None


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _terminal_priority(reason: TerminalReason) -> int:
    return _TERMINAL_PRIORITY.get(reason, 2)


def _resolve_relpath(
    target: Path, default_subdir: str, data_dir: Path | None
) -> str:
    if data_dir is not None:
        try:
            return target.relative_to(data_dir).as_posix()
        except ValueError:
            pass
    if target.parent.name == default_subdir:
        return f"{default_subdir}/{target.name}"
    return target.name


def _render_rich_str(renderable: Any) -> str:
    if isinstance(renderable, str):
        return renderable
    markup = getattr(renderable, "markup", None)
    if isinstance(markup, str):
        return markup
    from rich.console import Console

    console = Console(force_terminal=True, width=120, record=True)
    with console.capture() as capture:
        console.print(renderable, end="")
    return capture.get()


def _message_preview(msg: dict[str, Any], maxlen: int = 400) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text") or item.get("content") or ""
                if txt:
                    parts.append(str(txt))
        text = " ".join(parts)
    else:
        text = str(content or "")
    text = text.replace("\n", " ").strip()
    if len(text) > maxlen:
        return text[: maxlen - 3] + "..."
    return text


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


def _build_assistant_msg(resp: ChatResponse, *, for_tool_calls: bool) -> dict[str, Any]:
    """Build assistant turn message for conversation history without passing reasoning back.

    Full raw responses (including native thinking/reasoning blocks) remain in
    ``resp.raw_assistant_message`` and are recorded in local JSONL audit logs.
    """
    if for_tool_calls:
        blocks: list[dict[str, Any]] = []
        if resp.text:
            blocks.append({"type": "text", "text": resp.text})
        for tc in resp.tool_calls:
            block: dict[str, Any] = {
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.input,
            }
            if isinstance(tc.extra_content, dict) and tc.extra_content:
                block["extra_content"] = copy.deepcopy(tc.extra_content)
            blocks.append(block)
        return {"role": "assistant", "content": blocks}
    return {"role": "assistant", "content": resp.text or "(no tool call)"}


def _check_pre_turn_abort(
    *,
    deadline_mono: float,
    stop_event: threading.Event | None,
    tool_calls_used: int,
    chances_used: int,
    limits: LevelLimits,
) -> TerminalReason | None:
    if stop_event is not None and stop_event.is_set():
        return TerminalReason.INTERRUPTED
    if time.monotonic() >= deadline_mono:
        return TerminalReason.OUT_OF_TIME
    if tool_calls_used >= limits.max_tool_calls:
        return TerminalReason.OUT_OF_CALLS
    if chances_used > limits.max_chances:
        return TerminalReason.OUT_OF_CHANCES
    if limits.max_steps <= 0:
        return TerminalReason.OUT_OF_STEPS
    return None


_MAX_TRANSIENT_RETRIES = 2
_TRANSIENT_BACKOFF_SECS = (2.0, 5.0)
_TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
_TRANSIENT_CLASS_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "PoolTimeout",
        "ProtocolError",
    }
)


def _format_error_cause(exc: BaseException) -> str:
    """Return the root causal exception description if distinct from ``exc``."""
    cur: BaseException | None = exc
    leaf: BaseException | None = None
    seen: set[int] = set()
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        nxt = cur.__cause__ or cur.__context__
        if nxt is not None and nxt is not cur:
            leaf = nxt
            cur = nxt
        else:
            break
    if leaf is None:
        return ""
    return f"{type(leaf).__name__}: {leaf}"


_TRANSIENT_ERROR_CODES = frozenset(
    {
        "overloaded_error",
        "rate_limit_error",
        "rate_limit_exceeded",
        "too_many_requests",
        "server_error",
        "internal_server_error",
        "api_error",
        "service_unavailable",
        "timeout",
        "unavailable",
        "resource_exhausted",
        "deadline_exceeded",
        "internal",
    }
)


def _has_transient_error_code(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.strip().lower() in _TRANSIENT_ERROR_CODES:
        return True
    body = getattr(exc, "body", None)
    items = body if isinstance(body, list) else ([body] if isinstance(body, dict) else [])
    for item in items:
        if not isinstance(item, dict):
            continue
        err_obj = item.get("error") if isinstance(item.get("error"), dict) else item
        for key in ("type", "code", "status"):
            val = err_obj.get(key)
            if isinstance(val, str) and val.strip().lower() in _TRANSIENT_ERROR_CODES:
                return True
    return False


def _is_transient_stream_error(exc: BaseException) -> bool:
    """Return True for retryable network/SSE drops or transient 429/5xx/in-stream errors."""
    cur: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(5):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, (DeadlineExceededError, RunCancelledError, ContextLengthError)):
            return False
        if _has_transient_error_code(cur):
            return True
        status = getattr(cur, "status_code", None)
        if isinstance(status, int):
            return status in _TRANSIENT_STATUS_CODES
        if isinstance(cur, (ConnectionError, TimeoutError)):
            return True
        if type(cur).__name__ in _TRANSIENT_CLASS_NAMES:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _sleep_interruptible(seconds: float, stop_event: threading.Event | None) -> bool:
    """Sleep up to ``seconds``; return True if interrupted by ``stop_event``."""
    if seconds <= 0:
        return bool(stop_event is not None and stop_event.is_set())
    if stop_event is not None:
        return stop_event.wait(seconds)
    time.sleep(seconds)
    return False


def _chat_supports_session_id(client: Any) -> bool:
    """Return True when ``client.chat`` accepts a ``session_id`` keyword argument."""
    if isinstance(client, LLMClient):
        return True
    try:
        params = inspect.signature(client.chat).parameters
    except (TypeError, ValueError):
        return False
    return "session_id" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _call_llm_with_context_retry(
    *,
    client: LLMClient,
    ctx: ContextManager,
    tools: list[dict[str, Any]],
    traj: RawTrajectoryWriter,
    event_bus: EventBus,
    slot: int,
    run_id: str,
    attempt_id: str,
    game_id: str,
    level_id: str,
    turn_idx: int,
    base_input_tokens: int,
    base_output_tokens: int,
    deadline_mono: float,
    stop_event: threading.Event | None,
) -> tuple[
    ChatResponse | None,
    list[dict[str, Any]],
    TerminalReason | None,
    int,
    int,
    int,
    int,
]:
    """Run one LLM call with proactive/reactive 512K context shrinking and transient retry."""
    truncated_this_turn = 0
    transient_retries = 0
    retry_overhead_ms = 0
    failed_in = 0
    failed_out = 0
    stream_in = 0
    stream_out = 0

    while True:
        if stop_event is not None and stop_event.is_set():
            return None, [], TerminalReason.INTERRUPTED, truncated_this_turn, stream_in, stream_out, retry_overhead_ms
        if time.monotonic() >= deadline_mono:
            return None, [], TerminalReason.OUT_OF_TIME, truncated_this_turn, stream_in, stream_out, retry_overhead_ms

        try:
            messages, newly_truncated = ctx.build_messages()
        except ContextOverflowError as exc:
            traj.log_event(
                "context_overflow",
                {
                    "turn": turn_idx,
                    "error": str(exc),
                    "total_truncated_turns": ctx.total_truncated_turns,
                },
            )
            return None, [], TerminalReason.CONTEXT_OVERFLOW, truncated_this_turn, stream_in, stream_out, retry_overhead_ms

        if newly_truncated > 0:
            truncated_this_turn += newly_truncated
            traj.log_truncation(
                newly_truncated,
                ctx.total_truncated_turns,
                reason="context_limit",
            )
            event_bus.publish(
                "turn_truncated",
                {
                    "slot": slot,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "game_id": game_id,
                    "level_id": level_id,
                    "turn_idx": turn_idx,
                    "newly_truncated": newly_truncated,
                    "total_truncated_turns": ctx.total_truncated_turns,
                    "reason": "context_limit",
                },
            )

        stream_in = 0
        stream_out = 0
        call_start_mono = time.monotonic()
        last_chunk_mono = call_start_mono
        stream_chunks = 0
        partial_chars = 0
        partial_excerpt_parts: list[str] = []
        partial_excerpt_len = 0
        _max_partial_excerpt = 2000

        def _partial_diag() -> dict[str, Any]:
            now_mono = time.monotonic()
            return {
                "elapsed_ms": max(0, int((now_mono - call_start_mono) * 1000)),
                "idle_since_last_chunk_ms": max(0, int((now_mono - last_chunk_mono) * 1000)),
                "stream_chunks": stream_chunks,
                "partial_chars": partial_chars,
                "partial_excerpt": "".join(partial_excerpt_parts),
            }

        def _on_token(tok: str) -> None:
            nonlocal last_chunk_mono, stream_chunks, partial_chars, partial_excerpt_len
            if tok:
                last_chunk_mono = time.monotonic()
                stream_chunks += 1
                partial_chars += len(tok)
                if partial_excerpt_len < _max_partial_excerpt:
                    take = tok[: _max_partial_excerpt - partial_excerpt_len]
                    partial_excerpt_parts.append(take)
                    partial_excerpt_len += len(take)
                event_bus.publish(
                    "token_delta",
                    {
                        "slot": slot,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "turn_idx": turn_idx,
                        "delta": tok,
                    },
                )

        def _on_token_counts(in_tok: int, out_tok: int) -> None:
            nonlocal stream_in, stream_out
            stream_in = max(stream_in, int(in_tok or 0))
            stream_out = max(stream_out, int(out_tok or 0))
            event_bus.publish(
                "token_counts",
                {
                    "slot": slot,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "turn_idx": turn_idx,
                    "input_tokens": base_input_tokens + stream_in,
                    "output_tokens": base_output_tokens + stream_out,
                    "turn_input_tokens": stream_in,
                    "turn_output_tokens": stream_out,
                },
            )

        try:
            chat_kwargs: dict[str, Any] = {
                "on_token": _on_token,
                "on_token_counts": _on_token_counts,
                "deadline_mono": deadline_mono,
                "stop_event": stop_event,
            }
            if _chat_supports_session_id(client):
                chat_kwargs["session_id"] = attempt_id
            resp = client.chat(messages, tools, **chat_kwargs)
            return resp, messages, None, truncated_this_turn, failed_in, failed_out, retry_overhead_ms
        except ContextLengthError as exc:
            try:
                shrunk = ctx.force_shrink_on_api_error()
            except ContextOverflowError:
                traj.log_event(
                    "context_overflow",
                    {
                        "turn": turn_idx,
                        "error": str(exc),
                        "total_truncated_turns": ctx.total_truncated_turns,
                    },
                )
                return (
                    None,
                    messages,
                    TerminalReason.CONTEXT_OVERFLOW,
                    truncated_this_turn,
                    stream_in,
                    stream_out,
                    retry_overhead_ms,
                )
            truncated_this_turn += shrunk
            traj.log_truncation(
                shrunk,
                ctx.total_truncated_turns,
                reason="api_context_length_error",
            )
            event_bus.publish(
                "turn_truncated",
                {
                    "slot": slot,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "game_id": game_id,
                    "level_id": level_id,
                    "turn_idx": turn_idx,
                    "newly_truncated": shrunk,
                    "total_truncated_turns": ctx.total_truncated_turns,
                    "reason": "api_context_length_error",
                },
            )
        except DeadlineExceededError:
            traj.log_event(
                "deadline_exceeded",
                {
                    "turn": turn_idx,
                    "partial_input_tokens": stream_in,
                    "partial_output_tokens": stream_out,
                    **_partial_diag(),
                },
            )
            return None, messages, TerminalReason.OUT_OF_TIME, truncated_this_turn, stream_in, stream_out, retry_overhead_ms
        except RunCancelledError:
            traj.log_event(
                "run_cancelled",
                {
                    "turn": turn_idx,
                    "partial_input_tokens": stream_in,
                    "partial_output_tokens": stream_out,
                    **_partial_diag(),
                },
            )
            return None, messages, TerminalReason.INTERRUPTED, truncated_this_turn, stream_in, stream_out, retry_overhead_ms
        except Exception as exc:
            err_type = type(exc).__name__
            err_text = format_api_error(exc)
            err_cause = _format_error_cause(exc)
            cause_suffix = f" ({err_cause})" if err_cause else ""
            if _is_transient_stream_error(exc) and transient_retries < _MAX_TRANSIENT_RETRIES:
                wait_s = _TRANSIENT_BACKOFF_SECS[
                    min(transient_retries, len(_TRANSIENT_BACKOFF_SECS) - 1)
                ]
                remaining_s = deadline_mono - time.monotonic()
                if (stop_event is None or not stop_event.is_set()) and remaining_s > wait_s + 1.0:
                    transient_retries += 1
                    logger.warning(
                        "Transient LLM error for %s (%s) [retry %d/%d in %.1fs]: %s: %s%s",
                        level_id,
                        game_id,
                        transient_retries,
                        _MAX_TRANSIENT_RETRIES,
                        wait_s,
                        err_type,
                        err_text,
                        cause_suffix,
                    )
                    traj.log_event(
                        "api_retry",
                        {
                            "turn": turn_idx,
                            "retry": transient_retries,
                            "max_retries": _MAX_TRANSIENT_RETRIES,
                            "backoff_sec": wait_s,
                            "error_type": err_type,
                            "error": err_text,
                            "error_cause": err_cause,
                            "partial_input_tokens": stream_in,
                            "partial_output_tokens": stream_out,
                            **_partial_diag(),
                        },
                    )
                    if _sleep_interruptible(wait_s, stop_event):
                        retry_overhead_ms += max(
                            0, int((time.monotonic() - call_start_mono) * 1000)
                        )
                        return (
                            None,
                            messages,
                            TerminalReason.INTERRUPTED,
                            truncated_this_turn,
                            failed_in + stream_in,
                            failed_out + stream_out,
                            retry_overhead_ms,
                        )
                    retry_overhead_ms += max(
                        0, int((time.monotonic() - call_start_mono) * 1000)
                    )
                    failed_in += stream_in
                    failed_out += stream_out
                    continue

            logger.warning(
                "LLM call failed for %s (%s): %s: %s%s",
                level_id,
                game_id,
                err_type,
                err_text,
                cause_suffix,
            )
            traj.log_event(
                "api_error",
                {
                    "turn": turn_idx,
                    "error_type": err_type,
                    "error": err_text,
                    "error_cause": err_cause,
                    "retries_attempted": transient_retries,
                    "partial_input_tokens": stream_in,
                    "partial_output_tokens": stream_out,
                    **_partial_diag(),
                },
            )
            return (
                None,
                messages,
                TerminalReason.API_ERROR,
                truncated_this_turn,
                failed_in + stream_in,
                failed_out + stream_out,
                retry_overhead_ms,
            )


def run_level(
    plugin: GamePlugin,
    puzzle: PuzzleSpec,
    client: LLMClient,
    limits: LevelLimits,
    event_bus: EventBus,
    slot: int,
    run_id: str,
    logs_dir: Path,
    replays_dir: Path,
    db: BenchmarkDB,
    stop_event: threading.Event | None = None,
    *,
    batch_id: str | None = None,
    level_index: int = 1,
    levels_total: int = 1,
    attempt_id: str | None = None,
    data_dir: Path | None = None,
) -> LevelAttemptResult:
    """Execute one puzzle attempt end-to-end and persist replay before DB commit."""
    attempt_id = attempt_id or str(uuid.uuid4())
    started_at = _utc_now_iso()
    start_mono = time.monotonic()
    deadline_mono = start_mono + float(limits.max_duration_sec)

    logs_path = Path(logs_dir)
    replays_path = Path(replays_dir)
    data_root = Path(data_dir) if data_dir is not None else None
    raw_log_path = logs_path / f"{attempt_id}.jsonl"
    replay_path = replays_path / f"{attempt_id}.json"

    instance = plugin.create_instance(puzzle)
    system_prompt = instance.system_prompt()
    initial_msg = instance.initial_message()
    tools = instance.tools()
    fixed_initial = instance.fixed_initial_context()

    cfg = getattr(client, "config", None)
    model_name = getattr(cfg, "llm_model", "") or ""
    thinking = getattr(cfg, "thinking", "max") or "max"
    model_max_context = getattr(cfg, "max_context_tokens", None)
    output_reserve = getattr(cfg, "max_output_tokens", None) or 0

    ctx = ContextManager(
        system_prompt=system_prompt,
        initial_user_msg=initial_msg,
        tools=tools,
        fixed_initial=fixed_initial,
        model_max_context=model_max_context,
        output_reserve=output_reserve,
    )

    initial_snapshot = copy.deepcopy(instance.snapshot(reveal_secret=False))
    initial_ascii = instance.render_ascii()
    initial_rich = _render_rich_str(instance.render_rich())

    event_bus.publish(
        "level_started",
        {
            "batch_id": batch_id,
            "slot": slot,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "game_id": puzzle.game_id,
            "level_id": puzzle.id,
            "tier": puzzle.tier,
            "puzzle_hash": puzzle.puzzle_hash,
            "model": model_name,
            "thinking": thinking,
            "max_steps": limits.max_steps,
            "max_tool_calls": limits.max_tool_calls,
            "max_chances": limits.max_chances,
            "max_duration_sec": limits.max_duration_sec,
            "level_index": level_index,
            "levels_total": levels_total,
            "snapshot": initial_snapshot,
            "ascii": initial_ascii,
            "rich_markup": initial_rich,
        },
    )

    chances_used = 1
    steps_in_chance = 0
    total_steps = 0
    tool_calls_used = 0
    consecutive_empty = 0
    turn_idx = 0
    terminal: TerminalReason | None = None

    total_input_tokens = 0
    total_cache_read_tokens = 0
    total_cache_creation_tokens = 0
    total_output_tokens = 0
    total_retry_overhead_ms = 0
    extra_metrics: dict[str, Any] = {}
    replay_turns: list[dict[str, Any]] = []
    last_user_preview = _message_preview({"role": "user", "content": initial_msg})

    with RawTrajectoryWriter(raw_log_path) as traj:
        while terminal is None:
            pre_terminal = _check_pre_turn_abort(
                deadline_mono=deadline_mono,
                stop_event=stop_event,
                tool_calls_used=tool_calls_used,
                chances_used=chances_used,
                limits=limits,
            )
            if pre_terminal is not None:
                terminal = pre_terminal
                break

            turn_idx += 1
            t_start_ms = max(0, int((time.monotonic() - start_mono) * 1000))
            event_bus.publish(
                "turn_started",
                {
                    "slot": slot,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "game_id": puzzle.game_id,
                    "level_id": puzzle.id,
                    "turn_idx": turn_idx,
                    "chances_used": chances_used,
                    "steps_in_chance": steps_in_chance,
                    "total_steps": total_steps,
                    "tool_calls_used": tool_calls_used,
                    "remaining_calls": max(0, limits.max_tool_calls - tool_calls_used),
                    "remaining_steps": max(0, limits.max_steps - steps_in_chance),
                    "query_preview": last_user_preview,
                },
            )

            (
                resp,
                sent_messages,
                call_terminal,
                truncated_this_turn,
                partial_in,
                partial_out,
                turn_retry_overhead_ms,
            ) = (
                _call_llm_with_context_retry(
                    client=client,
                    ctx=ctx,
                    tools=tools,
                    traj=traj,
                    event_bus=event_bus,
                    slot=slot,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    game_id=puzzle.game_id,
                    level_id=puzzle.id,
                    turn_idx=turn_idx,
                    base_input_tokens=total_input_tokens,
                    base_output_tokens=total_output_tokens,
                    deadline_mono=deadline_mono,
                    stop_event=stop_event,
                )
            )
            total_retry_overhead_ms += turn_retry_overhead_ms

            if call_terminal is not None or resp is None:
                total_input_tokens += partial_in
                total_output_tokens += partial_out
                terminal = call_terminal or TerminalReason.API_ERROR
                break

            t_llm_end_ms = max(t_start_ms, int((time.monotonic() - start_mono) * 1000))
            traj.log_turn(
                sent_messages,
                tools,
                resp,
                turn_idx=turn_idx,
                truncated_turns=truncated_this_turn,
            )

            total_input_tokens += partial_in + resp.input_tokens
            total_output_tokens += partial_out + resp.output_tokens
            total_cache_read_tokens += resp.cache_read_tokens
            total_cache_creation_tokens += resp.cache_creation_tokens

            # Check abort immediately after LLM response arrives
            if stop_event is not None and stop_event.is_set():
                terminal = TerminalReason.INTERRUPTED
                break
            if time.monotonic() >= deadline_mono:
                terminal = TerminalReason.OUT_OF_TIME
                break

            if not resp.tool_calls:
                consecutive_empty += 1
                assistant_msg = _build_assistant_msg(resp, for_tool_calls=False)
                t_end_ms = max(t_llm_end_ms, int((time.monotonic() - start_mono) * 1000))
                action_label = f"[{resp.stop_reason or 'end_turn'}]"
                summary = (
                    "Empty response limit reached."
                    if consecutive_empty >= limits.max_empty_retries
                    else "No tool call received."
                )
                replay_turns.append(
                    {
                        "turn_idx": turn_idx,
                        "t_start_ms": t_start_ms,
                        "t_llm_end_ms": t_llm_end_ms,
                        "t_end_ms": t_end_ms,
                        "action_label": action_label,
                        "tool_calls": [],
                        "result_summary": summary,
                        "assistant_text_excerpt": resp.text,
                        "reasoning_excerpt": resp.reasoning_excerpt,
                        "input_tokens": resp.input_tokens,
                        "cache_read_tokens": resp.cache_read_tokens,
                        "cache_creation_tokens": resp.cache_creation_tokens,
                        "output_tokens": resp.output_tokens,
                        "truncated_before_turn": truncated_this_turn,
                        "frames": [],
                    }
                )
                event_bus.publish(
                    "turn_completed",
                    {
                        "slot": slot,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "game_id": puzzle.game_id,
                        "level_id": puzzle.id,
                        "turn_idx": turn_idx,
                        "action_label": action_label,
                        "result_summary": summary,
                        "input_tokens": resp.input_tokens,
                        "output_tokens": resp.output_tokens,
                        "cache_read_tokens": resp.cache_read_tokens,
                        "cache_creation_tokens": resp.cache_creation_tokens,
                        "total_input_tokens": total_input_tokens,
                        "total_output_tokens": total_output_tokens,
                        "duration_ms": max(0, t_end_ms - t_start_ms),
                        "steps": total_steps,
                        "tool_calls": tool_calls_used,
                        "chances_used": chances_used,
                    },
                )
                if consecutive_empty >= limits.max_empty_retries:
                    terminal = TerminalReason.EMPTY_RESPONSE_LIMIT
                    break
                nudge_msg = {
                    "role": "user",
                    "content": (
                        "No tool was called and the puzzle is not solved yet. "
                        "Please call one of the provided tools to continue."
                    ),
                }
                ctx.append_turn(
                    assistant_msg,
                    nudge_msg,
                    reported_input_tokens=resp.input_tokens,
                )
                last_user_preview = _message_preview(nudge_msg)
                continue

            consecutive_empty = 0
            assistant_msg = _build_assistant_msg(resp, for_tool_calls=True)
            tool_results: list[dict[str, Any]] = []
            turn_tool_records: list[dict[str, Any]] = []
            turn_frames: list[dict[str, Any]] = []
            action_labels: list[str] = []
            feedback_summaries: list[str] = []

            for tc in resp.tool_calls:
                if terminal is not None:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": "Attempt has ended.",
                        }
                    )
                    turn_tool_records.append(
                        {
                            "id": tc.id,
                            "name": tc.name,
                            "input": copy.deepcopy(tc.input),
                            "executed": False,
                            "result": "Attempt has ended.",
                        }
                    )
                    continue

                tool_calls_used += 1
                remaining_steps = max(0, limits.max_steps - steps_in_chance)
                remaining_calls = max(0, limits.max_tool_calls - tool_calls_used)
                budget = StepBudget(
                    remaining_steps=remaining_steps,
                    remaining_calls=remaining_calls,
                    max_batch_size=limits.max_batch_size,
                )
                args = tc.input if isinstance(tc.input, dict) else {}
                outcome = instance.apply_tool_call(tc.name, args, budget)

                if outcome.extra_metrics:
                    extra_metrics.update(outcome.extra_metrics)

                delta = max(0, int(outcome.steps_delta))
                steps_in_chance += delta
                total_steps += delta

                candidates: list[TerminalReason] = []
                if outcome.terminal is not None:
                    candidates.append(outcome.terminal)
                if outcome.chance_reset:
                    steps_in_chance = 0
                    chances_used += 1
                    if chances_used > limits.max_chances:
                        candidates.append(TerminalReason.OUT_OF_CHANCES)
                else:
                    if steps_in_chance >= limits.max_steps:
                        candidates.append(TerminalReason.OUT_OF_STEPS)
                if tool_calls_used >= limits.max_tool_calls:
                    candidates.append(TerminalReason.OUT_OF_CALLS)
                if candidates:
                    terminal = min(candidates, key=_terminal_priority)

                post_snapshot = copy.deepcopy(instance.snapshot(reveal_secret=False))
                post_ascii = instance.render_ascii()
                post_rich = _render_rich_str(instance.render_rich())
                outcome_frames = (
                    [copy.deepcopy(f) for f in outcome.frames]
                    if outcome.frames
                    else [copy.deepcopy(post_snapshot)]
                )
                label = outcome.action_label or _format_action_label(tc.name, args)
                action_labels.append(label)
                feedback_summaries.append(_summarize_feedback(outcome.feedback))
                turn_frames.extend(outcome_frames)

                event_bus.publish(
                    "frame_emitted",
                    {
                        "slot": slot,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "game_id": puzzle.game_id,
                        "level_id": puzzle.id,
                        "turn_idx": turn_idx,
                        "tool_name": tc.name,
                        "action_label": label,
                        "valid": outcome.valid,
                        "steps_delta": delta,
                        "steps_in_chance": steps_in_chance,
                        "total_steps": total_steps,
                        "tool_calls_used": tool_calls_used,
                        "chances_used": chances_used,
                        "chance_reset": outcome.chance_reset,
                        "frames": outcome_frames,
                        "snapshot": post_snapshot,
                        "ascii": post_ascii,
                        "rich_markup": post_rich,
                        "feedback_preview": outcome.feedback[:400],
                    },
                )

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.id,
                        "content": outcome.feedback,
                    }
                )
                turn_tool_records.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "input": copy.deepcopy(args),
                        "executed": True,
                        "valid": outcome.valid,
                        "steps_delta": delta,
                        "chance_reset": outcome.chance_reset,
                        "terminal": outcome.terminal.value if outcome.terminal is not None else None,
                        "result": outcome.feedback,
                    }
                )

            tool_result_msg = {"role": "user", "content": tool_results}
            ctx.append_turn(
                assistant_msg,
                tool_result_msg,
                reported_input_tokens=resp.input_tokens,
            )
            last_user_preview = _message_preview(tool_result_msg)

            t_end_ms = max(t_llm_end_ms, int((time.monotonic() - start_mono) * 1000))
            turn_action_label = ", ".join(action_labels) if action_labels else "tool_call"
            turn_summary = " | ".join(s for s in feedback_summaries if s)
            replay_turns.append(
                {
                    "turn_idx": turn_idx,
                    "t_start_ms": t_start_ms,
                    "t_llm_end_ms": t_llm_end_ms,
                    "t_end_ms": t_end_ms,
                    "action_label": turn_action_label,
                    "tool_calls": turn_tool_records,
                    "result_summary": turn_summary,
                    "assistant_text_excerpt": resp.text,
                    "reasoning_excerpt": resp.reasoning_excerpt,
                    "input_tokens": resp.input_tokens,
                    "cache_read_tokens": resp.cache_read_tokens,
                    "cache_creation_tokens": resp.cache_creation_tokens,
                    "output_tokens": resp.output_tokens,
                    "truncated_before_turn": truncated_this_turn,
                    "frames": turn_frames,
                }
            )
            event_bus.publish(
                "turn_completed",
                {
                    "slot": slot,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "game_id": puzzle.game_id,
                    "level_id": puzzle.id,
                    "turn_idx": turn_idx,
                    "action_label": turn_action_label,
                    "result_summary": turn_summary,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "cache_read_tokens": resp.cache_read_tokens,
                    "cache_creation_tokens": resp.cache_creation_tokens,
                    "total_input_tokens": total_input_tokens,
                    "total_output_tokens": total_output_tokens,
                    "duration_ms": max(0, t_end_ms - t_start_ms),
                    "steps": total_steps,
                    "tool_calls": tool_calls_used,
                    "chances_used": chances_used,
                },
            )

    assert terminal is not None
    duration_ms = max(0, int((time.monotonic() - start_mono) * 1000))
    effective_duration_ms = max(0, duration_ms - total_retry_overhead_ms)
    finished_at = _utc_now_iso()
    passed = terminal == TerminalReason.SOLVED
    score, base_score, speed_bonus, speed_factor = compute_level_score(
        puzzle.tier,
        passed,
        effective_duration_ms,
        max_duration_sec=limits.max_duration_sec,
    )
    extra_metrics["base_score"] = base_score
    extra_metrics["speed_bonus"] = speed_bonus
    extra_metrics["speed_factor"] = speed_factor
    extra_metrics["effective_duration_ms"] = effective_duration_ms
    extra_metrics["api_retry_overhead_ms"] = total_retry_overhead_ms
    final_chances = (
        min(chances_used, limits.max_chances)
        if limits.max_chances > 0
        else chances_used
    )

    secret_truth = instance.public_secret_truth()
    final_snapshot = copy.deepcopy(instance.snapshot(reveal_secret=True))
    replay_relpath = _resolve_relpath(replay_path, "replays", data_root)
    raw_log_relpath = _resolve_relpath(raw_log_path, "logs", data_root)

    replay_data: dict[str, Any] = {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "run_id": run_id,
        "game_id": puzzle.game_id,
        "level_id": puzzle.id,
        "tier": puzzle.tier,
        "puzzle_hash": puzzle.puzzle_hash,
        "model": model_name,
        "thinking": thinking,
        "passed": passed,
        "score": score,
        "terminal": terminal.value,
        "steps": total_steps,
        "tool_calls": tool_calls_used,
        "chances_used": final_chances,
        "input_tokens": total_input_tokens,
        "cache_read_tokens": total_cache_read_tokens,
        "cache_creation_tokens": total_cache_creation_tokens,
        "output_tokens": total_output_tokens,
        "duration_ms": duration_ms,
        "truncated_turns": ctx.total_truncated_turns,
        "started_at": started_at,
        "finished_at": finished_at,
        "initial_snapshot": initial_snapshot,
        "final_snapshot": final_snapshot,
        "secret_truth": secret_truth,
        "extra_metrics": extra_metrics,
        "turns": replay_turns,
    }

    # Critical persistence boundary: replay MUST be atomically written before SQLite commit.
    write_replay_atomic(replays_path, attempt_id, replay_data)

    db.record_attempt(
        attempt_id,
        run_id=run_id,
        game_id=puzzle.game_id,
        level_id=puzzle.id,
        puzzle_hash=puzzle.puzzle_hash,
        tier=puzzle.tier,
        passed=passed,
        score=score,
        terminal=terminal.value,
        steps=total_steps,
        tool_calls=tool_calls_used,
        chances_used=final_chances,
        input_tokens=total_input_tokens,
        cache_read_tokens=total_cache_read_tokens,
        cache_creation_tokens=total_cache_creation_tokens,
        output_tokens=total_output_tokens,
        duration_ms=duration_ms,
        truncated_turns=ctx.total_truncated_turns,
        replay_relpath=replay_relpath,
        raw_log_relpath=raw_log_relpath,
        extra_metrics=extra_metrics or None,
        started_at=started_at,
        finished_at=finished_at,
    )

    event_bus.publish(
        "level_finished",
        {
            "batch_id": batch_id,
            "slot": slot,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "game_id": puzzle.game_id,
            "level_id": puzzle.id,
            "tier": puzzle.tier,
            "puzzle_hash": puzzle.puzzle_hash,
            "model": model_name,
            "thinking": thinking,
            "passed": passed,
            "score": score,
            "terminal": terminal.value,
            "steps": total_steps,
            "tool_calls": tool_calls_used,
            "chances_used": final_chances,
            "input_tokens": total_input_tokens,
            "cache_read_tokens": total_cache_read_tokens,
            "cache_creation_tokens": total_cache_creation_tokens,
            "output_tokens": total_output_tokens,
            "duration_ms": duration_ms,
            "truncated_turns": ctx.total_truncated_turns,
            "replay_relpath": replay_relpath,
            "raw_log_relpath": raw_log_relpath,
            "secret_truth": secret_truth,
            "snapshot": final_snapshot,
            "extra_metrics": extra_metrics,
        },
    )

    return LevelAttemptResult(
        attempt_id=attempt_id,
        run_id=run_id,
        game_id=puzzle.game_id,
        level_id=puzzle.id,
        puzzle_hash=puzzle.puzzle_hash,
        tier=puzzle.tier,
        passed=passed,
        score=score,
        terminal=terminal,
        steps=total_steps,
        tool_calls=tool_calls_used,
        chances_used=final_chances,
        input_tokens=total_input_tokens,
        cache_read_tokens=total_cache_read_tokens,
        cache_creation_tokens=total_cache_creation_tokens,
        output_tokens=total_output_tokens,
        duration_ms=duration_ms,
        truncated_turns=ctx.total_truncated_turns,
        replay_relpath=replay_relpath,
        raw_log_relpath=raw_log_relpath,
        extra_metrics=extra_metrics,
        started_at=started_at,
        finished_at=finished_at,
        replay_path=replay_path,
        raw_log_path=raw_log_path,
        secret_truth=secret_truth,
    )
