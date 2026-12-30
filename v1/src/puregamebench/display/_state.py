"""Shared thread-safe live batch/slot state tracker for display consumers."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import threading
from typing import Any

_MAX_STREAM_CHARS = 4000
_MAX_RECENT_ACTIONS = 5
_MAX_RECENT_FRAMES = 32


@dataclass
class SlotState:
    """Live execution state for one display slot (0, 1, or 2)."""

    slot: int
    model: str = ""
    thinking: str = "none"
    llm_type: str = ""
    status: str = "idle"
    games: list[str] = field(default_factory=list)
    total_levels: int = 0
    completed_levels: int = 0
    passed_levels: int = 0
    weighted_score: float = 0.0
    max_weighted_score: float = 0.0
    model_input_tokens: int = 0
    model_cache_read_tokens: int = 0
    model_cache_creation_tokens: int = 0
    model_output_tokens: int = 0
    model_duration_ms: int = 0
    model_steps: int = 0

    # Active / most recent level state
    run_id: str = ""
    attempt_id: str = ""
    game_id: str = ""
    level_id: str = ""
    tier: str = ""
    puzzle_hash: str = ""
    level_index: int = 0
    levels_total: int = 0
    max_steps: int = 0
    max_tool_calls: int = 0
    max_chances: int = 0
    max_duration_sec: int = 0
    turn_idx: int = 0
    steps_in_chance: int = 0
    total_steps: int = 0
    tool_calls_used: int = 0
    chances_used: int = 0
    remaining_calls: int = 0
    remaining_steps: int = 0
    truncated_turns: int = 0
    level_input_tokens: int = 0
    level_output_tokens: int = 0
    turn_input_tokens: int = 0
    turn_output_tokens: int = 0
    query_preview: str = ""
    stream_text: str = ""
    last_action: str = ""
    last_feedback: str = ""
    actions: list[str] = field(default_factory=list)
    ascii: str = ""
    rich_markup: str = ""
    snapshot: dict[str, Any] | None = None
    recent_frames: list[dict[str, Any]] = field(default_factory=list)
    last_finished_level: dict[str, Any] | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize this slot for WebSocket state_sync payloads."""
        current_level: dict[str, Any] | None = None
        if self.level_id or self.snapshot is not None:
            current_level = {
                "run_id": self.run_id,
                "attempt_id": self.attempt_id,
                "game_id": self.game_id,
                "level_id": self.level_id,
                "tier": self.tier,
                "puzzle_hash": self.puzzle_hash,
                "level_index": self.level_index,
                "levels_total": self.levels_total,
                "max_steps": self.max_steps,
                "max_tool_calls": self.max_tool_calls,
                "max_chances": self.max_chances,
                "max_duration_sec": self.max_duration_sec,
                "turn_idx": self.turn_idx,
                "steps_in_chance": self.steps_in_chance,
                "total_steps": self.total_steps,
                "tool_calls_used": self.tool_calls_used,
                "chances_used": self.chances_used,
                "remaining_calls": self.remaining_calls,
                "remaining_steps": self.remaining_steps,
                "truncated_turns": self.truncated_turns,
                "input_tokens": self.level_input_tokens,
                "output_tokens": self.level_output_tokens,
                "turn_input_tokens": self.turn_input_tokens,
                "turn_output_tokens": self.turn_output_tokens,
                "query_preview": self.query_preview,
                "stream_text": self.stream_text,
                "last_action": self.last_action,
                "last_feedback": self.last_feedback,
                "actions": list(self.actions),
                "ascii": self.ascii,
                "snapshot": copy.deepcopy(self.snapshot),
                "recent_frames": copy.deepcopy(self.recent_frames),
            }
        return {
            "slot": self.slot,
            "model": self.model,
            "thinking": self.thinking,
            "llm_type": self.llm_type,
            "status": self.status,
            "games": list(self.games),
            "total_levels": self.total_levels,
            "completed_levels": self.completed_levels,
            "passed_levels": self.passed_levels,
            "weighted_score": self.weighted_score,
            "max_weighted_score": self.max_weighted_score,
            "model_input_tokens": self.model_input_tokens,
            "model_cache_read_tokens": self.model_cache_read_tokens,
            "model_cache_creation_tokens": self.model_cache_creation_tokens,
            "model_output_tokens": self.model_output_tokens,
            "model_duration_ms": self.model_duration_ms,
            "model_steps": self.model_steps,
            "current_level": current_level,
            "last_finished_level": copy.deepcopy(self.last_finished_level),
        }


class LiveStateTracker:
    """Thread-safe reducer turning EventBus events into batch and slot snapshots."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.batch: dict[str, Any] | None = None
        self.slots: dict[int, SlotState] = {}
        self.ranking: list[dict[str, Any]] = []
        self.last_seq: int = 0
        self.finished_event = threading.Event()

    def _get_slot_locked(self, slot_id: int) -> SlotState:
        state = self.slots.get(slot_id)
        if state is None:
            state = SlotState(slot=slot_id)
            self.slots[slot_id] = state
        return state

    def apply(self, event_type: str, payload: dict[str, Any], seq: int = 0) -> None:
        """Apply one EventBus event into the in-memory live state."""
        with self.lock:
            if seq > self.last_seq:
                self.last_seq = seq

            if event_type == "batch_started":
                self.batch = {
                    "batch_id": str(payload.get("batch_id") or ""),
                    "suite_type": str(payload.get("suite_type") or "official"),
                    "suite_id": str(payload.get("suite_id") or ""),
                    "suite_version": str(payload.get("suite_version") or ""),
                    "games": list(payload.get("games") or []),
                    "models": copy.deepcopy(list(payload.get("models") or [])),
                    "display_concurrency": int(payload.get("display_concurrency") or 1),
                    "resumed": bool(payload.get("resumed", False)),
                    "total_levels": int(payload.get("total_levels") or 0),
                    "status": "running",
                    "interrupted": False,
                    "common_level_keys": None,
                    "error": None,
                }
                self.ranking = []
                self.finished_event.clear()
                return

            if event_type == "batch_finished":
                if self.batch is None:
                    self.batch = {"batch_id": str(payload.get("batch_id") or "")}
                self.batch["status"] = str(payload.get("status") or "complete")
                self.batch["interrupted"] = bool(payload.get("interrupted", False))
                self.batch["common_level_keys"] = copy.deepcopy(
                    payload.get("common_level_keys")
                )
                self.batch["error"] = payload.get("error")
                self.ranking = copy.deepcopy(list(payload.get("ranking") or []))
                self.finished_event.set()
                return

            raw_slot = payload.get("slot")
            if raw_slot is None:
                return
            slot = self._get_slot_locked(int(raw_slot))

            if event_type == "slot_assigned":
                self.slots[slot.slot] = SlotState(
                    slot=slot.slot,
                    model=str(payload.get("model") or ""),
                    thinking=str(payload.get("thinking") or "none"),
                    llm_type=str(payload.get("llm_type") or ""),
                    status="running",
                )
                return

            if event_type == "model_started":
                slot.model = str(payload.get("model") or slot.model)
                slot.thinking = str(payload.get("thinking") or slot.thinking)
                slot.llm_type = str(payload.get("llm_type") or slot.llm_type)
                slot.games = list(payload.get("games") or slot.games)
                slot.total_levels = int(payload.get("total_levels") or slot.total_levels)
                if payload.get("passed_count") is not None:
                    slot.passed_levels = int(payload["passed_count"])
                if payload.get("completed_count") is not None:
                    slot.completed_levels = int(payload["completed_count"])
                if payload.get("weighted_score") is not None:
                    slot.weighted_score = float(payload["weighted_score"])
                if payload.get("max_weighted_score") is not None:
                    slot.max_weighted_score = float(payload["max_weighted_score"])
                if payload.get("total_input_tokens") is not None:
                    slot.model_input_tokens = int(payload["total_input_tokens"])
                if payload.get("cache_read_tokens") is not None:
                    slot.model_cache_read_tokens = int(payload["cache_read_tokens"])
                if payload.get("cache_creation_tokens") is not None:
                    slot.model_cache_creation_tokens = int(payload["cache_creation_tokens"])
                if payload.get("total_output_tokens") is not None:
                    slot.model_output_tokens = int(payload["total_output_tokens"])
                if payload.get("total_duration_ms") is not None:
                    slot.model_duration_ms = int(payload["total_duration_ms"])
                if payload.get("total_steps") is not None:
                    slot.model_steps = int(payload["total_steps"])
                slot.status = "running"
                return

            if event_type == "level_started":
                slot.model = str(payload.get("model") or slot.model)
                slot.thinking = str(payload.get("thinking") or slot.thinking)
                slot.run_id = str(payload.get("run_id") or "")
                slot.attempt_id = str(payload.get("attempt_id") or "")
                slot.game_id = str(payload.get("game_id") or "")
                slot.level_id = str(payload.get("level_id") or "")
                slot.tier = str(payload.get("tier") or "")
                slot.puzzle_hash = str(payload.get("puzzle_hash") or "")
                slot.level_index = int(payload.get("level_index") or 0)
                slot.levels_total = int(payload.get("levels_total") or 0)
                slot.max_steps = int(payload.get("max_steps") or 0)
                slot.max_tool_calls = int(payload.get("max_tool_calls") or 0)
                slot.max_chances = int(payload.get("max_chances") or 1)
                slot.max_duration_sec = int(payload.get("max_duration_sec") or 0)
                slot.turn_idx = 0
                slot.steps_in_chance = 0
                slot.total_steps = 0
                slot.tool_calls_used = 0
                slot.chances_used = 1
                slot.remaining_calls = slot.max_tool_calls
                slot.remaining_steps = slot.max_steps
                slot.truncated_turns = 0
                slot.level_input_tokens = 0
                slot.level_output_tokens = 0
                slot.turn_input_tokens = 0
                slot.turn_output_tokens = 0
                slot.query_preview = ""
                slot.stream_text = ""
                slot.last_action = ""
                slot.last_feedback = ""
                slot.actions = []
                slot.ascii = str(payload.get("ascii") or "")
                slot.rich_markup = str(payload.get("rich_markup") or "")
                snap = payload.get("snapshot")
                slot.snapshot = copy.deepcopy(snap) if isinstance(snap, dict) else None
                slot.recent_frames = []
                return

            if event_type == "turn_started":
                slot.turn_idx = int(payload.get("turn_idx") or slot.turn_idx)
                slot.chances_used = int(payload.get("chances_used") or slot.chances_used)
                slot.steps_in_chance = int(
                    payload.get("steps_in_chance") if payload.get("steps_in_chance") is not None else slot.steps_in_chance
                )
                slot.total_steps = int(
                    payload.get("total_steps") if payload.get("total_steps") is not None else slot.total_steps
                )
                slot.tool_calls_used = int(
                    payload.get("tool_calls_used") if payload.get("tool_calls_used") is not None else slot.tool_calls_used
                )
                slot.remaining_calls = int(
                    payload.get("remaining_calls") if payload.get("remaining_calls") is not None else slot.remaining_calls
                )
                slot.remaining_steps = int(
                    payload.get("remaining_steps") if payload.get("remaining_steps") is not None else slot.remaining_steps
                )
                slot.query_preview = str(payload.get("query_preview") or "")
                slot.stream_text = ""
                return

            if event_type == "token_delta":
                delta = str(payload.get("delta") or "")
                if delta:
                    combined = slot.stream_text + delta
                    if len(combined) > _MAX_STREAM_CHARS:
                        combined = combined[-_MAX_STREAM_CHARS:]
                    slot.stream_text = combined
                return

            if event_type == "token_counts":
                slot.level_input_tokens = int(
                    payload.get("input_tokens") if payload.get("input_tokens") is not None else slot.level_input_tokens
                )
                slot.level_output_tokens = int(
                    payload.get("output_tokens") if payload.get("output_tokens") is not None else slot.level_output_tokens
                )
                slot.turn_input_tokens = int(
                    payload.get("turn_input_tokens") if payload.get("turn_input_tokens") is not None else slot.turn_input_tokens
                )
                slot.turn_output_tokens = int(
                    payload.get("turn_output_tokens") if payload.get("turn_output_tokens") is not None else slot.turn_output_tokens
                )
                return

            if event_type == "turn_truncated":
                slot.truncated_turns = int(
                    payload.get("total_truncated_turns")
                    if payload.get("total_truncated_turns") is not None
                    else slot.truncated_turns
                )
                return

            if event_type == "frame_emitted":
                slot.steps_in_chance = int(
                    payload.get("steps_in_chance") if payload.get("steps_in_chance") is not None else slot.steps_in_chance
                )
                slot.total_steps = int(
                    payload.get("total_steps") if payload.get("total_steps") is not None else slot.total_steps
                )
                slot.tool_calls_used = int(
                    payload.get("tool_calls_used") if payload.get("tool_calls_used") is not None else slot.tool_calls_used
                )
                slot.chances_used = int(
                    payload.get("chances_used") if payload.get("chances_used") is not None else slot.chances_used
                )
                label = str(payload.get("action_label") or payload.get("tool_name") or "")
                if label:
                    tag = "ok" if payload.get("valid", True) else "invalid"
                    slot.last_action = label
                    slot.actions = (slot.actions + [f"{label} [{tag}]"])[-_MAX_RECENT_ACTIONS:]
                if payload.get("feedback_preview") is not None:
                    slot.last_feedback = str(payload.get("feedback_preview") or "")
                if payload.get("ascii") is not None:
                    slot.ascii = str(payload.get("ascii") or "")
                if payload.get("rich_markup") is not None:
                    slot.rich_markup = str(payload.get("rich_markup") or "")
                snap = payload.get("snapshot")
                if isinstance(snap, dict):
                    slot.snapshot = copy.deepcopy(snap)
                frames = payload.get("frames")
                if isinstance(frames, list) and frames:
                    slot.recent_frames = (
                        slot.recent_frames + [copy.deepcopy(f) for f in frames if isinstance(f, dict)]
                    )[-_MAX_RECENT_FRAMES:]
                return

            if event_type == "turn_completed":
                if payload.get("action_label"):
                    slot.last_action = str(payload["action_label"])
                if payload.get("result_summary") is not None:
                    slot.last_feedback = str(payload["result_summary"])
                slot.level_input_tokens = int(
                    payload.get("total_input_tokens")
                    if payload.get("total_input_tokens") is not None
                    else slot.level_input_tokens
                )
                slot.level_output_tokens = int(
                    payload.get("total_output_tokens")
                    if payload.get("total_output_tokens") is not None
                    else slot.level_output_tokens
                )
                slot.total_steps = int(
                    payload.get("steps") if payload.get("steps") is not None else slot.total_steps
                )
                slot.tool_calls_used = int(
                    payload.get("tool_calls") if payload.get("tool_calls") is not None else slot.tool_calls_used
                )
                slot.chances_used = int(
                    payload.get("chances_used") if payload.get("chances_used") is not None else slot.chances_used
                )
                return

            if event_type == "level_finished":
                passed = bool(payload.get("passed", False))
                slot.completed_levels += 1
                if passed:
                    slot.passed_levels += 1
                slot.weighted_score += float(payload.get("score") or 0.0)
                in_tok = int(payload.get("input_tokens") or 0)
                cr_tok = int(payload.get("cache_read_tokens") or 0)
                cc_tok = int(payload.get("cache_creation_tokens") or 0)
                out_tok = int(payload.get("output_tokens") or 0)
                dur_ms = int(payload.get("duration_ms") or 0)
                steps = int(payload.get("steps") or 0)

                slot.model_input_tokens += in_tok
                slot.model_cache_read_tokens += cr_tok
                slot.model_cache_creation_tokens += cc_tok
                slot.model_output_tokens += out_tok
                slot.model_duration_ms += dur_ms
                slot.model_steps += steps

                # Zero active level counters now rolled into model totals
                slot.level_input_tokens = 0
                slot.level_output_tokens = 0
                slot.turn_input_tokens = 0
                slot.turn_output_tokens = 0
                slot.truncated_turns = int(payload.get("truncated_turns") or slot.truncated_turns)
                snap = payload.get("snapshot")
                if isinstance(snap, dict):
                    slot.snapshot = copy.deepcopy(snap)
                slot.last_finished_level = {
                    "game_id": str(payload.get("game_id") or slot.game_id),
                    "level_id": str(payload.get("level_id") or slot.level_id),
                    "tier": str(payload.get("tier") or slot.tier),
                    "puzzle_hash": str(payload.get("puzzle_hash") or slot.puzzle_hash),
                    "passed": passed,
                    "score": float(payload.get("score") or 0.0),
                    "terminal": str(payload.get("terminal") or ""),
                    "steps": steps,
                    "duration_ms": dur_ms,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                }
                return

            if event_type == "model_finished":
                slot.status = str(payload.get("status") or "complete")
                if payload.get("passed_count") is not None:
                    slot.passed_levels = int(payload["passed_count"])
                if payload.get("completed_count") is not None:
                    slot.completed_levels = int(payload["completed_count"])
                if payload.get("weighted_score") is not None:
                    slot.weighted_score = float(payload["weighted_score"])
                if payload.get("max_weighted_score") is not None:
                    slot.max_weighted_score = float(payload["max_weighted_score"])
                if payload.get("total_input_tokens") is not None:
                    slot.model_input_tokens = int(payload["total_input_tokens"])
                if payload.get("cache_read_tokens") is not None:
                    slot.model_cache_read_tokens = int(payload["cache_read_tokens"])
                if payload.get("cache_creation_tokens") is not None:
                    slot.model_cache_creation_tokens = int(payload["cache_creation_tokens"])
                if payload.get("total_output_tokens") is not None:
                    slot.model_output_tokens = int(payload["total_output_tokens"])
                if payload.get("total_duration_ms") is not None:
                    slot.model_duration_ms = int(payload["total_duration_ms"])
                if payload.get("total_steps") is not None:
                    slot.model_steps = int(payload["total_steps"])
                slot.level_input_tokens = 0
                slot.level_output_tokens = 0

    def to_state_sync_payload(self) -> dict[str, Any]:
        """Return JSON-serializable state_sync payload snapshot."""
        with self.lock:
            return {
                "schema_version": 1,
                "batch": copy.deepcopy(self.batch),
                "slots": {
                    str(slot_id): slot.to_wire_dict()
                    for slot_id, slot in sorted(self.slots.items())
                },
                "ranking": copy.deepcopy(self.ranking),
            }

    def snapshot_slot(self, slot_id: int) -> dict[str, Any]:
        """Return a shallow wire snapshot for one slot, or {} if unassigned."""
        with self.lock:
            slot = self.slots.get(slot_id)
            return slot.to_wire_dict() if slot is not None else {}
