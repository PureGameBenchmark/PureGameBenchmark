"""512K turn-atomic multi-turn context manager."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from typing import Any

GLOBAL_MAX_CONTEXT_TOKENS = 512_000
SAFETY_MARGIN = 0.05
# Hysteresis: once truncation triggers, drop down to this fraction of the trigger threshold so the
# following turns do not re-truncate (and invalidate the prompt-cache prefix) every single turn.
TRUNCATE_TARGET_RATIO = 0.75
_PER_MESSAGE_OVERHEAD = 8


class ContextOverflowError(RuntimeError):
    """Raised when even the fixed head + latest turn cannot fit in the context window."""


@dataclass
class TurnRecord:
    """One atomic (assistant, tool_result/user) conversation turn."""

    turn_idx: int
    assistant_msg: dict[str, Any]
    tool_result_msg: dict[str, Any]
    est_tokens: int


def _estimate_json_tokens(obj: object, overhead: int = 0) -> int:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return math.ceil(len(raw) / 3.0) + overhead


def _estimate_message_tokens(msg: dict[str, Any]) -> int:
    return _estimate_json_tokens(msg, overhead=_PER_MESSAGE_OVERHEAD)


def _estimate_tools_tokens(tools: list[dict[str, Any]]) -> int:
    if not tools:
        return 0
    return _estimate_json_tokens(tools, overhead=_PER_MESSAGE_OVERHEAD)


def _format_truncation_notice(omitted_turns: int) -> str:
    return (
        f"[History Truncated: the earliest {omitted_turns} turn(s) were omitted "
        "because total input exceeded the context token limit.]"
    )


class ContextManager:
    """Manage multi-turn conversation history with turn-atomic truncation."""

    def __init__(
        self,
        system_prompt: str,
        initial_user_msg: str,
        tools: list[dict[str, Any]],
        fixed_initial: bool = True,
        model_max_context: int | None = None,
        output_reserve: int = 0,
    ) -> None:
        self._system_prompt = system_prompt
        self._initial_user_msg = initial_user_msg
        self._tools = copy.deepcopy(tools)
        self._fixed_initial = fixed_initial
        self._model_max_context = model_max_context
        self._output_reserve = output_reserve

        self._system_tokens = (
            _estimate_message_tokens({"role": "system", "content": system_prompt})
            if system_prompt
            else 0
        )
        self._tools_tokens = _estimate_tools_tokens(self._tools)
        self._initial_user_tokens = _estimate_message_tokens(
            {"role": "user", "content": initial_user_msg}
        )

        self._turns: list[TurnRecord] = []
        self._next_turn_idx = 1
        self.total_truncated_turns = 0
        self._anchor_input_tokens: int | None = None
        self._anchor_head_tokens = 0

    def effective_limit(self) -> int:
        """Return effective input token limit capped at GLOBAL_MAX_CONTEXT_TOKENS."""
        if self._model_max_context is None:
            return GLOBAL_MAX_CONTEXT_TOKENS
        return min(
            GLOBAL_MAX_CONTEXT_TOKENS,
            self._model_max_context - self._output_reserve,
        )

    def _trigger_threshold(self, limit: int) -> int:
        return int(Decimal(limit) * (Decimal(1) - Decimal(str(SAFETY_MARGIN))))

    def _leading_user_content(self) -> str:
        if self.total_truncated_turns <= 0:
            return self._initial_user_msg
        notice = _format_truncation_notice(self.total_truncated_turns)
        if self._fixed_initial and self._initial_user_msg:
            return f"{self._initial_user_msg}\n\n{notice}"
        return notice

    def _head_tokens(self) -> int:
        if self.total_truncated_turns <= 0:
            user_tokens = self._initial_user_tokens
        else:
            user_tokens = _estimate_message_tokens(
                {"role": "user", "content": self._leading_user_content()}
            )
        return self._system_tokens + self._tools_tokens + user_tokens

    def _recalc_total_tokens(self) -> int:
        return self._head_tokens() + sum(turn.est_tokens for turn in self._turns)

    def _current_estimated_tokens(self) -> int:
        recalc = self._recalc_total_tokens()
        if self._anchor_input_tokens is None:
            return recalc
        return max(self._anchor_input_tokens, recalc)

    def _drop_oldest_turns(self, count: int) -> int:
        if count <= 0 or len(self._turns) <= 1:
            return 0
        actual = min(count, len(self._turns) - 1)
        est_before = sum(t.est_tokens for t in self._turns)
        anchor_turns = (
            max(0, self._anchor_input_tokens - self._anchor_head_tokens)
            if self._anchor_input_tokens is not None
            else 0
        )
        del self._turns[:actual]
        self.total_truncated_turns += actual
        if self._anchor_input_tokens is not None:
            est_after = sum(t.est_tokens for t in self._turns)
            new_head_tokens = self._head_tokens()
            anchor_turns_after = (
                math.ceil(anchor_turns * est_after / est_before) if est_before > 0 else 0
            )
            self._anchor_input_tokens = new_head_tokens + anchor_turns_after
            self._anchor_head_tokens = new_head_tokens
        return actual

    def append_turn(
        self,
        assistant_msg: dict[str, Any],
        tool_result_msg: dict[str, Any],
        reported_input_tokens: int | None = None,
    ) -> None:
        """Append one complete (assistant, tool_result) turn and optionally anchor API tokens."""
        asst_copy = copy.deepcopy(assistant_msg)
        tool_copy = copy.deepcopy(tool_result_msg)
        turn_tokens = _estimate_message_tokens(asst_copy) + _estimate_message_tokens(tool_copy)
        record = TurnRecord(
            turn_idx=self._next_turn_idx,
            assistant_msg=asst_copy,
            tool_result_msg=tool_copy,
            est_tokens=turn_tokens,
        )
        self._next_turn_idx += 1
        self._turns.append(record)

        if reported_input_tokens is not None:
            self._anchor_input_tokens = reported_input_tokens + turn_tokens
            self._anchor_head_tokens = self._head_tokens()
        elif self._anchor_input_tokens is not None:
            self._anchor_input_tokens += turn_tokens

    def build_messages(self) -> tuple[list[dict[str, Any]], int]:
        """Build context-safe message list and return (messages, newly_truncated_turns)."""
        limit = self.effective_limit()
        if limit <= 0:
            raise ContextOverflowError(
                f"Non-positive effective context limit ({limit}): "
                f"model_max_context={self._model_max_context}, "
                f"output_reserve={self._output_reserve}"
            )

        threshold = self._trigger_threshold(limit)
        newly_truncated = 0
        if len(self._turns) > 1 and self._current_estimated_tokens() > threshold:
            target = int(Decimal(threshold) * Decimal(str(TRUNCATE_TARGET_RATIO)))
            while len(self._turns) > 1 and self._current_estimated_tokens() > target:
                newly_truncated += self._drop_oldest_turns(1)

        total_est = self._current_estimated_tokens()
        if total_est > limit:
            raise ContextOverflowError(
                f"Context exceeds effective limit ({total_est} > {limit} tokens) "
                f"with {len(self._turns)} retained turn(s)."
            )

        messages: list[dict[str, Any]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": self._leading_user_content()})
        for turn in self._turns:
            messages.append(copy.deepcopy(turn.assistant_msg))
            messages.append(copy.deepcopy(turn.tool_result_msg))
        return messages, newly_truncated

    def force_shrink_on_api_error(self) -> int:
        """Drop earliest complete turns proportionally after upstream ContextLengthError."""
        if len(self._turns) <= 1:
            raise ContextOverflowError(
                f"Cannot shrink context further with {len(self._turns)} turn(s) remaining "
                f"and {self.total_truncated_turns} truncated."
            )
        drop_count = max(1, len(self._turns) // 3)
        drop_count = min(drop_count, len(self._turns) - 1)
        return self._drop_oldest_turns(drop_count)
