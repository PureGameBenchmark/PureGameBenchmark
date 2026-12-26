"""Per-level observation window, action usage stats, and rejected-trial memory."""
from __future__ import annotations

from collections import deque
import json
from typing import Any


class ObservationWindow:
    """Rolling buffer of the most recent atomic steps (default 20)."""

    def __init__(self, max_items: int = 20) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=max_items)
        self._step_seq = 0

    def record(
        self,
        *,
        action: str,
        args: dict[str, Any],
        state_changed: bool,
        feedback: str,
        auto_reset: bool = False,
        noop_reset: bool = False,
        valid: bool = True,
    ) -> None:
        self._step_seq += 1
        self._items.append(
            {
                "seq": self._step_seq,
                "action": action,
                "args": args,
                "changed": state_changed,
                "valid": valid,
                "auto_reset": auto_reset,
                "noop_reset": noop_reset,
                "feedback": feedback.strip().replace("\n", " | ")[:240],
            }
        )

    def format_for_prompt(self) -> str:
        if not self._items:
            return "(none yet)"
        lines: list[str] = []
        for item in self._items:
            args_str = json.dumps(item["args"], ensure_ascii=False, separators=(",", ":"))
            flags: list[str] = ["changed" if item["changed"] else "no_change"]
            if not item["valid"]:
                flags.append("invalid")
            if item["auto_reset"]:
                flags.append("auto_reset")
            if item["noop_reset"]:
                flags.append("noop_reset")
            fb = f" -> {item['feedback']}" if item["feedback"] else ""
            lines.append(f"#{item['seq']} {item['action']}({args_str}) [{', '.join(flags)}]{fb}")
        return "\n".join(lines)


class ActionUsageSummary:
    """Per-action call count and state-change rate summary."""

    def __init__(self) -> None:
        self._stats: dict[str, list[int]] = {}  # action -> [calls, changed]

    def record(self, action: str, *, state_changed: bool) -> None:
        entry = self._stats.setdefault(action, [0, 0])
        entry[0] += 1
        if state_changed:
            entry[1] += 1

    def format_for_prompt(self) -> str:
        if not self._stats:
            return "(none yet)"
        lines: list[str] = []
        for action in sorted(self._stats):
            calls, changed = self._stats[action]
            unchanged = calls - changed
            change_pct = int(round(100.0 * changed / calls))
            no_change_pct = 100 - change_pct
            lines.append(
                f"- {action}: calls={calls}, changed={changed} ({change_pct}%), "
                f"no_change={unchanged} ({no_change_pct}%)"
            )
        return "\n".join(lines)


class TrialMemory:
    """Rolling buffer of recent rejected attempts and resets (default 5)."""

    def __init__(self, max_items: int = 5) -> None:
        self._items: deque[str] = deque(maxlen=max_items)

    def record(self, *, action: str, summary: str) -> None:
        clean = summary.strip().replace("\n", " | ")[:240]
        self._items.append(f"- {action}: {clean}" if clean else f"- {action}")

    def format_for_prompt(self) -> str:
        if not self._items:
            return "(none)"
        return "\n".join(self._items)
