"""Raw per-attempt JSONL audit log writer (local logs only, never exported)."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import threading
from typing import Any


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        return model_dump(exclude_none=True)
    if isinstance(obj, set):
        return sorted(obj, key=str)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _serialize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not raw_calls:
        return []
    out: list[dict[str, Any]] = []
    for tc in raw_calls:
        if isinstance(tc, dict):
            out.append(dict(tc))
        else:
            out.append(
                {
                    "id": getattr(tc, "id", ""),
                    "name": getattr(tc, "name", ""),
                    "input": getattr(tc, "input", {}),
                }
            )
    return out


def _serialize_response(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return dict(response)
    return {
        "tool_calls": _serialize_tool_calls(getattr(response, "tool_calls", None)),
        "text": getattr(response, "text", ""),
        "reasoning_excerpt": getattr(response, "reasoning_excerpt", ""),
        "stop_reason": getattr(response, "stop_reason", ""),
        "input_tokens": getattr(response, "input_tokens", 0),
        "output_tokens": getattr(response, "output_tokens", 0),
        "cache_read_tokens": getattr(response, "cache_read_tokens", 0),
        "cache_creation_tokens": getattr(response, "cache_creation_tokens", 0),
        "raw_assistant_message": getattr(response, "raw_assistant_message", None),
    }


class RawTrajectoryWriter:
    """Append-only JSONL audit writer for full multi-turn LLM interactions."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", encoding="utf-8")
        self._lock = threading.Lock()
        self._turn = 0
        self._closed = False

    @property
    def path(self) -> Path:
        return self._path

    def _write_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=_json_default) + "\n"
        line = line.encode("utf-8", errors="replace").decode("utf-8")
        with self._lock:
            if self._closed:
                raise ValueError("I/O operation on closed RawTrajectoryWriter")
            self._file.write(line)
            self._file.flush()

    def log_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response: Any,
        *,
        turn_idx: int | None = None,
        truncated_turns: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Write one full LLM turn record including native blocks and cache tokens."""
        with self._lock:
            if self._closed:
                raise ValueError("I/O operation on closed RawTrajectoryWriter")
            if turn_idx is None:
                self._turn += 1
                current_turn = self._turn
            else:
                current_turn = turn_idx
                self._turn = max(self._turn, turn_idx)
            record: dict[str, Any] = {
                "record_type": "turn",
                "turn": current_turn,
                "truncated_turns": truncated_turns,
                "request": {"messages": messages, "tools": tools},
                "response": _serialize_response(response),
            }
            if metadata is not None:
                record["metadata"] = metadata
            line = json.dumps(record, ensure_ascii=False, default=_json_default) + "\n"
            self._file.write(line)
            self._file.flush()

    def log_truncation(
        self,
        truncated_turns: int,
        total_truncated_turns: int,
        *,
        est_tokens_before: int | None = None,
        est_tokens_after: int | None = None,
        reason: str = "context_limit",
    ) -> None:
        """Record a context-truncation event in the audit log."""
        self._write_record(
            {
                "record_type": "truncation",
                "truncated_turns": truncated_turns,
                "total_truncated_turns": total_truncated_turns,
                "est_tokens_before": est_tokens_before,
                "est_tokens_after": est_tokens_after,
                "reason": reason,
            }
        )

    def log_event(self, record_type: str, data: dict[str, Any]) -> None:
        """Write an arbitrary structured audit record."""
        self._write_record({"record_type": record_type, **data})

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._file.close()

    def __enter__(self) -> RawTrajectoryWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
