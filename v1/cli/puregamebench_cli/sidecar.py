"""Authoritative JSONL sidecar writer, crash-tolerant reader, and live EventBus tailer."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from puregamebench.core.events import EventBus


def _opt_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class SidecarWriter:
    """Append-only durable JSONL writer used by the isolated MCP game server."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _write_record(self, record_type: str, payload: dict[str, Any]) -> None:
        record: dict[str, Any] = dict(payload)
        record["type"] = record_type
        if record.get("t_mono_sec") is None:
            record["t_mono_sec"] = time.monotonic()
        if record.get("t_epoch_ms") is None:
            record["t_epoch_ms"] = time.time_ns() // 1_000_000

        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def write_init(self, payload: dict[str, Any]) -> None:
        """Write the initial puzzle snapshot, rendered board, and tool schemas."""
        self._write_record("init", payload)

    def write_tool_call(self, payload: dict[str, Any]) -> None:
        """Write one authoritative post-call frame, counters, and feedback record."""
        self._write_record("tool_call", payload)

    def write_final(self, payload: dict[str, Any]) -> None:
        """Write the authoritative terminal summary and revealed final snapshot."""
        self._write_record("final", payload)

    def write_cleanup(self, payload: dict[str, Any]) -> None:
        """Write a non-terminal EOF/SIGTERM cleanup snapshot with secret truth."""
        self._write_record("cleanup", payload)


@dataclass
class SidecarState:
    """Parsed contents of a ``sidecar.jsonl`` stream."""

    init_record: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    final_record: dict[str, Any] | None = None
    cleanup_record: dict[str, Any] | None = None
    init_mono_sec: float | None = None
    init_epoch_ms: int | None = None
    terminal_mono_sec: float | None = None
    terminal_epoch_ms: int | None = None
    malformed_lines: int = 0


def read_sidecar(path: Path | str) -> SidecarState:
    """Parse ``sidecar.jsonl`` line by line, skipping blank and corrupt lines."""
    file_path = Path(path)
    state = SidecarState()
    if not file_path.exists():
        return state

    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                state.malformed_lines += 1
                continue
            if not isinstance(record, dict):
                state.malformed_lines += 1
                continue

            rec_type = record.get("type")
            t_mono = _opt_float(record.get("t_mono_sec"))
            t_epoch = _opt_int(record.get("t_epoch_ms"))

            if rec_type == "init":
                if state.init_record is None:
                    state.init_record = record
                    state.init_mono_sec = t_mono
                    state.init_epoch_ms = t_epoch
            elif rec_type == "tool_call":
                state.tool_calls.append(record)
                if record.get("terminal") is not None:
                    if state.terminal_mono_sec is None and t_mono is not None:
                        state.terminal_mono_sec = t_mono
                    if state.terminal_epoch_ms is None and t_epoch is not None:
                        state.terminal_epoch_ms = t_epoch
            elif rec_type == "final":
                state.final_record = record
                if t_mono is not None:
                    state.terminal_mono_sec = t_mono
                if t_epoch is not None:
                    state.terminal_epoch_ms = t_epoch
            elif rec_type == "cleanup":
                state.cleanup_record = record

    return state


class SidecarTailer:
    """Background file tailer bridging ``sidecar.jsonl`` records onto ``EventBus``."""

    def __init__(
        self,
        sidecar_path: Path | str,
        event_bus: EventBus,
        *,
        slot: int,
        run_id: str,
        attempt_id: str,
        game_id: str,
        level_id: str,
        poll_interval: float = 0.12,
    ) -> None:
        self._sidecar_path = Path(sidecar_path)
        self._event_bus = event_bus
        self._slot = int(slot)
        self._run_id = str(run_id)
        self._attempt_id = str(attempt_id)
        self._game_id = str(game_id)
        self._level_id = str(level_id)
        self._poll_interval = max(0.01, float(poll_interval))

        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset: int = 0
        self._seen_tool_calls: int = 0

        self._init_mono: float | None = None
        self._init_epoch_ms: int | None = None
        self._terminal_mono: float | None = None
        self._terminal_epoch_ms: int | None = None
        self._last_terminal: str | None = None

    @property
    def init_mono(self) -> float | None:
        with self._lock:
            return self._init_mono

    @property
    def init_epoch_ms(self) -> int | None:
        with self._lock:
            return self._init_epoch_ms

    @property
    def terminal_mono(self) -> float | None:
        with self._lock:
            return self._terminal_mono

    @property
    def terminal_epoch_ms(self) -> int | None:
        with self._lock:
            return self._terminal_epoch_ms

    @property
    def last_terminal(self) -> str | None:
        with self._lock:
            return self._last_terminal

    def start(self) -> None:
        """Start the daemon polling thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"pgb-sidecar-tailer-{self._attempt_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the polling thread and perform one final synchronous drain."""
        self._stop_event.set()
        thread: threading.Thread | None
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(2.0, self._poll_interval * 10))
        self.poll_once()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.poll_once()
            self._stop_event.wait(self._poll_interval)
        self.poll_once()

    def poll_once(self) -> int:
        """Read any newly completed newline-terminated records and dispatch events."""
        with self._poll_lock:
            return self._poll_once_locked()

    def _poll_once_locked(self) -> int:
        if not self._sidecar_path.exists():
            return 0

        try:
            with open(self._sidecar_path, "rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read()
        except OSError:
            return 0

        if not chunk:
            return 0

        last_nl = chunk.rfind(b"\n")
        if last_nl == -1:
            return 0

        complete = chunk[: last_nl + 1]
        self._offset += len(complete)

        processed = 0
        text = complete.decode("utf-8", errors="replace")
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            self._handle_record(record)
            processed += 1
        return processed

    def _handle_record(self, record: dict[str, Any]) -> None:
        rec_type = record.get("type")
        rec_mono = _opt_float(record.get("t_mono_sec"))
        rec_epoch = _opt_int(record.get("t_epoch_ms"))

        if rec_type == "init":
            now_mono = time.monotonic()
            now_epoch = time.time_ns() // 1_000_000
            with self._lock:
                if self._init_mono is None:
                    self._init_mono = rec_mono if rec_mono is not None else now_mono
                if self._init_epoch_ms is None:
                    self._init_epoch_ms = (
                        rec_epoch if rec_epoch is not None else now_epoch
                    )
            return

        if rec_type == "tool_call":
            self._seen_tool_calls += 1
            turn_idx = _opt_int(record.get("call_seq")) or self._seen_tool_calls
            tool_name = str(record.get("tool_name") or "")
            action_label = str(record.get("action_label") or tool_name)
            feedback_preview = record.get("feedback_preview")
            if feedback_preview is None:
                feedback_preview = str(record.get("feedback") or "")[:400]
            frames = record.get("frames")
            if not isinstance(frames, list):
                frames = []

            self._event_bus.publish(
                "frame_emitted",
                {
                    "slot": self._slot,
                    "run_id": self._run_id,
                    "attempt_id": self._attempt_id,
                    "game_id": self._game_id,
                    "level_id": self._level_id,
                    "turn_idx": turn_idx,
                    "tool_name": tool_name,
                    "action_label": action_label,
                    "valid": bool(record.get("valid", True)),
                    "steps_delta": int(record.get("steps_delta") or 0),
                    "steps_in_chance": int(record.get("steps_in_chance") or 0),
                    "total_steps": int(record.get("total_steps") or 0),
                    "tool_calls_used": int(record.get("tool_calls_used") or 0),
                    "chances_used": int(record.get("chances_used") or 1),
                    "chance_reset": bool(record.get("chance_reset", False)),
                    "frames": frames,
                    "snapshot": record.get("snapshot"),
                    "ascii": str(record.get("ascii") or ""),
                    "rich_markup": str(record.get("rich_markup") or ""),
                    "feedback_preview": str(feedback_preview),
                },
            )

            term = record.get("terminal")
            if term is not None:
                now_mono = time.monotonic()
                now_epoch = time.time_ns() // 1_000_000
                with self._lock:
                    self._last_terminal = str(term)
                    if self._terminal_mono is None:
                        self._terminal_mono = (
                            rec_mono if rec_mono is not None else now_mono
                        )
                    if self._terminal_epoch_ms is None:
                        self._terminal_epoch_ms = (
                            rec_epoch if rec_epoch is not None else now_epoch
                        )
            return

        if rec_type == "final":
            now_mono = time.monotonic()
            now_epoch = time.time_ns() // 1_000_000
            term = record.get("terminal")
            with self._lock:
                self._terminal_mono = rec_mono if rec_mono is not None else now_mono
                self._terminal_epoch_ms = (
                    rec_epoch if rec_epoch is not None else now_epoch
                )
                if term is not None:
                    self._last_terminal = str(term)
