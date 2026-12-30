"""Headless EventBus display backend for silent or concise log output."""
from __future__ import annotations

import sys
import threading
from typing import Any, TextIO

from puregamebench.core.events import Event, EventBus, Subscription
from puregamebench.display.tui import fmt_cost_usd, fmt_duration_ms, fmt_tokens, render_podium_ascii


class HeadlessDisplay:
    """Non-interactive EventBus consumer for ``--display none`` (and CLI logs)."""

    def __init__(
        self,
        event_bus: EventBus,
        *,
        quiet: bool = False,
        stream: TextIO | None = None,
        print_podium: bool = True,
    ) -> None:
        self._event_bus = event_bus
        self._quiet = quiet
        self._stream = stream if stream is not None else sys.stdout
        self._print_podium = print_podium
        self._sub: Subscription | None = None
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self.batch_finished_payload: dict[str, Any] | None = None

    def _emit(self, line: str) -> None:
        if self._quiet:
            return
        with self._write_lock:
            self._stream.write(line + "\n")
            self._stream.flush()

    def handle_event(self, event: Event) -> None:
        """Process one EventBus event without blocking Orchestrator."""
        p = event.payload
        et = event.type

        if et == "batch_started":
            models = ", ".join(
                f"{m.get('model')}({m.get('thinking', 'none')})"
                for m in (p.get("models") or [])
            )
            games = ",".join(p.get("games") or [])
            resumed = " [resumed]" if p.get("resumed") else ""
            self._emit(
                f"[batch {p.get('batch_id', '')}]{resumed} suite={p.get('suite_type')}:{p.get('suite_id')} "
                f"games=[{games}] models=[{models}]"
            )
            return

        if et == "level_started":
            self._emit(
                f"[slot {p.get('slot')}] start {p.get('model')} ({p.get('thinking', 'none')}) "
                f"{p.get('game_id')}/{p.get('level_id')} [{p.get('level_index')}/{p.get('levels_total')}]"
            )
            return

        if et == "level_finished":
            in_tok = int(p.get("input_tokens") or 0)
            out_tok = int(p.get("output_tokens") or 0)
            status = "PASS" if p.get("passed") else str(p.get("terminal") or "fail").upper()
            self._emit(
                f"[slot {p.get('slot')}] {status} {p.get('model')} {p.get('game_id')}/{p.get('level_id')} "
                f"score={p.get('score')} steps={p.get('steps')} "
                f"tok={fmt_tokens(in_tok)}/{fmt_tokens(out_tok)} time={fmt_duration_ms(int(p.get('duration_ms') or 0))}"
            )
            return

        if et == "model_finished":
            cost_val = p.get("total_cost_usd")
            cost_suffix = f" cost={fmt_cost_usd(cost_val)}" if cost_val is not None else ""
            self._emit(
                f"[slot {p.get('slot')}] model_done {p.get('model')} ({p.get('thinking', 'none')}) "
                f"status={p.get('status')} passed={p.get('passed_count')}/{p.get('total_count')} "
                f"score={p.get('weighted_score')}{cost_suffix}"
            )
            return

        if et == "batch_finished":
            self.batch_finished_payload = dict(p)
            if p.get("status") == "failed" and p.get("error"):
                self._emit(f"[batch {p.get('batch_id', '')}] FAILED: {p.get('error')}")
            if self._print_podium:
                common_keys = p.get("common_level_keys")
                common_n = len(common_keys) if isinstance(common_keys, list) else None
                podium = render_podium_ascii(
                    p.get("ranking") or [],
                    interrupted=bool(p.get("interrupted", False)),
                    common_level_count=common_n,
                )
                self._emit("\n" + podium)

    def _consume_loop(self) -> None:
        assert self._sub is not None
        for event in self._sub:
            self.handle_event(event)

    def start(self) -> HeadlessDisplay:
        if self._sub is not None:
            return self
        self._sub = self._event_bus.subscribe(maxsize=256)
        self._thread = threading.Thread(
            target=self._consume_loop,
            name="pgb-headless-display",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        if self._sub is not None:
            self._sub.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._sub = None
        self._thread = None

    def __enter__(self) -> HeadlessDisplay:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()
