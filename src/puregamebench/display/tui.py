"""Rich Live multi-column TUI and ASCII podium formatter."""
from __future__ import annotations

from collections.abc import Sequence
import sys
import threading
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.errors import MarkupError
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from puregamebench.core.events import Event, EventBus, Subscription
from puregamebench.display._state import LiveStateTracker, SlotState
from puregamebench.storage.db import agent_label_for_llm_type


def fmt_tokens(count: int) -> str:
    """Format a token count compactly (e.g. '12.3k' or '950')."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1000:
        return f"{count / 1000:.1f}k"
    return str(count)


def fmt_duration_ms(duration_ms: int) -> str:
    """Format milliseconds into readable seconds or minutes+seconds."""
    total_sec = max(0.0, duration_ms / 1000.0)
    if total_sec >= 60.0:
        mins = int(total_sec // 60)
        secs = total_sec % 60
        return f"{mins}m{secs:04.1f}s"
    return f"{total_sec:.1f}s"


def fmt_duration_minutes(duration_ms: int) -> str:
    """Format milliseconds as whole minutes only (dropping seconds, e.g. '507m', '0m')."""
    total_sec = max(0.0, duration_ms / 1000.0)
    return f"{int(total_sec // 60)}m"


def fmt_cost_usd(cost: float | None) -> str:
    """Format an optional USD cost concisely (e.g. '$0.0342', '$2.45', or '-')."""
    if cost is None:
        return "-"
    val = max(0.0, float(cost))
    if val == 0.0:
        return "$0.00"
    if val < 1.0:
        return f"${val:.4f}"
    return f"${val:.2f}"


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _truncate_tail(text: str, limit: int) -> str:
    if limit <= 0 or not text:
        return ""
    single = " ".join(text.splitlines()).strip()
    if len(single) <= limit:
        return single
    return "…" + single[-(limit - 1) :] if limit > 1 else "…"


def _truncate_head(text: str, limit: int) -> str:
    if limit <= 0 or not text:
        return ""
    single = " ".join(text.splitlines()).strip()
    if len(single) <= limit:
        return single
    return single[: limit - 1] + "…" if limit > 1 else "…"


def _board_renderable(slot: SlotState, max_lines: int | None = None) -> Text:
    raw_rich = slot.rich_markup
    raw_ascii = slot.ascii or "(waiting for level...)"
    if raw_rich:
        if "\x1b[" in raw_rich:
            rendered = Text.from_ansi(raw_rich)
        else:
            try:
                rendered = Text.from_markup(raw_rich)
            except MarkupError:
                rendered = Text(raw_ascii)
    else:
        rendered = Text(raw_ascii)

    if max_lines is not None and max_lines > 0:
        lines = rendered.split("\n")
        if len(lines) > max_lines:
            clipped = Text("\n").join(lines[: max_lines - 1])
            clipped.append("\n… (truncated)", style="dim")
            return clipped
    return rendered


def render_podium_ascii(
    ranking: Sequence[Any],
    interrupted: bool = False,
    common_level_count: int | None = None,
    *,
    show_cache: bool = True,
    show_pass_pct: bool = True,
    time_minutes_only: bool = False,
) -> str:
    """Render #1/#2/#3 (and any remaining models) ranking summary as plain ASCII."""
    items = list(ranking)
    show_cost = any(_field(entry, "total_cost_usd") is not None for entry in items)
    pass_w = 14 if show_pass_pct else 8
    time_w = 7 if time_minutes_only else 8
    lines: list[str] = []
    width = (
        2
        + 6  # Rank
        + 7  # Agent
        + 29  # Model (Thinking)
        + 16  # Score
        + (pass_w + 1)  # Pass
        + 9  # Tokens
        + (9 if show_cache else 0)  # Cache
        + (1 + time_w)  # Time
        + 8  # Steps
        + (11 if show_cost else 0)  # Cost
    )
    lines.append("=" * width)
    if interrupted:
        if common_level_count is not None:
            lines.append(
                f"  FINAL RANKING [INTERRUPTED] — Ranked on common completed intersection: {common_level_count} level(s)"
            )
        else:
            lines.append(
                "  FINAL RANKING [INTERRUPTED] — Ranked on common completed level intersection"
            )
    else:
        lines.append("  FINAL RANKING")
    lines.append("=" * width)

    if not items:
        lines.append("  No models evaluated.")
        lines.append("=" * width)
        return "\n".join(lines)

    cache_hdr = f" {'Cache':>8}" if show_cache else ""
    header = (
        f"  {'Rank':<5} {'Agent':<6} {'Model (Thinking)':<28} {'Score':>15} {'Pass':>{pass_w}} "
        f"{'Tokens':>9}{cache_hdr} {'Time':>{time_w}} {'Steps':>7}"
    )
    if show_cost:
        header += f" {'Cost':>10}"
    lines.append(header)
    lines.append("-" * width)

    priced_costs: list[float] = []
    for entry in items:
        rank = int(_field(entry, "rank", 0) or 0)
        raw_agent = _field(entry, "agent")
        agent = (
            str(raw_agent).strip()
            if raw_agent is not None and str(raw_agent).strip()
            else agent_label_for_llm_type(_field(entry, "llm_type"))
        )
        if len(agent) > 6:
            agent = agent[:5] + "~"
        model = str(_field(entry, "model", "?"))
        thinking = str(_field(entry, "thinking", "none") or "none")
        label = f"{model} ({thinking})"
        if len(label) > 28:
            label = label[:27] + "~"

        w_score = float(_field(entry, "weighted_score", 0.0) or 0.0)
        max_score = float(_field(entry, "max_weighted_score", 0.0) or 0.0)
        score_str = f"{w_score:.2f}/{max_score:.2f}" if max_score > 0 else f"{w_score:.2f}"

        passed = int(_field(entry, "passed_count", 0) or 0)
        evaluated = _field(entry, "evaluated_count")
        total = int(_field(entry, "total_count", 0) or 0)
        completed = int(_field(entry, "completed_count", total) or 0)
        denom = int(evaluated) if evaluated is not None else total
        if show_pass_pct:
            pct = (100.0 * passed / denom) if denom > 0 else 0.0
            pass_str = f"{passed}/{denom} ({pct:.0f}%)"
        else:
            pass_str = f"{passed}/{denom}"

        total_tokens = _field(entry, "total_tokens")
        if total_tokens is None:
            total_tokens = int(_field(entry, "total_input_tokens", 0) or 0) + int(
                _field(entry, "total_output_tokens", 0) or 0
            )
        cache_tok = int(_field(entry, "cache_read_tokens", 0) or 0) + int(
            _field(entry, "cache_creation_tokens", 0) or 0
        )
        dur_ms = int(_field(entry, "total_duration_ms", 0) or 0)
        steps = int(_field(entry, "total_steps", 0) or 0)

        rank_tag = f"#{rank}"
        suffix = f"  [done {completed}/{total}]" if interrupted and total > 0 else ""
        cost_col = ""
        if show_cost:
            raw_cost = _field(entry, "total_cost_usd")
            if raw_cost is not None:
                priced_costs.append(float(raw_cost))
            cost_col = f" {fmt_cost_usd(raw_cost):>10}"
        cache_col = f" {fmt_tokens(cache_tok):>8}" if show_cache else ""
        time_str = (
            fmt_duration_minutes(dur_ms) if time_minutes_only else fmt_duration_ms(dur_ms)
        )
        lines.append(
            f"  {rank_tag:<5} {agent:<6} {label:<28} {score_str:>15} {pass_str:>{pass_w}} "
            f"{fmt_tokens(int(total_tokens)):>9}{cache_col} "
            f"{time_str:>{time_w}} {steps:>7}{cost_col}{suffix}"
        )

    if show_cost and priced_costs:
        total_usd = sum(priced_costs)
        partial_note = (
            f" (priced {len(priced_costs)}/{len(items)} models)"
            if len(priced_costs) < len(items)
            else ""
        )
        lines.append("-" * width)
        lines.append(f"  Total Estimated Cost: {fmt_cost_usd(total_usd)} USD{partial_note}")

    lines.append("=" * width)
    return "\n".join(lines)


class TUI:
    """Rich Live 1–3 column concurrent benchmark TUI with narrow-terminal degradation."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        *,
        console: Console | None = None,
        screen: bool = True,
        refresh_per_second: float = 8.0,
        web_url: str | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._console = console or Console()
        self._screen = screen
        self._refresh_per_second = refresh_per_second
        self._web_url = web_url
        self._tracker = LiveStateTracker()
        self._sub: Subscription | None = None
        self._thread: threading.Thread | None = None
        self._live: Live | None = None

    @property
    def width(self) -> int:
        return self._console.size.width

    @property
    def height(self) -> int:
        return self._console.size.height

    def handle_event(self, event: Event) -> None:
        """Apply an Event directly (useful for testing without EventBus threads)."""
        self._tracker.apply(event.type, event.payload, seq=event.seq)

    def apply_event(self, event_type: str, payload: dict[str, Any], seq: int = 0) -> None:
        """Apply a raw (event_type, payload) update into TUI state."""
        self._tracker.apply(event_type, payload, seq=seq)

    def slot_snapshot(self, slot_id: int) -> dict[str, Any]:
        """Return a thread-safe snapshot dict for a slot."""
        return self._tracker.snapshot_slot(slot_id)

    def __enter__(self) -> TUI:
        try:
            if self._event_bus is not None:
                self._sub = self._event_bus.subscribe(maxsize=256)
                self._thread = threading.Thread(
                    target=self._consume_loop,
                    name="pgb-tui-events",
                    daemon=True,
                )
                self._thread.start()
            self._live = Live(
                console=self._console,
                screen=self._screen,
                refresh_per_second=self._refresh_per_second,
                get_renderable=self.render,
            )
            self._live.__enter__()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *args: object) -> None:
        sub = self._sub
        thread = self._thread
        live = self._live
        self._sub = None
        self._thread = None
        self._live = None
        if sub is not None:
            sub.close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if live is not None:
            live.__exit__(*args)

    def _consume_loop(self) -> None:
        assert self._sub is not None
        for event in self._sub:
            self.handle_event(event)
            live = self._live
            if live is not None and event.type not in ("token_delta", "token_counts"):
                live.refresh()

    def _build_header(self, batch: dict[str, Any] | None, width: int) -> Panel:
        max_len = max(20, width - 6)
        if not batch:
            txt = Text(
                _truncate_head("PureGameBenchmark — waiting for batch...", max_len),
                style="bold cyan",
            )
            if self._web_url:
                txt.append("\nWeb: ", style="bold white")
                txt.append(self._web_url, style="underline cyan")
            return Panel(txt, border_style="cyan", padding=(0, 1))

        status = str(batch.get("status") or "running").upper()
        style = {
            "RUNNING": "bold cyan",
            "COMPLETE": "bold green",
            "INTERRUPTED": "bold yellow",
            "FAILED": "bold red",
        }.get(status, "bold white")
        games = ",".join(batch.get("games") or [])
        suite = f"{batch.get('suite_type', 'official')}:{batch.get('suite_id', '')}"
        summary = f"PGB [{status}]  batch={batch.get('batch_id', '')}  suite={suite}  games={games}"
        txt = Text(_truncate_head(summary, max_len), style=style)
        if self._web_url:
            txt.append("\nWeb: ", style="bold white")
            txt.append(self._web_url, style="underline cyan")
        return Panel(txt, border_style="cyan", padding=(0, 1))

    def _build_slot_panel(self, slot: SlotState, col_width: int, *, compact: bool = False) -> Panel:
        inner_w = max(18, col_width - 4)
        model_label = f"{slot.model or f'slot-{slot.slot}'}"
        if slot.thinking and slot.thinking != "none":
            model_label += f" ({slot.thinking})"

        status_color = {
            "running": "cyan",
            "complete": "green",
            "interrupted": "yellow",
        }.get(slot.status, "white")
        title = _truncate_head(f"S{slot.slot}: {model_label} [{slot.status}]", inner_w)

        level_line = (
            f"{slot.game_id} | {slot.level_id} ({slot.tier}) "
            f"[{slot.level_index}/{slot.levels_total}] T{slot.turn_idx}"
            if slot.level_id
            else "(idle)"
        )
        total_in = slot.model_input_tokens + slot.level_input_tokens
        total_out = slot.model_output_tokens + slot.level_output_tokens
        metrics_line = (
            f"Pass {slot.passed_levels}/{slot.completed_levels} "
            f"Score {slot.weighted_score:.2f}  "
            f"Steps {slot.steps_in_chance}/{slot.max_steps or '-'} ({slot.total_steps})  "
            f"Calls {slot.tool_calls_used}/{slot.max_tool_calls or '-'}"
        )
        tok_line = (
            f"Tok {fmt_tokens(total_in)}in/{fmt_tokens(total_out)}out  "
            f"Trunc {slot.truncated_turns}"
        )

        if compact:
            body_lines = [
                Text(_truncate_head(level_line, inner_w), style="bold"),
                Text(_truncate_head(f"{metrics_line} | {tok_line}", inner_w), style="dim"),
            ]
            if slot.last_action or slot.last_feedback:
                act = _truncate_head(f"Act: {slot.last_action} -> {slot.last_feedback}", inner_w)
                body_lines.append(Text(act, style="cyan"))
            return Panel(Group(*body_lines), title=title, border_style=status_color, padding=(0, 1))

        board = _board_renderable(slot, max_lines=max(6, self.height - 16))
        actions_txt = Text(
            "\n".join(_truncate_head(a, inner_w) for a in slot.actions[-3:]) or "(no actions yet)",
            style="cyan",
        )
        stream_preview = _truncate_tail(slot.stream_text, inner_w * 2)
        feedback_preview = _truncate_head(slot.last_feedback, inner_w)
        llm_txt = Text(
            f"Stream: {stream_preview or '-'}\nFeedback: {feedback_preview or '-'}",
            style="dim",
        )
        meta_txt = Text(
            f"{_truncate_head(level_line, inner_w)}\n"
            f"{_truncate_head(metrics_line, inner_w)}\n"
            f"{_truncate_head(tok_line, inner_w)}"
        )

        return Panel(
            Group(meta_txt, Text(""), board, Text(""), actions_txt, Text(""), llm_txt),
            title=title,
            border_style=status_color,
            padding=(0, 1),
        )

    def render(self) -> RenderableType:
        """Render current multi-slot view adapted to current terminal width."""
        with self._tracker.lock:
            batch = dict(self._tracker.batch) if self._tracker.batch else None
            ordered_slots = [
                copy_slot(self._tracker.slots[k])
                for k in sorted(self._tracker.slots.keys())
            ]
            ranking = list(self._tracker.ranking)

        width = max(40, self.width)
        header = self._build_header(batch, width)

        if not ordered_slots:
            body: RenderableType = Panel(
                Text("Waiting for model slot assignment...", style="dim"),
                border_style="blue",
            )
        else:
            count = len(ordered_slots)
            can_side_by_side = (count == 1) or (count == 2 and width >= 80) or (count >= 3 and width >= 120)
            if can_side_by_side:
                cols = min(3, count)
                col_w = max(24, width // cols)
                grid = Table.grid(expand=True, padding=(0, 1))
                for _ in range(cols):
                    grid.add_column(ratio=1)
                panels = [self._build_slot_panel(s, col_w, compact=False) for s in ordered_slots[:cols]]
                grid.add_row(*panels)
                body = grid
            else:
                # Narrow terminal degradation: primary active slot + compact summary cards
                primary_idx = next(
                    (i for i, s in enumerate(ordered_slots) if s.status == "running"),
                    0,
                )
                stacked: list[RenderableType] = []
                for idx, slot in enumerate(ordered_slots):
                    stacked.append(
                        self._build_slot_panel(
                            slot,
                            width,
                            compact=(idx != primary_idx),
                        )
                    )
                body = Group(*stacked)

        parts: list[RenderableType] = [header, body]
        if ranking:
            interrupted = bool(batch and batch.get("interrupted"))
            common_keys = batch.get("common_level_keys") if batch else None
            common_n = len(common_keys) if isinstance(common_keys, list) else None
            parts.append(
                Panel(
                    Text(render_podium_ascii(ranking, interrupted=interrupted, common_level_count=common_n)),
                    title="Ranking",
                    border_style="green" if not interrupted else "yellow",
                )
            )
        return Group(*parts)


def copy_slot(slot: SlotState) -> SlotState:
    """Create a safe point-in-time copy of a SlotState for lock-free rendering."""
    return SlotState(
        slot=slot.slot,
        model=slot.model,
        thinking=slot.thinking,
        llm_type=slot.llm_type,
        status=slot.status,
        games=list(slot.games),
        total_levels=slot.total_levels,
        completed_levels=slot.completed_levels,
        passed_levels=slot.passed_levels,
        weighted_score=slot.weighted_score,
        max_weighted_score=slot.max_weighted_score,
        model_input_tokens=slot.model_input_tokens,
        model_cache_read_tokens=slot.model_cache_read_tokens,
        model_cache_creation_tokens=slot.model_cache_creation_tokens,
        model_output_tokens=slot.model_output_tokens,
        model_duration_ms=slot.model_duration_ms,
        model_steps=slot.model_steps,
        run_id=slot.run_id,
        attempt_id=slot.attempt_id,
        game_id=slot.game_id,
        level_id=slot.level_id,
        tier=slot.tier,
        puzzle_hash=slot.puzzle_hash,
        level_index=slot.level_index,
        levels_total=slot.levels_total,
        max_steps=slot.max_steps,
        max_tool_calls=slot.max_tool_calls,
        max_chances=slot.max_chances,
        max_duration_sec=slot.max_duration_sec,
        turn_idx=slot.turn_idx,
        steps_in_chance=slot.steps_in_chance,
        total_steps=slot.total_steps,
        tool_calls_used=slot.tool_calls_used,
        chances_used=slot.chances_used,
        remaining_calls=slot.remaining_calls,
        remaining_steps=slot.remaining_steps,
        truncated_turns=slot.truncated_turns,
        level_input_tokens=slot.level_input_tokens,
        level_output_tokens=slot.level_output_tokens,
        turn_input_tokens=slot.turn_input_tokens,
        turn_output_tokens=slot.turn_output_tokens,
        query_preview=slot.query_preview,
        stream_text=slot.stream_text,
        last_action=slot.last_action,
        last_feedback=slot.last_feedback,
        actions=list(slot.actions),
        ascii=slot.ascii,
        rich_markup=slot.rich_markup,
        snapshot=slot.snapshot,
        recent_frames=list(slot.recent_frames),
        last_finished_level=slot.last_finished_level,
    )
