"""Display backends for PureGameBenchmark (none/headless, Rich TUI, Web live)."""
from __future__ import annotations

from puregamebench.display.headless import HeadlessDisplay
from puregamebench.display.tui import TUI, fmt_duration_ms, fmt_tokens, render_podium_ascii
from puregamebench.display.web_server import WebLiveServer, ensure_websockets_available

_VALID_DISPLAY_TOKENS = frozenset({"none", "tui", "web"})


def parse_display_modes(spec: str | None) -> tuple[str, ...]:
    """Parse ``--display`` flag into normalized modes (``none|tui|web|tui,web``)."""
    raw = (spec or "tui").strip().lower()
    if not raw:
        raise ValueError("--display must not be empty; expected none, tui, web, or tui,web.")
    tokens: list[str] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Invalid --display specification: {spec!r}")
        if tok not in _VALID_DISPLAY_TOKENS:
            raise ValueError(
                f"Unknown --display mode {tok!r}; expected one of: none, tui, web, tui,web."
            )
        if tok not in tokens:
            tokens.append(tok)
    if "none" in tokens and len(tokens) > 1:
        raise ValueError("Cannot combine 'none' with 'tui' or 'web' in --display.")
    return tuple(tokens)


__all__ = [
    "HeadlessDisplay",
    "TUI",
    "WebLiveServer",
    "ensure_websockets_available",
    "fmt_duration_ms",
    "fmt_tokens",
    "parse_display_modes",
    "render_podium_ascii",
]
