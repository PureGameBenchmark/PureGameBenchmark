"""Rich terminal rendering, action labels, and 3D snapshot serialization for Sokoban."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.sokoban.engine import SokobanGame

_SOK_COLORS: dict[str, tuple[str, str]] = {
    "#": ("bold white on grey50", "██"),
    "_": ("dim white", " ·"),
    ".": ("bold yellow", " ○"),
    "$": ("bold cyan", "■■"),
    "@": ("bold green", " @"),
    "*": ("bold bright_green", "■■"),
    "+": ("bold bright_yellow", " @"),
}


def sokoban_to_rich(render_str: str) -> Text:
    """Convert a Sokoban ASCII board string to a coloured Rich Text renderable."""
    t = Text()
    for ch in render_str:
        if ch == "\n":
            t.append("\n")
        elif ch in _SOK_COLORS:
            style, rep = _SOK_COLORS[ch]
            t.append(rep, style=style)
        else:
            t.append(ch * 2)
    return t


def format_sokoban_moves(moves_str: str) -> str:
    """Format 'RRUL' as compact run-length notation 'R×2 U L'."""
    runs: list[list[Any]] = []
    for ch in moves_str.upper():
        if ch not in ("U", "D", "L", "R"):
            continue
        if runs and runs[-1][0] == ch:
            runs[-1][1] += 1
        else:
            runs.append([ch, 1])
    parts = [f"{ch}×{n}" if n > 1 else ch for ch, n in runs]
    return " ".join(parts) if parts else moves_str


def build_sokoban_snapshot(
    game: SokobanGame,
    *,
    steps_in_chance: int,
    total_steps: int,
    chances_used: int,
    max_chances: int,
    pushes: int,
    anim_hint: dict[str, Any] | None = None,
    deadlock_override: bool | None = None,
) -> dict[str, Any]:
    """Serialize current Sokoban state into the standard schema_version=1 snapshot dict."""
    deadlock = game.is_deadlock() if deadlock_override is None else deadlock_override
    return {
        "schema_version": 1,
        "game_id": "sokoban",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "walls": [[r, c] for r, c in sorted(game.walls)],
            "targets": [[r, c] for r, c in sorted(game.goals)],
            "boxes": [[r, c] for r, c in sorted(game.boxes)],
            "player": [game.player[0], game.player[1]],
            "grid": game.grid_lines(),
        },
        "meta": {
            "steps_in_chance": steps_in_chance,
            "total_steps": total_steps,
            "chances_used": chances_used,
            "max_chances": max_chances,
            "pushes": pushes,
            "solved": game.is_solved(),
            "deadlock": deadlock,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
