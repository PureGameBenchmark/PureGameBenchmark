"""Rich terminal rendering and 3D snapshot serialization for rush_hour (game21)."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.rush_hour.engine import COLS, EXIT_ROW, ROWS, TARGET_ID, RushHourGame

_PALETTE = [
    "bold bright_cyan",
    "bold bright_green",
    "bold bright_magenta",
    "bold bright_yellow",
    "bold bright_blue",
    "bold white",
]


def _piece_style(piece_id: str) -> str:
    if piece_id == TARGET_ID:
        return "bold bright_yellow on red"
    return _PALETTE[(ord(piece_id) - ord("A")) % len(_PALETTE)]


def rush_hour_to_rich(game: RushHourGame) -> Text:
    """Render the 8x8 axis-locked sliding board with color-coded pieces and exit lane."""
    t = Text()
    t.append("    " + " ".join(f"c{c}" for c in range(COLS)) + "\n", style="dim cyan")
    t.append("   +" + "-" * (COLS * 3) + "+\n", style="dim white")

    vehicles = game.vehicles
    grid: list[list[str | None]] = [[None for _ in range(COLS)] for _ in range(ROWS)]
    for v in vehicles.values():
        for r, c in v.cells():
            grid[r][c] = v.id

    for r in range(ROWS):
        t.append(f"r{r} ", style="dim cyan")
        t.append("|", style="dim white")
        for c in range(COLS):
            pid = grid[r][c]
            if pid is None:
                t.append("  .", style="dim white")
            else:
                t.append(" ")
                t.append(f" {pid}", style=_piece_style(pid))
        t.append(" |", style="dim white")
        if r == EXIT_ROW:
            t.append(" => EXIT", style="bold bright_yellow")
        t.append("\n")

    t.append("   +" + "-" * (COLS * 3) + "+\n", style="dim white")
    t.append("Pieces: ", style="dim cyan")
    for idx, v in enumerate(game.ordered_vehicles()):
        if idx > 0:
            t.append(" ")
        t.append(v.id, style=_piece_style(v.id))
        t.append(f"({v.orient},{v.length})@({v.r},{v.c})", style="dim white")
    t.append("\n")
    return t


def build_rush_hour_snapshot(
    game: RushHourGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize rush_hour state into the standard schema_version=1 snapshot dict."""
    return {
        "schema_version": 1,
        "game_id": "rush_hour",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "exit_row": game.exit_row,
            "vehicles": [v.to_dict() for v in game.ordered_vehicles()],
        },
        "meta": {
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
