"""Rich terminal rendering and 3D snapshot serialization for Minesweeper."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.minesweeper.engine import MinesweeperGame

_SYMBOL_STYLES: dict[str, str] = {
    "#": "dim white",
    "F": "bold bright_red",
    ".": "dim green",
    "1": "bold bright_blue",
    "2": "bold green",
    "3": "bold red",
    "4": "bold magenta",
    "5": "bold yellow",
    "6": "bold cyan",
    "7": "bold white",
    "8": "bold bright_black",
    "*": "bold yellow on red",
    "X": "bold white on red",
}


def render_minesweeper_ascii(
    game: MinesweeperGame, *, reveal_secret: bool = False
) -> str:
    """Render clean 0-indexed ASCII Minesweeper board."""
    return game.render(reveal_secret=reveal_secret)


def minesweeper_to_rich(
    game: MinesweeperGame, *, reveal_secret: bool = False
) -> Text:
    """Render Minesweeper board with distinct Rich styles for clues, flags, and mines."""
    wide = game.cols > 10
    row_pad = 2 if game.rows > 10 else 1
    cell_w = 2 if wide else 1
    prefix = " " * (row_pad + 3)

    col_hdr = " ".join(f"{c:>{cell_w}}" for c in range(game.cols))
    border = f"{' ' * (row_pad + 1)}+{'-' * (len(col_hdr) + 2)}+\n"

    t = Text()
    t.append(f"{prefix}{col_hdr}\n", style="dim cyan")
    t.append(border, style="dim white")
    for r in range(game.rows):
        t.append(f"{r:>{row_pad}} ", style="dim cyan")
        t.append("| ", style="dim white")
        for c in range(game.cols):
            sym = game.cell_symbol(r, c, reveal_secret=reveal_secret)
            if wide:
                t.append(" ")
            t.append(sym, style=_SYMBOL_STYLES.get(sym, "white"))
            if c + 1 < game.cols:
                t.append(" ")
        t.append(" |\n", style="dim white")
    t.append(border, style="dim white")
    return t


def build_minesweeper_snapshot(
    game: MinesweeperGame,
    *,
    total_steps: int,
    reveal_secret: bool = False,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Minesweeper state into schema_version=1 snapshot without leaking mines."""
    state: dict[str, Any] = {
        "rows": game.rows,
        "cols": game.cols,
        "mine_count": game.mine_count,
        "visible": game.visible_grid(),
        "flags": game.flags,
        "hit_mine": game.hit_mine,
    }
    if reveal_secret:
        state["mines"] = game.mines

    return {
        "schema_version": 1,
        "game_id": "minesweeper",
        "state": state,
        "meta": {
            "revealed_count": game.revealed_count,
            "safe_total": game.safe_total,
            "flags_count": game.flags_count,
            "total_steps": total_steps,
            "solved": game.is_solved(),
            "failed": game.is_failed(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
