"""Rich terminal rendering and 3D snapshot serialization for Sudoku."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.sudoku.engine import SudokuGame


def sudoku_to_rich(game: SudokuGame) -> Text:
    """Render a 9x9 Sudoku board with distinct styles for givens, player fills, and conflicts."""
    givens = game.givens
    board = game.board
    conflict_set = {(r, c) for r, c in game.conflicts()}

    t = Text()
    t.append("    0 1 2   3 4 5   6 7 8\n", style="dim cyan")
    t.append("  +-------+-------+-------+\n", style="dim white")
    for r in range(9):
        t.append(f"{r} ", style="dim cyan")
        t.append("| ", style="dim white")
        for c in range(9):
            val = board[r][c]
            is_given = givens[r][c] != 0
            in_conflict = (r, c) in conflict_set
            if val == 0:
                t.append(".", style="dim white")
            elif in_conflict and is_given:
                t.append(str(val), style="bold yellow on red")
            elif in_conflict:
                t.append(str(val), style="bold bright_red")
            elif is_given:
                t.append(str(val), style="bold bright_white")
            else:
                t.append(str(val), style="bold bright_cyan")
            if c in (2, 5, 8):
                t.append(" | ", style="dim white") if c < 8 else t.append(" |", style="dim white")
            else:
                t.append(" ")
        t.append("\n")
        if r in (2, 5, 8):
            t.append("  +-------+-------+-------+\n", style="dim white")
    return t


def build_sudoku_snapshot(
    game: SudokuGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize current Sudoku state into the standard schema_version=1 snapshot dict."""
    filled = game.filled_count()
    return {
        "schema_version": 1,
        "game_id": "sudoku",
        "state": {
            "givens": game.givens,
            "board": game.board,
            "conflicts": game.conflicts(),
        },
        "meta": {
            "filled": filled,
            "empty": 81 - filled,
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
