"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Pegs."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.pegs.engine import CELL_EMPTY, CELL_PEG, CELL_VOID, PegsGame


def _cell_ascii_token(cell: str, *, is_target: bool) -> str:
    if cell == CELL_VOID:
        return "   "
    if cell == CELL_PEG:
        return " O " if is_target else " o "
    return " T " if is_target else " . "


def render_pegs_ascii(game: PegsGame) -> str:
    """Render Peg Solitaire board using pure ASCII symbols and 0-indexed axes."""
    rows, cols = game.rows, game.cols
    grid = game.grid_copy()
    tr, tc = game.target

    lines: list[str] = [
        "    c: " + "".join(f"{c:>2} " for c in range(cols)).rstrip(),
        "      +" + "-" * (3 * cols) + "+",
    ]
    for r in range(rows):
        tokens = "".join(
            _cell_ascii_token(grid[r][c], is_target=(r == tr and c == tc))
            for c in range(cols)
        )
        lines.append(f"r{r:<2}   |{tokens}|")
    lines.append("      +" + "-" * (3 * cols) + "+")
    lines.append(
        "Legend: o = peg, . = empty hole, T = target hole (empty), "
        "O = peg on target, space = void."
    )
    lines.append(f"Goal: finish with 1 peg at target [{tr}, {tc}].")
    return "\n".join(lines)


def pegs_to_rich(game: PegsGame) -> Text:
    """Render Rich colored Peg Solitaire board highlighting target hole and pegs."""
    rows, cols = game.rows, game.cols
    grid = game.grid_copy()
    tr, tc = game.target
    solved = game.is_solved()
    legal_cnt = len(game.legal_moves())
    deadlock = (not solved) and legal_cnt == 0

    t = Text()
    t.append("    c: ", style="dim cyan")
    t.append("".join(f"{c:>2} " for c in range(cols)).rstrip() + "\n", style="dim cyan")
    border = "      +" + "-" * (3 * cols) + "+\n"
    t.append(border, style="dim white")

    for r in range(rows):
        t.append(f"r{r:<2}   ", style="dim cyan")
        t.append("|", style="dim white")
        for c in range(cols):
            val = grid[r][c]
            is_tgt = r == tr and c == tc
            if val == CELL_VOID:
                t.append("   ")
            elif val == CELL_PEG:
                if is_tgt:
                    style = "bold black on bright_green" if solved else "bold bright_magenta"
                    t.append(" O ", style=style)
                else:
                    style = "bold red" if deadlock else "bold bright_cyan"
                    t.append(" o ", style=style)
            else:
                if is_tgt:
                    t.append(" T ", style="bold bright_yellow")
                else:
                    t.append(" . ", style="dim white")
        t.append("|\n", style="dim white")

    t.append(border, style="dim white")
    status_style = "bold green" if solved else ("bold red" if deadlock else "dim white")
    t.append(
        f"Variant: {game.variant} · Pegs: {game.peg_count()}/{game.initial_peg_count} · "
        f"Target: [{tr}, {tc}] · Legal moves: {legal_cnt}",
        style=status_style,
    )
    t.append("\n")
    return t


def build_pegs_snapshot(
    game: PegsGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Pegs state into standard schema_version=1 snapshot dict."""
    legal = game.legal_moves()
    solved = game.is_solved()
    deadlock = (not solved) and len(legal) == 0
    tr, tc = game.target

    return {
        "schema_version": 1,
        "game_id": "pegs",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "variant": game.variant,
            "grid": game.grid_copy(),
            "target": [tr, tc],
        },
        "meta": {
            "peg_count": game.peg_count(),
            "initial_peg_count": game.initial_peg_count,
            "hole_count": game.hole_count,
            "legal_move_count": len(legal),
            "total_steps": total_steps,
            "solved": solved,
            "deadlock": deadlock,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
