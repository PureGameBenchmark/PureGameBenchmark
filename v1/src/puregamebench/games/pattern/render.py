"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Pattern (Nonogram)."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.pattern.engine import PatternGame

_ASCII_CELL: dict[str, str] = {
    "fill": " # ",
    "empty": " x ",
    "clear": " . ",
}

_RICH_CELL: dict[str, str] = {
    "fill": "██ ",
    "empty": " · ",
    "clear": " . ",
}


def render_pattern_ascii(game: PatternGame) -> str:
    """Render Nonogram with aligned left row clues, stacked top col clues, and satisfaction markers."""
    rows, cols = game.rows, game.cols
    row_clues = game.row_clues_copy()
    col_clues = game.col_clues_copy()
    grid = game.grid_copy()
    row_sat = game.row_satisfied()
    col_sat = game.col_satisfied()

    row_strs = [" ".join(str(v) for v in clue) for clue in row_clues]
    left_w = max(4, max(len(s) for s in row_strs))
    margin_w = left_w + 6  # "{clue:>{left_w}} r{r:<2} |" -> left_w + 1 + 3 + 1 + 1 = left_w + 6
    max_col_h = max(len(c) for c in col_clues)

    lines: list[str] = []
    # Align column numbers directly over 3-char cells (border starts at margin_w - 1 with '+')
    prefix_pad = " " * margin_w
    lines.append(" " * (margin_w - 3) + "c: " + "".join(f"{c:>2} " for c in range(cols)).rstrip())

    for level in range(max_col_h):
        parts: list[str] = []
        for c in range(cols):
            clue = col_clues[c]
            offset = len(clue) - max_col_h + level
            if offset >= 0:
                parts.append(f"{clue[offset]:>2} ")
            else:
                parts.append("   ")
        lines.append(prefix_pad + "".join(parts).rstrip())

    border = " " * (margin_w - 1) + "+" + "-" * (3 * cols) + "+"
    lines.append(border)

    for r in range(rows):
        cells = "".join(_ASCII_CELL[grid[r][c]] for c in range(cols))
        sat_mark = " *" if row_sat[r] else ""
        lines.append(f"{row_strs[r]:>{left_w}} r{r:<2} |{cells}|{sat_mark}")

    lines.append(border)
    sat_row = "".join(" * " if col_sat[c] else "   " for c in range(cols)).rstrip()
    lines.append(f"{'sat':>{margin_w - 2}}: {sat_row}".rstrip())
    return "\n".join(lines)


def pattern_to_rich(game: PatternGame) -> Text:
    """Render Rich colored Nonogram board highlighting satisfied clues and filled cells."""
    rows, cols = game.rows, game.cols
    row_clues = game.row_clues_copy()
    col_clues = game.col_clues_copy()
    grid = game.grid_copy()
    row_sat = game.row_satisfied()
    col_sat = game.col_satisfied()
    solved = game.is_solved()

    row_strs = [" ".join(str(v) for v in clue) for clue in row_clues]
    left_w = max(4, max(len(s) for s in row_strs))
    margin_w = left_w + 6
    max_col_h = max(len(c) for c in col_clues)
    fill_style = "bold bright_green" if solved else "bold bright_cyan"

    t = Text()
    t.append(" " * (margin_w - 3) + "c: ", style="dim cyan")
    t.append("".join(f"{c:>2} " for c in range(cols)).rstrip() + "\n", style="dim cyan")

    prefix_pad = " " * margin_w
    for level in range(max_col_h):
        t.append(prefix_pad)
        for c in range(cols):
            clue = col_clues[c]
            offset = len(clue) - max_col_h + level
            if offset >= 0:
                c_style = "bold bright_green" if col_sat[c] else "bold bright_white"
                t.append(f"{clue[offset]:>2} ", style=c_style)
            else:
                t.append("   ")
        t.append("\n")

    border = " " * (margin_w - 1) + "+" + "-" * (3 * cols) + "+\n"
    t.append(border, style="dim white")

    for r in range(rows):
        r_style = "bold bright_green" if row_sat[r] else "bold bright_white"
        t.append(f"{row_strs[r]:>{left_w}} ", style=r_style)
        t.append(f"r{r:<2} ", style="dim cyan")
        t.append("|", style="dim white")
        for c in range(cols):
            state = grid[r][c]
            if state == "fill":
                t.append(_RICH_CELL[state], style=fill_style)
            elif state == "empty":
                t.append(_RICH_CELL[state], style="dim red")
            else:
                t.append(_RICH_CELL[state], style="dim white")
        t.append("|", style="dim white")
        if row_sat[r]:
            t.append(" *", style="bold bright_green")
        t.append("\n")

    t.append(border, style="dim white")
    sat_r = sum(1 for ok in row_sat if ok)
    sat_c = sum(1 for ok in col_sat if ok)
    t.append(
        f"Filled: {game.filled_count()}/{game.target_filled_count} · "
        f"Rows: {sat_r}/{rows} · Cols: {sat_c}/{cols}",
        style="bold green" if solved else "dim white",
    )
    t.append("\n")
    return t


def build_pattern_snapshot(
    game: PatternGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Pattern (Nonogram) state into the standard schema_version=1 snapshot dict."""
    row_sat = game.row_satisfied()
    col_sat = game.col_satisfied()
    return {
        "schema_version": 1,
        "game_id": "pattern",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "row_clues": game.row_clues_copy(),
            "col_clues": game.col_clues_copy(),
            "grid": game.grid_copy(),
            "row_satisfied": row_sat,
            "col_satisfied": col_sat,
        },
        "meta": {
            "filled_count": game.filled_count(),
            "empty_count": game.empty_count(),
            "clear_count": game.clear_count(),
            "target_filled_count": game.target_filled_count,
            "satisfied_rows": sum(1 for ok in row_sat if ok),
            "satisfied_cols": sum(1 for ok in col_sat if ok),
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
