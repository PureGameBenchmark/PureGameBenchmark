"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Yin-Yang (game18)."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.yinyang.engine import YinYangGame


def _format_ascii_cell(ch: str, is_given: bool) -> str:
    if is_given:
        return f"[{ch}]"
    if ch == "W":
        return " W "
    if ch == "B":
        return " B "
    return " . "


def _plural_components(count: int) -> str:
    return "1 component" if count == 1 else f"{count} components"


def render_yinyang_ascii(game: YinYangGame) -> str:
    """Render anonymized ASCII board with [W]/[B] givens, W/B player cells, and status."""
    rows, cols = game.rows, game.cols
    lines: list[str] = []

    col_labels = " ".join(f"c{c}".center(3) for c in range(cols))
    lines.append(f"      {col_labels}".rstrip())
    border = "    +" + "-" * (4 * cols + 1) + "+"
    lines.append(border)

    for r in range(rows):
        tokens = [
            _format_ascii_cell(game.cell(r, c), game.is_given(r, c))
            for c in range(cols)
        ]
        lines.append(f"r{r:<2} | " + " ".join(tokens) + " |")

    lines.append(border)

    w_cnt, b_cnt, e_cnt = game.color_counts()
    filled = w_cnt + b_cnt
    w_comp = game.white_components()
    b_comp = game.black_components()
    violations = game.violations_2x2()

    lines.append(
        f"Filled: {filled}/{game.total_cells} "
        f"(givens: {game.given_count}, empty: {e_cnt}) | "
        f"W: {w_cnt} ({_plural_components(w_comp)}) | "
        f"B: {b_cnt} ({_plural_components(b_comp)})"
    )
    if violations:
        coords_str = ", ".join(f"({vr},{vc})" for vr, vc in violations)
        lines.append(f"2x2 violations ({len(violations)}): {coords_str}")
    else:
        lines.append("2x2 violations: none")
    return "\n".join(lines)


def yinyang_to_rich(game: YinYangGame) -> Text:
    """Render Rich colored board highlighting givens, player cells, and 2x2 violations."""
    rows, cols = game.rows, game.cols
    violations = game.violations_2x2()
    viol_cells: set[tuple[int, int]] = set()
    for vr, vc in violations:
        viol_cells.add((vr, vc))
        viol_cells.add((vr, vc + 1))
        viol_cells.add((vr + 1, vc))
        viol_cells.add((vr + 1, vc + 1))

    w_cnt, b_cnt, e_cnt = game.color_counts()
    filled = w_cnt + b_cnt
    w_comp = game.white_components()
    b_comp = game.black_components()
    solved = game.is_solved()

    t = Text()
    col_labels = " ".join(f"c{c}".center(3) for c in range(cols)).rstrip()
    t.append(f"      {col_labels}\n", style="dim cyan")
    border = "    +" + "-" * (4 * cols + 1) + "+\n"
    t.append(border, style="bold green" if solved else "dim white")

    for r in range(rows):
        t.append(f"r{r:<2} ", style="dim cyan")
        t.append("| ", style="bold green" if solved else "dim white")
        for c in range(cols):
            ch = game.cell(r, c)
            given = game.is_given(r, c)
            in_viol = (r, c) in viol_cells
            tok = _format_ascii_cell(ch, given)
            if in_viol:
                style = "bold yellow on red" if given else "bold bright_white on red"
            elif given and ch == "W":
                style = "bold bright_white"
            elif given and ch == "B":
                style = "bold bright_yellow"
            elif ch == "W":
                style = "bold bright_cyan" if not solved else "bold bright_green"
            elif ch == "B":
                style = "bold magenta" if not solved else "bold green"
            else:
                style = "dim white"
            t.append(tok, style=style)
            t.append(" ")
        t.append("|\n", style="bold green" if solved else "dim white")

    t.append(border, style="bold green" if solved else "dim white")
    t.append(
        f"Filled: {filled}/{game.total_cells} | "
        f"W: {w_cnt} ({_plural_components(w_comp)}) | "
        f"B: {b_cnt} ({_plural_components(b_comp)}) | "
        f"2x2 violations: {len(violations)}\n",
        style="bold green" if solved else ("bold red" if violations else "dim white"),
    )
    return t


def build_yinyang_snapshot(
    game: YinYangGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Yin-Yang state into the standard schema_version=1 snapshot dict."""
    w_cnt, b_cnt, e_cnt = game.color_counts()
    filled = w_cnt + b_cnt
    w_comp = game.white_components()
    b_comp = game.black_components()
    violations = game.violations_2x2()
    solved = (
        e_cnt == 0
        and w_cnt > 0
        and b_cnt > 0
        and len(violations) == 0
        and w_comp == 1
        and b_comp == 1
    )

    return {
        "schema_version": 1,
        "game_id": "yinyang",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "givens": game.givens_copy(),
            "grid": game.grid_rows(),
            "violations_2x2": violations,
            "white_components": w_comp,
            "black_components": b_comp,
        },
        "meta": {
            "given_count": game.given_count,
            "filled_count": filled,
            "empty_count": e_cnt,
            "total_cells": game.total_cells,
            "white_count": w_cnt,
            "black_count": b_cnt,
            "violation_count": len(violations),
            "total_steps": total_steps,
            "solved": solved,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
