"""ASCII, Rich, and schema_version=1 snapshot rendering for Kakuro."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.kakuro.engine import CellSpec, KakuroGame


def format_ascii_cell(cell: CellSpec, value: int) -> str:
    """Format a single Kakuro cell as an exact 5-character ASCII string."""
    if cell is None:
        return "  .  " if value == 0 else f"  {value}  "
    has_down = "down" in cell
    has_across = "across" in cell
    if not has_down and not has_across:
        return "#####"
    d_str = f"{cell['down']:>2}" if has_down else "--"
    a_str = f"{cell['across']:>2}" if has_across else "--"
    return f"{d_str}\\{a_str}"


def render_kakuro_ascii(game: KakuroGame) -> str:
    """Render 5-char wide Kakuro grid with r0../c0.. labels and unsatisfied run list."""
    rows, cols = game.rows, game.cols
    cells = game.cells_copy()
    grid = game.grid_copy()
    run_statuses, _, detailed = game.evaluate_runs_detailed()

    lines: list[str] = []
    col_header = "     " + " ".join(f"c{c}".center(5) for c in range(cols))
    lines.append(col_header.rstrip())

    border = "    +" + "-----+" * cols
    lines.append(border)

    for r in range(rows):
        row_cells = "|".join(
            format_ascii_cell(cells[r][c], grid[r][c]) for c in range(cols)
        )
        lines.append(f"r{r:<2} |{row_cells}|")

    lines.append(border)

    unsat_lines: list[str] = []
    for status, (run, current_sum, empty_count, reasons) in zip(run_statuses, detailed):
        if status["satisfied"]:
            continue
        tag = "A" if run.direction == "across" else "D"
        coord_parts = ", ".join(
            f"({rr},{cc})={'.' if grid[rr][cc] == 0 else grid[rr][cc]}"
            for rr, cc in run.cells
        )
        if reasons:
            meta = f"len {run.length}, total {current_sum}"
            suffix = f" CONFLICT({', '.join(reasons)})"
        elif empty_count < run.length:
            rem = run.target - current_sum
            meta = f"len {run.length}, total {current_sum}, rem {rem}"
            suffix = ""
        else:
            meta = f"len {run.length}"
            suffix = ""
        unsat_lines.append(
            f"  {tag}({run.clue_r},{run.clue_c})={run.target} [{meta}: {coord_parts}]{suffix}"
        )

    total_runs = len(run_statuses)
    if unsat_lines:
        lines.append(f"Unsatisfied runs ({len(unsat_lines)}/{total_runs}):")
        lines.extend(unsat_lines)
    else:
        lines.append(f"All {total_runs} runs satisfied.")

    return "\n".join(lines)


def kakuro_to_rich(game: KakuroGame) -> Text:
    """Render colored Rich Kakuro grid with clue satisfaction and conflict highlights."""
    rows, cols = game.rows, game.cols
    cells = game.cells_copy()
    grid = game.grid_copy()
    run_statuses, conflicts, _ = game.evaluate_runs_detailed()
    conflict_set = {(r, c) for r, c in conflicts}
    solved = game.is_solved()

    clue_status: dict[tuple[str, int, int], tuple[bool, bool]] = {
        (st["dir"], st["r"], st["c"]): (st["satisfied"], st["conflict"])
        for st in run_statuses
    }

    t = Text()
    col_header = "     " + " ".join(f"c{c}".center(5) for c in range(cols))
    t.append(col_header.rstrip() + "\n", style="dim cyan")

    border = "    +" + "-----+" * cols + "\n"
    t.append(border, style="dim white")

    for r in range(rows):
        t.append(f"r{r:<2} ", style="dim cyan")
        t.append("|", style="dim white")
        for c in range(cols):
            spec = cells[r][c]
            if spec is None:
                v = grid[r][c]
                if v == 0:
                    t.append("  .  ", style="dim white")
                elif solved:
                    t.append(f"  {v}  ", style="bold bright_green")
                elif (r, c) in conflict_set:
                    t.append(f"  {v}  ", style="bold bright_red")
                else:
                    t.append(f"  {v}  ", style="bold bright_cyan")
            elif not spec:
                t.append("#####", style="dim grey50")
            else:
                if "down" in spec:
                    d_sat, d_conf = clue_status.get(("down", r, c), (False, False))
                    d_style = (
                        "bold bright_red"
                        if d_conf
                        else ("bold bright_green" if d_sat else "bold bright_yellow")
                    )
                    t.append(f"{spec['down']:>2}", style=d_style)
                else:
                    t.append("--", style="dim grey50")
                t.append("\\", style="dim white")
                if "across" in spec:
                    a_sat, a_conf = clue_status.get(("across", r, c), (False, False))
                    a_style = (
                        "bold bright_red"
                        if a_conf
                        else ("bold bright_green" if a_sat else "bold bright_yellow")
                    )
                    t.append(f"{spec['across']:>2}", style=a_style)
                else:
                    t.append("--", style="dim grey50")
            t.append("|", style="dim white")
        t.append("\n")

    t.append(border, style="dim white")
    sat_count = sum(1 for st in run_statuses if st["satisfied"])
    t.append(
        f"Filled: {game.filled_count()}/{game.total_white()} · "
        f"Runs: {sat_count}/{len(run_statuses)} · "
        f"Conflicts: {len(conflicts)}\n",
        style="bold bright_green" if solved else ("bold red" if conflicts else "dim white"),
    )
    return t


def build_kakuro_snapshot(
    game: KakuroGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Kakuro game state into the canonical ``schema_version=1`` snapshot."""
    run_statuses, conflicts, _ = game.evaluate_runs_detailed()
    satisfied_count = sum(1 for st in run_statuses if st["satisfied"])
    solved = game.is_solved()

    return {
        "schema_version": 1,
        "game_id": "kakuro",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "cells": game.cells_copy(),
            "grid": game.grid_copy(),
            "conflicts": conflicts,
            "satisfied_runs": run_statuses,
        },
        "meta": {
            "filled_count": game.filled_count(),
            "total_white": game.total_white(),
            "satisfied_runs": satisfied_count,
            "total_runs": len(run_statuses),
            "conflict_count": len(conflicts),
            "total_steps": total_steps,
            "solved": solved,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
