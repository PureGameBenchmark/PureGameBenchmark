"""ASCII/Rich rendering, rule descriptions, and schema_version=1 snapshots for Flip."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.flip.engine import FlipGame


def render_flip_rule_description(game: FlipGame) -> str:
    """Render an unambiguous explicit specification of the active flip rule."""
    if game.rule_type in ("cross", "neighborhood"):
        offsets = game.offsets_copy() or []
        offset_set = {(dr, dc) for dr, dc in offsets}
        min_dr = min([0, *(dr for dr, _ in offset_set)])
        max_dr = max([0, *(dr for dr, _ in offset_set)])
        min_dc = min([0, *(dc for _, dc in offset_set)])
        max_dc = max([0, *(dc for _, dc in offset_set)])

        stencil_lines: list[str] = []
        col_hdr = "      " + "".join(f"{dc:^3}" for dc in range(min_dc, max_dc + 1))
        stencil_lines.append(col_hdr.rstrip())
        stencil_lines.append("     +" + "-" * (3 * (max_dc - min_dc + 1)) + "+")
        for dr in range(min_dr, max_dr + 1):
            row_tokens: list[str] = []
            for dc in range(min_dc, max_dc + 1):
                if (dr, dc) == (0, 0):
                    sym = " P " if (0, 0) in offset_set else " o "
                elif (dr, dc) in offset_set:
                    sym = " X "
                else:
                    sym = " . "
                row_tokens.append(sym)
            stencil_lines.append(f"{dr:>+3} |" + "".join(row_tokens) + "|")

        rule_title = (
            "Standard Cross" if game.rule_type == "cross" else "Global Neighborhood"
        )
        offset_str = ", ".join(f"[{dr}, {dc}]" for dr, dc in offsets)
        return (
            f"Rule ({rule_title}): pressing (r, c) flips every in-bounds (r + dr, c + dc).\n"
            f"Offsets [dr, dc]: {offset_str}\n"
            "Offset Stencil (P = pressed & flipped, o = pressed not flipped, X = flipped neighbor, . = unchanged):\n"
            + "\n".join(stencil_lines)
            + "\nBoundary: out-of-bounds offsets are clipped (no wrap-around)."
        )

    # per_cell explicit mapping
    flip_map = game.flip_map_copy()
    lines: list[str] = [
        "Rule (Per-Cell Custom Flip Map): pressing (r, c) flips the exact target list below:"
    ]
    for r in range(game.rows):
        for c in range(game.cols):
            targets_str = ", ".join(f"({tr},{tc})" for tr, tc in flip_map[r][c])
            lines.append(f"  ({r},{c}) -> {targets_str}")
    return "\n".join(lines)


def render_flip_ascii(game: FlipGame) -> str:
    """Render binary 0/1 Flip board with 0-indexed coordinates and explicit OFF goal."""
    rows, cols = game.rows, game.cols
    grid = game.grid_copy()
    lines: list[str] = [
        "    c: " + "".join(f"{c:>2} " for c in range(cols)).rstrip(),
        "      +" + "-" * (3 * cols) + "+",
    ]
    for r in range(rows):
        cells = "".join(f" {grid[r][c]} " for c in range(cols))
        lines.append(f"r{r:<2}   |{cells}|")
    lines.append("      +" + "-" * (3 * cols) + "+")
    lines.append("Legend: 1 = ON (lit), 0 = OFF (dark) | Goal: turn all tiles OFF (0).")
    return "\n".join(lines)


def flip_to_rich(game: FlipGame) -> Text:
    """Render Rich colored Flip board highlighting ON (1) and OFF (0) tiles."""
    rows, cols = game.rows, game.cols
    grid = game.grid_copy()
    solved = game.is_solved()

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
            if val == 1:
                t.append(" 1 ", style="bold black on bright_yellow")
            else:
                t.append(" 0 ", style="bold bright_green" if solved else "dim white")
        t.append("|\n", style="dim white")

    t.append(border, style="dim white")
    t.append(
        f"Rule: {game.rule_type} · Lit (1): {game.lit_count()}/{rows * cols} · Goal: all 0 (OFF)",
        style="bold green" if solved else "dim white",
    )
    t.append("\n")
    return t


def build_flip_snapshot(
    game: FlipGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Flip state into standard schema_version=1 snapshot dict."""
    lit = game.lit_count()
    total_cells = game.rows * game.cols
    state: dict[str, Any] = {
        "rows": game.rows,
        "cols": game.cols,
        "grid": game.grid_copy(),
        "rule_type": game.rule_type,
        "lit_count": lit,
    }
    if game.rule_type in ("cross", "neighborhood"):
        state["offsets"] = game.offsets_copy()
    else:
        state["flip_map"] = game.flip_map_copy()

    return {
        "schema_version": 1,
        "game_id": "flip",
        "state": state,
        "meta": {
            "lit_count": lit,
            "off_count": total_cells - lit,
            "total_cells": total_cells,
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
