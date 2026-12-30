"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Loopy."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.loopy.engine import LoopyGame

_H_SYMBOLS: dict[str, str] = {
    "on": "---",
    "off": " x ",
    "clear": "   ",
}

_V_SYMBOLS: dict[str, str] = {
    "on": "|",
    "off": "x",
    "clear": " ",
}


def render_loopy_ascii(game: LoopyGame) -> str:
    """Render 0-indexed Slitherlink grid with +, ---/ x /   , |/x/ , and 0..3 clues."""
    rows, cols = game.rows, game.cols
    h_edges = game.h_edges_copy()
    v_edges = game.v_edges_copy()
    clues = game.clues_copy()

    lines: list[str] = [
        "v:   " + "".join(f"{c:<4}" for c in range(cols + 1)).rstrip(),
        "c:    " + "".join(f"{c:^3} " for c in range(cols)).rstrip(),
    ]

    for r in range(rows + 1):
        h_parts = ["+"]
        for c in range(cols):
            h_parts.append(_H_SYMBOLS[h_edges[r][c]])
            h_parts.append("+")
        lines.append(f"h{r:<2}  " + "".join(h_parts))

        if r < rows:
            c_parts = [_V_SYMBOLS[v_edges[r][0]]]
            for c in range(cols):
                clue = clues[r][c]
                c_parts.append(f" {clue} " if clue is not None else "   ")
                c_parts.append(_V_SYMBOLS[v_edges[r][c + 1]])
            lines.append(f"r{r:<2}  " + "".join(c_parts))

    return "\n".join(lines)


def loopy_to_rich(game: LoopyGame) -> Text:
    """Render Rich colored neon-loop Loopy board highlighting clues and errors."""
    rows, cols = game.rows, game.cols
    h_edges = game.h_edges_copy()
    v_edges = game.v_edges_copy()
    clues = game.clues_copy()
    invalid_verts = {tuple(v) for v in game.invalid_vertices()}
    invalid_cells = {tuple(c) for c in game.invalid_cells()}
    solved = game.is_solved()
    loop_style = "bold bright_green" if solved else "bold bright_cyan"

    t = Text()
    t.append(
        "v:   " + "".join(f"{c:<4}" for c in range(cols + 1)).rstrip() + "\n",
        style="dim cyan",
    )
    t.append(
        "c:    " + "".join(f"{c:^3} " for c in range(cols)).rstrip() + "\n",
        style="dim cyan",
    )

    def _vertex_style(vr: int, vc: int) -> str:
        if (vr, vc) in invalid_verts:
            return "bold yellow on red"
        on_deg, _ = game.vertex_edge_counts(vr, vc)
        if on_deg == 2:
            return loop_style
        if on_deg == 1:
            return "bold bright_yellow"
        return "dim white"

    def _edge_style(state: str) -> str:
        if state == "on":
            return loop_style
        if state == "off":
            return "dim red"
        return "dim white"

    for r in range(rows + 1):
        t.append(f"h{r:<2}  ", style="dim cyan")
        t.append("+", style=_vertex_style(r, 0))
        for c in range(cols):
            hs = h_edges[r][c]
            t.append(_H_SYMBOLS[hs], style=_edge_style(hs))
            t.append("+", style=_vertex_style(r, c + 1))
        t.append("\n")

        if r < rows:
            t.append(f"r{r:<2}  ", style="dim cyan")
            vs0 = v_edges[r][0]
            t.append(_V_SYMBOLS[vs0], style=_edge_style(vs0))
            for c in range(cols):
                clue = clues[r][c]
                if clue is None:
                    t.append("   ", style="dim white")
                else:
                    on_cnt, _ = game.cell_edge_counts(r, c)
                    if (r, c) in invalid_cells:
                        c_style = "bold yellow on red"
                    elif on_cnt == clue:
                        c_style = "bold bright_green"
                    else:
                        c_style = "bold bright_white"
                    t.append(f" {clue} ", style=c_style)
                vs = v_edges[r][c + 1]
                t.append(_V_SYMBOLS[vs], style=_edge_style(vs))
            t.append("\n")

    sat = game.clued_satisfied_count()
    tot = game.clued_total_count()
    on_cnt = game.on_count()
    comps = game.loop_component_count()
    t.append(
        f"Clues satisfied: {sat}/{tot} · Loop edges: {on_cnt} · Components: {comps}",
        style="bold green" if solved else "dim white",
    )
    if invalid_verts or invalid_cells:
        t.append(
            f" · Errors: {len(invalid_verts)}v/{len(invalid_cells)}c",
            style="bold red",
        )
    t.append("\n")
    return t


def build_loopy_snapshot(
    game: LoopyGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Loopy state into the standard schema_version=1 snapshot dict."""
    return {
        "schema_version": 1,
        "game_id": "loopy",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "clues": game.clues_copy(),
            "h_edges": game.h_edges_copy(),
            "v_edges": game.v_edges_copy(),
            "invalid_vertices": game.invalid_vertices(),
            "invalid_cells": game.invalid_cells(),
        },
        "meta": {
            "on_count": game.on_count(),
            "clued_satisfied": game.clued_satisfied_count(),
            "clued_total": game.clued_total_count(),
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
