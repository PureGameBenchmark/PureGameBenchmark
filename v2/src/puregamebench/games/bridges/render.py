"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Bridges."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.bridges.engine import BridgesGame

_COMPONENT_PALETTE: tuple[str, ...] = (
    "bold bright_cyan",
    "bold bright_magenta",
    "bold bright_yellow",
    "bold bright_blue",
    "bold cyan",
    "bold magenta",
)


def _water_grid(game: BridgesGame) -> dict[tuple[int, int], tuple[str, int, int]]:
    comp_ids, _ = game.components()
    cells: dict[tuple[int, int], tuple[str, int, int]] = {}
    for r in range(game.rows):
        for c in range(game.cols):
            if game.is_island(r, c):
                continue
            ori, cnt, cid = game.cell_bridge_visual_with_component(r, c, comp_ids)
            if cnt > 0:
                cells[(r, c)] = (ori, cnt, cid)
    return cells


def render_bridges_ascii(game: BridgesGame) -> str:
    """Render 0-indexed Bridges grid with 1..8 islands and -/=/|/H bridges."""
    rows, cols = game.rows, game.cols
    bridge_cells = _water_grid(game)
    col_header = "    " + "".join(f"{c:^3}" for c in range(cols)).rstrip()
    border = "   +" + "-" * (3 * cols) + "+"
    lines: list[str] = [col_header, border]

    for r in range(rows):
        row_parts: list[str] = []
        for c in range(cols):
            target = game.island_target_at(r, c)
            if target is not None:
                row_parts.append(f" {target} ")
            elif (r, c) in bridge_cells:
                ori, cnt, _ = bridge_cells[(r, c)]
                if ori == "h":
                    row_parts.append("---" if cnt == 1 else "===")
                else:
                    row_parts.append(" | " if cnt == 1 else " H ")
            else:
                row_parts.append(" . ")
        lines.append(f"{r:>2} |" + "".join(row_parts) + "|")

    lines.append(border)
    return "\n".join(lines)


def bridges_to_rich(game: BridgesGame) -> Text:
    """Render Rich colored Bridges board highlighting satisfied, over-degree, and components."""
    rows, cols = game.rows, game.cols
    degrees = game.island_degrees()
    comp_ids, comp_count = game.components()
    coord_to_idx = {(r, c): idx for idx, (r, c, _) in enumerate(game.islands)}
    bridge_cells = _water_grid(game)
    solved = game.is_solved()

    t = Text()
    t.append("    " + "".join(f"{c:^3}" for c in range(cols)).rstrip() + "\n", style="dim cyan")
    border = "   +" + "-" * (3 * cols) + "+\n"
    t.append(border, style="dim white")

    for r in range(rows):
        t.append(f"{r:>2} ", style="dim cyan")
        t.append("|", style="dim white")
        for c in range(cols):
            idx = coord_to_idx.get((r, c))
            if idx is not None:
                _, _, target = game.islands[idx]
                cur = degrees[idx]
                if cur > target:
                    style = "bold yellow on red"
                elif cur == target:
                    style = "bold bright_green"
                elif cur > 0:
                    style = _COMPONENT_PALETTE[comp_ids[idx] % len(_COMPONENT_PALETTE)]
                else:
                    style = "bold bright_white"
                t.append(f" {target} ", style=style)
            elif (r, c) in bridge_cells:
                ori, cnt, cid = bridge_cells[(r, c)]
                sym = ("---" if cnt == 1 else "===") if ori == "h" else (" | " if cnt == 1 else " H ")
                b_style = (
                    "bold bright_green"
                    if solved
                    else _COMPONENT_PALETTE[cid % len(_COMPONENT_PALETTE)]
                )
                t.append(sym, style=b_style)
            else:
                t.append(" . ", style="dim white")
        t.append("|\n", style="dim white")

    t.append(border, style="dim white")
    satisfied = sum(1 for i, (_, _, tgt) in enumerate(game.islands) if degrees[i] == tgt)
    over = sum(1 for i, (_, _, tgt) in enumerate(game.islands) if degrees[i] > tgt)
    t.append(
        f"Satisfied: {satisfied}/{len(game.islands)} · Components: {comp_count}",
        style="bold green" if solved else "dim white",
    )
    if over > 0:
        t.append(f" · Over-degree: {over}", style="bold red")
    t.append("\n")
    return t


def build_bridges_snapshot(
    game: BridgesGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Bridges state into the standard schema_version=1 snapshot dict."""
    degrees = game.island_degrees()
    comp_ids, comp_count = game.components()
    islands_payload = [
        {
            "id": idx,
            "r": r,
            "c": c,
            "target": target,
            "current": degrees[idx],
            "component": comp_ids[idx],
        }
        for idx, (r, c, target) in enumerate(game.islands)
    ]
    satisfied = sum(1 for item in islands_payload if item["current"] == item["target"])
    solved = satisfied == len(islands_payload) and comp_count == 1

    return {
        "schema_version": 1,
        "game_id": "bridges",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "islands": islands_payload,
            "bridges": game.active_bridges(),
        },
        "meta": {
            "satisfied": satisfied,
            "total_islands": len(islands_payload),
            "components": comp_count,
            "total_steps": total_steps,
            "solved": solved,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
