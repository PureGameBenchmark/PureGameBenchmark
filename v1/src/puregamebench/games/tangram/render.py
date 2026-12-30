"""ASCII raster projection, Rich terminal table, and 3D snapshot serialization for Tangram."""
from __future__ import annotations

from typing import Any

from rich.console import Group
from rich.table import Table
from rich.text import Text

from puregamebench.games._solvers.exact_sqrt2 import format_qsqrt2
from puregamebench.games.tangram.engine import PIECE_AREAS, TangramGame

_PIECE_CHAR: dict[str, str] = {
    "LT1": "L",
    "LT2": "l",
    "MT": "M",
    "ST1": "s",
    "ST2": "t",
    "SQ": "Q",
    "PL": "P",
}

_PIECE_STYLE: dict[str, str] = {
    "LT1": "bold bright_red",
    "LT2": "bold bright_blue",
    "MT": "bold bright_green",
    "ST1": "bold bright_yellow",
    "ST2": "bold bright_magenta",
    "SQ": "bold bright_cyan",
    "PL": "bold white on blue",
}


def _pt_in_poly_xy(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > py) != (by > py):
            x_int = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < x_int:
                inside = not inside
    return inside


def _raster_grid(
    game: TangramGame,
    *,
    max_cols: int = 32,
    max_rows: int = 14,
) -> tuple[list[list[str]], list[str]]:
    """Build a compact ASCII raster grid using float projection strictly for display."""
    target_xy = [(x.to_float(), y.to_float()) for x, y in game.target]
    placed = game.ordered_placed()
    placed_xy = [
        (pl.id, [(vx.to_float(), vy.to_float()) for vx, vy in pl.vertices])
        for pl in placed
    ]

    all_pts = list(target_xy)
    for _, verts in placed_xy:
        all_pts.extend(verts)

    min_x = min(p[0] for p in all_pts)
    max_x = max(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)
    max_y = max(p[1] for p in all_pts)

    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)
    pad_x = span_x * 0.06
    pad_y = span_y * 0.06
    x0, x1 = min_x - pad_x, max_x + pad_x
    y0, y1 = min_y - pad_y, max_y + pad_y
    w = x1 - x0
    h = y1 - y0

    # Terminal chars are roughly twice as tall as wide -> scale cols by ~2x aspect
    cols = max(16, min(max_cols, round(max_rows * 2.0 * (w / h))))
    rows = max(8, min(max_rows, round(cols / (2.0 * (w / h)))))

    grid: list[list[str]] = []
    for r in range(rows):
        # Top row corresponds to max y (y goes upward in Cartesian Q(sqrt(2)) coords)
        py = y1 - (r + 0.5) * (h / rows)
        row_chars: list[str] = []
        for c in range(cols):
            px = x0 + (c + 0.5) * (w / cols)
            hits = [pid for pid, poly in placed_xy if _pt_in_poly_xy(px, py, poly)]
            if len(hits) > 1:
                row_chars.append("*")
            elif len(hits) == 1:
                row_chars.append(_PIECE_CHAR[hits[0]])
            elif _pt_in_poly_xy(px, py, target_xy):
                row_chars.append(".")
            else:
                row_chars.append(" ")
        grid.append(row_chars)

    legend = [f"{pid}={_PIECE_CHAR[pid]}" for pid in game.required_pieces]
    return grid, legend


def render_tangram_ascii(game: TangramGame) -> str:
    """Render compact ASCII raster projection and exact Q(sqrt(2)) vertex listing."""
    status = game.draft_status()
    grid, legend = _raster_grid(game)
    width = len(grid[0]) if grid else 16
    border = "+" + "-" * width + "+"

    lines = [border]
    for row in grid:
        lines.append("|" + "".join(row) + "|")
    lines.append(border)
    lines.append(
        "Legend: '.'=target, '*'=overlap, " + " ".join(legend)
    )

    target_str = ", ".join(
        f"({format_qsqrt2(x)}, {format_qsqrt2(y)})" for x, y in game.target
    )
    lines.append(
        f"Target (CCW, area={format_qsqrt2(game.target_area)}): [{target_str}]"
    )
    lines.append(
        f"Required ({len(game.required_pieces)}): {', '.join(game.required_pieces)} | "
        f"Placed: {len(game.draft)}/{len(game.required_pieces)} | "
        f"Submits: {game.submits_used}/{game.max_submits}"
    )

    placed = game.ordered_placed()
    if placed:
        lines.append("Placed pieces:")
        for pl in placed:
            flags: list[str] = []
            if pl.flipped:
                flags.append("flipped")
            if pl.id in status["overlapping_ids"]:
                flags.append("OVERLAP")
            if pl.id in status["out_of_bounds_set"]:
                flags.append("OOB")
            flag_str = f" [{' '.join(flags)}]" if flags else ""
            v_str = ", ".join(
                f"({format_qsqrt2(vx)}, {format_qsqrt2(vy)})" for vx, vy in pl.vertices
            )
            lines.append(
                f"  - {pl.id}: pos=({format_qsqrt2(pl.x)}, {format_qsqrt2(pl.y)}) "
                f"angle={pl.angle}{flag_str} -> [{v_str}]"
            )
    else:
        lines.append("Placed pieces: (none)")

    return "\n".join(lines)


def tangram_to_rich(game: TangramGame) -> Group:
    """Render colored Tangram raster preview and piece status table for Rich console."""
    status = game.draft_status()
    grid, legend = _raster_grid(game)
    char_to_pid = {ch: pid for pid, ch in _PIECE_CHAR.items()}

    preview = Text()
    width = len(grid[0]) if grid else 16
    preview.append("+" + "-" * width + "+\n", style="dim white")
    for row in grid:
        preview.append("|", style="dim white")
        for ch in row:
            if ch == "*":
                preview.append("*", style="bold white on red")
            elif ch == ".":
                preview.append(".", style="dim cyan")
            elif ch == " ":
                preview.append(" ")
            else:
                pid = char_to_pid.get(ch, "")
                preview.append(ch, style=_PIECE_STYLE.get(pid, "bold white"))
        preview.append("|\n", style="dim white")
    preview.append("+" + "-" * width + "+\n", style="dim white")
    preview.append(
        f"Legend: .=target *=overlap {' '.join(legend)}\n",
        style="dim",
    )

    table = Table(title="Tangram Draft", show_header=True, header_style="bold cyan")
    table.add_column("Piece", style="bold")
    table.add_column("Area", justify="right")
    table.add_column("Pose (x, y, angle, flip)")
    table.add_column("Status")

    for pid in game.required_pieces:
        area_s = str(PIECE_AREAS[pid])
        if pid not in game.draft:
            table.add_row(pid, area_s, "-", "[dim]unplaced[/dim]")
        else:
            pl = game.draft[pid]
            pose = f"({format_qsqrt2(pl.x)}, {format_qsqrt2(pl.y)}) {pl.angle}°"
            if pl.flipped:
                pose += " flip"
            bad: list[str] = []
            if pid in status["overlapping_ids"]:
                bad.append("[red]OVERLAP[/red]")
            if pid in status["out_of_bounds_set"]:
                bad.append("[yellow]OOB[/yellow]")
            st = ", ".join(bad) if bad else "[green]ok[/green]"
            table.add_row(pid, area_s, pose, st)

    return Group(preview, table)


def build_tangram_snapshot(
    game: TangramGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Tangram state into schema_version=1 snapshot dict using to_float() solely for 3D coords."""
    status = game.draft_status()
    overlapping_ids = status["overlapping_ids"]
    oob_ids = status["out_of_bounds_set"]

    return {
        "schema_version": 1,
        "game_id": "tangram",
        "state": {
            "target_xy": [[x.to_float(), y.to_float()] for x, y in game.target],
            "target_q": [[format_qsqrt2(x), format_qsqrt2(y)] for x, y in game.target],
            "required_pieces": list(game.required_pieces),
            "placed": [
                {
                    "id": pl.id,
                    "x": format_qsqrt2(pl.x),
                    "y": format_qsqrt2(pl.y),
                    "x_float": pl.x.to_float(),
                    "y_float": pl.y.to_float(),
                    "angle": pl.angle,
                    "flipped": pl.flipped,
                    "vertices_xy": [
                        [vx.to_float(), vy.to_float()] for vx, vy in pl.vertices
                    ],
                    "overlaps": pl.id in overlapping_ids,
                    "out_of_bounds": pl.id in oob_ids,
                }
                for pl in game.ordered_placed()
            ],
            "submits_used": game.submits_used,
            "max_submits": game.max_submits,
        },
        "meta": {
            "placed_count": len(game.draft),
            "required_count": len(game.required_pieces),
            "total_steps": total_steps,
            "solved": game.solved,
            "failed": game.failed,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
