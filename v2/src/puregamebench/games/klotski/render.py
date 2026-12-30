"""Rich terminal rendering and 3D snapshot serialization for Klotski."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.klotski.engine import COLS, EXIT_COL, EXIT_ROW, ROWS, KlotskiGame

_KIND_STYLES: dict[str, str] = {
    "caocao": "bold bright_yellow on red",
    "vertical": "bold bright_cyan",
    "horizontal": "bold bright_green",
    "soldier": "bold bright_magenta",
}


def klotski_to_rich(game: KlotskiGame) -> Text:
    """Render the 5x4 Klotski board with colored blocks and EXIT marker."""
    pieces = game.pieces
    grid = game.grid_rows()
    wide = any(len(pid) > 1 for pid in pieces)
    cell_w = 2 if wide else 1

    col_hdr = " ".join(f"{c:<{cell_w}}" for c in range(COLS))
    top_border = "  +" + "-" * (len(col_hdr) + 2) + "+\n"

    t = Text()
    t.append(f"    {col_hdr}\n", style="dim cyan")
    t.append(top_border, style="dim white")

    for r in range(ROWS):
        t.append(f"{r} ", style="dim cyan")
        t.append("| ", style="dim white")
        for c in range(COLS):
            pid = grid[r][c]
            if pid is None:
                t.append(f"{'.':<{cell_w}}", style="dim white")
            else:
                kind = pieces[pid].kind
                t.append(f"{pid:<{cell_w}}", style=_KIND_STYLES.get(kind, "bold white"))
            if c + 1 < COLS:
                t.append(" ")
        t.append(" |\n", style="dim white")

    if wide:
        t.append("  +----", style="dim white")
        t.append("=EXIT=", style="bold bright_yellow")
        t.append("---+\n", style="dim white")
    else:
        t.append("  +--", style="dim white")
        t.append("=EXIT=", style="bold bright_yellow")
        t.append("-+\n", style="dim white")

    t.append("Pieces: ", style="dim cyan")
    ordered = game.ordered_pieces()
    for idx, p in enumerate(ordered):
        if idx > 0:
            t.append(" ")
        t.append(p.id, style=_KIND_STYLES.get(p.kind, "bold white"))
        t.append(f"({p.h}x{p.w})@({p.r},{p.c})", style="dim white")
    t.append("\n")
    return t


def build_klotski_snapshot(
    game: KlotskiGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Klotski state into the standard schema_version=1 snapshot dict."""
    return {
        "schema_version": 1,
        "game_id": "klotski",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "exit": [EXIT_ROW, EXIT_COL],
            "pieces": [
                {
                    "id": p.id,
                    "r": p.r,
                    "c": p.c,
                    "h": p.h,
                    "w": p.w,
                    "kind": p.kind,
                }
                for p in game.ordered_pieces()
            ],
            "grid": game.grid_rows(),
        },
        "meta": {
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
