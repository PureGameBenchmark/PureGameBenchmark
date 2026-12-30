"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Dominosa."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.dominosa.engine import DominosaGame, canonical_value_pair


def _format_pair_list(pairs: list[list[int]]) -> str:
    return ", ".join(f"({a},{b})" for a, b in pairs) if pairs else "none"


def render_dominosa_ascii(game: DominosaGame) -> str:
    """Render 0-indexed Dominosa grid with horizontal [a---b] and vertical | links."""
    rows, cols = game.rows, game.cols
    dup_set = game.duplicate_pair_set()

    col_header = "      " + "   ".join(f"{c}" for c in range(cols))
    border = "    +" + "-" * (4 * cols + 1) + "+"
    lines: list[str] = [col_header, border]

    for r in range(rows):
        chars = [" "] * (4 * cols + 1)
        for c in range(cols):
            val = game.cell_value(r, c)
            chars[4 * c + 2] = str(val)
            partner = game.cell_partner(r, c)
            if partner == (r, c + 1):
                vp = canonical_value_pair(val, game.cell_value(r, c + 1))
                is_dup = vp in dup_set
                chars[4 * c + 1] = "["
                chars[4 * c + 3] = "-"
                chars[4 * c + 4] = "!" if is_dup else "-"
                chars[4 * c + 5] = "-"
                chars[4 * (c + 1) + 3] = "]"
        lines.append(f" {r:>2} |" + "".join(chars) + "|")

        if r + 1 < rows:
            inter = [" "] * (4 * cols + 1)
            for c in range(cols):
                if game.cell_partner(r, c) == (r + 1, c):
                    vp = canonical_value_pair(
                        game.cell_value(r, c), game.cell_value(r + 1, c)
                    )
                    inter[4 * c + 2] = "!" if vp in dup_set else "|"
            lines.append("    |" + "".join(inter) + "|")

    lines.append(border)
    return "\n".join(lines)


def dominosa_to_rich(game: DominosaGame) -> Text:
    """Render Rich colored Dominosa board highlighting placed dominoes and duplicates."""
    rows, cols = game.rows, game.cols
    dup_set = game.duplicate_pair_set()
    solved = game.is_solved()
    dom_style = "bold bright_green" if solved else "bold bright_cyan"
    dup_style = "bold yellow on red"

    def _cell_style(r: int, c: int) -> str:
        partner = game.cell_partner(r, c)
        if partner is None:
            return "bold bright_white"
        vp = canonical_value_pair(
            game.cell_value(r, c), game.cell_value(partner[0], partner[1])
        )
        return dup_style if vp in dup_set else dom_style

    t = Text()
    t.append(
        "      " + "   ".join(f"{c}" for c in range(cols)) + "\n",
        style="dim cyan",
    )
    border = "    +" + "-" * (4 * cols + 1) + "+\n"
    t.append(border, style="dim white")

    for r in range(rows):
        t.append(f" {r:>2} ", style="dim cyan")
        t.append("|", style="dim white")
        c = 0
        t.append(" ")
        while c < cols:
            val = game.cell_value(r, c)
            partner = game.cell_partner(r, c)
            if partner == (r, c + 1):
                val2 = game.cell_value(r, c + 1)
                vp = canonical_value_pair(val, val2)
                st = dup_style if vp in dup_set else dom_style
                link = "-!-" if vp in dup_set else "---"
                t.append(f"[{val}{link}{val2}]", style=st)
                t.append(" ")
                c += 2
            else:
                if c > 0 and game.cell_partner(r, c - 1) == (r, c):
                    c += 1
                    continue
                t.append(" ")
                t.append(str(val), style=_cell_style(r, c))
                t.append("  ")
                c += 1
        t.append("|\n", style="dim white")

        if r + 1 < rows:
            t.append("    |", style="dim white")
            t.append(" ")
            for c in range(cols):
                t.append(" ")
                if game.cell_partner(r, c) == (r + 1, c):
                    vp = canonical_value_pair(
                        game.cell_value(r, c), game.cell_value(r + 1, c)
                    )
                    if vp in dup_set:
                        t.append("!", style=dup_style)
                    else:
                        t.append("|", style=dom_style)
                else:
                    t.append(" ")
                t.append("  ")
            t.append("|\n", style="dim white")

    t.append(border, style="dim white")
    dups = game.duplicate_pairs()
    rem = game.remaining_pairs()
    t.append(
        f"Placed: {game.placed_count()}/{game.total_dominoes} · Remaining: {_format_pair_list(rem)}",
        style="bold green" if solved else "dim white",
    )
    if dups:
        t.append(f" · Duplicates: {_format_pair_list(dups)}", style="bold red")
    t.append("\n")
    return t


def build_dominosa_snapshot(
    game: DominosaGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Dominosa state into the standard schema_version=1 snapshot dict."""
    return {
        "schema_version": 1,
        "game_id": "dominosa",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "max_pip": game.max_pip,
            "grid": game.grid_copy(),
            "dominoes": game.placed_dominoes(),
            "duplicate_pairs": game.duplicate_pairs(),
        },
        "meta": {
            "placed_count": game.placed_count(),
            "total_dominoes": game.total_dominoes,
            "total_steps": total_steps,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
