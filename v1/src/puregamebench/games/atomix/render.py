"""Neutral ASCII, Rich, and strict JSON snapshot renderers for atomix (game20)."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.atomix.engine import AtomixGame


def format_bonds(bonds: str) -> str:
    return "[" + ",".join(bonds) + "]"


def _render_target_diagram(target: tuple[dict[str, Any], ...]) -> list[str]:
    if not target:
        return ["(empty)"]
    by_pos = {(t["dr"], t["dc"]): t for t in target}
    max_dr = max(t["dr"] for t in target)
    max_dc = max(t["dc"] for t in target)

    labels: dict[tuple[int, int], str] = {
        pos: f"{node['kind']}{format_bonds(node['bonds'])}"
        for pos, node in by_pos.items()
    }
    cell_w = max(len(lbl) for lbl in labels.values())

    lines: list[str] = []
    for dr in range(max_dr + 1):
        row_parts: list[str] = []
        for dc in range(max_dc + 1):
            node = by_pos.get((dr, dc))
            token = labels[(dr, dc)].center(cell_w) if node is not None else " " * cell_w
            row_parts.append(token)
            if dc < max_dc:
                right = by_pos.get((dr, dc + 1))
                linked = (
                    node is not None
                    and right is not None
                    and "E" in node["bonds"]
                    and "W" in right["bonds"]
                )
                row_parts.append(" - " if linked else "   ")
        lines.append("".join(row_parts).rstrip())

        if dr < max_dr:
            link_parts: list[str] = []
            has_vert = False
            for dc in range(max_dc + 1):
                node = by_pos.get((dr, dc))
                down = by_pos.get((dr + 1, dc))
                linked = (
                    node is not None
                    and down is not None
                    and "S" in node["bonds"]
                    and "N" in down["bonds"]
                )
                if linked:
                    has_vert = True
                    link_parts.append("|".center(cell_w))
                else:
                    link_parts.append(" " * cell_w)
                if dc < max_dc:
                    link_parts.append("   ")
            if has_vert:
                lines.append("".join(link_parts).rstrip())
    return lines


def render_atomix_ascii(game: AtomixGame) -> str:
    """Render pure board state (no mutable chance/step counters) for game20."""
    occ = {(p["r"], p["c"]): p["id"] for p in game.pieces}
    col_header = "    " + " ".join(f"c{c}" for c in range(game.cols))
    lines: list[str] = [col_header]
    for r in range(game.rows):
        cells: list[str] = []
        for c in range(game.cols):
            if game.walls[r][c] == "#":
                cells.append("##")
            elif (r, c) in occ:
                cells.append(f"{occ[(r, c)]:>2}")
            else:
                cells.append("..")
        lines.append(f"r{r:<2} " + " ".join(cells))

    lines.append("")
    lines.append("Pieces:")
    for p in game.pieces:
        lines.append(f"  {p['id']}: {p['kind']}{format_bonds(p['bonds'])} at ({p['r']}, {p['c']})")

    lines.append("")
    lines.append("Target Pattern (fixed orientation, any valid floor translation):")
    for row in _render_target_diagram(game.target):
        lines.append(f"  {row}")
    offsets = ", ".join(
        f"({t['dr']},{t['dc']}):{t['kind']}{format_bonds(t['bonds'])}"
        for t in sorted(game.target, key=lambda x: (x["dr"], x["dc"]))
    )
    lines.append(f"  Offsets: {offsets}")
    return "\n".join(lines)


def atomix_to_rich(ascii_text: str) -> Text:
    """Convert neutral atomix ASCII rendering into a styled Rich Text object."""
    text = Text()
    lines = ascii_text.splitlines()
    for i, line in enumerate(lines):
        if i > 0:
            text.append("\n")
        if line.startswith("Target Pattern") or line in ("Pieces:",):
            text.append(line, style="bold white")
        elif line.startswith("r") and len(line) > 3 and line[1].isdigit():
            text.append(line[:4], style="dim")
            tokens = line[4:].split(" ")
            for j, tok in enumerate(tokens):
                if j > 0:
                    text.append(" ")
                if tok == "##":
                    text.append(tok, style="bold bright_black")
                elif tok == "..":
                    text.append(tok, style="dim")
                elif tok.startswith("P"):
                    text.append(tok, style="bold bright_cyan")
                else:
                    text.append(tok)
        else:
            text.append(line)
    return text


def build_atomix_snapshot(
    game: AtomixGame,
    *,
    chances_used: int,
    max_chances: int,
    steps_in_chance: int,
    total_steps: int,
    solved: bool,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict schema_version=1 snapshot for atomix."""
    pieces = game.state_pieces()
    return {
        "schema_version": 1,
        "game_id": "atomix",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "walls": list(game.walls),
            "pieces": pieces,
            "target": [dict(t) for t in game.target],
            "matched_count": game.matched_count(),
            "total_pieces": len(pieces),
        },
        "meta": {
            "chances_used": int(chances_used),
            "max_chances": int(max_chances),
            "steps_in_chance": int(steps_in_chance),
            "total_steps": int(total_steps),
            "solved": bool(solved),
        },
        "anim_hint": dict(anim_hint) if anim_hint is not None else {"type": "idle"},
    }
