"""ASCII/Rich rendering and schema_version=1 snapshot serialization for Black Box."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.blackbox.engine import BlackBoxGame

_DETOUR_PALETTE = (
    "bold bright_cyan",
    "bold bright_green",
    "bold bright_blue",
    "bold bright_magenta",
    "bold bright_yellow",
)


def _port_tag_style(tag: str) -> str:
    if tag == "H":
        return "bold red"
    if tag == "R":
        return "bold yellow"
    if tag == ".":
        return "dim white"
    if tag.isdigit():
        return _DETOUR_PALETTE[(int(tag) - 1) % len(_DETOUR_PALETTE)]
    return "white"


def _cell_symbol(game: BlackBoxGame, r: int, c: int, *, reveal_secret: bool) -> str:
    if reveal_secret and game.has_atom_secret(r, c):
        return "@"
    if game.is_guessed(r, c):
        return "?"
    return "."


def render_blackbox_ascii(game: BlackBoxGame, *, reveal_secret: bool = False) -> str:
    """Render 0-indexed Black Box board with border ports and markers."""
    rows, cols = game.rows, game.cols
    top_ports = [f"T{c}" for c in range(cols)]
    bot_ports = [f"B{c}" for c in range(cols)]

    top_tags = [game.port_marker_label(p) for p in top_ports]
    bot_tags = [game.port_marker_label(p) for p in bot_ports]

    prefix = " " * 7
    border = f"{' ' * 6}+{'---' * cols}+"

    lines: list[str] = [
        prefix + "".join(f"{p:^3}" for p in top_ports).rstrip(),
        prefix + "".join(f"{t:^3}" for t in top_tags).rstrip(),
        border,
    ]
    for r in range(rows):
        lp = f"L{r}"
        rp = f"R{r}"
        lt = game.port_marker_label(lp)
        rt = game.port_marker_label(rp)
        cells = "".join(
            f"{_cell_symbol(game, r, c, reveal_secret=reveal_secret):^3}"
            for c in range(cols)
        )
        lines.append(f"{lp} {lt:>2} |{cells}| {rt:<2} {rp}")
    lines.append(border)
    lines.append(prefix + "".join(f"{t:^3}" for t in bot_tags).rstrip())
    lines.append(prefix + "".join(f"{p:^3}" for p in bot_ports).rstrip())
    return "\n".join(lines)


def blackbox_to_rich(game: BlackBoxGame, *, reveal_secret: bool = False) -> Text:
    """Render styled Rich Text representation of Black Box board."""
    rows, cols = game.rows, game.cols
    top_ports = [f"T{c}" for c in range(cols)]
    bot_ports = [f"B{c}" for c in range(cols)]
    prefix = " " * 7
    border = f"{' ' * 6}+{'---' * cols}+\n"

    t = Text()
    t.append(prefix + "".join(f"{p:^3}" for p in top_ports).rstrip() + "\n", style="dim cyan")
    t.append(prefix)
    for c, p in enumerate(top_ports):
        tag = game.port_marker_label(p)
        t.append(f"{tag:^3}", style=_port_tag_style(tag))
    t.append("\n")
    t.append(border, style="dim white")

    for r in range(rows):
        lp = f"L{r}"
        rp = f"R{r}"
        lt = game.port_marker_label(lp)
        rt = game.port_marker_label(rp)
        t.append(f"{lp} ", style="dim cyan")
        t.append(f"{lt:>2}", style=_port_tag_style(lt))
        t.append(" |", style="dim white")
        for c in range(cols):
            sym = _cell_symbol(game, r, c, reveal_secret=reveal_secret)
            if sym == "@":
                style = "bold yellow on red"
            elif sym == "?":
                style = "bold bright_magenta"
            else:
                style = "dim white"
            t.append(f"{sym:^3}", style=style)
        t.append("| ", style="dim white")
        t.append(f"{rt:<2}", style=_port_tag_style(rt))
        t.append(f" {rp}\n", style="dim cyan")

    t.append(border, style="dim white")
    t.append(prefix)
    for p in bot_ports:
        tag = game.port_marker_label(p)
        t.append(f"{tag:^3}", style=_port_tag_style(tag))
    t.append("\n")
    t.append(prefix + "".join(f"{p:^3}" for p in bot_ports).rstrip() + "\n", style="dim cyan")
    return t


def build_blackbox_snapshot(
    game: BlackBoxGame,
    *,
    total_steps: int,
    reveal_secret: bool = False,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Black Box state into schema_version=1 without leaking secret atoms or paths."""
    state: dict[str, Any] = {
        "rows": game.rows,
        "cols": game.cols,
        "atom_count": game.atom_count,
        "max_rays": game.max_rays,
        "rays_used": game.rays_used,
        "guesses": game.guesses,
        "submitted_atoms": game.submitted_atoms,
        "rays": game.public_rays(),
        "ports": game.public_port_marks(),
    }
    if reveal_secret:
        state["atoms"] = game.secret_atoms()
        state["ray_paths"] = game.secret_ray_paths()

    return {
        "schema_version": 1,
        "game_id": "blackbox",
        "state": state,
        "meta": {
            "rays_used": game.rays_used,
            "max_rays": game.max_rays,
            "guesses_count": game.guesses_count,
            "total_steps": total_steps,
            "solved": game.is_solved(),
            "failed": game.is_failed(),
            "exact_match": game.exact_match,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
