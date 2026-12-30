"""ASCII, Rich, and schema_version=1 snapshot renderers for baba_is_you (game22)."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.baba_is_you.engine import BabaIsYouGame

ENTITY_TOKENS: dict[str, str] = {
    "AGENT": " agt ",
    "WALL": " ### ",
    "ROCK": " rck ",
    "KEY": " key ",
    "DOOR": " dor ",
    "FLAG": " flg ",
    "LAVA": " lav ",
}

WORD_TOKENS: dict[str, str] = {
    "AGENT": "[AGT]",
    "WALL": "[WAL]",
    "ROCK": "[RCK]",
    "KEY": "[KEY]",
    "DOOR": "[DOR]",
    "FLAG": "[FLG]",
    "LAVA": "[LAV]",
    "IS": "[IS ]",
    "YOU": "[YOU]",
    "WIN": "[WIN]",
    "STOP": "[STP]",
    "PUSH": "[PSH]",
    "DEFEAT": "[DFT]",
    "OPEN": "[OPN]",
    "SHUT": "[SHT]",
}

EMPTY_TOKEN = "  .  "


def _token_for_obj(obj: dict[str, Any]) -> str:
    if obj["kind"] == "word":
        return WORD_TOKENS[obj["name"]]
    return ENTITY_TOKENS[obj["name"]]


def _priority_for_obj(
    obj: dict[str, Any], props_by_noun: dict[str, frozenset[str]]
) -> int:
    if obj["kind"] == "entity":
        props = props_by_noun.get(obj["name"], frozenset())
        if "YOU" in props:
            return 0
        if "WIN" in props:
            return 2
        return 3
    return 1


def _describe_obj(obj: dict[str, Any]) -> str:
    return f"{obj['kind']}:{obj['name']}"


def render_baba_ascii(game: BabaIsYouGame) -> str:
    """Render pure board state as 5-char fixed-width cells with Active Rules and Stacked Cells."""
    props = game.properties_by_noun
    by_cell: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for obj in game.objects():
        by_cell.setdefault((obj["r"], obj["c"]), []).append(obj)

    row_w = 1 if game.rows <= 10 else 2
    col_header_prefix = " " * (row_w + 2)
    col_header = col_header_prefix + "".join(f"c{c:<4d}" for c in range(game.cols))
    lines: list[str] = [col_header]

    for r in range(game.rows):
        row_label = f"r{r:0{row_w}d} "
        cells: list[str] = []
        for c in range(game.cols):
            objs = by_cell.get((r, c))
            if not objs:
                cells.append(EMPTY_TOKEN)
            else:
                top = min(objs, key=lambda o: _priority_for_obj(o, props))
                cells.append(_token_for_obj(top))
        lines.append(row_label + "".join(cells))

    rules = game.active_rules
    lines.append("Active Rules:")
    if rules:
        for n1, conn, target in rules:
            lines.append(f"- {n1} {conn} {target}")
    else:
        lines.append("- (none)")

    stacked = sorted((rc, objs) for rc, objs in by_cell.items() if len(objs) >= 2)
    if stacked:
        lines.append("Stacked Cells:")
        for (r, c), objs in stacked:
            desc = ", ".join(_describe_obj(o) for o in objs)
            lines.append(f"- ({r}, {c}): {desc}")

    return "\n".join(lines)


def baba_to_rich(ascii_str: str) -> Text:
    """Convert rendered ASCII board to a colored Rich Text renderable."""
    t = Text()
    for idx, line in enumerate(ascii_str.splitlines()):
        if idx > 0:
            t.append("\n")
        if line.startswith("Active Rules:") or line.startswith("Stacked Cells:"):
            t.append(line, style="bold cyan")
        elif line.startswith("- "):
            t.append(line, style="bright_white")
        elif line.startswith("r") and len(line) > 2 and line[1].isdigit():
            label, body = line.split(" ", 1)
            t.append(label + " ", style="dim white")
            for i in range(0, len(body), 5):
                tok = body[i : i + 5]
                if tok == EMPTY_TOKEN:
                    t.append(tok, style="dim white")
                elif tok.startswith("["):
                    if tok == "[IS ]":
                        t.append(tok, style="bold white")
                    elif tok in ("[YOU]", "[WIN]", "[STP]", "[PSH]", "[DFT]", "[OPN]", "[SHT]"):
                        t.append(tok, style="bold yellow")
                    else:
                        t.append(tok, style="bold cyan")
                elif tok == " agt ":
                    t.append(tok, style="bold bright_white")
                elif tok == " flg ":
                    t.append(tok, style="bold green")
                elif tok == " lav ":
                    t.append(tok, style="bold red")
                elif tok == " key ":
                    t.append(tok, style="bold bright_yellow")
                elif tok == " dor ":
                    t.append(tok, style="bold magenta")
                elif tok == " rck ":
                    t.append(tok, style="yellow")
                else:
                    t.append(tok, style="bold grey70")
        else:
            t.append(line, style="dim white")
    return t


def build_baba_snapshot(
    game: BabaIsYouGame,
    *,
    chances_used: int,
    max_chances: int,
    steps_in_chance: int,
    total_steps: int,
    solved: bool,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize current game state into a strict schema_version=1 snapshot dict."""
    return {
        "schema_version": 1,
        "game_id": "baba_is_you",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "objects": game.objects(),
            "active_rules": [list(rule) for rule in game.active_rules],
            "you_count": game.you_count,
        },
        "meta": {
            "chances_used": chances_used,
            "max_chances": max_chances,
            "steps_in_chance": steps_in_chance,
            "total_steps": total_steps,
            "solved": solved,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
