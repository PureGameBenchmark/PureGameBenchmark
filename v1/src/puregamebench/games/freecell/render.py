"""Rich terminal rendering and 3D snapshot serialization for FreeCell."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.freecell.engine import RED_SUITS, FreeCellGame


def _card_style(card: str) -> str:
    suit = card[-1]
    if suit in RED_SUITS:
        return "bold bright_red"
    return "bold bright_cyan"


def freecell_to_rich(game: FreeCellGame) -> Text:
    """Render FreeCell freecells, foundations, and 8 columns with colored suits."""
    t = Text()
    freecells = game.freecells
    foundations = game.foundations
    columns = game.columns

    t.append("Freecells:   ", style="bold yellow")
    for idx, card in enumerate(freecells):
        t.append(f"F{idx}:", style="dim cyan")
        t.append("[", style="dim white")
        if card is None:
            t.append("  .", style="dim white")
        else:
            t.append(f"{card:>3}", style=_card_style(card))
        t.append("]", style="dim white")
        if idx < 3:
            t.append("  ")
    t.append("\n")

    t.append("Foundations: ", style="bold green")
    for idx, pile in enumerate(foundations):
        t.append(f"H{idx}:", style="dim cyan")
        t.append("[", style="dim white")
        if not pile:
            t.append("  .", style="dim white")
        else:
            t.append(f"{pile[-1]:>3}", style=_card_style(pile[-1]))
        t.append("]", style="dim white")
        if idx < 3:
            t.append("  ")
    t.append("\n\n")

    t.append("  " + "   ".join(f"C{i}" for i in range(8)) + "\n", style="dim cyan")
    t.append("-" * 40 + "\n", style="dim white")

    max_len = max((len(col) for col in columns), default=0)
    if max_len == 0:
        t.append("  (all tableau columns empty)\n", style="dim white")
        return t

    for row_idx in range(max_len):
        t.append(" ")
        for col_idx, col in enumerate(columns):
            if row_idx < len(col):
                card = col[row_idx]
                t.append(f"{card:>3}", style=_card_style(card))
            else:
                t.append("   ")
            if col_idx < 7:
                t.append("  ")
        t.append("\n")
    return t


def build_freecell_snapshot(
    game: FreeCellGame,
    *,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize FreeCell state into the standard schema_version=1 snapshot dict."""
    foundation_count = game.foundation_count()
    total_cards = game.total_cards
    return {
        "schema_version": 1,
        "game_id": "freecell",
        "state": {
            "max_rank": game.max_rank,
            "freecells": game.freecells,
            "foundations": game.foundations,
            "columns": game.columns,
        },
        "meta": {
            "foundation_count": foundation_count,
            "total_cards": total_cards,
            "total_steps": total_steps,
            "solved": foundation_count == total_cards,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
