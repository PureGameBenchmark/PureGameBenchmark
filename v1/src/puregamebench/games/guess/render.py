"""ASCII/Rich Mastermind rack rendering and schema_version=1 snapshot serialization."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.guess.engine import GuessGame

_PEG_STYLES: dict[str, str] = {
    "R": "bold bright_red",
    "G": "bold bright_green",
    "B": "bold bright_blue",
    "Y": "bold bright_yellow",
    "O": "bold dark_orange",
    "P": "bold bright_magenta",
    "C": "bold bright_cyan",
    "W": "bold bright_white",
}


def _format_score(black: int, white: int) -> str:
    return f"B:{black} W:{white}"


def render_guess_ascii(game: GuessGame, *, reveal_secret: bool = False) -> str:
    """Render a classic Mastermind rack ASCII table without leaking hidden secret_code."""
    length = game.length
    code_width = max(len("Code"), 2 * length - 1)
    score_width = max(len("Score"), len(f"B:{length} W:{length}"))

    if reveal_secret:
        secret_display = " ".join(game.secret_code_truth())
    else:
        secret_display = " ".join(["?"] * length)

    border = f"+----+{'-' * (code_width + 2)}+{'-' * (score_width + 2)}+"
    empty_code = " ".join(["."] * length)
    by_row = {rec["row"]: rec for rec in game.history}

    lines: list[str] = [
        f"Secret: [ {secret_display} ]",
        border,
        f"| {'#':>2} | {'Code':<{code_width}} | {'Score':<{score_width}} |",
        border,
    ]
    for row_num in range(1, game.max_guesses + 1):
        rec = by_row.get(row_num)
        if rec is None:
            code_str = empty_code
            score_str = "-"
        else:
            code_str = " ".join(rec["code"])
            score_str = _format_score(rec["black"], rec["white"])
        lines.append(
            f"| {row_num:02d} | {code_str:<{code_width}} | {score_str:<{score_width}} |"
        )
    lines.append(border)
    return "\n".join(lines)


def _append_peg_sequence(
    t: Text, pegs: list[str], *, style_override: str | None = None
) -> None:
    for idx, sym in enumerate(pegs):
        if idx > 0:
            t.append(" ")
        if style_override is not None:
            t.append(sym, style=style_override)
        else:
            style = _PEG_STYLES.get(sym, "bold white")
            t.append(f"●{sym}", style=style)


def guess_to_rich(game: GuessGame, *, reveal_secret: bool = False) -> Text:
    """Render Mastermind rack with colored peg dots and feedback pegs."""
    length = game.length
    # Each colored peg uses "●X" (width 2) separated by single space -> 3 * length - 1.
    rich_code_width = max(len("Code"), 3 * length - 1)
    empty_width = 2 * length - 1
    score_text_width = len(f"B:{length} W:{length}")
    pegs_width = length
    score_col_width = max(len("Score"), score_text_width + 1 + pegs_width)

    border = f"+----+{'-' * (rich_code_width + 2)}+{'-' * (score_col_width + 2)}+\n"
    by_row = {rec["row"]: rec for rec in game.history}

    t = Text()
    t.append("Secret: [ ", style="dim white")
    if reveal_secret:
        _append_peg_sequence(t, game.secret_code_truth())
    else:
        _append_peg_sequence(t, ["?"] * length, style_override="bold yellow")
    t.append(" ]\n", style="dim white")

    t.append(border, style="dim white")
    t.append("| ", style="dim white")
    t.append(f"{'#':>2}", style="dim cyan")
    t.append(" | ", style="dim white")
    t.append(f"{'Code':<{rich_code_width}}", style="dim cyan")
    t.append(" | ", style="dim white")
    t.append(f"{'Score':<{score_col_width}}", style="dim cyan")
    t.append(" |\n", style="dim white")
    t.append(border, style="dim white")

    for row_num in range(1, game.max_guesses + 1):
        rec = by_row.get(row_num)
        t.append("| ", style="dim white")
        t.append(f"{row_num:02d}", style="bold cyan" if rec is not None else "dim white")
        t.append(" | ", style="dim white")

        if rec is None:
            _append_peg_sequence(t, ["."] * length, style_override="dim white")
            if rich_code_width > empty_width:
                t.append(" " * (rich_code_width - empty_width))
            t.append(" | ", style="dim white")
            t.append(f"{'-':<{score_col_width}}", style="dim white")
        else:
            _append_peg_sequence(t, rec["code"])
            if rich_code_width > 3 * length - 1:
                t.append(" " * (rich_code_width - (3 * length - 1)))
            t.append(" | ", style="dim white")

            black = int(rec["black"])
            white = int(rec["white"])
            score_label = _format_score(black, white)
            t.append(f"{score_label:<{score_text_width}} ", style="bold white")
            for _ in range(black):
                t.append("●", style="bold bright_green")
            for _ in range(white):
                t.append("○", style="bold bright_yellow")
            used_pegs = black + white
            if used_pegs < pegs_width:
                t.append("·" * (pegs_width - used_pegs), style="dim white")
            tail_pad = score_col_width - (score_text_width + 1 + pegs_width)
            if tail_pad > 0:
                t.append(" " * tail_pad)
        t.append(" |\n", style="dim white")

    t.append(border, style="dim white")
    return t


def build_guess_snapshot(
    game: GuessGame,
    *,
    total_steps: int,
    reveal_secret: bool = False,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Guess state into schema_version=1 snapshot without leaking secret_code."""
    state: dict[str, Any] = {
        "length": game.length,
        "colors": game.colors,
        "allow_duplicates": game.allow_duplicates,
        "max_guesses": game.max_guesses,
        "history": game.history,
    }
    if reveal_secret:
        state["secret_code"] = game.secret_code_truth()

    return {
        "schema_version": 1,
        "game_id": "guess",
        "state": state,
        "meta": {
            "guesses_used": game.guesses_used,
            "remaining_guesses": game.remaining_guesses,
            "total_steps": total_steps,
            "solved": game.is_solved(),
            "failed": game.is_failed(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
