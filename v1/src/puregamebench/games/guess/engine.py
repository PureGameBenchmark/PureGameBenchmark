"""Pure Python stdlib Guess (Mastermind) scoring, validation, fingerprinting, and state machine."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import hashlib
import json
from typing import Any

ALL_COLORS: tuple[str, ...] = ("R", "G", "B", "Y", "O", "P", "C", "W")

COLOR_NAMES: dict[str, str] = {
    "R": "Red",
    "G": "Green",
    "B": "Blue",
    "Y": "Yellow",
    "O": "Orange",
    "P": "Purple",
    "C": "Cyan",
    "W": "White",
}


def is_int_not_bool(value: Any) -> bool:
    """Return True if ``value`` is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_colors(colors: Any) -> list[str]:
    """Validate an ordered, duplicate-free palette of single-letter uppercase color codes."""
    if not isinstance(colors, (list, tuple)):
        raise ValueError("'colors' must be a non-empty list of color codes.")
    if not colors:
        raise ValueError("'colors' must contain at least 1 color code.")
    allowed = set(ALL_COLORS)
    seen: set[str] = set()
    validated: list[str] = []
    for idx, color in enumerate(colors):
        if not isinstance(color, str):
            raise ValueError(f"colors[{idx}] must be a string, got {type(color).__name__}.")
        if color not in allowed:
            raise ValueError(
                f"colors[{idx}]={color!r} is unknown; valid palette codes: {list(ALL_COLORS)}."
            )
        if color in seen:
            raise ValueError(f"Duplicate color {color!r} in palette.")
        seen.add(color)
        validated.append(color)
    return validated


def validate_code(
    code: Any,
    *,
    length: int,
    colors: Sequence[str],
    allow_duplicates: bool,
) -> list[str]:
    """Validate a candidate peg sequence against length, palette, and duplicate rules."""
    if not is_int_not_bool(length) or length < 1:
        raise ValueError(f"length must be a positive integer, got {length!r}.")
    if not isinstance(allow_duplicates, bool):
        raise ValueError(
            f"allow_duplicates must be a boolean, got {type(allow_duplicates).__name__}."
        )
    valid_colors = validate_colors(list(colors))
    color_set = set(valid_colors)

    if not isinstance(code, (list, tuple)):
        raise ValueError("'code' must be a list of uppercase color strings.")
    if len(code) != length:
        raise ValueError(f"'code' must have length {length}, got {len(code)}.")

    validated: list[str] = []
    for idx, peg in enumerate(code):
        if not isinstance(peg, str):
            raise ValueError(
                f"code[{idx}] must be an uppercase color string, got {type(peg).__name__}."
            )
        if peg not in color_set:
            raise ValueError(
                f"code[{idx}]={peg!r} is not an allowed color; valid uppercase codes: {valid_colors}."
            )
        validated.append(peg)

    if not allow_duplicates and len(set(validated)) != len(validated):
        seen: set[str] = set()
        dups: list[str] = []
        for peg in validated:
            if peg in seen and peg not in dups:
                dups.append(peg)
            seen.add(peg)
        raise ValueError(
            f"Duplicate colors are not allowed in this puzzle (duplicates: {dups})."
        )

    return validated


def score_guess(secret: Sequence[str], guess: Sequence[str]) -> tuple[int, int]:
    """Compute Mastermind ``(exact_black, color_only_white)`` score without double counting."""
    if len(secret) != len(guess):
        raise ValueError(
            f"Secret length ({len(secret)}) != guess length ({len(guess)})."
        )
    black = 0
    rem_secret: list[str] = []
    rem_guess: list[str] = []
    for s_peg, g_peg in zip(secret, guess):
        if s_peg == g_peg:
            black += 1
        else:
            rem_secret.append(s_peg)
            rem_guess.append(g_peg)
    white = sum((Counter(rem_secret) & Counter(rem_guess)).values())
    return black, white


def compute_code_fingerprint(secret_code: Sequence[str]) -> str:
    """Compute a non-leaking salted SHA-256 fingerprint of the ordered secret code."""
    canonical = json.dumps(list(secret_code), separators=(",", ":"))
    return hashlib.sha256(f"guess-code-v1:{canonical}".encode("utf-8")).hexdigest()


class GuessGame:
    """Stateful Mastermind game engine keeping the target secret code strictly private."""

    def __init__(
        self,
        secret_code: Sequence[str],
        *,
        colors: Sequence[str],
        allow_duplicates: bool,
        max_guesses: int = 10,
    ) -> None:
        if not is_int_not_bool(max_guesses) or max_guesses < 1:
            raise ValueError(f"max_guesses must be a positive integer, got {max_guesses!r}.")
        if not isinstance(secret_code, (list, tuple)) or len(secret_code) < 1:
            raise ValueError("secret_code must be a non-empty sequence of color codes.")
        validated_colors = validate_colors(list(colors))
        validated_secret = validate_code(
            list(secret_code),
            length=len(secret_code),
            colors=validated_colors,
            allow_duplicates=allow_duplicates,
        )
        self._secret_code: list[str] = validated_secret
        self._length: int = len(validated_secret)
        self._colors: list[str] = validated_colors
        self._allow_duplicates: bool = allow_duplicates
        self._max_guesses: int = int(max_guesses)
        self._history: list[dict[str, Any]] = []
        self._solved: bool = False
        self._failed: bool = False

    @property
    def length(self) -> int:
        return self._length

    @property
    def colors(self) -> list[str]:
        return list(self._colors)

    @property
    def allow_duplicates(self) -> bool:
        return self._allow_duplicates

    @property
    def max_guesses(self) -> int:
        return self._max_guesses

    @property
    def guesses_used(self) -> int:
        return len(self._history)

    @property
    def remaining_guesses(self) -> int:
        return max(0, self._max_guesses - len(self._history))

    @property
    def history(self) -> list[dict[str, Any]]:
        return [
            {
                "row": rec["row"],
                "code": list(rec["code"]),
                "black": rec["black"],
                "white": rec["white"],
            }
            for rec in self._history
        ]

    def is_solved(self) -> bool:
        return self._solved

    def is_failed(self) -> bool:
        return self._failed

    def is_terminal(self) -> bool:
        return self._solved or self._failed

    def secret_code_truth(self) -> list[str]:
        """Return secret code (ONLY for public_secret_truth() and reveal_secret=True)."""
        return list(self._secret_code)

    def submit_guess(self, code: Any) -> dict[str, Any]:
        """Validate and score a single Mastermind guess against the hidden secret code."""
        if self.is_terminal():
            raise RuntimeError("Game has already ended.")
        validated = validate_code(
            code,
            length=self._length,
            colors=self._colors,
            allow_duplicates=self._allow_duplicates,
        )
        black, white = score_guess(self._secret_code, validated)
        row = len(self._history) + 1
        record = {
            "row": row,
            "code": validated,
            "black": black,
            "white": white,
        }
        self._history.append(record)
        if black == self._length:
            self._solved = True
        elif len(self._history) >= self._max_guesses:
            self._failed = True
        return {
            "row": row,
            "code": list(validated),
            "black": black,
            "white": white,
            "solved": self._solved,
            "failed": self._failed,
        }
