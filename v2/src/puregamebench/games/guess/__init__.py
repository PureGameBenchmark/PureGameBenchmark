"""Guess (Mastermind) game plugin, pure-stdlib scoring engine, generator, and renderers."""
from __future__ import annotations

from puregamebench.games.guess.engine import (
    ALL_COLORS,
    COLOR_NAMES,
    GuessGame,
    compute_code_fingerprint,
    score_guess,
    validate_code,
    validate_colors,
)
from puregamebench.games.guess.plugin import (
    PLUGIN,
    GuessInstance,
    GuessPlugin,
    get_plugin,
)

__all__ = [
    "ALL_COLORS",
    "COLOR_NAMES",
    "GuessGame",
    "GuessInstance",
    "GuessPlugin",
    "PLUGIN",
    "compute_code_fingerprint",
    "get_plugin",
    "score_guess",
    "validate_code",
    "validate_colors",
]
