"""Kakuro (game17) opt-in plugin, bitmask GAC unique solver, and renderers."""
from __future__ import annotations

from puregamebench.games.kakuro.engine import (
    ALL_DIGITS_MASK,
    SUM_MASKS,
    KakuroGame,
    KakuroRun,
    SolveResult,
    count_solutions,
    is_int_not_bool,
    validate_payload,
)
from puregamebench.games.kakuro.plugin import (
    PLUGIN,
    KakuroInstance,
    KakuroPlugin,
    get_plugin,
)

__all__ = [
    "ALL_DIGITS_MASK",
    "KakuroGame",
    "KakuroInstance",
    "KakuroPlugin",
    "KakuroRun",
    "PLUGIN",
    "SUM_MASKS",
    "SolveResult",
    "count_solutions",
    "get_plugin",
    "is_int_not_bool",
    "validate_payload",
]
