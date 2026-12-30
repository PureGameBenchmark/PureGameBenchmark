"""Yin-Yang (game18) plugin, sound constraint solver, deterministic generator, and renderers."""
from __future__ import annotations

from puregamebench.games.yinyang.engine import (
    VALID_EDIT_COLORS,
    VALID_GIVEN_CHARS,
    SolveResult,
    YinYangGame,
    count_color_components,
    count_solutions,
    find_2x2_violations,
    validate_payload,
)
from puregamebench.games.yinyang.plugin import (
    PLUGIN,
    YinYangInstance,
    YinYangPlugin,
    get_plugin,
)

__all__ = [
    "PLUGIN",
    "SolveResult",
    "VALID_EDIT_COLORS",
    "VALID_GIVEN_CHARS",
    "YinYangGame",
    "YinYangInstance",
    "YinYangPlugin",
    "count_color_components",
    "count_solutions",
    "find_2x2_violations",
    "get_plugin",
    "validate_payload",
]
