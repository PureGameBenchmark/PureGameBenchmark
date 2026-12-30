"""Pattern (Nonogram) game plugin, pure-Python DP unique solver, and renderers."""
from __future__ import annotations

from puregamebench.games.pattern.engine import (
    CELL_STATES,
    PatternGame,
    SolveResult,
    compute_clues_from_grid,
    compute_line_clue,
    count_solutions,
    propagate_line,
    validate_clues,
)
from puregamebench.games.pattern.plugin import (
    PLUGIN,
    PatternInstance,
    PatternPlugin,
    get_plugin,
)

__all__ = [
    "CELL_STATES",
    "PLUGIN",
    "PatternGame",
    "PatternInstance",
    "PatternPlugin",
    "SolveResult",
    "compute_clues_from_grid",
    "compute_line_clue",
    "count_solutions",
    "get_plugin",
    "propagate_line",
    "validate_clues",
]
