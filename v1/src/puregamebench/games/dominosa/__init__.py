"""Dominosa game plugin, pure-Python engine, DLX unique solver, and renderers."""
from __future__ import annotations

from puregamebench.games.dominosa.engine import (
    DominosaGame,
    SolveResult,
    canonical_cell_pair,
    canonical_value_pair,
    compute_ambiguity_metrics,
    count_solutions,
    solve_dominosa_dlx,
    validate_dominosa_grid,
)
from puregamebench.games.dominosa.plugin import (
    PLUGIN,
    DominosaInstance,
    DominosaPlugin,
    get_plugin,
)

__all__ = [
    "DominosaGame",
    "DominosaInstance",
    "DominosaPlugin",
    "PLUGIN",
    "SolveResult",
    "canonical_cell_pair",
    "canonical_value_pair",
    "compute_ambiguity_metrics",
    "count_solutions",
    "get_plugin",
    "solve_dominosa_dlx",
    "validate_dominosa_grid",
]
