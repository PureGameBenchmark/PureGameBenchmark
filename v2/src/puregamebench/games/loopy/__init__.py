"""Loopy (Slitherlink) game plugin, pure-Python engine, unique solver, and renderers."""
from __future__ import annotations

from puregamebench.games.loopy.engine import (
    EDGE_STATES,
    LoopyGame,
    LoopySolution,
    LoopyTopology,
    SolveResult,
    build_topology,
    count_solutions,
    validate_clues,
)
from puregamebench.games.loopy.plugin import (
    PLUGIN,
    LoopyInstance,
    LoopyPlugin,
    get_plugin,
)

__all__ = [
    "EDGE_STATES",
    "LoopyGame",
    "LoopyInstance",
    "LoopyPlugin",
    "LoopySolution",
    "LoopyTopology",
    "PLUGIN",
    "SolveResult",
    "build_topology",
    "count_solutions",
    "get_plugin",
    "validate_clues",
]
