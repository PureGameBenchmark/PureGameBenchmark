"""Bridges (Hashiwokakero) game plugin, pure-Python engine, unique solver, and renderers."""
from __future__ import annotations

from puregamebench.games.bridges.engine import (
    BridgesGame,
    CandidateEdge,
    CandidateGraph,
    SolveResult,
    build_candidate_graph,
    count_solutions,
    validate_islands,
)
from puregamebench.games.bridges.plugin import (
    PLUGIN,
    BridgesInstance,
    BridgesPlugin,
    get_plugin,
)

__all__ = [
    "BridgesGame",
    "BridgesInstance",
    "BridgesPlugin",
    "CandidateEdge",
    "CandidateGraph",
    "PLUGIN",
    "SolveResult",
    "build_candidate_graph",
    "count_solutions",
    "get_plugin",
    "validate_islands",
]
