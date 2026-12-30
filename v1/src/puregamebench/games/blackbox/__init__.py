"""Black Box game plugin, pure-stdlib laser physics engine, generator, and renderers."""
from __future__ import annotations

from puregamebench.games.blackbox.engine import (
    BlackBoxGame,
    RayTrace,
    all_port_signature,
    all_ports,
    compute_board_fingerprint,
    count_non_trivial_outcomes,
    opposite_port,
    parse_port,
    trace_ray,
    validate_atoms,
)
from puregamebench.games.blackbox.plugin import (
    PLUGIN,
    BlackBoxInstance,
    BlackBoxPlugin,
    get_plugin,
)

__all__ = [
    "BlackBoxGame",
    "BlackBoxInstance",
    "BlackBoxPlugin",
    "PLUGIN",
    "RayTrace",
    "all_port_signature",
    "all_ports",
    "compute_board_fingerprint",
    "count_non_trivial_outcomes",
    "get_plugin",
    "opposite_port",
    "parse_port",
    "trace_ray",
    "validate_atoms",
]
