"""Flip (Lights Out) game plugin, exact GF(2) min-press solver, and renderers."""
from __future__ import annotations

from puregamebench.games.flip.engine import (
    MAX_NULLITY,
    STANDARD_CROSS_OFFSETS,
    VALID_RULE_TYPES,
    FlipGame,
    GF2SolveResult,
    apply_press_mask,
    build_effect_masks,
    grid_to_mask,
    mask_to_grid,
    solve_gf2,
    solve_gf2_system,
    validate_grid,
    validate_rule,
)
from puregamebench.games.flip.plugin import (
    PLUGIN,
    FlipInstance,
    FlipPlugin,
    get_plugin,
)

__all__ = [
    "MAX_NULLITY",
    "PLUGIN",
    "STANDARD_CROSS_OFFSETS",
    "VALID_RULE_TYPES",
    "FlipGame",
    "FlipInstance",
    "FlipPlugin",
    "GF2SolveResult",
    "apply_press_mask",
    "build_effect_masks",
    "get_plugin",
    "grid_to_mask",
    "mask_to_grid",
    "solve_gf2",
    "solve_gf2_system",
    "validate_grid",
    "validate_rule",
]
