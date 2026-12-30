"""Klotski game plugin, pure-Python engine, BFS generator, and renderers."""
from __future__ import annotations

from puregamebench.games.klotski.engine import KlotskiGame
from puregamebench.games.klotski.plugin import (
    PLUGIN,
    KlotskiInstance,
    KlotskiPlugin,
    get_plugin,
)

__all__ = [
    "KlotskiGame",
    "KlotskiInstance",
    "KlotskiPlugin",
    "PLUGIN",
    "get_plugin",
]
