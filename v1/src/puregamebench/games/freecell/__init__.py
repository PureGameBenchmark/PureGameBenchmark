"""FreeCell game plugin, pure-Python engine, fast solver generator, and renderers."""
from __future__ import annotations

from puregamebench.games.freecell.engine import FreeCellGame
from puregamebench.games.freecell.plugin import (
    PLUGIN,
    FreeCellInstance,
    FreeCellPlugin,
    get_plugin,
)

__all__ = [
    "FreeCellGame",
    "FreeCellInstance",
    "FreeCellPlugin",
    "PLUGIN",
    "get_plugin",
]
