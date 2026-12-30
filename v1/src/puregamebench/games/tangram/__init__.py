"""Tangram game plugin, pure-Python exact Q(sqrt(2)) engine, generator, and renderers."""
from __future__ import annotations

from puregamebench.games.tangram.engine import TangramGame
from puregamebench.games.tangram.plugin import (
    PLUGIN,
    TangramInstance,
    TangramPlugin,
    get_plugin,
)

__all__ = [
    "TangramGame",
    "TangramInstance",
    "TangramPlugin",
    "PLUGIN",
    "get_plugin",
]
