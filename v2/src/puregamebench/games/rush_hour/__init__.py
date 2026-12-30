"""Rush Hour (game21) fixed 8x8 whole-slide game package."""
from __future__ import annotations

from puregamebench.games.rush_hour.engine import RushHourGame
from puregamebench.games.rush_hour.plugin import (
    PLUGIN,
    RushHourInstance,
    RushHourPlugin,
    get_plugin,
)

__all__ = [
    "RushHourGame",
    "RushHourInstance",
    "RushHourPlugin",
    "PLUGIN",
    "get_plugin",
]
