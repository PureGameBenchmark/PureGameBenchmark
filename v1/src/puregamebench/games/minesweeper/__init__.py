"""Minesweeper game plugin, pure-stdlib engine, no-guess solver/generator, and renderers."""
from __future__ import annotations

from puregamebench.games.minesweeper.engine import (
    MinesweeperGame,
    compute_board_fingerprint,
    validate_mines_and_start,
)
from puregamebench.games.minesweeper.plugin import (
    PLUGIN,
    MinesweeperInstance,
    MinesweeperPlugin,
    get_plugin,
)

__all__ = [
    "MinesweeperGame",
    "MinesweeperInstance",
    "MinesweeperPlugin",
    "PLUGIN",
    "compute_board_fingerprint",
    "get_plugin",
    "validate_mines_and_start",
]
