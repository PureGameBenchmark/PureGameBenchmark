"""Sudoku game plugin, engine, graded unique-solution generator, and renderers."""
from __future__ import annotations

from puregamebench.games.sudoku.engine import (
    SudokuGame,
    count_sudoku_solutions,
    find_conflicts,
    solve_sudoku_dlx,
)
from puregamebench.games.sudoku.plugin import (
    PLUGIN,
    SudokuInstance,
    SudokuPlugin,
    get_plugin,
)

__all__ = [
    "PLUGIN",
    "SudokuGame",
    "SudokuInstance",
    "SudokuPlugin",
    "count_sudoku_solutions",
    "find_conflicts",
    "get_plugin",
    "solve_sudoku_dlx",
]
