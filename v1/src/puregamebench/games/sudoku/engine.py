"""Pure Python stdlib + exact_cover Sudoku board state machine and DLX verifier."""
from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

from puregamebench.games._solvers.exact_cover import solve_exact_cover


def _is_valid_digit(value: Any, *, allow_zero: bool) -> bool:
    if not isinstance(value, int) or isinstance(value, bool):
        return False
    lo = 0 if allow_zero else 1
    return lo <= value <= 9


def _check_coord(r: Any, c: Any) -> tuple[int, int]:
    if not isinstance(r, int) or isinstance(r, bool) or not (0 <= r < 9):
        raise ValueError(f"Row index out of range 0..8: {r!r}")
    if not isinstance(c, int) or isinstance(c, bool) or not (0 <= c < 9):
        raise ValueError(f"Column index out of range 0..8: {c!r}")
    return r, c


def find_conflicts(board: Sequence[Sequence[int]]) -> list[list[int]]:
    """Return sorted [r, c] coordinates of all filled cells that violate Sudoku constraints."""
    conflicts: set[tuple[int, int]] = set()

    # Rows
    for r in range(9):
        seen: dict[int, list[tuple[int, int]]] = {}
        for c in range(9):
            v = board[r][c]
            if v != 0:
                seen.setdefault(v, []).append((r, c))
        for coords in seen.values():
            if len(coords) > 1:
                conflicts.update(coords)

    # Columns
    for c in range(9):
        seen = {}
        for r in range(9):
            v = board[r][c]
            if v != 0:
                seen.setdefault(v, []).append((r, c))
        for coords in seen.values():
            if len(coords) > 1:
                conflicts.update(coords)

    # 3x3 Boxes
    for br in range(3):
        for bc in range(3):
            seen = {}
            for dr in range(3):
                for dc in range(3):
                    r, c = br * 3 + dr, bc * 3 + dc
                    v = board[r][c]
                    if v != 0:
                        seen.setdefault(v, []).append((r, c))
            for coords in seen.values():
                if len(coords) > 1:
                    conflicts.update(coords)

    return [[r, c] for r, c in sorted(conflicts)]


def validate_grid(
    grid: Sequence[Sequence[int]], *, allow_conflicts: bool = False
) -> list[list[int]]:
    """Validate a 9x9 integer grid (0..9) and return a fresh mutable copy."""
    if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)) or len(grid) != 9:
        raise ValueError("Sudoku grid must be a 9-row sequence.")
    out: list[list[int]] = []
    for r, row in enumerate(grid):
        if (
            not isinstance(row, Sequence)
            or isinstance(row, (str, bytes))
            or len(row) != 9
        ):
            raise ValueError(f"Row {r} must be a sequence of length 9.")
        out_row: list[int] = []
        for c, val in enumerate(row):
            if not _is_valid_digit(val, allow_zero=True):
                raise ValueError(
                    f"Invalid cell value {val!r} at ({r}, {c}); expected int in 0..9."
                )
            out_row.append(val)
        out.append(out_row)

    if not allow_conflicts:
        bad = find_conflicts(out)
        if bad:
            raise ValueError(f"Initial Sudoku grid contains conflicting clues at {bad}.")
    return out


def solve_sudoku_dlx(
    givens: Sequence[Sequence[int]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
) -> list[list[list[int]]]:
    """Solve a 9x9 Sudoku puzzle via pure-Python DLX up to ``limit`` solutions."""
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("solve_sudoku_dlx exceeded deadline")
    if limit <= 0:
        return []

    grid = validate_grid(givens, allow_conflicts=True)
    if find_conflicts(grid):
        return []

    row_used = [0] * 9
    col_used = [0] * 9
    box_used = [0] * 9
    empty_cells: list[tuple[int, int]] = []

    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if v == 0:
                empty_cells.append((r, c))
            else:
                bit = 1 << (v - 1)
                b = (r // 3) * 3 + (c // 3)
                row_used[r] |= bit
                col_used[c] |= bit
                box_used[b] |= bit

    if not empty_cells:
        return [[list(row) for row in grid]]

    # Build reduced exact cover problem over uncovered constraints only.
    primary_cols: list[tuple[str, int, int]] = []
    for r, c in empty_cells:
        primary_cols.append(("cell", r, c))
    for r in range(9):
        for v in range(1, 10):
            if not (row_used[r] & (1 << (v - 1))):
                primary_cols.append(("row", r, v))
    for c in range(9):
        for v in range(1, 10):
            if not (col_used[c] & (1 << (v - 1))):
                primary_cols.append(("col", c, v))
    for b in range(9):
        for v in range(1, 10):
            if not (box_used[b] & (1 << (v - 1))):
                primary_cols.append(("box", b, v))

    rows: dict[tuple[int, int, int], list[tuple[str, int, int]]] = {}
    for r, c in empty_cells:
        b = (r // 3) * 3 + (c // 3)
        forbidden = row_used[r] | col_used[c] | box_used[b]
        if forbidden == 0x1FF:
            return []
        for v in range(1, 10):
            if not (forbidden & (1 << (v - 1))):
                rows[(r, c, v)] = [
                    ("cell", r, c),
                    ("row", r, v),
                    ("col", c, v),
                    ("box", b, v),
                ]

    dlx_solutions = solve_exact_cover(
        primary_cols, rows, limit=limit, deadline_mono=deadline_mono
    )
    results: list[list[list[int]]] = []
    for sol_keys in dlx_solutions:
        solved = [list(row) for row in grid]
        for r, c, v in sol_keys:
            solved[r][c] = v
        results.append(solved)
    return results


def count_sudoku_solutions(
    givens: Sequence[Sequence[int]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
) -> int:
    """Count Sudoku solutions up to ``limit`` using DLX exact cover."""
    return len(solve_sudoku_dlx(givens, limit=limit, deadline_mono=deadline_mono))


class SudokuGame:
    """Stateful 9x9 Sudoku board tracking immutable givens and player edits."""

    def __init__(self, givens: Sequence[Sequence[int]]) -> None:
        validated = validate_grid(givens, allow_conflicts=False)
        self._givens: tuple[tuple[int, ...], ...] = tuple(tuple(row) for row in validated)
        self._board: list[list[int]] = [list(row) for row in validated]

    @property
    def givens(self) -> list[list[int]]:
        return [list(row) for row in self._givens]

    @property
    def board(self) -> list[list[int]]:
        return [list(row) for row in self._board]

    def is_given(self, r: int, c: int) -> bool:
        rr, cc = _check_coord(r, c)
        return self._givens[rr][cc] != 0

    def set_cell(self, r: int, c: int, v: int) -> int:
        """Set non-given cell (r, c) to v in 1..9 and return previous value."""
        rr, cc = _check_coord(r, c)
        if not _is_valid_digit(v, allow_zero=False):
            raise ValueError(f"Invalid digit {v!r}; expected integer 1..9.")
        if self._givens[rr][cc] != 0:
            raise ValueError(f"Cell ({rr}, {cc}) is an immutable given clue.")
        prev = self._board[rr][cc]
        self._board[rr][cc] = v
        return prev

    def clear_cell(self, r: int, c: int) -> int:
        """Clear non-given cell (r, c) back to 0 and return previous value."""
        rr, cc = _check_coord(r, c)
        if self._givens[rr][cc] != 0:
            raise ValueError(f"Cell ({rr}, {cc}) is an immutable given clue.")
        prev = self._board[rr][cc]
        self._board[rr][cc] = 0
        return prev

    def conflicts(self) -> list[list[int]]:
        """Return sorted [r, c] coordinates of conflicting cells on the board."""
        return find_conflicts(self._board)

    def filled_count(self) -> int:
        return sum(1 for row in self._board for v in row if v != 0)

    def empty_count(self) -> int:
        return 81 - self.filled_count()

    def is_solved(self) -> bool:
        return self.empty_count() == 0 and not self.conflicts()

    def render(self) -> str:
        """Render clean 9x9 ASCII grid with 0-indexed coordinates and 3x3 box borders."""
        lines = [
            "    0 1 2   3 4 5   6 7 8",
            "  +-------+-------+-------+",
        ]
        for r in range(9):
            cells = [str(self._board[r][c]) if self._board[r][c] else "." for c in range(9)]
            row_str = (
                f"{r} | {' '.join(cells[0:3])} | {' '.join(cells[3:6])} | {' '.join(cells[6:9])} |"
            )
            lines.append(row_str)
            if r in (2, 5, 8):
                lines.append("  +-------+-------+-------+")
        return "\n".join(lines)
