"""Pure-Python stdlib Peg Solitaire (pegs) engine and move validator."""
from __future__ import annotations

from typing import Any

CELL_VOID = "void"
CELL_EMPTY = "empty"
CELL_PEG = "peg"
VALID_CELL_STATES: tuple[str, ...] = (CELL_VOID, CELL_EMPTY, CELL_PEG)

DIRECTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}
DIRECTION_ORDER: tuple[str, ...] = ("U", "D", "L", "R")


def is_int_not_bool(value: Any) -> bool:
    """Return True iff ``value`` is an integer and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_board_inputs(
    rows: Any,
    cols: Any,
    grid: Any,
    target: Any,
    variant: Any = "custom",
) -> tuple[int, int, list[list[str]], tuple[int, int], str]:
    """Validate and copy Peg Solitaire board configuration."""
    if not is_int_not_bool(rows) or rows < 1:
        raise ValueError(f"rows must be a positive integer, got {rows!r}.")
    if not is_int_not_bool(cols) or cols < 1:
        raise ValueError(f"cols must be a positive integer, got {cols!r}.")
    if not isinstance(variant, str) or not variant.strip():
        raise ValueError(f"variant must be a non-empty string, got {variant!r}.")

    if not isinstance(grid, list) or len(grid) != rows:
        raise ValueError(f"grid must be a list of {rows} rows.")

    clean_grid: list[list[str]] = []
    for r_idx, row in enumerate(grid):
        if not isinstance(row, list) or len(row) != cols:
            raise ValueError(f"grid[{r_idx}] must be a list of length {cols}.")
        clean_row: list[str] = []
        for c_idx, val in enumerate(row):
            if not isinstance(val, str) or val not in VALID_CELL_STATES:
                raise ValueError(
                    f"grid[{r_idx}][{c_idx}]={val!r} must be one of {VALID_CELL_STATES}."
                )
            clean_row.append(val)
        clean_grid.append(clean_row)

    if not isinstance(target, (list, tuple)) or len(target) != 2:
        raise ValueError(f"target must be a 2-element [r, c] coordinate, got {target!r}.")
    tr, tc = target[0], target[1]
    if not is_int_not_bool(tr) or not (0 <= tr < rows):
        raise ValueError(f"target[0]={tr!r} must be an integer in 0..{rows - 1}.")
    if not is_int_not_bool(tc) or not (0 <= tc < cols):
        raise ValueError(f"target[1]={tc!r} must be an integer in 0..{cols - 1}.")
    if clean_grid[tr][tc] == CELL_VOID:
        raise ValueError(f"target ({tr}, {tc}) must be a playable hole, not 'void'.")

    return rows, cols, clean_grid, (tr, tc), variant


class PegsGame:
    """Mutable stateful Peg Solitaire board with strict bounds & rule guards."""

    def __init__(
        self,
        rows: int,
        cols: int,
        grid: list[list[str]],
        target: list[int] | tuple[int, int],
        variant: str = "custom",
        *,
        initial_peg_count: int | None = None,
    ) -> None:
        v_rows, v_cols, clean_grid, v_target, v_variant = validate_board_inputs(
            rows, cols, grid, target, variant=variant
        )
        self._rows = v_rows
        self._cols = v_cols
        self._grid = clean_grid
        self._target = v_target
        self._variant = v_variant
        self._hole_count = sum(
            1
            for row in clean_grid
            for cell in row
            if cell != CELL_VOID
        )
        self._peg_count = sum(
            1
            for row in clean_grid
            for cell in row
            if cell == CELL_PEG
        )
        if initial_peg_count is None:
            self._initial_peg_count = self._peg_count
        else:
            if not is_int_not_bool(initial_peg_count) or initial_peg_count < self._peg_count:
                raise ValueError(
                    f"initial_peg_count={initial_peg_count!r} must be an int >= {self._peg_count}."
                )
            self._initial_peg_count = initial_peg_count

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def target(self) -> tuple[int, int]:
        return self._target

    @property
    def hole_count(self) -> int:
        return self._hole_count

    @property
    def initial_peg_count(self) -> int:
        return self._initial_peg_count

    def peg_count(self) -> int:
        return self._peg_count

    def grid_copy(self) -> list[list[str]]:
        return [list(row) for row in self._grid]

    def copy(self) -> PegsGame:
        return PegsGame(
            self._rows,
            self._cols,
            self._grid,
            self._target,
            variant=self._variant,
            initial_peg_count=self._initial_peg_count,
        )

    def validate_cell_coords(self, r: Any, c: Any) -> str | None:
        """Return an error string if ``(r, c)`` is not an in-bounds non-bool int pair."""
        if not is_int_not_bool(r) or not (0 <= r < self._rows):
            return f"row r={r!r} must be an integer in 0..{self._rows - 1}."
        if not is_int_not_bool(c) or not (0 <= c < self._cols):
            return f"col c={c!r} must be an integer in 0..{self._cols - 1}."
        return None

    def _require_coords(self, r: Any, c: Any) -> tuple[int, int]:
        err = self.validate_cell_coords(r, c)
        if err is not None:
            raise ValueError(err)
        return int(r), int(c)

    def cell(self, r: int, c: int) -> str:
        """Return cell state ('void' | 'empty' | 'peg') at ``(r, c)``."""
        rr, cc = self._require_coords(r, c)
        return self._grid[rr][cc]

    def is_playable(self, r: int, c: int) -> bool:
        """Return True iff ``(r, c)`` is a playable hole (not 'void')."""
        return self.cell(r, c) != CELL_VOID

    def validate_jump(self, r: Any, c: Any, direction: Any) -> str | None:
        """Return None if ``(r, c, direction)`` is a legal orthogonal peg jump, else an error message."""
        coord_err = self.validate_cell_coords(r, c)
        if coord_err is not None:
            return coord_err
        if not isinstance(direction, str) or direction not in DIRECTIONS:
            return (
                f"Invalid direction {direction!r}; expected strict uppercase "
                "'U', 'D', 'L', or 'R'."
            )

        rr, cc = int(r), int(c)
        src_state = self._grid[rr][cc]
        if src_state == CELL_VOID:
            return f"Source cell ({rr}, {cc}) is void (non-playable)."
        if src_state == CELL_EMPTY:
            return f"Source cell ({rr}, {cc}) is an empty hole (no peg to jump)."

        dr, dc = DIRECTIONS[direction]
        mr, mc = rr + dr, cc + dc
        if not (0 <= mr < self._rows and 0 <= mc < self._cols):
            return (
                f"Jump from ({rr}, {cc}) '{direction}' goes out of bounds at "
                f"midpoint ({mr}, {mc})."
            )
        mid_state = self._grid[mr][mc]
        if mid_state == CELL_VOID:
            return f"Cannot jump over void cell ({mr}, {mc})."
        if mid_state == CELL_EMPTY:
            return f"Cannot jump over empty hole ({mr}, {mc}); must jump over a peg."

        er, ec = rr + 2 * dr, cc + 2 * dc
        if not (0 <= er < self._rows and 0 <= ec < self._cols):
            return (
                f"Jump from ({rr}, {cc}) '{direction}' lands out of bounds at "
                f"({er}, {ec})."
            )
        end_state = self._grid[er][ec]
        if end_state == CELL_VOID:
            return f"Cannot land on void cell ({er}, {ec})."
        if end_state == CELL_PEG:
            return f"Landing hole ({er}, {ec}) is already occupied by a peg."

        return None

    def apply_jump(
        self, r: int, c: int, direction: str
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """Execute a validated jump, returning ``((sr, sc), (mr, mc), (er, ec))``."""
        err = self.validate_jump(r, c, direction)
        if err is not None:
            raise ValueError(err)

        rr, cc = int(r), int(c)
        dr, dc = DIRECTIONS[direction]
        mr, mc = rr + dr, cc + dc
        er, ec = rr + 2 * dr, cc + 2 * dc

        self._grid[rr][cc] = CELL_EMPTY
        self._grid[mr][mc] = CELL_EMPTY
        self._grid[er][ec] = CELL_PEG
        self._peg_count -= 1
        return (rr, cc), (mr, mc), (er, ec)

    def legal_moves(self) -> list[tuple[int, int, str]]:
        """Return all currently legal ``(r, c, dir)`` jumps in deterministic order."""
        moves: list[tuple[int, int, str]] = []
        for r in range(self._rows):
            row = self._grid[r]
            for c in range(self._cols):
                if row[c] != CELL_PEG:
                    continue
                for direction in DIRECTION_ORDER:
                    if self.validate_jump(r, c, direction) is None:
                        moves.append((r, c, direction))
        return moves

    def is_solved(self) -> bool:
        """Return True iff exactly 1 peg remains and it rests on ``target``."""
        tr, tc = self._target
        return self._peg_count == 1 and self._grid[tr][tc] == CELL_PEG

    def is_deadlock(self) -> bool:
        """Return True iff not solved and 0 legal jumps remain."""
        return (not self.is_solved()) and len(self.legal_moves()) == 0
