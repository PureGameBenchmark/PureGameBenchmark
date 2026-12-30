"""Pure-Python stdlib Nonogram (Pattern) engine, DP line propagator, and unique solver."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

CELL_STATES: tuple[str, ...] = ("clear", "fill", "empty")
_STATE_TO_INT: dict[str, int] = {"clear": -1, "empty": 0, "fill": 1}


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class SolveResult:
    """Result of solving a Nonogram puzzle via DP line propagation + MRV backtracking."""

    solutions: list[list[list[int]]]
    count: int
    complete: bool
    aborted: bool
    branches: int
    prop_passes: int
    prop_waves: int


def compute_line_clue(line: Sequence[int | str]) -> list[int]:
    """Compute canonical run-length clue for a line; empty lines map strictly to ``[0]``."""
    runs: list[int] = []
    run = 0
    for cell in line:
        is_fill = cell == "fill" or (isinstance(cell, int) and not isinstance(cell, bool) and cell == 1)
        if is_fill:
            run += 1
        elif run > 0:
            runs.append(run)
            run = 0
    if run > 0:
        runs.append(run)
    return runs if runs else [0]


def compute_clues_from_grid(
    grid: Sequence[Sequence[int | str]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Compute canonical ``(row_clues, col_clues)`` from a 2D cell grid."""
    if not grid or not grid[0]:
        raise ValueError("grid must be non-empty.")
    rows = len(grid)
    cols = len(grid[0])
    for r, row in enumerate(grid):
        if len(row) != cols:
            raise ValueError(f"grid[{r}] length {len(row)} != {cols}.")
    row_clues = [compute_line_clue(grid[r]) for r in range(rows)]
    col_clues = [compute_line_clue([grid[r][c] for r in range(rows)]) for c in range(cols)]
    return row_clues, col_clues


def _validate_single_clue(raw_clue: Any, line_len: int, label: str) -> list[int]:
    if not isinstance(raw_clue, list) or len(raw_clue) == 0:
        raise ValueError(f"{label} must be a non-empty list of integers (use [0] for empty).")
    clue: list[int] = []
    for idx, val in enumerate(raw_clue):
        if not _is_int_not_bool(val):
            raise ValueError(f"{label}[{idx}]={val!r} must be an integer (not bool).")
        clue.append(int(val))

    if clue == [0]:
        return [0]
    for idx, val in enumerate(clue):
        if val <= 0:
            raise ValueError(
                f"{label}[{idx}]={val} invalid: 0 may only appear as canonical [0]."
            )
    min_span = sum(clue) + len(clue) - 1
    if min_span > line_len:
        raise ValueError(
            f"{label}={clue} requires at least {min_span} cells, exceeding line length {line_len}."
        )
    return clue


def validate_clues(
    rows: Any,
    cols: Any,
    row_clues: Any,
    col_clues: Any,
    *,
    require_sum_match: bool = True,
) -> tuple[list[list[int]], list[list[int]]]:
    """Validate Nonogram dimensions and canonical clues; return normalized copies."""
    if not _is_int_not_bool(rows) or rows <= 0:
        raise ValueError(f"rows={rows!r} must be a positive integer.")
    if not _is_int_not_bool(cols) or cols <= 0:
        raise ValueError(f"cols={cols!r} must be a positive integer.")
    if not isinstance(row_clues, list) or len(row_clues) != rows:
        raise ValueError(f"row_clues must be a list of length {rows}.")
    if not isinstance(col_clues, list) or len(col_clues) != cols:
        raise ValueError(f"col_clues must be a list of length {cols}.")

    norm_rows = [
        _validate_single_clue(row_clues[r], cols, f"row_clues[{r}]")
        for r in range(rows)
    ]
    norm_cols = [
        _validate_single_clue(col_clues[c], rows, f"col_clues[{c}]")
        for c in range(cols)
    ]

    row_total = sum(sum(c) for c in norm_rows)
    col_total = sum(sum(c) for c in norm_cols)
    if require_sum_match and row_total != col_total:
        raise ValueError(
            f"Total filled count mismatch: sum(row_clues)={row_total} != sum(col_clues)={col_total}."
        )
    return norm_rows, norm_cols


def propagate_line(
    clue: Sequence[int], line: Sequence[int]
) -> tuple[list[int] | None, bool]:
    """Exact DP line propagator over (-1=unknown, 0=empty, 1=fill).

    Returns ``(new_line, changed)``, or ``(None, False)`` if the line is inconsistent.
    """
    length = len(line)
    if len(clue) == 1 and clue[0] == 0:
        if any(v == 1 for v in line):
            return None, False
        changed = any(v == -1 for v in line)
        return ([0] * length if changed else list(line)), changed

    k = len(clue)
    if sum(clue) + k - 1 > length:
        return None, False

    fill_pref = [0] * (length + 1)
    empty_pref = [0] * (length + 1)
    for i, val in enumerate(line):
        fill_pref[i + 1] = fill_pref[i] + (1 if val == 1 else 0)
        empty_pref[i + 1] = empty_pref[i] + (1 if val == 0 else 0)

    # pref[j][p]: blocks 0..j-1 fit inside line[0..p-1] with uncovered cells != 1.
    pref: list[list[bool]] = [[fill_pref[p] == 0 for p in range(length + 1)]]
    for j in range(1, k + 1):
        b = clue[j - 1]
        prev_pref = pref[j - 1]
        cur = [False] * (length + 1)
        for p in range(1, length + 1):
            if cur[p - 1] and line[p - 1] != 1:
                cur[p] = True
                continue
            if j == 1:
                if (
                    p >= b
                    and empty_pref[p] == empty_pref[p - b]
                    and prev_pref[p - b]
                ):
                    cur[p] = True
            else:
                if (
                    p >= b + 1
                    and empty_pref[p] == empty_pref[p - b]
                    and line[p - b - 1] != 1
                    and prev_pref[p - b - 1]
                ):
                    cur[p] = True
        pref.append(cur)

    if not pref[k][length]:
        return None, False

    # suff[j][p]: blocks j..k-1 fit inside line[p..length-1] with uncovered cells != 1.
    total_fill = fill_pref[length]
    suff: list[list[bool]] = [[False] * (length + 1) for _ in range(k + 1)]
    suff_last = suff[k]
    for p in range(length + 1):
        suff_last[p] = fill_pref[p] == total_fill

    for j in range(k - 1, -1, -1):
        b = clue[j]
        next_suff = suff[j + 1]
        cur = suff[j]
        for p in range(length - 1, -1, -1):
            if cur[p + 1] and line[p] != 1:
                cur[p] = True
                continue
            if j == k - 1:
                if (
                    p + b <= length
                    and empty_pref[p + b] == empty_pref[p]
                    and next_suff[p + b]
                ):
                    cur[p] = True
            else:
                if (
                    p + b + 1 <= length
                    and empty_pref[p + b] == empty_pref[p]
                    and line[p + b] != 1
                    and next_suff[p + b + 1]
                ):
                    cur[p] = True

    diff_one = [0] * (length + 1)
    for j in range(k):
        b = clue[j]
        pref_j = pref[j]
        suff_next = suff[j + 1]
        for s in range(0, length - b + 1):
            if empty_pref[s + b] != empty_pref[s]:
                continue
            if j == 0:
                if not pref_j[s]:
                    continue
            else:
                if s == 0 or line[s - 1] == 1 or not pref_j[s - 1]:
                    continue

            if j == k - 1:
                if not suff_next[s + b]:
                    continue
            else:
                if s + b >= length or line[s + b] == 1 or not suff_next[s + b + 1]:
                    continue

            diff_one[s] += 1
            diff_one[s + b] -= 1

    out = list(line)
    changed = False
    run_one = 0
    for i in range(length):
        run_one += diff_one[i]
        can_one = run_one > 0
        if line[i] != 1:
            can_zero = False
            for j in range(k + 1):
                if pref[j][i] and suff[j][i + 1]:
                    can_zero = True
                    break
        else:
            can_zero = False

        if not can_one and not can_zero:
            return None, False
        if can_one and not can_zero:
            new_val = 1
        elif can_zero and not can_one:
            new_val = 0
        else:
            new_val = -1

        if new_val != line[i]:
            out[i] = new_val
            changed = True

    return out, changed


def count_solutions(
    rows: int,
    cols: int,
    row_clues: Sequence[Sequence[int]],
    col_clues: Sequence[Sequence[int]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
    node_limit: int | None = None,
) -> SolveResult:
    """Count Nonogram solutions up to ``limit`` using DP line propagation + MRV backtracking.

    Never claims ``complete=True`` or ``count=1`` when aborted by deadline or node limit.
    """
    if limit <= 0:
        raise ValueError(f"limit must be >= 1, got {limit}.")

    norm_rows, norm_cols = validate_clues(
        rows,
        cols,
        [list(c) for c in row_clues],
        [list(c) for c in col_clues],
        require_sum_match=False,
    )
    row_tuples = [tuple(c) for c in norm_rows]
    col_tuples = [tuple(c) for c in norm_cols]
    row_sums = [sum(c) for c in row_tuples]
    col_sums = [sum(c) for c in col_tuples]
    if sum(row_sums) != sum(col_sums):
        return SolveResult(
            solutions=[],
            count=0,
            complete=True,
            aborted=False,
            branches=0,
            prop_passes=0,
            prop_waves=0,
        )

    line_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[tuple[int, ...] | None, bool]] = {}

    def _propagate_cached(
        clue_t: tuple[int, ...], line_vals: tuple[int, ...]
    ) -> tuple[tuple[int, ...] | None, bool]:
        key = (clue_t, line_vals)
        cached = line_cache.get(key)
        if cached is not None:
            return cached
        res_line, changed = propagate_line(clue_t, line_vals)
        res = (tuple(res_line) if res_line is not None else None, changed)
        if len(line_cache) < 32768:
            line_cache[key] = res
        return res

    prop_passes = 0
    root_waves = 0
    branches = 0
    aborted = False
    solutions: list[list[list[int]]] = []

    def _propagate_board(
        board: list[list[int]],
        initial_lines: list[tuple[int, int]],
        *,
        count_waves: bool,
    ) -> bool:
        nonlocal prop_passes, root_waves, aborted
        wave = list(dict.fromkeys(initial_lines))
        while wave:
            if deadline_mono is not None and time.monotonic() > deadline_mono:
                aborted = True
                return False
            if count_waves:
                root_waves += 1
            next_wave_set: set[tuple[int, int]] = set()
            next_wave: list[tuple[int, int]] = []
            for is_col, idx in wave:
                prop_passes += 1
                if is_col == 0:
                    line_t = tuple(board[idx])
                    new_t, changed = _propagate_cached(row_tuples[idx], line_t)
                    if new_t is None:
                        return False
                    if changed:
                        row_list = board[idx]
                        for c in range(cols):
                            if row_list[c] != new_t[c]:
                                row_list[c] = new_t[c]
                                key = (1, c)
                                if key not in next_wave_set:
                                    next_wave_set.add(key)
                                    next_wave.append(key)
                else:
                    line_t = tuple(board[r][idx] for r in range(rows))
                    new_t, changed = _propagate_cached(col_tuples[idx], line_t)
                    if new_t is None:
                        return False
                    if changed:
                        for r in range(rows):
                            if board[r][idx] != new_t[r]:
                                board[r][idx] = new_t[r]
                                key = (0, r)
                                if key not in next_wave_set:
                                    next_wave_set.add(key)
                                    next_wave.append(key)
            wave = next_wave
        return True

    def _grid_matches_clues(board: list[list[int]]) -> bool:
        for r in range(rows):
            if compute_line_clue(board[r]) != norm_rows[r]:
                return False
        for c in range(cols):
            if compute_line_clue([board[r][c] for r in range(rows)]) != norm_cols[c]:
                return False
        return True

    def _pick_mrv_cell(board: list[list[int]]) -> tuple[int, int] | None:
        row_unk = [sum(1 for v in board[r] if v == -1) for r in range(rows)]
        col_unk = [sum(1 for r in range(rows) if board[r][c] == -1) for c in range(cols)]
        best_score: tuple[int, int, int, int, int] | None = None
        best_cell: tuple[int, int] | None = None
        for r in range(rows):
            if row_unk[r] == 0:
                continue
            ru = row_unk[r]
            rs = row_sums[r]
            for c in range(cols):
                if board[r][c] != -1:
                    continue
                cu = col_unk[c]
                cs = col_sums[c]
                score = (min(ru, cu), ru + cu, -(rs + cs), r, c)
                if best_score is None or score < best_score:
                    best_score = score
                    best_cell = (r, c)
        return best_cell

    def _search(board: list[list[int]]) -> None:
        nonlocal branches, aborted
        if aborted or len(solutions) >= limit:
            return
        if deadline_mono is not None and time.monotonic() > deadline_mono:
            aborted = True
            return

        cell = _pick_mrv_cell(board)
        if cell is None:
            if _grid_matches_clues(board):
                solutions.append([list(row) for row in board])
            return

        if node_limit is not None and branches >= node_limit:
            aborted = True
            return

        r, c = cell
        branches += 1
        # Try 1 (fill) first when line clues suggest dense cell, else 0; both are always explored unless limit reached.
        prefer_fill = (row_sums[r] * cols + col_sums[c] * rows) >= rows * cols
        order = (1, 0) if prefer_fill else (0, 1)

        for val in order:
            if aborted or len(solutions) >= limit:
                return
            child = [list(row) for row in board]
            child[r][c] = val
            if _propagate_board(child, [(0, r), (1, c)], count_waves=False):
                _search(child)

    init_board = [[-1] * cols for _ in range(rows)]
    all_lines = [(0, r) for r in range(rows)] + [(1, c) for c in range(cols)]
    if _propagate_board(init_board, all_lines, count_waves=True):
        _search(init_board)

    return SolveResult(
        solutions=solutions,
        count=len(solutions),
        complete=not aborted,
        aborted=aborted,
        branches=branches,
        prop_passes=prop_passes,
        prop_waves=root_waves,
    )


class PatternGame:
    """Stateful Nonogram board tracking cell marks and line clue satisfaction."""

    def __init__(
        self,
        rows: int,
        cols: int,
        row_clues: Sequence[Sequence[int]],
        col_clues: Sequence[Sequence[int]],
    ) -> None:
        norm_rows, norm_cols = validate_clues(
            rows, cols, [list(c) for c in row_clues], [list(c) for c in col_clues]
        )
        self.rows: int = int(rows)
        self.cols: int = int(cols)
        self._row_clues: list[list[int]] = norm_rows
        self._col_clues: list[list[int]] = norm_cols
        self.target_filled_count: int = sum(sum(c) for c in norm_rows)
        self._grid: list[list[str]] = [["clear"] * self.cols for _ in range(self.rows)]

    def validate_cell_coords(self, r: Any, c: Any) -> str | None:
        if not _is_int_not_bool(r) or not (0 <= r < self.rows):
            return f"r={r!r} must be an integer in 0..{self.rows - 1}."
        if not _is_int_not_bool(c) or not (0 <= c < self.cols):
            return f"c={c!r} must be an integer in 0..{self.cols - 1}."
        return None

    def cell_state(self, r: int, c: int) -> str:
        return self._grid[r][c]

    def set_cell(self, r: int, c: int, state: str) -> str:
        if state not in _STATE_TO_INT:
            raise ValueError(f"Invalid cell state {state!r}; expected one of {CELL_STATES}.")
        prev = self._grid[r][c]
        self._grid[r][c] = state
        return prev

    def grid_copy(self) -> list[list[str]]:
        return [list(row) for row in self._grid]

    def row_clues_copy(self) -> list[list[int]]:
        return [list(c) for c in self._row_clues]

    def col_clues_copy(self) -> list[list[int]]:
        return [list(c) for c in self._col_clues]

    def row_satisfied(self) -> list[bool]:
        return [
            compute_line_clue(self._grid[r]) == self._row_clues[r]
            for r in range(self.rows)
        ]

    def col_satisfied(self) -> list[bool]:
        return [
            compute_line_clue([self._grid[r][c] for r in range(self.rows)])
            == self._col_clues[c]
            for c in range(self.cols)
        ]

    def filled_count(self) -> int:
        return sum(1 for row in self._grid for v in row if v == "fill")

    def empty_count(self) -> int:
        return sum(1 for row in self._grid for v in row if v == "empty")

    def clear_count(self) -> int:
        return sum(1 for row in self._grid for v in row if v == "clear")

    def is_solved(self) -> bool:
        return all(self.row_satisfied()) and all(self.col_satisfied())
