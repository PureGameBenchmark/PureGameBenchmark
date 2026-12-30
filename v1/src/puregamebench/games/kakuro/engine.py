"""Clean-room Kakuro engine, payload validator, and exact bitmask GAC + MRV solver."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Literal

from puregamebench.games._solvers.union_find import UnionFind

ALL_DIGITS_MASK: int = (1 << 9) - 1  # bits 0..8 encode digits 1..9

MIN_SUM: tuple[int, ...] = tuple(n * (n + 1) // 2 for n in range(10))
MAX_SUM: tuple[int, ...] = tuple(n * (19 - n) // 2 for n in range(10))

_BIT_TO_DIGIT: dict[int, int] = {1 << (d - 1): d for d in range(1, 10)}
_CLUE_KEYS: frozenset[str] = frozenset({"across", "down"})


def _build_sum_masks() -> dict[tuple[int, int], tuple[int, ...]]:
    buckets: dict[tuple[int, int], list[int]] = {}
    for mask in range(1, 1 << 9):
        length = mask.bit_count()
        total = 0
        m = mask
        while m:
            bit = m & -m
            total += _BIT_TO_DIGIT[bit]
            m ^= bit
        buckets.setdefault((length, total), []).append(mask)
    return {key: tuple(vals) for key, vals in sorted(buckets.items())}


SUM_MASKS: dict[tuple[int, int], tuple[int, ...]] = _build_sum_masks()

Direction = Literal["across", "down"]
CellSpec = dict[str, int] | None


def is_int_not_bool(value: Any) -> bool:
    """Return True iff ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class KakuroRun:
    """One contiguous horizontal (across) or vertical (down) sequence of white cells."""

    direction: Direction
    clue_r: int
    clue_c: int
    target: int
    cells: tuple[tuple[int, int], ...]

    @property
    def length(self) -> int:
        return len(self.cells)


@dataclass(frozen=True)
class SolveResult:
    """Outcome of ``count_solutions`` with exact completion status."""

    count: int
    prop_waves: int
    branches: int
    completed: bool
    solutions: tuple[tuple[tuple[int, ...], ...], ...] = ()


def validate_payload(
    rows: Any,
    cols: Any,
    cells: Any,
) -> tuple[list[list[CellSpec]], tuple[KakuroRun, ...], tuple[tuple[int, int], ...]]:
    """Validate Kakuro payload invariants and derive canonical runs and white cells.

    Invariants enforced:
    - ``rows`` and ``cols`` are non-bool integers ``>= 3``.
    - ``cells`` is a ``rows x cols`` list of lists.
    - Every cell is ``None`` (white), ``{}`` (solid wall), or ``{"across"?: int, "down"?: int}``
      with non-bool integer clue sums and no absent/``None``/extra keys.
    - Row 0 and column 0 contain only dark (non-``None``) cells.
    - Every maximal horizontal/vertical white run has ``2 <= len <= 9`` and a matching
      clue cell directly left (``across``) or directly above (``down``) with a valid sum.
    - No orphan/dangling ``across`` or ``down`` clue without an adjacent white run.
    - Every white cell belongs to exactly 1 across run and 1 down run.
    - All white cells form a single 4-connected component (verified via ``UnionFind``).
    """
    if not is_int_not_bool(rows) or not is_int_not_bool(cols):
        raise ValueError("rows and cols must be non-bool integers.")
    if rows < 3 or cols < 3:
        raise ValueError(f"Board dimensions must be at least 3x3, got {rows}x{cols}.")
    if not isinstance(cells, list) or len(cells) != rows:
        raise ValueError(f"cells must be a list of length {rows}.")

    canonical: list[list[CellSpec]] = []
    white_cells: list[tuple[int, int]] = []

    for r in range(rows):
        row = cells[r]
        if not isinstance(row, list) or len(row) != cols:
            raise ValueError(f"cells[{r}] must be a list of length {cols}.")
        canon_row: list[CellSpec] = []
        for c in range(cols):
            cell = row[c]
            if cell is None:
                if r == 0 or c == 0:
                    raise ValueError(
                        f"Border cell ({r}, {c}) in row 0 / col 0 must be a dark or clue cell."
                    )
                canon_row.append(None)
                white_cells.append((r, c))
            elif isinstance(cell, dict):
                extra = set(cell.keys()) - _CLUE_KEYS
                if extra:
                    raise ValueError(
                        f"Cell ({r}, {c}) has unexpected clue keys: {sorted(extra)}."
                    )
                clean: dict[str, int] = {}
                for k in ("across", "down"):
                    if k in cell:
                        v = cell[k]
                        if not is_int_not_bool(v):
                            raise ValueError(
                                f"Cell ({r}, {c})[{k!r}] must be a non-bool integer, got {v!r}."
                            )
                        if v < MIN_SUM[2] or v > MAX_SUM[9]:
                            raise ValueError(
                                f"Cell ({r}, {c})[{k!r}]={v} is outside valid sum range "
                                f"{MIN_SUM[2]}..{MAX_SUM[9]}."
                            )
                        clean[k] = v
                canon_row.append(clean)
            else:
                raise ValueError(
                    f"Cell ({r}, {c}) must be None or a dict, got {type(cell).__name__}."
                )
        canonical.append(canon_row)

    if not white_cells:
        raise ValueError("Board must contain at least one fillable white cell.")

    # Verify single 4-connected component of white cells via UnionFind.
    white_set = set(white_cells)
    uf: UnionFind[tuple[int, int]] = UnionFind(white_cells)
    for r, c in white_cells:
        if (r + 1, c) in white_set:
            uf.union((r, c), (r + 1, c))
        if (r, c + 1) in white_set:
            uf.union((r, c), (r, c + 1))
    if uf.component_count() != 1:
        raise ValueError(
            f"White cells must form a single 4-connected component, "
            f"found {uf.component_count()} components."
        )

    across_runs: list[KakuroRun] = []
    across_owner: dict[tuple[int, int], int] = {}
    used_across_clues: set[tuple[int, int]] = set()

    for r in range(1, rows):
        c = 1
        while c < cols:
            if canonical[r][c] is not None:
                c += 1
                continue
            start_c = c
            coords: list[tuple[int, int]] = []
            while c < cols and canonical[r][c] is None:
                coords.append((r, c))
                c += 1
            length = len(coords)
            if length < 2 or length > 9:
                raise ValueError(
                    f"Across run starting at ({r}, {start_c}) has invalid length {length} "
                    "(must be 2..9)."
                )
            clue_c = start_c - 1
            clue_cell = canonical[r][clue_c]
            if not isinstance(clue_cell, dict) or "across" not in clue_cell:
                raise ValueError(
                    f"Missing 'across' clue at ({r}, {clue_c}) for run length {length}."
                )
            target = clue_cell["across"]
            if target < MIN_SUM[length] or target > MAX_SUM[length]:
                raise ValueError(
                    f"Across clue at ({r}, {clue_c})={target} invalid for run length {length} "
                    f"(expected {MIN_SUM[length]}..{MAX_SUM[length]})."
                )
            run_idx = len(across_runs)
            across_runs.append(
                KakuroRun(
                    direction="across",
                    clue_r=r,
                    clue_c=clue_c,
                    target=target,
                    cells=tuple(coords),
                )
            )
            used_across_clues.add((r, clue_c))
            for coord in coords:
                across_owner[coord] = run_idx

    down_runs: list[KakuroRun] = []
    down_owner: dict[tuple[int, int], int] = {}
    used_down_clues: set[tuple[int, int]] = set()

    for c in range(1, cols):
        r = 1
        while r < rows:
            if canonical[r][c] is not None:
                r += 1
                continue
            start_r = r
            coords = []
            while r < rows and canonical[r][c] is None:
                coords.append((r, c))
                r += 1
            length = len(coords)
            if length < 2 or length > 9:
                raise ValueError(
                    f"Down run starting at ({start_r}, {c}) has invalid length {length} "
                    "(must be 2..9)."
                )
            clue_r = start_r - 1
            clue_cell = canonical[clue_r][c]
            if not isinstance(clue_cell, dict) or "down" not in clue_cell:
                raise ValueError(
                    f"Missing 'down' clue at ({clue_r}, {c}) for run length {length}."
                )
            target = clue_cell["down"]
            if target < MIN_SUM[length] or target > MAX_SUM[length]:
                raise ValueError(
                    f"Down clue at ({clue_r}, {c})={target} invalid for run length {length} "
                    f"(expected {MIN_SUM[length]}..{MAX_SUM[length]})."
                )
            run_idx = len(down_runs)
            down_runs.append(
                KakuroRun(
                    direction="down",
                    clue_r=clue_r,
                    clue_c=c,
                    target=target,
                    cells=tuple(coords),
                )
            )
            used_down_clues.add((clue_r, c))
            for coord in coords:
                down_owner[coord] = run_idx

    # Ensure no dangling/orphan clue keys exist anywhere on the grid.
    for r in range(rows):
        for c in range(cols):
            cell = canonical[r][c]
            if not isinstance(cell, dict):
                continue
            if "across" in cell and (r, c) not in used_across_clues:
                raise ValueError(f"Orphan 'across' clue at ({r}, {c}) with no white run right.")
            if "down" in cell and (r, c) not in used_down_clues:
                raise ValueError(f"Orphan 'down' clue at ({r}, {c}) with no white run below.")

    # Every white cell belongs to exactly 1 across run and 1 down run.
    if len(across_owner) != len(white_cells) or len(down_owner) != len(white_cells):
        raise ValueError("Every white cell must belong to both an across run and a down run.")

    across_runs.sort(key=lambda run: (run.clue_r, run.clue_c))
    down_runs.sort(key=lambda run: (run.clue_r, run.clue_c))
    return canonical, tuple(across_runs + down_runs), tuple(white_cells)


def _filter_run_gac(
    cands: list[int],
    cell_ids: tuple[int, ...],
    target: int,
) -> tuple[bool, list[int]]:
    """Enforce exact Generalized Arc Consistency (AllDifferent + Sum == target) on one run.

    Returns ``(consistent, changed_cell_ids)``.
    """
    fixed_mask = 0
    fixed_sum = 0
    free_ids: list[int] = []

    for cid in cell_ids:
        m = cands[cid]
        if m == 0:
            return False, []
        if (m & (m - 1)) == 0:
            if fixed_mask & m:
                return False, []
            fixed_mask |= m
            fixed_sum += _BIT_TO_DIGIT[m]
        else:
            free_ids.append(cid)

    rem_len = len(free_ids)
    rem_sum = target - fixed_sum

    if rem_len == 0:
        return rem_sum == 0, []
    if rem_sum < MIN_SUM[rem_len] or rem_sum > MAX_SUM[rem_len]:
        return False, []

    if rem_len == 1:
        bit = 1 << (rem_sum - 1)
        if fixed_mask & bit:
            return False, []
        cid = free_ids[0]
        if not (cands[cid] & bit):
            return False, []
        if cands[cid] != bit:
            cands[cid] = bit
            return True, [cid]
        return True, []

    combos = SUM_MASKS.get((rem_len, rem_sum))
    if not combos:
        return False, []

    avail_mask = ALL_DIGITS_MASK ^ fixed_mask
    fm: list[int] = []
    union_free = 0
    for cid in free_ids:
        masked = cands[cid] & avail_mask
        if masked == 0:
            return False, []
        fm.append(masked)
        union_free |= masked

    if rem_len == 2:
        a, b = fm[0], fm[1]
        out0 = 0
        out1 = 0
        for combo in combos:
            if (combo & union_free) != combo:
                continue
            b0 = combo & -combo
            b1 = combo ^ b0
            if (a & b0) and (b & b1):
                out0 |= b0
                out1 |= b1
            if (a & b1) and (b & b0):
                out0 |= b1
                out1 |= b0
        if out0 == 0 or out1 == 0:
            return False, []
        changed: list[int] = []
        c0, c1 = free_ids[0], free_ids[1]
        if cands[c0] != out0:
            cands[c0] = out0
            changed.append(c0)
        if cands[c1] != out1:
            cands[c1] = out1
            changed.append(c1)
        return True, changed

    if rem_len == 3:
        a, b, c = fm[0], fm[1], fm[2]
        out0 = 0
        out1 = 0
        out2 = 0
        for combo in combos:
            if (combo & union_free) != combo:
                continue
            b0 = combo & -combo
            rem = combo ^ b0
            b1 = rem & -rem
            b2 = rem ^ b1
            if a & b0:
                if (b & b1) and (c & b2):
                    out0 |= b0
                    out1 |= b1
                    out2 |= b2
                if (b & b2) and (c & b1):
                    out0 |= b0
                    out1 |= b2
                    out2 |= b1
            if a & b1:
                if (b & b0) and (c & b2):
                    out0 |= b1
                    out1 |= b0
                    out2 |= b2
                if (b & b2) and (c & b0):
                    out0 |= b1
                    out1 |= b2
                    out2 |= b0
            if a & b2:
                if (b & b0) and (c & b1):
                    out0 |= b2
                    out1 |= b0
                    out2 |= b1
                if (b & b1) and (c & b0):
                    out0 |= b2
                    out1 |= b1
                    out2 |= b0
        if out0 == 0 or out1 == 0 or out2 == 0:
            return False, []
        changed = []
        c0, c1, c2 = free_ids[0], free_ids[1], free_ids[2]
        if cands[c0] != out0:
            cands[c0] = out0
            changed.append(c0)
        if cands[c1] != out1:
            cands[c1] = out1
            changed.append(c1)
        if cands[c2] != out2:
            cands[c2] = out2
            changed.append(c2)
        return True, changed

    # General exact bipartite support enumeration for 4 <= rem_len <= 9.
    order = sorted(range(rem_len), key=lambda idx: fm[idx].bit_count())
    out = [0] * rem_len

    for combo in combos:
        if (combo & union_free) != combo:
            continue
        allowed = [0] * rem_len
        possible = True
        already_covered = True
        for pos in range(rem_len):
            slot = order[pos]
            a_mask = fm[slot] & combo
            if a_mask == 0:
                possible = False
                break
            allowed[pos] = a_mask
            if (out[slot] & a_mask) != a_mask:
                already_covered = False
        if not possible or already_covered:
            continue

        # Sound & complete memoized DFS: `used` uniquely determines `pos == used.bit_count()`.
        # First visit explores every valid bit without short-circuiting so `out` captures
        # all edges participating in at least one perfect matching for this `combo`.
        memo: dict[int, bool] = {}

        def _match(pos: int, used: int) -> bool:
            if pos == rem_len:
                return True
            cached = memo.get(used)
            if cached is not None:
                return cached
            opts = allowed[pos] & ~used
            any_ok = False
            slot_bits = 0
            while opts:
                bit = opts & -opts
                opts ^= bit
                if _match(pos + 1, used | bit):
                    slot_bits |= bit
                    any_ok = True
            if slot_bits:
                out[order[pos]] |= slot_bits
            memo[used] = any_ok
            return any_ok

        _match(0, 0)

    changed = []
    for idx in range(rem_len):
        new_mask = out[idx]
        if new_mask == 0:
            return False, []
        cid = free_ids[idx]
        if cands[cid] != new_mask:
            cands[cid] = new_mask
            changed.append(cid)
    return True, changed


def _propagate_fixpoint(
    cands: list[int],
    initial_dirty: set[int],
    run_cell_ids: list[tuple[int, ...]],
    run_targets: list[int],
    cell_to_runs: list[tuple[int, int]],
) -> tuple[bool, int]:
    """Propagate exact bitmask sum-combination constraints to fixpoint."""
    dirty = initial_dirty
    waves = 0
    while dirty:
        next_dirty: set[int] = set()
        wave_changed = False
        for ri in sorted(dirty):
            ok, changed_cells = _filter_run_gac(cands, run_cell_ids[ri], run_targets[ri])
            if not ok:
                return False, waves
            if changed_cells:
                wave_changed = True
                for cid in changed_cells:
                    r0, r1 = cell_to_runs[cid]
                    if r0 != ri:
                        next_dirty.add(r0)
                    if r1 != ri:
                        next_dirty.add(r1)
        if wave_changed:
            waves += 1
        dirty = next_dirty
    return True, waves


def count_solutions(
    rows: int,
    cols: int,
    cells: list[list[CellSpec]],
    limit: int = 2,
    node_limit: int = 50_000,
    deadline_mono: float | None = None,
) -> SolveResult:
    """Count solutions up to ``limit`` using bitmask GAC propagation + MRV backtracking.

    If ``node_limit`` or ``deadline_mono`` interrupts the search before proving either
    exhaustion or ``count >= limit``, returns ``completed=False``.
    """
    _, runs, white_cells = validate_payload(rows, cols, cells)
    if not is_int_not_bool(limit):
        raise ValueError("limit must be a non-bool integer.")
    if not is_int_not_bool(node_limit) or node_limit < 0:
        raise ValueError("node_limit must be a non-negative integer.")
    if limit <= 0:
        return SolveResult(count=0, prop_waves=0, branches=0, completed=True, solutions=())

    n_white = len(white_cells)
    coord_to_id = {coord: idx for idx, coord in enumerate(white_cells)}
    run_cell_ids = [tuple(coord_to_id[rc] for rc in run.cells) for run in runs]
    run_targets = [run.target for run in runs]

    adj_lists: list[list[int]] = [[] for _ in range(n_white)]
    for ri, cids in enumerate(run_cell_ids):
        for cid in cids:
            adj_lists[cid].append(ri)
    cell_to_runs: list[tuple[int, int]] = [(pair[0], pair[1]) for pair in adj_lists]

    root_cands = [ALL_DIGITS_MASK] * n_white
    ok, total_waves = _propagate_fixpoint(
        root_cands,
        set(range(len(runs))),
        run_cell_ids,
        run_targets,
        cell_to_runs,
    )
    if not ok:
        return SolveResult(
            count=0,
            prop_waves=total_waves,
            branches=0,
            completed=True,
            solutions=(),
        )

    solutions: list[tuple[tuple[int, ...], ...]] = []
    branches = 0
    nodes = 0
    completed = True

    def _extract_solution(cands: list[int]) -> tuple[tuple[int, ...], ...]:
        grid = [[0] * cols for _ in range(rows)]
        for cid, (r, c) in enumerate(white_cells):
            grid[r][c] = _BIT_TO_DIGIT[cands[cid]]
        # Defensive check against all run sums & uniqueness.
        for run in runs:
            seen = 0
            total = 0
            for r, c in run.cells:
                d = grid[r][c]
                bit = 1 << (d - 1)
                if seen & bit:
                    raise RuntimeError("Internal solver error: duplicate digit in run.")
                seen |= bit
                total += d
            if total != run.target:
                raise RuntimeError("Internal solver error: run sum mismatch.")
        return tuple(tuple(row) for row in grid)

    def _pick_mrv_cell(cands: list[int]) -> int:
        best_cid = -1
        best_key: tuple[int, int, int, int] = (10, 10, 20, n_white)
        for cid in range(n_white):
            m = cands[cid]
            cnt = m.bit_count()
            if cnt <= 1:
                continue
            r0, r1 = cell_to_runs[cid]
            u0 = sum(1 for x in run_cell_ids[r0] if cands[x].bit_count() > 1)
            u1 = sum(1 for x in run_cell_ids[r1] if cands[x].bit_count() > 1)
            lo = u0 if u0 < u1 else u1
            key = (cnt, lo, u0 + u1, cid)
            if key < best_key:
                best_key = key
                best_cid = cid
                if cnt == 2 and lo <= 2:
                    break
        return best_cid

    def _search(cands: list[int]) -> None:
        nonlocal total_waves, branches, nodes, completed
        if len(solutions) >= limit or not completed:
            return

        cid = _pick_mrv_cell(cands)
        if cid == -1:
            solutions.append(_extract_solution(cands))
            return

        if nodes >= node_limit:
            completed = False
            return
        if deadline_mono is not None and (nodes & 63) == 0 and time.monotonic() > deadline_mono:
            completed = False
            return

        branches += 1
        mask = cands[cid]
        r0, r1 = cell_to_runs[cid]
        while mask:
            bit = mask & -mask
            mask ^= bit
            nodes += 1
            if nodes > node_limit:
                completed = False
                return
            if deadline_mono is not None and (nodes & 63) == 0 and time.monotonic() > deadline_mono:
                completed = False
                return
            child = cands.copy()
            child[cid] = bit
            ok_child, w = _propagate_fixpoint(
                child, {r0, r1}, run_cell_ids, run_targets, cell_to_runs
            )
            total_waves += w
            if ok_child:
                _search(child)
                if len(solutions) >= limit or not completed:
                    return

    _search(root_cands)
    return SolveResult(
        count=len(solutions),
        prop_waves=total_waves,
        branches=branches,
        completed=completed,
        solutions=tuple(solutions),
    )


class KakuroGame:
    """Mutable game state for a single Kakuro puzzle attempt."""

    def __init__(
        self,
        rows: int,
        cols: int,
        cells: list[list[CellSpec]],
    ) -> None:
        canonical, runs, white_cells = validate_payload(rows, cols, cells)
        self.rows: int = rows
        self.cols: int = cols
        self._cells: list[list[CellSpec]] = canonical
        self.runs: tuple[KakuroRun, ...] = runs
        self.white_cells: tuple[tuple[int, int], ...] = white_cells
        self._white_set: frozenset[tuple[int, int]] = frozenset(white_cells)
        self._grid: list[list[int]] = [[0] * cols for _ in range(rows)]

    def is_in_bounds(self, r: Any, c: Any) -> bool:
        return (
            is_int_not_bool(r)
            and is_int_not_bool(c)
            and 0 <= r < self.rows
            and 0 <= c < self.cols
        )

    def is_white(self, r: int, c: int) -> bool:
        return (r, c) in self._white_set

    def get_cell_spec(self, r: int, c: int) -> CellSpec:
        cell = self._cells[r][c]
        return dict(cell) if cell is not None else None

    def cells_copy(self) -> list[list[CellSpec]]:
        return [
            [dict(cell) if cell is not None else None for cell in row]
            for row in self._cells
        ]

    def grid_copy(self) -> list[list[int]]:
        return [row.copy() for row in self._grid]

    def get_value(self, r: int, c: int) -> int:
        return self._grid[r][c]

    def set_value(self, r: int, c: int, value: int) -> int:
        if not self.is_in_bounds(r, c) or not self.is_white(r, c):
            raise ValueError(f"({r}, {c}) is not a fillable white cell.")
        if not is_int_not_bool(value) or not (0 <= value <= 9):
            raise ValueError(f"value must be an integer in 0..9, got {value!r}.")
        prev = self._grid[r][c]
        self._grid[r][c] = value
        return prev

    def clear_all(self) -> list[dict[str, int]]:
        """Clear all filled white cells back to 0 and return the delta list."""
        cleared: list[dict[str, int]] = []
        for r, c in self.white_cells:
            prev = self._grid[r][c]
            if prev != 0:
                self._grid[r][c] = 0
                cleared.append({"r": r, "c": c, "value": 0, "prev": prev})
        return cleared

    def filled_count(self) -> int:
        return sum(1 for r, c in self.white_cells if self._grid[r][c] != 0)

    def total_white(self) -> int:
        return len(self.white_cells)

    def evaluate_runs_detailed(
        self,
    ) -> tuple[list[dict[str, Any]], list[list[int]], list[tuple[KakuroRun, int, int, list[str]]]]:
        """Evaluate every run for satisfaction and conflicts.

        Returns ``(run_statuses, conflict_coords, detailed_runs)`` where each item in
        ``run_statuses`` matches snapshot schema
        ``{dir, r, c, length, sum, satisfied, conflict}``.
        """
        run_statuses: list[dict[str, Any]] = []
        detailed: list[tuple[KakuroRun, int, int, list[str]]] = []
        conflict_set: set[tuple[int, int]] = set()

        for run in self.runs:
            digit_cells: dict[int, list[tuple[int, int]]] = {}
            filled_coords: list[tuple[int, int]] = []
            current_sum = 0
            empty_count = 0

            for r, c in run.cells:
                v = self._grid[r][c]
                if v == 0:
                    empty_count += 1
                else:
                    current_sum += v
                    filled_coords.append((r, c))
                    digit_cells.setdefault(v, []).append((r, c))

            reasons: list[str] = []
            dup_digits = sorted(d for d, coords in digit_cells.items() if len(coords) > 1)
            if dup_digits:
                reasons.append("duplicate " + "/".join(str(d) for d in dup_digits))
                for d in dup_digits:
                    conflict_set.update(digit_cells[d])

            if current_sum > run.target:
                reasons.append(f"over sum {current_sum} > {run.target}")
                conflict_set.update(filled_coords)
            elif empty_count == 0 and current_sum != run.target:
                reasons.append(f"wrong sum {current_sum} != {run.target}")
                conflict_set.update(run.cells)

            has_conflict = bool(reasons)
            satisfied = empty_count == 0 and not has_conflict and current_sum == run.target

            run_statuses.append(
                {
                    "dir": run.direction,
                    "r": run.clue_r,
                    "c": run.clue_c,
                    "length": run.length,
                    "sum": run.target,
                    "satisfied": satisfied,
                    "conflict": has_conflict,
                }
            )
            detailed.append((run, current_sum, empty_count, reasons))

        conflicts = [[r, c] for r, c in sorted(conflict_set)]
        return run_statuses, conflicts, detailed

    def is_solved(self) -> bool:
        for run in self.runs:
            seen = 0
            total = 0
            for r, c in run.cells:
                v = self._grid[r][c]
                if v == 0:
                    return False
                bit = 1 << (v - 1)
                if seen & bit:
                    return False
                seen |= bit
                total += v
            if total != run.target:
                return False
        return True
