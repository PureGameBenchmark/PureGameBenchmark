"""Pure-Python Dominosa engine and exact-cover (DLX) unique-solution solver."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Any

from puregamebench.games._solvers.exact_cover import solve_exact_cover


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_cell_pair(
    r1: int, c1: int, r2: int, c2: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return canonically ordered cell endpoints ``(p1, p2)`` with ``p1 < p2``."""
    p1 = (r1, c1)
    p2 = (r2, c2)
    return (p1, p2) if p1 < p2 else (p2, p1)


def canonical_value_pair(v1: int, v2: int) -> tuple[int, int]:
    """Return unordered canonical domino pip pair ``(min(v1, v2), max(v1, v2))``."""
    return (v1, v2) if v1 <= v2 else (v2, v1)


def validate_dominosa_grid(max_pip: Any, raw_grid: Any) -> list[list[int]]:
    """Validate and copy a Dominosa grid of shape ``(max_pip + 1) x (max_pip + 2)``."""
    if not _is_int_not_bool(max_pip) or max_pip < 1:
        raise ValueError(f"max_pip must be a non-bool integer >= 1, got {max_pip!r}.")
    rows = max_pip + 1
    cols = max_pip + 2
    if not isinstance(raw_grid, (list, tuple)) or len(raw_grid) != rows:
        raise ValueError(
            f"grid must be a list/tuple of {rows} rows, got {type(raw_grid).__name__}."
        )
    parsed: list[list[int]] = []
    for r, row in enumerate(raw_grid):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(f"grid[{r}] must be a list/tuple of length {cols}.")
        parsed_row: list[int] = []
        for c, val in enumerate(row):
            if not _is_int_not_bool(val) or not (0 <= val <= max_pip):
                raise ValueError(
                    f"grid[{r}][{c}]={val!r} must be an integer in 0..{max_pip}."
                )
            parsed_row.append(val)
        parsed.append(parsed_row)
    return parsed


@dataclass(frozen=True)
class SolveResult:
    """Bounded exact-cover solver output for Dominosa."""

    count: int
    solutions: list[list[tuple[tuple[int, int], tuple[int, int]]]]


def solve_dominosa_dlx(
    max_pip: int,
    raw_grid: Sequence[Sequence[int]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
) -> list[list[tuple[tuple[int, int], tuple[int, int]]]]:
    """Solve Dominosa via pure-Python Algorithm X (DLX) up to ``limit`` solutions."""
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("solve_dominosa_dlx exceeded deadline before starting.")
    if not _is_int_not_bool(limit) or limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit!r}")

    grid = validate_dominosa_grid(max_pip, raw_grid)
    rows = max_pip + 1
    cols = max_pip + 2

    primary_cols: list[tuple[Any, ...]] = [
        ("c", r, c) for r in range(rows) for c in range(cols)
    ]
    primary_cols.extend(
        ("p", a, b) for a in range(max_pip + 1) for b in range(a, max_pip + 1)
    )

    dlx_rows: dict[tuple[tuple[int, int], tuple[int, int]], list[tuple[Any, ...]]] = {}
    for r in range(rows):
        for c in range(cols):
            v = grid[r][c]
            if c + 1 < cols:
                a, b = canonical_value_pair(v, grid[r][c + 1])
                dlx_rows[((r, c), (r, c + 1))] = [
                    ("c", r, c),
                    ("c", r, c + 1),
                    ("p", a, b),
                ]
            if r + 1 < rows:
                a, b = canonical_value_pair(v, grid[r + 1][c])
                dlx_rows[((r, c), (r + 1, c))] = [
                    ("c", r, c),
                    ("c", r + 1, c),
                    ("p", a, b),
                ]

    dlx_sols = solve_exact_cover(
        primary_cols,
        dlx_rows,
        limit=limit,
        deadline_mono=deadline_mono,
    )
    return [sorted(sol) for sol in dlx_sols]


def count_solutions(
    max_pip: int,
    raw_grid: Sequence[Sequence[int]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
) -> SolveResult:
    """Count valid Dominosa solutions up to ``limit`` using DLX exact cover."""
    sols = solve_dominosa_dlx(
        max_pip,
        raw_grid,
        limit=limit,
        deadline_mono=deadline_mono,
    )
    return SolveResult(count=len(sols), solutions=sols)


def compute_ambiguity_metrics(
    max_pip: int, raw_grid: Sequence[Sequence[int]]
) -> dict[str, int]:
    """Compute deterministic singleton-propagation ambiguity metrics for a grid."""
    grid = validate_dominosa_grid(max_pip, raw_grid)
    rows = max_pip + 1
    cols = max_pip + 2
    total_dominoes = rows * cols // 2

    all_pairs = [(a, b) for a in range(max_pip + 1) for b in range(a, max_pip + 1)]
    edges: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    pair_edge_counts: dict[tuple[int, int], int] = {p: 0 for p in all_pairs}

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                vp = canonical_value_pair(grid[r][c], grid[r][c + 1])
                edges.append(((r, c), (r, c + 1), vp))
                pair_edge_counts[vp] += 1
            if r + 1 < rows:
                vp = canonical_value_pair(grid[r][c], grid[r + 1][c])
                edges.append(((r, c), (r + 1, c), vp))
                pair_edge_counts[vp] += 1

    init_single_pairs = sum(1 for cnt in pair_edge_counts.values() if cnt == 1)

    covered: set[tuple[int, int]] = set()
    used_pairs: set[tuple[int, int]] = set()
    prop_rounds = 0
    prop_forced = 0

    while len(used_pairs) < total_dominoes:
        active = [
            e
            for e in edges
            if e[0] not in covered and e[1] not in covered and e[2] not in used_pairs
        ]
        by_pair: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]] = {}
        by_cell: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]] = {}
        for e in active:
            by_pair.setdefault(e[2], []).append(e)
            by_cell.setdefault(e[0], []).append(e)
            by_cell.setdefault(e[1], []).append(e)

        to_place: dict[
            tuple[tuple[int, int], tuple[int, int]],
            tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        ] = {}
        for lst in by_pair.values():
            if len(lst) == 1:
                e = lst[0]
                to_place[(e[0], e[1])] = e
        for lst in by_cell.values():
            if len(lst) == 1:
                e = lst[0]
                to_place[(e[0], e[1])] = e

        if not to_place:
            break

        prop_rounds += 1
        placed_any = False
        for p1, p2, vp in to_place.values():
            if p1 not in covered and p2 not in covered and vp not in used_pairs:
                covered.add(p1)
                covered.add(p2)
                used_pairs.add(vp)
                prop_forced += 1
                placed_any = True
        if not placed_any:
            break

    unforced_by_singles = total_dominoes - prop_forced
    ambiguity_score = min(
        999,
        unforced_by_singles * 15
        + (total_dominoes - init_single_pairs) * 5
        + prop_rounds * 4,
    )
    return {
        "init_single_pairs": init_single_pairs,
        "prop_rounds": prop_rounds,
        "prop_forced": prop_forced,
        "unforced_by_singles": unforced_by_singles,
        "ambiguity_score": ambiguity_score,
    }


class DominosaGame:
    """Stateful Dominosa board enforcing orthogonal adjacency, non-overlap, and unique pairs."""

    def __init__(self, max_pip: int, raw_grid: Sequence[Sequence[int]]) -> None:
        parsed = validate_dominosa_grid(max_pip, raw_grid)
        self.max_pip = max_pip
        self.rows = max_pip + 1
        self.cols = max_pip + 2
        self.total_dominoes = self.rows * self.cols // 2
        self._grid: tuple[tuple[int, ...], ...] = tuple(tuple(row) for row in parsed)
        self._complete_pairs: frozenset[tuple[int, int]] = frozenset(
            (a, b) for a in range(max_pip + 1) for b in range(a, max_pip + 1)
        )
        self._placed: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        self._cell_owner: dict[
            tuple[int, int], tuple[tuple[int, int], tuple[int, int]]
        ] = {}

    def grid_copy(self) -> list[list[int]]:
        """Return a mutable copy of the pip grid."""
        return [list(row) for row in self._grid]

    def cell_value(self, r: int, c: int) -> int:
        """Return pip value at ``(r, c)``."""
        return self._grid[r][c]

    def validate_pair_coords(
        self, r1: Any, c1: Any, r2: Any, c2: Any
    ) -> tuple[tuple[tuple[int, int], tuple[int, int]] | None, str | None]:
        """Validate coordinates and orthogonal adjacency; return canonical cell pair or error."""
        for label, val, hi in (
            ("r1", r1, self.rows),
            ("c1", c1, self.cols),
            ("r2", r2, self.rows),
            ("c2", c2, self.cols),
        ):
            if not _is_int_not_bool(val) or not (0 <= val < hi):
                return (
                    None,
                    f"{label}={val!r} must be a non-bool integer in 0..{hi - 1}.",
                )
        if abs(r1 - r2) + abs(c1 - c2) != 1:
            return (
                None,
                f"cells ({r1},{c1}) and ({r2},{c2}) are not orthogonally adjacent.",
            )
        return canonical_cell_pair(r1, c1, r2, c2), None

    def validate_place(
        self, p1: tuple[int, int], p2: tuple[int, int]
    ) -> str | None:
        """Return an overlap error string if either cell is already covered, else None."""
        if (p1, p2) in self._placed:
            return f"domino ({p1[0]},{p1[1]})-({p2[0]},{p2[1]}) is already placed."
        o1 = self._cell_owner.get(p1)
        o2 = self._cell_owner.get(p2)
        if o1 is not None and o2 is not None:
            return f"cells {p1} and {p2} are already covered by existing dominoes."
        if o1 is not None:
            return f"cell {p1} is already covered by domino {o1[0]}-{o1[1]}."
        if o2 is not None:
            return f"cell {p2} is already covered by domino {o2[0]}-{o2[1]}."
        return None

    def is_placed(self, p1: tuple[int, int], p2: tuple[int, int]) -> bool:
        """Return True iff the canonical cell pair ``(p1, p2)`` is currently placed."""
        return (p1, p2) in self._placed

    def place_domino(
        self, r1: int, c1: int, r2: int, c2: int
    ) -> tuple[tuple[int, int], bool]:
        """Place a domino across orthogonally adjacent uncovered cells.

        Duplicate value pairs are permitted in draft mode and flagged for feedback/UI,
        while cell overlaps and non-adjacent/OOB placements raise ValueError.
        """
        pair_coords, err = self.validate_pair_coords(r1, c1, r2, c2)
        if err is not None or pair_coords is None:
            raise ValueError(err or "invalid domino coordinates")
        p1, p2 = pair_coords
        ov_err = self.validate_place(p1, p2)
        if ov_err is not None:
            raise ValueError(ov_err)

        self._placed.add((p1, p2))
        self._cell_owner[p1] = (p1, p2)
        self._cell_owner[p2] = (p1, p2)
        val_pair = canonical_value_pair(
            self._grid[p1[0]][p1[1]], self._grid[p2[0]][p2[1]]
        )
        return val_pair, val_pair in self.duplicate_pair_set()

    def remove_domino(self, r1: int, c1: int, r2: int, c2: int) -> tuple[int, int]:
        """Remove a currently placed domino matching ``(r1, c1)-(r2, c2)``."""
        pair_coords, err = self.validate_pair_coords(r1, c1, r2, c2)
        if err is not None or pair_coords is None:
            raise ValueError(err or "invalid domino coordinates")
        p1, p2 = pair_coords
        if (p1, p2) not in self._placed:
            raise ValueError(
                f"no domino is currently placed at ({p1[0]},{p1[1]})-({p2[0]},{p2[1]})."
            )
        self._placed.remove((p1, p2))
        del self._cell_owner[p1]
        del self._cell_owner[p2]
        return canonical_value_pair(
            self._grid[p1[0]][p1[1]], self._grid[p2[0]][p2[1]]
        )

    def cell_partner(self, r: int, c: int) -> tuple[int, int] | None:
        """Return the partner cell ``(pr, pc)`` if ``(r, c)`` is covered, else None."""
        owner = self._cell_owner.get((r, c))
        if owner is None:
            return None
        p1, p2 = owner
        return p2 if p1 == (r, c) else p1

    def placed_count(self) -> int:
        """Return number of currently placed dominoes."""
        return len(self._placed)

    def pair_counts(self) -> dict[tuple[int, int], int]:
        """Return counts of canonical value pairs among currently placed dominoes."""
        counts: dict[tuple[int, int], int] = {}
        for p1, p2 in self._placed:
            vp = canonical_value_pair(
                self._grid[p1[0]][p1[1]], self._grid[p2[0]][p2[1]]
            )
            counts[vp] = counts.get(vp, 0) + 1
        return counts

    def duplicate_pair_set(self) -> set[tuple[int, int]]:
        """Return set of canonical value pairs appearing 2 or more times."""
        return {vp for vp, cnt in self.pair_counts().items() if cnt >= 2}

    def duplicate_pairs(self) -> list[list[int]]:
        """Return sorted ``[[a, b], ...]`` of duplicated canonical value pairs."""
        return [[a, b] for a, b in sorted(self.duplicate_pair_set())]

    def remaining_pairs(self) -> list[list[int]]:
        """Return sorted ``[[a, b], ...]`` of domino value pairs not yet placed."""
        used = set(self.pair_counts().keys())
        return [[a, b] for a, b in sorted(self._complete_pairs - used)]

    def placed_dominoes(self) -> list[dict[str, Any]]:
        """Return sorted list of placed dominoes with canonical coords, pair, and duplicate flag."""
        dup_set = self.duplicate_pair_set()
        items: list[dict[str, Any]] = []
        for p1, p2 in sorted(self._placed):
            vp = canonical_value_pair(
                self._grid[p1[0]][p1[1]], self._grid[p2[0]][p2[1]]
            )
            items.append(
                {
                    "r1": p1[0],
                    "c1": p1[1],
                    "r2": p2[0],
                    "c2": p2[1],
                    "pair": [vp[0], vp[1]],
                    "duplicate": vp in dup_set,
                }
            )
        return items

    def is_solved(self) -> bool:
        """Return True iff every cell is covered AND every unordered pair 0..N appears once."""
        if len(self._placed) != self.total_dominoes:
            return False
        if len(self._cell_owner) != self.rows * self.cols:
            return False
        counts = self.pair_counts()
        return set(counts.keys()) == self._complete_pairs and all(
            cnt == 1 for cnt in counts.values()
        )
