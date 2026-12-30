"""Pure-Python stdlib Flip (Lights Out) engine and exact GF(2) min-press solver."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

MAX_NULLITY: int = 12
STANDARD_CROSS_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)
VALID_RULE_TYPES: tuple[str, ...] = ("cross", "neighborhood", "per_cell")


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class GF2SolveResult:
    """Exact GF(2) RREF and minimum Hamming weight coset solution result."""

    solvable: bool
    rank: int
    nullity: int
    nullity_exceeded: bool
    min_presses: int | None
    min_mask: int | None
    min_cells: tuple[tuple[int, int], ...] | None
    particular_mask: int | None
    basis_masks: tuple[int, ...]


def validate_grid(rows: Any, cols: Any, grid: Any) -> list[list[int]]:
    """Validate grid dimensions and binary 0/1 entries; return normalized copy."""
    if not _is_int_not_bool(rows) or rows <= 0:
        raise ValueError(f"rows={rows!r} must be a positive integer.")
    if not _is_int_not_bool(cols) or cols <= 0:
        raise ValueError(f"cols={cols!r} must be a positive integer.")
    if not isinstance(grid, (list, tuple)) or len(grid) != rows:
        raise ValueError(f"grid must be a sequence of {rows} rows.")

    norm: list[list[int]] = []
    for r, row in enumerate(grid):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(f"grid[{r}] must have length {cols}.")
        norm_row: list[int] = []
        for c, val in enumerate(row):
            if not _is_int_not_bool(val) or val not in (0, 1):
                raise ValueError(
                    f"grid[{r}][{c}]={val!r} must be integer 0 or 1 (not bool)."
                )
            norm_row.append(int(val))
        norm.append(norm_row)
    return norm


def validate_rule(
    rows: Any,
    cols: Any,
    rule_type: Any,
    offsets: Any = None,
    flip_map: Any = None,
) -> tuple[
    str,
    list[list[int]] | None,
    list[list[list[list[int]]]] | None,
]:
    """Validate rule_type and neighborhood/per_cell definitions; return normalized copies."""
    if not _is_int_not_bool(rows) or rows <= 0:
        raise ValueError(f"rows={rows!r} must be a positive integer.")
    if not _is_int_not_bool(cols) or cols <= 0:
        raise ValueError(f"cols={cols!r} must be a positive integer.")
    if not isinstance(rule_type, str) or rule_type not in VALID_RULE_TYPES:
        raise ValueError(
            f"rule_type={rule_type!r} must be one of {VALID_RULE_TYPES}."
        )

    if rule_type == "cross":
        if offsets is not None or flip_map is not None:
            raise ValueError(
                "rule_type='cross' must not supply custom offsets or flip_map."
            )
        return "cross", None, None

    if rule_type == "neighborhood":
        if flip_map is not None:
            raise ValueError("rule_type='neighborhood' must not supply flip_map.")
        if not isinstance(offsets, (list, tuple)) or not offsets:
            raise ValueError("offsets must be a non-empty list of [dr, dc] pairs.")
        seen_offsets: set[tuple[int, int]] = set()
        norm_offsets: list[list[int]] = []
        for idx, pair in enumerate(offsets):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"offsets[{idx}]={pair!r} must be a 2-element [dr, dc] pair.")
            dr, dc = pair[0], pair[1]
            if not _is_int_not_bool(dr) or not _is_int_not_bool(dc):
                raise ValueError(
                    f"offsets[{idx}]={pair!r} entries must be non-bool integers."
                )
            if abs(dr) >= rows or abs(dc) >= cols:
                raise ValueError(
                    f"offsets[{idx}]=[{dr}, {dc}] exceeds board bounds {rows}x{cols}."
                )
            key = (int(dr), int(dc))
            if key in seen_offsets:
                raise ValueError(f"offsets[{idx}]={list(key)} is duplicated.")
            seen_offsets.add(key)
            norm_offsets.append([int(dr), int(dc)])

        for r in range(rows):
            for c in range(cols):
                has_target = any(
                    0 <= r + dr < rows and 0 <= c + dc < cols
                    for dr, dc in norm_offsets
                )
                if not has_target:
                    raise ValueError(
                        f"offsets produce zero in-bounds targets for cell ({r}, {c})."
                    )
        return "neighborhood", norm_offsets, None

    # rule_type == "per_cell"
    if offsets is not None:
        raise ValueError("rule_type='per_cell' must not supply offsets.")
    if not isinstance(flip_map, (list, tuple)) or len(flip_map) != rows:
        raise ValueError(f"flip_map must be a {rows}x{cols} grid of target coordinate lists.")

    norm_map: list[list[list[list[int]]]] = []
    for r in range(rows):
        row_raw = flip_map[r]
        if not isinstance(row_raw, (list, tuple)) or len(row_raw) != cols:
            raise ValueError(f"flip_map[{r}] must have length {cols}.")
        norm_row: list[list[list[int]]] = []
        for c in range(cols):
            targets_raw = row_raw[c]
            if not isinstance(targets_raw, (list, tuple)) or not targets_raw:
                raise ValueError(
                    f"flip_map[{r}][{c}] must be a non-empty list of [tr, tc] targets."
                )
            seen_targets: set[tuple[int, int]] = set()
            norm_targets: list[list[int]] = []
            for idx, pair in enumerate(targets_raw):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(
                        f"flip_map[{r}][{c}][{idx}]={pair!r} must be a 2-element [tr, tc] pair."
                    )
                tr, tc = pair[0], pair[1]
                if not _is_int_not_bool(tr) or not (0 <= tr < rows):
                    raise ValueError(
                        f"flip_map[{r}][{c}][{idx}] tr={tr!r} out of range 0..{rows - 1}."
                    )
                if not _is_int_not_bool(tc) or not (0 <= tc < cols):
                    raise ValueError(
                        f"flip_map[{r}][{c}][{idx}] tc={tc!r} out of range 0..{cols - 1}."
                    )
                tkey = (int(tr), int(tc))
                if tkey in seen_targets:
                    raise ValueError(
                        f"flip_map[{r}][{c}][{idx}]={list(tkey)} is duplicated."
                    )
                seen_targets.add(tkey)
                norm_targets.append([int(tr), int(tc)])
            norm_row.append(norm_targets)
        norm_map.append(norm_row)
    return "per_cell", None, norm_map


def build_effect_masks(
    rows: int,
    cols: int,
    rule_type: str,
    offsets: Sequence[Sequence[int]] | None = None,
    flip_map: Sequence[Sequence[Sequence[Sequence[int]]]] | None = None,
) -> list[int]:
    """Return length ``rows * cols`` list where ``masks[j]`` is the bitmask toggled by cell ``j``."""
    norm_type, norm_offsets, norm_map = validate_rule(
        rows, cols, rule_type, offsets=offsets, flip_map=flip_map
    )
    masks: list[int] = [0] * (rows * cols)
    if norm_type == "cross":
        active_offsets = STANDARD_CROSS_OFFSETS
        for r in range(rows):
            for c in range(cols):
                m = 0
                for dr, dc in active_offsets:
                    tr, tc = r + dr, c + dc
                    if 0 <= tr < rows and 0 <= tc < cols:
                        m |= 1 << (tr * cols + tc)
                masks[r * cols + c] = m
    elif norm_type == "neighborhood":
        assert norm_offsets is not None
        for r in range(rows):
            for c in range(cols):
                m = 0
                for dr, dc in norm_offsets:
                    tr, tc = r + dr, c + dc
                    if 0 <= tr < rows and 0 <= tc < cols:
                        m |= 1 << (tr * cols + tc)
                masks[r * cols + c] = m
    else:
        assert norm_map is not None
        for r in range(rows):
            for c in range(cols):
                m = 0
                for tr, tc in norm_map[r][c]:
                    m |= 1 << (tr * cols + tc)
                masks[r * cols + c] = m
    return masks


def grid_to_mask(grid: Sequence[Sequence[int]]) -> int:
    """Pack a 2D binary 0/1 grid into an integer bitmask (bit ``r * cols + c``)."""
    if not isinstance(grid, (list, tuple)) or not grid or not isinstance(grid[0], (list, tuple)):
        raise ValueError("grid must be a non-empty 2D sequence.")
    rows = len(grid)
    cols = len(grid[0])
    norm = validate_grid(rows, cols, grid)
    mask = 0
    for r in range(rows):
        for c in range(cols):
            if norm[r][c] == 1:
                mask |= 1 << (r * cols + c)
    return mask


def mask_to_grid(mask: int, rows: int, cols: int) -> list[list[int]]:
    """Unpack a non-negative integer bitmask into a ``rows x cols`` 0/1 grid."""
    if not _is_int_not_bool(rows) or rows <= 0:
        raise ValueError(f"rows={rows!r} must be a positive integer.")
    if not _is_int_not_bool(cols) or cols <= 0:
        raise ValueError(f"cols={cols!r} must be a positive integer.")
    if not _is_int_not_bool(mask) or mask < 0:
        raise ValueError(f"mask={mask!r} must be a non-negative integer.")
    if mask >= (1 << (rows * cols)):
        raise ValueError(f"mask={mask} exceeds {rows}x{cols} bit range.")
    return [
        [1 if ((mask >> (r * cols + c)) & 1) else 0 for c in range(cols)]
        for r in range(rows)
    ]


def apply_press_mask(
    grid_mask: int,
    press_mask: int,
    effect_masks: Sequence[int],
) -> int:
    """Apply every cell bit set in ``press_mask`` to ``grid_mask`` over GF(2)."""
    if not _is_int_not_bool(grid_mask) or grid_mask < 0:
        raise ValueError(f"grid_mask={grid_mask!r} must be a non-negative integer.")
    if not _is_int_not_bool(press_mask) or press_mask < 0:
        raise ValueError(f"press_mask={press_mask!r} must be a non-negative integer.")
    n = len(effect_masks)
    if press_mask >= (1 << n):
        raise ValueError(f"press_mask={press_mask} references cell >= {n}.")

    out = grid_mask
    rem = press_mask
    while rem:
        lsb = rem & -rem
        idx = lsb.bit_length() - 1
        out ^= effect_masks[idx]
        rem ^= lsb
    return out


def solve_gf2_system(
    n: int,
    effect_masks: Sequence[int],
    target_mask: int,
    cols: int,
    *,
    max_nullity: int = MAX_NULLITY,
) -> GF2SolveResult:
    """Solve ``A x = b`` over GF(2) via bitmask RREF and exact Gray-code coset search."""
    if not _is_int_not_bool(n) or n <= 0:
        raise ValueError(f"n={n!r} must be a positive integer.")
    if not _is_int_not_bool(cols) or cols <= 0 or n % cols != 0:
        raise ValueError(f"cols={cols!r} must be a positive divisor of n={n}.")
    if len(effect_masks) != n:
        raise ValueError(f"effect_masks length {len(effect_masks)} != {n}.")
    if not _is_int_not_bool(target_mask) or target_mask < 0 or target_mask >= (1 << n):
        raise ValueError(f"target_mask={target_mask!r} out of 0..{(1 << n) - 1}.")
    if not _is_int_not_bool(max_nullity) or max_nullity < 0:
        raise ValueError(f"max_nullity={max_nullity!r} must be a non-negative integer.")

    # Row i represents equation for tile i: sum_j A[i, j] x_j = b_i (mod 2).
    # Pack RHS bit b_i at bit position n of mat[i].
    mat: list[int] = [0] * n
    for j, emask in enumerate(effect_masks):
        if not _is_int_not_bool(emask) or emask < 0 or emask >= (1 << n):
            raise ValueError(f"effect_masks[{j}]={emask!r} out of range.")
        j_bit = 1 << j
        rem = emask
        while rem:
            lsb = rem & -rem
            i = lsb.bit_length() - 1
            mat[i] |= j_bit
            rem ^= lsb

    for i in range(n):
        if (target_mask >> i) & 1:
            mat[i] |= 1 << n

    # RREF over GF(2)
    pivot_row = 0
    pivot_cols: list[int] = []
    for col in range(n):
        col_bit = 1 << col
        sel = -1
        for r in range(pivot_row, n):
            if mat[r] & col_bit:
                sel = r
                break
        if sel == -1:
            continue
        if sel != pivot_row:
            mat[pivot_row], mat[sel] = mat[sel], mat[pivot_row]
        piv_val = mat[pivot_row]
        for r in range(n):
            if r != pivot_row and (mat[r] & col_bit):
                mat[r] ^= piv_val
        pivot_cols.append(col)
        pivot_row += 1

    rank = len(pivot_cols)
    nullity = n - rank
    nullity_exceeded = nullity > max_nullity

    for r in range(rank, n):
        if (mat[r] >> n) & 1:
            return GF2SolveResult(
                solvable=False,
                rank=rank,
                nullity=nullity,
                nullity_exceeded=nullity_exceeded,
                min_presses=None,
                min_mask=None,
                min_cells=None,
                particular_mask=None,
                basis_masks=(),
            )

    # Particular solution x0 with all free variables set to 0
    x0 = 0
    for idx, pcol in enumerate(pivot_cols):
        if (mat[idx] >> n) & 1:
            x0 |= 1 << pcol

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis_masks: list[int] = []
    for fcol in free_cols:
        vec = 1 << fcol
        for idx, pcol in enumerate(pivot_cols):
            if (mat[idx] >> fcol) & 1:
                vec |= 1 << pcol
        basis_masks.append(vec)

    if nullity_exceeded:
        return GF2SolveResult(
            solvable=True,
            rank=rank,
            nullity=nullity,
            nullity_exceeded=True,
            min_presses=None,
            min_mask=None,
            min_cells=None,
            particular_mask=x0,
            basis_masks=tuple(basis_masks),
        )

    # Exact Gray-code enumeration over all 2**nullity coset elements
    best_mask = x0
    best_weight = x0.bit_count()
    cur = x0
    for k in range(1, 1 << nullity):
        bit_idx = (k & -k).bit_length() - 1
        cur ^= basis_masks[bit_idx]
        w = cur.bit_count()
        if w < best_weight or (w == best_weight and cur < best_mask):
            best_weight = w
            best_mask = cur

    min_cells = tuple(
        (idx // cols, idx % cols) for idx in range(n) if (best_mask >> idx) & 1
    )
    return GF2SolveResult(
        solvable=True,
        rank=rank,
        nullity=nullity,
        nullity_exceeded=False,
        min_presses=best_weight,
        min_mask=best_mask,
        min_cells=min_cells,
        particular_mask=x0,
        basis_masks=tuple(basis_masks),
    )


def solve_gf2(
    rows: int,
    cols: int,
    grid: Sequence[Sequence[int]],
    rule_type: str,
    offsets: Sequence[Sequence[int]] | None = None,
    flip_map: Sequence[Sequence[Sequence[Sequence[int]]]] | None = None,
    *,
    max_nullity: int = MAX_NULLITY,
) -> GF2SolveResult:
    """Solve a Lights Out board under the given flip rule over GF(2)."""
    norm_grid = validate_grid(rows, cols, grid)
    masks = build_effect_masks(
        rows, cols, rule_type, offsets=offsets, flip_map=flip_map
    )
    target_mask = grid_to_mask(norm_grid)
    return solve_gf2_system(
        rows * cols, masks, target_mask, cols, max_nullity=max_nullity
    )


class FlipGame:
    """Stateful Flip (Lights Out) board supporting cross, global neighborhood, and per-cell rules."""

    def __init__(
        self,
        rows: int,
        cols: int,
        grid: Sequence[Sequence[int]],
        rule_type: str = "cross",
        offsets: Sequence[Sequence[int]] | None = None,
        flip_map: Sequence[Sequence[Sequence[Sequence[int]]]] | None = None,
    ) -> None:
        norm_grid = validate_grid(rows, cols, grid)
        norm_type, norm_offsets, norm_map = validate_rule(
            rows, cols, rule_type, offsets=offsets, flip_map=flip_map
        )
        self.rows: int = int(rows)
        self.cols: int = int(cols)
        self.rule_type: str = norm_type
        self._grid: list[list[int]] = norm_grid
        self._offsets: list[list[int]] | None = norm_offsets
        self._flip_map: list[list[list[list[int]]]] | None = norm_map

        # Precompute canonical affected coordinates for each cell
        self._affected: list[list[list[tuple[int, int]]]] = []
        for r in range(self.rows):
            row_aff: list[list[tuple[int, int]]] = []
            for c in range(self.cols):
                if norm_type == "cross":
                    pts = [
                        (r + dr, c + dc)
                        for dr, dc in STANDARD_CROSS_OFFSETS
                        if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols
                    ]
                elif norm_type == "neighborhood":
                    assert norm_offsets is not None
                    pts = [
                        (r + dr, c + dc)
                        for dr, dc in norm_offsets
                        if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols
                    ]
                else:
                    assert norm_map is not None
                    pts = [(tr, tc) for tr, tc in norm_map[r][c]]
                row_aff.append(pts)
            self._affected.append(row_aff)

    def validate_cell_coords(self, r: Any, c: Any) -> str | None:
        if not _is_int_not_bool(r) or not (0 <= r < self.rows):
            return f"r={r!r} must be an integer in 0..{self.rows - 1}."
        if not _is_int_not_bool(c) or not (0 <= c < self.cols):
            return f"c={c!r} must be an integer in 0..{self.cols - 1}."
        return None

    def _require_coords(self, r: Any, c: Any) -> tuple[int, int]:
        err = self.validate_cell_coords(r, c)
        if err is not None:
            raise ValueError(err)
        return int(r), int(c)

    def cell(self, r: int, c: int) -> int:
        ri, ci = self._require_coords(r, c)
        return self._grid[ri][ci]

    def affected_cells(self, r: int, c: int) -> list[list[int]]:
        ri, ci = self._require_coords(r, c)
        return [[tr, tc] for tr, tc in self._affected[ri][ci]]

    def press_cell(self, r: int, c: int) -> list[list[int]]:
        ri, ci = self._require_coords(r, c)
        flipped: list[list[int]] = []
        for tr, tc in self._affected[ri][ci]:
            self._grid[tr][tc] ^= 1
            flipped.append([tr, tc])
        return flipped

    def grid_copy(self) -> list[list[int]]:
        return [list(row) for row in self._grid]

    def offsets_copy(self) -> list[list[int]] | None:
        if self.rule_type == "cross":
            return [[dr, dc] for dr, dc in STANDARD_CROSS_OFFSETS]
        if self.rule_type == "neighborhood":
            assert self._offsets is not None
            return [list(pair) for pair in self._offsets]
        return None

    def flip_map_copy(self) -> list[list[list[list[int]]]]:
        if self.rule_type == "per_cell" and self._flip_map is not None:
            return [
                [[list(pt) for pt in cell_targets] for cell_targets in row]
                for row in self._flip_map
            ]
        return [
            [[[tr, tc] for tr, tc in self._affected[r][c]] for c in range(self.cols)]
            for r in range(self.rows)
        ]

    def lit_count(self) -> int:
        return sum(val for row in self._grid for val in row)

    def off_count(self) -> int:
        return self.rows * self.cols - self.lit_count()

    def is_solved(self) -> bool:
        return self.lit_count() == 0
