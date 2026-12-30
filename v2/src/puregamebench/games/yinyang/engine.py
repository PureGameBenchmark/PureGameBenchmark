"""Yin-Yang (game18) core engine, payload validation, and sound constraint solver."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Any

from puregamebench.games._solvers.union_find import UnionFind

EMPTY = 0
WHITE = 1
BLACK = 2

VALID_GIVEN_CHARS: frozenset[str] = frozenset({".", "W", "B"})
VALID_EDIT_COLORS: tuple[str, ...] = ("W", "B", "clear")

_CHAR_TO_INT: dict[str, int] = {".": EMPTY, "W": WHITE, "B": BLACK}
_INT_TO_CHAR: tuple[str, str, str] = (".", "W", "B")


def is_strict_int(value: Any) -> bool:
    """Return True iff ``value`` is a Python int and NOT a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_payload(
    rows: Any, cols: Any, givens: Any
) -> tuple[int, int, tuple[str, ...]]:
    """Validate Yin-Yang payload dimensions and givens grid strings."""
    if not is_strict_int(rows) or not is_strict_int(cols):
        raise ValueError(f"rows and cols must be integers, got ({rows!r}, {cols!r}).")
    if rows < 4 or cols < 4:
        raise ValueError(f"rows and cols must be >= 4, got ({rows}, {cols}).")
    if not isinstance(givens, (list, tuple)) or len(givens) != rows:
        raise ValueError(f"givens must be a list of {rows} strings.")

    normalized: list[str] = []
    for r, row in enumerate(givens):
        if not isinstance(row, str) or len(row) != cols:
            raise ValueError(
                f"givens[{r}] must be a string of length {cols}, got {row!r}."
            )
        for c, ch in enumerate(row):
            if ch not in VALID_GIVEN_CHARS:
                raise ValueError(
                    f"givens[{r}][{c}]={ch!r} must be one of '.', 'W', 'B'."
                )
        normalized.append(row)
    return rows, cols, tuple(normalized)


@dataclass(frozen=True)
class _GridTopology:
    rows: int
    cols: int
    n: int
    min_per_color: int
    adj: tuple[tuple[int, ...], ...]
    quads: tuple[tuple[int, int, int, int], ...]
    cell_quads: tuple[tuple[int, ...], ...]
    border: tuple[int, ...]
    is_border: tuple[bool, ...]


@lru_cache(maxsize=64)
def _get_topology(rows: int, cols: int) -> _GridTopology:
    n = rows * cols
    adj_lists: list[list[int]] = [[] for _ in range(n)]
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            idx = base + c
            if r > 0:
                adj_lists[idx].append(idx - cols)
            if r + 1 < rows:
                adj_lists[idx].append(idx + cols)
            if c > 0:
                adj_lists[idx].append(idx - 1)
            if c + 1 < cols:
                adj_lists[idx].append(idx + 1)

    quads_list: list[tuple[int, int, int, int]] = []
    cell_quads_lists: list[list[int]] = [[] for _ in range(n)]
    for r in range(rows - 1):
        base = r * cols
        for c in range(cols - 1):
            a = base + c
            b = a + 1
            c_idx = a + cols
            d = c_idx + 1
            qi = len(quads_list)
            quads_list.append((a, b, c_idx, d))
            cell_quads_lists[a].append(qi)
            cell_quads_lists[b].append(qi)
            cell_quads_lists[c_idx].append(qi)
            cell_quads_lists[d].append(qi)

    # Outer boundary cells in strict clockwise order (all distinct for rows, cols >= 2).
    border_list: list[int] = []
    for c in range(cols):
        border_list.append(c)
    for r in range(1, rows):
        border_list.append(r * cols + (cols - 1))
    for c in range(cols - 2, -1, -1):
        border_list.append((rows - 1) * cols + c)
    for r in range(rows - 2, 0, -1):
        border_list.append(r * cols)

    is_border_list = [False] * n
    for idx in border_list:
        is_border_list[idx] = True

    return _GridTopology(
        rows=rows,
        cols=cols,
        n=n,
        min_per_color=(rows // 2) * (cols // 2),
        adj=tuple(tuple(xs) for xs in adj_lists),
        quads=tuple(quads_list),
        cell_quads=tuple(tuple(xs) for xs in cell_quads_lists),
        border=tuple(border_list),
        is_border=tuple(is_border_list),
    )


def _board_to_rows(board: Sequence[int], rows: int, cols: int) -> tuple[str, ...]:
    return tuple(
        "".join(_INT_TO_CHAR[board[r * cols + c]] for c in range(cols))
        for r in range(rows)
    )


def _propagate(
    board: list[int],
    topo: _GridTopology,
    seed_quads: Sequence[int] | None = None,
) -> tuple[bool, int]:
    """Apply all 4 sound Yin-Yang propagation rules to a fixpoint in-place.

    Rules:
      1. 2x2 monochrome contradiction and three-of-a-kind forcing.
      2. 2x2 diagonal checkerboard prohibition (Jordan curve theorem on rectangle).
      3. Outer boundary clockwise <= 2 color transitions + single-arc forcing
         (strictly inactive when only 0 or 1 color appears on the outer border).
      4. Single-connectivity, unreachable empty elimination, isolated empty forcing,
         and Tarjan articulation-point forcing for each color.

    Returns ``(consistent, prop_waves)``.
    """
    quads = topo.quads
    cell_quads = topo.cell_quads
    border = topo.border
    border_len = len(border)
    adj = topo.adj
    n = topo.n
    min_per_color = topo.min_per_color

    in_q = bytearray(len(quads))
    if seed_quads is None:
        q_stack = list(range(len(quads)))
        for qi in q_stack:
            in_q[qi] = 1
    else:
        q_stack = []
        for qi in seed_quads:
            if not in_q[qi]:
                in_q[qi] = 1
                q_stack.append(qi)

    waves = 0
    while True:
        changed = False

        # Rules 1 & 2: local 2x2 fixpoint on dirty quads.
        while q_stack:
            qi = q_stack.pop()
            in_q[qi] = 0
            a, b, c_idx, d = quads[qi]
            va = board[a]
            vb = board[b]
            vc = board[c_idx]
            vd = board[d]
            zeros = (va == 0) + (vb == 0) + (vc == 0) + (vd == 0)
            if zeros >= 2:
                continue
            if zeros == 0:
                if va == vb == vc == vd:
                    return False, waves
                if va == vd and vb == vc and va != vb:
                    return False, waves
                continue

            forced_cell = -1
            forced_val = 0
            if va == 0:
                if vb == vc:
                    forced_cell = a
                    forced_val = (3 - vb) if vb == vd else vb
            elif vd == 0:
                if vb == vc:
                    forced_cell = d
                    forced_val = (3 - vb) if vb == va else vb
            elif vb == 0:
                if va == vd:
                    forced_cell = b
                    forced_val = (3 - va) if va == vc else va
            else:  # vc == 0
                if va == vd:
                    forced_cell = c_idx
                    forced_val = (3 - va) if va == vb else va

            if forced_cell != -1:
                board[forced_cell] = forced_val
                changed = True
                for nqi in cell_quads[forced_cell]:
                    if not in_q[nqi]:
                        in_q[nqi] = 1
                        q_stack.append(nqi)

        # Rule 3: clockwise outer boundary has at most 2 color transitions.
        known_pos: list[int] = []
        known_col: list[int] = []
        for pos in range(border_len):
            val = board[border[pos]]
            if val != 0:
                known_pos.append(pos)
                known_col.append(val)

        m = len(known_pos)
        if m >= 2:
            transitions = 0
            for i in range(m):
                ni = i + 1 if i + 1 < m else 0
                if known_col[i] != known_col[ni]:
                    transitions += 1
            if transitions >= 4:
                return False, waves
            # CRITICAL: when transitions == 0 (single color on border), do NOT fill!
            if transitions == 2:
                for i in range(m):
                    ni = i + 1 if i + 1 < m else 0
                    col = known_col[i]
                    if col != known_col[ni]:
                        continue
                    p = known_pos[i] + 1
                    if p == border_len:
                        p = 0
                    end_p = known_pos[ni]
                    while p != end_p:
                        cell = border[p]
                        cur = board[cell]
                        if cur == 0:
                            board[cell] = col
                            changed = True
                            for nqi in cell_quads[cell]:
                                if not in_q[nqi]:
                                    in_q[nqi] = 1
                                    q_stack.append(nqi)
                        elif cur != col:
                            return False, waves
                        p += 1
                        if p == border_len:
                            p = 0

        if q_stack:
            waves += 1
            continue

        # Rule 4: single-connectivity, unreachable empty forcing, isolated empty
        # forcing, and Tarjan articulation-point forcing for each color.
        rule4_changed = False
        for color in (WHITE, BLACK):
            other = 3 - color
            root = -1
            total_color = 0
            for idx in range(n):
                if board[idx] == color:
                    if root == -1:
                        root = idx
                    total_color += 1

            if total_color == 0:
                # Every disjoint 2x2 requires at least one cell of each color.
                if min_per_color >= 2:
                    for idx in range(n):
                        if board[idx] != 0:
                            continue
                        all_other = True
                        for w in adj[idx]:
                            if board[w] != other:
                                all_other = False
                                break
                        if all_other:
                            board[idx] = other
                            changed = True
                            rule4_changed = True
                            for nqi in cell_quads[idx]:
                                if not in_q[nqi]:
                                    in_q[nqi] = 1
                                    q_stack.append(nqi)
                if rule4_changed:
                    break
                continue

            # Iterative Tarjan DFS on subgraph induced by {color, EMPTY}.
            disc = [0] * n
            low = [0] * n
            parent = [-1] * n
            iter_idx = [0] * n
            has_color = bytearray(n)
            forced_color: list[int] = []

            timer = 1
            disc[root] = 1
            low[root] = 1
            has_color[root] = 1
            reached_count = 1
            reached_color = 1
            stack = [root]

            while stack:
                u = stack[-1]
                nbrs = adj[u]
                ii = iter_idx[u]
                if ii < len(nbrs):
                    iter_idx[u] = ii + 1
                    w = nbrs[ii]
                    bw = board[w]
                    if bw == other:
                        continue
                    dw = disc[w]
                    if dw == 0:
                        timer += 1
                        disc[w] = timer
                        low[w] = timer
                        parent[w] = u
                        reached_count += 1
                        if bw == color:
                            has_color[w] = 1
                            reached_color += 1
                        stack.append(w)
                    elif w != parent[u]:
                        if dw < low[u]:
                            low[u] = dw
                else:
                    stack.pop()
                    p = parent[u]
                    if p != -1:
                        lu = low[u]
                        if lu < low[p]:
                            low[p] = lu
                        if has_color[u]:
                            has_color[p] = 1
                            if lu >= disc[p] and board[p] == 0:
                                forced_color.append(p)

            if reached_color < total_color or reached_count < min_per_color:
                return False, waves

            # Any empty cell unreachable from root in {color, EMPTY} cannot be `color`
            # (this strictly covers isolated empties surrounded orthogonally by `other`).
            for idx in range(n):
                if board[idx] == 0 and disc[idx] == 0:
                    board[idx] = other
                    changed = True
                    rule4_changed = True
                    for nqi in cell_quads[idx]:
                        if not in_q[nqi]:
                            in_q[nqi] = 1
                            q_stack.append(nqi)

            # Any empty articulation point disconnecting known `color` cells must be `color`.
            for idx in forced_color:
                cur = board[idx]
                if cur == 0:
                    board[idx] = color
                    changed = True
                    rule4_changed = True
                    for nqi in cell_quads[idx]:
                        if not in_q[nqi]:
                            in_q[nqi] = 1
                            q_stack.append(nqi)
                elif cur != color:
                    return False, waves

            if rule4_changed:
                break

        if changed:
            waves += 1
            continue
        return True, waves


def _select_mrv_cell(board: Sequence[int], topo: _GridTopology) -> int:
    """Pick the most constrained empty cell (or -1 if board is full)."""
    best_idx = -1
    best_score = -1
    adj = topo.adj
    quads = topo.quads
    cell_quads = topo.cell_quads
    is_border = topo.is_border

    for idx in range(topo.n):
        if board[idx] != 0:
            continue
        known_nbrs = 0
        for w in adj[idx]:
            if board[w] != 0:
                known_nbrs += 1
        quad_two = 0
        quad_known = 0
        for qi in cell_quads[idx]:
            a, b, c_idx, d = quads[qi]
            k = (board[a] != 0) + (board[b] != 0) + (board[c_idx] != 0) + (board[d] != 0)
            quad_known += k
            if k == 2:
                quad_two += 1
        score = quad_two * 6 + known_nbrs * 3 + quad_known
        if is_border[idx] and known_nbrs > 0:
            score += 2
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


@dataclass(frozen=True)
class SolveResult:
    """Outcome of exact/bounded Yin-Yang solution counting."""

    count: int
    prop_waves: int
    branches: int
    completed: bool
    solutions: tuple[tuple[str, ...], ...] = ()


def count_solutions(
    rows: int,
    cols: int,
    givens: Sequence[str],
    limit: int = 2,
    node_limit: int | None = None,
    *,
    deadline_mono: float | None = None,
    collect_solutions: bool = True,
) -> SolveResult:
    """Count valid Yin-Yang completions up to ``limit`` using propagation + MRV DFS.

    If ``node_limit`` is reached before exhausting the search tree (or finding
    ``limit`` solutions), returns ``completed=False``. Callers requiring strict
    uniqueness MUST check ``res.completed and res.count == 1``.
    """
    rows_i, cols_i, norm_givens = validate_payload(rows, cols, givens)
    if not is_strict_int(limit) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    if node_limit is not None and (not is_strict_int(node_limit) or node_limit < 1):
        raise ValueError(f"node_limit must be a positive integer or None, got {node_limit!r}.")

    topo = _get_topology(rows_i, cols_i)
    init_board = [
        _CHAR_TO_INT[norm_givens[r][c]] for r in range(rows_i) for c in range(cols_i)
    ]

    ok, root_waves = _propagate(init_board, topo, None)
    if not ok:
        return SolveResult(
            count=0,
            prop_waves=root_waves,
            branches=0,
            completed=True,
            solutions=(),
        )

    first_var = _select_mrv_cell(init_board, topo)
    if first_var == -1:
        sols = (_board_to_rows(init_board, rows_i, cols_i),) if collect_solutions else ()
        return SolveResult(
            count=1,
            prop_waves=root_waves,
            branches=0,
            completed=True,
            solutions=sols,
        )

    total_waves = root_waves
    branches = 0
    nodes = 1
    found = 0
    completed = True
    solutions: list[tuple[str, ...]] = []
    cell_quads = topo.cell_quads

    # Explicit DFS stack entries: (board_copy, var_idx, tried_step)
    # Value order chooses the opposite of majority orthogonal neighbors first to prune fast.
    def _value_order(b: Sequence[int], idx: int) -> tuple[int, int]:
        w_cnt = 0
        b_cnt = 0
        for nb in topo.adj[idx]:
            v = b[nb]
            if v == WHITE:
                w_cnt += 1
            elif v == BLACK:
                b_cnt += 1
        return (BLACK, WHITE) if w_cnt > b_cnt else (WHITE, BLACK)

    def _dfs(cur_board: list[int], var_idx: int) -> None:
        nonlocal total_waves, branches, nodes, found, completed
        if found >= limit or not completed:
            return
        if node_limit is not None and nodes >= node_limit:
            completed = False
            return
        if deadline_mono is not None and (nodes & 31) == 0:
            if time.monotonic() > deadline_mono:
                raise TimeoutError("Yin-Yang solver exceeded deadline.")

        branches += 1
        c1, c2 = _value_order(cur_board, var_idx)
        seed = cell_quads[var_idx]
        for choice in (c1, c2):
            if found >= limit or not completed:
                return
            if node_limit is not None and nodes >= node_limit:
                completed = False
                return
            nodes += 1
            child = cur_board.copy()
            child[var_idx] = choice
            c_ok, c_waves = _propagate(child, topo, seed)
            total_waves += c_waves
            if not c_ok:
                continue
            nxt = _select_mrv_cell(child, topo)
            if nxt == -1:
                found += 1
                if collect_solutions:
                    solutions.append(_board_to_rows(child, rows_i, cols_i))
                if found >= limit:
                    return
            else:
                _dfs(child, nxt)

    _dfs(init_board, first_var)
    return SolveResult(
        count=found,
        prop_waves=total_waves,
        branches=branches,
        completed=completed,
        solutions=tuple(solutions),
    )


def count_color_components(grid: Sequence[Sequence[str]], color: str) -> int:
    """Count 4-connected components of ``color`` using UnionFind."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    uf: UnionFind[tuple[int, int]] = UnionFind()
    for r in range(rows):
        row = grid[r]
        for c in range(cols):
            if row[c] != color:
                continue
            cell = (r, c)
            uf.add(cell)
            if r > 0 and grid[r - 1][c] == color:
                uf.union(cell, (r - 1, c))
            if c > 0 and row[c - 1] == color:
                uf.union(cell, (r, c - 1))
    return uf.component_count()


def find_2x2_violations(grid: Sequence[Sequence[str]]) -> list[list[int]]:
    """Return sorted top-left ``[r, c]`` coords of all monochrome 2x2 subgrids."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    violations: list[list[int]] = []
    for r in range(rows - 1):
        r0 = grid[r]
        r1 = grid[r + 1]
        for c in range(cols - 1):
            ch = r0[c]
            if ch in ("W", "B") and r0[c + 1] == ch and r1[c] == ch and r1[c + 1] == ch:
                violations.append([r, c])
    return violations


class YinYangGame:
    """Mutable Yin-Yang board state preserving immutable givens."""

    def __init__(self, rows: int, cols: int, givens: Sequence[str]) -> None:
        r_i, c_i, norm_givens = validate_payload(rows, cols, givens)
        self.rows: int = r_i
        self.cols: int = c_i
        self._givens: tuple[str, ...] = norm_givens
        self._grid: list[list[str]] = [list(row) for row in norm_givens]
        self.given_count: int = sum(
            1 for row in norm_givens for ch in row if ch != "."
        )

    @property
    def total_cells(self) -> int:
        return self.rows * self.cols

    def givens_copy(self) -> list[str]:
        return list(self._givens)

    def grid_rows(self) -> list[str]:
        return ["".join(row) for row in self._grid]

    def is_given(self, r: int, c: int) -> bool:
        return self._givens[r][c] != "."

    def cell(self, r: int, c: int) -> str:
        return self._grid[r][c]

    def validate_coord(self, r: Any, c: Any) -> str | None:
        if not is_strict_int(r) or not is_strict_int(c):
            return f"coordinates must be integers (not bool), got r={r!r}, c={c!r}."
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return (
                f"coordinate ({r}, {c}) is out of bounds for "
                f"{self.rows}×{self.cols} board."
            )
        return None

    def apply_edits(
        self, edits: Sequence[tuple[int, int, str]]
    ) -> list[dict[str, Any]]:
        """Apply pre-validated ``(r, c, target_char)`` edits and return actual deltas."""
        changes: list[dict[str, Any]] = []
        for r, c, target in edits:
            prev = self._grid[r][c]
            if prev != target:
                self._grid[r][c] = target
                changes.append({"r": r, "c": c, "color": target, "prev": prev})
        return changes

    def preview_changed_count(self, edits: Sequence[tuple[int, int, str]]) -> int:
        """Count how many pre-validated unique edits would actually change the board."""
        return sum(1 for r, c, target in edits if self._grid[r][c] != target)

    def player_filled_count(self) -> int:
        return sum(
            1
            for r in range(self.rows)
            for c in range(self.cols)
            if self._givens[r][c] == "." and self._grid[r][c] != "."
        )

    def clear_non_givens(self) -> list[dict[str, Any]]:
        """Reset every non-given cell to '.' and return changed deltas."""
        changes: list[dict[str, Any]] = []
        for r in range(self.rows):
            given_row = self._givens[r]
            grid_row = self._grid[r]
            for c in range(self.cols):
                if given_row[c] == "." and grid_row[c] != ".":
                    prev = grid_row[c]
                    grid_row[c] = "."
                    changes.append({"r": r, "c": c, "color": ".", "prev": prev})
        return changes

    def color_counts(self) -> tuple[int, int, int]:
        """Return ``(white_count, black_count, empty_count)``."""
        w_cnt = 0
        b_cnt = 0
        e_cnt = 0
        for row in self._grid:
            for ch in row:
                if ch == "W":
                    w_cnt += 1
                elif ch == "B":
                    b_cnt += 1
                else:
                    e_cnt += 1
        return w_cnt, b_cnt, e_cnt

    def white_components(self) -> int:
        return count_color_components(self._grid, "W")

    def black_components(self) -> int:
        return count_color_components(self._grid, "B")

    def violations_2x2(self) -> list[list[int]]:
        return find_2x2_violations(self._grid)

    def is_solved(self) -> bool:
        w_cnt, b_cnt, e_cnt = self.color_counts()
        if e_cnt != 0 or w_cnt == 0 or b_cnt == 0:
            return False
        if self.violations_2x2():
            return False
        return self.white_components() == 1 and self.black_components() == 1
