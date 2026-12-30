"""Pure-Python Loopy (Slitherlink) engine and constraint-propagation unique solver."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Any, Sequence

from puregamebench.games._solvers.union_find import UnionFind

EDGE_STATES: tuple[str, ...] = ("on", "off", "clear")


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_clues(
    rows: Any, cols: Any, raw_clues: Any
) -> list[list[int | None]]:
    """Validate and copy a ``rows x cols`` Loopy clue matrix."""
    if not _is_int_not_bool(rows) or not _is_int_not_bool(cols) or rows < 2 or cols < 2:
        raise ValueError(
            f"Invalid grid dimensions ({rows!r}, {cols!r}); expected ints >= 2."
        )
    if not isinstance(raw_clues, (list, tuple)) or len(raw_clues) != rows:
        raise ValueError(
            f"clues must be a list/tuple of {rows} rows, got {type(raw_clues).__name__}."
        )

    parsed: list[list[int | None]] = []
    for r, row in enumerate(raw_clues):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(f"clues[{r}] must be a list/tuple of length {cols}.")
        parsed_row: list[int | None] = []
        for c, val in enumerate(row):
            if val is None:
                parsed_row.append(None)
            elif _is_int_not_bool(val) and 0 <= val <= 3:
                parsed_row.append(val)
            else:
                raise ValueError(
                    f"clues[{r}][{c}]={val!r} must be None or integer in 0..3."
                )
        parsed.append(parsed_row)
    return parsed


@dataclass(frozen=True)
class LoopyTopology:
    """Precomputed edge/cell/vertex topology for a ``rows x cols`` Slitherlink grid."""

    rows: int
    cols: int
    num_h: int
    num_v: int
    num_edges: int
    num_cells: int
    num_verts: int
    edge_endpoints: tuple[tuple[int, int], ...]
    edge_meta: tuple[tuple[str, int, int], ...]
    edge_cells: tuple[tuple[int, ...], ...]
    cell_edges: tuple[tuple[int, int, int, int], ...]
    vert_edges: tuple[tuple[int, ...], ...]
    # Per vertex: two diagonal splits (cell_a, pair_a, other_a, cell_b, pair_b, other_b).
    vert_diag_splits: tuple[
        tuple[
            tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...]],
            tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...]],
        ],
        ...,
    ]


@lru_cache(maxsize=16)
def build_topology(rows: int, cols: int) -> LoopyTopology:
    """Build and cache grid topology for ``rows x cols`` Loopy boards."""
    num_h = (rows + 1) * cols
    num_v = rows * (cols + 1)
    num_edges = num_h + num_v
    num_cells = rows * cols
    num_verts = (rows + 1) * (cols + 1)

    def h_idx(r: int, c: int) -> int:
        return r * cols + c

    def v_idx(r: int, c: int) -> int:
        return num_h + r * (cols + 1) + c

    def vert_id(vr: int, vc: int) -> int:
        return vr * (cols + 1) + vc

    def cell_id(r: int, c: int) -> int:
        return r * cols + c

    edge_endpoints: list[tuple[int, int]] = []
    edge_meta: list[tuple[str, int, int]] = []
    edge_cells_list: list[list[int]] = [[] for _ in range(num_edges)]

    for r in range(rows + 1):
        for c in range(cols):
            e = h_idx(r, c)
            edge_endpoints.append((vert_id(r, c), vert_id(r, c + 1)))
            edge_meta.append(("h", r, c))
            if r > 0:
                edge_cells_list[e].append(cell_id(r - 1, c))
            if r < rows:
                edge_cells_list[e].append(cell_id(r, c))

    for r in range(rows):
        for c in range(cols + 1):
            e = v_idx(r, c)
            edge_endpoints.append((vert_id(r, c), vert_id(r + 1, c)))
            edge_meta.append(("v", r, c))
            if c > 0:
                edge_cells_list[e].append(cell_id(r, c - 1))
            if c < cols:
                edge_cells_list[e].append(cell_id(r, c))

    cell_edges: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            cell_edges.append(
                (
                    h_idx(r, c),
                    v_idx(r, c + 1),
                    h_idx(r + 1, c),
                    v_idx(r, c),
                )
            )

    vert_edges: list[tuple[int, ...]] = []
    vert_diag_splits: list[
        tuple[
            tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...]],
            tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...]],
        ]
    ] = []

    for vr in range(rows + 1):
        for vc in range(cols + 1):
            up = v_idx(vr - 1, vc) if vr > 0 else -1
            down = v_idx(vr, vc) if vr < rows else -1
            left = h_idx(vr, vc - 1) if vc > 0 else -1
            right = h_idx(vr, vc) if vc < cols else -1

            vert_edges.append(tuple(e for e in (up, right, down, left) if e != -1))

            # Split 1: TL (vr-1, vc-1) vs BR (vr, vc)
            if vr > 0 and vc > 0:
                tl_cell = cell_id(vr - 1, vc - 1)
                tl_pair = (up, left)
                tl_other = (h_idx(vr - 1, vc - 1), v_idx(vr - 1, vc - 1))
            else:
                tl_cell = -1
                tl_pair = tuple(e for e in (up, left) if e != -1)
                tl_other = ()

            if vr < rows and vc < cols:
                br_cell = cell_id(vr, vc)
                br_pair = (down, right)
                br_other = (v_idx(vr, vc + 1), h_idx(vr + 1, vc))
            else:
                br_cell = -1
                br_pair = tuple(e for e in (down, right) if e != -1)
                br_other = ()

            # Split 2: TR (vr-1, vc) vs BL (vr, vc-1)
            if vr > 0 and vc < cols:
                tr_cell = cell_id(vr - 1, vc)
                tr_pair = (up, right)
                tr_other = (h_idx(vr - 1, vc), v_idx(vr - 1, vc + 1))
            else:
                tr_cell = -1
                tr_pair = tuple(e for e in (up, right) if e != -1)
                tr_other = ()

            if vr < rows and vc > 0:
                bl_cell = cell_id(vr, vc - 1)
                bl_pair = (down, left)
                bl_other = (h_idx(vr + 1, vc - 1), v_idx(vr, vc - 1))
            else:
                bl_cell = -1
                bl_pair = tuple(e for e in (down, left) if e != -1)
                bl_other = ()

            vert_diag_splits.append(
                (
                    (tl_cell, tl_pair, tl_other, br_cell, br_pair, br_other),
                    (tr_cell, tr_pair, tr_other, bl_cell, bl_pair, bl_other),
                )
            )

    return LoopyTopology(
        rows=rows,
        cols=cols,
        num_h=num_h,
        num_v=num_v,
        num_edges=num_edges,
        num_cells=num_cells,
        num_verts=num_verts,
        edge_endpoints=tuple(edge_endpoints),
        edge_meta=tuple(edge_meta),
        edge_cells=tuple(tuple(c) for c in edge_cells_list),
        cell_edges=tuple(cell_edges),
        vert_edges=tuple(vert_edges),
        vert_diag_splits=tuple(vert_diag_splits),
    )


@dataclass(frozen=True)
class LoopySolution:
    """A single valid closed-loop solution represented as sorted ``(type, r, c)`` edges."""

    loop_edges: tuple[tuple[str, int, int], ...]
    h_edges: tuple[tuple[str, ...], ...]
    v_edges: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class SolveResult:
    """Output of bounded unique-solution Loopy (Slitherlink) solver."""

    count: int
    solutions: list[LoopySolution]
    backtracks: int
    nodes_visited: int
    aborted_by_node_limit: bool = False


def count_solutions(
    rows: int,
    cols: int,
    raw_clues: Sequence[Sequence[int | None]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
    node_limit: int | None = None,
) -> SolveResult:
    """Find up to ``limit`` valid single-closed-loop Slitherlink solutions."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("Loopy solver exceeded deadline before starting.")

    clues = validate_clues(rows, cols, raw_clues)
    topo = build_topology(rows, cols)

    flat_clues: list[int | None] = [clues[r][c] for r in range(rows) for c in range(cols)]
    clued_cells: list[int] = [cid for cid, val in enumerate(flat_clues) if val is not None]

    num_edges = topo.num_edges
    num_verts = topo.num_verts
    edge_endpoints = topo.edge_endpoints
    edge_cells = topo.edge_cells
    cell_edges = topo.cell_edges
    vert_edges = topo.vert_edges
    vert_diag_splits = topo.vert_diag_splits

    # Precompute cell clue counts touching each edge for fast MRV ordering
    edge_clue_weight = [
        sum(1 for cid in edge_cells[e] if flat_clues[cid] is not None)
        for e in range(num_edges)
    ]

    init_state = [-1] * num_edges
    solutions: list[LoopySolution] = []
    backtracks = 0
    nodes_visited = 0
    aborted = False

    def _pair_bounds(
        state: list[int],
        cell_id: int,
        pair: tuple[int, ...],
        other: tuple[int, ...],
    ) -> tuple[int, int, int, int, int, int, int | None] | None:
        pon = 0
        punk = 0
        for e in pair:
            s = state[e]
            if s == 1:
                pon += 1
            elif s == -1:
                punk += 1
        lb = pon
        ub = pon + punk
        oon = 0
        ounk = 0
        clue = flat_clues[cell_id] if cell_id != -1 else None
        if clue is not None:
            for e in other:
                s = state[e]
                if s == 1:
                    oon += 1
                elif s == -1:
                    ounk += 1
            lb = max(lb, clue - oon - ounk)
            ub = min(ub, clue - oon)
            if lb > ub:
                return None
        return lb, ub, pon, punk, oon, ounk, clue

    def _apply_pair_tightening(
        state: list[int],
        nlb: int,
        nub: int,
        pair: tuple[int, ...],
        other: tuple[int, ...],
        pon: int,
        punk: int,
        oon: int,
        ounk: int,
        clue: int | None,
    ) -> bool:
        did_change = False
        if punk > 0:
            if nub == pon:
                for e in pair:
                    if state[e] == -1:
                        state[e] = 0
                did_change = True
            elif nlb == pon + punk:
                for e in pair:
                    if state[e] == -1:
                        state[e] = 1
                did_change = True
        if clue is not None and ounk > 0:
            if clue - nlb == oon:
                for e in other:
                    if state[e] == -1:
                        state[e] = 0
                did_change = True
            elif clue - nub == oon + ounk:
                for e in other:
                    if state[e] == -1:
                        state[e] = 1
                did_change = True
        return did_change

    def propagate(state: list[int]) -> bool:
        changed = True
        while changed:
            changed = False

            # 1. Cell clue rules
            for cid in clued_cells:
                clue = flat_clues[cid]
                assert clue is not None
                e0, e1, e2, e3 = cell_edges[cid]
                on_c = 0
                unk_c = 0
                for e in (e0, e1, e2, e3):
                    s = state[e]
                    if s == 1:
                        on_c += 1
                    elif s == -1:
                        unk_c += 1
                if on_c > clue or on_c + unk_c < clue:
                    return False
                if unk_c > 0:
                    if on_c == clue:
                        for e in (e0, e1, e2, e3):
                            if state[e] == -1:
                                state[e] = 0
                        changed = True
                    elif on_c + unk_c == clue:
                        for e in (e0, e1, e2, e3):
                            if state[e] == -1:
                                state[e] = 1
                        changed = True

            # 2. Vertex degree rules
            for vid in range(num_verts):
                inc = vert_edges[vid]
                on_v = 0
                unk_v = 0
                for e in inc:
                    s = state[e]
                    if s == 1:
                        on_v += 1
                    elif s == -1:
                        unk_v += 1
                if on_v > 2:
                    return False
                if on_v == 1 and unk_v == 0:
                    return False
                if unk_v > 0:
                    if on_v == 2 or (on_v == 0 and unk_v == 1):
                        for e in inc:
                            if state[e] == -1:
                                state[e] = 0
                        changed = True
                    elif on_v == 1 and unk_v == 1:
                        for e in inc:
                            if state[e] == -1:
                                state[e] = 1
                        changed = True

            # 3. Vertex diagonal-pair bounds (corner 3/1/2, line-hits-3/1, diagonal 3-3, etc.)
            for vid in range(num_verts):
                for ca, pa, oa, cb, pb, ob in vert_diag_splits[vid]:
                    ba = _pair_bounds(state, ca, pa, oa)
                    if ba is None:
                        return False
                    bb = _pair_bounds(state, cb, pb, ob)
                    if bb is None:
                        return False
                    lb_a, ub_a, pon_a, punk_a, oon_a, ounk_a, ka = ba
                    lb_b, ub_b, pon_b, punk_b, oon_b, ounk_b, kb = bb

                    if lb_a + lb_b > 2:
                        return False
                    if ub_a + ub_b < 2:
                        if lb_a + lb_b > 0:
                            return False
                        if punk_a > 0:
                            for e in pa:
                                if state[e] == -1:
                                    state[e] = 0
                            changed = True
                        if punk_b > 0:
                            for e in pb:
                                if state[e] == -1:
                                    state[e] = 0
                            changed = True
                    elif lb_a + lb_b >= 1:
                        nlb_a = max(lb_a, 2 - ub_b)
                        nub_a = min(ub_a, 2 - lb_b)
                        nlb_b = max(lb_b, 2 - ub_a)
                        nub_b = min(ub_b, 2 - lb_a)
                        if nlb_a > nub_a or nlb_b > nub_b:
                            return False

                        if _apply_pair_tightening(
                            state, nlb_a, nub_a, pa, oa, pon_a, punk_a, oon_a, ounk_a, ka
                        ):
                            changed = True
                        if _apply_pair_tightening(
                            state, nlb_b, nub_b, pb, ob, pon_b, punk_b, oon_b, ounk_b, kb
                        ):
                            changed = True

            # 4. Connectedness & premature loop closing
            on_deg = [0] * num_verts
            total_on = 0
            for e in range(num_edges):
                if state[e] == 1:
                    u, v = edge_endpoints[e]
                    on_deg[u] += 1
                    on_deg[v] += 1
                    total_on += 1

            if total_on == 0:
                continue

            if any(d > 2 for d in on_deg):
                return False

            comp_id = [-1] * num_verts
            num_chains = 0
            for start in range(num_verts):
                if on_deg[start] == 1 and comp_id[start] == -1:
                    cid_val = num_chains
                    num_chains += 1
                    comp_id[start] = cid_val
                    cur = start
                    prev_e = -1
                    while True:
                        nxt_e = -1
                        for e in vert_edges[cur]:
                            if e != prev_e and state[e] == 1:
                                nxt_e = e
                                break
                        if nxt_e == -1:
                            break
                        u, v = edge_endpoints[nxt_e]
                        nxt = v if u == cur else u
                        comp_id[nxt] = cid_val
                        cur = nxt
                        prev_e = nxt_e

            closed_loop_found = False
            for start in range(num_verts):
                if on_deg[start] == 2 and comp_id[start] == -1:
                    # Must be a closed loop of degree-2 vertices
                    loop_edges_cnt = 0
                    cur = start
                    prev_e = -1
                    comp_id[start] = -2
                    while True:
                        nxt_e = -1
                        for e in vert_edges[cur]:
                            if e != prev_e and state[e] == 1:
                                nxt_e = e
                                break
                        if nxt_e == -1:
                            return False
                        loop_edges_cnt += 1
                        u, v = edge_endpoints[nxt_e]
                        nxt = v if u == cur else u
                        if nxt == start:
                            break
                        comp_id[nxt] = -2
                        cur = nxt
                        prev_e = nxt_e

                    if loop_edges_cnt < total_on:
                        return False
                    # Single closed loop contains ALL 'on' edges -> every remaining -1 MUST be 0
                    for e in range(num_edges):
                        if state[e] == -1:
                            state[e] = 0
                            changed = True
                    closed_loop_found = True
                    break

            if closed_loop_found:
                continue

            # No closed loop yet; check if closing an open chain prematurely would fail
            cell_on: dict[int, int] = {}
            unsat_total = 0
            for cid in clued_cells:
                cnt = 0
                for e in cell_edges[cid]:
                    if state[e] == 1:
                        cnt += 1
                cell_on[cid] = cnt
                if cnt != flat_clues[cid]:
                    unsat_total += 1

            for e in range(num_edges):
                if state[e] != -1:
                    continue
                u, v = edge_endpoints[e]
                cu = comp_id[u]
                if cu != -1 and cu == comp_id[v]:
                    if num_chains > 1:
                        state[e] = 0
                        changed = True
                    else:
                        # Closing e would force all other unknown edges to 0
                        rem_unsat = unsat_total
                        for adj_c in edge_cells[e]:
                            clue = flat_clues[adj_c]
                            if clue is not None:
                                cur_c = cell_on[adj_c]
                                if cur_c != clue:
                                    rem_unsat -= 1
                                if cur_c + 1 != clue:
                                    rem_unsat += 1
                        if rem_unsat > 0:
                            state[e] = 0
                            changed = True

        return True

    def _is_valid_complete_loop(state: list[int]) -> bool:
        on_edges = [e for e in range(num_edges) if state[e] == 1]
        if not on_edges:
            return False
        on_deg = [0] * num_verts
        active_verts: set[int] = set()
        uf = UnionFind(num_verts)
        for e in on_edges:
            u, v = edge_endpoints[e]
            on_deg[u] += 1
            on_deg[v] += 1
            active_verts.add(u)
            active_verts.add(v)
            uf.union(u, v)
        if any(on_deg[v] != 2 for v in active_verts):
            return False
        roots = {uf.find(v) for v in active_verts}
        if len(roots) != 1:
            return False
        for cid in clued_cells:
            cnt = sum(1 for e in cell_edges[cid] if state[e] == 1)
            if cnt != flat_clues[cid]:
                return False
        return True

    def _build_solution(state: list[int]) -> LoopySolution:
        loop_edges = tuple(
            edge_meta_item
            for e, edge_meta_item in enumerate(topo.edge_meta)
            if state[e] == 1
        )
        h_grid = tuple(
            tuple("on" if state[r * cols + c] == 1 else "off" for c in range(cols))
            for r in range(rows + 1)
        )
        v_grid = tuple(
            tuple(
                "on" if state[topo.num_h + r * (cols + 1) + c] == 1 else "off"
                for c in range(cols + 1)
            )
            for r in range(rows)
        )
        return LoopySolution(loop_edges=loop_edges, h_edges=h_grid, v_edges=v_grid)

    def _pick_branch_edge(state: list[int]) -> tuple[int, tuple[int, int]] | None:
        on_deg = [0] * num_verts
        unk_deg = [0] * num_verts
        for e in range(num_edges):
            s = state[e]
            u, v = edge_endpoints[e]
            if s == 1:
                on_deg[u] += 1
                on_deg[v] += 1
            elif s == -1:
                unk_deg[u] += 1
                unk_deg[v] += 1

        # Compute cell tightness for each clued cell
        cell_score: dict[int, int] = {}
        for cid in clued_cells:
            clue = flat_clues[cid]
            assert clue is not None
            on_c = 0
            unk_c = 0
            for e in cell_edges[cid]:
                s = state[e]
                if s == 1:
                    on_c += 1
                elif s == -1:
                    unk_c += 1
            if unk_c > 0:
                need = clue - on_c
                # Lower score = tighter / stronger clue (0=tightest, 3 before 1/2)
                cell_score[cid] = min(need, unk_c - need) * 10 + (3 - clue)

        best_e = -1
        best_key = (10**9, 10**9, 10**9, 10**9)
        prefer_one = True

        for e in range(num_edges):
            if state[e] != -1:
                continue
            u, v = edge_endpoints[e]
            touches_endpoint = 1 if (on_deg[u] == 1 or on_deg[v] == 1) else 0
            min_cell_sc = 100
            want_one_votes = 0
            want_zero_votes = 0
            for cid in edge_cells[e]:
                if cid in cell_score:
                    min_cell_sc = min(min_cell_sc, cell_score[cid])
                    clue = flat_clues[cid]
                    assert clue is not None
                    on_c = sum(1 for ce in cell_edges[cid] if state[ce] == 1)
                    unk_c = sum(1 for ce in cell_edges[cid] if state[ce] == -1)
                    if 2 * (clue - on_c) >= unk_c:
                        want_one_votes += 1
                    else:
                        want_zero_votes += 1

            min_vert_unk = min(unk_deg[u], unk_deg[v])
            key = (
                0 if touches_endpoint else 1,
                min_cell_sc,
                min_vert_unk,
                -edge_clue_weight[e],
            )
            if key < best_key:
                best_key = key
                best_e = e
                prefer_one = touches_endpoint == 1 or want_one_votes >= want_zero_votes

        if best_e == -1:
            return None
        return best_e, ((1, 0) if prefer_one else (0, 1))

    def search(state: list[int]) -> None:
        nonlocal backtracks, nodes_visited, aborted
        if len(solutions) >= limit or aborted:
            return
        nodes_visited += 1
        if node_limit is not None and nodes_visited > node_limit:
            aborted = True
            return
        if deadline_mono is not None and (nodes_visited & 31) == 0:
            if time.monotonic() > deadline_mono:
                raise TimeoutError("Loopy solver exceeded deadline.")

        if not propagate(state):
            return

        picked = _pick_branch_edge(state)
        if picked is None:
            if _is_valid_complete_loop(state):
                solutions.append(_build_solution(state))
            return

        best_e, order = picked
        backtracks += 1
        for val in order:
            if len(solutions) >= limit or aborted:
                return
            nxt = state.copy()
            nxt[best_e] = val
            search(nxt)

    search(init_state)
    return SolveResult(
        count=len(solutions),
        solutions=solutions,
        backtracks=backtracks,
        nodes_visited=nodes_visited,
        aborted_by_node_limit=aborted,
    )


class LoopyGame:
    """Stateful Slitherlink (Loopy) board enforcing single-loop win condition."""

    def __init__(
        self, rows: int, cols: int, raw_clues: Sequence[Sequence[int | None]]
    ) -> None:
        clues = validate_clues(rows, cols, raw_clues)
        self.rows = rows
        self.cols = cols
        self.clues: list[list[int | None]] = clues
        self._topo = build_topology(rows, cols)
        self._h_edges: list[list[str]] = [["clear"] * cols for _ in range(rows + 1)]
        self._v_edges: list[list[str]] = [["clear"] * (cols + 1) for _ in range(rows)]
        self._clued_coords: tuple[tuple[int, int, int], ...] = tuple(
            (r, c, clues[r][c])  # type: ignore[misc]
            for r in range(rows)
            for c in range(cols)
            if clues[r][c] is not None
        )

    def validate_edge_coords(self, edge_type: Any, r: Any, c: Any) -> str | None:
        """Validate ``(type, r, c)`` edge coordinates; return error string or None."""
        if edge_type not in ("h", "v"):
            return f"edge type {edge_type!r} must be 'h' or 'v'."
        if not _is_int_not_bool(r) or not _is_int_not_bool(c):
            return f"edge coordinates (r={r!r}, c={c!r}) must be non-bool integers."
        if edge_type == "h":
            if not (0 <= r <= self.rows and 0 <= c < self.cols):
                return (
                    f"horizontal edge h({r}, {c}) out of bounds "
                    f"(valid: 0<=r<={self.rows}, 0<=c<{self.cols})."
                )
        else:
            if not (0 <= r < self.rows and 0 <= c <= self.cols):
                return (
                    f"vertical edge v({r}, {c}) out of bounds "
                    f"(valid: 0<=r<{self.rows}, 0<=c<={self.cols})."
                )
        return None

    def get_edge(self, edge_type: str, r: int, c: int) -> str:
        err = self.validate_edge_coords(edge_type, r, c)
        if err is not None:
            raise ValueError(err)
        if edge_type == "h":
            return self._h_edges[r][c]
        return self._v_edges[r][c]

    def set_edge(self, edge_type: str, r: int, c: int, state: str) -> str:
        """Set edge state to ``'on'``, ``'off'``, or ``'clear'``; return previous state."""
        err = self.validate_edge_coords(edge_type, r, c)
        if err is not None:
            raise ValueError(err)
        if state not in EDGE_STATES:
            raise ValueError(f"Invalid edge state {state!r}; expected one of {EDGE_STATES}.")
        if edge_type == "h":
            prev = self._h_edges[r][c]
            self._h_edges[r][c] = state
            return prev
        prev = self._v_edges[r][c]
        self._v_edges[r][c] = state
        return prev

    def h_edges_copy(self) -> list[list[str]]:
        return [list(row) for row in self._h_edges]

    def v_edges_copy(self) -> list[list[str]]:
        return [list(row) for row in self._v_edges]

    def clues_copy(self) -> list[list[int | None]]:
        return [list(row) for row in self.clues]

    def on_count(self) -> int:
        return sum(1 for row in self._h_edges for s in row if s == "on") + sum(
            1 for row in self._v_edges for s in row if s == "on"
        )

    def cell_edge_counts(self, r: int, c: int) -> tuple[int, int]:
        """Return ``(on_cnt, clear_cnt)`` for cell ``(r, c)``."""
        edges = (
            self._h_edges[r][c],
            self._h_edges[r + 1][c],
            self._v_edges[r][c],
            self._v_edges[r][c + 1],
        )
        on_cnt = 0
        clear_cnt = 0
        for s in edges:
            if s == "on":
                on_cnt += 1
            elif s == "clear":
                clear_cnt += 1
        return on_cnt, clear_cnt

    def clued_total_count(self) -> int:
        return len(self._clued_coords)

    def clued_satisfied_count(self) -> int:
        sat = 0
        for r, c, clue in self._clued_coords:
            on_cnt, _ = self.cell_edge_counts(r, c)
            if on_cnt == clue:
                sat += 1
        return sat

    def invalid_cells(self) -> list[list[int]]:
        """Return sorted ``[r, c]`` clued cells with ``on > clue`` or ``on + clear < clue``."""
        bad: list[list[int]] = []
        for r, c, clue in self._clued_coords:
            on_cnt, clear_cnt = self.cell_edge_counts(r, c)
            if on_cnt > clue or on_cnt + clear_cnt < clue:
                bad.append([r, c])
        return bad

    def vertex_edge_counts(self, vr: int, vc: int) -> tuple[int, int]:
        """Return ``(on_deg, clear_deg)`` for vertex ``(vr, vc)``."""
        on_deg = 0
        clear_deg = 0
        if vr > 0:
            s = self._v_edges[vr - 1][vc]
            if s == "on":
                on_deg += 1
            elif s == "clear":
                clear_deg += 1
        if vr < self.rows:
            s = self._v_edges[vr][vc]
            if s == "on":
                on_deg += 1
            elif s == "clear":
                clear_deg += 1
        if vc > 0:
            s = self._h_edges[vr][vc - 1]
            if s == "on":
                on_deg += 1
            elif s == "clear":
                clear_deg += 1
        if vc < self.cols:
            s = self._h_edges[vr][vc]
            if s == "on":
                on_deg += 1
            elif s == "clear":
                clear_deg += 1
        return on_deg, clear_deg

    def invalid_vertices(self) -> list[list[int]]:
        """Return sorted ``[vr, vc]`` vertices with ``on_deg > 2`` or trapped dead ends."""
        bad: list[list[int]] = []
        for vr in range(self.rows + 1):
            for vc in range(self.cols + 1):
                on_deg, clear_deg = self.vertex_edge_counts(vr, vc)
                if on_deg > 2 or (on_deg == 1 and clear_deg == 0):
                    bad.append([vr, vc])
        return bad

    def _collect_on_graph(self) -> tuple[dict[int, int], list[tuple[int, int]]]:
        """Collect active vertex degrees and ``(u, v)`` pairs for all ``'on'`` edges."""
        stride = self.cols + 1
        on_deg: dict[int, int] = {}
        edges_uv: list[tuple[int, int]] = []

        for r in range(self.rows + 1):
            for c in range(self.cols):
                if self._h_edges[r][c] == "on":
                    u = r * stride + c
                    v = u + 1
                    on_deg[u] = on_deg.get(u, 0) + 1
                    on_deg[v] = on_deg.get(v, 0) + 1
                    edges_uv.append((u, v))

        for r in range(self.rows):
            for c in range(self.cols + 1):
                if self._v_edges[r][c] == "on":
                    u = r * stride + c
                    v = u + stride
                    on_deg[u] = on_deg.get(u, 0) + 1
                    on_deg[v] = on_deg.get(v, 0) + 1
                    edges_uv.append((u, v))

        return on_deg, edges_uv

    def loop_component_count(self) -> int:
        """Return number of connected components among vertices incident to ``'on'`` edges."""
        on_deg, edges_uv = self._collect_on_graph()
        if not on_deg:
            return 0
        uf = UnionFind(on_deg.keys())
        for u, v in edges_uv:
            uf.union(u, v)
        return uf.component_count()

    def is_solved(self) -> bool:
        """Return True iff all clues match and ``'on'`` edges form a single closed loop."""
        for r, c, clue in self._clued_coords:
            on_cnt, _ = self.cell_edge_counts(r, c)
            if on_cnt != clue:
                return False

        on_deg, edges_uv = self._collect_on_graph()
        if not edges_uv:
            return False
        if any(deg != 2 for deg in on_deg.values()):
            return False

        uf = UnionFind(on_deg.keys())
        for u, v in edges_uv:
            uf.union(u, v)
        return uf.component_count() == 1
