"""Pure-Python Bridges (Hashiwokakero) engine and constraint-propagation unique solver."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

from puregamebench.games._solvers.union_find import UnionFind


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_islands(
    rows: int, cols: int, raw_islands: Any
) -> list[tuple[int, int, int]]:
    """Validate and canonically sort ``[(r, c, deg), ...]`` island specifications."""
    if not _is_int_not_bool(rows) or not _is_int_not_bool(cols) or rows < 2 or cols < 2:
        raise ValueError(f"Invalid grid dimensions ({rows!r}, {cols!r}); expected ints >= 2.")
    if not isinstance(raw_islands, (list, tuple)) or len(raw_islands) < 2:
        raise ValueError("islands must be a list/tuple of at least 2 [r, c, deg] entries.")

    parsed: list[tuple[int, int, int]] = []
    coords: set[tuple[int, int]] = set()
    for idx, item in enumerate(raw_islands):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"islands[{idx}] must be a 3-element [r, c, deg] sequence.")
        r, c, deg = item[0], item[1], item[2]
        if not _is_int_not_bool(r) or not (0 <= r < rows):
            raise ValueError(f"islands[{idx}].r={r!r} out of range 0..{rows - 1}.")
        if not _is_int_not_bool(c) or not (0 <= c < cols):
            raise ValueError(f"islands[{idx}].c={c!r} out of range 0..{cols - 1}.")
        if not _is_int_not_bool(deg) or not (1 <= deg <= 8):
            raise ValueError(f"islands[{idx}].deg={deg!r} must be an integer in 1..8.")
        coord = (r, c)
        if coord in coords:
            raise ValueError(f"Duplicate island coordinate at {coord}.")
        coords.add(coord)
        parsed.append((r, c, deg))

    for r, c, _ in parsed:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (r + dr, c + dc) in coords:
                raise ValueError(
                    f"Islands at ({r}, {c}) and ({r + dr}, {c + dc}) are orthogonally adjacent "
                    "(minimum spacing >= 2 required)."
                )

    parsed.sort(key=lambda item: (item[0], item[1]))
    return parsed


@dataclass(frozen=True)
class CandidateEdge:
    """Undirected orthogonal candidate edge between two consecutive aligned islands."""

    index: int
    u: int
    v: int
    r1: int
    c1: int
    r2: int
    c2: int
    is_horiz: bool


@dataclass(frozen=True)
class CandidateGraph:
    """Precomputed candidate edges, incidence lists, and crossing bitmasks."""

    islands: list[tuple[int, int, int]]
    coord_to_idx: dict[tuple[int, int], int]
    edges: list[CandidateEdge]
    edge_by_coords: dict[tuple[tuple[int, int], tuple[int, int]], int]
    adj: list[list[int]]
    cross_mask: list[int]


def build_candidate_graph(
    islands: list[tuple[int, int, int]],
) -> CandidateGraph:
    """Build candidate non-intermediate orthogonal edges and crossing bitmasks."""
    n = len(islands)
    coord_to_idx = {(r, c): i for i, (r, c, _) in enumerate(islands)}
    adj: list[list[int]] = [[] for _ in range(n)]
    edges: list[CandidateEdge] = []
    edge_by_coords: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}

    by_row: dict[int, list[int]] = {}
    by_col: dict[int, list[int]] = {}
    for idx, (r, c, _) in enumerate(islands):
        by_row.setdefault(r, []).append(idx)
        by_col.setdefault(c, []).append(idx)

    # Islands are already sorted by (r, c), so each row/col list is in increasing order.
    horiz_indices: list[int] = []
    vert_indices: list[int] = []

    for row_nodes in by_row.values():
        for i in range(len(row_nodes) - 1):
            u = row_nodes[i]
            v = row_nodes[i + 1]
            r1, c1, _ = islands[u]
            r2, c2, _ = islands[v]
            e_idx = len(edges)
            edges.append(CandidateEdge(e_idx, u, v, r1, c1, r2, c2, True))
            edge_by_coords[((r1, c1), (r2, c2))] = e_idx
            adj[u].append(e_idx)
            adj[v].append(e_idx)
            horiz_indices.append(e_idx)

    for col_nodes in by_col.values():
        for i in range(len(col_nodes) - 1):
            u = col_nodes[i]
            v = col_nodes[i + 1]
            r1, c1, _ = islands[u]
            r2, c2, _ = islands[v]
            e_idx = len(edges)
            edges.append(CandidateEdge(e_idx, u, v, r1, c1, r2, c2, False))
            edge_by_coords[((r1, c1), (r2, c2))] = e_idx
            adj[u].append(e_idx)
            adj[v].append(e_idx)
            vert_indices.append(e_idx)

    cross_mask = [0] * len(edges)
    for hi in horiz_indices:
        he = edges[hi]
        hr = he.r1
        hc1, hc2 = he.c1, he.c2
        for vi in vert_indices:
            ve = edges[vi]
            vc = ve.c1
            if hc1 < vc < hc2 and ve.r1 < hr < ve.r2:
                cross_mask[hi] |= 1 << vi
                cross_mask[vi] |= 1 << hi

    return CandidateGraph(
        islands=islands,
        coord_to_idx=coord_to_idx,
        edges=edges,
        edge_by_coords=edge_by_coords,
        adj=adj,
        cross_mask=cross_mask,
    )


@dataclass(frozen=True)
class SolveResult:
    """Output of bounded unique-solution Bridges solver."""

    count: int
    solutions: list[list[tuple[int, int, int, int, int]]]
    backtracks: int


def count_solutions(
    rows: int,
    cols: int,
    raw_islands: Sequence[Sequence[int]],
    *,
    limit: int = 2,
    deadline_mono: float | None = None,
) -> SolveResult:
    """Find up to ``limit`` valid single-component Hashiwokakero solutions."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("Bridges solver exceeded deadline before starting.")

    islands = validate_islands(rows, cols, raw_islands)
    graph = build_candidate_graph(islands)
    n = len(islands)
    m = len(graph.edges)
    degs = [d for _, _, d in islands]

    if sum(degs) % 2 != 0:
        return SolveResult(count=0, solutions=[], backtracks=0)
    for u in range(n):
        if degs[u] > 2 * len(graph.adj[u]):
            return SolveResult(count=0, solutions=[], backtracks=0)

    uf_all = UnionFind(n)
    for e in graph.edges:
        uf_all.union(e.u, e.v)
    if uf_all.component_count() > 1:
        return SolveResult(count=0, solutions=[], backtracks=0)

    adj = graph.adj
    cross_mask = graph.cross_mask
    edge_uv = [(e.u, e.v) for e in graph.edges]
    lb = [0] * m
    ub = [min(2, degs[e.u], degs[e.v]) for e in graph.edges]

    solutions: list[list[tuple[int, int, int, int, int]]] = []
    backtracks = 0
    nodes_visited = 0

    def propagate(cur_lb: list[int], cur_ub: list[int]) -> bool:
        changed = True
        while changed:
            changed = False

            for e_idx in range(m):
                if cur_lb[e_idx] >= 1:
                    mask = cross_mask[e_idx]
                    while mask:
                        lsb = mask & -mask
                        c_idx = lsb.bit_length() - 1
                        mask ^= lsb
                        if cur_lb[c_idx] >= 1:
                            return False
                        if cur_ub[c_idx] > 0:
                            cur_ub[c_idx] = 0
                            changed = True

            for u in range(n):
                inc = adj[u]
                min_sum = 0
                max_sum = 0
                for e_idx in inc:
                    min_sum += cur_lb[e_idx]
                    max_sum += cur_ub[e_idx]
                target = degs[u]
                if target < min_sum or target > max_sum:
                    return False

                for e_idx in inc:
                    el = cur_lb[e_idx]
                    eu = cur_ub[e_idx]
                    if el == eu:
                        continue
                    other_min = min_sum - el
                    other_max = max_sum - eu
                    new_lb = target - other_max
                    new_ub = target - other_min
                    if new_lb > el:
                        if new_lb > eu:
                            return False
                        cur_lb[e_idx] = new_lb
                        min_sum += new_lb - el
                        el = new_lb
                        changed = True
                    if new_ub < eu:
                        if new_ub < el:
                            return False
                        cur_ub[e_idx] = new_ub
                        max_sum -= eu - new_ub
                        changed = True

            # Check possible connectivity across edges with cur_ub >= 1.
            uf_poss = UnionFind(n)
            for e_idx in range(m):
                if cur_ub[e_idx] >= 1:
                    u, v = edge_uv[e_idx]
                    uf_poss.union(u, v)
            if uf_poss.component_count() > 1:
                return False

            # Prevent single-edge saturation of an incomplete active component.
            uf_lb = UnionFind(n)
            for e_idx in range(m):
                if cur_lb[e_idx] >= 1:
                    u, v = edge_uv[e_idx]
                    uf_lb.union(u, v)
            if uf_lb.component_count() > 1:
                comp_rem: dict[int, int] = {}
                for u in range(n):
                    rem_u = degs[u]
                    for e_idx in adj[u]:
                        rem_u -= cur_lb[e_idx]
                    rep = uf_lb.find(u)
                    comp_rem[rep] = comp_rem.get(rep, 0) + rem_u

                for e_idx in range(m):
                    el = cur_lb[e_idx]
                    eu = cur_ub[e_idx]
                    if el >= eu:
                        continue
                    u, v = edge_uv[e_idx]
                    ru = uf_lb.find(u)
                    rv = uf_lb.find(v)
                    if ru != rv:
                        if uf_lb.component_size(u) + uf_lb.component_size(v) < n:
                            rem_u = comp_rem[ru]
                            rem_v = comp_rem[rv]
                            if rem_u == rem_v and rem_u == eu:
                                cur_ub[e_idx] = eu - 1
                                if cur_ub[e_idx] < el:
                                    return False
                                changed = True
                    elif uf_lb.component_size(u) < n:
                        rem_c = comp_rem[ru]
                        max_d = eu - el
                        if rem_c == 2 * max_d and max_d >= 1:
                            cur_ub[e_idx] = eu - 1
                            if cur_ub[e_idx] < el:
                                return False
                            changed = True

        return True

    def search(cur_lb: list[int], cur_ub: list[int]) -> None:
        nonlocal backtracks, nodes_visited
        if len(solutions) >= limit:
            return
        nodes_visited += 1
        if deadline_mono is not None and (nodes_visited & 31) == 0:
            if time.monotonic() > deadline_mono:
                raise TimeoutError("Bridges solver exceeded deadline.")

        if not propagate(cur_lb, cur_ub):
            return

        # Pick tightest undecided island and most constrained incident edge.
        best_u = -1
        best_slack = 10**9
        best_undec = 10**9
        for u in range(n):
            undec = 0
            slack = 0
            for e_idx in adj[u]:
                span = cur_ub[e_idx] - cur_lb[e_idx]
                if span > 0:
                    undec += 1
                    slack += span
            if undec > 0 and (slack < best_slack or (slack == best_slack and undec < best_undec)):
                best_u = u
                best_slack = slack
                best_undec = undec

        if best_u == -1:
            # All edges fixed; verify crossings, single connectivity, and exact degrees defensively.
            active_leaf = 0
            for e_idx in range(m):
                if cur_lb[e_idx] >= 1:
                    if active_leaf & cross_mask[e_idx]:
                        return
                    active_leaf |= 1 << e_idx
            uf_check = UnionFind(n)
            for e_idx in range(m):
                if cur_lb[e_idx] >= 1:
                    u, v = edge_uv[e_idx]
                    uf_check.union(u, v)
            if uf_check.component_count() != 1:
                return
            for u in range(n):
                if sum(cur_lb[e_idx] for e_idx in adj[u]) != degs[u]:
                    return
            sol = sorted(
                (e.r1, e.c1, e.r2, e.c2, cur_lb[e.index])
                for e in graph.edges
                if cur_lb[e.index] > 0
            )
            solutions.append(sol)
            return

        best_e = -1
        best_score = (10**9, 10**9)
        for e_idx in adj[best_u]:
            span = cur_ub[e_idx] - cur_lb[e_idx]
            if span > 0:
                score = (span, -cross_mask[e_idx].bit_count())
                if score < best_score:
                    best_score = score
                    best_e = e_idx

        backtracks += 1
        lo = cur_lb[best_e]
        hi = cur_ub[best_e]
        for val in range(hi, lo - 1, -1):
            if len(solutions) >= limit:
                return
            nxt_lb = cur_lb.copy()
            nxt_ub = cur_ub.copy()
            nxt_lb[best_e] = val
            nxt_ub[best_e] = val
            search(nxt_lb, nxt_ub)

    search(lb, ub)
    return SolveResult(count=len(solutions), solutions=solutions, backtracks=backtracks)


class BridgesGame:
    """Stateful Bridges (Hashiwokakero) board supporting crossing and UnionFind checks."""

    def __init__(self, rows: int, cols: int, raw_islands: Sequence[Sequence[int]]) -> None:
        islands = validate_islands(rows, cols, raw_islands)
        self.rows = rows
        self.cols = cols
        self._graph = build_candidate_graph(islands)
        self._counts = [0] * len(self._graph.edges)
        self._active_mask = 0
        self._cell_candidates = self._build_cell_candidates()

    def _build_cell_candidates(self) -> dict[tuple[int, int], list[int]]:
        lookup: dict[tuple[int, int], list[int]] = {}
        for e in self._graph.edges:
            if e.is_horiz:
                for c in range(e.c1 + 1, e.c2):
                    lookup.setdefault((e.r1, c), []).append(e.index)
            else:
                for r in range(e.r1 + 1, e.r2):
                    lookup.setdefault((r, e.c1), []).append(e.index)
        return lookup

    @property
    def islands(self) -> list[tuple[int, int, int]]:
        return list(self._graph.islands)

    @property
    def island_count(self) -> int:
        return len(self._graph.islands)

    @property
    def candidate_edges(self) -> list[CandidateEdge]:
        return list(self._graph.edges)

    def is_island(self, r: int, c: int) -> bool:
        return (r, c) in self._graph.coord_to_idx

    def island_target_at(self, r: int, c: int) -> int | None:
        idx = self._graph.coord_to_idx.get((r, c))
        if idx is None:
            return None
        return self._graph.islands[idx][2]

    def resolve_candidate_edge(
        self, r1: int, c1: int, r2: int, c2: int
    ) -> tuple[CandidateEdge | None, str | None]:
        """Validate endpoints and return canonical CandidateEdge or human-readable error."""
        if not _is_int_not_bool(r1) or not (0 <= r1 < self.rows):
            return None, f"r1={r1!r} must be an integer in 0..{self.rows - 1}."
        if not _is_int_not_bool(c1) or not (0 <= c1 < self.cols):
            return None, f"c1={c1!r} must be an integer in 0..{self.cols - 1}."
        if not _is_int_not_bool(r2) or not (0 <= r2 < self.rows):
            return None, f"r2={r2!r} must be an integer in 0..{self.rows - 1}."
        if not _is_int_not_bool(c2) or not (0 <= c2 < self.cols):
            return None, f"c2={c2!r} must be an integer in 0..{self.cols - 1}."

        if (r1, c1) == (r2, c2):
            return None, f"Endpoints ({r1}, {c1}) and ({r2}, {c2}) must be distinct islands."
        if (r1, c1) not in self._graph.coord_to_idx:
            return None, f"({r1}, {c1}) is not an island."
        if (r2, c2) not in self._graph.coord_to_idx:
            return None, f"({r2}, {c2}) is not an island."
        if r1 != r2 and c1 != c2:
            return None, (
                f"Endpoints ({r1}, {c1}) and ({r2}, {c2}) are diagonal; "
                "bridges must be horizontal or vertical."
            )

        p1, p2 = ((r1, c1), (r2, c2)) if (r1, c1) < (r2, c2) else ((r2, c2), (r1, c1))
        e_idx = self._graph.edge_by_coords.get((p1, p2))
        if e_idx is None:
            return None, (
                f"Bridge between {p1} and {p2} crosses over an intermediate island."
            )
        return self._graph.edges[e_idx], None

    def validate_set_bridge(
        self, r1: int, c1: int, r2: int, c2: int, count: int
    ) -> str | None:
        """Validate endpoints, count, and crossing prohibition against active bridges."""
        if not _is_int_not_bool(count) or count not in (0, 1, 2):
            return f"count={count!r} must be 0, 1, or 2."
        edge, err = self.resolve_candidate_edge(r1, c1, r2, c2)
        if err is not None or edge is None:
            return err or "Invalid bridge endpoints."

        if count >= 1:
            conflict_mask = self._active_mask & self._graph.cross_mask[edge.index]
            if conflict_mask:
                lsb = conflict_mask & -conflict_mask
                c_idx = lsb.bit_length() - 1
                ce = self._graph.edges[c_idx]
                return (
                    f"Bridge ({edge.r1},{edge.c1})-({edge.r2},{edge.c2}) crosses "
                    f"active bridge ({ce.r1},{ce.c1})-({ce.r2},{ce.c2}) (count={self._counts[c_idx]})."
                )
        return None

    def set_bridge(self, r1: int, c1: int, r2: int, c2: int, count: int) -> int:
        """Set bridge count (0|1|2) between two valid islands, returning previous count."""
        err = self.validate_set_bridge(r1, c1, r2, c2, count)
        if err is not None:
            raise ValueError(err)
        p1, p2 = ((r1, c1), (r2, c2)) if (r1, c1) < (r2, c2) else ((r2, c2), (r1, c1))
        e_idx = self._graph.edge_by_coords[(p1, p2)]
        prev = self._counts[e_idx]
        self._counts[e_idx] = count
        if count >= 1:
            self._active_mask |= 1 << e_idx
        else:
            self._active_mask &= ~(1 << e_idx)
        return prev

    def get_bridge(self, r1: int, c1: int, r2: int, c2: int) -> int:
        edge, err = self.resolve_candidate_edge(r1, c1, r2, c2)
        if err is not None or edge is None:
            raise ValueError(err or "Invalid bridge endpoints.")
        return self._counts[edge.index]

    def island_degrees(self) -> list[int]:
        """Return current incident bridge count sum for each island in index order."""
        n = len(self._graph.islands)
        degrees = [0] * n
        for e in self._graph.edges:
            cnt = self._counts[e.index]
            if cnt:
                degrees[e.u] += cnt
                degrees[e.v] += cnt
        return degrees

    def components(self) -> tuple[list[int], int]:
        """Return deterministic 0-indexed component IDs per island and component count."""
        n = len(self._graph.islands)
        uf = UnionFind(n)
        for e in self._graph.edges:
            if self._counts[e.index] >= 1:
                uf.union(e.u, e.v)
        root_to_id: dict[int, int] = {}
        comp_ids: list[int] = []
        for idx in range(n):
            root = uf.find(idx)
            cid = root_to_id.get(root)
            if cid is None:
                cid = len(root_to_id)
                root_to_id[root] = cid
            comp_ids.append(cid)
        return comp_ids, uf.component_count()

    def is_solved(self) -> bool:
        """Return True iff every island matches its target degree AND graph is 1 component."""
        degrees = self.island_degrees()
        for idx, (_, _, target) in enumerate(self._graph.islands):
            if degrees[idx] != target:
                return False
        _, comp_count = self.components()
        return comp_count == 1

    def active_bridges(self) -> list[dict[str, int]]:
        """Return canonical list of active bridges (count >= 1) sorted by endpoints."""
        out: list[dict[str, int]] = []
        for e in self._graph.edges:
            cnt = self._counts[e.index]
            if cnt >= 1:
                out.append(
                    {
                        "r1": e.r1,
                        "c1": e.c1,
                        "r2": e.r2,
                        "c2": e.c2,
                        "count": cnt,
                    }
                )
        out.sort(key=lambda b: (b["r1"], b["c1"], b["r2"], b["c2"]))
        return out

    def cell_bridge_visual(self, r: int, c: int) -> tuple[str, int]:
        """Return ('h'|'v', count) if an active bridge passes through water cell (r, c)."""
        for e_idx in self._cell_candidates.get((r, c), ()):
            cnt = self._counts[e_idx]
            if cnt > 0:
                e = self._graph.edges[e_idx]
                return ("h" if e.is_horiz else "v"), cnt
        return "", 0

    def cell_bridge_visual_with_component(
        self, r: int, c: int, comp_ids: list[int]
    ) -> tuple[str, int, int]:
        """Return ('h'|'v', count, component_id) if an active bridge passes through (r, c)."""
        for e_idx in self._cell_candidates.get((r, c), ()):
            cnt = self._counts[e_idx]
            if cnt > 0:
                e = self._graph.edges[e_idx]
                return ("h" if e.is_horiz else "v"), cnt, comp_ids[e.u]
        return "", 0, -1
