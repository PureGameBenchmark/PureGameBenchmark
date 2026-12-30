"""Fast pure-Python 3-tier Bridges (Hashiwokakero) generator with strict unique solver."""
from __future__ import annotations

import random
import time

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games._solvers.union_find import UnionFind
from puregamebench.games.bridges.engine import (
    CandidateGraph,
    build_candidate_graph,
    count_solutions,
)

# (rows, cols, min_islands, max_islands)
BRIDGES_TIER_SPECS: dict[Tier, tuple[int, int, int, int]] = {
    "easy": (7, 7, 8, 12),
    "medium": (9, 9, 14, 20),
    "hard": (11, 11, 22, 30),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}

_DIRS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Bridges puzzle generation exceeded deadline ({context}).")


def compute_bridges_primary(tier: Tier, island_count: int, backtracks: int) -> int:
    """Compute strictly tier-banded numeric difficulty_metrics['primary']."""
    base = _TIER_PRIMARY_BASE[tier]
    return base + min(999, max(0, island_count * 10 + backtracks))


def _has_adjacent_island(r: int, c: int, island_set: set[tuple[int, int]]) -> bool:
    for dr, dc in _DIRS:
        if (r + dr, c + dc) in island_set:
            return True
    return False


def _grow_spanning_tree_with_cycles(
    rows: int,
    cols: int,
    target_islands: int,
    rng: random.Random,
) -> tuple[list[tuple[int, int]], list[tuple[tuple[int, int], tuple[int, int], int]]] | None:
    """Grow a random non-crossing connected spanning tree plus occasional cycle edges."""
    start = (rng.randrange(rows), rng.randrange(cols))
    coords: list[tuple[int, int]] = [start]
    coord_set: set[tuple[int, int]] = {start}
    bridge_cells: set[tuple[int, int]] = set()
    active_edges: list[tuple[tuple[int, int], tuple[int, int], int]] = []

    while len(coords) < target_islands:
        extensions: list[tuple[tuple[int, int], tuple[int, int], list[tuple[int, int]]]] = []
        for r, c in coords:
            for dr, dc in _DIRS:
                step = 1
                passed: list[tuple[int, int]] = []
                while True:
                    nr = r + step * dr
                    nc = c + step * dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        break
                    if (nr, nc) in coord_set or (nr, nc) in bridge_cells:
                        break
                    if step >= 2 and not _has_adjacent_island(nr, nc, coord_set):
                        extensions.append(((r, c), (nr, nc), list(passed)))
                    passed.append((nr, nc))
                    step += 1

        if not extensions:
            return None

        # Slightly prefer compact spans (2..4 cells) while keeping long spans possible.
        weights = [1.0 / (len(ext[2]) + 0.5) for ext in extensions]
        src, dst, spanned = rng.choices(extensions, weights=weights, k=1)[0]
        cnt = 1 if rng.random() < 0.62 else 2

        coords.append(dst)
        coord_set.add(dst)
        bridge_cells.update(spanned)
        p1, p2 = (src, dst) if src < dst else (dst, src)
        active_edges.append((p1, p2, cnt))

    # Build candidate graph to add occasional non-crossing cycle edges cleanly.
    dummy_islands = sorted((r, c, 1) for r, c in coords)
    graph = build_candidate_graph(dummy_islands)
    counts = [0] * len(graph.edges)
    active_mask = 0
    for p1, p2, cnt in active_edges:
        e_idx = graph.edge_by_coords[(p1, p2)]
        counts[e_idx] = cnt
        active_mask |= 1 << e_idx

    unused = [e.index for e in graph.edges if counts[e.index] == 0]
    rng.shuffle(unused)
    max_cycles = max(1, target_islands // 4)
    added = 0
    for e_idx in unused:
        if added >= max_cycles:
            break
        if active_mask & graph.cross_mask[e_idx]:
            continue
        if rng.random() < 0.45:
            counts[e_idx] = 1 if rng.random() < 0.65 else 2
            active_mask |= 1 << e_idx
            added += 1

    final_edges = [
        ((e.r1, e.c1), (e.r2, e.c2), counts[e.index])
        for e in graph.edges
        if counts[e.index] > 0
    ]
    return [p for p, _, _ in dummy_islands], final_edges


def _counts_from_solution(
    graph: CandidateGraph,
    sol: list[tuple[int, int, int, int, int]],
) -> list[int]:
    counts = [0] * len(graph.edges)
    for r1, c1, r2, c2, cnt in sol:
        e_idx = graph.edge_by_coords[((r1, c1), (r2, c2))]
        counts[e_idx] = cnt
    return counts


def _is_connected_counts(graph: CandidateGraph, counts: list[int]) -> bool:
    n = len(graph.islands)
    uf = UnionFind(n)
    for e in graph.edges:
        if counts[e.index] >= 1:
            uf.union(e.u, e.v)
    return uf.component_count() == 1


def _islands_from_counts(
    coords: list[tuple[int, int]],
    graph: CandidateGraph,
    counts: list[int],
) -> list[list[int]] | None:
    degs = [0] * len(coords)
    for e in graph.edges:
        cnt = counts[e.index]
        if cnt:
            degs[e.u] += cnt
            degs[e.v] += cnt
    if any(d < 1 or d > 8 for d in degs):
        return None
    return [[r, c, degs[idx]] for idx, (r, c) in enumerate(coords)]


def _try_repair_to_unique(
    rows: int,
    cols: int,
    coords: list[tuple[int, int]],
    graph: CandidateGraph,
    sol1: list[tuple[int, int, int, int, int]],
    sol2: list[tuple[int, int, int, int, int]],
    rng: random.Random,
    deadline_mono: float | None,
) -> tuple[list[list[int]], list[tuple[int, int, int, int, int]], int] | None:
    """Break a 2-solution ambiguity while preserving connectivity and non-crossing."""
    c1 = _counts_from_solution(graph, sol1)
    c2 = _counts_from_solution(graph, sol2)

    for _ in range(5):
        _check_deadline(deadline_mono, "repair loop")
        diffs = [i for i in range(len(graph.edges)) if c1[i] != c2[i]]
        if not diffs:
            return None
        rng.shuffle(diffs)

        edited: list[int] | None = None
        # Prefer dropping a non-bridge 1->0 or bumping 1->2 before activating 0->2.
        for e_idx in diffs:
            if c1[e_idx] == 1 and c2[e_idx] == 0:
                cand = c1.copy()
                cand[e_idx] = 0
                if _is_connected_counts(graph, cand):
                    edited = cand
                    break
        if edited is None:
            for e_idx in diffs:
                if c1[e_idx] == 1 and c2[e_idx] == 2:
                    cand = c1.copy()
                    cand[e_idx] = 2
                    edited = cand
                    break
                if c2[e_idx] == 1 and c1[e_idx] == 2:
                    cand = c2.copy()
                    cand[e_idx] = 2
                    edited = cand
                    break
        if edited is None:
            active_mask1 = 0
            for e_idx, val in enumerate(c1):
                if val >= 1:
                    active_mask1 |= 1 << e_idx
            for e_idx in diffs:
                if c1[e_idx] == 0 and c2[e_idx] >= 1 and not (active_mask1 & graph.cross_mask[e_idx]):
                    cand = c1.copy()
                    cand[e_idx] = 2
                    edited = cand
                    break
        if edited is None:
            return None

        islands_cand = _islands_from_counts(coords, graph, edited)
        if islands_cand is None:
            return None
        res = count_solutions(
            rows, cols, islands_cand, limit=2, deadline_mono=deadline_mono
        )
        if res.count == 1:
            return islands_cand, res.solutions[0], res.backtracks
        if res.count != 2:
            return None
        c1 = _counts_from_solution(graph, res.solutions[0])
        c2 = _counts_from_solution(graph, res.solutions[1])

    return None


def generate_bridges_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, strictly unique-solution Bridges PuzzleSpec."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in BRIDGES_TIER_SPECS:
        raise ValueError(f"Unsupported Bridges tier: {tier!r}")

    rows, cols, min_islands, max_islands = BRIDGES_TIER_SPECS[tier]
    attempt = 0

    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")

        target_islands = rng.randint(min_islands, max_islands)
        built = _grow_spanning_tree_with_cycles(rows, cols, target_islands, rng)
        if built is None:
            continue

        _, raw_edges = built
        coords = sorted({p for p1, p2, _ in raw_edges for p in (p1, p2)})
        if not (min_islands <= len(coords) <= max_islands):
            continue

        dummy_islands = [(r, c, 1) for r, c in coords]
        graph = build_candidate_graph(dummy_islands)
        counts = [0] * len(graph.edges)
        for p1, p2, cnt in raw_edges:
            counts[graph.edge_by_coords[(p1, p2)]] = cnt

        islands = _islands_from_counts(coords, graph, counts)
        if islands is None:
            continue

        res = count_solutions(rows, cols, islands, limit=2, deadline_mono=deadline_mono)
        final_islands: list[list[int]] | None = None
        final_sol: list[tuple[int, int, int, int, int]] | None = None
        final_bt = 0

        if res.count == 1:
            final_islands = islands
            final_sol = res.solutions[0]
            final_bt = res.backtracks
        elif res.count == 2:
            repaired = _try_repair_to_unique(
                rows,
                cols,
                coords,
                graph,
                res.solutions[0],
                res.solutions[1],
                rng,
                deadline_mono,
            )
            if repaired is not None:
                final_islands, final_sol, final_bt = repaired

        if final_islands is None or final_sol is None:
            continue
        if len(final_islands) * 10 + final_bt > 999:
            continue

        # Encourage non-trivial puzzles on medium/hard when plenty of tries remain.
        if tier in ("medium", "hard") and attempt <= 30 and final_bt == 0 and sum(b[4] == 2 for b in final_sol) < 2:
            continue

        witness_bridges = [list(b) for b in final_sol]
        batch_size = max(1, limits.max_batch_size)
        tool_calls = []
        for start in range(0, len(witness_bridges), batch_size):
            chunk = witness_bridges[start : start + batch_size]
            tool_calls.append(
                {
                    "name": "set_bridge",
                    "arguments": {
                        "bridges": [
                            {
                                "r1": b[0],
                                "c1": b[1],
                                "r2": b[2],
                                "c2": b[3],
                                "count": b[4],
                            }
                            for b in chunk
                        ]
                    },
                }
            )

        payload = {
            "rows": rows,
            "cols": cols,
            "islands": final_islands,
        }
        puzzle_hash = compute_puzzle_hash("bridges", payload, rules_version)
        primary = compute_bridges_primary(tier, len(final_islands), final_bt)

        return PuzzleSpec(
            id=f"bridges-{tier}-{index:02d}",
            game_id="bridges",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "bridges": witness_bridges,
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "island_count": len(final_islands),
                "edge_count": len(witness_bridges),
                "total_bridge_segments": sum(b[4] for b in witness_bridges),
                "backtracks": final_bt,
            },
        )
