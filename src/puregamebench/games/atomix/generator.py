"""Deterministic multi-source reverse BFS puzzle generator for atomix (game20)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.atomix.engine import (
    BOND_DELTAS,
    BOND_ORDER,
    SearchBoard,
    canonical_bonds,
    solve_optimal,
)


@dataclass(frozen=True)
class AtomixTierSpec:
    board_sizes: tuple[tuple[int, int], ...]
    piece_counts: tuple[int, ...]
    floor_range: tuple[int, int]
    optimal_band: tuple[int, int]
    max_reverse_states: int = 50_000


ATOMIX_TIER_SPECS: dict[Tier, AtomixTierSpec] = {
    "easy": AtomixTierSpec(
        board_sizes=((7, 7), (7, 8), (8, 8)),
        piece_counts=(3, 4),
        floor_range=(13, 18),
        optimal_band=(6, 12),
        max_reverse_states=30_000,
    ),
    "medium": AtomixTierSpec(
        board_sizes=((8, 8), (8, 9), (9, 9)),
        piece_counts=(5, 6),
        floor_range=(9, 12),
        optimal_band=(14, 24),
        max_reverse_states=50_000,
    ),
    "hard": AtomixTierSpec(
        board_sizes=((9, 9), (9, 10), (10, 10)),
        piece_counts=(7, 8),
        floor_range=(10, 12),
        optimal_band=(26, 45),
        max_reverse_states=50_000,
    ),
}

# Normalized connected target templates grouped by (tier, piece_count).
_TARGET_TEMPLATES: dict[tuple[Tier, int], tuple[tuple[tuple[int, int], ...], ...]] = {
    # easy: linear / L-branch
    ("easy", 3): (
        ((0, 0), (0, 1), (0, 2)),
        ((0, 0), (1, 0), (2, 0)),
        ((0, 0), (1, 0), (1, 1)),
        ((0, 1), (1, 0), (1, 1)),
    ),
    ("easy", 4): (
        ((0, 0), (0, 1), (0, 2), (0, 3)),
        ((0, 0), (1, 0), (2, 0), (2, 1)),
        ((0, 0), (0, 1), (0, 2), (1, 0)),
        ((0, 1), (1, 1), (2, 0), (2, 1)),
    ),
    # medium: branched / T-cross
    ("medium", 5): (
        ((0, 0), (0, 1), (0, 2), (1, 1), (2, 1)),
        ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1)),
        ((0, 1), (1, 0), (1, 1), (1, 2), (2, 2)),
        ((0, 0), (1, 0), (1, 1), (1, 2), (2, 0)),
    ),
    ("medium", 6): (
        ((0, 0), (0, 1), (0, 2), (1, 1), (2, 1), (2, 2)),
        ((0, 0), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1)),
        ((0, 1), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1)),
        ((0, 0), (0, 1), (1, 1), (1, 2), (2, 1), (2, 2)),
    ),
    # hard: ring / multi-branch (internal wall cutouts keep canonical BFS compact)
    ("hard", 7): (
        ((0, 0), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 2)),  # H-branch
        ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (2, 0)),  # 2x2 double-ring + spur
        ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 1)),  # 2x2 ring + 3 spurs
        ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 0), (2, 1)),  # ring + offset arms
    ),
    ("hard", 8): (
        ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)),  # hollow 3x3 ring
        ((0, 0), (0, 2), (0, 4), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)),  # double H-branch
        ((0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (3, 0), (3, 1), (3, 2)),  # double T-branch
        ((0, 0), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 2)),  # double cross
    ),
}

_KIND_PALETTE: tuple[str, ...] = ("A", "B", "C", "D")


def _build_target_nodes(
    coords: tuple[tuple[int, int], ...],
    rng: random.Random,
) -> list[dict[str, Any]]:
    coord_set = set(coords)
    # Compute reciprocal bonds directly from 4-neighbor adjacency.
    bonds_map: dict[tuple[int, int], str] = {}
    for dr, dc in coords:
        b = "".join(
            d_ch
            for d_ch in BOND_ORDER
            if (dr + BOND_DELTAS[d_ch][0], dc + BOND_DELTAS[d_ch][1]) in coord_set
        )
        bonds_map[(dr, dc)] = canonical_bonds(b)

    # Assign a shared kind per unique bond mask so identical bonds are interchangeable.
    unique_bonds = sorted(set(bonds_map.values()))
    shuffled_kinds = list(_KIND_PALETTE)
    rng.shuffle(shuffled_kinds)
    kind_for_bonds: dict[str, str] = {
        b: shuffled_kinds[i % len(shuffled_kinds)] for i, b in enumerate(unique_bonds)
    }

    target = [
        {"kind": kind_for_bonds[bonds_map[(dr, dc)]], "bonds": bonds_map[(dr, dc)], "dr": dr, "dc": dc}
        for dr, dc in sorted(coords)
    ]
    return target


def _carve_chambered_room(
    rows: int,
    cols: int,
    target_coords: tuple[tuple[int, int], ...],
    floor_count: int,
    rng: random.Random,
) -> list[str]:
    h = max(r for r, _ in target_coords) + 1
    w = max(c for _, c in target_coords) + 1
    ar = rng.randint(1, rows - 1 - h)
    ac = rng.randint(1, cols - 1 - w)
    floor: set[tuple[int, int]] = {(ar + dr, ac + dc) for dr, dc in target_coords}

    def creates_2x2(r: int, c: int) -> bool:
        for dr in (-1, 0):
            for dc in (-1, 0):
                sq = (
                    (r + dr, c + dc),
                    (r + dr + 1, c + dc),
                    (r + dr, c + dc + 1),
                    (r + dr + 1, c + dc + 1),
                )
                if all(p == (r, c) or p in floor for p in sq):
                    return True
        return False

    # Grow narrow switchyard corridors and alcoves (avoiding open 2x2 blobs)
    # so canonical state spaces stay compact while optimal slide depths grow high.
    while len(floor) < floor_count:
        frontier_set: set[tuple[int, int]] = set()
        for r, c in sorted(floor):
            for dr, dc in BOND_DELTAS.values():
                nr, nc = r + dr, c + dc
                if 1 <= nr < rows - 1 and 1 <= nc < cols - 1 and (nr, nc) not in floor:
                    frontier_set.add((nr, nc))
        if not frontier_set:
            break
        frontier = sorted(frontier_set)
        no2x2 = [p for p in frontier if not creates_2x2(*p)]
        deg1 = [
            p
            for p in no2x2
            if sum((p[0] + dr, p[1] + dc) in floor for dr, dc in BOND_DELTAS.values()) == 1
        ]
        pool = deg1 if deg1 else (no2x2 if no2x2 else frontier)
        floor.add(rng.choice(pool))

    walls = [
        "".join("." if (r, c) in floor else "#" for c in range(cols))
        for r in range(rows)
    ]
    return walls


def _reverse_bfs_select(
    walls: list[str],
    target: list[dict[str, Any]],
    spec: AtomixTierSpec,
    rng: random.Random,
    deadline_mono: float | None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], int] | None:
    board = SearchBoard(walls, target)
    if not board.goal_states:
        return None

    lo, hi = spec.optimal_band
    cap = spec.max_reverse_states

    # Multi-source reverse BFS from all valid floor translations of target (layer 0).
    parent: dict[tuple[int, ...], tuple[tuple[int, ...], int, int, int] | None] = {}
    dist_map: dict[tuple[int, ...], int] = {}
    queue: deque[tuple[int, ...]] = deque()
    for g in board.goal_states:
        parent[g] = None
        dist_map[g] = 0
        queue.append(g)

    by_dist: dict[int, list[tuple[int, ...]]] = {}
    ticks = 0
    while queue:
        ticks += 1
        if deadline_mono is not None and (ticks & 255) == 0 and time.monotonic() >= deadline_mono:
            raise TimeoutError("atomix reverse BFS exceeded deadline.")
        cur = queue.popleft()
        cur_d = dist_map[cur]
        if cur_d >= hi:
            continue
        for prev, fwd_from, fwd_to, d_idx in board.reverse_neighbors(cur):
            if prev in parent:
                continue
            nxt_d = cur_d + 1
            parent[prev] = (cur, fwd_from, fwd_to, d_idx)
            dist_map[prev] = nxt_d
            if lo <= nxt_d <= hi:
                by_dist.setdefault(nxt_d, []).append(prev)
            if len(parent) >= cap:
                break
            queue.append(prev)
        if len(parent) >= cap:
            break

    if not by_dist:
        return None

    # Sort depths and canonical states so sampling is PYTHONHASHSEED-proof.
    avail_depths = sorted(by_dist)
    # Bias slightly toward deeper depths inside the band for rich puzzles.
    chosen_depth = rng.choice(avail_depths)
    candidates = sorted(by_dist[chosen_depth])
    start_state = rng.choice(candidates)

    # Materialize deterministic P1..Pk piece assignments from canonical state.
    pieces: list[dict[str, Any]] = []
    idx = 1
    for cls_idx, (sl_lo, sl_hi) in enumerate(board.cls_slices):
        kind, bonds = board.class_keys[cls_idx]
        for cell_idx in start_state[sl_lo:sl_hi]:
            pr, pc = board.idx_to_cell[cell_idx]
            pieces.append({"id": f"P{idx}", "kind": kind, "bonds": bonds, "r": pr, "c": pc})
            idx += 1

    # Reconstruct optimal forward canonical moves from parent chain.
    chain: list[tuple[int, int, int]] = []
    node = start_state
    while True:
        rec = parent[node]
        if rec is None:
            break
        nxt_state, fc, tc, di = rec
        chain.append((fc, tc, di))
        node = nxt_state

    concrete_moves = board.replay_canonical_moves(pieces, chain)
    return pieces, concrete_moves, chosen_depth


def generate_atomix_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str = "1.0",
    max_batch_size: int = 20,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, exact-BFS-verified atomix puzzle for ``tier``."""
    spec = ATOMIX_TIER_SPECS.get(tier)
    if spec is None:
        raise ValueError(f"Unsupported atomix tier: {tier!r}")

    puzzle_seed = int(rng.getrandbits(32))
    local_rng = random.Random(puzzle_seed)
    lo, hi = spec.optimal_band
    max_attempts = 400

    for _ in range(max_attempts):
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            raise TimeoutError(f"atomix generator exceeded deadline on tier={tier!r}.")

        rows, cols = local_rng.choice(spec.board_sizes)
        num_pieces = local_rng.choice(spec.piece_counts)
        templates = _TARGET_TEMPLATES[(tier, num_pieces)]
        coords = local_rng.choice(templates)
        target = _build_target_nodes(coords, local_rng)
        floor_count = local_rng.randint(spec.floor_range[0], spec.floor_range[1])
        walls = _carve_chambered_room(rows, cols, coords, floor_count, local_rng)

        picked = _reverse_bfs_select(walls, target, spec, local_rng, deadline_mono)
        if picked is None:
            continue
        pieces, optimal_moves, opt_len = picked
        if not (lo <= opt_len <= hi):
            continue

        payload: dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "walls": walls,
            "pieces": pieces,
            "target": target,
        }

        # Confirm exact forward canonical BFS stays tractable and matches opt_len.
        try:
            verified = solve_optimal(payload, max_states=100_000, deadline_mono=deadline_mono)
        except RuntimeError:
            continue
        if verified is None or len(verified) != opt_len:
            continue

        chunk_size = max(1, min(20, max_batch_size))
        tool_calls = [
            {
                "name": "slide",
                "arguments": {
                    "moves": [
                        {"piece": pid, "dir": d}
                        for pid, d in verified[start : start + chunk_size]
                    ]
                },
            }
            for start in range(0, len(verified), chunk_size)
        ]

        open_cells = sum(row.count(".") for row in walls)
        return PuzzleSpec(
            id=f"atomix-{tier}-{index:02d}",
            game_id="atomix",
            tier=tier,
            seed=puzzle_seed,
            payload=payload,
            witness={"tool_calls": tool_calls},
            puzzle_hash=compute_puzzle_hash("atomix", payload, rules_version),
            difficulty_metrics={
                "primary": len(verified),
                "num_pieces": len(pieces),
                "open_cells": open_cells,
                "board_rows": rows,
                "board_cols": cols,
            },
        )

    raise RuntimeError(
        f"atomix generator failed to find a {tier!r} puzzle in [{lo}, {hi}] within {max_attempts} attempts."
    )
