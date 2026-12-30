"""Fast pure-Python 3-tier Loopy (Slitherlink) generator with strict unique solver."""
from __future__ import annotations

import random
import time

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.loopy.engine import LoopyGame, count_solutions

# Tier dimensions and clue-retention targets:
# (allowed_dims, min_clue_ratio, max_clue_ratio, min_threes, min_loop_edges, del_node_limit)
LOOPY_TIER_SPECS: dict[Tier, tuple[tuple[int, int], ...]] = {
    "easy": ((5, 5),),
    "medium": ((7, 7),),
    "hard": ((8, 8), (9, 9)),
}

_TIER_GEN_PARAMS: dict[Tier, tuple[float, float, int, int]] = {
    # (target_clue_ratio_min, target_clue_ratio_max, min_threes, del_node_limit)
    "easy": (0.56, 0.64, 2, 1),
    "medium": (0.46, 0.56, 4, 80),
    "hard": (0.36, 0.48, 5, 150),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}

_ORTHO: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_RING8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Loopy puzzle generation exceeded deadline ({context}).")


def compute_loopy_primary(tier: Tier, empty_clues: int, backtracks: int) -> int:
    """Compute strictly tier-banded numeric difficulty_metrics['primary']."""
    base = _TIER_PRIMARY_BASE[tier]
    return base + min(999, max(0, empty_clues * 5 + min(backtracks, 400)))


def _cell_val(grid: list[list[bool]], rows: int, cols: int, r: int, c: int) -> bool:
    if 0 <= r < rows and 0 <= c < cols:
        return grid[r][c]
    return False


def _creates_checkerboard(
    grid: list[list[bool]], rows: int, cols: int, r: int, c: int, new_val: bool
) -> bool:
    """Return True if setting grid[r][c]=new_val forms a 2x2 pinch pattern."""
    old = grid[r][c]
    grid[r][c] = new_val
    pinch = False
    for dr in (-1, 0):
        for dc in (-1, 0):
            r0, c0 = r + dr, c + dc
            a = _cell_val(grid, rows, cols, r0, c0)
            b = _cell_val(grid, rows, cols, r0, c0 + 1)
            c_ = _cell_val(grid, rows, cols, r0 + 1, c0)
            d = _cell_val(grid, rows, cols, r0 + 1, c0 + 1)
            if a == d and b == c_ and a != b:
                pinch = True
                break
        if pinch:
            break
    grid[r][c] = old
    return pinch


def _can_toggle_cell(
    grid: list[list[bool]],
    rows: int,
    cols: int,
    r: int,
    c: int,
    inside_count: int,
) -> bool:
    """Check whether toggling (r, c) preserves simple connectivity and zero pinch vertices."""
    cur = grid[r][c]
    if cur and inside_count <= 2:
        return False

    ortho_in = sum(
        1 for dr, dc in _ORTHO if _cell_val(grid, rows, cols, r + dr, c + dc)
    )
    if ortho_in == 0 or ortho_in == 4:
        return False

    if _creates_checkerboard(grid, rows, cols, r, c, not cur):
        return False

    ring = [
        _cell_val(grid, rows, cols, r + dr, c + dc) for dr, dc in _RING8
    ]
    transitions = sum(1 for i in range(8) if not ring[i] and ring[(i + 1) & 7])
    return transitions == 1


def _build_random_simply_connected_region(
    rows: int,
    cols: int,
    rng: random.Random,
) -> tuple[list[list[bool]], list[tuple[str, int, int]], list[list[int]]]:
    """Grow and carve a simply-connected grid region with rich boundary bends."""
    total_cells = rows * cols
    min_cells = max(3, int(0.32 * total_cells))
    max_cells = min(total_cells - 2, int(0.64 * total_cells))

    grid = [[False] * cols for _ in range(rows)]
    r0 = rng.randrange(rows)
    c0 = rng.randrange(cols)
    grid[r0][c0] = True
    inside_count = 1
    target_cells = rng.randint(min_cells, max_cells)

    # Phase 1: grow winding tentacles/regions toward target_cells
    for _ in range(total_cells * 6):
        if inside_count >= target_cells:
            break
        candidates: list[tuple[int, int]] = []
        weights: list[float] = []
        for r in range(rows):
            for c in range(cols):
                if grid[r][c]:
                    continue
                if _can_toggle_cell(grid, rows, cols, r, c, inside_count):
                    adj_in = sum(
                        1
                        for dr, dc in _ORTHO
                        if _cell_val(grid, rows, cols, r + dr, c + dc)
                    )
                    # Favor 1-neighbor extensions to build corridors and 3-clue bays.
                    w = 6.0 if adj_in == 1 else (2.0 if adj_in == 2 else 0.5)
                    candidates.append((r, c))
                    weights.append(w)
        if not candidates:
            break
        r, c = rng.choices(candidates, weights=weights, k=1)[0]
        grid[r][c] = True
        inside_count += 1

    # Phase 2: carve/extend randomly to add irregular twists and corners
    for _ in range(total_cells * 3):
        r = rng.randrange(rows)
        c = rng.randrange(cols)
        if grid[r][c] and inside_count <= min_cells:
            continue
        if not grid[r][c] and inside_count >= max_cells:
            continue
        if not _can_toggle_cell(grid, rows, cols, r, c, inside_count):
            continue
        adj_in = sum(
            1 for dr, dc in _ORTHO if _cell_val(grid, rows, cols, r + dr, c + dc)
        )
        # Mildly encourage carving into 2x2 blobs or extending fingers
        if grid[r][c] and adj_in == 3 and rng.random() < 0.75:
            grid[r][c] = False
            inside_count -= 1
        elif not grid[r][c] and adj_in == 1 and rng.random() < 0.75:
            grid[r][c] = True
            inside_count += 1
        elif rng.random() < 0.25:
            grid[r][c] = not grid[r][c]
            inside_count += 1 if grid[r][c] else -1

    # Extract boundary loop edges and full cell clues
    loop_edges: list[tuple[str, int, int]] = []
    for r in range(rows + 1):
        for c in range(cols):
            if _cell_val(grid, rows, cols, r - 1, c) != _cell_val(grid, rows, cols, r, c):
                loop_edges.append(("h", r, c))
    for r in range(rows):
        for c in range(cols + 1):
            if _cell_val(grid, rows, cols, r, c - 1) != _cell_val(grid, rows, cols, r, c):
                loop_edges.append(("v", r, c))

    full_clues: list[list[int]] = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            in_cell = grid[r][c]
            cnt = sum(
                1
                for dr, dc in _ORTHO
                if _cell_val(grid, rows, cols, r + dr, c + dc) != in_cell
            )
            full_clues[r][c] = cnt

    return grid, loop_edges, full_clues


def generate_loopy_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, strictly unique-solution 3-tier Loopy PuzzleSpec."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in LOOPY_TIER_SPECS:
        raise ValueError(f"Unsupported Loopy tier: {tier!r}")

    dims_choices = LOOPY_TIER_SPECS[tier]
    ratio_min, ratio_max, min_threes, del_node_limit = _TIER_GEN_PARAMS[tier]
    attempt = 0

    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")

        rows, cols = rng.choice(dims_choices)
        total_cells = rows * cols
        _, loop_edges, full_clues = _build_random_simply_connected_region(rows, cols, rng)

        min_loop_edges = 2 * (rows + cols)
        threes_count = sum(1 for row in full_clues for v in row if v == 3)
        if attempt <= 30 and (
            len(loop_edges) < min_loop_edges or threes_count < min_threes
        ):
            continue

        # Confirm boundary really forms a valid single closed loop
        check_game = LoopyGame(rows, cols, full_clues)
        for etype, r, c in loop_edges:
            check_game.set_edge(etype, r, c, "on")
        if not check_game.is_solved():
            continue

        # Check all-clues uniqueness quickly before deletion
        full_res = count_solutions(
            rows,
            cols,
            full_clues,
            limit=2,
            deadline_mono=deadline_mono,
            node_limit=max(del_node_limit, 80),
        )
        if full_res.aborted_by_node_limit or full_res.count != 1:
            continue

        clues: list[list[int | None]] = [list(row) for row in full_clues]
        target_kept_min = max(4, int(round(ratio_min * total_cells)))
        target_kept_max = max(target_kept_min, int(round(ratio_max * total_cells)))
        target_kept = rng.randint(target_kept_min, target_kept_max)
        kept = total_cells

        coords = [(r, c) for r in range(rows) for c in range(cols)]
        rng.shuffle(coords)
        # Slightly prefer deleting 1s and 2s before 0s and 3s on easy/medium
        coords.sort(
            key=lambda rc: (
                0 if full_clues[rc[0]][rc[1]] in (1, 2) else 1,
                rng.random(),
            )
        )

        for r, c in coords:
            if kept <= target_kept:
                break
            _check_deadline(deadline_mono, f"{tier}-{index:02d} delete ({r},{c})")
            saved = clues[r][c]
            clues[r][c] = None
            probe = count_solutions(
                rows,
                cols,
                clues,
                limit=2,
                deadline_mono=deadline_mono,
                node_limit=del_node_limit,
            )
            if probe.aborted_by_node_limit or probe.count != 1:
                clues[r][c] = saved
            else:
                kept -= 1

        if attempt <= 25 and kept > target_kept_max + 2:
            continue

        # Final uncapped proof of strict uniqueness (limit=2, node_limit=None)
        final_res = count_solutions(
            rows,
            cols,
            clues,
            limit=2,
            deadline_mono=deadline_mono,
            node_limit=None,
        )
        if final_res.count != 1:
            continue
        if tier == "easy" and attempt <= 20 and final_res.backtracks > 0:
            continue

        sol = final_res.solutions[0]
        empty_clues = sum(1 for row in clues for v in row if v is None)
        primary = compute_loopy_primary(tier, empty_clues, final_res.backtracks)

        batch_size = max(1, limits.max_batch_size)
        sol_edges = list(sol.loop_edges)
        tool_calls = [
            {
                "name": "set_edges",
                "arguments": {
                    "edges": [
                        {"type": etype, "r": r, "c": c, "state": "on"}
                        for etype, r, c in sol_edges[start : start + batch_size]
                    ]
                },
            }
            for start in range(0, len(sol_edges), batch_size)
        ]

        payload = {
            "rows": rows,
            "cols": cols,
            "clues": clues,
        }
        puzzle_hash = compute_puzzle_hash("loopy", payload, rules_version)

        return PuzzleSpec(
            id=f"loopy-{tier}-{index:02d}",
            game_id="loopy",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "loop_edges": [[et, r, c] for et, r, c in sol_edges],
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "clued_cells": total_cells - empty_clues,
                "empty_clues": empty_clues,
                "loop_length": len(sol_edges),
                "backtracks": final_res.backtracks,
            },
        )
