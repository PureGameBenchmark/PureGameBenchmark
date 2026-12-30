"""Fast pure-Python 3-tier Nonogram (Pattern) generator with DP unique verification."""
from __future__ import annotations

from collections import deque
import random
import time

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.pattern.engine import (
    SolveResult,
    compute_clues_from_grid,
    count_solutions,
)

PATTERN_TIER_SPECS: dict[Tier, tuple[tuple[int, int], ...]] = {
    "easy": ((5, 5), (6, 6), (7, 7)),
    "medium": ((10, 10),),
    "hard": ((12, 12), (13, 13), (14, 14), (15, 15)),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}

_MAX_ATTEMPTS = 600


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Pattern puzzle generation exceeded deadline ({context}).")


def compute_pattern_primary(
    tier: Tier,
    rows: int,
    cols: int,
    row_clues: list[list[int]],
    col_clues: list[list[int]],
    solve_res: SolveResult | None = None,
) -> int:
    """Compute strictly tier-banded numeric ``difficulty_metrics['primary']``."""
    res = (
        solve_res
        if solve_res is not None
        else count_solutions(rows, cols, row_clues, col_clues, limit=2)
    )
    total_clue_nums = sum(len(c) for c in row_clues) + sum(len(c) for c in col_clues)
    multi_runs = sum(1 for c in row_clues + col_clues if len(c) >= 2)
    offset = min(
        999,
        max(
            0,
            rows * cols
            + res.prop_waves * 12
            + res.branches * 25
            + multi_runs * 6
            + total_clue_nums,
        ),
    )
    return _TIER_PRIMARY_BASE[tier] + offset


def _stamp_rect(
    grid: list[list[int]], r0: int, c0: int, r1: int, c1: int, val: int
) -> None:
    rows = len(grid)
    cols = len(grid[0])
    for r in range(max(0, r0), min(rows, r1 + 1)):
        for c in range(max(0, c0), min(cols, c1 + 1)):
            grid[r][c] = val


def _mirror_horizontal(grid: list[list[int]]) -> None:
    rows = len(grid)
    cols = len(grid[0])
    for r in range(rows):
        for c in range(cols // 2):
            grid[r][cols - 1 - c] = grid[r][c]


def _mirror_4way(grid: list[list[int]]) -> None:
    rows = len(grid)
    cols = len(grid[0])
    for r in range((rows + 1) // 2):
        for c in range((cols + 1) // 2):
            v = grid[r][c]
            grid[r][cols - 1 - c] = v
            grid[rows - 1 - r][c] = v
            grid[rows - 1 - r][cols - 1 - c] = v


def _gen_bilateral_sprite(rows: int, cols: int, rng: random.Random) -> list[list[int]]:
    """Generate a left-right symmetric pixel-art creature/object motif."""
    grid = [[0] * cols for _ in range(rows)]
    half_c = (cols + 1) // 2

    # Build a connected spine + mirrored limbs/ears/base on left half
    r = rng.randrange(rows)
    c = rng.randrange(half_c)
    target_half = max(3, int(rows * half_c * rng.uniform(0.38, 0.62)))
    visited = {(r, c)}
    frontier = [(r, c)]
    while len(visited) < target_half and frontier:
        cr, cc = rng.choice(frontier)
        grid[cr][cc] = 1
        nbrs = [
            (cr + dr, cc + dc)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= cr + dr < rows and 0 <= cc + dc < half_c and (cr + dr, cc + dc) not in visited
        ]
        if nbrs:
            nr, nc = rng.choice(nbrs)
            visited.add((nr, nc))
            grid[nr][nc] = 1
            frontier.append((nr, nc))
        else:
            frontier.remove((cr, cc))

    # Optional eyes / interior notches to create multi-block clues
    if rows >= 6 and cols >= 6:
        hole_r = rng.randint(1, rows - 2)
        hole_c = rng.randint(0, max(0, half_c - 2))
        grid[hole_r][hole_c] = 0

    _mirror_horizontal(grid)
    return grid


def _gen_mandala_motif(rows: int, cols: int, rng: random.Random) -> list[list[int]]:
    """Generate a 4-way symmetric emblem with a small asymmetric detail to avoid swaps."""
    grid = [[0] * cols for _ in range(rows)]
    hr = (rows + 1) // 2
    hc = (cols + 1) // 2
    mode = rng.randrange(3)

    if mode == 0:
        # Concentric / diamond emblem
        cr, cc = (rows - 1) / 2.0, (cols - 1) / 2.0
        radius = min(rows, cols) * rng.uniform(0.35, 0.48)
        inner = radius * rng.uniform(0.32, 0.55)
        for r in range(hr):
            for c in range(hc):
                d = abs(r - cr) + abs(c - cc)
                if inner <= d <= radius or d <= inner * 0.45:
                    grid[r][c] = 1
    elif mode == 1:
        # Hollow frame + crossbars
        _stamp_rect(grid, 0, 0, hr - 1, hc - 1, 1)
        if rows >= 6:
            _stamp_rect(grid, 1, 1, hr - 2, hc - 2, 0)
            grid[hr - 1][hc - 1] = 1
    else:
        # Structured quarter pattern
        for r in range(hr):
            for c in range(hc):
                if (r + c) % 2 == 0 or (r == hr - 1 and rng.random() < 0.7):
                    grid[r][c] = 1

    # Random toggles inside quarter before mirroring
    for _ in range(max(1, (hr * hc) // 5)):
        rr = rng.randrange(hr)
        cc = rng.randrange(hc)
        grid[rr][cc] ^= 1

    _mirror_4way(grid)
    # Break exact 4-way symmetry slightly on larger grids to foster deeper propagation
    if rows >= 10:
        for _ in range(rng.randint(1, 3)):
            rr = rng.randrange(rows)
            cc = rng.randrange(cols)
            grid[rr][cc] ^= 1
    return grid


def _gen_layered_scene(rows: int, cols: int, rng: random.Random) -> list[list[int]]:
    """Generate a stamped silhouette + cutouts (house/tower/ship/chevron feel)."""
    grid = [[0] * cols for _ in range(rows)]
    num_shapes = rng.randint(2, 4) if rows >= 10 else 2
    for _ in range(num_shapes):
        kind = rng.randrange(3)
        if kind == 0:
            # Filled or hollow box
            r0 = rng.randrange(rows - 1)
            c0 = rng.randrange(cols - 1)
            r1 = min(rows - 1, r0 + rng.randint(1, max(2, rows // 2)))
            c1 = min(cols - 1, c0 + rng.randint(1, max(2, cols // 2)))
            _stamp_rect(grid, r0, c0, r1, c1, 1)
            if r1 - r0 >= 2 and c1 - c0 >= 2 and rng.random() < 0.7:
                _stamp_rect(grid, r0 + 1, c0 + 1, r1 - 1, c1 - 1, 0)
        elif kind == 1:
            # Diagonal / chevron stripe
            offset = rng.randint(-(cols // 2), cols // 2)
            thick = rng.randint(1, 2)
            flip_dir = rng.random() < 0.5
            for r in range(rows):
                c_base = (cols - 1 - r if flip_dir else r) + offset
                for t in range(thick):
                    c = c_base + t
                    if 0 <= c < cols:
                        grid[r][c] = 1
        else:
            # Triangle / pyramid / arch
            apex_r = rng.randrange(max(1, rows // 2))
            apex_c = rng.randrange(cols)
            height = rng.randint(2, max(2, rows - apex_r))
            for dr in range(height):
                r = apex_r + dr
                if r >= rows:
                    break
                for dc in range(-dr, dr + 1):
                    c = apex_c + dc
                    if 0 <= c < cols:
                        grid[r][c] = 1

    # Add a few organic notches / dots for richer line clues
    for _ in range(max(1, (rows * cols) // 16)):
        r = rng.randrange(rows)
        c = rng.randrange(cols)
        grid[r][c] ^= 1
    return grid


def _gen_connected_cluster(rows: int, cols: int, rng: random.Random) -> list[list[int]]:
    """Generate 1-2 connected pixel clusters with interior cutouts."""
    grid = [[0] * cols for _ in range(rows)]
    total = rows * cols
    target_fill = int(total * rng.uniform(0.42, 0.62))
    q: deque[tuple[int, int]] = deque()
    seeds = 1 if rows <= 7 else rng.randint(1, 2)
    for _ in range(seeds):
        sr, sc = rng.randrange(rows), rng.randrange(cols)
        if grid[sr][sc] == 0:
            grid[sr][sc] = 1
            q.append((sr, sc))
    filled = sum(sum(row) for row in grid)

    while q and filled < target_fill:
        r, c = q.popleft()
        nbrs = [
            (r + dr, c + dc)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= r + dr < rows and 0 <= c + dc < cols and grid[r + dr][c + dc] == 0
        ]
        rng.shuffle(nbrs)
        for nr, nc in nbrs[: rng.randint(1, 3)]:
            if filled >= target_fill:
                break
            grid[nr][nc] = 1
            filled += 1
            q.append((nr, nc))
        if len(nbrs) > 1 and rng.random() < 0.35:
            q.append((r, c))

    # Punch a few 1-cell cutouts so runs split naturally
    holes = max(1, total // 14)
    for _ in range(holes):
        rr = rng.randrange(rows)
        cc = rng.randrange(cols)
        grid[rr][cc] = 0
    return grid


def _sample_motif(
    tier: Tier, rows: int, cols: int, rng: random.Random
) -> list[list[int]]:
    choice = rng.randrange(4)
    if choice == 0:
        grid = _gen_bilateral_sprite(rows, cols, rng)
    elif choice == 1:
        grid = _gen_mandala_motif(rows, cols, rng)
    elif choice == 2:
        grid = _gen_layered_scene(rows, cols, rng)
    else:
        grid = _gen_connected_cluster(rows, cols, rng)

    # For hard tier, break long unbroken spans with controlled interior cutouts
    if tier == "hard":
        toggles = rng.randint(4, 10)
        for _ in range(toggles):
            rr = rng.randrange(rows)
            cc = rng.randrange(cols)
            grid[rr][cc] ^= 1
    return grid


def _repair_to_unique(
    rows: int,
    cols: int,
    grid: list[list[int]],
    solve_res: SolveResult,
    rng: random.Random,
    deadline_mono: float | None,
    *,
    node_limit: int,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], SolveResult] | None:
    """Break 2-solution ambiguity by flipping cells in s0 ^ s1."""
    cur_grid = [list(row) for row in grid]
    cur_res = solve_res
    for _ in range(10):
        _check_deadline(deadline_mono, "repair loop")
        if cur_res.aborted or cur_res.count == 0:
            return None
        if cur_res.count == 1:
            row_clues, col_clues = compute_clues_from_grid(cur_grid)
            return cur_grid, row_clues, col_clues, cur_res

        s0, s1 = cur_res.solutions[0], cur_res.solutions[1]
        diff = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if s0[r][c] != s1[r][c]
        ]
        if not diff:
            return None
        cur_grid = [list(row) for row in s0]
        fr, fc = rng.choice(diff)
        cur_grid[fr][fc] ^= 1
        row_clues, col_clues = compute_clues_from_grid(cur_grid)
        cur_res = count_solutions(
            rows,
            cols,
            row_clues,
            col_clues,
            limit=2,
            deadline_mono=deadline_mono,
            node_limit=node_limit,
        )

    if not cur_res.aborted and cur_res.count == 1:
        row_clues, col_clues = compute_clues_from_grid(cur_grid)
        return cur_grid, row_clues, col_clues, cur_res
    return None


def _meets_tier_criteria(
    tier: Tier,
    rows: int,
    cols: int,
    row_clues: list[list[int]],
    col_clues: list[list[int]],
    solve_res: SolveResult,
    *,
    attempt: int,
    index: int,
) -> bool:
    filled = sum(sum(c) for c in row_clues)
    total = rows * cols
    density = filled / total
    if not (0.28 <= density <= 0.78):
        return False

    strict = attempt <= 250
    has_full_line = any(c == [cols] for c in row_clues) or any(
        c == [rows] for c in col_clues
    )
    if attempt <= 150 and has_full_line:
        return False

    multi_runs = sum(1 for c in row_clues + col_clues if len(c) >= 2)
    if tier == "easy":
        if solve_res.branches != 0:
            return False
        if strict and multi_runs < 2:
            return False
        return True

    if tier == "medium":
        if solve_res.branches != 0:
            return False
        if multi_runs < 4:
            return False
        if strict and (multi_runs < 6 or solve_res.prop_waves < 2):
            return False
        return True

    # hard: deeper propagation and/or light branching, still fast to verify
    if solve_res.branches == 0 and solve_res.prop_waves < 4:
        return False
    if solve_res.branches > 25:
        return False
    if attempt <= 40 and index % 2 == 1 and solve_res.branches == 0:
        return False
    if attempt <= 120 and solve_res.branches == 0 and solve_res.prop_waves < 6:
        return False
    if strict and multi_runs < 10:
        return False
    return True


def generate_pattern_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, strictly unique-solution Nonogram PuzzleSpec."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in PATTERN_TIER_SPECS:
        raise ValueError(f"Unsupported Pattern tier: {tier!r}")

    dim_pool = PATTERN_TIER_SPECS[tier]
    node_limit = 0 if tier in ("easy", "medium") else 30

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")
        # Cycle smoothly across tier dimensions on first pick, then sample
        if attempt == 1:
            rows, cols = dim_pool[(index - 1) % len(dim_pool)]
        else:
            rows, cols = rng.choice(dim_pool)

        grid = _sample_motif(tier, rows, cols, rng)
        row_clues, col_clues = compute_clues_from_grid(grid)
        solve_res = count_solutions(
            rows,
            cols,
            row_clues,
            col_clues,
            limit=2,
            deadline_mono=deadline_mono,
            node_limit=node_limit,
        )

        if solve_res.aborted:
            continue
        if solve_res.count != 1:
            repaired = _repair_to_unique(
                rows, cols, grid, solve_res, rng, deadline_mono, node_limit=node_limit
            )
            if repaired is None:
                continue
            grid, row_clues, col_clues, solve_res = repaired

        if not _meets_tier_criteria(
            tier,
            rows,
            cols,
            row_clues,
            col_clues,
            solve_res,
            attempt=attempt,
            index=index,
        ):
            continue

        # Final sound unbounded uniqueness confirmation (no node_limit)
        if node_limit > 0:
            confirm = count_solutions(
                rows, cols, row_clues, col_clues, limit=2, deadline_mono=deadline_mono
            )
            if confirm.aborted or confirm.count != 1:
                continue
            solve_res = confirm

        fill_cells = [
            {"r": r, "c": c, "state": "fill"}
            for r in range(rows)
            for c in range(cols)
            if grid[r][c] == 1
        ]
        batch_size = max(1, limits.max_batch_size)
        tool_calls = [
            {
                "name": "set_cells",
                "arguments": {"cells": fill_cells[start : start + batch_size]},
            }
            for start in range(0, len(fill_cells), batch_size)
        ]

        payload = {
            "rows": rows,
            "cols": cols,
            "row_clues": row_clues,
            "col_clues": col_clues,
        }
        puzzle_hash = compute_puzzle_hash("pattern", payload, rules_version)
        primary = compute_pattern_primary(
            tier, rows, cols, row_clues, col_clues, solve_res
        )
        multi_runs = sum(1 for c in row_clues + col_clues if len(c) >= 2)

        return PuzzleSpec(
            id=f"pattern-{tier}-{index:02d}",
            game_id="pattern",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "solution": grid,
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "target_filled_count": sum(sum(c) for c in row_clues),
                "branches": solve_res.branches,
                "prop_waves": solve_res.prop_waves,
                "prop_passes": solve_res.prop_passes,
                "multi_run_lines": multi_runs,
            },
        )

    raise RuntimeError(
        f"Failed to generate unique Pattern puzzle for tier={tier!r} within {_MAX_ATTEMPTS} attempts."
    )
