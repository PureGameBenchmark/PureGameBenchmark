"""Fast pure-Python 3-tier Dominosa generator with strict DLX unique solver."""
from __future__ import annotations

import random
import time

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.dominosa.engine import (
    compute_ambiguity_metrics,
    solve_dominosa_dlx,
)

# (max_pip, rows, cols)
DOMINOSA_TIER_SPECS: dict[Tier, tuple[int, int, int]] = {
    "easy": (3, 4, 5),
    "medium": (4, 5, 6),
    "hard": (6, 7, 8),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Dominosa puzzle generation exceeded deadline ({context}).")


def compute_dominosa_primary(
    tier: Tier, max_pip: int, grid: list[list[int]]
) -> int:
    """Compute strictly tier-banded numeric ``difficulty_metrics['primary']``."""
    base = _TIER_PRIMARY_BASE[tier]
    metrics = compute_ambiguity_metrics(max_pip, grid)
    return base + metrics["ambiguity_score"]


def _random_rectangle_tiling(
    rows: int, cols: int, rng: random.Random
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Sample a domino tiling of ``rows x cols`` via 2x2 Glauber flip Markov chain."""
    grid_id = [[-1] * cols for _ in range(rows)]
    doms: list[tuple[tuple[int, int], tuple[int, int]]] = []

    if cols % 2 == 0:
        for r in range(rows):
            for c in range(0, cols, 2):
                d = len(doms)
                doms.append(((r, c), (r, c + 1)))
                grid_id[r][c] = d
                grid_id[r][c + 1] = d
    else:
        for r in range(0, rows, 2):
            for c in range(cols):
                d = len(doms)
                doms.append(((r, c), (r + 1, c)))
                grid_id[r][c] = d
                grid_id[r + 1][c] = d

    flips = max(250, rows * cols * 12)
    for _ in range(flips):
        r = rng.randrange(rows - 1)
        c = rng.randrange(cols - 1)
        d00 = grid_id[r][c]
        d01 = grid_id[r][c + 1]
        d10 = grid_id[r + 1][c]
        d11 = grid_id[r + 1][c + 1]
        if d00 == d01 and d10 == d11 and d00 != d10:
            doms[d00] = ((r, c), (r + 1, c))
            doms[d10] = ((r, c + 1), (r + 1, c + 1))
            grid_id[r][c] = d00
            grid_id[r + 1][c] = d00
            grid_id[r][c + 1] = d10
            grid_id[r + 1][c + 1] = d10
        elif d00 == d10 and d01 == d11 and d00 != d01:
            doms[d00] = ((r, c), (r, c + 1))
            doms[d01] = ((r + 1, c), (r + 1, c + 1))
            grid_id[r][c] = d00
            grid_id[r][c + 1] = d00
            grid_id[r + 1][c] = d01
            grid_id[r + 1][c + 1] = d01

    return doms


def _repair_to_unique(
    max_pip: int,
    grid: list[list[int]],
    sols: list[list[tuple[tuple[int, int], tuple[int, int]]]],
    rng: random.Random,
    deadline_mono: float | None,
) -> list[tuple[tuple[int, int], tuple[int, int]]] | None:
    """Apply symmetric-difference domino swaps/flips to break multi-solution ambiguity."""
    for _ in range(16):
        if len(sols) == 1:
            return sols[0]
        if len(sols) == 0:
            return None
        _check_deadline(deadline_mono, "repair loop")

        s0 = set(sols[0])
        s1 = set(sols[1])
        diff0 = list(s0 - s1)
        if not diff0:
            return None

        e1 = rng.choice(diff0)
        (r1a, c1a), (r1b, c1b) = e1
        v1a, v1b = grid[r1a][c1a], grid[r1b][c1b]

        if v1a != v1b and rng.random() < 0.4:
            grid[r1a][c1a], grid[r1b][c1b] = v1b, v1a
        else:
            outside = [e for e in s0 if e not in s1 and e != e1]
            pool = outside if outside and rng.random() < 0.5 else [e for e in s0 if e != e1]
            e2 = rng.choice(pool)
            (r2a, c2a), (r2b, c2b) = e2
            v2a, v2b = grid[r2a][c2a], grid[r2b][c2b]
            if rng.random() < 0.5:
                grid[r1a][c1a], grid[r1b][c1b] = v2a, v2b
                grid[r2a][c2a], grid[r2b][c2b] = v1a, v1b
            else:
                grid[r1a][c1a], grid[r1b][c1b] = v2b, v2a
                grid[r2a][c2a], grid[r2b][c2b] = v1b, v1a

        sols = solve_dominosa_dlx(max_pip, grid, limit=2, deadline_mono=deadline_mono)

    return sols[0] if len(sols) == 1 else None


def generate_dominosa_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, strictly unique-solution Dominosa PuzzleSpec."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in DOMINOSA_TIER_SPECS:
        raise ValueError(f"Unsupported Dominosa tier: {tier!r}")

    max_pip, rows, cols = DOMINOSA_TIER_SPECS[tier]
    all_pairs = [
        (a, b) for a in range(max_pip + 1) for b in range(a, max_pip + 1)
    ]

    attempt = 0
    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")

        tiling = _random_rectangle_tiling(rows, cols, rng)
        pairs = list(all_pairs)
        rng.shuffle(pairs)
        grid = [[0] * cols for _ in range(rows)]
        for ((r1, c1), (r2, c2)), (a, b) in zip(tiling, pairs):
            if a != b and rng.random() < 0.5:
                grid[r1][c1], grid[r2][c2] = b, a
            else:
                grid[r1][c1], grid[r2][c2] = a, b

        sols = solve_dominosa_dlx(max_pip, grid, limit=2, deadline_mono=deadline_mono)
        if len(sols) == 1:
            final_sol = sols[0]
        else:
            repaired = _repair_to_unique(max_pip, grid, sols, rng, deadline_mono)
            if repaired is None:
                continue
            final_sol = repaired

        metrics = compute_ambiguity_metrics(max_pip, grid)
        # Lightly encourage tier-appropriate logical depth on early attempts.
        if attempt <= 20:
            if tier == "easy" and metrics["unforced_by_singles"] > 4:
                continue
            if tier == "hard" and metrics["unforced_by_singles"] < 4:
                continue

        witness_dominoes = [
            [p1[0], p1[1], p2[0], p2[1]] for p1, p2 in final_sol
        ]
        batch_size = max(1, limits.max_batch_size)
        tool_calls = []
        for start in range(0, len(witness_dominoes), batch_size):
            chunk = witness_dominoes[start : start + batch_size]
            tool_calls.append(
                {
                    "name": "place_domino",
                    "arguments": {
                        "pairs": [
                            {"r1": d[0], "c1": d[1], "r2": d[2], "c2": d[3]}
                            for d in chunk
                        ]
                    },
                }
            )

        payload = {
            "max_pip": max_pip,
            "rows": rows,
            "cols": cols,
            "grid": grid,
        }
        puzzle_hash = compute_puzzle_hash("dominosa", payload, rules_version)
        primary = _TIER_PRIMARY_BASE[tier] + metrics["ambiguity_score"]

        return PuzzleSpec(
            id=f"dominosa-{tier}-{index:02d}",
            game_id="dominosa",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "dominoes": witness_dominoes,
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "max_pip": max_pip,
                "rows": rows,
                "cols": cols,
                "total_dominoes": len(witness_dominoes),
                **metrics,
            },
        )
