"""Fast pure-Python 3-tier Flip (Lights Out) generator with exact GF(2) min-press witness."""
from __future__ import annotations

import random
import time
from typing import Any

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.flip.engine import (
    MAX_NULLITY,
    STANDARD_CROSS_OFFSETS,
    apply_press_mask,
    build_effect_masks,
    mask_to_grid,
    solve_gf2_system,
)

FLIP_TIER_SPECS: dict[Tier, dict[str, Any]] = {
    "easy": {
        "dims": ((4, 4),),
        "rule_types": ("cross",),
        "min_presses": (3, 6),
        "max_nullity": MAX_NULLITY,
    },
    "medium": {
        "dims": ((5, 5), (4, 4)),
        "rule_types": ("cross", "neighborhood"),
        "min_presses": (5, 10),
        "max_nullity": 8,
    },
    "hard": {
        "dims": ((5, 5), (6, 6)),
        "rule_types": ("neighborhood", "per_cell"),
        "min_presses": (8, 18),
        "max_nullity": MAX_NULLITY,
    },
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}

_MAX_ATTEMPTS = 500
_BOARD_SAMPLES_PER_RULE = 16

_CURATED_NEIGHBORHOODS: tuple[tuple[tuple[int, int], ...], ...] = (
    # Diagonal X
    ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)),
    # T-stencils
    ((0, 0), (0, -1), (0, 1), (1, 0)),
    ((0, 0), (0, -1), (0, 1), (-1, 0)),
    ((0, 0), (-1, 0), (1, 0), (0, 1)),
    ((0, 0), (-1, 0), (1, 0), (0, -1)),
    # L-stencils
    ((0, 0), (-1, 0), (0, 1), (1, 1)),
    ((0, 0), (1, 0), (0, 1), (-1, -1)),
    ((0, 0), (0, -1), (-1, 0), (-1, 1)),
    # Knight-cross & 2-step accents
    ((0, 0), (-1, 0), (1, 0), (0, -2), (0, 2)),
    ((0, 0), (0, -1), (0, 1), (-2, 0), (2, 0)),
    # Asymmetric 5-cell Moore subsets
    ((0, 0), (-1, 0), (0, -1), (1, 1), (-1, 1)),
    ((0, 0), (1, 0), (0, 1), (-1, -1), (1, -1)),
    # 2x2 corner / offset quad
    ((0, 0), (0, 1), (1, 0), (1, 1)),
    ((0, 0), (0, -1), (-1, 0), (1, 1)),
)

_MOORE_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Flip puzzle generation exceeded deadline ({context}).")


def compute_flip_primary(
    tier: Tier,
    rows: int,
    cols: int,
    rule_type: str,
    rank: int,
    nullity: int,
    min_presses: int,
    lit_count: int,
) -> int:
    """Compute strictly tier-banded numeric ``difficulty_metrics['primary']``."""
    del rank  # included for signature clarity alongside nullity
    rule_bonus = 0 if rule_type == "cross" else (40 if rule_type == "neighborhood" else 90)
    offset = min(
        999,
        max(
            0,
            rows * cols * 4
            + min_presses * 20
            + rule_bonus
            + nullity * 5
            + lit_count,
        ),
    )
    return _TIER_PRIMARY_BASE[tier] + offset


def _sample_neighborhood_offsets(rng: random.Random) -> list[list[int]]:
    standard_set = set(STANDARD_CROSS_OFFSETS)
    for _ in range(20):
        if rng.random() < 0.45:
            cand = [list(p) for p in rng.choice(_CURATED_NEIGHBORHOODS)]
        else:
            k = rng.randint(3, 5)
            picked = rng.sample(_MOORE_DELTAS, k)
            cand = [[0, 0], *[list(p) for p in sorted(picked)]]
        if {(p[0], p[1]) for p in cand} != standard_set:
            return cand
    return [list(p) for p in _CURATED_NEIGHBORHOODS[0]]


def _sample_per_cell_map(
    rows: int, cols: int, rng: random.Random
) -> list[list[list[list[int]]]]:
    flip_map: list[list[list[list[int]]]] = []
    for r in range(rows):
        row_list: list[list[list[int]]] = []
        for c in range(cols):
            nbrs = [
                (r + dr, c + dc)
                for dr, dc in _MOORE_DELTAS
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            k = min(len(nbrs), rng.randint(2, 4))
            chosen = sorted([(r, c), *rng.sample(nbrs, k)])
            row_list.append([[tr, tc] for tr, tc in chosen])
        flip_map.append(row_list)
    return flip_map


def _sample_rule_spec(
    tier: Tier, index: int, rng: random.Random, attempt: int
) -> tuple[
    int,
    int,
    str,
    list[list[int]] | None,
    list[list[list[list[int]]]] | None,
]:
    if tier == "easy":
        return 4, 4, "cross", None, None

    if tier == "medium":
        use_cross = (index % 2 == 1) if attempt <= 250 else (rng.random() < 0.5)
        if use_cross:
            return 5, 5, "cross", None, None
        return 4, 4, "neighborhood", _sample_neighborhood_offsets(rng), None

    # hard: cycle smoothly across (5x5/6x6) x (neighborhood/per_cell)
    combo = ((index - 1) % 4) if attempt <= 250 else rng.randrange(4)
    dims = (5, 5) if combo < 2 else (6, 6)
    rule_type = "neighborhood" if combo % 2 == 0 else "per_cell"
    if rule_type == "neighborhood":
        return dims[0], dims[1], "neighborhood", _sample_neighborhood_offsets(rng), None
    return dims[0], dims[1], "per_cell", None, _sample_per_cell_map(dims[0], dims[1], rng)


def try_build_candidate(
    *,
    tier: Tier,
    rows: int,
    cols: int,
    rule_type: str,
    offsets: list[list[int]] | None,
    flip_map: list[list[list[list[int]]]] | None,
    rng: random.Random,
    index: int,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec | None:
    """Validate rule nullity <= tier limit and sample a solvable board in target press range."""
    spec = FLIP_TIER_SPECS[tier]
    tier_max_nullity = min(MAX_NULLITY, int(spec["max_nullity"]))
    min_lo, min_hi = spec["min_presses"]
    n = rows * cols

    masks = build_effect_masks(rows, cols, rule_type, offsets=offsets, flip_map=flip_map)
    rule_check = solve_gf2_system(n, masks, 0, cols, max_nullity=tier_max_nullity)
    if rule_check.nullity_exceeded or rule_check.nullity > tier_max_nullity:
        return None

    hi_sample = min(n, min_hi + max(2, rule_check.nullity // 2 + 2))
    lo_sample = min(hi_sample, min_lo)

    for _ in range(_BOARD_SAMPLES_PER_RULE):
        _check_deadline(deadline_mono, f"{tier}-{index:02d} board sample")
        weight = rng.randint(lo_sample, hi_sample)
        press_mask = 0
        for j in rng.sample(range(n), weight):
            press_mask |= 1 << j
        target_mask = apply_press_mask(0, press_mask, masks)
        if target_mask == 0:
            continue

        res = solve_gf2_system(
            n, masks, target_mask, cols, max_nullity=tier_max_nullity
        )
        if not res.solvable or res.nullity_exceeded or res.min_presses is None or res.min_cells is None:
            continue
        if not (min_lo <= res.min_presses <= min_hi):
            continue

        grid = mask_to_grid(target_mask, rows, cols)
        lit_count = target_mask.bit_count()
        if lit_count < 2:
            continue

        min_cells = [[r, c] for r, c in res.min_cells]
        if len(min_cells) > limits.max_batch_size:
            continue

        payload: dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "grid": grid,
            "rule_type": rule_type,
        }
        if rule_type == "neighborhood" and offsets is not None:
            payload["offsets"] = [list(pair) for pair in offsets]
        elif rule_type == "per_cell" and flip_map is not None:
            payload["flip_map"] = [
                [[list(pt) for pt in cell] for cell in row] for row in flip_map
            ]

        puzzle_hash = compute_puzzle_hash("flip", payload, rules_version)
        primary = compute_flip_primary(
            tier,
            rows,
            cols,
            rule_type,
            res.rank,
            res.nullity,
            res.min_presses,
            lit_count,
        )

        return PuzzleSpec(
            id=f"flip-{tier}-{index:02d}",
            game_id="flip",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "min_presses": res.min_presses,
                "solution": min_cells,
                "tool_calls": [
                    {
                        "name": "press",
                        "arguments": {"cells": min_cells},
                    }
                ],
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "rule_type": rule_type,
                "rank": res.rank,
                "nullity": res.nullity,
                "min_presses": res.min_presses,
                "lit_count": lit_count,
            },
        )

    return None


def generate_flip_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic Flip PuzzleSpec enforcing nullity <= 12 and exact min-press witness."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in FLIP_TIER_SPECS:
        raise ValueError(f"Unsupported Flip tier: {tier!r}")

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")
        rows, cols, rule_type, offsets, flip_map = _sample_rule_spec(
            tier, index, rng, attempt
        )
        puzzle = try_build_candidate(
            tier=tier,
            rows=rows,
            cols=cols,
            rule_type=rule_type,
            offsets=offsets,
            flip_map=flip_map,
            rng=rng,
            index=index,
            rules_version=rules_version,
            limits=limits,
            deadline_mono=deadline_mono,
        )
        if puzzle is not None:
            return puzzle

    raise RuntimeError(
        f"Failed to generate Flip puzzle for tier={tier!r} within {_MAX_ATTEMPTS} attempts."
    )
