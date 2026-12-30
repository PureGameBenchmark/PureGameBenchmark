"""Fast 100% solvable reverse-jump Peg Solitaire generator across 3 tiers."""
from __future__ import annotations

import random
import time
from typing import Any

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.pegs.engine import (
    CELL_EMPTY,
    CELL_PEG,
    CELL_VOID,
    DIRECTION_ORDER,
    DIRECTIONS,
)


def _is_cross_5x5(r: int, c: int) -> bool:
    return not (r in (0, 4) and c in (0, 4))


def _is_full_5x5(r: int, c: int) -> bool:
    del r, c
    return True


def _is_english_7x7(r: int, c: int) -> bool:
    return not ((r < 2 or r > 4) and (c < 2 or c > 4))


def _is_diamond_7x7(r: int, c: int) -> bool:
    return abs(r - 3) + abs(c - 3) <= 3


def _is_european_7x7(r: int, c: int) -> bool:
    return abs(r - 3) + abs(c - 3) <= 4


BOARD_VARIANTS: dict[str, dict[str, Any]] = {
    "cross_5x5": {"rows": 5, "cols": 5, "holes": 21, "pred": _is_cross_5x5},
    "full_5x5": {"rows": 5, "cols": 5, "holes": 25, "pred": _is_full_5x5},
    "english_7x7": {"rows": 7, "cols": 7, "holes": 33, "pred": _is_english_7x7},
    "diamond_7x7": {"rows": 7, "cols": 7, "holes": 25, "pred": _is_diamond_7x7},
    "european_7x7": {"rows": 7, "cols": 7, "holes": 37, "pred": _is_european_7x7},
}

PEGS_TIER_SPECS: dict[Tier, dict[str, Any]] = {
    "easy": {
        "dims": (5, 5),
        "variants": ("cross_5x5", "full_5x5"),
        "k_range": (8, 10),
    },
    "medium": {
        "dims": (7, 7),
        "variants": ("english_7x7", "diamond_7x7"),
        "k_range": (14, 18),
    },
    "hard": {
        "dims": (7, 7),
        "variants": ("english_7x7", "european_7x7"),
        "k_range": (22, 31),
    },
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}

_MAX_ATTEMPTS = 240
_MAX_DFS_EXPANSIONS = 3000


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Pegs puzzle generation exceeded deadline ({context}).")


def make_variant_grid(variant: str) -> list[list[str]]:
    """Build an all-empty playable board grid for the named board variant."""
    spec = BOARD_VARIANTS.get(variant)
    if spec is None:
        raise ValueError(f"Unknown pegs board variant: {variant!r}")
    rows: int = spec["rows"]
    cols: int = spec["cols"]
    pred = spec["pred"]
    return [
        [CELL_EMPTY if pred(r, c) else CELL_VOID for c in range(cols)]
        for r in range(rows)
    ]


def compute_pegs_primary(tier: Tier, hole_count: int, solution_steps: int) -> int:
    """Compute strictly tier-banded numeric ``difficulty_metrics['primary']``."""
    offset = min(999, max(0, solution_steps * 25 + hole_count * 4))
    return _TIER_PRIMARY_BASE[tier] + offset


def chunk_moves_to_tool_calls(
    moves: list[dict[str, Any]],
    *,
    max_batch_size: int,
    args_key: str = "arguments",
) -> list[dict[str, Any]]:
    """Split a flat move sequence into bounded ``jump`` tool calls."""
    chunk_size = max(1, int(max_batch_size))
    calls: list[dict[str, Any]] = []
    for i in range(0, len(moves), chunk_size):
        chunk = [dict(m) for m in moves[i : i + chunk_size]]
        calls.append({"name": "jump", args_key: {"moves": chunk}})
    return calls


class _VariantGeometry:
    """Precomputed bitmask geometry for fast reverse-jump search on one variant."""

    def __init__(self, variant: str) -> None:
        spec = BOARD_VARIANTS[variant]
        self.variant = variant
        self.rows: int = spec["rows"]
        self.cols: int = spec["cols"]
        pred = spec["pred"]

        self.holes: list[tuple[int, int]] = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if pred(r, c)
        ]
        self.hole_count = len(self.holes)
        self.pos_to_idx: dict[tuple[int, int], int] = {
            pos: idx for idx, pos in enumerate(self.holes)
        }
        self.all_mask = (1 << self.hole_count) - 1

        # Orthogonal neighbor bitmask & degree for each hole
        self.adj_mask: list[int] = [0] * self.hole_count
        self.degree: list[int] = [0] * self.hole_count
        for idx, (r, c) in enumerate(self.holes):
            m = 0
            deg = 0
            for dr, dc in DIRECTIONS.values():
                n_idx = self.pos_to_idx.get((r + dr, c + dc))
                if n_idx is not None:
                    m |= 1 << n_idx
                    deg += 1
            self.adj_mask[idx] = m
            self.degree[idx] = deg

        # Reverse jumps grouped by occupied end hole index:
        # tuple: (mid_idx, start_idx, flip_mask, start_r, start_c, fwd_dir)
        self.rev_from: list[list[tuple[int, int, int, int, int, str]]] = [
            [] for _ in range(self.hole_count)
        ]
        self.all_rev_moves: list[tuple[int, int, int, int, int, int, str]] = []

        for end_idx, (er, ec) in enumerate(self.holes):
            for fwd_dir in DIRECTION_ORDER:
                dr, dc = DIRECTIONS[fwd_dir]
                mr, mc = er - dr, ec - dc
                sr, sc = er - 2 * dr, ec - 2 * dc
                m_idx = self.pos_to_idx.get((mr, mc))
                s_idx = self.pos_to_idx.get((sr, sc))
                if m_idx is None or s_idx is None:
                    continue
                flip_mask = (1 << end_idx) | (1 << m_idx) | (1 << s_idx)
                self.rev_from[end_idx].append(
                    (m_idx, s_idx, flip_mask, sr, sc, fwd_dir)
                )
                self.all_rev_moves.append(
                    (end_idx, m_idx, s_idx, flip_mask, sr, sc, fwd_dir)
                )


_GEOM_CACHE: dict[str, _VariantGeometry] = {
    name: _VariantGeometry(name) for name in BOARD_VARIANTS
}


def _count_legal_rev(geom: _VariantGeometry, peg_mask: int) -> int:
    empty_mask = geom.all_mask ^ peg_mask
    count = 0
    for end_idx, m_idx, s_idx, _, _, _, _ in geom.all_rev_moves:
        if ((peg_mask >> end_idx) & 1) and ((empty_mask >> m_idx) & 1) and (
            (empty_mask >> s_idx) & 1
        ):
            count += 1
    return count


def _search_reverse_jumps(
    geom: _VariantGeometry,
    target_idx: int,
    target_k: int,
    rng: random.Random,
    *,
    deadline_mono: float | None,
    context: str,
) -> tuple[int, list[dict[str, Any]]] | None:
    """Randomized heuristic DFS finding exactly ``target_k`` reverse jumps from ``target_idx``."""
    start_mask = 1 << target_idx
    visited: set[int] = {start_mask}
    path: list[dict[str, Any]] = []
    expansions = 0

    def dfs(peg_mask: int, depth: int) -> int | None:
        nonlocal expansions
        if depth == target_k:
            return peg_mask
        expansions += 1
        if (expansions & 63) == 0:
            _check_deadline(deadline_mono, context)
        if expansions >= _MAX_DFS_EXPANSIONS:
            return None

        empty_mask = geom.all_mask ^ peg_mask
        candidates: list[tuple[float, int, dict[str, Any]]] = []

        # Enumerate legal reverse moves by iterating occupied holes
        rem = peg_mask
        while rem:
            lsb = rem & -rem
            end_idx = lsb.bit_length() - 1
            rem ^= lsb
            for m_idx, s_idx, flip_mask, sr, sc, fwd_dir in geom.rev_from[end_idx]:
                if ((empty_mask >> m_idx) & 1) and ((empty_mask >> s_idx) & 1):
                    nxt_mask = peg_mask ^ flip_mask
                    if nxt_mask in visited:
                        continue
                    if depth + 1 == target_k:
                        path.append({"r": sr, "c": sc, "dir": fwd_dir})
                        return nxt_mask
                    # Score candidate: keep reverse mobility high and fill low-degree outer holes early
                    mob = _count_legal_rev(geom, nxt_mask)
                    if mob == 0:
                        continue
                    outer_bonus = (8 - geom.degree[s_idx] - geom.degree[m_idx]) * 0.45
                    end_center_bonus = geom.degree[end_idx] * 0.3
                    score = mob + outer_bonus + end_center_bonus + rng.random() * 1.6
                    candidates.append(
                        (score, nxt_mask, {"r": sr, "c": sc, "dir": fwd_dir})
                    )

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, nxt_mask, fwd_move in candidates:
            if nxt_mask in visited:
                continue
            visited.add(nxt_mask)
            path.append(fwd_move)
            solved_mask = dfs(nxt_mask, depth + 1)
            if solved_mask is not None:
                return solved_mask
            path.pop()
            if expansions >= _MAX_DFS_EXPANSIONS:
                return None
        return None

    final_peg_mask = dfs(start_mask, 0)
    if final_peg_mask is None:
        return None
    forward_moves = list(reversed(path))
    return final_peg_mask, forward_moves


def _pick_variant_and_k(
    tier: Tier, index: int, rng: random.Random, attempt: int
) -> tuple[str, int]:
    spec = PEGS_TIER_SPECS[tier]
    variants: tuple[str, ...] = spec["variants"]
    lo_k, hi_k = spec["k_range"]

    if attempt <= 120:
        variant = variants[(index - 1 + rng.randrange(len(variants))) % len(variants)]
        # Make index-1..9 naturally cover variant alternation cleanly on early attempts
        if attempt == 1:
            variant = variants[(index - 1) % len(variants)]
    else:
        variant = rng.choice(variants)

    if attempt <= 80:
        span = hi_k - lo_k + 1
        # Spread K across [lo_k, hi_k] smoothly as index varies from 1..9
        base_k = lo_k + ((index - 1) * span) // 9
        jitter = rng.randint(0, max(0, span // 3))
        target_k = min(hi_k, max(lo_k, base_k + jitter))
        if rng.random() < 0.35:
            target_k = rng.randint(lo_k, hi_k)
    else:
        target_k = rng.randint(lo_k, hi_k)

    return variant, target_k


def generate_pegs_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic 100%-solvable Peg Solitaire puzzle via reverse jumps."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in PEGS_TIER_SPECS:
        raise ValueError(f"Unsupported Pegs tier: {tier!r}")

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")
        variant, target_k = _pick_variant_and_k(tier, index, rng, attempt)
        geom = _GEOM_CACHE[variant]

        # Sample target hole (prefer playable holes with >= 2 neighbors on extreme K)
        if target_k >= geom.hole_count - 2:
            eligible = [i for i in range(geom.hole_count) if geom.degree[i] >= 3]
            target_idx = rng.choice(eligible) if eligible else rng.randrange(geom.hole_count)
        else:
            target_idx = rng.randrange(geom.hole_count)

        res = _search_reverse_jumps(
            geom,
            target_idx,
            target_k,
            rng,
            deadline_mono=deadline_mono,
            context=f"{tier}-{index:02d} attempt {attempt}",
        )
        if res is None:
            continue

        peg_mask, forward_moves = res
        tr, tc = geom.holes[target_idx]

        grid = make_variant_grid(variant)
        for idx, (r, c) in enumerate(geom.holes):
            if (peg_mask >> idx) & 1:
                grid[r][c] = CELL_PEG

        initial_pegs = peg_mask.bit_count()
        if initial_pegs < 2 or len(forward_moves) != target_k:
            continue

        payload: dict[str, Any] = {
            "rows": geom.rows,
            "cols": geom.cols,
            "variant": variant,
            "grid": grid,
            "target": [tr, tc],
        }
        puzzle_hash = compute_puzzle_hash("pegs", payload, rules_version)
        primary = compute_pegs_primary(tier, geom.hole_count, target_k)
        tool_calls = chunk_moves_to_tool_calls(
            forward_moves, max_batch_size=limits.max_batch_size, args_key="arguments"
        )

        return PuzzleSpec(
            id=f"pegs-{tier}-{index:02d}",
            game_id="pegs",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "solution_steps": target_k,
                "moves": forward_moves,
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": geom.rows,
                "cols": geom.cols,
                "variant": variant,
                "hole_count": geom.hole_count,
                "initial_peg_count": initial_pegs,
                "solution_steps": target_k,
            },
        )

    raise RuntimeError(
        f"Failed to generate Pegs puzzle for tier={tier!r} within {_MAX_ATTEMPTS} attempts."
    )
