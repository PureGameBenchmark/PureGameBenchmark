"""Deterministic 3-tier Yin-Yang (game18) puzzle generator with strict unique verification."""
from __future__ import annotations

from dataclasses import dataclass
import random
import time

from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.games.yinyang.engine import (
    BLACK,
    WHITE,
    YinYangGame,
    _board_to_rows,
    _get_topology,
    _propagate,
    count_solutions,
)

FINAL_VERIFY_NODE_LIMIT = 100_000


@dataclass(frozen=True)
class YinYangTierSpec:
    rows: int
    cols: int
    min_clue_ratio: float
    max_clue_ratio: float
    del_node_limit: int
    initial_batch: int
    require_zero_branches: bool


YINYANG_TIER_SPECS: dict[Tier, YinYangTierSpec] = {
    "easy": YinYangTierSpec(
        rows=6,
        cols=6,
        min_clue_ratio=0.42,
        max_clue_ratio=0.58,
        del_node_limit=1,
        initial_batch=3,
        require_zero_branches=True,
    ),
    "medium": YinYangTierSpec(
        rows=8,
        cols=8,
        min_clue_ratio=0.34,
        max_clue_ratio=0.50,
        del_node_limit=36,
        initial_batch=5,
        require_zero_branches=False,
    ),
    "hard": YinYangTierSpec(
        rows=10,
        cols=10,
        min_clue_ratio=0.28,
        max_clue_ratio=0.44,
        del_node_limit=64,
        initial_batch=7,
        require_zero_branches=False,
    ),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Yin-Yang puzzle generation exceeded deadline ({context}).")


def compute_yinyang_primary(
    tier: Tier,
    rows: int,
    cols: int,
    given_count: int,
    prop_waves: int,
    branches: int,
) -> int:
    """Compute strictly tier-banded numeric ``difficulty_metrics['primary']``."""
    base = _TIER_PRIMARY_BASE[tier]
    empty_count = max(0, rows * cols - given_count)
    score = empty_count * 6 + min(prop_waves, 40) * 8 + min(branches, 250)
    return base + min(999, max(0, score))


def _generate_full_solution(
    rows: int,
    cols: int,
    rng: random.Random,
    deadline_mono: float | None,
) -> tuple[str, ...]:
    """Generate a diverse complete valid Yin-Yang board via randomized propagation + MRV DFS."""
    topo = _get_topology(rows, cols)
    adj = topo.adj
    quads = topo.quads
    cell_quads = topo.cell_quads
    n = topo.n
    min_balance = int(round(0.36 * n))
    max_balance = n - min_balance
    max_nodes_per_try = max(120, n * 4)

    attempt = 0
    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"solution {rows}x{cols} try {attempt}")

        board = [0] * n
        # Seed a random cell to break symmetry and diversify orientation.
        seed_idx = rng.randrange(n)
        board[seed_idx] = WHITE if rng.random() < 0.5 else BLACK
        ok, _ = _propagate(board, topo, cell_quads[seed_idx])
        if not ok:
            continue

        nodes = 0
        solved_board: list[int] | None = None

        def _pick_random_mrv(b: list[int]) -> int:
            best_score = -1
            cands: list[int] = []
            for idx in range(n):
                if b[idx] != 0:
                    continue
                known_nbrs = 0
                for w in adj[idx]:
                    if b[w] != 0:
                        known_nbrs += 1
                if known_nbrs == 0:
                    score = 0
                else:
                    q2 = 0
                    qk = 0
                    for qi in cell_quads[idx]:
                        a, b_, c_, d = quads[qi]
                        k = (
                            (b[a] != 0)
                            + (b[b_] != 0)
                            + (b[c_] != 0)
                            + (b[d] != 0)
                        )
                        qk += k
                        if k == 2:
                            q2 += 1
                    score = q2 * 5 + known_nbrs * 2 + qk
                if score > best_score:
                    best_score = score
                    cands = [idx]
                elif score == best_score:
                    cands.append(idx)
            if not cands:
                return -1
            # Occasionally pick a semi-random frontier cell for winding tendrils.
            if len(cands) > 1:
                return rng.choice(cands)
            return cands[0]

        def _dfs(cur: list[int]) -> bool:
            nonlocal nodes, solved_board
            if nodes >= max_nodes_per_try:
                return False
            if deadline_mono is not None and (nodes & 31) == 0:
                _check_deadline(deadline_mono, f"solution DFS {rows}x{cols}")

            var_idx = _pick_random_mrv(cur)
            if var_idx == -1:
                solved_board = cur
                return True

            first = WHITE if rng.random() < 0.5 else BLACK
            order = (first, 3 - first)
            seed = cell_quads[var_idx]
            for choice in order:
                if nodes >= max_nodes_per_try:
                    return False
                nodes += 1
                nxt = cur.copy()
                nxt[var_idx] = choice
                c_ok, _ = _propagate(nxt, topo, seed)
                if c_ok and _dfs(nxt):
                    return True
            return False

        if not _dfs(board) or solved_board is None:
            continue

        white_cnt = sum(1 for v in solved_board if v == WHITE)
        if attempt <= 25 and not (min_balance <= white_cnt <= max_balance):
            continue

        sol_rows = _board_to_rows(solved_board, rows, cols)
        # Double-check solution directly with YinYangGame rules.
        check = YinYangGame(rows, cols, sol_rows)
        if check.is_solved():
            return sol_rows


def _is_uniquely_solvable_for_tier(
    rows: int,
    cols: int,
    grid: list[list[str]],
    node_limit: int,
    require_zero_branches: bool,
    deadline_mono: float | None,
) -> bool:
    givens_rows = ["".join(r) for r in grid]
    res = count_solutions(
        rows,
        cols,
        givens_rows,
        limit=2,
        node_limit=node_limit,
        deadline_mono=deadline_mono,
        collect_solutions=False,
    )
    if not res.completed or res.count != 1:
        return False
    if require_zero_branches and res.branches != 0:
        return False
    return True


def _dig_clues(
    solution: tuple[str, ...],
    spec: YinYangTierSpec,
    target_kept: int,
    rng: random.Random,
    deadline_mono: float | None,
) -> tuple[list[str], int]:
    """Remove clues using fast batch probes followed by greedy single-cell removal."""
    rows, cols = spec.rows, spec.cols
    grid = [list(row) for row in solution]
    kept = rows * cols

    coords = [(r, c) for r in range(rows) for c in range(cols)]
    rng.shuffle(coords)

    # Phase 1: adaptive batch probe removal for rapid digging on dense boards.
    deferred: list[tuple[int, int]] = []
    batch_size = spec.initial_batch
    cursor = 0
    total = len(coords)

    while cursor < total and kept > target_kept and batch_size > 1:
        _check_deadline(deadline_mono, f"batch dig {rows}x{cols} kept={kept}")
        step = min(batch_size, total - cursor, kept - target_kept)
        if step <= 1:
            break
        chunk = coords[cursor : cursor + step]
        saved = [grid[r][c] for r, c in chunk]
        for r, c in chunk:
            grid[r][c] = "."

        if _is_uniquely_solvable_for_tier(
            rows,
            cols,
            grid,
            spec.del_node_limit,
            spec.require_zero_branches,
            deadline_mono,
        ):
            kept -= step
            cursor += step
        else:
            for (r, c), ch in zip(chunk, saved):
                grid[r][c] = ch
            if batch_size >= 4:
                batch_size = batch_size // 2
            else:
                deferred.extend(chunk)
                cursor += step
                batch_size = 1

    # Phase 2: greedy single-cell removal over remaining + deferred candidates.
    remaining = coords[cursor:] + deferred
    rng.shuffle(remaining)
    for r, c in remaining:
        if kept <= target_kept:
            break
        if grid[r][c] == ".":
            continue
        _check_deadline(deadline_mono, f"single dig ({r},{c}) kept={kept}")
        saved_ch = grid[r][c]
        grid[r][c] = "."
        if _is_uniquely_solvable_for_tier(
            rows,
            cols,
            grid,
            spec.del_node_limit,
            spec.require_zero_branches,
            deadline_mono,
        ):
            kept -= 1
        else:
            grid[r][c] = saved_ch

    return ["".join(row) for row in grid], kept


def _build_witness_tool_calls(
    givens: list[str],
    solution: tuple[str, ...],
    max_batch_size: int,
) -> list[dict[str, object]]:
    edits: list[dict[str, object]] = []
    for r, (g_row, s_row) in enumerate(zip(givens, solution)):
        for c, (g_ch, s_ch) in enumerate(zip(g_row, s_row)):
            if g_ch == ".":
                edits.append({"r": r, "c": c, "color": s_ch})

    batch = max(1, max_batch_size)
    return [
        {
            "name": "set_cells",
            "arguments": {"edits": edits[start : start + batch]},
        }
        for start in range(0, len(edits), batch)
    ]


def generate_yinyang_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, strictly unique-solution Yin-Yang PuzzleSpec."""
    _check_deadline(deadline_mono, f"start {tier}-{index:02d}")
    if tier not in YINYANG_TIER_SPECS:
        raise ValueError(f"Unsupported Yin-Yang tier: {tier!r}")

    spec = YINYANG_TIER_SPECS[tier]
    rows, cols = spec.rows, spec.cols
    total_cells = rows * cols
    min_kept = max(4, int(round(spec.min_clue_ratio * total_cells)))
    max_kept = max(min_kept, int(round(spec.max_clue_ratio * total_cells)))

    attempt = 0
    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")

        solution = _generate_full_solution(rows, cols, rng, deadline_mono)
        target_kept = rng.randint(min_kept, max_kept)
        givens, kept = _dig_clues(solution, spec, target_kept, rng, deadline_mono)

        # Ensure puzzle stays within or near target clue band (strict on early attempts).
        slack = 0 if attempt <= 20 else (2 if attempt <= 40 else 6)
        if kept > max_kept + slack:
            continue
        if kept < max(4, min_kept - slack):
            continue
        if kept >= total_cells:
            continue

        # Ensure both W and B appear among givens when feasible.
        has_w = any("W" in row for row in givens)
        has_b = any("B" in row for row in givens)
        if not (has_w and has_b):
            continue

        # High-limit exact uniqueness confirmation (never accept completed=False).
        final_res = count_solutions(
            rows,
            cols,
            givens,
            limit=2,
            node_limit=FINAL_VERIFY_NODE_LIMIT,
            deadline_mono=deadline_mono,
            collect_solutions=True,
        )
        if not final_res.completed or final_res.count != 1:
            continue
        if spec.require_zero_branches and final_res.branches != 0:
            continue

        # On medium/hard, prefer non-trivial deduction depth on early attempts.
        if tier == "medium" and attempt <= 8 and final_res.prop_waves < 3 and final_res.branches == 0:
            continue
        if tier == "hard" and attempt <= 12 and final_res.prop_waves < 4 and final_res.branches == 0:
            continue

        verified_solution = final_res.solutions[0]
        empty_count = total_cells - kept
        if empty_count > limits.max_steps:
            continue

        tool_calls = _build_witness_tool_calls(
            givens, verified_solution, limits.max_batch_size
        )
        if not tool_calls or len(tool_calls) > limits.max_tool_calls:
            continue

        primary = compute_yinyang_primary(
            tier, rows, cols, kept, final_res.prop_waves, final_res.branches
        )
        payload = {
            "rows": rows,
            "cols": cols,
            "givens": givens,
        }
        puzzle_hash = compute_puzzle_hash("yinyang", payload, rules_version)

        return PuzzleSpec(
            id=f"yinyang-{tier}-{index:02d}",
            game_id="yinyang",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "solution": list(verified_solution),
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "given_count": kept,
                "empty_count": empty_count,
                "clue_ratio": round(kept / total_cells, 4),
                "prop_waves": final_res.prop_waves,
                "branches": final_res.branches,
            },
        )
