"""Fast shape-canonical multi-source reverse-BFS 3-tier Klotski puzzle generator."""
from __future__ import annotations

from collections import deque
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.klotski.engine import (
    CELL_C_BL,
    CELL_C_BR,
    CELL_C_TL,
    CELL_C_TR,
    CELL_EMPTY,
    CELL_H_LEFT,
    CELL_H_RIGHT,
    CELL_S,
    CELL_V_BOT,
    CELL_V_TOP,
    COLS,
    EXIT_COL,
    EXIT_ROW,
    ROWS,
    KlotskiGame,
    canonicalize_state_bytes,
    decode_pieces_from_bytes,
    mirror_state_bytes,
    neighbors_canonical_bytes,
)

KLOTSKI_STEP_BANDS: dict[Tier, tuple[int, int]] = {
    "easy": (12, 25),
    "medium": (30, 55),
    "hard": (65, 120),
}

# Block compositions (num_2x1, num_1x2, num_1x1) satisfying 2*v + 2*h + s = 14.
_TIER_COMPOSITIONS: dict[Tier, tuple[tuple[int, int, int], ...]] = {
    "easy": (
        (4, 1, 4),
        (3, 2, 4),
        (2, 3, 4),
        (1, 4, 4),
        (5, 0, 4),
        (4, 2, 2),
        (5, 1, 2),
        (3, 3, 2),
        (2, 4, 2),
        (3, 1, 6),
        (2, 2, 6),
        (1, 3, 6),
        (4, 0, 6),
        (0, 5, 4),
    ),
    "medium": (
        (4, 1, 4),
        (3, 2, 4),
        (2, 3, 4),
        (1, 4, 4),
        (5, 1, 2),
        (2, 4, 2),
        (3, 1, 6),
        (2, 2, 6),
        (1, 3, 6),
        (4, 0, 6),
        (0, 5, 4),
    ),
    "hard": (
        (4, 1, 4),  # Classic Huarong Dao composition weighted for authentic variants
        (4, 1, 4),
        (3, 2, 4),
        (2, 3, 4),
        (1, 4, 4),
        (2, 4, 2),
        (3, 1, 6),
        (2, 2, 6),
        (1, 3, 6),
        (0, 5, 4),
    ),
}

# Deterministic reverse-BFS graph cache: (nv, nh, ns) -> (dist_map, states_by_depth)
_GRAPH_CACHE: dict[
    tuple[int, int, int], tuple[dict[bytes, int], dict[int, list[bytes]]]
] = {}


def _check_deadline(deadline_mono: float | None) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("Klotski puzzle generation exceeded deadline_mono.")


def _enumerate_solved_canonical(
    nv: int,
    nh: int,
    ns: int,
    *,
    deadline_mono: float | None = None,
) -> list[bytes]:
    """Enumerate all canonical solved boards with 'C' fixed at (3, 1)."""
    grid = [CELL_EMPTY] * (ROWS * COLS)
    grid[13] = CELL_C_TL
    grid[14] = CELL_C_TR
    grid[17] = CELL_C_BL
    grid[18] = CELL_C_BR

    solved: set[bytes] = set()
    calls = 0

    def _dfs(idx: int, v_rem: int, h_rem: int, s_rem: int, e_rem: int) -> None:
        nonlocal calls
        calls += 1
        if (calls & 1023) == 0:
            _check_deadline(deadline_mono)

        while idx < 20 and grid[idx] != CELL_EMPTY:
            idx += 1
        if idx == 20:
            if v_rem == 0 and h_rem == 0 and s_rem == 0 and e_rem == 0:
                solved.add(canonicalize_state_bytes(bytes(grid)))
            return

        r, c = divmod(idx, COLS)
        if v_rem > 0 and r < 4 and grid[idx + 4] == CELL_EMPTY:
            grid[idx] = CELL_V_TOP
            grid[idx + 4] = CELL_V_BOT
            _dfs(idx + 1, v_rem - 1, h_rem, s_rem, e_rem)
            grid[idx] = CELL_EMPTY
            grid[idx + 4] = CELL_EMPTY
        if h_rem > 0 and c < 3 and grid[idx + 1] == CELL_EMPTY:
            grid[idx] = CELL_H_LEFT
            grid[idx + 1] = CELL_H_RIGHT
            _dfs(idx + 1, v_rem, h_rem - 1, s_rem, e_rem)
            grid[idx] = CELL_EMPTY
            grid[idx + 1] = CELL_EMPTY
        if s_rem > 0:
            grid[idx] = CELL_S
            _dfs(idx + 1, v_rem, h_rem, s_rem - 1, e_rem)
            grid[idx] = CELL_EMPTY
        if e_rem > 0:
            _dfs(idx + 1, v_rem, h_rem, s_rem, e_rem - 1)

    _dfs(0, nv, nh, ns, 2)
    return sorted(solved)


def _compute_distance_graph(
    nv: int,
    nh: int,
    ns: int,
    *,
    deadline_mono: float | None = None,
) -> tuple[dict[bytes, int], dict[int, list[bytes]]]:
    """Run multi-source reverse BFS from ALL solved boards of composition (nv, nh, ns)."""
    sols = _enumerate_solved_canonical(nv, nh, ns, deadline_mono=deadline_mono)
    dist: dict[bytes, int] = {s: 0 for s in sols}
    by_depth: dict[int, list[bytes]] = {0: list(sols)}
    queue: deque[bytes] = deque(sols)
    pops = 0

    while queue:
        if (pops & 511) == 0:
            _check_deadline(deadline_mono)
        pops += 1
        cur = queue.popleft()
        nd = dist[cur] + 1
        for nb in neighbors_canonical_bytes(cur):
            cnb = canonicalize_state_bytes(nb)
            if cnb not in dist:
                dist[cnb] = nd
                queue.append(cnb)
                bucket = by_depth.get(nd)
                if bucket is None:
                    by_depth[nd] = [cnb]
                else:
                    bucket.append(cnb)

    for bucket in by_depth.values():
        bucket.sort()
    return dist, by_depth


def _get_distance_graph(
    nv: int,
    nh: int,
    ns: int,
    *,
    deadline_mono: float | None = None,
) -> tuple[dict[bytes, int], dict[int, list[bytes]]]:
    _check_deadline(deadline_mono)
    key = (nv, nh, ns)
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        return cached
    graph = _compute_distance_graph(nv, nh, ns, deadline_mono=deadline_mono)
    _GRAPH_CACHE[key] = graph
    return graph


def _trace_optimal_witness_calls(
    start_pieces: list[dict[str, Any]],
    dist: dict[bytes, int],
    exact_steps: int,
    *,
    max_batch_size: int,
    deadline_mono: float | None = None,
) -> list[dict[str, Any]]:
    """Trace an exact optimal forward witness from ``start_pieces`` down to solved."""
    game = KlotskiGame(start_pieces)
    raw_steps: list[tuple[str, str]] = []

    for rem in range(exact_steps, 0, -1):
        _check_deadline(deadline_mono)
        target_d = rem - 1
        chosen: tuple[str, str] | None = None

        for piece in game.ordered_pieces():
            for direction in ("D", "R", "L", "U"):
                if game.validate_slide(piece.id, direction, 1) is not None:
                    continue
                game.step_one(piece.id, direction)
                next_canon = canonicalize_state_bytes(game.to_state_bytes())
                if dist.get(next_canon) == target_d:
                    chosen = (piece.id, direction)
                    break
                # Revert 1-cell probe slide cleanly
                opp = {"U": "D", "D": "U", "L": "R", "R": "L"}[direction]
                game.step_one(piece.id, opp)
            if chosen is not None:
                break

        if chosen is None:
            raise RuntimeError(
                f"Failed to trace optimal step at remaining={rem} in Klotski generator."
            )
        raw_steps.append(chosen)

    if not game.is_solved():
        raise RuntimeError("Traced Klotski witness did not end at (3, 1).")

    # Coalesce consecutive single-cell slides of the same piece & direction into multi-step items
    grouped_moves: list[dict[str, Any]] = []
    for pid, direction in raw_steps:
        if (
            grouped_moves
            and grouped_moves[-1]["piece"] == pid
            and grouped_moves[-1]["dir"] == direction
        ):
            grouped_moves[-1]["steps"] = grouped_moves[-1].get("steps", 1) + 1
        else:
            grouped_moves.append({"piece": pid, "dir": direction})

    tool_calls: list[dict[str, Any]] = []
    batch_cap = max(1, max_batch_size)
    for idx in range(0, len(grouped_moves), batch_cap):
        chunk = grouped_moves[idx : idx + batch_cap]
        tool_calls.append({"name": "move", "arguments": {"moves": chunk}})
    return tool_calls


def generate_klotski_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    max_batch_size: int = 20,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a verified Klotski puzzle in ``tier`` with exact BFS optimal step count."""
    _check_deadline(deadline_mono)
    lo, hi = KLOTSKI_STEP_BANDS[tier]
    seed_val = rng.getrandbits(63)

    nv, nh, ns = rng.choice(_TIER_COMPOSITIONS[tier])
    dist, by_depth = _get_distance_graph(nv, nh, ns, deadline_mono=deadline_mono)
    valid_depths = [d for d in sorted(by_depth) if lo <= d <= hi and by_depth[d]]
    if not valid_depths:
        raise RuntimeError(
            f"Composition ({nv}, {nh}, {ns}) has no states in tier {tier!r} band {lo}..{hi}."
        )

    target_d = rng.choice(valid_depths)
    canon_state = rng.choice(by_depth[target_d])
    chosen_state = (
        mirror_state_bytes(canon_state) if rng.random() < 0.5 else canon_state
    )
    pieces = decode_pieces_from_bytes(chosen_state)

    tool_calls = _trace_optimal_witness_calls(
        pieces,
        dist,
        target_d,
        max_batch_size=max_batch_size,
        deadline_mono=deadline_mono,
    )

    payload: dict[str, Any] = {
        "rows": ROWS,
        "cols": COLS,
        "exit": [EXIT_ROW, EXIT_COL],
        "pieces": pieces,
    }
    witness: dict[str, Any] = {"tool_calls": tool_calls}
    difficulty_metrics: dict[str, Any] = {
        "primary": target_d,
        "optimal_steps": target_d,
        "num_vertical": nv,
        "num_horizontal": nh,
        "num_soldiers": ns,
        "num_pieces": len(pieces),
    }

    return PuzzleSpec(
        id=f"klotski-{tier}-{index:02d}",
        game_id="klotski",
        tier=tier,
        seed=seed_val,
        payload=payload,
        witness=witness,
        puzzle_hash=compute_puzzle_hash("klotski", payload, rules_version),
        difficulty_metrics=difficulty_metrics,
    )
