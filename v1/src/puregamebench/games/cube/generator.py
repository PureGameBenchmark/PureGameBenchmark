"""Scramble-sequence puzzle generator and exact 2x2 / shallow 3x3 BFS verifiers for Cube."""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.cube.engine import (
    AXIS_ORDER,
    COL_DIR,
    FACE_AXIS,
    FACES,
    NORMALS,
    ROW_DIR,
    CubeGame,
    _dot,
    invert_moves,
)

# (size, min_depth, max_depth) per tier.
CUBE_TIER_SPECS: dict[Tier, tuple[int, int, int]] = {
    "easy": (2, 3, 6),
    "medium": (3, 4, 7),
    "hard": (3, 8, 14),
}

_SUFFIXES: tuple[str, ...] = ("", "'", "2")
_URF_MOVES: tuple[str, ...] = ("U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2")
_ALL_MOVES: tuple[str, ...] = tuple(f"{f}{s}" for f in FACES for s in _SUFFIXES)


def primary_metric(size: int, depth: int) -> int:
    """Monotonic non-overlapping difficulty metric across 2x2 and 3x3 tiers."""
    return 100 * (size - 2) + depth


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError(f"Cube generator exceeded deadline during {context}.")


def _index_state_tuple(game: CubeGame) -> tuple[Any, ...]:
    st = game.state
    return tuple(c for f in FACES for c in st[f])


def _set_sticker_labels(game: CubeGame, labels: list[Any]) -> None:
    idx = 0
    for face in FACES:
        normal = NORMALS[face]
        row_v = ROW_DIR[face]
        col_v = COL_DIR[face]
        face_stickers = [s for s in game._stickers if s["normal"] == normal]
        face_stickers.sort(
            key=lambda s: (-_dot(s["position"], row_v), _dot(s["position"], col_v))
        )
        for s in face_stickers:
            s["color"] = labels[idx]
            idx += 1


def _build_face_perm(size: int, moves_str: str) -> tuple[int, ...]:
    game = CubeGame(size=size)
    _set_sticker_labels(game, list(range(6 * size * size)))
    res = game.apply_moves(moves_str, allow_extended=False)
    if res.error is not None:
        raise RuntimeError(res.error)
    return _index_state_tuple(game)


@lru_cache(maxsize=1)
def _get_2x2_bfs_table() -> tuple[dict[tuple[str, ...], int], tuple[tuple[int, ...], ...]]:
    """Build exact {U, R, F} BFS distance table up to depth 6 and 24 cube orientations."""
    # On 2x2, whole-cube x/y/z rotations equal opposite-face pairs R L', U D', F B'.
    rot_perms = [_build_face_perm(2, pair) for pair in ("R L'", "U D'", "F B'")]
    id_perm = tuple(range(24))
    orientations: list[tuple[int, ...]] = [id_perm]
    seen_o = {id_perm}
    q = deque([id_perm])
    while q:
        cur = q.popleft()
        for rp in rot_perms:
            nxt = tuple(cur[i] for i in rp)
            if nxt not in seen_o:
                seen_o.add(nxt)
                orientations.append(nxt)
                q.append(nxt)

    urf_perms = [_build_face_perm(2, tok) for tok in _URF_MOVES]
    solved = _index_state_tuple(CubeGame(size=2))
    dist: dict[tuple[str, ...], int] = {solved: 0}
    frontier = [solved]
    for d in range(1, 7):
        next_frontier: list[tuple[str, ...]] = []
        for st in frontier:
            for perm in urf_perms:
                ns = tuple(st[i] for i in perm)
                if ns not in dist:
                    dist[ns] = d
                    next_frontier.append(ns)
        frontier = next_frontier

    return dist, tuple(orientations)


@lru_cache(maxsize=1)
def _get_3x3_shallow_states() -> frozenset[tuple[str, ...]]:
    """Build exact 3x3 BFS state set for distance <= 3 (3,502 states)."""
    move_perms = [_build_face_perm(3, tok) for tok in _ALL_MOVES]
    solved = _index_state_tuple(CubeGame(size=3))
    seen: set[tuple[str, ...]] = {solved}
    frontier = [solved]
    for _ in range(3):
        next_frontier: list[tuple[str, ...]] = []
        for st in frontier:
            for perm in move_perms:
                ns = tuple(st[i] for i in perm)
                if ns not in seen:
                    seen.add(ns)
                    next_frontier.append(ns)
        frontier = next_frontier
    return frozenset(seen)


def exact_distance_2x2(state_str: str) -> int | None:
    """Return exact orientation-free HTM distance in 0..6 for a 2x2 state, or None if >6/invalid."""
    if not isinstance(state_str, str) or len(state_str) != 24:
        return None
    dist_table, orientations = _get_2x2_bfs_table()
    state = tuple(state_str)
    for orient in orientations:
        reoriented = tuple(state[i] for i in orient)
        d = dist_table.get(reoriented)
        if d is not None:
            return d
    return None


def min_distance_gt_3_3x3(state_str: str) -> bool:
    """Return True if a 3x3 state cannot be solved in <= 3 moves."""
    if not isinstance(state_str, str) or len(state_str) != 54:
        return False
    return tuple(state_str) not in _get_3x3_shallow_states()


def is_canonical_scramble(tokens: list[str], size: int) -> bool:
    """Validate non-redundant scramble ordering for size 2 (no same-axis) or 3 (canonical axis)."""
    for i in range(1, len(tokens)):
        f_cur = tokens[i][0]
        f_prev = tokens[i - 1][0]
        if f_cur == f_prev:
            return False
        if FACE_AXIS[f_cur] == FACE_AXIS[f_prev]:
            if size == 2:
                return False
            if AXIS_ORDER[f_cur] <= AXIS_ORDER[f_prev]:
                return False
    return True


def chunk_cube_moves(
    tokens: list[str], *, max_batch_size: int = 20
) -> list[dict[str, Any]]:
    """Split move tokens into ``apply_moves`` tool call dicts within ``max_batch_size``."""
    return [
        {
            "name": "apply_moves",
            "arguments": {"moves": " ".join(tokens[i : i + max_batch_size])},
        }
        for i in range(0, len(tokens), max_batch_size)
    ]


def _sample_canonical_scramble(
    rng: random.Random, size: int, depth: int
) -> list[str]:
    tokens: list[str] = []
    while len(tokens) < depth:
        prev_face = tokens[-1][0] if tokens else None
        candidates: list[str] = []
        for face in FACES:
            if prev_face is not None:
                if face == prev_face:
                    continue
                if FACE_AXIS[face] == FACE_AXIS[prev_face]:
                    if size == 2 or AXIS_ORDER[face] <= AXIS_ORDER[prev_face]:
                        continue
            candidates.append(face)
        face = rng.choice(candidates)
        suffix = rng.choice(_SUFFIXES)
        tokens.append(f"{face}{suffix}")
    return tokens


def generate_cube_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str = "1.0",
    max_batch_size: int = 20,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a single verified Cube puzzle with exact inverse-scramble witness."""
    if tier not in CUBE_TIER_SPECS:
        raise ValueError(f"Unsupported Cube tier: {tier!r}")

    _check_deadline(deadline_mono, f"{tier}-{index:02d} init")
    size, depth_min, depth_max = CUBE_TIER_SPECS[tier]
    puzzle_seed = rng.randint(1, 2**31 - 1)
    depth = rng.randint(depth_min, depth_max)

    attempt = 0
    while True:
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt={attempt}")
        attempt += 1
        if deadline_mono is None and attempt > 500:
            raise RuntimeError(
                f"Failed to generate Cube {tier}-{index:02d} within 500 attempts."
            )

        scramble_tokens = _sample_canonical_scramble(rng, size, depth)
        scramble_str = " ".join(scramble_tokens)
        game = CubeGame(size=size)
        game.apply_scramble(scramble_str)
        if game.is_solved():
            continue

        state_str = game.state_string()
        metrics: dict[str, Any] = {
            "primary": primary_metric(size, depth),
            "size": size,
            "depth": depth,
        }
        if size == 2:
            exact_d = exact_distance_2x2(state_str)
            if exact_d != depth:
                continue
            metrics["exact_distance"] = exact_d
        else:
            if not min_distance_gt_3_3x3(state_str):
                continue

        witness_tokens = invert_moves(scramble_tokens)
        payload = {"size": size, "state": state_str}
        witness = {
            "tool_calls": chunk_cube_moves(witness_tokens, max_batch_size=max_batch_size),
            "moves": " ".join(witness_tokens),
            "scramble": scramble_str,
        }
        return PuzzleSpec(
            id=f"cube-{tier}-{index:02d}",
            game_id="cube",
            tier=tier,
            seed=puzzle_seed,
            payload=payload,
            witness=witness,
            puzzle_hash=compute_puzzle_hash("cube", payload, rules_version),
            difficulty_metrics=metrics,
        )
