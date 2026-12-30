"""Exact whole-slide BFS solver and closed-component generator for rush_hour (game21)."""
from __future__ import annotations

from collections import deque
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.rush_hour.engine import (
    COLS,
    EXIT_COL,
    EXIT_ROW,
    ROWS,
    TARGET_ID,
    RushHourGame,
    Vehicle,
)

# Optimal whole-slide move bands (strictly disjoint across tiers).
RUSH_HOUR_SLIDE_BANDS: dict[Tier, tuple[int, int]] = {
    "easy": (14, 22),
    "medium": (25, 38),
    "hard": (42, 70),
}

# Allowed total vehicle counts (including target 'X') per tier from spec.
RUSH_HOUR_VEHICLE_COUNTS: dict[Tier, tuple[int, int]] = {
    "easy": (10, 13),
    "medium": (13, 16),
    "hard": (15, 19),
}

# Deterministic state-cap per tier for component closure (never wall-clock based).
_COMPONENT_STATE_CAPS: dict[Tier, int] = {
    "easy": 20_000,
    "medium": 30_000,
    "hard": 45_000,
}

_BLOCKING_IDS = [chr(code) for code in range(ord("A"), ord("R") + 1)]
_DEADLINE_CHECK_MASK = 1023

# Clean-room discovered solved interlocking inner topologies: (orient, length, r, c),
# first entry is always target 'X' at (3, 6).
_LayoutSpec = tuple[tuple[str, int, int, int], ...]

# Vertical col-1 partition variants (sum = 8 rows) that lock the perimeter frame cleanly.
_COL1_PARTITIONS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 3), (3, 2), (5, 3)),
    ((0, 2), (2, 3), (5, 3)),
    ((0, 3), (3, 3), (6, 2)),
)

# 7x6 inner region (rows 0..6, cols 2..7) + 5 movable perimeter frame pieces = 13 total.
_EASY_TEMPLATES: tuple[_LayoutSpec, ...] = (
    (("H", 2, 3, 6), ("H", 2, 5, 2), ("V", 2, 5, 4), ("V", 2, 1, 6), ("H", 3, 4, 5), ("H", 3, 1, 3), ("V", 2, 3, 3), ("V", 2, 5, 6)),
    (("H", 2, 3, 6), ("H", 2, 5, 2), ("V", 2, 5, 4), ("V", 2, 1, 6), ("V", 2, 5, 6), ("H", 3, 1, 3), ("V", 2, 3, 3), ("H", 3, 2, 2)),
    (("H", 2, 3, 6), ("H", 2, 5, 2), ("V", 2, 5, 4), ("V", 2, 1, 6), ("V", 2, 5, 6), ("H", 3, 1, 3), ("V", 2, 3, 3), ("H", 2, 2, 2)),
    (("H", 2, 3, 6), ("H", 3, 6, 2), ("H", 2, 1, 2), ("V", 3, 0, 4), ("V", 2, 1, 6), ("V", 3, 4, 6), ("H", 3, 5, 2), ("V", 3, 2, 3)),
    (("H", 2, 3, 6), ("H", 2, 0, 6), ("H", 2, 1, 2), ("V", 3, 0, 4), ("V", 2, 1, 6), ("V", 3, 4, 6), ("H", 3, 5, 2), ("V", 3, 2, 3)),
    (("H", 2, 3, 6), ("V", 3, 2, 2), ("H", 2, 1, 2), ("V", 3, 0, 4), ("V", 2, 1, 6), ("V", 3, 4, 6), ("H", 3, 5, 2), ("V", 3, 2, 3)),
    (("H", 2, 3, 6), ("V", 3, 0, 4), ("H", 2, 1, 2), ("V", 2, 3, 2), ("V", 2, 1, 6), ("V", 3, 4, 6), ("H", 3, 5, 2), ("V", 3, 2, 3)),
)

# 7x6 inner region (rows 0..6, cols 2..7) + 5 movable perimeter frame pieces = 16 total.
_MEDIUM_TEMPLATES: tuple[_LayoutSpec, ...] = (
    (("H", 2, 3, 6), ("V", 3, 0, 7), ("V", 2, 3, 2), ("V", 3, 1, 4), ("V", 2, 4, 4), ("V", 2, 3, 5), ("H", 3, 6, 3), ("V", 2, 0, 5), ("V", 3, 4, 7), ("H", 3, 0, 2), ("H", 2, 1, 2)),
    (("H", 2, 3, 6), ("V", 3, 0, 7), ("V", 3, 3, 3), ("V", 3, 1, 4), ("V", 2, 4, 4), ("V", 2, 3, 5), ("H", 3, 6, 3), ("V", 2, 0, 5), ("V", 2, 5, 7), ("H", 3, 0, 2), ("H", 2, 1, 2)),
    (("H", 2, 3, 6), ("V", 3, 0, 7), ("V", 2, 2, 3), ("V", 3, 1, 4), ("V", 2, 4, 4), ("V", 2, 3, 5), ("H", 3, 6, 3), ("V", 2, 0, 5), ("V", 2, 5, 7), ("H", 3, 0, 2), ("H", 2, 1, 2)),
)

# 6x6 inner region (rows 1..6, cols 2..7) + 7 movable perimeter frame pieces = 19 total.
_HARD_TEMPLATES: tuple[_LayoutSpec, ...] = (
    (("H", 2, 3, 6), ("V", 2, 4, 5), ("H", 3, 1, 3), ("V", 2, 2, 4), ("H", 2, 4, 2), ("V", 2, 5, 6), ("V", 2, 1, 7), ("V", 2, 4, 4), ("H", 2, 5, 2), ("V", 3, 4, 7), ("V", 2, 2, 2), ("H", 3, 6, 3)),
    (("H", 2, 3, 6), ("V", 2, 4, 4), ("H", 3, 1, 4), ("V", 2, 1, 3), ("H", 2, 4, 2), ("V", 2, 5, 6), ("V", 2, 1, 7), ("V", 2, 2, 4), ("H", 2, 5, 2), ("V", 3, 4, 7), ("V", 2, 2, 2), ("H", 3, 6, 3)),
    (("H", 2, 3, 6), ("V", 2, 4, 5), ("H", 3, 1, 3), ("V", 2, 2, 4), ("H", 2, 4, 2), ("V", 2, 5, 6), ("V", 2, 2, 3), ("V", 2, 4, 4), ("H", 2, 5, 2), ("V", 3, 4, 7), ("V", 2, 2, 2), ("H", 3, 6, 3)),
)


def _check_deadline(deadline_mono: float | None) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError("Rush Hour puzzle generation exceeded deadline_mono.")


def _vehicle_bitmask(orient: str, length: int, r: int, c: int) -> int:
    mask = 0
    base = r * COLS + c
    if orient == "H":
        for off in range(length):
            mask |= 1 << (base + off)
    else:
        for off in range(length):
            mask |= 1 << (base + off * COLS)
    return mask


class _SlideGraph:
    """Compact 3-bit-per-vehicle packed-int state + 64-bit bitmask transition tables."""

    def __init__(self, vehicles: list[Vehicle]) -> None:
        ordered = sorted(
            vehicles, key=lambda v: (0, "") if v.id == TARGET_ID else (1, v.id)
        )
        self.vehicles = ordered
        self.n = len(ordered)
        self.shifts = [3 * (self.n - 1 - i) for i in range(self.n)]
        self.x_shift = self.shifts[0]  # 'X' is always index 0.

        self.masks: list[list[int]] = []
        self.neg_moves: list[list[tuple[tuple[int, int, int], ...]]] = []
        self.pos_moves: list[list[tuple[tuple[int, int, int], ...]]] = []
        self.neg_meta: list[list[tuple[tuple[str, int], ...]]] = []
        self.pos_meta: list[list[tuple[tuple[str, int], ...]]] = []

        for i, v in enumerate(ordered):
            max_p = (COLS if v.orient == "H" else ROWS) - v.length
            fixed = v.r if v.orient == "H" else v.c
            shift = self.shifts[i]
            v_masks: list[int] = []
            for p in range(max_p + 1):
                vr, vc = (fixed, p) if v.orient == "H" else (p, fixed)
                v_masks.append(_vehicle_bitmask(v.orient, v.length, vr, vc))
            self.masks.append(v_masks)

            neg_p: list[tuple[tuple[int, int, int], ...]] = []
            pos_p: list[tuple[tuple[int, int, int], ...]] = []
            neg_m: list[tuple[tuple[str, int], ...]] = []
            pos_m: list[tuple[tuple[str, int], ...]] = []
            neg_dir = "L" if v.orient == "H" else "U"
            pos_dir = "R" if v.orient == "H" else "D"

            for p in range(max_p + 1):
                nm: list[tuple[int, int, int]] = []
                nmeta: list[tuple[str, int]] = []
                for q in range(p - 1, -1, -1):
                    check_cell = (
                        fixed * COLS + q if v.orient == "H" else q * COLS + fixed
                    )
                    nm.append((1 << check_cell, (q - p) << shift, v_masks[p] ^ v_masks[q]))
                    nmeta.append((neg_dir, p - q))
                neg_p.append(tuple(nm))
                neg_m.append(tuple(nmeta))

                pm: list[tuple[int, int, int]] = []
                pmeta: list[tuple[str, int]] = []
                for q in range(p + 1, max_p + 1):
                    lead = q + v.length - 1
                    check_cell = (
                        fixed * COLS + lead if v.orient == "H" else lead * COLS + fixed
                    )
                    pm.append((1 << check_cell, (q - p) << shift, v_masks[p] ^ v_masks[q]))
                    pmeta.append((pos_dir, q - p))
                pos_p.append(tuple(pm))
                pos_m.append(tuple(pmeta))

            self.neg_moves.append(neg_p)
            self.pos_moves.append(pos_p)
            self.neg_meta.append(neg_m)
            self.pos_meta.append(pos_m)

    def encode(self, vehicles: list[Vehicle] | None = None) -> tuple[int, int]:
        src = (
            self.vehicles
            if vehicles is None
            else sorted(
                vehicles, key=lambda v: (0, "") if v.id == TARGET_ID else (1, v.id)
            )
        )
        state = 0
        occ = 0
        for i, v in enumerate(src):
            p = v.c if v.orient == "H" else v.r
            state |= p << self.shifts[i]
            occ |= self.masks[i][p]
        return state, occ

    def decode_vehicles(self, state: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, v in enumerate(self.vehicles):
            p = (state >> self.shifts[i]) & 7
            vr, vc = (v.r, p) if v.orient == "H" else (p, v.c)
            out.append(
                {
                    "id": v.id,
                    "r": vr,
                    "c": vc,
                    "length": v.length,
                    "orient": v.orient,
                }
            )
        return out

    def enumerate_closed_component(
        self,
        start_state: int,
        start_occ: int,
        state_cap: int,
        deadline_mono: float | None = None,
    ) -> dict[int, int] | None:
        """Enumerate connected component from ``start_state``.

        Returns ``{state: occ}`` iff the entire component closes within ``state_cap``,
        or ``None`` if ``state_cap`` is exceeded before closure.
        """
        visited: dict[int, int] = {start_state: start_occ}
        queue: deque[tuple[int, int]] = deque([(start_state, start_occ)])
        n = self.n
        shifts = self.shifts
        neg_moves = self.neg_moves
        pos_moves = self.pos_moves
        pops = 0

        while queue:
            if (pops & _DEADLINE_CHECK_MASK) == 0:
                _check_deadline(deadline_mono)
            pops += 1
            s, occ = queue.popleft()
            for i in range(n):
                p = (s >> shifts[i]) & 7
                for bit, sd, mx in neg_moves[i][p]:
                    if occ & bit:
                        break
                    nxt = s + sd
                    if nxt not in visited:
                        if len(visited) >= state_cap:
                            return None
                        nocc = occ ^ mx
                        visited[nxt] = nocc
                        queue.append((nxt, nocc))
                for bit, sd, mx in pos_moves[i][p]:
                    if occ & bit:
                        break
                    nxt = s + sd
                    if nxt not in visited:
                        if len(visited) >= state_cap:
                            return None
                        nocc = occ ^ mx
                        visited[nxt] = nocc
                        queue.append((nxt, nocc))
        return visited

    def multi_source_distances(
        self,
        component: dict[int, int],
        deadline_mono: float | None = None,
    ) -> dict[int, int]:
        """Compute exact whole-slide shortest distances to any state with X.c == EXIT_COL."""
        x_shift = self.x_shift
        goal_states = sorted(
            s for s in component if ((s >> x_shift) & 7) == EXIT_COL
        )
        dist: dict[int, int] = {s: 0 for s in goal_states}
        queue: deque[int] = deque(goal_states)
        n = self.n
        shifts = self.shifts
        neg_moves = self.neg_moves
        pos_moves = self.pos_moves
        pops = 0

        while queue:
            if (pops & _DEADLINE_CHECK_MASK) == 0:
                _check_deadline(deadline_mono)
            pops += 1
            s = queue.popleft()
            d_next = dist[s] + 1
            occ = component[s]
            for i in range(n):
                p = (s >> shifts[i]) & 7
                for bit, sd, _ in neg_moves[i][p]:
                    if occ & bit:
                        break
                    nxt = s + sd
                    if nxt not in dist:
                        dist[nxt] = d_next
                        queue.append(nxt)
                for bit, sd, _ in pos_moves[i][p]:
                    if occ & bit:
                        break
                    nxt = s + sd
                    if nxt not in dist:
                        dist[nxt] = d_next
                        queue.append(nxt)
        return dist

    def trace_optimal_witness(
        self,
        start_state: int,
        dist: dict[int, int],
        *,
        max_batch_size: int = 20,
    ) -> list[dict[str, Any]]:
        """Extract an exact shortest-path slide sequence chunked into move calls."""
        cur = start_state
        rem = dist[cur]
        moves: list[dict[str, Any]] = []
        n = self.n
        shifts = self.shifts
        neg_moves = self.neg_moves
        pos_moves = self.pos_moves
        neg_meta = self.neg_meta
        pos_meta = self.pos_meta

        while rem > 0:
            occ = 0
            for i in range(n):
                occ |= self.masks[i][(cur >> shifts[i]) & 7]
            target_d = rem - 1
            chosen: tuple[int, str, str, int] | None = None
            for i in range(n):
                p = (cur >> shifts[i]) & 7
                vid = self.vehicles[i].id
                for (bit, sd, _), (direction, steps) in zip(
                    neg_moves[i][p], neg_meta[i][p]
                ):
                    if occ & bit:
                        break
                    nxt = cur + sd
                    if dist.get(nxt) == target_d:
                        chosen = (nxt, vid, direction, steps)
                        break
                if chosen is not None:
                    break
                for (bit, sd, _), (direction, steps) in zip(
                    pos_moves[i][p], pos_meta[i][p]
                ):
                    if occ & bit:
                        break
                    nxt = cur + sd
                    if dist.get(nxt) == target_d:
                        chosen = (nxt, vid, direction, steps)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                raise RuntimeError(
                    f"Failed to trace optimal witness at remaining distance {rem}."
                )
            nxt, vid, direction, steps = chosen
            moves.append({"piece": vid, "dir": direction, "steps": steps})
            cur = nxt
            rem -= 1

        batch_cap = max(1, max_batch_size)
        return [
            {"name": "move", "arguments": {"moves": moves[idx : idx + batch_cap]}}
            for idx in range(0, len(moves), batch_cap)
        ]


def shortest_slides_bfs(
    game: RushHourGame,
    *,
    deadline_mono: float | None = None,
) -> int | None:
    """Exact forward whole-slide BFS shortest distance from ``game`` to X.c == 6."""
    if game.is_solved():
        return 0
    graph = _SlideGraph(list(game.vehicles.values()))
    start_s, start_occ = graph.encode()
    x_shift = graph.x_shift
    dist: dict[int, int] = {start_s: 0}
    queue: deque[tuple[int, int]] = deque([(start_s, start_occ)])
    n = graph.n
    shifts = graph.shifts
    neg_moves = graph.neg_moves
    pos_moves = graph.pos_moves
    pops = 0

    while queue:
        if (pops & _DEADLINE_CHECK_MASK) == 0:
            _check_deadline(deadline_mono)
        pops += 1
        s, occ = queue.popleft()
        d_next = dist[s] + 1
        for i in range(n):
            p = (s >> shifts[i]) & 7
            for bit, sd, mx in neg_moves[i][p]:
                if occ & bit:
                    break
                nxt = s + sd
                if nxt not in dist:
                    if ((nxt >> x_shift) & 7) == EXIT_COL:
                        return d_next
                    dist[nxt] = d_next
                    queue.append((nxt, occ ^ mx))
            for bit, sd, mx in pos_moves[i][p]:
                if occ & bit:
                    break
                nxt = s + sd
                if nxt not in dist:
                    if ((nxt >> x_shift) & 7) == EXIT_COL:
                        return d_next
                    dist[nxt] = d_next
                    queue.append((nxt, occ ^ mx))
    return None


def _build_solved_layout(tier: Tier, rng: random.Random) -> list[Vehicle]:
    """Instantiate a clean-room solved 8x8 layout with locked movable perimeter vehicles."""
    if tier == "easy":
        spec = rng.choice(_EASY_TEMPLATES)
        mirror = rng.random() < 0.5
        include_top_frame = False
    elif tier == "medium":
        spec = rng.choice(_MEDIUM_TEMPLATES)
        mirror = rng.random() < 0.5
        include_top_frame = False
    else:
        spec = rng.choice(_HARD_TEMPLATES)
        mirror = False  # 6x6 region sits on rows 1..6; mirroring r->6-r shifts row 6 to row 0.
        include_top_frame = True

    col1_part = rng.choice(_COL1_PARTITIONS)
    inner_raw: list[tuple[str, int, int, int]] = []
    for orient, length, r, c in spec:
        if mirror:
            nr = (6 - r) if orient == "H" else (7 - r - length)
        else:
            nr = r
        inner_raw.append((orient, length, nr, c))

    # Assemble locked perimeter pieces (zero static walls; all movable 1x2/1x3 pieces).
    frame_raw: list[tuple[str, int, int, int]] = [
        ("H", 3, 7, 2),
        ("H", 3, 7, 5),
    ]
    if include_top_frame:
        frame_raw.extend([("H", 3, 0, 2), ("H", 3, 0, 5)])
    for r_start, length in col1_part:
        frame_raw.append(("V", length, r_start, 1))

    target_spec = inner_raw[0]
    blocking = sorted(inner_raw[1:] + frame_raw, key=lambda item: (item[2], item[3], item[0], item[1]))
    vehicles = [
        Vehicle(
            id=TARGET_ID,
            r=target_spec[2],
            c=target_spec[3],
            length=target_spec[1],
            orient=target_spec[0],
        )
    ]
    for idx, (orient, length, r, c) in enumerate(blocking):
        vehicles.append(
            Vehicle(id=_BLOCKING_IDS[idx], r=r, c=c, length=length, orient=orient)
        )
    return vehicles


def generate_rush_hour_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    max_batch_size: int = 20,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic 8x8 rush_hour puzzle via closed-component multi-source BFS."""
    _check_deadline(deadline_mono)
    lo, hi = RUSH_HOUR_SLIDE_BANDS[tier]
    state_cap = _COMPONENT_STATE_CAPS[tier]
    seed_val = rng.getrandbits(63)

    while True:
        _check_deadline(deadline_mono)
        solved_vehicles = _build_solved_layout(tier, rng)
        graph = _SlideGraph(solved_vehicles)
        s0, occ0 = graph.encode()
        component = graph.enumerate_closed_component(
            s0, occ0, state_cap, deadline_mono=deadline_mono
        )
        if component is None:
            continue

        dist = graph.multi_source_distances(component, deadline_mono=deadline_mono)
        by_depth: dict[int, list[int]] = {}
        x_shift = graph.x_shift
        for s, d in dist.items():
            if lo <= d <= hi and ((s >> x_shift) & 7) <= 5:
                by_depth.setdefault(d, []).append(s)

        if not by_depth:
            continue

        target_d = rng.choice(sorted(by_depth))
        chosen_state = rng.choice(sorted(by_depth[target_d]))
        vehicles_payload = graph.decode_vehicles(chosen_state)
        tool_calls = graph.trace_optimal_witness(
            chosen_state, dist, max_batch_size=max_batch_size
        )

        payload: dict[str, Any] = {
            "rows": ROWS,
            "cols": COLS,
            "exit_row": EXIT_ROW,
            "vehicles": vehicles_payload,
        }
        difficulty_metrics: dict[str, Any] = {
            "primary": target_d,
            "optimal_slides": target_d,
            "vehicle_count": len(vehicles_payload),
            "component_size": len(component),
        }
        return PuzzleSpec(
            id=f"rush_hour-{tier}-{index:02d}",
            game_id="rush_hour",
            tier=tier,
            seed=seed_val,
            payload=payload,
            witness={"tool_calls": tool_calls},
            puzzle_hash=compute_puzzle_hash("rush_hour", payload, rules_version),
            difficulty_metrics=difficulty_metrics,
        )
