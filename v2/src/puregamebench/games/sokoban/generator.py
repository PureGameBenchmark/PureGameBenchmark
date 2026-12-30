"""Fast bitmask reverse-pull BFS Sokoban generator, A* push-optimal solver, and legacy verifier."""
from __future__ import annotations

from collections import deque
import heapq
import random
import time
from typing import Any

from puregamebench.core.protocol import (
    PuzzleSpec,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.games.sokoban.engine import (
    BOX,
    BOX_ON_GOAL,
    FLOOR,
    GOAL,
    PLAYER,
    PLAYER_ON_GOAL,
    WALL,
    SokobanGame,
)

PUSH_BANDS: dict[Tier, tuple[int, int]] = {
    "easy": (8, 19),
    "medium": (20, 34),
    "hard": (35, 60),
}

_TIER_MAX_MOVES: dict[Tier, int] = {
    "easy": 120,
    "medium": 150,
    "hard": 160,
}

_DIRS: tuple[tuple[int, int, str], ...] = (
    (-1, 0, "U"),
    (1, 0, "D"),
    (0, -1, "L"),
    (0, 1, "R"),
)
_REV_TO_FWD_DIR: dict[tuple[int, int], str] = {
    (-1, 0): "D",
    (1, 0): "U",
    (0, -1): "R",
    (0, 1): "L",
}

# All 12 legacy boards from sokoban/puzzles.json (kept inline so wheel/Task-11 stays self-contained).
_LEGACY_BOARDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "v2-s1-01",
        (
            "##########",
            "#_@#######",
            "#$$#######",
            "#___######",
            "#__._#####",
            "#_.$_#####",
            "#._$######",
            "##.__#####",
            "###___####",
            "##########",
        ),
    ),
    (
        "v2-s1-02",
        (
            "##########",
            "#_.@_____#",
            "#_$_._.$_#",
            "##_###_###",
            "######._##",
            "#####__###",
            "#####__###",
            "#####_$$_#",
            "####_____#",
            "##########",
        ),
    ),
    (
        "v2-s2-01",
        (
            "##########",
            "########_#",
            "######_#_#",
            "##______@#",
            "##__#._$_#",
            "#####$$#_#",
            "##__.__###",
            "##.__.$###",
            "###______#",
            "##########",
        ),
    ),
    (
        "v2-s2-02",
        (
            "##########",
            "######.._#",
            "######_$_#",
            "######__.#",
            "#@$______#",
            "##_$_$_#_#",
            "####__#__#",
            "#######_.#",
            "####_____#",
            "##########",
        ),
    ),
    (
        "v2-s3-01",
        (
            "##########",
            "##########",
            "##########",
            "#######__#",
            "#######._#",
            "#_@_###__#",
            "#_$$___$_#",
            "#___$#_..#",
            "####_.___#",
            "##########",
        ),
    ),
    (
        "v2-s3-02",
        (
            "##########",
            "##########",
            "##########",
            "##########",
            "##########",
            "######_@##",
            "######$$##",
            "#_$_$____#",
            "#..__._._#",
            "##########",
        ),
    ),
    (
        "v2-s4-01",
        (
            "##########",
            "#____#####",
            "#@___#####",
            "#_########",
            "#_#_$._###",
            "#_$.___._#",
            "##_$_._$_#",
            "####__####",
            "####__####",
            "##########",
        ),
    ),
    (
        "v2-s4-02",
        (
            "##########",
            "###______#",
            "####$$_$_#",
            "#___$@#__#",
            "##.#.###_#",
            "#__#___._#",
            "#________#",
            "#_.___####",
            "##########",
            "##########",
        ),
    ),
    (
        "v2-s5-01",
        (
            "##########",
            "####_____#",
            "#_$__$...#",
            "#_$_$____#",
            "#._#######",
            "#@########",
            "##########",
            "##########",
            "##########",
            "##########",
        ),
    ),
    (
        "v2-s5-02",
        (
            "##########",
            "#_#__##_.#",
            "#_$..____#",
            "#@$$___$_#",
            "#_.#######",
            "#__#######",
            "##########",
            "##########",
            "##########",
            "##########",
        ),
    ),
    (
        "v2-s6-01",
        (
            "##########",
            "###__##__#",
            "#__..__$.#",
            "#_____#_.#",
            "######___#",
            "#######$_#",
            "######___#",
            "#######$$#",
            "#######_@#",
            "##########",
        ),
    ),
    (
        "v2-s6-02",
        (
            "##########",
            "#__##_####",
            "#_$$__.._#",
            "#__#_____#",
            "#._#######",
            "#_$#######",
            "#@_#######",
            "#.$_____##",
            "#__#__####",
            "##########",
        ),
    ),
)


def chunk_moves(moves: str, max_batch_size: int = 20) -> list[dict[str, Any]]:
    """Split a move sequence into <= max_batch_size tool_calls for SokobanPlugin."""
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be >= 1")
    return [
        {"name": "move", "arguments": {"moves": moves[i : i + max_batch_size]}}
        for i in range(0, len(moves), max_batch_size)
    ]


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError(f"Sokoban generation exceeded deadline during {context}.")


def _is_connected(floors: set[int], cols: int) -> bool:
    if not floors:
        return False
    start = next(iter(floors))
    seen = {start}
    dq = deque([start])
    while dq:
        u = dq.popleft()
        ur, uc = divmod(u, cols)
        for dr, dc, _ in _DIRS:
            v = (ur + dr) * cols + (uc + dc)
            if v in floors and v not in seen:
                seen.add(v)
                dq.append(v)
    return len(seen) == len(floors)


def _punch_pillars(rng: random.Random, floors: set[int], cols: int, count: int, min_floors: int) -> None:
    for _ in range(count):
        if len(floors) <= min_floors:
            break
        cand = rng.choice(tuple(floors))
        floors.remove(cand)
        if not _is_connected(floors, cols):
            floors.add(cand)


def _carve_compact_room(
    rng: random.Random, rows: int, cols: int, target_floors: int
) -> tuple[set[int], list[int]]:
    floors: set[int] = set()
    sr = rng.randint(1, rows - 3)
    sc = rng.randint(1, cols - 3)
    for dr in range(2):
        for dc in range(2):
            floors.add((sr + dr) * cols + (sc + dc))
    while len(floors) < target_floors:
        anchor = rng.choice(tuple(floors))
        ar, ac = divmod(anchor, cols)
        h, w = rng.choice(((2, 2), (2, 3), (3, 2), (1, 3), (3, 1)))
        r0 = max(1, min(rows - 1 - h, ar + rng.randint(-1, 1)))
        c0 = max(1, min(cols - 1 - w, ac + rng.randint(-1, 1)))
        stamp = [(r0 + dr) * cols + (c0 + dc) for dr in range(h) for dc in range(w)]
        if any(
            ((p // cols + dr) * cols + (p % cols + dc)) in floors
            for p in stamp
            for dr, dc, _ in _DIRS
        ):
            floors.update(stamp)
    _punch_pillars(rng, floors, cols, rng.randint(1, 2), min_floors=14)
    walls = {r * cols + c for r in range(rows) for c in range(cols) if (r * cols + c) not in floors}
    return walls, sorted(floors)


def _carve_two_wing_room(
    rng: random.Random,
    rows: int,
    cols: int,
    w1_range: tuple[int, int],
    w2_range: tuple[int, int],
) -> tuple[set[int], list[int]]:
    floors: set[int] = set()
    w1 = rng.randint(*w1_range)
    h1 = rng.randint(min(4, rows - 2), rows - 2)
    r1 = rng.randint(1, rows - 1 - h1)
    for dr in range(h1):
        for dc in range(w1):
            floors.add((r1 + dr) * cols + (1 + dc))

    w2 = rng.randint(*w2_range)
    h2 = rng.randint(min(4, rows - 2), rows - 2)
    r2 = rng.randint(1, rows - 1 - h2)
    c2 = cols - 1 - w2
    for dr in range(h2):
        for dc in range(w2):
            floors.add((r2 + dr) * cols + (c2 + dc))

    lo_r = max(r1, r2)
    hi_r = min(r1 + h1, r2 + h2) - 1
    if lo_r <= hi_r:
        br = rng.randint(lo_r, hi_r)
    else:
        br = rows // 2
        for r in range(min(r1 + h1 - 1, br), max(r1 + h1 - 1, br) + 1):
            floors.add(r * cols + w1)
        for r in range(min(r2, br), max(r2, br) + 1):
            floors.add(r * cols + c2)

    for c in range(1 + w1, c2):
        floors.add(br * cols + c)
    if rng.random() < 0.75 and br + 1 < rows - 1:
        for c in range(1 + w1, c2):
            floors.add((br + 1) * cols + c)

    _punch_pillars(rng, floors, cols, rng.randint(1, 3), min_floors=22)
    walls = {r * cols + c for r in range(rows) for c in range(cols) if (r * cols + c) not in floors}
    return walls, sorted(floors)


def _reconstruct_forward_moves(
    parent: dict[tuple[int, int], tuple[tuple[int, int], int, str] | None],
    start_state: tuple[int, int],
    start_p_idx: int,
    floors: list[int],
    f_idx: dict[int, int],
    rows: int,
    cols: int,
) -> str:
    seq: list[tuple[int, str]] = []
    cur: tuple[int, int] | None = start_state
    while cur is not None and parent[cur] is not None:
        prev_st, push_from_idx, fwd_dch = parent[cur]  # type: ignore[misc]
        seq.append((push_from_idx, fwd_dch))
        cur = prev_st

    cur_p = start_p_idx
    cur_bm = start_state[1]
    full_moves: list[str] = []

    for push_from_idx, fwd_dch in seq:
        if cur_p != push_from_idx:
            dq = deque([cur_p])
            prev_c: dict[int, tuple[int, str] | None] = {cur_p: None}
            while dq:
                u = dq.popleft()
                if u == push_from_idx:
                    break
                ur, uc = divmod(floors[u], cols)
                for dr, dc, dch in _DIRS:
                    nr, nc = ur + dr, uc + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        vi = f_idx.get(nr * cols + nc)
                        if vi is not None and not (cur_bm & (1 << vi)) and vi not in prev_c:
                            prev_c[vi] = (u, dch)
                            dq.append(vi)
            pchars: list[str] = []
            x = push_from_idx
            while prev_c[x] is not None:
                u, dch = prev_c[x]  # type: ignore[misc]
                pchars.append(dch)
                x = u
            pchars.reverse()
            full_moves.extend(pchars)

        full_moves.append(fwd_dch)
        dr, dc, _ = next(t for t in _DIRS if t[2] == fwd_dch)
        pr, pc = divmod(floors[push_from_idx], cols)
        box_i = f_idx[(pr + dr) * cols + (pc + dc)]
        dest_i = f_idx[(pr + 2 * dr) * cols + (pc + 2 * dc)]
        cur_bm = (cur_bm ^ (1 << box_i)) | (1 << dest_i)
        cur_p = box_i

    return "".join(full_moves)


def _render_grid_from_state(
    rows: int,
    cols: int,
    walls: set[int],
    goals: set[int],
    boxes: set[int],
    player: int,
) -> list[str]:
    grid: list[str] = []
    for r in range(rows):
        chars: list[str] = []
        for c in range(cols):
            p = r * cols + c
            if p in walls:
                chars.append(WALL)
            elif p == player and p in goals:
                chars.append(PLAYER_ON_GOAL)
            elif p == player:
                chars.append(PLAYER)
            elif p in boxes and p in goals:
                chars.append(BOX_ON_GOAL)
            elif p in boxes:
                chars.append(BOX)
            elif p in goals:
                chars.append(GOAL)
            else:
                chars.append(FLOOR)
        grid.append("".join(chars))
    return grid


def _try_generate_candidate(
    rng: random.Random,
    tier: Tier,
    push_lo: int,
    push_hi: int,
    max_moves: int,
    deadline_mono: float | None,
) -> tuple[list[str], int, str, int] | None:
    if tier == "easy":
        rows, cols = rng.randint(7, 8), rng.randint(7, 8)
        walls, floors = _carve_compact_room(rng, rows, cols, rng.randint(16, 22))
        n_boxes = rng.choice((2, 3))
        max_states = 25000
    elif tier == "medium":
        rows, cols = rng.randint(8, 9), rng.randint(9, 10)
        walls, floors = _carve_two_wing_room(rng, rows, cols, (2, 3), (2, 4))
        n_boxes = rng.choice((3, 4))
        max_states = 45000
    else:
        rows, cols = rng.randint(9, 10), rng.randint(10, 11)
        walls, floors = _carve_two_wing_room(rng, rows, cols, (2, 3), (3, 4))
        n_boxes = 4
        max_states = 115000

    f_idx = {f: i for i, f in enumerate(floors)}
    num_floors = len(floors)
    adj_f: list[list[int]] = [[] for _ in range(num_floors)]
    pull_moves: list[list[tuple[int, int, str]]] = [[] for _ in range(num_floors)]

    for i, f in enumerate(floors):
        fr, fc = divmod(f, cols)
        for dr, dc, _ in _DIRS:
            nr, nc = fr + dr, fc + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                vi = f_idx.get(nr * cols + nc)
                if vi is not None:
                    adj_f[i].append(vi)
            r2, c2 = fr + 2 * dr, fc + 2 * dc
            if 0 <= r2 < rows and 0 <= c2 < cols:
                v1 = f_idx.get((fr + dr) * cols + (fc + dc))
                v2 = f_idx.get(r2 * cols + c2)
                if v1 is not None and v2 is not None:
                    pull_moves[i].append((v1, v2, _REV_TO_FWD_DIR[(dr, dc)]))

    pullable = [f for i, f in enumerate(floors) if pull_moves[i]]
    if len(pullable) < n_boxes:
        return None

    if tier == "easy":
        goals = set(rng.sample(pullable, n_boxes))
    else:
        if rng.random() < 0.5:
            pullable.sort(
                key=lambda p: (p % cols) * 2 + abs(p // cols - rows // 2) * 0.5 + rng.random()
            )
        else:
            pullable.sort(
                key=lambda p: (cols - p % cols) * 2 + abs(p // cols - rows // 2) * 0.5 + rng.random()
            )
        goals = set(pullable[:n_boxes])

    def flood_mask(p_start_idx: int, b_mask: int) -> tuple[int, int]:
        seen = 1 << p_start_idx
        dq = deque([p_start_idx])
        min_i = p_start_idx
        while dq:
            u = dq.popleft()
            if u < min_i:
                min_i = u
            for v in adj_f[u]:
                bit = 1 << v
                if not (b_mask & bit) and not (seen & bit):
                    seen |= bit
                    dq.append(v)
        return min_i, seen

    g_mask = 0
    for g in goals:
        g_mask |= 1 << f_idx[g]

    parent: dict[tuple[int, int], tuple[tuple[int, int], int, str] | None] = {}
    q: deque[tuple[int, int, int, int]] = deque()
    all_free = ((1 << num_floors) - 1) ^ g_mask
    visited_init = 0
    for i in range(num_floors):
        bit = 1 << i
        if (all_free & bit) and not (visited_init & bit):
            mc, reach = flood_mask(i, g_mask)
            visited_init |= reach
            st = (mc, g_mask)
            parent[st] = None
            q.append((mc, g_mask, reach, 0))

    band_cands: list[tuple[int, tuple[int, int], int]] = []
    zero_goal_high_count = 0

    while q and len(parent) < max_states:
        if len(parent) & 1023 == 0:
            _check_deadline(deadline_mono, f"{tier} reverse-pull BFS")
        pm, bm, reach, d = q.popleft()
        if d >= push_hi:
            continue
        if tier == "hard" and d >= 44 and zero_goal_high_count >= 16:
            break
        nd = d + 1
        st = (pm, bm)
        tmp = bm
        while tmp:
            lsb = tmp & -tmp
            b = lsb.bit_length() - 1
            tmp ^= lsb
            for bn, pn, fwd_dch in pull_moves[b]:
                bn_bit = 1 << bn
                if not (reach & bn_bit):
                    continue
                pn_bit = 1 << pn
                if bm & pn_bit:
                    continue
                nbm = (bm ^ lsb) | bn_bit
                npm, nreach = flood_mask(pn, nbm)
                nst = (npm, nbm)
                if nst not in parent:
                    parent[nst] = (st, pn, fwd_dch)
                    if push_lo <= nd <= push_hi:
                        band_cands.append((nd, nst, pn))
                        if tier == "hard" and nd >= 42 and (nbm & g_mask) == 0:
                            zero_goal_high_count += 1
                    q.append((npm, nbm, nreach, nd))

    if not band_cands:
        return None

    scored: list[tuple[int, int, float, tuple[int, int], int]] = []
    for nd, st, pn in band_cands:
        on_goal = (st[1] & g_mask).bit_count()
        scored.append((-on_goal, nd, rng.random(), st, pn))
    scored.sort(reverse=True)

    for _, nd, _, st, start_p_idx in scored[:6]:
        _check_deadline(deadline_mono, f"{tier} witness reconstruction")
        moves_str = _reconstruct_forward_moves(
            parent, st, start_p_idx, floors, f_idx, rows, cols
        )
        if not moves_str or len(moves_str) > max_moves:
            continue

        start_boxes_f = {floors[i] for i in range(num_floors) if st[1] & (1 << i)}
        start_p_f = floors[start_p_idx]
        grid = _render_grid_from_state(rows, cols, walls, goals, start_boxes_f, start_p_f)

        game = SokobanGame(grid)
        if game.is_solved() or game.is_deadlock():
            continue
        res = game.move(moves_str)
        if (
            game.is_solved()
            and not res.deadlock
            and res.blocked_at is None
            and res.boxes_pushed == nd
        ):
            return grid, nd, moves_str, n_boxes

    return None


def generate_sokoban_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str = "1.0",
    max_steps_cap: int | None = None,
    max_batch_size: int = 20,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a single verified Sokoban puzzle within the tier's push band."""
    if tier not in PUSH_BANDS:
        raise ValueError(f"Unsupported Sokoban tier: {tier!r}")
    push_lo, push_hi = PUSH_BANDS[tier]
    tier_move_cap = _TIER_MAX_MOVES[tier]
    max_moves = min(tier_move_cap, max_steps_cap) if max_steps_cap is not None else tier_move_cap
    puzzle_seed = rng.randint(1, 2**31 - 1)

    attempt = 0
    while True:
        _check_deadline(deadline_mono, f"{tier}-{index:02d}")
        attempt += 1
        if deadline_mono is None and attempt > 300:
            raise RuntimeError(f"Failed to generate Sokoban {tier}-{index:02d} within 300 attempts.")

        cand = _try_generate_candidate(
            rng, tier, push_lo, push_hi, max_moves, deadline_mono
        )
        if cand is None:
            continue
        grid, pushes, moves_str, n_boxes = cand
        payload = {"grid": grid}
        witness = {
            "tool_calls": chunk_moves(moves_str, max_batch_size=max_batch_size),
            "moves": moves_str,
            "pushes": pushes,
        }
        return PuzzleSpec(
            id=f"sokoban-{tier}-{index:02d}",
            game_id="sokoban",
            tier=tier,
            seed=puzzle_seed,
            payload=payload,
            witness=witness,
            puzzle_hash=compute_puzzle_hash("sokoban", payload, rules_version),
            difficulty_metrics={
                "primary": pushes,
                "pushes": pushes,
                "moves": len(moves_str),
                "boxes": n_boxes,
                "rows": len(grid),
                "cols": len(grid[0]),
            },
        )


def solve_grid_push_optimal(
    grid: list[str],
    *,
    deadline_mono: float | None = None,
    max_expansions: int = 25000,
) -> tuple[int, str] | None:
    """Solve an arbitrary Sokoban grid for exact minimum pushes (breaking ties by moves)."""
    if not grid:
        return None
    rows = len(grid)
    cols = max(len(r) for r in grid)
    walls: set[int] = set()
    goals: set[int] = set()
    boxes: set[int] = set()
    player = -1

    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            pos = r * cols + c
            if ch == WALL:
                walls.add(pos)
            elif ch == GOAL:
                goals.add(pos)
            elif ch == BOX:
                boxes.add(pos)
            elif ch == PLAYER:
                player = pos
            elif ch == BOX_ON_GOAL:
                boxes.add(pos)
                goals.add(pos)
            elif ch == PLAYER_ON_GOAL:
                player = pos
                goals.add(pos)

    if player < 0 or not boxes or len(boxes) != len(goals):
        return None

    def in_bounds(r: int, c: int) -> bool:
        return 0 <= r < rows and 0 <= c < cols

    safe_cells = set(goals)
    q = deque(goals)
    while q:
        b = q.popleft()
        br, bc = divmod(b, cols)
        for dr, dc, _ in _DIRS:
            pr, pc = br - dr, bc - dc
            qr, qc = br - 2 * dr, bc - 2 * dc
            if in_bounds(pr, pc) and in_bounds(qr, qc):
                pb = pr * cols + pc
                pf = qr * cols + qc
                if pb not in walls and pf not in walls and pb not in safe_cells:
                    safe_cells.add(pb)
                    q.append(pb)

    if not all(b in safe_cells for b in boxes):
        return None

    goal_dist: dict[int, dict[int, int]] = {}
    for g in goals:
        dmap = {g: 0}
        dq = deque([g])
        while dq:
            b = dq.popleft()
            br, bc = divmod(b, cols)
            d = dmap[b]
            for dr, dc, _ in _DIRS:
                pr, pc = br - dr, bc - dc
                qr, qc = br - 2 * dr, bc - 2 * dc
                if in_bounds(pr, pc) and in_bounds(qr, qc):
                    pb = pr * cols + pc
                    pf = qr * cols + qc
                    if pb not in walls and pf not in walls and pb not in dmap:
                        dmap[pb] = d + 1
                        dq.append(pb)
        goal_dist[g] = dmap

    goals_list = sorted(goals)
    inf = 10**6

    def heuristic(b_tuple: tuple[int, ...]) -> int:
        n = len(b_tuple)
        dp = [inf] * (1 << n)
        dp[0] = 0
        for mask in range(1 << n):
            i = mask.bit_count()
            if i >= n:
                continue
            cur = dp[mask]
            if cur >= inf:
                continue
            b = b_tuple[i]
            for j, g in enumerate(goals_list):
                if mask & (1 << j):
                    continue
                d = goal_dist[g].get(b, inf)
                if d < inf:
                    nm = mask | (1 << j)
                    if cur + d < dp[nm]:
                        dp[nm] = cur + d
        return dp[(1 << n) - 1]

    def has_2x2_deadlock(b_set: set[int]) -> bool:
        for b in b_set:
            if b in goals:
                continue
            br, bc = divmod(b, cols)
            for dr in (-1, 0):
                for dc in (-1, 0):
                    r0, c0 = br + dr, bc + dc
                    ok = True
                    for rr in (r0, r0 + 1):
                        for cc in (c0, c0 + 1):
                            if 0 <= rr < rows and 0 <= cc < cols:
                                p = rr * cols + cc
                                if p not in walls and p not in b_set:
                                    ok = False
                                    break
                        if not ok:
                            break
                    if ok:
                        return True
        return False

    def flood_dist(p_start: int, b_set: set[int]) -> tuple[int, dict[int, int]]:
        dist = {p_start: 0}
        dq = deque([p_start])
        min_cell = p_start
        while dq:
            u = dq.popleft()
            if u < min_cell:
                min_cell = u
            d = dist[u]
            ur, uc = divmod(u, cols)
            for dr, dc, _ in _DIRS:
                nr, nc = ur + dr, uc + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = nr * cols + nc
                    if v not in walls and v not in b_set and v not in dist:
                        dist[v] = d + 1
                        dq.append(v)
        return min_cell, dist

    start_boxes = tuple(sorted(boxes))
    h0 = heuristic(start_boxes)
    if h0 >= inf:
        return None
    init_min, _ = flood_dist(player, boxes)
    start_state = (init_min, start_boxes)
    best_cost: dict[tuple[int, tuple[int, ...]], tuple[int, int]] = {start_state: (0, 0)}
    parent: dict[tuple[int, tuple[int, ...]], tuple[tuple[int, tuple[int, ...]], int, str] | None] = {
        start_state: None
    }
    heap: list[tuple[int, int, int, tuple[int, tuple[int, ...]], int]] = [
        (h0, 0, 0, start_state, player)
    ]
    expansions = 0

    while heap:
        if expansions & 255 == 0 and deadline_mono is not None and time.monotonic() >= deadline_mono:
            return None
        if expansions >= max_expansions:
            return None
        _, pushes, moves, state, real_p = heapq.heappop(heap)
        if (pushes, moves) > best_cost.get(state, (inf, inf)):
            continue
        _, b_tuple = state
        if set(b_tuple) == goals:
            seq: list[tuple[int, str]] = []
            cur: tuple[int, tuple[int, ...]] | None = state
            while cur is not None and parent[cur] is not None:
                prev_st, push_from, dch = parent[cur]  # type: ignore[misc]
                seq.append((push_from, dch))
                cur = prev_st
            seq.reverse()
            cur_p = player
            cur_b = set(boxes)
            full_moves: list[str] = []
            for push_from, dch in seq:
                if cur_p != push_from:
                    dq = deque([cur_p])
                    prev_cell: dict[int, tuple[int, str] | None] = {cur_p: None}
                    while dq:
                        u = dq.popleft()
                        if u == push_from:
                            break
                        ur, uc = divmod(u, cols)
                        for dr, dc, ch in _DIRS:
                            nr, nc = ur + dr, uc + dc
                            if 0 <= nr < rows and 0 <= nc < cols:
                                v = nr * cols + nc
                                if v not in walls and v not in cur_b and v not in prev_cell:
                                    prev_cell[v] = (u, ch)
                                    dq.append(v)
                    path_chars: list[str] = []
                    x = push_from
                    while prev_cell[x] is not None:
                        u, ch = prev_cell[x]  # type: ignore[misc]
                        path_chars.append(ch)
                        x = u
                    path_chars.reverse()
                    full_moves.extend(path_chars)
                full_moves.append(dch)
                dr, dc, _ = next(t for t in _DIRS if t[2] == dch)
                pr, pc = divmod(push_from, cols)
                box_pos = (pr + dr) * cols + (pc + dc)
                new_box_pos = (pr + 2 * dr) * cols + (pc + 2 * dc)
                cur_b.remove(box_pos)
                cur_b.add(new_box_pos)
                cur_p = box_pos
            return pushes, "".join(full_moves)

        expansions += 1
        b_set = set(b_tuple)
        _, reach_dist = flood_dist(real_p, b_set)
        for b in b_tuple:
            br, bc = divmod(b, cols)
            for dr, dc, dch in _DIRS:
                pr, pc = br - dr, bc - dc
                nr, nc = br + dr, bc + dc
                if not (in_bounds(pr, pc) and in_bounds(nr, nc)):
                    continue
                p_need = pr * cols + pc
                b_dest = nr * cols + nc
                if p_need not in reach_dist:
                    continue
                if b_dest in walls or b_dest in b_set or b_dest not in safe_cells:
                    continue
                new_b_set = set(b_set)
                new_b_set.remove(b)
                new_b_set.add(b_dest)
                if has_2x2_deadlock(new_b_set):
                    continue
                new_p_canon, _ = flood_dist(b, new_b_set)
                new_b_tuple = tuple(sorted(new_b_set))
                nxt = (new_p_canon, new_b_tuple)
                np = pushes + 1
                nm = moves + reach_dist[p_need] + 1
                if (np, nm) < best_cost.get(nxt, (inf, inf)):
                    h = heuristic(new_b_tuple)
                    if h < inf:
                        best_cost[nxt] = (np, nm)
                        parent[nxt] = (state, p_need, dch)
                        heapq.heappush(heap, (np + h, np, nm, nxt, b))
    return None


def _tier_for_pushes(pushes: int) -> Tier | None:
    for tier, (lo, hi) in PUSH_BANDS.items():
        if lo <= pushes <= hi:
            return tier
    return None


def build_verified_legacy_puzzles(
    rules_version: str = "1.0",
    max_batch_size: int = 20,
) -> list[PuzzleSpec]:
    """Solve, verify, and re-bucket legacy Sokoban puzzles into exact push-band PuzzleSpecs."""
    counts: dict[Tier, int] = {"easy": 0, "medium": 0, "hard": 0}
    out: list[PuzzleSpec] = []

    for legacy_id, raw_grid in _LEGACY_BOARDS:
        grid = list(raw_grid)
        solved = solve_grid_push_optimal(grid)
        if solved is None:
            continue
        pushes, moves_str = solved
        tier = _tier_for_pushes(pushes)
        if tier is None:
            continue

        game = SokobanGame(grid)
        res = game.move(moves_str)
        if not game.is_solved() or res.deadlock or res.blocked_at is not None or res.boxes_pushed != pushes:
            continue

        counts[tier] += 1
        idx = counts[tier]
        payload = {"grid": grid}
        out.append(
            PuzzleSpec(
                id=f"sokoban-{tier}-{idx:02d}",
                game_id="sokoban",
                tier=tier,
                seed=idx,
                payload=payload,
                witness={
                    "tool_calls": chunk_moves(moves_str, max_batch_size=max_batch_size),
                    "moves": moves_str,
                    "pushes": pushes,
                },
                puzzle_hash=compute_puzzle_hash("sokoban", payload, rules_version),
                difficulty_metrics={
                    "primary": pushes,
                    "pushes": pushes,
                    "moves": len(moves_str),
                    "boxes": len(game.goals),
                    "rows": game.rows,
                    "cols": game.cols,
                },
                legacy_id=legacy_id,
            )
        )
    return out
