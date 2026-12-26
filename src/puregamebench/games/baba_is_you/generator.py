"""Exact canonical BFS solver, witness chunker, and parametric generator for baba_is_you (game22)."""
from __future__ import annotations

from collections import deque
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.baba_is_you.engine import (
    CONNECTOR,
    NOUN_SET,
    PROP_SET,
    StateKey,
    _RANK_IS_ENTITY,
    _RANK_NAME,
    _TYPE_TO_RANK,
    _props_map,
    canonicalize_object_dict,
    has_pending_step0_effects,
    is_solved_state,
    parse_active_rules_from_state,
    step_state,
)

TIER_BANDS: dict[Tier, tuple[int, int]] = {
    "easy": (10, 18),
    "medium": (20, 36),
    "hard": (38, 65),
}

TIER_GRID_BOUNDS: dict[Tier, tuple[tuple[int, int], tuple[int, int]]] = {
    "easy": ((7, 8), (9, 10)),
    "medium": ((9, 10), (11, 12)),
    "hard": ((10, 12), (12, 13)),
}

_DIR_ORDER: tuple[str, ...] = ("U", "D", "L", "R")
_CANDIDATE_MAX_EXPANSIONS = 12_000
_VERIFY_MAX_EXPANSIONS = 40_000


def _check_deadline(deadline_mono: float | None) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError("baba_is_you generation/verification timed out.")


def _objects_to_state(rows: int, cols: int, objects: list[dict[str, Any]]) -> StateKey:
    items: list[tuple[int, int]] = []
    for raw in objects:
        r, c, kind, role, name = canonicalize_object_dict(raw)
        items.append((r * cols + c, _TYPE_TO_RANK[(kind, role, name)]))
    return tuple(sorted(items))


def solve_exact_bfs(
    rows: int,
    cols: int,
    initial_state: StateKey,
    *,
    max_depth: int = 80,
    max_expansions: int = _VERIFY_MAX_EXPANSIONS,
    restricted: bool = False,
    deadline_mono: float | None = None,
) -> tuple[str | None, bool]:
    """Run exact canonical BFS from initial_state.

    When restricted=True, forbids any transition that alters active_rules or consumes
    a Consumable Pair. Returns (shortest_path_or_None, hit_expansion_cap).
    """
    init_rules, _ = parse_active_rules_from_state(initial_state, rows, cols)
    init_props = _props_map(init_rules)
    if is_solved_state(initial_state, init_props):
        return ("", False)

    visited: set[StateKey] = {initial_state}
    queue: deque[tuple[StateKey, tuple[tuple[str, str, str], ...], str]] = deque(
        [(initial_state, init_rules, "")]
    )
    expanded = 0

    while queue:
        if (expanded & 255) == 0:
            _check_deadline(deadline_mono)
        if expanded >= max_expansions:
            return (None, True)
        state, cur_rules, path = queue.popleft()
        expanded += 1
        if len(path) >= max_depth:
            continue

        for d in _DIR_ORDER:
            (
                next_state,
                post_rules,
                _,
                _,
                solved,
                soft_lock,
                _,
                consumed,
                _,
                _,
            ) = step_state(state, rows, cols, d, cur_rules)
            if restricted and (post_rules != init_rules or consumed):
                continue
            if solved:
                return (path + d, False)
            if soft_lock:
                # Zero YOU triggers Soft-Lock Reset back to distance 0 -> prune.
                continue
            if next_state in visited:
                continue
            visited.add(next_state)
            queue.append((next_state, post_rules, path + d))

    return (None, False)


def chunk_witness_calls(
    rows: int,
    cols: int,
    objects: list[dict[str, Any]],
    path: str,
    max_batch_size: int = 20,
) -> list[dict[str, Any]]:
    """Chunk an action string into move tool calls (<= max_batch_size), flushing after any blocked step."""
    state = _objects_to_state(rows, cols, objects)
    cur_rules, _ = parse_active_rules_from_state(state, rows, cols)
    calls: list[dict[str, Any]] = []
    buf: list[str] = []

    for ch in path.upper():
        (
            next_state,
            post_rules,
            _,
            _,
            solved,
            _,
            _,
            _,
            _,
            blocked,
        ) = step_state(state, rows, cols, ch, cur_rules)
        buf.append(ch)
        if blocked or solved or len(buf) >= max_batch_size:
            calls.append({"name": "move", "arguments": {"moves": "".join(buf)}})
            buf = []
        if solved:
            break
        state = next_state
        cur_rules = post_rules

    if buf:
        calls.append({"name": "move", "arguments": {"moves": "".join(buf)}})
    return calls


# ---------------------------------------------------------------------------
# Parametric Archetype Builder Helpers
# ---------------------------------------------------------------------------


def _ent(name: str, r: int, c: int) -> dict[str, Any]:
    return {"kind": "entity", "name": name, "r": r, "c": c}


def _word(role: str, name: str, r: int, c: int) -> dict[str, Any]:
    return {"kind": "word", "role": role, "name": name, "r": r, "c": c}


def _rule_h(r: int, c: int, n1: str, target: str) -> list[dict[str, Any]]:
    role2 = "prop" if target in PROP_SET else "noun"
    return [
        _word("noun", n1, r, c),
        _word("is", CONNECTOR, r, c + 1),
        _word(role2, target, r, c + 2),
    ]


def _rule_v(r: int, c: int, n1: str, target: str) -> list[dict[str, Any]]:
    role2 = "prop" if target in PROP_SET else "noun"
    return [
        _word("noun", n1, r, c),
        _word("is", CONNECTOR, r + 1, c),
        _word(role2, target, r + 2, c),
    ]


class _BoardBuilder:
    """Small helper placing sealed outer rules and non-overlapping entities/words."""

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        top_rules: list[tuple[str, str]] | None = None,
        bottom_rules: list[tuple[str, str]] | None = None,
        left_v_rules: list[tuple[str, str]] | None = None,
        right_v_rules: list[tuple[str, str]] | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.cells: dict[tuple[int, int], dict[str, Any]] = {}
        self.reserved: set[tuple[int, int]] = set()
        inner_walls: list[tuple[int, int]] = []

        if top_rules:
            col = 0
            for n1, tgt in top_rules:
                if col + 3 > cols:
                    break
                for dc in range(3):
                    self.reserved.add((0, col + dc))
                    inner_walls.append((1, col + dc))
                for w in _rule_h(0, col, n1, tgt):
                    self.cells[(w["r"], w["c"])] = w
                col += 4

        if bottom_rules:
            col = 0
            for n1, tgt in bottom_rules:
                if col + 3 > cols:
                    break
                for dc in range(3):
                    self.reserved.add((rows - 1, col + dc))
                    inner_walls.append((rows - 2, col + dc))
                for w in _rule_h(rows - 1, col, n1, tgt):
                    self.cells[(w["r"], w["c"])] = w
                col += 4

        if left_v_rules:
            row = 2
            for n1, tgt in left_v_rules:
                if row + 3 > rows - 2:
                    break
                for dr in range(3):
                    self.reserved.add((row + dr, 0))
                    inner_walls.append((row + dr, 1))
                for w in _rule_v(row, 0, n1, tgt):
                    self.cells[(w["r"], w["c"])] = w
                row += 4

        if right_v_rules:
            row = 2
            for n1, tgt in right_v_rules:
                if row + 3 > rows - 2:
                    break
                for dr in range(3):
                    self.reserved.add((row + dr, cols - 1))
                    inner_walls.append((row + dr, cols - 2))
                for w in _rule_v(row, cols - 1, n1, tgt):
                    self.cells[(w["r"], w["c"])] = w
                row += 4

        for c in range(cols):
            if (0, c) not in self.reserved:
                self.cells[(0, c)] = _ent("WALL", 0, c)
            if (rows - 1, c) not in self.reserved:
                self.cells[(rows - 1, c)] = _ent("WALL", rows - 1, c)
        for r in range(1, rows - 1):
            if (r, 0) not in self.reserved:
                self.cells[(r, 0)] = _ent("WALL", r, 0)
            if (r, cols - 1) not in self.reserved:
                self.cells[(r, cols - 1)] = _ent("WALL", r, cols - 1)

        for wr, wc in inner_walls:
            if (wr, wc) not in self.reserved:
                self.cells[(wr, wc)] = _ent("WALL", wr, wc)

    def put(self, obj: dict[str, Any]) -> None:
        r, c = obj["r"], obj["c"]
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.cells[(r, c)] = obj

    def wall(self, r: int, c: int) -> None:
        self.put(_ent("WALL", r, c))

    def clear(self, r: int, c: int) -> None:
        if (r, c) not in self.reserved:
            self.cells.pop((r, c), None)

    def build(self) -> tuple[int, int, list[dict[str, Any]]]:
        return (self.rows, self.cols, list(self.cells.values()))


# ---------------------------------------------------------------------------
# Easy Tier (7x9..8x10, 10..18 exact optimal steps)
# ---------------------------------------------------------------------------


def _build_easy_build_win(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Easy E1: detour around baffle, push [WIN] into <GOAL> IS [ ], walk to <GOAL>."""
    rows = rng.choice((7, 8))
    cols = rng.choice((9, 10))
    goal_noun = rng.choice(("FLAG", "ROCK", "KEY"))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), ("WALL", "STOP")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)

    rule_r = 3 if rows == 7 else rng.choice((3, 4))
    rule_c = rng.choice((2, 3))
    b.put(_word("noun", goal_noun, rule_r, rule_c))
    b.put(_word("is", CONNECTOR, rule_r, rule_c + 1))
    b.put(_word("prop", "WIN", rule_r, rule_c + 3))
    # Box [GOAL][IS ] above/below with walls to keep BFS tiny and force clean push from right.
    b.wall(rule_r - 1, rule_c)
    b.wall(rule_r - 1, rule_c + 1)
    b.wall(rule_r + 1, rule_c)
    b.wall(rule_r + 1, rule_c + 1)

    b.put(_ent("AGENT", rng.choice((2, rows - 2)), rng.choice((1, 2))))
    goal_r = rng.choice((2, rows - 2))
    goal_c = cols - 2 if rng.random() < 0.45 else 1
    if (goal_r, goal_c) in b.cells:
        goal_r = 2 if goal_r != 2 else rows - 2
        goal_c = 1
    b.put(_ent(goal_noun, goal_r, goal_c))
    if rng.random() < 0.65:
        b.wall(rule_r, 1)
    return b.build()


def _build_easy_break_stop(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Easy E2: break accessible WALL IS STOP to walk straight through divider wall to WIN."""
    rows = rng.choice((7, 8))
    cols = rng.choice((9, 10))
    goal_noun = rng.choice(("FLAG", "KEY", "ROCK"))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), (goal_noun, "WIN")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)

    div_c = cols - 3
    for r in range(2, rows - 1):
        b.wall(r, div_c)

    rr = 3 if rows == 7 else rng.choice((3, 4))
    rc = rng.choice((2, 3))
    b.put(_word("noun", "WALL", rr, rc))
    b.put(_word("is", CONNECTOR, rr, rc + 1))
    b.put(_word("prop", "STOP", rr, rc + 2))
    b.wall(rr - 1, rc)
    b.wall(rr - 1, rc + 1)
    if rr + 1 < rows - 1:
        b.wall(rr + 1, rc)
        b.wall(rr + 1, rc + 1)

    b.put(_ent("AGENT", rng.choice((2, rows - 2)), 1))
    b.put(_ent(goal_noun, rng.choice((2, rows - 2)), cols - 2))
    if rng.random() < 0.6:
        b.wall(2, div_c - 1)
    return b.build()


# ---------------------------------------------------------------------------
# Medium Tier (9x11..10x12, 20..36 exact optimal steps)
# ---------------------------------------------------------------------------


def _build_medium_door_rule(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Medium M1: build KEY IS OPEN (or PUSH), push KEY into DOOR (Consumable Pair), reach FLAG."""
    rows = rng.choice((9, 10))
    cols = rng.choice((11, 12))
    build_prop = rng.choice(("OPEN", "PUSH"))
    other_prop = "PUSH" if build_prop == "OPEN" else "OPEN"
    distractor = rng.choice(("LAVA", "ROCK"))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), ("WALL", "STOP"), ("DOOR", "SHUT")],
        bottom_rules=[("DOOR", "STOP"), ("KEY", other_prop), ("FLAG", "WIN")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)
        b.wall(rows - 2, c)

    div_c = rng.choice((5, 6))
    door_r = 5 if rows == 9 else rng.choice((4, 5, 6))
    for r in range(2, rows - 2):
        if r == door_r:
            b.put(_ent("DOOR", r, div_c))
        else:
            b.wall(r, div_c)

    # West Room: [KEY][IS ] . [build_prop] at row 2, cols 1..4 (div_c >= 5 so (2,5) may be wall!
    # Put rule only if div_c >= 6 so (2,5) stays EMPTY for pushing L!)
    if div_c == 5:
        div_c = 6
        b.clear(door_r, 5)
        for r in range(2, rows - 2):
            b.clear(r, 5)
            b.put(_ent("DOOR", r, 6) if r == door_r else _ent("WALL", r, 6))

    b.put(_word("noun", "KEY", 2, 1))
    b.put(_word("is", CONNECTOR, 2, 2))
    b.put(_word("prop", build_prop, 2, 4))
    b.wall(3, 1)
    b.wall(3, 2)
    b.wall(3, 3)

    key_c = rng.choice((2, 3, 4))
    b.put(_ent("KEY", door_r, key_c))
    b.put(_ent("AGENT", rows - 3, rng.choice((1, 2))))

    b_col = rng.choice((8, 9))
    for r in range(2, rows - 3):
        b.wall(r, b_col)
    if rng.random() < 0.5 and cols == 12 and b_col == 8:
        for r in range(3, rows - 2):
            b.wall(r, 10)
    b.put(_ent("FLAG", rng.choice((2, 3)), cols - 2))
    # Place distractor Word Block in the bottom-right wall-backed corner (no rule interference / BFS blowup).
    b.put(_word("noun", distractor, rows - 3, cols - 2))
    return b.build()


def _build_medium_defeat_break(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Medium M2: break LAVA IS DEFEAT to cross hazard moat, build FLAG IS WIN, reach FLAG."""
    rows = rng.choice((9, 10))
    cols = rng.choice((11, 12))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), ("WALL", "STOP"), ("ROCK", "STOP")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)

    div_c = 5
    for r in range(2, rows - 1):
        b.put(_ent("LAVA", r, div_c))

    lr = rng.choice((4, 5))
    b.put(_word("noun", "LAVA", lr, 1))
    b.put(_word("is", CONNECTOR, lr, 2))
    b.put(_word("prop", "DEFEAT", lr, 3))
    b.wall(lr - 1, 1)
    b.wall(lr - 1, 2)
    b.wall(lr + 1, 1)
    b.wall(lr + 1, 2)
    b.wall(2, 4)
    b.wall(3, 4)
    b.put(_ent("AGENT", rows - 2, 1))
    # Distractor Word Block in the top-left wall-backed corner (no rule interference / BFS blowup).
    b.put(_word("noun", rng.choice(("DOOR", "KEY")), 2, 1))

    # East Room: [FLAG][IS ] . [WIN] at row 3 cols 6..9 (cell (3,10) stays empty!)
    er = 3
    ec = div_c + 1
    b.put(_word("noun", "FLAG", er, ec))
    b.put(_word("is", CONNECTOR, er, ec + 1))
    b.put(_word("prop", "WIN", er, ec + 3))
    b.wall(er - 1, ec)
    b.wall(er - 1, ec + 1)
    b.wall(er + 1, ec)
    b.wall(er + 1, ec + 1)
    wall_r = rows - 3
    for c in range(ec, cols - 2):
        b.wall(wall_r, c)
    b.put(_ent("FLAG", rows - 2, ec if rng.random() < 0.7 else cols - 2))
    if rng.random() < 0.6:
        b.wall(er + 1, ec + 2)
        b.wall(er + 1, ec + 3)
    return b.build()


# ---------------------------------------------------------------------------
# Hard Tier (10x12..12x13, 38..65 exact optimal steps)
# ---------------------------------------------------------------------------


def _build_hard_lock_transform_door(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Hard H1: KEY opens DOOR (Consumable Pair), break ROCK IS ROCK Reflexive Lock so
    ROCK IS FLAG converts ROCK -> FLAG, snake through serpentine corridor to WIN."""
    rows = 12
    cols = rng.choice((12, 13))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), ("WALL", "STOP"), ("FLAG", "WIN")],
        bottom_rules=[("DOOR", "SHUT"), ("DOOR", "STOP"), ("KEY", "OPEN")],
        right_v_rules=[("KEY", "PUSH"), ("ROCK", "FLAG")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)
        b.wall(rows - 2, c)
    for r in range(2, rows - 2):
        b.wall(r, cols - 2)

    for r in range(2, 10):
        b.put(_ent("DOOR", r, 4) if r == 2 else _ent("WALL", r, 4))
    for r in range(3, 10):
        b.wall(r, 2)
    b.put(_ent("KEY", 2, 3))
    b.put(_ent("AGENT", rng.choice((8, 9)), 1))

    for r in range(2, 10):
        if r != 2:
            b.wall(r, 8)
    b.put(_word("noun", "ROCK", 7, 6))
    b.put(_word("is", CONNECTOR, 8, 6))
    b.put(_word("noun", "ROCK", 9, 6))
    b.wall(7, 5)
    b.wall(8, 5)
    b.wall(5, 5)
    b.wall(5, 6)

    if cols == 13:
        for r in range(3, 9):
            b.wall(r, 9)
        b.put(_ent("ROCK", rng.choice((6, 7, 8, 9)), 9))
    else:
        b.put(_ent("ROCK", rng.choice((7, 8, 9)), 9))

    if rng.random() < 0.5:
        b.wall(4, 5)
    if rng.random() < 0.5:
        b.put(_ent("LAVA", 3, 7))
    return b.build()


def _build_hard_transform_key_door(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Hard H2: form ROCK IS KEY to transform ROCK -> KEY, push KEY into DOOR, snake to FLAG."""
    rows = 12
    cols = rng.choice((12, 13))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), ("WALL", "STOP"), ("DOOR", "SHUT")],
        bottom_rules=[("DOOR", "STOP"), ("KEY", "OPEN"), ("KEY", "PUSH")],
        right_v_rules=[("FLAG", "WIN")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)
        b.wall(rows - 2, c)
    for r in range(2, rows - 2):
        b.wall(r, cols - 2)

    div_c = 6
    for r in range(2, 10):
        b.put(_ent("DOOR", r, div_c) if r == 9 else _ent("WALL", r, div_c))

    b.put(_word("noun", "ROCK", 2, 1))
    b.put(_word("is", CONNECTOR, 2, 2))
    b.put(_word("noun", "KEY", 2, 4))
    b.wall(3, 1)
    b.wall(3, 2)
    b.wall(3, 3)

    for r in range(4, 9):
        b.wall(r, 2)
    b.put(_ent("ROCK", 9, rng.choice((3, 4))))
    b.put(_ent("AGENT", rng.choice((8, 9)), 1))
    if rng.random() < 0.5:
        b.wall(5, 4)
    if rng.random() < 0.5:
        b.put(_ent("LAVA", 3, 9))

    for r in range(3, 10):
        b.wall(r, 8)
    b.put(_ent("FLAG", rng.choice((6, 7, 8, 9)), 9))
    return b.build()


def _build_hard_you_transfer(rng: random.Random) -> tuple[int, int, list[dict[str, Any]]]:
    """Hard H3: LAVA moat splits board; form ROCK IS YOU to guide trapped ROCK through
    winding East vault onto FLAG while AGENT navigates safely on the West side."""
    rows = 12
    cols = rng.choice((12, 13))
    b = _BoardBuilder(
        rows,
        cols,
        top_rules=[("AGENT", "YOU"), ("WALL", "STOP"), ("FLAG", "WIN")],
        bottom_rules=[("LAVA", "DEFEAT")],
    )
    for c in range(1, cols - 1):
        b.wall(1, c)
    for c in range(0, 3):
        b.wall(rows - 2, c)

    for r in range(2, rows - 1):
        b.put(_ent("LAVA", r, 6))

    b.put(_word("noun", "ROCK", 2, 1))
    b.put(_word("is", CONNECTOR, 2, 2))
    b.put(_word("prop", "YOU", 2, 4))
    b.wall(3, 1)
    b.wall(3, 2)
    b.wall(3, 3)
    b.put(_ent("AGENT", rng.choice((8, 9)), 1))

    # East Vault: serpentine corridor for ROCK -> FLAG (length >= 22 on both 12x12 and 12x13)
    for r in range(2, 9):
        b.wall(r, 8)
    if cols == 13:
        for r in range(3, 11):
            b.wall(r, 10)
        b.put(_ent("FLAG", rng.choice((7, 8, 9, 10)), 11))
    else:
        for r in range(3, 10):
            b.wall(r, 10)
        b.put(_ent("FLAG", 2, 10))
    b.put(_ent("ROCK", 2, 7))
    if rng.random() < 0.5:
        b.wall(6, 3)
    if rng.random() < 0.5:
        b.put(_ent("ROCK", 10, 5))
    return b.build()


def _generate_candidate(
    tier: Tier, rng: random.Random, attempt: int
) -> tuple[int, int, list[dict[str, Any]]]:
    if tier == "easy":
        return _build_easy_build_win(rng) if rng.random() < 0.55 else _build_easy_break_stop(rng)
    if tier == "medium":
        return _build_medium_door_rule(rng) if rng.random() < 0.55 else _build_medium_defeat_break(rng)
    choice = (attempt + rng.randrange(3)) % 3
    if choice == 0:
        return _build_hard_lock_transform_door(rng)
    if choice == 1:
        return _build_hard_transform_key_door(rng)
    return _build_hard_you_transfer(rng)


def _check_candidate(
    rows: int,
    cols: int,
    objects: list[dict[str, Any]],
    target_lo: int,
    target_hi: int,
    deadline_mono: float | None,
) -> tuple[int, int, list[dict[str, Any]], str] | None:
    """Validate candidate via exact BFS and restricted BFS; return verified tuple or None."""
    state = _objects_to_state(rows, cols, objects)
    rules, _ = parse_active_rules_from_state(state, rows, cols)
    props = _props_map(rules)
    if is_solved_state(state, props):
        return None
    if has_pending_step0_effects(state, rows, cols):
        return None
    if sum(1 for _, rank in state if _RANK_IS_ENTITY[rank] and "YOU" in props.get(_RANK_NAME[rank], ())) == 0:
        return None

    path, hit_cap = solve_exact_bfs(
        rows,
        cols,
        state,
        max_depth=target_hi,
        max_expansions=_CANDIDATE_MAX_EXPANSIONS,
        restricted=False,
        deadline_mono=deadline_mono,
    )
    if hit_cap or path is None:
        return None
    d_star = len(path)
    if not (target_lo <= d_star <= target_hi):
        return None

    triv_path, triv_cap = solve_exact_bfs(
        rows,
        cols,
        state,
        max_depth=d_star,
        max_expansions=_CANDIDATE_MAX_EXPANSIONS,
        restricted=True,
        deadline_mono=deadline_mono,
    )
    if triv_cap or triv_path is not None:
        return None
    return (rows, cols, objects, path)


def generate_baba_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str = "1.0",
    max_batch_size: int = 20,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Deterministically generate a verified baba_is_you puzzle inside the tier's disjoint band."""
    if tier not in TIER_BANDS:
        raise ValueError(f"Unsupported baba_is_you tier: {tier!r}")
    lo, hi = TIER_BANDS[tier]

    for attempt in range(64):
        _check_deadline(deadline_mono)
        rows, cols, objects = _generate_candidate(tier, rng, attempt)
        res = _check_candidate(rows, cols, objects, lo, hi, deadline_mono)
        if res is not None:
            rows, cols, objects, path = res
            return _finalize_puzzle(
                tier, rng, index, rows, cols, objects, path, rules_version, max_batch_size
            )

    raise RuntimeError(f"Failed to generate valid baba_is_you puzzle for tier={tier!r} index={index}.")


def _finalize_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    rows: int,
    cols: int,
    objects: list[dict[str, Any]],
    path: str,
    rules_version: str,
    max_batch_size: int,
) -> PuzzleSpec:
    canon = sorted(canonicalize_object_dict(o) for o in objects)
    payload_objects: list[dict[str, Any]] = []
    for r, c, kind, role, name in canon:
        if kind == "entity":
            payload_objects.append({"kind": "entity", "name": name, "r": r, "c": c})
        else:
            payload_objects.append(
                {"kind": "word", "role": role, "name": name, "r": r, "c": c}
            )
    payload: dict[str, Any] = {
        "rows": rows,
        "cols": cols,
        "objects": payload_objects,
    }
    tool_calls = chunk_witness_calls(
        rows, cols, payload_objects, path, max_batch_size=max_batch_size
    )
    seed_val = rng.randrange(0, 2**31 - 1)
    puzzle_id = f"baba_is_you-{tier}-{index:02d}"
    return PuzzleSpec(
        id=puzzle_id,
        game_id="baba_is_you",
        tier=tier,
        seed=seed_val,
        payload=payload,
        witness={"tool_calls": tool_calls},
        puzzle_hash=compute_puzzle_hash("baba_is_you", payload, rules_version),
        difficulty_metrics={
            "primary": len(path),
            "rows": rows,
            "cols": cols,
            "object_count": len(payload_objects),
        },
    )


def validate_baba_payload(payload: Any) -> list[str]:
    """Validate structural, bounds, and vocabulary invariants of a baba_is_you payload."""
    if not isinstance(payload, dict):
        return ["payload must be a dict."]
    rows = payload.get("rows")
    cols = payload.get("cols")
    objects = payload.get("objects")
    errors: list[str] = []
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 3:
        errors.append(f"payload['rows'] must be int >= 3, got {rows!r}.")
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 3:
        errors.append(f"payload['cols'] must be int >= 3, got {cols!r}.")
    if not isinstance(objects, list) or not objects:
        errors.append("payload['objects'] must be a non-empty list.")
        return errors
    if errors:
        return errors

    for idx, raw in enumerate(objects):
        try:
            r, c, kind, role, name = canonicalize_object_dict(raw)
        except ValueError as exc:
            errors.append(f"objects[{idx}] invalid: {exc}")
            continue
        if not (0 <= r < rows and 0 <= c < cols):
            errors.append(f"objects[{idx}] {(kind, role, name)} out of bounds ({r}, {c}).")
        if kind == "entity" and name not in NOUN_SET:
            errors.append(f"objects[{idx}] invalid noun {name!r}.")
    return errors
