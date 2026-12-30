"""Clean-room Baba Is You (game22) engine, rule parser, and exact canonical BFS solver."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

NOUNS: tuple[str, ...] = ("AGENT", "WALL", "ROCK", "KEY", "DOOR", "FLAG", "LAVA")
NOUN_SET: frozenset[str] = frozenset(NOUNS)
CONNECTOR: str = "IS"
PROPERTIES: tuple[str, ...] = ("YOU", "WIN", "STOP", "PUSH", "DEFEAT", "OPEN", "SHUT")
PROP_SET: frozenset[str] = frozenset(PROPERTIES)

DIRECTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

# Canonical descriptor: (r, c, kind, role, name), with role == "" for entities.
ObjTuple = tuple[int, int, str, str, str]
RuleTuple = tuple[str, str, str]

_ALL_TYPE_SPECS: tuple[tuple[str, str, str], ...] = tuple(
    sorted(
        [("entity", "", n) for n in NOUNS]
        + [("word", "is", CONNECTOR)]
        + [("word", "noun", n) for n in NOUNS]
        + [("word", "prop", p) for p in PROPERTIES]
    )
)
_TYPE_TO_RANK: dict[tuple[str, str, str], int] = {
    spec: idx for idx, spec in enumerate(_ALL_TYPE_SPECS)
}
_ENTITY_RANK: dict[str, int] = {n: _TYPE_TO_RANK[("entity", "", n)] for n in NOUNS}
_IS_WORD_RANK: int = _TYPE_TO_RANK[("word", "is", CONNECTOR)]
_RANK_IS_ENTITY: tuple[bool, ...] = tuple(k == "entity" for k, _, _ in _ALL_TYPE_SPECS)
_RANK_KIND: tuple[str, ...] = tuple(k for k, _, _ in _ALL_TYPE_SPECS)
_RANK_ROLE: tuple[str, ...] = tuple(r for _, r, _ in _ALL_TYPE_SPECS)
_RANK_NAME: tuple[str, ...] = tuple(n for _, _, n in _ALL_TYPE_SPECS)

# Compact BFS state item: (r * cols + c, type_rank), sorted identically to (r, c, kind, role, name).
StateKey = tuple[tuple[int, int], ...]


def canonicalize_object_dict(raw: dict[str, Any]) -> ObjTuple:
    """Validate and convert a JSON object descriptor to its canonical 5-tuple."""
    if not isinstance(raw, dict):
        raise ValueError("Object descriptor must be a dict.")
    kind = raw.get("kind")
    name = raw.get("name")
    r = raw.get("r")
    c = raw.get("c")
    if isinstance(r, bool) or not isinstance(r, int) or isinstance(c, bool) or not isinstance(c, int):
        raise ValueError(f"Object coordinates must be ints, got r={r!r}, c={c!r}.")
    if kind == "entity":
        if "role" in raw and raw["role"] not in ("", None):
            raise ValueError(f"Entity object must not carry role={raw['role']!r}.")
        if not isinstance(name, str) or name not in NOUN_SET:
            raise ValueError(f"Invalid entity noun {name!r}.")
        return (r, c, "entity", "", name)
    if kind == "word":
        role = raw.get("role")
        if role == "noun" and isinstance(name, str) and name in NOUN_SET:
            return (r, c, "word", "noun", name)
        if role == "is" and name == CONNECTOR:
            return (r, c, "word", "is", CONNECTOR)
        if role == "prop" and isinstance(name, str) and name in PROP_SET:
            return (r, c, "word", "prop", name)
        raise ValueError(f"Invalid word block role={role!r}, name={name!r}.")
    raise ValueError(f"Invalid object kind {kind!r}.")


def parse_active_rules_from_state(
    state: StateKey, rows: int, cols: int
) -> tuple[tuple[RuleTuple, ...], frozenset[tuple[int, int]]]:
    """Scan contiguous 3-cell H/V triples and return sorted active rules + participating word coords."""
    words_at: dict[int, list[int]] = {}
    for pos, rank in state:
        if not _RANK_IS_ENTITY[rank]:
            words_at.setdefault(pos, []).append(rank)

    rules: set[RuleTuple] = set()
    active_coords: set[tuple[int, int]] = set()
    if not words_at:
        return ((), frozenset())

    for pos, mid_ranks in words_at.items():
        if _IS_WORD_RANK not in mid_ranks:
            continue
        r, c = divmod(pos, cols)
        # Horizontal: (r, c-1), (r, c), (r, c+1)
        if 0 < c < cols - 1:
            left_ranks = words_at.get(pos - 1)
            right_ranks = words_at.get(pos + 1)
            if left_ranks and right_ranks:
                for lr in left_ranks:
                    if _RANK_ROLE[lr] != "noun":
                        continue
                    ln = _RANK_NAME[lr]
                    for rr in right_ranks:
                        rrole = _RANK_ROLE[rr]
                        if rrole == "prop" or rrole == "noun":
                            rules.add((ln, CONNECTOR, _RANK_NAME[rr]))
                            active_coords.add((r, c - 1))
                            active_coords.add((r, c))
                            active_coords.add((r, c + 1))
        # Vertical: (r-1, c), (r, c), (r+1, c)
        if 0 < r < rows - 1:
            up_ranks = words_at.get(pos - cols)
            down_ranks = words_at.get(pos + cols)
            if up_ranks and down_ranks:
                for ur in up_ranks:
                    if _RANK_ROLE[ur] != "noun":
                        continue
                    un = _RANK_NAME[ur]
                    for dr in down_ranks:
                        drole = _RANK_ROLE[dr]
                        if drole == "prop" or drole == "noun":
                            rules.add((un, CONNECTOR, _RANK_NAME[dr]))
                            active_coords.add((r - 1, c))
                            active_coords.add((r, c))
                            active_coords.add((r + 1, c))

    return (tuple(sorted(rules)), frozenset(active_coords))


def _state_to_object_dicts(state: StateKey, cols: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pos, rank in state:
        r, c = divmod(pos, cols)
        kind = _RANK_KIND[rank]
        if kind == "entity":
            out.append({"kind": "entity", "name": _RANK_NAME[rank], "r": r, "c": c})
        else:
            out.append(
                {
                    "kind": "word",
                    "role": _RANK_ROLE[rank],
                    "name": _RANK_NAME[rank],
                    "r": r,
                    "c": c,
                }
            )
    return out


def _props_map(rules: tuple[RuleTuple, ...]) -> dict[str, set[str]]:
    props: dict[str, set[str]] = {}
    for n1, _, target in rules:
        if target in PROP_SET:
            props.setdefault(n1, set()).add(target)
    return props


def _transform_map(rules: tuple[RuleTuple, ...]) -> dict[str, str]:
    locked: set[str] = set()
    candidates: dict[str, set[str]] = {}
    for n1, _, target in rules:
        if target in NOUN_SET:
            if target == n1:
                locked.add(n1)
            else:
                candidates.setdefault(n1, set()).add(target)
    return {
        n1: min(targets)
        for n1, targets in candidates.items()
        if n1 not in locked and targets
    }


def is_solved_state(state: StateKey, props: dict[str, set[str]]) -> bool:
    """Return True if any YOU entity holds WIN or shares a cell with a WIN entity."""
    win_cells = {
        pos
        for pos, rank in state
        if _RANK_IS_ENTITY[rank] and "WIN" in props.get(_RANK_NAME[rank], ())
    }
    if not win_cells:
        return False
    return any(
        _RANK_IS_ENTITY[rank]
        and pos in win_cells
        and "YOU" in props.get(_RANK_NAME[rank], ())
        for pos, rank in state
    )


def has_pending_step0_effects(state: StateKey, rows: int, cols: int) -> list[str]:
    """Return diagnostic reasons if an initial state has pending transforms, pairs, or defeats."""
    rules, _ = parse_active_rules_from_state(state, rows, cols)
    props = _props_map(rules)
    tx = _transform_map(rules)
    reasons: list[str] = []

    present_entities = {_RANK_NAME[rank] for _, rank in state if _RANK_IS_ENTITY[rank]}
    pending_tx = sorted(n for n in present_entities if n in tx)
    if pending_tx:
        reasons.append(f"pending step-0 transformation(s) for {pending_tx}")

    by_cell: dict[int, list[int]] = {}
    for pos, rank in state:
        if _RANK_IS_ENTITY[rank]:
            by_cell.setdefault(pos, []).append(rank)
    for pos, ranks_in_cell in by_cell.items():
        if len(ranks_in_cell) < 2:
            continue
        has_pair = False
        for i, r1 in enumerate(ranks_in_cell):
            if "OPEN" not in props.get(_RANK_NAME[r1], ()):
                continue
            for j, r2 in enumerate(ranks_in_cell):
                if j != i and "SHUT" in props.get(_RANK_NAME[r2], ()):
                    has_pair = True
                    break
            if has_pair:
                break
        if has_pair:
            cr, cc = divmod(pos, cols)
            reasons.append(f"pending step-0 OPEN/SHUT pair at ({cr}, {cc})")

    defeat_cells = {
        pos
        for pos, rank in state
        if _RANK_IS_ENTITY[rank] and "DEFEAT" in props.get(_RANK_NAME[rank], ())
    }
    if any(
        _RANK_IS_ENTITY[rank]
        and pos in defeat_cells
        and "YOU" in props.get(_RANK_NAME[rank], ())
        for pos, rank in state
    ):
        reasons.append("pending step-0 DEFEAT elimination on YOU entity")

    return reasons


def _count_you(state: StateKey, props: dict[str, set[str]]) -> int:
    count = 0
    for _, rank in state:
        if _RANK_IS_ENTITY[rank] and "YOU" in props.get(_RANK_NAME[rank], ()):
            count += 1
    return count


def _move_sort_key(
    pos: int, rank: int, cols: int, direction: str
) -> tuple[int, int, int]:
    r, c = divmod(pos, cols)
    if direction == "R":
        return (-c, r, rank)
    if direction == "L":
        return (c, r, rank)
    if direction == "D":
        return (-r, c, rank)
    return (r, c, rank)


def step_state(
    state: StateKey,
    rows: int,
    cols: int,
    direction: str,
    pre_rules: tuple[RuleTuple, ...] | None = None,
) -> tuple[
    StateKey,
    tuple[RuleTuple, ...],
    frozenset[tuple[int, int]],
    bool,
    bool,
    bool,
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    bool,
]:
    """Execute one pure deterministic U/D/L/R step and return updated state and metadata."""
    dr, dc = DIRECTIONS[direction]
    if pre_rules is None:
        pre_rules, _ = parse_active_rules_from_state(state, rows, cols)
    pre_props = _props_map(pre_rules)

    def _is_you(rank: int) -> bool:
        return _RANK_IS_ENTITY[rank] and "YOU" in pre_props.get(_RANK_NAME[rank], ())

    def _is_push(rank: int) -> bool:
        return (not _RANK_IS_ENTITY[rank]) or ("PUSH" in pre_props.get(_RANK_NAME[rank], ()))

    def _is_rigid_stop(rank: int) -> bool:
        if not _RANK_IS_ENTITY[rank]:
            return False
        p = pre_props.get(_RANK_NAME[rank], ())
        return ("STOP" in p) and ("PUSH" not in p)

    def _is_open(rank: int, props: dict[str, set[str]]) -> bool:
        return _RANK_IS_ENTITY[rank] and "OPEN" in props.get(_RANK_NAME[rank], ())

    def _is_shut(rank: int, props: dict[str, set[str]]) -> bool:
        return _RANK_IS_ENTITY[rank] and "SHUT" in props.get(_RANK_NAME[rank], ())

    # Mutable slots indexed 0..N-1.
    positions = [pos for pos, _ in state]
    ranks = [rank for _, rank in state]
    alive = [True] * len(state)

    you_indices = [i for i, r in enumerate(ranks) if _is_you(r)]
    you_indices.sort(key=lambda i: _move_sort_key(positions[i], ranks[i], cols, direction))

    moved_any = False
    consumed_events: list[dict[str, Any]] = []
    for e_idx in you_indices:
        if not alive[e_idx]:
            continue
        r0, c0 = divmod(positions[e_idx], cols)
        m_prev = [e_idx]
        pending_moves: list[int] = []
        pending_removals: set[int] = set()
        pending_consumed: list[dict[str, Any]] = []
        aborted = False
        k = 1
        while True:
            nr = r0 + k * dr
            nc = c0 + k * dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                aborted = True
                break
            target_pos = nr * cols + nc
            cell_k = [
                i for i in range(len(state)) if alive[i] and positions[i] == target_pos
            ]
            cell_k.sort(key=lambda i: ranks[i])

            paired_m: set[int] = set()
            paired_t: set[int] = set()
            for m in m_prev:
                if not _RANK_IS_ENTITY[ranks[m]]:
                    continue
                m_open = _is_open(ranks[m], pre_props)
                m_shut = _is_shut(ranks[m], pre_props)
                if not (m_open or m_shut):
                    continue
                for t in cell_k:
                    if t in paired_t or not _RANK_IS_ENTITY[ranks[t]]:
                        continue
                    t_open = _is_open(ranks[t], pre_props)
                    t_shut = _is_shut(ranks[t], pre_props)
                    if (m_open and t_shut) or (m_shut and t_open):
                        paired_m.add(m)
                        paired_t.add(t)
                        pending_consumed.append(
                            {
                                "r": nr,
                                "c": nc,
                                "a": _RANK_NAME[ranks[m]],
                                "b": _RANK_NAME[ranks[t]],
                            }
                        )
                        break

            m_prev_rem = [m for m in m_prev if m not in paired_m]
            cell_k_rem = [t for t in cell_k if t not in paired_t]
            if any(_is_rigid_stop(ranks[i]) for i in cell_k_rem):
                aborted = True
                break

            pending_removals.update(paired_m)
            pending_removals.update(paired_t)
            pending_moves.extend(m_prev_rem)
            if not m_prev_rem:
                # All incoming movers into cell_k were consumed; halt push propagation.
                break
            m_next = [i for i in cell_k_rem if _is_push(ranks[i])]
            if not m_next:
                break
            m_prev = m_next
            k += 1

        if aborted:
            continue
        if pending_removals:
            for idx in pending_removals:
                alive[idx] = False
            consumed_events.extend(pending_consumed)
        if pending_moves:
            moved_any = True
            step_delta = dr * cols + dc
            for idx in pending_moves:
                positions[idx] += step_delta

    # Spec: step is blocked iff Phase 1 moved 0 objects and consumed 0 pairs.
    blocked = (not moved_any) and (not consumed_events)

    # Phase 2: re-parse active rules, apply simultaneous single-pass Rule Transformation,
    # then stateless same-cell Consumable Pair removal.
    survivors_before_tx = [
        (positions[i], ranks[i]) for i in range(len(state)) if alive[i]
    ]
    post_rules, active_coords = parse_active_rules_from_state(
        tuple(sorted(survivors_before_tx)), rows, cols
    )
    post_props = _props_map(post_rules)
    tx_targets = _transform_map(post_rules)

    transformed_events: list[dict[str, Any]] = []
    if tx_targets:
        after_tx: list[tuple[int, int]] = []
        for pos, rank in survivors_before_tx:
            if _RANK_IS_ENTITY[rank]:
                old_name = _RANK_NAME[rank]
                new_name = tx_targets.get(old_name)
                if new_name is not None:
                    tr, tc = divmod(pos, cols)
                    transformed_events.append(
                        {"r": tr, "c": tc, "from": old_name, "to": new_name}
                    )
                    after_tx.append((pos, _ENTITY_RANK[new_name]))
                    continue
            after_tx.append((pos, rank))
        survivors_before_p2 = sorted(after_tx)
    else:
        survivors_before_p2 = sorted(survivors_before_tx)

    by_cell_entities: dict[int, list[int]] = {}
    for idx, (pos, rank) in enumerate(survivors_before_p2):
        if _RANK_IS_ENTITY[rank]:
            by_cell_entities.setdefault(pos, []).append(idx)

    p2_removed: set[int] = set()
    for pos in sorted(by_cell_entities):
        cell_ent = by_cell_entities[pos]
        if len(cell_ent) < 2:
            continue
        paired_cell: set[int] = set()
        for pos_i, e1 in enumerate(cell_ent):
            if e1 in paired_cell or not _is_open(survivors_before_p2[e1][1], post_props):
                continue
            for pos_j, e2 in enumerate(cell_ent):
                if (
                    pos_j == pos_i
                    or e2 in paired_cell
                    or not _is_shut(survivors_before_p2[e2][1], post_props)
                ):
                    continue
                paired_cell.add(e1)
                paired_cell.add(e2)
                cr, cc = divmod(pos, cols)
                consumed_events.append(
                    {
                        "r": cr,
                        "c": cc,
                        "a": _RANK_NAME[survivors_before_p2[e1][1]],
                        "b": _RANK_NAME[survivors_before_p2[e2][1]],
                    }
                )
                break
        p2_removed.update(paired_cell)

    after_consume: list[tuple[int, int]] = [
        item for idx, item in enumerate(survivors_before_p2) if idx not in p2_removed
    ]

    # Phase 3: Defeat (destroy YOU entities holding DEFEAT or sharing a cell with DEFEAT).
    defeat_cells: set[int] = {
        pos
        for pos, rank in after_consume
        if _RANK_IS_ENTITY[rank] and "DEFEAT" in post_props.get(_RANK_NAME[rank], ())
    }
    defeated_events: list[dict[str, Any]] = []
    after_defeat: list[tuple[int, int]] = []
    for pos, rank in after_consume:
        if (
            _RANK_IS_ENTITY[rank]
            and pos in defeat_cells
            and "YOU" in post_props.get(_RANK_NAME[rank], ())
        ):
            dr_pos, dc_pos = divmod(pos, cols)
            defeated_events.append({"r": dr_pos, "c": dc_pos, "name": _RANK_NAME[rank]})
            continue
        after_defeat.append((pos, rank))

    new_state: StateKey = tuple(after_defeat)

    # Phase 4: Win check on surviving YOU entities.
    win_cells: set[int] = {
        pos
        for pos, rank in new_state
        if _RANK_IS_ENTITY[rank] and "WIN" in post_props.get(_RANK_NAME[rank], ())
    }
    solved = any(
        _RANK_IS_ENTITY[rank]
        and pos in win_cells
        and "YOU" in post_props.get(_RANK_NAME[rank], ())
        for pos, rank in new_state
    )

    # Phase 5: Soft-lock check (zero surviving YOU without winning).
    you_count = _count_you(new_state, post_props)
    soft_lock = (not solved) and (you_count == 0)

    return (
        new_state,
        post_rules,
        active_coords,
        moved_any,
        solved,
        soft_lock,
        tuple(transformed_events),
        tuple(consumed_events),
        tuple(defeated_events),
        blocked,
    )


@dataclass(frozen=True)
class StepResult:
    """Outcome of executing a single U/D/L/R step in BabaIsYouGame."""

    direction: str
    moved: bool
    blocked: bool
    solved: bool
    soft_lock: bool
    transformed: tuple[dict[str, Any], ...]
    consumed: tuple[dict[str, Any], ...]
    defeated: tuple[dict[str, Any], ...]
    rules_changed: bool


class BabaIsYouGame:
    """Stateful Baba Is You (game22) board and rule-manipulation engine."""

    def __init__(self, rows: int, cols: int, objects: list[dict[str, Any]]) -> None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 3:
            raise ValueError(f"rows must be an int >= 3, got {rows!r}.")
        if isinstance(cols, bool) or not isinstance(cols, int) or cols < 3:
            raise ValueError(f"cols must be an int >= 3, got {cols!r}.")
        if not isinstance(objects, list):
            raise ValueError("objects must be a list.")

        items: list[tuple[int, int]] = []
        for raw in objects:
            r, c, kind, role, name = canonicalize_object_dict(raw)
            if not (0 <= r < rows and 0 <= c < cols):
                raise ValueError(f"Object {(kind, role, name)} out of bounds at ({r}, {c}).")
            items.append((r * cols + c, _TYPE_TO_RANK[(kind, role, name)]))

        self.rows = rows
        self.cols = cols
        self._initial_state: StateKey = tuple(sorted(items))
        self._state: StateKey = self._initial_state
        self._solved = False
        self._soft_lock = False
        self._active_rules, self._active_word_coords = parse_active_rules_from_state(
            self._state, self.rows, self.cols
        )
        self._props = _props_map(self._active_rules)

    @property
    def state_key(self) -> StateKey:
        return self._state

    @property
    def active_rules(self) -> tuple[RuleTuple, ...]:
        return self._active_rules

    @property
    def active_word_coords(self) -> frozenset[tuple[int, int]]:
        return self._active_word_coords

    @property
    def properties_by_noun(self) -> dict[str, frozenset[str]]:
        return {k: frozenset(v) for k, v in self._props.items()}

    @property
    def you_count(self) -> int:
        return _count_you(self._state, self._props)

    @property
    def solved(self) -> bool:
        return self._solved

    @property
    def soft_lock(self) -> bool:
        return self._soft_lock

    def objects(self) -> list[dict[str, Any]]:
        """Return canonically ordered JSON-compatible object descriptors."""
        return _state_to_object_dicts(self._state, self.cols)

    def restart(self) -> None:
        """Restore the initial board state."""
        self._state = self._initial_state
        self._solved = False
        self._soft_lock = False
        self._active_rules, self._active_word_coords = parse_active_rules_from_state(
            self._state, self.rows, self.cols
        )
        self._props = _props_map(self._active_rules)

    def step(self, direction: str) -> StepResult:
        """Execute a single U/D/L/R step and update board state."""
        d = direction.upper()
        if d not in DIRECTIONS:
            raise ValueError(f"Invalid direction {direction!r}; expected U/D/L/R.")
        prev_rules = self._active_rules
        (
            new_state,
            post_rules,
            active_coords,
            moved_any,
            solved,
            soft_lock,
            transformed,
            consumed,
            defeated,
            blocked,
        ) = step_state(self._state, self.rows, self.cols, d, prev_rules)
        self._state = new_state
        self._active_rules = post_rules
        self._active_word_coords = active_coords
        self._props = _props_map(post_rules)
        self._solved = solved
        self._soft_lock = soft_lock
        return StepResult(
            direction=d,
            moved=moved_any,
            blocked=blocked,
            solved=solved,
            soft_lock=soft_lock,
            transformed=transformed,
            consumed=consumed,
            defeated=defeated,
            rules_changed=(post_rules != prev_rules),
        )
